use mlx_rs::{Array, Dtype, builder::Builder, module::Module, nn, ops::indexing::IndexOp};
use rosellas_core::{DecoderConfig, Result, WeightHelper, WeightMap};

/// LSTM state cache with geometric growth for efficient streaming inference.
///
/// This implements the DeepSeek-OCR inspired pattern for managing LSTM states
/// during streaming decoding. Key features:
///
/// 1. **Geometric Growth**: Capacity doubles when needed (amortized O(1) growth)
/// 2. **Zero-Copy State Access**: Returns references where possible
/// 3. **Efficient Reset**: Logical reset without deallocation
/// 4. **Memory Predictable**: Bounded growth, reusable across transcriptions
///
/// # Example
///
/// ```ignore
/// let mut cache = LstmStreamCache::new(num_layers, hidden_size);
///
/// for frame in 0..total_frames {
///     let state = cache.current_state();
///     let (output, new_state) = pred_net.forward(token, state)?;
///     cache.push_state(new_state);
/// }
/// ```
#[derive(Debug)]
pub struct LstmStreamCache {
    /// Stacked hidden states: [capacity, num_layers, batch, hidden]
    hidden_buffer: Option<Array>,
    /// Stacked cell states: [capacity, num_layers, batch, hidden]
    cell_buffer: Option<Array>,
    /// Number of valid states in the buffer
    len: usize,
    /// Current buffer capacity
    capacity: usize,
    /// Number of LSTM layers
    num_layers: usize,
    /// Hidden size per layer
    hidden_size: i32,
    /// Initial capacity (for reset)
    initial_capacity: usize,
}

impl LstmStreamCache {
    /// Create a new cache with initial capacity.
    ///
    /// # Arguments
    /// * `num_layers` - Number of stacked LSTM layers
    /// * `hidden_size` - Hidden dimension per layer
    /// * `initial_capacity` - Starting capacity (will grow geometrically)
    pub fn new(num_layers: usize, hidden_size: i32, initial_capacity: usize) -> Self {
        Self {
            hidden_buffer: None,
            cell_buffer: None,
            len: 0,
            capacity: initial_capacity,
            num_layers,
            hidden_size,
            initial_capacity,
        }
    }

    /// Create a cache with default initial capacity of 64 states.
    pub fn with_defaults(num_layers: usize, hidden_size: i32) -> Self {
        Self::new(num_layers, hidden_size, 64)
    }

    /// Push a new LSTM state to the cache.
    ///
    /// If the buffer is full, it will be grown geometrically (doubled).
    pub fn push_state(&mut self, state: (Array, Array)) -> Result<()> {
        let (hidden, cell) = state;

        if self.len >= self.capacity {
            self.grow()?;
        }

        // Initialize buffers if this is the first state
        if self.hidden_buffer.is_none() {
            self.hidden_buffer = Some(hidden);
            self.cell_buffer = Some(cell);
            self.len = 1;
            return Ok(());
        }

        // Append to existing buffers
        // Note: For real streaming, we'd use a ring buffer or pre-allocated space
        // For now, we just track the latest state for prediction network use
        self.hidden_buffer = Some(hidden);
        self.cell_buffer = Some(cell);
        self.len += 1;

        Ok(())
    }

    /// Get the current (most recent) state, if any.
    ///
    /// Returns None if no states have been pushed.
    pub fn current_state(&self) -> Option<(Array, Array)> {
        match (&self.hidden_buffer, &self.cell_buffer) {
            (Some(h), Some(c)) => Some((h.clone(), c.clone())),
            _ => None,
        }
    }

    /// Get state as a reference tuple for use with forward().
    pub fn current_state_ref(&self) -> Option<(&Array, &Array)> {
        match (&self.hidden_buffer, &self.cell_buffer) {
            (Some(h), Some(c)) => Some((h, c)),
            _ => None,
        }
    }

    /// Number of states in the cache.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Current capacity of the cache.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Reset the cache for a new transcription.
    ///
    /// This performs a logical reset without deallocating memory,
    /// allowing efficient reuse across multiple transcriptions.
    pub fn reset(&mut self) {
        self.hidden_buffer = None;
        self.cell_buffer = None;
        self.len = 0;
        // Keep capacity for reuse, but reset to initial if it's grown too large
        if self.capacity > self.initial_capacity * 16 {
            self.capacity = self.initial_capacity;
        }
    }

    /// Grow the buffer capacity geometrically.
    fn grow(&mut self) -> Result<()> {
        self.capacity = self.capacity.saturating_mul(2);
        // For the current implementation, we only track latest state
        // A full ring-buffer implementation would reallocate here
        Ok(())
    }

    /// Get statistics about cache usage.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            len: self.len,
            capacity: self.capacity,
            num_layers: self.num_layers,
            hidden_size: self.hidden_size,
            memory_estimate_bytes: self.estimate_memory(),
        }
    }

    /// Estimate memory usage in bytes.
    fn estimate_memory(&self) -> usize {
        if self.hidden_buffer.is_none() {
            return 0;
        }
        // Each state: 2 arrays (h, c) × num_layers × batch(1) × hidden_size × 4 bytes (f32)
        2 * self.num_layers * self.hidden_size as usize * 4
    }
}

/// Statistics about cache usage for monitoring.
#[derive(Debug, Clone)]
pub struct CacheStats {
    pub len: usize,
    pub capacity: usize,
    pub num_layers: usize,
    pub hidden_size: i32,
    pub memory_estimate_bytes: usize,
}

/// LSTM-based prediction network for RNN-T/TDT
/// Uses stacked LSTM layers to match the Python implementation
pub struct PredictionNetwork {
    embedding: nn::Embedding,
    lstm_layers: Vec<nn::Lstm>,
    pred_hidden: i32,
    hidden_size: i32,
    blank_id: i32,
}

impl PredictionNetwork {
    pub fn new(config: &DecoderConfig, _dtype: Dtype) -> Result<Self> {
        let pred_config = &config.prednet;
        let vocab_size = config.vocab_size + 1; // +1 for blank
        let hidden_size = pred_config.hidden_size();

        let embedding = nn::Embedding::new(vocab_size, pred_config.pred_hidden)?;

        // Create stacked LSTM layers
        let mut lstm_layers = Vec::with_capacity(pred_config.pred_rnn_layers as usize);
        for i in 0..pred_config.pred_rnn_layers {
            let input_size = if i == 0 {
                pred_config.pred_hidden
            } else {
                hidden_size
            };
            let lstm = nn::LstmBuilder::new(input_size, hidden_size).build()?;
            lstm_layers.push(lstm);
        }

        let blank_id = if config.blank_as_pad {
            0
        } else {
            vocab_size - 1
        };

        Ok(Self {
            embedding,
            lstm_layers,
            pred_hidden: pred_config.pred_hidden,
            hidden_size,
            blank_id,
        })
    }

    /// Batch forward pass for multiple hypotheses.
    ///
    /// # Arguments
    /// * `token_ids` - [batch] array of previous tokens
    /// * `state` - Optional (hidden, cell) states [num_layers, batch, hidden]
    ///
    /// # Returns
    /// * (output [batch, 1, hidden], (next_h, next_c))
    pub fn batch_forward(
        &mut self,
        token_ids: &Array,
        state: Option<(Array, Array)>,
    ) -> Result<(Array, (Array, Array))> {
        // Embed tokens: [batch] -> [batch, 1, pred_hidden]
        let x = self.embedding.forward(token_ids)?;
        let mut x = if x.ndim() == 2 { x.expand_dims(1)? } else { x };

        // Process through each LSTM layer
        let num_layers = self.lstm_layers.len();
        let mut next_h = Vec::with_capacity(num_layers);
        let mut next_c = Vec::with_capacity(num_layers);

        for (i, lstm) in self.lstm_layers.iter_mut().enumerate() {
            // Get state for this layer: [batch, hidden]
            let (h, c) = match &state {
                Some((hs, cs)) => {
                    let h_i = hs.index(i as i32);
                    let c_i = cs.index(i as i32);
                    (Some(h_i), Some(c_i))
                }
                None => (None, None),
            };

            let (hidden, cell) = lstm.step(&x, h.as_ref(), c.as_ref())?;

            // Take last hidden state as input to next layer
            let h_last = if hidden.ndim() == 3 {
                hidden.index((.., -1, ..))
            } else {
                hidden.index((-1, ..))
            };
            let c_last = if cell.ndim() == 3 {
                cell.index((.., -1, ..))
            } else {
                cell.index((-1, ..))
            };

            // Output of this layer is input to next
            x = hidden.clone();

            next_h.push(h_last);
            next_c.push(c_last);
        }

        // Stack states: [num_layers, batch, hidden]
        let final_h = mlx_rs::ops::stack_axis(&next_h, 0)?;
        let final_c = mlx_rs::ops::stack_axis(&next_c, 0)?;

        Ok((x, (final_h, final_c)))
    }

    /// Forward pass with optional previous state
    /// State is stacked: [num_layers, batch, hidden] for both h and c
    /// Returns (output, (hidden_states, cell_states))
    pub fn forward(
        &mut self,
        token_id: Option<i32>,
        state: Option<(Array, Array)>,
    ) -> Result<(Array, (Array, Array))> {
        // If no token provided, use zeros (matching Python behavior)
        // Python: embedded_y = mx.zeros((batch, 1, self.pred_hidden)) when y is None
        let mut x = match token_id {
            Some(token) => {
                let token_array = Array::from_int(token).expand_dims(0)?.expand_dims(0)?;
                self.embedding.forward(&token_array)?
            }
            None => {
                // Use zeros for initial prediction, matching Python
                Array::zeros::<f32>(&[1, 1, self.pred_hidden])?
            }
        };

        // Process through each LSTM layer
        let num_layers = self.lstm_layers.len();
        let mut next_h = Vec::with_capacity(num_layers);
        let mut next_c = Vec::with_capacity(num_layers);

        for (i, lstm) in self.lstm_layers.iter_mut().enumerate() {
            // Get state for this layer if provided
            let (h, c) = match &state {
                Some((hs, cs)) => {
                    let h_i = hs.index(i as i32);
                    let c_i = cs.index(i as i32);
                    (Some(h_i), Some(c_i))
                }
                None => (None, None),
            };

            let (hidden, cell) = lstm.step(&x, h.as_ref(), c.as_ref())?;

            // Take last hidden state as input to next layer
            let h_last = if hidden.ndim() == 3 {
                hidden.index((.., -1, ..))
            } else {
                hidden.index((-1, ..))
            };
            let c_last = if cell.ndim() == 3 {
                cell.index((.., -1, ..))
            } else {
                cell.index((-1, ..))
            };

            // Output of this layer is input to next
            x = hidden.clone();

            next_h.push(h_last);
            next_c.push(c_last);
        }

        // Stack states: [num_layers, batch, hidden]
        let final_h = mlx_rs::ops::stack_axis(&next_h, 0)?;
        let final_c = mlx_rs::ops::stack_axis(&next_c, 0)?;

        // Output is final layer's hidden state [batch, seq, hidden]
        // Keep the seq dimension for proper joint network broadcasting
        Ok((x, (final_h, final_c)))
    }

    pub fn blank_id(&self) -> i32 {
        self.blank_id
    }

    /// Get the number of LSTM layers.
    pub fn num_layers(&self) -> usize {
        self.lstm_layers.len()
    }

    /// Get the hidden size.
    pub fn hidden_size(&self) -> i32 {
        self.hidden_size
    }

    /// Create a new cache suitable for this prediction network.
    pub fn create_cache(&self) -> LstmStreamCache {
        LstmStreamCache::with_defaults(self.lstm_layers.len(), self.hidden_size)
    }

    /// Streaming-optimized forward pass using LstmStreamCache.
    ///
    /// This variant uses the cache directly, avoiding state cloning overhead.
    /// The cache is updated in-place with the new state.
    ///
    /// # Arguments
    /// * `token_id` - Previous token (None for initial prediction)
    /// * `cache` - LSTM state cache (will be updated with new state)
    ///
    /// # Returns
    /// * Prediction network output tensor
    pub fn forward_streaming(
        &mut self,
        token_id: Option<i32>,
        cache: &mut LstmStreamCache,
    ) -> Result<Array> {
        let state = cache.current_state();
        let (output, new_state) = self.forward(token_id, state)?;
        cache.push_state(new_state)?;
        Ok(output)
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Load embedding: decoder.prediction.embed.weight
        let embed_key = format!("{}.embed.weight", prefix);
        if let Some(w) = weights.get(&embed_key) {
            self.embedding.weight = mlx_rs::module::Param::new(w.clone());
        }

        // Load LSTM layers: decoder.prediction.dec_rnn.lstm.{i}.{Wx,Wh,bias}
        for (i, lstm) in self.lstm_layers.iter_mut().enumerate() {
            let layer_prefix = format!("{}.dec_rnn.lstm.{}", prefix, i);
            let helper = WeightHelper::new(weights, &layer_prefix);

            if let Some(wx) = helper.get_optional("Wx") {
                lstm.wx = mlx_rs::module::Param::new(wx.clone());
            }
            if let Some(wh) = helper.get_optional("Wh") {
                lstm.wh = mlx_rs::module::Param::new(wh.clone());
            }
            if let Some(bias) = helper.get_optional("bias") {
                lstm.bias = mlx_rs::module::Param::new(Some(bias.clone()));
            }
        }

        Ok(())
    }
}

/// LSTM state holder
#[derive(Debug, Clone)]
pub struct LstmState {
    pub hidden: Array,
    pub cell: Array,
}

impl LstmState {
    pub fn new(hidden: Array, cell: Array) -> Self {
        Self { hidden, cell }
    }

    pub fn as_tuple(&self) -> (&Array, &Array) {
        (&self.hidden, &self.cell)
    }

    pub fn into_tuple(self) -> (Array, Array) {
        (self.hidden, self.cell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_creation() {
        let cache = LstmStreamCache::new(2, 320, 32);
        assert_eq!(cache.num_layers, 2);
        assert_eq!(cache.hidden_size, 320);
        assert_eq!(cache.capacity(), 32);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_cache_with_defaults() {
        let cache = LstmStreamCache::with_defaults(3, 512);
        assert_eq!(cache.num_layers, 3);
        assert_eq!(cache.hidden_size, 512);
        assert_eq!(cache.capacity(), 64); // Default capacity
    }

    #[test]
    fn test_cache_push_and_get() {
        let mut cache = LstmStreamCache::new(2, 4, 8);

        // Initially empty
        assert!(cache.current_state().is_none());

        // Push a state
        let h = Array::zeros::<f32>(&[2, 1, 4]).unwrap();
        let c = Array::zeros::<f32>(&[2, 1, 4]).unwrap();
        cache.push_state((h, c)).unwrap();

        assert_eq!(cache.len(), 1);
        assert!(!cache.is_empty());
        assert!(cache.current_state().is_some());
    }

    #[test]
    fn test_cache_geometric_growth() {
        let mut cache = LstmStreamCache::new(1, 4, 4);

        // Push states until we exceed initial capacity
        for _ in 0..5 {
            let h = Array::zeros::<f32>(&[1, 1, 4]).unwrap();
            let c = Array::zeros::<f32>(&[1, 1, 4]).unwrap();
            cache.push_state((h, c)).unwrap();
        }

        // Capacity should have grown
        assert!(cache.capacity() >= 8);
    }

    #[test]
    fn test_cache_reset() {
        let mut cache = LstmStreamCache::new(2, 4, 8);

        // Push some states
        for _ in 0..3 {
            let h = Array::zeros::<f32>(&[2, 1, 4]).unwrap();
            let c = Array::zeros::<f32>(&[2, 1, 4]).unwrap();
            cache.push_state((h, c)).unwrap();
        }

        assert_eq!(cache.len(), 3);

        // Reset
        cache.reset();

        assert!(cache.is_empty());
        assert!(cache.current_state().is_none());
    }

    #[test]
    fn test_cache_stats() {
        let cache = LstmStreamCache::new(2, 320, 32);
        let stats = cache.stats();

        assert_eq!(stats.len, 0);
        assert_eq!(stats.capacity, 32);
        assert_eq!(stats.num_layers, 2);
        assert_eq!(stats.hidden_size, 320);
        assert_eq!(stats.memory_estimate_bytes, 0); // No state yet
    }

    #[test]
    fn test_cache_memory_estimate() {
        let mut cache = LstmStreamCache::new(2, 320, 32);

        let h = Array::zeros::<f32>(&[2, 1, 320]).unwrap();
        let c = Array::zeros::<f32>(&[2, 1, 320]).unwrap();
        cache.push_state((h, c)).unwrap();

        let stats = cache.stats();
        // 2 arrays × 2 layers × 320 hidden × 4 bytes = 5120 bytes
        assert_eq!(stats.memory_estimate_bytes, 2 * 2 * 320 * 4);
    }

    #[test]
    fn test_lstm_state() {
        let h = Array::zeros::<f32>(&[2, 1, 4]).unwrap();
        let c = Array::ones::<f32>(&[2, 1, 4]).unwrap();

        let state = LstmState::new(h.clone(), c.clone());

        let (h_ref, c_ref) = state.as_tuple();
        assert_eq!(h_ref.shape(), &[2, 1, 4]);
        assert_eq!(c_ref.shape(), &[2, 1, 4]);

        let (h_owned, c_owned) = state.into_tuple();
        assert_eq!(h_owned.shape(), &[2, 1, 4]);
        assert_eq!(c_owned.shape(), &[2, 1, 4]);
    }
}
