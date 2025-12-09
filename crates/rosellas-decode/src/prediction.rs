use mlx_rs::{builder::Builder, module::Module, nn, ops::indexing::IndexOp, Array, Dtype};
use rosellas_core::{DecoderConfig, Result, WeightHelper, WeightMap};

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

        let blank_id = if config.blank_as_pad { 0 } else { vocab_size - 1 };

        Ok(Self {
            embedding,
            lstm_layers,
            pred_hidden: pred_config.pred_hidden,
            hidden_size,
            blank_id,
        })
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
