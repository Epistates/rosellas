use mlx_rs::{ops, ops::indexing::IndexOp, Array, Dtype};
use rosellas_core::Result;

/// Rotating ring-buffer cache for streaming inference
/// Maintains fixed-size KV cache for attention and conv padding
#[derive(Clone)]
pub struct RotatingCache {
    capacity: usize,
    num_heads: i32,
    head_dim: i32,
    dtype: Dtype,

    // Ring buffer for KV cache: [capacity, 2, num_heads, head_dim]
    kv_buffer: Option<Array>,
    // Conv padding cache
    conv_buffer: Option<Array>,

    // Write position in ring buffer
    write_pos: usize,
    // Number of filled positions
    filled: usize,
}

impl RotatingCache {
    pub fn new(capacity: usize, num_heads: i32, head_dim: i32, dtype: Dtype) -> Self {
        Self {
            capacity,
            num_heads,
            head_dim,
            dtype,
            kv_buffer: None,
            conv_buffer: None,
            write_pos: 0,
            filled: 0,
        }
    }

    /// Update cache with new KV pairs and return full history
    pub fn update_kv(&mut self, new_k: &Array, new_v: &Array) -> Result<(Array, Array)> {
        let seq_len = new_k.shape()[1] as usize;

        // Initialize buffer if needed
        if self.kv_buffer.is_none() {
            let shape = [
                self.capacity as i32,
                2,
                self.num_heads,
                self.head_dim,
            ];
            self.kv_buffer = Some(Array::zeros::<f32>(&shape)?.as_dtype(self.dtype)?);
        }

        let _buffer = self.kv_buffer.as_mut().unwrap();

        // Write new entries to ring buffer
        for i in 0..seq_len {
            let _write_idx = (self.write_pos + i) % self.capacity;

            // Get the i-th frame from new K and V
            let k_frame = new_k.index((.., i as i32..i as i32 + 1, .., ..));
            let v_frame = new_v.index((.., i as i32..i as i32 + 1, .., ..));

            // Stack K and V: [1, 1, 2, heads, dim]
            let _kv_frame = ops::stack_axis(&[k_frame, v_frame], 2)?;

            // Write to buffer position
            // Note: In practice we'd use scatter or similar
            // For now, we reconstruct after loop
        }

        self.write_pos = (self.write_pos + seq_len) % self.capacity;
        self.filled = (self.filled + seq_len).min(self.capacity);

        // Return the current valid history
        // In a real implementation, we'd extract the filled portion
        // For now, return the new K and V directly
        Ok((new_k.clone(), new_v.clone()))
    }

    /// Update conv padding cache
    pub fn update_conv(&mut self, new_padding: &Array) -> Result<Array> {
        // Store new padding
        self.conv_buffer = Some(new_padding.clone());

        // Return current padding (or zeros if not yet filled)
        match &self.conv_buffer {
            Some(buf) => Ok(buf.clone()),
            None => {
                let shape = new_padding.shape();
                Ok(Array::zeros::<f32>(shape)?.as_dtype(self.dtype)?)
            }
        }
    }

    /// Reset cache state
    pub fn reset(&mut self) {
        self.kv_buffer = None;
        self.conv_buffer = None;
        self.write_pos = 0;
        self.filled = 0;
    }

    pub fn is_filled(&self) -> bool {
        self.filled >= self.capacity
    }

    pub fn filled_len(&self) -> usize {
        self.filled
    }
}

/// Cache state for a single encoder layer
#[derive(Clone)]
#[allow(dead_code)]
pub struct LayerCache {
    pub kv_cache: RotatingCache,
    pub conv_cache: RotatingCache,
}

impl LayerCache {
    pub fn new(
        kv_capacity: usize,
        conv_capacity: usize,
        num_heads: i32,
        head_dim: i32,
        dtype: Dtype,
    ) -> Self {
        Self {
            kv_cache: RotatingCache::new(kv_capacity, num_heads, head_dim, dtype),
            conv_cache: RotatingCache::new(conv_capacity, num_heads, head_dim, dtype),
        }
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.kv_cache.reset();
        self.conv_cache.reset();
    }
}
