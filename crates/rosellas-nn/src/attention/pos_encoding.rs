use mlx_rs::{Array, Dtype, ops, ops::indexing::take_axis};
use rosellas_core::Result;

/// Relative Positional Encoding matching NeMo/parakeet-mlx
pub struct RelativePositionalEncoding {
    d_model: i32,
    max_len: i32,
    scale: f32,
    pe: Array,
}

impl RelativePositionalEncoding {
    pub fn new(d_model: i32, max_len: i32, dtype: Dtype) -> Result<Self> {
        // Generate PE for positions from (max_len-1) down to -(max_len-1)
        // Total length: 2 * max_len - 1
        let pe = generate_relative_pe(d_model, max_len, dtype)?;
        let scale = (d_model as f32).sqrt();

        Ok(Self {
            d_model,
            max_len,
            scale,
            pe,
        })
    }

    pub fn forward(&self, seq_len: i32) -> Result<(Array, Array)> {
        // Scale input (this is done on x in Python, we return scale factor)
        // Return positional encodings for range [-seq_len+1, seq_len-1]
        // which is 2*seq_len - 1 positions

        let buffer_len = self.pe.shape()[0];
        let center = buffer_len / 2;

        // Calculate slice indices centered around middle of buffer
        let start = (center - (seq_len - 1)).max(0);
        let end = (center + seq_len).min(buffer_len);

        let actual_len = end - start;

        // Use take for slicing
        let indices: Vec<i32> = (start..end).collect();
        let idx_array = Array::from_slice(&indices, &[actual_len]);
        let pos_emb = take_axis(&self.pe, &idx_array, 0)?;

        // Add batch dimension: [1, seq, d_model]
        let pos_emb = pos_emb.expand_dims(0)?;

        Ok((pos_emb, Array::from_f32(self.scale)))
    }

    pub fn d_model(&self) -> i32 {
        self.d_model
    }

    pub fn max_len(&self) -> i32 {
        self.max_len
    }
}

/// Generate sinusoidal positional encodings for relative positions
/// Positions range from (max_len-1) down to -(max_len-1)
/// Note: Always generates float32 to match Python parakeet-mlx
fn generate_relative_pe(d_model: i32, max_len: i32, _dtype: Dtype) -> Result<Array> {
    let total_len = 2 * max_len - 1;

    // Positions from (max_len-1) down to -(max_len-1)
    let positions: Vec<f32> = ((-(max_len - 1))..=(max_len - 1))
        .rev()
        .map(|i| i as f32)
        .collect();
    let pos_array = Array::from_slice(&positions, &[total_len, 1]);

    let half_dim = d_model / 2;
    let div_term: Vec<f32> = (0..half_dim)
        .map(|i| (-(i as f32 * 2.0) * (10000.0f32.ln()) / d_model as f32).exp())
        .collect();
    let div_array = Array::from_slice(&div_term, &[1, half_dim]);

    let angles = ops::multiply(&pos_array, &div_array)?;

    let sin_vals = ops::sin(&angles)?;
    let cos_vals = ops::cos(&angles)?;

    // Interleave sin and cos (sin at even indices, cos at odd)
    // Shape: [total_len, d_model]
    // Note: Keep in float32 to match Python parakeet-mlx
    let pe = interleave_sin_cos(&sin_vals, &cos_vals)?;

    Ok(pe)
}

/// Interleave sin and cos values: [sin0, cos0, sin1, cos1, ...]
fn interleave_sin_cos(sin_vals: &Array, cos_vals: &Array) -> Result<Array> {
    let shape = sin_vals.shape();
    let seq_len = shape[0];
    let half_dim = shape[1];

    // Stack along last axis then reshape to interleave
    let stacked = ops::stack_axis(&[sin_vals.clone(), cos_vals.clone()], -1)?;
    // stacked shape: [seq_len, half_dim, 2]

    // Reshape to [seq_len, d_model]
    Ok(stacked.reshape(&[seq_len, half_dim * 2])?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Dtype;

    #[test]
    fn test_pe_shape() {
        let pe = RelativePositionalEncoding::new(256, 5000, Dtype::Float32).unwrap();
        let (result, _scale) = pe.forward(100).unwrap();
        // For seq_len=100, we need positions from -99 to 99, which is 199 positions
        assert_eq!(result.shape()[1], 199); // 2*100 - 1
        assert_eq!(result.shape()[2], 256); // d_model
    }

    #[test]
    fn test_pe_buffer_size() {
        let pe = RelativePositionalEncoding::new(256, 100, Dtype::Float32).unwrap();
        // Buffer should be 2*max_len - 1 = 199
        assert_eq!(pe.pe.shape()[0], 199);
    }
}
