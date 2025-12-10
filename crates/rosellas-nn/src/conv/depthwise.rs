use mlx_rs::{ops, ops::indexing::IndexOp, Array};
use rosellas_core::{Result, WeightHelper, WeightMap};

/// Depthwise separable 1D convolution
/// Operates in NLC format (batch, length, channels)
///
/// Supports both standard (symmetric padding) and causal (left-only padding) modes.
pub struct DepthwiseConv1d {
    channels: i32,
    kernel_size: i32,
    padding: i32,
    // Weight shape: [out_channels, kernel_size, in_channels/groups] = [channels, kernel, 1] for depthwise
    depthwise_weight: Array,
    depthwise_bias: Option<Array>,
}

impl DepthwiseConv1d {
    pub fn new(channels: i32, kernel_size: i32, padding: i32) -> Result<Self> {
        // For depthwise conv: groups = channels, so in_channels_per_group = 1
        // Weight shape: [out_channels, kernel_size, 1]
        let depthwise_weight =
            Array::zeros::<f32>(&[channels, kernel_size, 1])?;

        Ok(Self {
            channels,
            kernel_size,
            padding,
            depthwise_weight,
            depthwise_bias: None,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        // Input: [batch, seq, channels] (NLC format)
        // Conv1d expects NLC format - no transpose needed

        // Apply depthwise convolution with groups=channels
        // Padding is handled by the padding parameter
        let output = ops::conv1d(
            x,
            &self.depthwise_weight,
            1,              // stride
            self.padding,   // padding
            1,              // dilation
            self.channels,  // groups = channels for depthwise
        )?;

        // Add bias if present
        let output = if let Some(ref bias) = self.depthwise_bias {
            // bias shape: [channels], broadcast to [batch, seq, channels]
            ops::add(&output, bias)?
        } else {
            output
        };

        Ok(output)
    }

    /// Causal forward pass for streaming inference.
    ///
    /// Uses cache to maintain left padding state across chunks.
    /// Unlike standard forward which uses symmetric padding, this uses
    /// left-only padding (causal) to ensure no future information leaks.
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch, seq, channels] (NLC format)
    /// * `cache` - Optional cache from previous chunk [batch, channels, kernel_size-1] (NCL format)
    ///
    /// # Returns
    /// * Output tensor [batch, seq, channels]
    /// * Updated cache for next chunk [batch, channels, kernel_size-1]
    pub fn forward_causal(
        &self,
        x: &Array,
        cache: Option<&Array>,
    ) -> Result<(Array, Array)> {
        // Causal padding: only pad left side
        let pad_left = self.kernel_size - 1;

        // Transpose input to NCL for concatenation with cache
        let x_ncl = x.transpose_axes(&[0, 2, 1])?;
        let seq_len = x_ncl.shape()[2];

        // Apply left padding from cache or zeros
        let x_padded_ncl = match cache {
            Some(c) => {
                // Concatenate cache (left padding) with new input
                ops::concatenate_axis(&[c, &x_ncl], 2)?
            }
            None => {
                // First chunk: zero-pad the left side
                let batch = x_ncl.shape()[0];
                let channels = x_ncl.shape()[1];
                let zeros = Array::zeros::<f32>(&[batch, channels, pad_left])?
                    .as_dtype(x.dtype())?;
                ops::concatenate_axis(&[&zeros, &x_ncl], 2)?
            }
        };

        // Transpose back to NLC for conv
        let x_padded = x_padded_ncl.transpose_axes(&[0, 2, 1])?;

        // Apply conv with NO padding (we already handled it)
        let output = ops::conv1d(
            &x_padded,
            &self.depthwise_weight,
            1,              // stride
            0,              // padding = 0 (we handle it manually)
            1,              // dilation
            self.channels,  // groups = channels for depthwise
        )?;

        // Add bias if present
        let output = if let Some(ref bias) = self.depthwise_bias {
            ops::add(&output, bias)?
        } else {
            output
        };

        // Update cache: keep last (kernel_size - 1) frames of INPUT
        // This ensures proper overlap for next chunk
        let new_cache = if seq_len >= pad_left {
            let start = seq_len - pad_left;
            x_ncl.index((.., .., start as i32..))
        } else {
            // Input shorter than cache: prepend from old cache if available
            match cache {
                Some(c) => {
                    // Combine old cache with new input, keep last pad_left
                    let combined = ops::concatenate_axis(&[c, &x_ncl], 2)?;
                    let combined_len = combined.shape()[2];
                    if combined_len >= pad_left {
                        let start = combined_len - pad_left;
                        combined.index((.., .., start as i32..))
                    } else {
                        combined
                    }
                }
                None => {
                    // Not enough data, pad with zeros on left
                    let batch = x_ncl.shape()[0];
                    let channels = x_ncl.shape()[1];
                    let zeros_needed = pad_left - seq_len;
                    let zeros = Array::zeros::<f32>(&[batch, channels, zeros_needed])?
                        .as_dtype(x.dtype())?;
                    ops::concatenate_axis(&[&zeros, &x_ncl], 2)?
                }
            }
        };

        Ok((output, new_cache))
    }

    /// Get kernel size (for cache sizing).
    pub fn kernel_size(&self) -> i32 {
        self.kernel_size
    }

    /// Get required cache size (kernel_size - 1).
    pub fn cache_size(&self) -> i32 {
        self.kernel_size - 1
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        let helper = WeightHelper::new(weights, prefix);

        if let Some(w) = helper.get_optional("weight") {
            // Safetensors already stores weights in correct format [out, kernel, in_per_group]
            // No transpose needed
            self.depthwise_weight = w.clone();
        }
        if let Some(b) = helper.get_optional("bias") {
            self.depthwise_bias = Some(b.clone());
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Dtype;

    #[test]
    fn test_causal_forward_basic() {
        let conv = DepthwiseConv1d::new(4, 3, 1).unwrap();

        // Input: [batch=1, seq=5, channels=4]
        let x = Array::ones::<f32>(&[1, 5, 4]).unwrap();

        // First chunk: no cache
        let (out, cache) = conv.forward_causal(&x, None).unwrap();

        // Output should preserve sequence length (causal padding)
        assert_eq!(out.shape()[1], 5);

        // Cache should be [batch, channels, kernel_size-1] = [1, 4, 2]
        assert_eq!(cache.shape(), &[1, 4, 2]);
    }

    #[test]
    fn test_causal_forward_with_cache() {
        let conv = DepthwiseConv1d::new(4, 3, 1).unwrap();

        // Process two chunks
        let x1 = Array::ones::<f32>(&[1, 5, 4]).unwrap();
        let (out1, cache1) = conv.forward_causal(&x1, None).unwrap();

        let x2 = Array::ones::<f32>(&[1, 5, 4]).unwrap();
        let (out2, _cache2) = conv.forward_causal(&x2, Some(&cache1)).unwrap();

        // Both outputs should have same shape
        assert_eq!(out1.shape(), out2.shape());
    }

    #[test]
    fn test_cache_size() {
        let conv = DepthwiseConv1d::new(8, 31, 15).unwrap();
        assert_eq!(conv.kernel_size(), 31);
        assert_eq!(conv.cache_size(), 30);
    }
}
