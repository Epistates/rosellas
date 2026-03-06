use mlx_rs::{builder::Builder, module::Module, nn, ops, ops::indexing::IndexOp, Array, Dtype};
use rosellas_core::{ConformerConfig, Result, WeightMap};

use crate::streaming::SubsamplingCache;

/// Depthwise striding subsampling (DwStridingSubsampling)
/// Uses Conv2d to reduce both time and frequency dimensions
/// Matches NeMo/parakeet-mlx implementation
pub struct Subsampling {
    factor: i32,
    kernel_size: i32,
    stride: i32,
    /// Standard padding (symmetric) for non-causal mode
    padding: i32,
    /// Use causal (asymmetric) padding for streaming
    causal: bool,
    /// Left padding for causal mode
    left_padding: i32,
    /// Right padding for causal mode
    right_padding: i32,
    #[allow(dead_code)]
    conv_channels: i32,
    #[allow(dead_code)]
    final_freq_dim: i32,
    #[allow(dead_code)]
    dtype: Dtype,

    // First conv: 1 -> conv_channels
    first_conv: nn::Conv2d,

    // Subsequent depthwise separable conv pairs
    // Each pair: depthwise Conv2d (groups=channels) + pointwise Conv2d (1x1)
    depthwise_convs: Vec<nn::Conv2d>,
    pointwise_convs: Vec<nn::Conv2d>,

    // Final projection to d_model
    out_proj: nn::Linear,
}

impl Subsampling {
    pub fn new(config: &ConformerConfig, dtype: Dtype) -> Result<Self> {
        let factor = config.subsampling_factor;
        let num_conv_stages = (factor as f64).log2() as usize;
        let conv_channels = config.subsampling_conv_channels;
        let kernel_size = 3;
        let stride = 2;
        let causal = config.causal_downsampling;

        // For causal padding (streaming models), we use asymmetric padding
        // to look back more than forward: left_pad = kernel_size - 1, right_pad = kernel_size // 2
        // This matches NeMo's CausalConv2D behavior for kernel=3: left=2, right=1
        let (left_padding, right_padding, padding) = if causal {
            // NeMo uses: left_padding = kernel_size - 1, right_padding = kernel_size - stride
            // For kernel=3, stride=2: left=2, right=1
            let left_pad = kernel_size - 1;
            let right_pad = kernel_size - stride;
            (left_pad, right_pad, 0) // No symmetric padding, we'll pad manually
        } else {
            // Standard symmetric padding
            (1, 1, 1)
        };

        // Calculate final frequency dimension after all convolutions
        // For causal mode, total padding = left + right = kernel_size - 1 + kernel_size - stride
        // = 2*kernel_size - stride - 1 = 2*3 - 2 - 1 = 3
        let mut final_freq_dim = config.feat_in;
        for _ in 0..num_conv_stages {
            let total_padding = if causal {
                left_padding + right_padding
            } else {
                2 * padding
            };
            final_freq_dim = (final_freq_dim + total_padding - kernel_size) / stride + 1;
        }

        // First conv: 1 channel -> conv_channels
        // Conv2d weight shape: [out_channels, kH, kW, in_channels]
        // For causal mode, we set padding=0 and manually pad before forward
        let conv_padding = if causal { 0 } else { padding };
        let first_conv = nn::Conv2dBuilder::new(1, conv_channels, kernel_size)
            .stride(stride)
            .padding(conv_padding)
            .build()?;

        // Subsequent layers: depthwise separable convolutions
        let mut depthwise_convs = Vec::with_capacity(num_conv_stages - 1);
        let mut pointwise_convs = Vec::with_capacity(num_conv_stages - 1);

        for _ in 1..num_conv_stages {
            // Depthwise conv: groups = in_channels = out_channels
            // For depthwise conv, each group processes 1 channel, so we pass
            // input_channels=1 to get correct weight shape [out, kH, kW, 1]
            let depthwise = nn::Conv2dBuilder::new(1, conv_channels, kernel_size)
                .stride(stride)
                .padding(conv_padding)
                .groups(conv_channels)
                .build()?;
            depthwise_convs.push(depthwise);

            // Pointwise conv (1x1): mix channels
            let pointwise = nn::Conv2dBuilder::new(conv_channels, conv_channels, 1)
                .stride(1)
                .padding(0)
                .build()?;
            pointwise_convs.push(pointwise);
        }

        // Final projection: (conv_channels * final_freq_dim) -> d_model
        let out_proj =
            nn::LinearBuilder::new(conv_channels * final_freq_dim, config.d_model).build()?;

        Ok(Self {
            factor,
            kernel_size,
            stride,
            padding,
            causal,
            left_padding,
            right_padding,
            conv_channels,
            final_freq_dim,
            dtype,
            first_conv,
            depthwise_convs,
            pointwise_convs,
            out_proj,
        })
    }

    /// Apply causal padding to 4D tensor [batch, H, W, C] (NHWC format).
    /// Pads both H and W dimensions with the same left/right padding.
    fn apply_causal_padding(x: &Array, left: i32, right: i32) -> Result<Array> {
        // In NHWC format: [batch, H, W, C]
        // We pad H (dim 1) and W (dim 2) with left_padding on left, right_padding on right
        // widths format: [(low_0, high_0), (low_1, high_1), ...]
        let widths: [(i32, i32); 4] = [
            (0, 0),         // batch: no padding
            (left, right),  // H (time): causal padding
            (left, right),  // W (freq): causal padding
            (0, 0),         // C (channels): no padding
        ];
        Ok(ops::pad(x, &widths, None, None)?)
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        // Input: [batch, seq, feat_in]

        // Expand to add channel dim: [batch, seq, feat_in, 1] (NHWC format)
        let mut x = ops::expand_dims(x, -1)?;

        // Store padding params for use in loop
        let (causal, left_pad, right_pad) = (self.causal, self.left_padding, self.right_padding);

        // Apply causal padding if needed (for streaming models)
        if causal {
            x = Self::apply_causal_padding(&x, left_pad, right_pad)?;
        }

        // First conv + ReLU
        x = self.first_conv.forward(&x)?;
        x = nn::relu(&x)?;

        // Subsequent depthwise separable convs
        for (dw, pw) in self
            .depthwise_convs
            .iter_mut()
            .zip(self.pointwise_convs.iter_mut())
        {
            // Apply causal padding before each strided depthwise conv
            if causal {
                x = Self::apply_causal_padding(&x, left_pad, right_pad)?;
            }
            x = dw.forward(&x)?;
            x = pw.forward(&x)?;
            x = nn::relu(&x)?;
        }

        // x is [B, T, F, C] in memory (NHWC format from our conv layers)
        // We need to flatten to [B, T, C*F] where element [b,t,c*F+f] = input[b,t,f,c]
        //
        // Simply using transpose + reshape doesn't work in MLX because:
        // - transpose creates a VIEW with different logical indices but same memory
        // - reshape on a non-contiguous array doesn't copy data
        // - The underlying memory order is preserved, not the logical order
        //
        // Solution: Use explicit gather to reorder elements correctly.
        // Current flat order per timestep (F*C): [f0c0, f0c1, ..., f0c255, f1c0, ..., fFcC]
        // Desired flat order per timestep (C*F): [c0f0, c0f1, ..., c0fF, c1f0, ..., cCfF]
        // Permutation: to get output[c*F+f], read from input[f*C+c]

        let shape = x.shape();
        let batch = shape[0];
        let seq_out = shape[1];
        let freq_dim = shape[2];    // F (17 after subsampling)
        let channels = shape[3];    // C (256)

        // Our conv layers output [B, T, F, C] but NeMo expects [C*F] flattened order.
        // We need: output[b,t,c*F+f] = input[b,t,f,c]
        //
        // The challenge: MLX reshape/transpose create views with different strides,
        // but don't actually copy data. We need to force a true contiguous copy.
        //
        // Solution: Convert x from [B,T,F,C] to [B*T,F,C], transpose to [B*T,C,F],
        // then use astype conversion to force a physical copy before final reshape.

        mlx_rs::transforms::eval([&x])?;

        // Reshape to [B*T, F, C]
        let x_btfc = x.reshape(&[batch * seq_out, freq_dim, channels])?;

        // Transpose to [B*T, C, F]
        let x_btcf = x_btfc.transpose_axes(&[0, 2, 1])?;

        // Force a physical copy by converting dtype and back
        // This ensures the transposed view becomes a contiguous array
        let x_btcf = x_btcf.as_dtype(mlx_rs::Dtype::Float32)?;
        mlx_rs::transforms::eval([&x_btcf])?;

        // Convert back to original dtype if needed
        let x_btcf = x_btcf.as_dtype(x.dtype())?;
        mlx_rs::transforms::eval([&x_btcf])?;

        // Reshape to [B*T, C*F]
        let x_flat = x_btcf.reshape(&[batch * seq_out, channels * freq_dim])?;
        mlx_rs::transforms::eval([&x_flat])?;

        // Reshape to [B, T, C*F]
        let x = x_flat.reshape(&[batch, seq_out, -1])?;

        // Check if we need to pad to match out_proj input size
        // NeMo may use ceiling-based output calculation, producing different dimensions
        let expected_in = self.out_proj.weight.shape()[1];
        let actual_in = x.shape()[2];

        let x = if actual_in < expected_in {
            // Pad with zeros to match expected input size
            let pad_size = expected_in - actual_in;
            let padding = Array::zeros::<f32>(&[batch, seq_out, pad_size])?
                .as_dtype(x.dtype())?;
            ops::concatenate_axis(&[x, padding], 2)?
        } else {
            x
        };

        // Project to d_model
        // Note: Keep output in input dtype (float32) to match Python parakeet-mlx
        // Python MLX keeps computation in float32 even with bfloat16 weights
        let out = self.out_proj.forward(&x)?;

        Ok(out)
    }

    pub fn output_length(&self, input_length: i32) -> i32 {
        let mut length = input_length;
        let num_stages = (self.factor as f64).log2() as i32;
        let total_padding = if self.causal {
            self.left_padding + self.right_padding
        } else {
            2 * self.padding
        };
        for _ in 0..num_stages {
            length = (length + total_padding - self.kernel_size) / self.stride + 1;
        }
        length
    }

    /// Streaming forward pass with frame buffering.
    ///
    /// For streaming, we need to handle the fact that strided convolution
    /// may leave incomplete frames at the end of each chunk. We buffer
    /// these for the next chunk.
    ///
    /// # Arguments
    /// * `x` - Input mel frames [batch, seq, feat_in]
    /// * `cache` - Subsampling cache containing frame buffer
    ///
    /// # Returns
    /// * Output [batch, out_seq, d_model]
    /// * Number of output frames produced
    pub fn forward_streaming(
        &mut self,
        x: &Array,
        cache: &mut SubsamplingCache,
    ) -> Result<(Array, i32)> {
        let batch = x.shape()[0];

        // Prepend buffered frames from previous chunk
        let x = match &cache.frame_buffer {
            Some(buf) => ops::concatenate_axis(&[buf, x], 1)?,
            None => x.clone(),
        };

        let total_frames = x.shape()[1];

        // Calculate how many complete output frames we can produce
        // Each conv stage has stride=2, so total stride = 2^num_stages = factor
        // Output frames = (input_frames - kernel_size + 2*padding) / stride + 1
        // For multiple stages, we need to account for cumulative reduction
        let min_frames_needed = self.min_frames_for_output();

        if total_frames < min_frames_needed {
            // Not enough frames yet, buffer everything
            let dtype = x.dtype();
            cache.frame_buffer = Some(x);
            cache.processed_mel_frames += 0;
            // Return empty output
            let empty = Array::zeros::<f32>(&[batch, 0, self.out_proj.weight.shape()[0]])?
                .as_dtype(dtype)?;
            return Ok((empty, 0));
        }

        // Calculate how many frames to process (must be aligned to produce complete outputs)
        let frames_to_process = self.aligned_frames(total_frames);
        let frames_to_buffer = total_frames - frames_to_process;

        // Split input into processable and bufferable parts
        let (process_x, buffer_x) = if frames_to_buffer > 0 {
            let process = x.index((.., ..frames_to_process, ..));
            let buffer = x.index((.., frames_to_process.., ..));
            (process, Some(buffer))
        } else {
            (x, None)
        };

        // Update buffer for next chunk
        cache.frame_buffer = buffer_x;

        // Process the aligned frames through subsampling
        // Input: [batch, seq, feat_in]
        // Expand to add channel dim: [batch, seq, feat_in, 1] (NHWC format)
        let mut x = ops::expand_dims(&process_x, -1)?;

        // Apply causal padding if needed (must match batch forward path)
        let (causal, left_pad, right_pad) = (self.causal, self.left_padding, self.right_padding);
        if causal {
            x = Self::apply_causal_padding(&x, left_pad, right_pad)?;
        }

        // First conv + ReLU
        x = self.first_conv.forward(&x)?;
        x = nn::relu(&x)?;

        // Subsequent depthwise separable convs
        for (dw, pw) in self
            .depthwise_convs
            .iter_mut()
            .zip(self.pointwise_convs.iter_mut())
        {
            if causal {
                x = Self::apply_causal_padding(&x, left_pad, right_pad)?;
            }
            x = dw.forward(&x)?;
            x = pw.forward(&x)?;
            x = nn::relu(&x)?;
        }

        // x is [B, T, F, C] in memory (NHWC format from our conv layers)
        // We need to flatten to [B, T, C*F] where element [b,t,c*F+f] = input[b,t,f,c]
        //
        // Simply using transpose + reshape doesn't work in MLX because:
        // - transpose creates a VIEW with different logical indices but same memory
        // - reshape on a non-contiguous array doesn't copy data
        //
        // Solution: Use explicit gather to reorder elements correctly.
        let shape = x.shape();
        let batch = shape[0];
        let seq_out = shape[1];
        let freq_dim = shape[2];    // F (after subsampling)
        let channels = shape[3];    // C (256)

        // Our conv layers output [B, T, F, C] but NeMo expects [C*F] flattened order.
        // Transpose axes and force physical copy via astype conversion.
        mlx_rs::transforms::eval([&x])?;

        // Reshape to [B*T, F, C]
        let x_btfc = x.reshape(&[batch * seq_out, freq_dim, channels])?;

        // Transpose to [B*T, C, F]
        let x_btcf = x_btfc.transpose_axes(&[0, 2, 1])?;

        // Force physical copy via dtype conversion
        let x_btcf = x_btcf.as_dtype(mlx_rs::Dtype::Float32)?;
        mlx_rs::transforms::eval([&x_btcf])?;
        let x_btcf = x_btcf.as_dtype(x.dtype())?;
        mlx_rs::transforms::eval([&x_btcf])?;

        // Reshape to [B, T, C*F]
        let x_flat = x_btcf.reshape(&[batch * seq_out, channels * freq_dim])?;
        mlx_rs::transforms::eval([&x_flat])?;
        let x = x_flat.reshape(&[batch, seq_out, -1])?;

        // Check if we need to pad to match out_proj input size
        // NeMo uses ceiling-based output calculation which differs from floor-based
        let expected_in = self.out_proj.weight.shape()[1];
        let actual_in = x.shape()[2];

        let x = if actual_in < expected_in {
            // Pad with zeros to match expected input size
            let pad_size = expected_in - actual_in;
            let padding = Array::zeros::<f32>(&[batch, seq_out, pad_size])?
                .as_dtype(x.dtype())?;
            ops::concatenate_axis(&[x, padding], 2)?
        } else {
            x
        };

        // Project to d_model
        let out = self.out_proj.forward(&x)?;

        cache.processed_mel_frames += frames_to_process;

        Ok((out, seq_out))
    }

    /// Minimum frames needed to produce at least one output.
    fn min_frames_for_output(&self) -> i32 {
        // For each conv stage with kernel=3, stride=2, padding=1:
        // out = (in + 2*1 - 3) / 2 + 1 = (in - 1) / 2 + 1
        // For out >= 1: in >= 1
        // But for multiple stages, we need more
        // With 2 stages (factor=4): need at least 4 input frames for 1 output
        self.factor
    }

    /// Align frame count to produce complete outputs.
    ///
    /// Returns the number of frames that will produce complete outputs
    /// (no partial outputs that would be lost).
    fn aligned_frames(&self, total_frames: i32) -> i32 {
        // Each stage reduces by stride=2 with padding
        // To ensure we produce complete outputs, we want:
        // out_frames = self.output_length(in_frames) >= 1
        // And we want to use as many frames as possible while staying aligned

        // Simple approach: use all frames that produce at least 1 output
        // The convolution will handle padding naturally
        let out_len = self.output_length(total_frames);
        if out_len < 1 {
            0
        } else {
            // Calculate the input frames that correspond to out_len outputs
            // This is the inverse of output_length, but we can just use total_frames
            // since padding handles edge cases
            total_frames
        }
    }

    /// Create a new streaming cache for this subsampling layer.
    pub fn create_cache(&self) -> SubsamplingCache {
        let num_stages = (self.factor as f64).log2() as usize;
        SubsamplingCache::new(num_stages)
    }

    /// Get the subsampling factor.
    pub fn factor(&self) -> i32 {
        self.factor
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Weight names from parakeet-mlx safetensors:
        // encoder.pre_encode.conv.0.weight - first Conv2d
        // ...

        // Load first conv
        let conv_prefix = format!("{}.pre_encode.conv", prefix);

        let key = format!("{}.0.weight", conv_prefix);
        if let Some(w) = weights.get(&key) {
            // Safetensors stores weights in MLX format [out, kH, kW, in] (OHWI)
            self.first_conv.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = weights.get(&format!("{}.0.bias", conv_prefix)) {
            self.first_conv.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        // Load depthwise and pointwise convs
        // Python indices: [1]=ReLU, [2]=dw0, [3]=pw0, [4]=ReLU, [5]=dw1, [6]=pw1, [7]=ReLU
        let dw_indices = [2, 5]; // depthwise conv indices in Python list
        let pw_indices = [3, 6]; // pointwise conv indices in Python list

        for (i, (dw, pw)) in self
            .depthwise_convs
            .iter_mut()
            .zip(self.pointwise_convs.iter_mut())
            .enumerate()
        {
            let dw_idx = dw_indices.get(i).copied().unwrap_or(2 + i * 3);
            let pw_idx = pw_indices.get(i).copied().unwrap_or(3 + i * 3);

            let dw_key = format!("{}.{}.weight", conv_prefix, dw_idx);
            if let Some(w) = weights.get(&dw_key) {
                dw.weight = mlx_rs::module::Param::new(w.clone());
            }
            if let Some(b) = weights.get(&format!("{}.{}.bias", conv_prefix, dw_idx)) {
                dw.bias = mlx_rs::module::Param::new(Some(b.clone()));
            }

            let pw_key = format!("{}.{}.weight", conv_prefix, pw_idx);
            if let Some(w) = weights.get(&pw_key) {
                pw.weight = mlx_rs::module::Param::new(w.clone());
            }
            if let Some(b) = weights.get(&format!("{}.{}.bias", conv_prefix, pw_idx)) {
                pw.bias = mlx_rs::module::Param::new(Some(b.clone()));
            }
        }

        // Load output projection
        let out_prefix = format!("{}.pre_encode.out", prefix);
        if let Some(w) = weights.get(&format!("{}.weight", out_prefix)) {
            // Infer correct input dimension from loaded weights
            // NeMo may use ceiling-based output calculation which differs from floor-based
            // The weight shape is [out_features, in_features] for Linear
            let weight_shape = w.shape();
            let weight_in_features = weight_shape[1];

            // Check if we need to rebuild out_proj with correct dimensions
            let current_in_features = self.out_proj.weight.shape()[1];
            if weight_in_features != current_in_features {
                // Rebuild out_proj with correct input size
                let out_features = weight_shape[0];
                self.out_proj =
                    nn::LinearBuilder::new(weight_in_features, out_features).build()?;
            }
            self.out_proj.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = weights.get(&format!("{}.bias", out_prefix)) {
            self.out_proj.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> ConformerConfig {
        ConformerConfig {
            feat_in: 80,
            n_layers: 1,
            d_model: 64,
            n_heads: 4,
            ff_expansion_factor: 4,
            subsampling_factor: 4,
            self_attention_model: "rel_pos".to_string(),
            subsampling: "dw_striding".to_string(),
            conv_kernel_size: 31,
            subsampling_conv_channels: 64,
            pos_emb_max_len: 5000,
            causal_downsampling: false,
            use_bias: true,
            xscaling: false,
            subsampling_conv_chunking_factor: 1,
            att_context_size: None,
            conv_norm_type: "batch_norm".to_string(),
        }
    }

    #[test]
    fn test_subsampling_streaming_basic() {
        let config = test_config();
        let mut sub = Subsampling::new(&config, Dtype::Float32).unwrap();
        let mut cache = sub.create_cache();

        // First chunk: 40 mel frames
        let x1 = Array::ones::<f32>(&[1, 40, 80]).unwrap();
        let (out1, frames1) = sub.forward_streaming(&x1, &mut cache).unwrap();

        // Should produce output (40 / 4 = 10 frames roughly)
        assert!(frames1 > 0);
        assert_eq!(out1.shape()[0], 1); // batch
        assert_eq!(out1.shape()[2], 64); // d_model
    }

    #[test]
    fn test_subsampling_streaming_small_chunk() {
        let config = test_config();
        let mut sub = Subsampling::new(&config, Dtype::Float32).unwrap();
        let mut cache = sub.create_cache();

        // Very small chunk - should buffer
        let x1 = Array::ones::<f32>(&[1, 2, 80]).unwrap();
        let (out1, frames1) = sub.forward_streaming(&x1, &mut cache).unwrap();

        // Too small, should produce no output
        assert_eq!(frames1, 0);
        assert_eq!(out1.shape()[1], 0);

        // Add more frames
        let x2 = Array::ones::<f32>(&[1, 10, 80]).unwrap();
        let (_out2, frames2) = sub.forward_streaming(&x2, &mut cache).unwrap();

        // Now should produce output (buffered 2 + new 10 = 12 frames)
        assert!(frames2 > 0);
    }

    #[test]
    fn test_output_length() {
        let config = test_config();
        let sub = Subsampling::new(&config, Dtype::Float32).unwrap();

        // With factor=4, input of 40 should give ~10 output
        let out_len = sub.output_length(40);
        assert!(out_len > 0);
        assert!(out_len <= 40 / 4 + 1);
    }
}
