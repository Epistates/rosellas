use mlx_rs::{Array, Dtype};
use rosellas_core::{ConformerConfig, Result, WeightMap};

use super::{ConformerBlock, Subsampling};
use crate::streaming::{EncoderStreamingState, LayerCache, StreamingConfig};

/// Full Conformer encoder
/// Structure: Subsampling -> N x ConformerBlock
pub struct ConformerEncoder {
    config: ConformerConfig,
    subsampling: Subsampling,
    layers: Vec<ConformerBlock>,
    #[allow(dead_code)]
    dtype: Dtype,
}

impl ConformerEncoder {
    pub fn new(config: ConformerConfig, dtype: Dtype) -> Result<Self> {
        let subsampling = Subsampling::new(&config, dtype)?;

        let mut layers = Vec::with_capacity(config.n_layers as usize);
        for _ in 0..config.n_layers {
            let block = ConformerBlock::new(&config, dtype)?;
            layers.push(block);
        }

        Ok(Self {
            config,
            subsampling,
            layers,
            dtype,
        })
    }

    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<(Array, Array)> {
        // x: [batch, seq, feat_in] (mel spectrogram features)

        // Subsampling: reduces sequence length by factor of 4
        let x = self.subsampling.forward(x)?;

        // Compute output lengths (for CTC/alignment purposes)
        let seq_len = x.shape()[1];
        let lengths = Array::from_int(seq_len);

        // Create attention context mask if model has limited attention.
        // In NeMo, att_context_size: [-1, -1] means unlimited (no masking).
        // Only apply mask when both values are >= 0.
        let context_mask = match self.config.att_context_size {
            Some([left_ctx, right_ctx]) if left_ctx >= 0 && right_ctx >= 0 => {
                Some(self.create_context_mask(seq_len, left_ctx, right_ctx)?)
            }
            _ => mask.cloned(),
        };

        // Apply conformer blocks
        // Note: Keep computation in input dtype (float32) to match Python parakeet-mlx
        let mut x = x;
        for layer in self.layers.iter_mut() {
            x = layer.forward(&x, context_mask.as_ref())?;
        }

        Ok((x, lengths))
    }

    pub fn output_length(&self, input_length: i32) -> i32 {
        self.subsampling.output_length(input_length)
    }

    /// Create attention context mask for limited attention models.
    ///
    /// For streaming models with `att_context_size: [left, right]`, each position
    /// can only attend to `left` positions before and `right` positions after.
    ///
    /// Returns additive mask where masked positions have large negative values.
    fn create_context_mask(&self, seq_len: i32, left_ctx: i32, right_ctx: i32) -> Result<Array> {
        // For each query position, create mask for key positions
        // valid if: query_pos - left_ctx <= key_pos <= query_pos + right_ctx
        // mask[q, k] = -inf if |q - k| > context or k < q - left_ctx or k > q + right_ctx

        let mut mask_data = vec![0.0f32; (seq_len * seq_len) as usize];
        let neg_inf = -1e9f32;

        for q in 0..seq_len {
            for k in 0..seq_len {
                let diff = k - q;
                // k is valid if: -left_ctx <= diff <= right_ctx
                if diff < -left_ctx || diff > right_ctx {
                    mask_data[(q * seq_len + k) as usize] = neg_inf;
                }
            }
        }

        let mask = Array::from_slice(&mask_data, &[1, seq_len, seq_len]);
        Ok(mask)
    }

    pub fn d_model(&self) -> i32 {
        self.config.d_model
    }

    pub fn n_layers(&self) -> i32 {
        self.config.n_layers
    }

    /// Streaming forward pass with per-layer caching.
    ///
    /// Unlike standard forward which processes the entire sequence at once,
    /// this processes chunks incrementally using cached states.
    ///
    /// # Arguments
    /// * `x` - New mel frames [batch, seq, feat_in]
    /// * `state` - Mutable streaming state containing per-layer caches
    ///
    /// # Returns
    /// * Encoder output [batch, output_seq, d_model]
    /// * Output lengths
    pub fn forward_streaming(
        &mut self,
        x: &Array,
        state: &mut EncoderStreamingState,
    ) -> Result<(Array, Array)> {
        // Subsampling with streaming cache (handles frame buffering)
        let (x, output_frames) = self.subsampling.forward_streaming(x, &mut state.subsampling_cache)?;

        // If no output frames yet (buffering), return empty
        if output_frames == 0 {
            let lengths = Array::from_int(0);
            return Ok((x, lengths));
        }

        let lengths = Array::from_int(output_frames);

        // Ensure we have enough layer caches
        while state.layer_caches.len() < self.layers.len() {
            state.layer_caches.push(LayerCache::new());
        }

        let max_attn_cache = state.config.attention_context_size;

        // Process through conformer blocks with caching
        let mut x = x;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let cache = &mut state.layer_caches[i];

            let (output, new_attn_cache, new_conv_cache) = layer.forward_streaming(
                &x,
                cache.attention.as_ref(),
                cache.conv.as_ref(),
                max_attn_cache,
            )?;

            // Update cache for this layer
            cache.update(new_attn_cache, new_conv_cache);

            x = output;
        }

        // Update state
        state.advance_position(output_frames);

        Ok((x, lengths))
    }

    /// Create a new streaming state for this encoder.
    pub fn create_streaming_state(&self, config: StreamingConfig) -> EncoderStreamingState {
        let num_stages = (self.config.subsampling_factor as f64).log2() as usize;
        EncoderStreamingState::new(
            config,
            self.layers.len(),
            num_stages,
        )
    }

    /// Create default streaming state with standard configuration.
    pub fn create_default_streaming_state(&self) -> EncoderStreamingState {
        let config = StreamingConfig::from_model(
            self.config.conv_kernel_size,
            self.config.att_context_size.map(|ctx| ctx[0]),
        );
        self.create_streaming_state(config)
    }

    /// Get conv kernel size (for streaming config).
    pub fn conv_kernel_size(&self) -> i32 {
        self.config.conv_kernel_size
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Subsampling expects just the encoder prefix (e.g., "encoder")
        // It internally constructs {prefix}.pre_encode.conv and {prefix}.pre_encode.out
        self.subsampling.load_weights(weights, prefix)?;

        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.load_weights(weights, &format!("{}.layers.{}", prefix, i))?;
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
            n_layers: 2,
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
    fn test_encoder_streaming_basic() {
        let config = test_config();
        let mut encoder = ConformerEncoder::new(config, Dtype::Float32).unwrap();

        // Create streaming state
        let mut state = encoder.create_default_streaming_state();

        // Process first chunk
        // Note: Input must be large enough to survive subsampling (factor 4)
        let x1 = Array::ones::<f32>(&[1, 40, 80]).unwrap(); // 40 mel frames -> ~10 output frames
        let (out1, _) = encoder.forward_streaming(&x1, &mut state).unwrap();

        assert_eq!(out1.shape()[0], 1); // batch
        assert_eq!(out1.shape()[2], 64); // d_model

        // Process second chunk with state
        let x2 = Array::ones::<f32>(&[1, 40, 80]).unwrap();
        let (out2, _) = encoder.forward_streaming(&x2, &mut state).unwrap();

        assert_eq!(out2.shape()[0], 1);
        assert_eq!(out2.shape()[2], 64);

        // State should have processed frames
        assert!(state.processed_frames > 0);
    }

    #[test]
    fn test_encoder_create_streaming_state() {
        let config = test_config();
        let encoder = ConformerEncoder::new(config, Dtype::Float32).unwrap();

        let state = encoder.create_default_streaming_state();

        assert_eq!(state.num_layers(), 2);
        assert_eq!(state.processed_frames, 0);
    }
}

/// Encoder output with optional caching for streaming
#[allow(dead_code)]
pub struct EncoderOutput {
    pub features: Array,
    pub lengths: Array,
}

#[allow(dead_code)]
impl EncoderOutput {
    pub fn new(features: Array, lengths: Array) -> Self {
        Self { features, lengths }
    }
}
