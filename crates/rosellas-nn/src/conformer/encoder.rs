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
        let input_len = x.shape()[1];
        let lengths = Array::from_int(input_len);

        // Apply conformer blocks
        // Note: Keep computation in input dtype (float32) to match Python parakeet-mlx
        let mut x = x;
        for layer in &mut self.layers {
            x = layer.forward(&x, mask)?;
        }

        Ok((x, lengths))
    }

    pub fn output_length(&self, input_length: i32) -> i32 {
        self.subsampling.output_length(input_length)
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
        let debug = std::env::var("ROSELLAS_DEBUG").is_ok();
        let input_mel_frames = x.shape()[1];

        // Subsampling with streaming cache (handles frame buffering)
        let (x, output_frames) = self.subsampling.forward_streaming(x, &mut state.subsampling_cache)?;

        if debug {
            eprintln!("[DEBUG] Subsampling: {} mel -> {} encoder frames (processed_mel={})",
                     input_mel_frames, output_frames, state.subsampling_cache.processed_mel_frames);
        }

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
        let num_layers = self.layers.len();

        // Process through conformer blocks with caching
        let mut x = x;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let cache = &mut state.layer_caches[i];

            // Debug: check input to this layer
            if debug && i == 0 {
                let x_data: Vec<f32> = x.as_slice().to_vec();
                let x_mean: f32 = x_data.iter().sum::<f32>() / x_data.len() as f32;
                let x_max = x_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let x_min = x_data.iter().cloned().fold(f32::INFINITY, f32::min);
                eprintln!("[DEBUG] Layer 0 input: shape={:?}, mean={:.4}, min={:.4}, max={:.4}",
                         x.shape(), x_mean, x_min, x_max);
                let attn_cache_frames = cache.attention.as_ref().map(|c| c.shape()[1]).unwrap_or(0);
                eprintln!("[DEBUG] Layer 0 cache: attn_frames={}, max_attn={}", attn_cache_frames, max_attn_cache);
            }

            let (output, new_attn_cache, new_conv_cache) = layer.forward_streaming(
                &x,
                cache.attention.as_ref(),
                cache.conv.as_ref(),
                max_attn_cache,
            )?;

            // Debug: check output of this layer
            if debug && (i == 0 || i == num_layers - 1) {
                let out_data: Vec<f32> = output.as_slice().to_vec();
                let out_mean: f32 = out_data.iter().sum::<f32>() / out_data.len() as f32;
                let out_max = out_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let out_min = out_data.iter().cloned().fold(f32::INFINITY, f32::min);
                eprintln!("[DEBUG] Layer {} output: shape={:?}, mean={:.4}, min={:.4}, max={:.4}",
                         i, output.shape(), out_mean, out_min, out_max);
            }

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
