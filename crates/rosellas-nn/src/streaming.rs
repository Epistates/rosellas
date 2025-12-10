//! Cache-aware streaming infrastructure for Conformer encoder.
//!
//! This module provides encoder-level caching for efficient streaming inference,
//! following the NeMo cache-aware streaming architecture.
//!
//! # Architecture
//!
//! Unlike mel-level caching (which re-processes context through the encoder),
//! encoder-level caching stores intermediate activations:
//!
//! ```text
//! Chunk N:   Mel → Encoder(cache) → New Output
//!                     ↓
//!            Per-layer caches updated:
//!            - Attention: K/V history for left context
//!            - Conv: Left padding state for causal convolution
//! ```
//!
//! # Benefits
//!
//! - **Computational efficiency**: Only new frames processed through encoder
//! - **Constant memory per layer**: Fixed-size caches regardless of total audio length
//! - **Lower latency**: No redundant context re-encoding

use mlx_rs::{ops, Array, Dtype};
use rosellas_core::Result;

/// Configuration for cache-aware streaming.
#[derive(Debug, Clone)]
pub struct StreamingConfig {
    /// Number of frames of left context for attention.
    /// More context = better accuracy but higher memory.
    /// Typical values: 32-128 frames (NeMo default: 70)
    pub attention_context_size: i32,

    /// Chunk size in encoder frames (after subsampling).
    /// This is the number of NEW frames processed each step.
    /// Typical values: 16-64 frames
    pub chunk_size: i32,

    /// Number of frames to drop from output (lookahead compensation).
    /// Required when using right context in attention.
    /// Set to 0 for fully causal (no lookahead).
    pub cache_drop_size: i32,

    /// Kernel size for depthwise conv (determines conv cache size).
    /// Cache size = kernel_size - 1
    pub conv_kernel_size: i32,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            attention_context_size: 70,
            chunk_size: 32,
            cache_drop_size: 0,
            conv_kernel_size: 31, // Typical conformer conv kernel
        }
    }
}

impl StreamingConfig {
    /// Low latency preset: smaller context, faster updates.
    pub fn low_latency() -> Self {
        Self {
            attention_context_size: 32,
            chunk_size: 16,
            cache_drop_size: 0,
            conv_kernel_size: 31,
        }
    }

    /// High accuracy preset: larger context, better quality.
    pub fn high_accuracy() -> Self {
        Self {
            attention_context_size: 128,
            chunk_size: 64,
            cache_drop_size: 0,
            conv_kernel_size: 31,
        }
    }

    /// Create config from model parameters.
    pub fn from_model(
        conv_kernel_size: i32,
        attention_context: Option<i32>,
    ) -> Self {
        Self {
            attention_context_size: attention_context.unwrap_or(70),
            chunk_size: 32,
            cache_drop_size: 0,
            conv_kernel_size,
        }
    }

    /// Convolution cache size (left padding frames).
    pub fn conv_cache_size(&self) -> i32 {
        self.conv_kernel_size - 1
    }

    /// Valid output frames per chunk (after dropping lookahead).
    pub fn valid_output_frames(&self) -> i32 {
        self.chunk_size - self.cache_drop_size
    }
}

/// Cache for a single conformer layer.
///
/// Note: The cache format matches what the streaming forward methods expect:
/// - Attention cache: [batch, cached_seq, d_model * 2] (K and V concatenated)
/// - Conv cache: [batch, d_model, kernel_size - 1] (NCL format)
#[derive(Debug, Clone)]
pub struct LayerCache {
    /// Attention cache: previous K/V states for left context.
    /// Shape: [batch, cache_frames, d_model * 2] (K and V concatenated)
    ///
    /// In NeMo this is `cache_last_channel`.
    pub attention: Option<Array>,

    /// Convolution cache: left padding state for causal conv.
    /// Shape: [batch, d_model, kernel_size - 1]
    ///
    /// In NeMo this is `cache_last_time`.
    pub conv: Option<Array>,
}

impl LayerCache {
    /// Create an empty cache for a layer.
    pub fn new() -> Self {
        Self {
            attention: None,
            conv: None,
        }
    }

    /// Initialize cache with zeros.
    ///
    /// Note: attention_cache_size is in frames, conv_cache_size is kernel_size - 1
    pub fn init(
        batch_size: i32,
        d_model: i32,
        attention_cache_size: i32,
        conv_cache_size: i32,
        dtype: Dtype,
    ) -> Result<Self> {
        // Attention cache holds K and V concatenated: [batch, frames, d_model * 2]
        let attention = Array::zeros::<f32>(&[batch_size, attention_cache_size, d_model * 2])?
            .as_dtype(dtype)?;

        // Conv cache is [batch, d_model, cache_size] for efficient concat (NCL format)
        let conv = Array::zeros::<f32>(&[batch_size, d_model, conv_cache_size])?
            .as_dtype(dtype)?;

        Ok(Self {
            attention: Some(attention),
            conv: Some(conv),
        })
    }

    /// Reset cache to initial state.
    pub fn reset(&mut self) {
        self.attention = None;
        self.conv = None;
    }

    /// Check if cache is initialized.
    pub fn is_initialized(&self) -> bool {
        self.attention.is_some() || self.conv.is_some()
    }

    /// Check if cache has any data.
    pub fn has_data(&self) -> bool {
        self.attention.is_some() || self.conv.is_some()
    }

    /// Update with new cache values from a streaming forward pass.
    pub fn update(&mut self, new_attn: Array, new_conv: Array) {
        self.attention = Some(new_attn);
        self.conv = Some(new_conv);
    }
}

impl Default for LayerCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Cache for subsampling layers (Conv2D with striding).
#[derive(Debug, Clone)]
pub struct SubsamplingCache {
    /// Leftover input frames that didn't complete a stride.
    /// Shape: [batch, leftover_frames, feat_in]
    pub frame_buffer: Option<Array>,

    /// Per-stage conv states for the subsampling convolutions.
    /// Each stage may have leftover state from strided conv.
    pub stage_buffers: Vec<Option<Array>>,

    /// Number of mel frames processed (for alignment).
    pub processed_mel_frames: i32,
}

impl SubsamplingCache {
    /// Create cache for given number of subsampling stages.
    pub fn new(num_stages: usize) -> Self {
        Self {
            frame_buffer: None,
            stage_buffers: vec![None; num_stages],
            processed_mel_frames: 0,
        }
    }

    /// Reset cache for new utterance.
    pub fn reset(&mut self) {
        self.frame_buffer = None;
        for buf in &mut self.stage_buffers {
            *buf = None;
        }
        self.processed_mel_frames = 0;
    }
}

/// Complete encoder streaming state.
///
/// Manages caches for all layers and subsampling.
#[derive(Debug)]
pub struct EncoderStreamingState {
    /// Configuration for this streaming session.
    pub config: StreamingConfig,

    /// Per-layer caches.
    pub layer_caches: Vec<LayerCache>,

    /// Subsampling cache.
    pub subsampling_cache: SubsamplingCache,

    /// Total encoder output frames produced.
    pub processed_frames: i32,

    /// Frame offset for position encoding.
    /// This ensures position embeddings are continuous across chunks.
    pub position_offset: i32,
}

impl EncoderStreamingState {
    /// Create new streaming state for given number of layers.
    pub fn new(config: StreamingConfig, num_layers: usize, subsampling_stages: usize) -> Self {
        let layer_caches = (0..num_layers).map(|_| LayerCache::new()).collect();

        Self {
            config,
            layer_caches,
            subsampling_cache: SubsamplingCache::new(subsampling_stages),
            processed_frames: 0,
            position_offset: 0,
        }
    }

    /// Initialize all caches with zeros.
    pub fn init_caches(
        &mut self,
        batch_size: i32,
        d_model: i32,
        dtype: Dtype,
    ) -> Result<()> {
        let attn_cache_size = self.config.attention_context_size;
        let conv_cache_size = self.config.conv_cache_size();

        for cache in &mut self.layer_caches {
            *cache = LayerCache::init(batch_size, d_model, attn_cache_size, conv_cache_size, dtype)?;
        }

        Ok(())
    }

    /// Reset all state for new utterance.
    pub fn reset(&mut self) {
        for cache in &mut self.layer_caches {
            cache.reset();
        }
        self.subsampling_cache.reset();
        self.processed_frames = 0;
        self.position_offset = 0;
    }

    /// Check if caches are initialized.
    pub fn is_initialized(&self) -> bool {
        self.layer_caches.iter().all(|c| c.is_initialized())
    }

    /// Get number of layers.
    pub fn num_layers(&self) -> usize {
        self.layer_caches.len()
    }

    /// Update position offset after processing chunk.
    pub fn advance_position(&mut self, new_frames: i32) {
        self.position_offset += new_frames;
        self.processed_frames += new_frames;
    }
}

/// Helper trait for cache-aware components.
pub trait StreamingModule {
    /// Forward pass with cache for streaming inference.
    fn forward_streaming(
        &mut self,
        x: &Array,
        cache: &mut LayerCache,
        config: &StreamingConfig,
    ) -> Result<Array>;
}

/// Attention cache operations.
pub mod attention_cache {
    use super::*;

    /// Update attention cache with new key/value states.
    ///
    /// Concatenates new states with cache, then trims to max size.
    pub fn update(
        cache: &Option<Array>,
        new_kv: &Array,
        max_cache_size: i32,
    ) -> Result<Array> {
        let combined = match cache {
            Some(c) => ops::concatenate_axis(&[c, new_kv], 1)?,
            None => new_kv.clone(),
        };

        // Trim to max size
        let current_size = combined.shape()[1];
        if current_size > max_cache_size {
            let start = current_size - max_cache_size;
            Ok(combined.index((.., start as i32.., ..)))
        } else {
            Ok(combined)
        }
    }

    /// Get effective key/value by concatenating cache with new states.
    pub fn get_effective_kv(
        cache: &Option<Array>,
        new_kv: &Array,
    ) -> Result<Array> {
        Ok(match cache {
            Some(c) => ops::concatenate_axis(&[c, new_kv], 1)?,
            None => new_kv.clone(),
        })
    }
}

/// Convolution cache operations.
pub mod conv_cache {
    use super::*;

    /// Apply causal padding using cache.
    ///
    /// Input x: [batch, seq, channels] (NLC)
    /// Cache: [batch, channels, pad_size] (NCL for efficient concat)
    pub fn apply_causal_padding(
        x: &Array,
        cache: &Option<Array>,
        pad_size: i32,
    ) -> Result<Array> {
        // Transpose x to NCL for concat
        let x_ncl = x.transpose_axes(&[0, 2, 1])?;

        let padded_ncl = match cache {
            Some(c) => ops::concatenate_axis(&[c, &x_ncl], 2)?,
            None => {
                // First chunk: zero-pad left
                let batch = x.shape()[0];
                let channels = x.shape()[2];
                let zeros = Array::zeros::<f32>(&[batch, channels, pad_size])?
                    .as_dtype(x.dtype())?;
                ops::concatenate_axis(&[&zeros, &x_ncl], 2)?
            }
        };

        // Transpose back to NLC
        Ok(padded_ncl.transpose_axes(&[0, 2, 1])?)
    }

    /// Update conv cache with new input (for next chunk).
    ///
    /// Keeps the last `pad_size` frames of input.
    pub fn update(x: &Array, pad_size: i32) -> Result<Array> {
        // x is NLC, we need NCL for cache
        let x_ncl = x.transpose_axes(&[0, 2, 1])?;
        let seq_len = x_ncl.shape()[2];

        if seq_len >= pad_size {
            // Keep last pad_size frames
            let start = seq_len - pad_size;
            Ok(x_ncl.index((.., .., start as i32..)))
        } else {
            // Not enough frames, keep all
            Ok(x_ncl)
        }
    }
}

// Re-export Array indexing
use mlx_rs::ops::indexing::IndexOp;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_config_defaults() {
        let config = StreamingConfig::default();
        assert_eq!(config.attention_context_size, 70);
        assert_eq!(config.conv_cache_size(), 30); // kernel_size - 1
    }

    #[test]
    fn test_layer_cache_init() {
        let cache = LayerCache::init(1, 512, 64, 30, Dtype::Float32).unwrap();
        assert!(cache.is_initialized());
        // Attention cache holds K and V concatenated: [batch, frames, d_model * 2]
        assert_eq!(cache.attention.as_ref().unwrap().shape(), &[1, 64, 1024]); // 512 * 2
        assert_eq!(cache.conv.as_ref().unwrap().shape(), &[1, 512, 30]);
    }

    #[test]
    fn test_encoder_state_creation() {
        let config = StreamingConfig::default();
        let state = EncoderStreamingState::new(config, 17, 2);
        assert_eq!(state.num_layers(), 17);
        assert!(!state.is_initialized());
    }

    #[test]
    fn test_attention_cache_update() {
        let cache = Array::ones::<f32>(&[1, 10, 8]).unwrap();
        let new_kv = Array::ones::<f32>(&[1, 5, 8]).unwrap();

        let updated = attention_cache::update(&Some(cache), &new_kv, 12).unwrap();
        assert_eq!(updated.shape(), &[1, 12, 8]); // Trimmed to max
    }

    #[test]
    fn test_conv_cache_padding() {
        // Input: [batch=1, seq=5, channels=4]
        let x = Array::ones::<f32>(&[1, 5, 4]).unwrap();
        let pad_size = 3;

        // First chunk: zero padding
        let padded = conv_cache::apply_causal_padding(&x, &None, pad_size).unwrap();
        assert_eq!(padded.shape(), &[1, 8, 4]); // 5 + 3 padding

        // Update cache
        let cache = conv_cache::update(&x, pad_size).unwrap();
        assert_eq!(cache.shape(), &[1, 4, 3]); // NCL format
    }
}
