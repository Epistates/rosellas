//! Cache-aware streaming transcription for real-time ASR.
//!
//! This module provides TWO streaming implementations:
//!
//! 1. **`CacheStreamingSession`** (Mel-level caching - original)
//!    - Caches mel features and re-processes context through encoder
//!    - Simpler but computationally redundant
//!
//! 2. **`EncoderCacheStreamingSession`** (Encoder-level caching - NEW)
//!    - Caches per-layer attention K/V and conv states
//!    - More efficient: only new frames processed through encoder
//!    - Follows NeMo cache-aware streaming architecture
//!
//! # Architecture Comparison
//!
//! ## Mel-level caching (CacheStreamingSession):
//! ```text
//! Audio → Mel → [Cached Mel | New Mel] → Full Encoder → [Discard Context | Keep New] → Decoder
//! ```
//!
//! ## Encoder-level caching (EncoderCacheStreamingSession):
//! ```text
//! Audio → Mel → Encoder(per-layer cache) → All Output is NEW → Decoder
//!                    ↓
//!          Layer caches updated in-place
//! ```

use mlx_rs::{ops, ops::indexing::IndexOp, Array, Dtype};
use rosellas_align::AlignedToken;
use rosellas_audio::StreamingMelExtractor;
#[cfg(feature = "vad")]
use rosellas_audio::{VadConfig, VadEvent, VadProcessor};
use rosellas_core::{ModelConfig, Result};
use rosellas_decode::{DecodedToken, TdtDecoder};
use rosellas_nn::{ConformerEncoder, EncoderStreamingState, StreamingConfig};

/// Configuration for cache-aware streaming.
#[derive(Debug, Clone)]
pub struct CacheStreamingConfig {
    /// Left context in milliseconds (how much past audio to include).
    /// More context = better accuracy but higher latency and memory.
    /// Recommended: 2000-5000ms
    pub left_context_ms: u32,

    /// Chunk size in milliseconds (how often to process).
    /// Smaller = lower latency but more overhead.
    /// Recommended: 500-1000ms
    pub chunk_size_ms: u32,

    /// Frames to wait before finalizing tokens.
    pub finalization_delay_frames: usize,
}

impl Default for CacheStreamingConfig {
    fn default() -> Self {
        Self {
            left_context_ms: 3000,  // 3 seconds of context
            chunk_size_ms: 500,     // Process every 0.5 seconds
            finalization_delay_frames: 10,
        }
    }
}

impl CacheStreamingConfig {
    /// Low latency preset (less context, faster updates).
    pub fn low_latency() -> Self {
        Self {
            left_context_ms: 1500,
            chunk_size_ms: 250,
            finalization_delay_frames: 5,
        }
    }

    /// High accuracy preset (more context, better quality).
    pub fn high_accuracy() -> Self {
        Self {
            left_context_ms: 5000,
            chunk_size_ms: 1000,
            finalization_delay_frames: 15,
        }
    }
}

/// Cache for mel features providing left context.
struct MelContextCache {
    /// Cached mel features [1, frames, n_mels]
    buffer: Option<Array>,

    /// Maximum frames to cache
    max_frames: usize,

    /// Current cached frames
    cached_frames: usize,
}

impl MelContextCache {
    fn new(context_ms: u32, frame_duration_ms: f32) -> Self {
        let max_frames = (context_ms as f32 / frame_duration_ms).ceil() as usize;
        Self {
            buffer: None,
            max_frames,
            cached_frames: 0,
        }
    }

    /// Add new mel chunk and return combined [context | new] mel features.
    /// Also returns the number of context frames prepended.
    fn add_chunk(&mut self, mel_chunk: &Array) -> Result<(Array, usize)> {
        let _new_frames = mel_chunk.shape()[1] as usize;

        let (combined, context_frames) = match &self.buffer {
            Some(cached) => {
                // Concatenate: [cached | new]
                let combined = ops::concatenate_axis(&[cached, mel_chunk], 1)?;
                (combined, self.cached_frames)
            }
            None => {
                // First chunk, no context
                (mel_chunk.clone(), 0)
            }
        };

        // Update cache: keep last max_frames
        let total_frames = combined.shape()[1] as usize;
        if total_frames > self.max_frames {
            let start = total_frames - self.max_frames;
            debug_assert!(start < total_frames, "cache trim start {} >= total {}", start, total_frames);
            self.buffer = Some(combined.index((.., start as i32.., ..)));
            self.cached_frames = self.max_frames;
        } else {
            self.buffer = Some(combined.clone());
            self.cached_frames = total_frames;
        }

        Ok((combined, context_frames))
    }

    fn reset(&mut self) {
        self.buffer = None;
        self.cached_frames = 0;
    }
}

/// Result from cache-aware streaming transcription.
#[derive(Debug, Clone)]
pub struct CacheStreamingUpdate {
    /// Newly finalized tokens (stable, won't change).
    pub finalized: Vec<AlignedToken>,

    /// Current partial tokens (may change with more context).
    pub partial: Vec<AlignedToken>,

    /// Complete finalized text so far.
    pub finalized_text: String,

    /// Full text including partial tokens.
    pub partial_text: String,

    /// Total audio duration processed (seconds).
    pub audio_duration: f32,

    /// Processing latency for this chunk (ms).
    pub chunk_latency_ms: f32,
}

impl CacheStreamingUpdate {
    fn empty() -> Self {
        Self {
            finalized: vec![],
            partial: vec![],
            finalized_text: String::new(),
            partial_text: String::new(),
            audio_duration: 0.0,
            chunk_latency_ms: 0.0,
        }
    }
}

/// Cache-aware streaming session.
///
/// Maintains mel context cache and decoder state for accurate streaming ASR.
pub struct CacheStreamingSession {
    // Configuration
    config: CacheStreamingConfig,
    sample_rate: u32,

    // Feature extraction
    mel_extractor: StreamingMelExtractor,

    // Context cache
    mel_cache: MelContextCache,

    // Model components
    encoder: ConformerEncoder,
    decoder: TdtDecoder,

    // Decoder state
    decoder_state: Option<(Array, Array)>,

    // Token tracking
    all_tokens: Vec<DecodedToken>,
    finalized_count: usize,
    total_encoder_frames: i32,

    // Audio tracking
    samples_processed: usize,

    // Model metadata
    vocabulary: Vec<String>,
    frame_duration: f32,
    subsampling_factor: usize,
}

impl CacheStreamingSession {
    /// Create a new cache-aware streaming session.
    pub fn new(
        config: CacheStreamingConfig,
        model_config: &ModelConfig,
        encoder: ConformerEncoder,
        decoder: TdtDecoder,
        vocabulary: Vec<String>,
        _dtype: Dtype,
    ) -> Result<Self> {
        let preprocess_config = &model_config.preprocessor;
        let mel_extractor = StreamingMelExtractor::new(preprocess_config)?;

        let hop = preprocess_config.hop_samples();
        let subsampling_factor = model_config.encoder.subsampling_factor as usize;
        let frame_duration = (hop as f32 * subsampling_factor as f32)
            / preprocess_config.sample_rate as f32;

        // MEL frame duration (not encoder frame duration!)
        // The cache stores mel frames, which are hop_samples/sample_rate apart
        let mel_frame_duration_ms = (hop as f32 / preprocess_config.sample_rate as f32) * 1000.0;
        let mel_cache = MelContextCache::new(config.left_context_ms, mel_frame_duration_ms);

        Ok(Self {
            config,
            sample_rate: preprocess_config.sample_rate,
            mel_extractor,
            mel_cache,
            encoder,
            decoder,
            decoder_state: None,
            all_tokens: Vec::new(),
            finalized_count: 0,
            total_encoder_frames: 0,
            samples_processed: 0,
            vocabulary,
            frame_duration,
            subsampling_factor,
        })
    }

    /// Add audio samples and get transcription update.
    ///
    /// Uses mel context caching for improved accuracy.
    pub fn add_audio(&mut self, samples: &[f32]) -> Result<CacheStreamingUpdate> {
        use std::time::Instant;
        let start = Instant::now();

        if samples.is_empty() {
            return Ok(CacheStreamingUpdate::empty());
        }

        self.samples_processed += samples.len();

        // 1. Extract mel features
        let mel_chunk = match self.mel_extractor.add_samples(samples, Dtype::Float32)? {
            Some(mel) => mel,
            None => return Ok(self.build_update(0.0)),
        };

        // 2. Add context from cache
        let (mel_with_context, context_frames) = self.mel_cache.add_chunk(&mel_chunk)?;

        // Mel is already normalized by StreamingMelExtractor's adaptive per-bin normalizer.
        // Each chunk was normalized with its own stats at extraction time.
        // While this means context/new may have slight stat differences, it's better
        // than double-normalizing or using global fixed stats.

        // DEBUG: Check combined mel statistics
        if std::env::var("ROSELLAS_DEBUG").is_ok() {
            let mel_data: Vec<f32> = mel_with_context.as_slice().to_vec();
            let mel_mean: f32 = mel_data.iter().sum::<f32>() / mel_data.len() as f32;
            let mel_max = mel_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mel_min = mel_data.iter().cloned().fold(f32::INFINITY, f32::min);
            eprintln!("[DEBUG] Mel-cache combined: {} frames ({} context + {} new), mean={:.3}, min={:.3}, max={:.3}",
                     mel_with_context.shape()[1], context_frames,
                     mel_with_context.shape()[1] as usize - context_frames,
                     mel_mean, mel_min, mel_max);
        }

        // 3. Run encoder on [context | new] mel (already normalized)
        let (encoder_output, _) = self.encoder.forward(&mel_with_context, None)?;
        let total_output_frames = encoder_output.shape()[1] as usize;

        // 4. Calculate how many output frames correspond to context
        // (context mel frames / subsampling factor)
        let context_output_frames = context_frames / self.subsampling_factor;
        let new_output_frames = total_output_frames.saturating_sub(context_output_frames);

        if new_output_frames == 0 {
            return Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0));
        }

        // 5. Extract only NEW encoder output (skip context portion)
        debug_assert!(
            context_output_frames < total_output_frames,
            "context frames {} >= total {} when extracting new encoder output",
            context_output_frames, total_output_frames
        );
        let new_encoder_output = encoder_output.index((
            ..,
            context_output_frames as i32..,
            ..,
        ));

        // 6. Decode with persistent LSTM state
        let (new_tokens, new_state, _) = self.decoder.decode_chunk(
            &new_encoder_output,
            self.decoder_state.take(),
            self.total_encoder_frames,
        )?;

        // 7. Update state
        self.decoder_state = new_state;
        self.total_encoder_frames += new_output_frames as i32;
        self.all_tokens.extend(new_tokens);

        // 8. Update finalization
        self.update_finalization();

        Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0))
    }

    /// Finalize the stream and get final transcription.
    pub fn finalize(&mut self) -> Result<CacheStreamingUpdate> {
        // Flush remaining mel frames
        if let Some(mel_chunk) = self.mel_extractor.flush(Dtype::Float32)? {
            let (mel_with_context, context_frames) = self.mel_cache.add_chunk(&mel_chunk)?;

            // DEBUG: Check finalize mel statistics
            if std::env::var("ROSELLAS_DEBUG").is_ok() {
                let mel_data: Vec<f32> = mel_with_context.as_slice().to_vec();
                let mel_mean: f32 = mel_data.iter().sum::<f32>() / mel_data.len() as f32;
                let mel_max = mel_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mel_min = mel_data.iter().cloned().fold(f32::INFINITY, f32::min);
                eprintln!("[DEBUG] Mel-cache finalize: {} frames ({} context), mean={:.3}, min={:.3}, max={:.3}",
                         mel_with_context.shape()[1], context_frames, mel_mean, mel_min, mel_max);
            }

            // Mel is already normalized by StreamingMelExtractor
            let (encoder_output, _) = self.encoder.forward(&mel_with_context, None)?;

            let total_output_frames = encoder_output.shape()[1] as usize;
            let context_output_frames = context_frames / self.subsampling_factor;
            let new_output_frames = total_output_frames.saturating_sub(context_output_frames);

            if new_output_frames > 0 {
                let new_encoder_output = encoder_output.index((
                    ..,
                    context_output_frames as i32..,
                    ..,
                ));

                let (new_tokens, _, _) = self.decoder.decode_chunk(
                    &new_encoder_output,
                    self.decoder_state.take(),
                    self.total_encoder_frames,
                )?;

                self.total_encoder_frames += new_output_frames as i32;
                self.all_tokens.extend(new_tokens);
            }
        }

        // Finalize all tokens
        self.finalized_count = self.all_tokens.len();

        Ok(self.build_update(0.0))
    }

    /// Reset for a new utterance.
    pub fn reset(&mut self) {
        self.mel_extractor.reset();
        self.mel_cache.reset();
        self.decoder_state = None;
        self.all_tokens.clear();
        self.finalized_count = 0;
        self.total_encoder_frames = 0;
        self.samples_processed = 0;
    }

    /// Get audio duration processed so far.
    pub fn audio_duration(&self) -> f32 {
        self.samples_processed as f32 / self.sample_rate as f32
    }

    /// Get total token count.
    pub fn total_token_count(&self) -> usize {
        self.all_tokens.len()
    }

    // =========================================================================
    // Internal methods
    // =========================================================================

    fn update_finalization(&mut self) {
        let delay = self.config.finalization_delay_frames;
        let current_frame = self.total_encoder_frames;

        let new_finalized = self.all_tokens.iter()
            .skip(self.finalized_count)
            .take_while(|t| (current_frame - t.frame) as usize >= delay)
            .count();

        self.finalized_count += new_finalized;
    }

    fn build_update(&self, latency_ms: f32) -> CacheStreamingUpdate {
        let finalized_decoded = &self.all_tokens[..self.finalized_count];
        let partial_decoded = &self.all_tokens[self.finalized_count..];

        let finalized = self.decoded_to_aligned(finalized_decoded);
        let partial = self.decoded_to_aligned(partial_decoded);

        let finalized_text: String = finalized.iter()
            .map(|t| t.text.as_str())
            .collect();

        let partial_text = format!(
            "{}{}",
            finalized_text,
            partial.iter().map(|t| t.text.as_str()).collect::<String>()
        );

        CacheStreamingUpdate {
            finalized,
            partial,
            finalized_text,
            partial_text,
            audio_duration: self.audio_duration(),
            chunk_latency_ms: latency_ms,
        }
    }

    fn decoded_to_aligned(&self, tokens: &[DecodedToken]) -> Vec<AlignedToken> {
        tokens.iter()
            .map(|t| {
                let text = self.vocabulary
                    .get(t.id as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("<{}>", t.id));

                let start = t.frame as f32 * self.frame_duration;
                let duration = t.duration_frames.max(1) as f32 * self.frame_duration;

                AlignedToken::new(t.id, text, start, duration, t.confidence)
            })
            .collect()
    }
}

// =============================================================================
// Encoder-Level Cache Streaming (NEW - NeMo-style)
// =============================================================================

/// Configuration for encoder-level cache streaming.
#[derive(Debug, Clone)]
pub struct EncoderCacheConfig {
    /// Attention context size in encoder frames.
    /// This determines how many past frames the attention can look at.
    /// Typical values: 32-128 frames
    pub attention_context_frames: i32,

    /// Frames to wait before finalizing tokens.
    pub finalization_delay_frames: usize,
}

impl Default for EncoderCacheConfig {
    fn default() -> Self {
        Self {
            attention_context_frames: 70,
            finalization_delay_frames: 10,
        }
    }
}

impl EncoderCacheConfig {
    /// Low latency preset.
    pub fn low_latency() -> Self {
        Self {
            attention_context_frames: 32,
            finalization_delay_frames: 5,
        }
    }

    /// High accuracy preset.
    pub fn high_accuracy() -> Self {
        Self {
            attention_context_frames: 128,
            finalization_delay_frames: 15,
        }
    }

    /// Convert to internal StreamingConfig.
    pub fn to_streaming_config(&self, conv_kernel_size: i32) -> StreamingConfig {
        StreamingConfig {
            attention_context_size: self.attention_context_frames,
            chunk_size: 32,
            cache_drop_size: 0,
            conv_kernel_size,
        }
    }
}

/// Encoder-level cache streaming session.
///
/// Unlike `CacheStreamingSession` which caches mel features, this caches
/// encoder-level states (attention K/V, conv padding) for more efficient
/// streaming inference.
///
/// Benefits:
/// - Only new frames processed through encoder (no redundant context processing)
/// - Constant memory per layer regardless of total audio length
/// - Lower latency for long audio streams
pub struct EncoderCacheStreamingSession {
    // Configuration
    config: EncoderCacheConfig,
    sample_rate: u32,

    // Feature extraction
    mel_extractor: StreamingMelExtractor,

    // Model components
    encoder: ConformerEncoder,
    decoder: TdtDecoder,

    // Encoder streaming state (per-layer caches)
    encoder_state: EncoderStreamingState,

    // Decoder state
    decoder_state: Option<(Array, Array)>,

    // Token tracking
    all_tokens: Vec<DecodedToken>,
    finalized_count: usize,
    total_encoder_frames: i32,

    // Audio tracking
    samples_processed: usize,

    // Model metadata
    vocabulary: Vec<String>,
    frame_duration: f32,
}

impl EncoderCacheStreamingSession {
    /// Create a new encoder-cache streaming session.
    pub fn new(
        config: EncoderCacheConfig,
        model_config: &ModelConfig,
        encoder: ConformerEncoder,
        decoder: TdtDecoder,
        vocabulary: Vec<String>,
        _dtype: Dtype,
    ) -> Result<Self> {
        let preprocess_config = &model_config.preprocessor;
        let mel_extractor = StreamingMelExtractor::new(preprocess_config)?;

        let hop = preprocess_config.hop_samples();
        let subsampling_factor = model_config.encoder.subsampling_factor as usize;
        let frame_duration = (hop as f32 * subsampling_factor as f32)
            / preprocess_config.sample_rate as f32;

        // Create streaming config
        let streaming_config = config.to_streaming_config(model_config.encoder.conv_kernel_size);

        // Create encoder streaming state
        let num_stages = (model_config.encoder.subsampling_factor as f64).log2() as usize;
        let encoder_state = EncoderStreamingState::new(
            streaming_config,
            model_config.encoder.n_layers as usize,
            num_stages,
        );

        Ok(Self {
            config,
            sample_rate: preprocess_config.sample_rate,
            mel_extractor,
            encoder,
            decoder,
            encoder_state,
            decoder_state: None,
            all_tokens: Vec::new(),
            finalized_count: 0,
            total_encoder_frames: 0,
            samples_processed: 0,
            vocabulary,
            frame_duration,
        })
    }

    /// Add audio samples and get transcription update.
    ///
    /// Uses encoder-level caching for efficient streaming.
    pub fn add_audio(&mut self, samples: &[f32]) -> Result<CacheStreamingUpdate> {
        use std::time::Instant;
        let start = Instant::now();

        if samples.is_empty() {
            return Ok(CacheStreamingUpdate::empty());
        }

        self.samples_processed += samples.len();

        // 1. Extract mel features
        let mel_chunk = match self.mel_extractor.add_samples(samples, Dtype::Float32)? {
            Some(mel) => mel,
            None => return Ok(self.build_update(0.0)),
        };

        let mel_frames = mel_chunk.shape()[1];

        // DEBUG: Check mel statistics (should now be normalized)
        if std::env::var("ROSELLAS_DEBUG").is_ok() {
            let mel_data: Vec<f32> = mel_chunk.as_slice().to_vec();
            let mel_mean: f32 = mel_data.iter().sum::<f32>() / mel_data.len() as f32;
            let mel_max = mel_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mel_min = mel_data.iter().cloned().fold(f32::INFINITY, f32::min);
            eprintln!("[DEBUG] Mel (normalized): {} frames, mean={:.3}, min={:.3}, max={:.3}",
                     mel_frames, mel_mean, mel_min, mel_max);
        }

        // Mel is already normalized by StreamingMelExtractor's adaptive per-bin normalizer.
        // No additional normalization needed for encoder-cache mode.

        // 2. Run encoder with streaming state (handles caching internally)
        let (encoder_output, _) = self.encoder.forward_streaming(&mel_chunk, &mut self.encoder_state)?;

        let new_output_frames = encoder_output.shape()[1];

        // DEBUG: Check encoder output
        if std::env::var("ROSELLAS_DEBUG").is_ok() {
            if new_output_frames > 0 {
                let enc_data: Vec<f32> = encoder_output.as_slice().to_vec();
                let enc_mean: f32 = enc_data.iter().sum::<f32>() / enc_data.len() as f32;
                let enc_max = enc_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let enc_min = enc_data.iter().cloned().fold(f32::INFINITY, f32::min);
                eprintln!("[DEBUG] Encoder: {} frames (from {} mel), mean={:.3}, min={:.3}, max={:.3}",
                         new_output_frames, mel_frames, enc_mean, enc_min, enc_max);
            } else {
                eprintln!("[DEBUG] Encoder: 0 frames (buffering {} mel)", mel_frames);
            }
        }

        if new_output_frames == 0 {
            // Subsampling buffering, no output yet
            return Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0));
        }

        // 3. Decode with persistent LSTM state
        // ALL output frames are new (no context discarding needed!)
        let (new_tokens, new_state, _) = self.decoder.decode_chunk(
            &encoder_output,
            self.decoder_state.take(),
            self.total_encoder_frames,
        )?;

        // DEBUG: Check decoder output
        if std::env::var("ROSELLAS_DEBUG").is_ok() {
            eprintln!("[DEBUG] Decoder: {} tokens from {} encoder frames, total_frames={}",
                     new_tokens.len(), new_output_frames, self.total_encoder_frames);
            for tok in &new_tokens {
                let text = self.vocabulary.get(tok.id as usize).cloned().unwrap_or_default();
                eprintln!("[DEBUG]   Token: id={}, frame={}, text={:?}", tok.id, tok.frame, text);
            }
        }

        // 4. Update state
        self.decoder_state = new_state;
        self.total_encoder_frames += new_output_frames;
        self.all_tokens.extend(new_tokens);

        // 5. Update finalization
        self.update_finalization();

        Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0))
    }

    /// Finalize the stream and get final transcription.
    pub fn finalize(&mut self) -> Result<CacheStreamingUpdate> {
        // Flush remaining mel frames
        if let Some(mel_chunk) = self.mel_extractor.flush(Dtype::Float32)? {
            let (encoder_output, _) = self.encoder.forward_streaming(&mel_chunk, &mut self.encoder_state)?;

            let new_output_frames = encoder_output.shape()[1];
            if new_output_frames > 0 {
                let (new_tokens, _, _) = self.decoder.decode_chunk(
                    &encoder_output,
                    self.decoder_state.take(),
                    self.total_encoder_frames,
                )?;

                self.total_encoder_frames += new_output_frames;
                self.all_tokens.extend(new_tokens);
            }
        }

        // Finalize all tokens
        self.finalized_count = self.all_tokens.len();

        Ok(self.build_update(0.0))
    }

    /// Reset for a new utterance.
    pub fn reset(&mut self) {
        self.mel_extractor.reset();
        self.encoder_state.reset();
        self.decoder_state = None;
        self.all_tokens.clear();
        self.finalized_count = 0;
        self.total_encoder_frames = 0;
        self.samples_processed = 0;
    }

    /// Get audio duration processed so far.
    pub fn audio_duration(&self) -> f32 {
        self.samples_processed as f32 / self.sample_rate as f32
    }

    /// Get total token count.
    pub fn total_token_count(&self) -> usize {
        self.all_tokens.len()
    }

    /// Get the encoder streaming state for inspection.
    pub fn encoder_state(&self) -> &EncoderStreamingState {
        &self.encoder_state
    }

    // =========================================================================
    // Internal methods
    // =========================================================================

    fn update_finalization(&mut self) {
        let delay = self.config.finalization_delay_frames;
        let current_frame = self.total_encoder_frames;

        let new_finalized = self.all_tokens.iter()
            .skip(self.finalized_count)
            .take_while(|t| (current_frame - t.frame) as usize >= delay)
            .count();

        self.finalized_count += new_finalized;
    }

    fn build_update(&self, latency_ms: f32) -> CacheStreamingUpdate {
        let finalized_decoded = &self.all_tokens[..self.finalized_count];
        let partial_decoded = &self.all_tokens[self.finalized_count..];

        let finalized = self.decoded_to_aligned(finalized_decoded);
        let partial = self.decoded_to_aligned(partial_decoded);

        let finalized_text: String = finalized.iter()
            .map(|t| t.text.as_str())
            .collect();

        let partial_text = format!(
            "{}{}",
            finalized_text,
            partial.iter().map(|t| t.text.as_str()).collect::<String>()
        );

        CacheStreamingUpdate {
            finalized,
            partial,
            finalized_text,
            partial_text,
            audio_duration: self.audio_duration(),
            chunk_latency_ms: latency_ms,
        }
    }

    fn decoded_to_aligned(&self, tokens: &[DecodedToken]) -> Vec<AlignedToken> {
        tokens.iter()
            .map(|t| {
                let text = self.vocabulary
                    .get(t.id as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("<{}>", t.id));

                let start = t.frame as f32 * self.frame_duration;
                let duration = t.duration_frames.max(1) as f32 * self.frame_duration;

                AlignedToken::new(t.id, text, start, duration, t.confidence)
            })
            .collect()
    }
}

// =============================================================================
// Sliding Window Batch Session
// =============================================================================
//
// This approach processes overlapping windows like true batch mode:
// 1. Accumulate audio into windows (e.g., 3 seconds)
// 2. Process each window completely: batch mel extraction, full encoder, full decode
// 3. Compare with previous window's output to find new text
//
// This works because each window is processed exactly like batch mode.

/// Configuration for sliding window batch streaming.
#[derive(Debug, Clone)]
pub struct SlidingWindowConfig {
    /// Window size in milliseconds (e.g., 3000ms = 3 seconds)
    pub window_ms: u32,
    /// Step size in milliseconds (e.g., 500ms)
    pub step_ms: u32,
}

impl Default for SlidingWindowConfig {
    fn default() -> Self {
        Self {
            window_ms: 3000,
            step_ms: 500,
        }
    }
}

impl SlidingWindowConfig {
    /// Low latency preset (smaller windows, faster updates).
    pub fn low_latency() -> Self {
        Self {
            window_ms: 2000,
            step_ms: 300,
        }
    }

    /// High accuracy preset (larger windows, better context).
    pub fn high_accuracy() -> Self {
        Self {
            window_ms: 5000,
            step_ms: 1000,
        }
    }
}

/// Sliding window batch streaming session.
///
/// Processes overlapping windows using true batch mode (MlxLogMelExtractor
/// with proper per-feature normalization).
pub struct SlidingWindowSession {
    // Model components (cloned for independent processing)
    encoder: ConformerEncoder,
    decoder: TdtDecoder,
    mel_config: rosellas_core::PreprocessConfig,
    vocabulary: Vec<String>,

    // Configuration
    #[allow(dead_code)]
    config: SlidingWindowConfig,
    sample_rate: u32,

    // Audio buffer
    audio_buffer: Vec<f32>,
    window_samples: usize,
    step_samples: usize,

    // State tracking
    samples_processed: usize,
    last_text: String,
    finalized_text: String,

    // Timing
    #[allow(dead_code)]
    frame_duration: f32,
}

impl SlidingWindowSession {
    /// Create a new sliding window session.
    pub fn new(
        encoder: ConformerEncoder,
        decoder: TdtDecoder,
        model_config: &ModelConfig,
        vocabulary: Vec<String>,
        config: SlidingWindowConfig,
    ) -> Result<Self> {
        let sample_rate = model_config.preprocessor.sample_rate;
        let window_samples = (config.window_ms as usize * sample_rate as usize) / 1000;
        let step_samples = (config.step_ms as usize * sample_rate as usize) / 1000;

        // Frame duration for timestamps
        let subsampling_factor = model_config.encoder.subsampling_factor as usize;
        let hop_length = model_config.preprocessor.hop_samples();
        let frame_duration = (hop_length * subsampling_factor) as f32 / sample_rate as f32;

        Ok(Self {
            encoder,
            decoder,
            mel_config: model_config.preprocessor.clone(),
            vocabulary,
            config,
            sample_rate,
            audio_buffer: Vec::with_capacity(window_samples * 2),
            window_samples,
            step_samples,
            samples_processed: 0,
            last_text: String::new(),
            finalized_text: String::new(),
            frame_duration,
        })
    }

    /// Add audio samples and get transcription update.
    pub fn add_audio(&mut self, samples: &[f32]) -> Result<CacheStreamingUpdate> {
        let start = std::time::Instant::now();

        // Add samples to buffer
        self.audio_buffer.extend_from_slice(samples);
        self.samples_processed += samples.len();

        // Check if we have enough for a window
        if self.audio_buffer.len() < self.window_samples {
            return Ok(self.build_update(String::new(), start.elapsed().as_secs_f32() * 1000.0));
        }

        // Process the window using batch mode
        let window: Vec<f32> = self.audio_buffer[..self.window_samples].to_vec();
        let new_text = self.process_window_batch(&window)?;

        // Slide the window forward
        if self.audio_buffer.len() > self.step_samples {
            self.audio_buffer.drain(..self.step_samples);
        }

        // Debug
        if std::env::var("ROSELLAS_DEBUG").is_ok() {
            eprintln!("[DEBUG] Window text: {:?}", new_text);
            eprintln!("[DEBUG] Last text: {:?}", self.last_text);
        }

        // For sliding window with overlap, we want to find what's stable/new
        // Simple approach: output the full text from the latest window
        // More sophisticated: find the longest common suffix between windows
        let output_text = new_text.clone();

        // Update finalized text with the most confident transcription
        if !new_text.is_empty() {
            self.finalized_text = new_text.clone();
            self.last_text = new_text;
        }

        Ok(self.build_update(output_text, start.elapsed().as_secs_f32() * 1000.0))
    }

    /// Process a window using true batch mode.
    fn process_window_batch(&mut self, audio: &[f32]) -> Result<String> {
        use rosellas_audio::MlxLogMelExtractor;

        // Extract mel using batch extractor (with proper per-feature normalization)
        let mel_extractor = MlxLogMelExtractor::new(&self.mel_config)?;
        let mel = mel_extractor.extract(audio, Dtype::Float32)?;

        // Debug
        if std::env::var("ROSELLAS_DEBUG").is_ok() {
            let mel_data: Vec<f32> = mel.as_slice().to_vec();
            let mel_mean: f32 = mel_data.iter().sum::<f32>() / mel_data.len() as f32;
            let mel_max = mel_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mel_min = mel_data.iter().cloned().fold(f32::INFINITY, f32::min);
            eprintln!(
                "[DEBUG] SlidingWindow mel: {} frames, mean={:.3}, min={:.3}, max={:.3}",
                mel.shape()[1], mel_mean, mel_min, mel_max
            );
        }

        // Run encoder (full forward, not streaming)
        let (encoder_output, _) = self.encoder.forward(&mel, None)?;

        // Decode (fresh decoder state for each window)
        let (tokens, _, _) = self.decoder.decode_chunk(&encoder_output, None, 0)?;

        // Convert tokens to text
        let text: String = tokens
            .iter()
            .filter_map(|t| self.vocabulary.get(t.id as usize))
            .cloned()
            .collect();

        Ok(text)
    }

    /// Finalize and get remaining transcription.
    pub fn finalize(&mut self) -> Result<CacheStreamingUpdate> {
        let start = std::time::Instant::now();

        // Process any remaining audio
        if self.audio_buffer.len() > self.sample_rate as usize / 4 {
            // At least 250ms of audio - clone to avoid borrow conflict
            let remaining_audio = self.audio_buffer.clone();
            let text = self.process_window_batch(&remaining_audio)?;
            self.finalized_text = text;
        } else {
            self.finalized_text = self.last_text.clone();
        }

        Ok(self.build_update(
            self.finalized_text.clone(),
            start.elapsed().as_secs_f32() * 1000.0,
        ))
    }

    /// Reset for new utterance.
    pub fn reset(&mut self) {
        self.audio_buffer.clear();
        self.samples_processed = 0;
        self.last_text.clear();
        self.finalized_text.clear();
    }

    /// Get audio duration processed.
    pub fn audio_duration(&self) -> f32 {
        self.samples_processed as f32 / self.sample_rate as f32
    }

    fn build_update(&self, partial_text: String, latency_ms: f32) -> CacheStreamingUpdate {
        CacheStreamingUpdate {
            finalized: vec![],
            partial: vec![],
            finalized_text: self.finalized_text.clone(),
            partial_text,
            audio_duration: self.audio_duration(),
            chunk_latency_ms: latency_ms,
        }
    }
}

// =============================================================================
// Verified Streaming Session (Greedy + Stable with Timestamp Verification)
// =============================================================================
//
// Two-tier streaming with timestamp-based verification:
//
// GREEDY (5s window, ~500ms updates):
//   - Fast tentative output
//   - Rolling window from frontier
//   - Output shown immediately but may change
//
// STABLE (every ~5s, from frontier):
//   - Processes from last verified endpoint to now
//   - Uses full batch per-feature normalization
//   - AUTHORITY - replaces greedy output
//   - End timestamp becomes new frontier
//
// The stable's verified end timestamp becomes the new starting point,
// so we never reprocess verified audio.

/// Source of a token/revision
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenSource {
    /// From greedy pass (tentative)
    Greedy,
    /// From stable pass (verified at sentence boundary)
    Stable,
    /// From full rescan (highest authority)
    Rescan,
}

/// A revision to a token's text or timestamp
#[derive(Debug, Clone)]
pub struct TokenRevision {
    /// Source that made this revision
    pub source: TokenSource,
    /// Previous text (if changed)
    pub old_text: Option<String>,
    /// Previous start timestamp
    pub old_start_ms: u32,
    /// Previous end timestamp
    pub old_end_ms: u32,
    /// Timestamp drift (new - old) in ms
    pub drift_ms: i32,
}

/// Token with absolute timestamp in the audio stream.
#[derive(Debug, Clone)]
pub struct TimestampedToken {
    /// Token ID
    pub id: i32,
    /// Token text
    pub text: String,
    /// Absolute start time in milliseconds from stream start
    pub abs_start_ms: u32,
    /// Absolute end time in milliseconds
    pub abs_end_ms: u32,
    /// Confidence score
    pub confidence: f32,
    /// Whether this token has been verified by stable/rescan
    pub verified: bool,
    /// Source of this token
    pub source: TokenSource,
    /// Whether this token is a timing anchor (sentence boundary, high confidence)
    pub is_anchor: bool,
    /// Revision history
    pub revisions: Vec<TokenRevision>,
}

impl TimestampedToken {
    /// Check if this token is a sentence-ending punctuation
    pub fn is_sentence_end(&self) -> bool {
        self.text.ends_with('.') || self.text.ends_with('?') || self.text.ends_with('!')
            || self.text == "." || self.text == "?" || self.text == "!"
    }

    /// Check if this token starts with a plosive consonant (good timing anchor)
    pub fn starts_with_plosive(&self) -> bool {
        let text = self.text.trim_start_matches('▁').to_lowercase();
        text.starts_with('p') || text.starts_with('t') || text.starts_with('k')
            || text.starts_with('b') || text.starts_with('d') || text.starts_with('g')
    }

    /// Calculate anchor confidence (0-1, higher = better anchor)
    pub fn anchor_confidence(&self) -> f32 {
        let mut score = self.confidence;

        // Sentence boundaries are great anchors
        if self.is_sentence_end() {
            score += 0.3;
        }

        // Plosives have clear onsets
        if self.starts_with_plosive() {
            score += 0.1;
        }

        // Word-initial tokens (▁) are better anchors
        if self.text.starts_with('▁') {
            score += 0.05;
        }

        score.min(1.0)
    }
}

/// Configuration for verified streaming.
///
/// Uses natural speech boundaries (silence, sentence endings) for segmentation
/// rather than arbitrary timing intervals. Full rescans provide highest accuracy.
#[derive(Debug, Clone)]
pub struct VerifiedStreamingConfig {
    /// Greedy window size in milliseconds (default: 10000ms)
    /// Larger window = more context = better accuracy.
    pub greedy_window_ms: u32,
    /// Greedy update interval in milliseconds (default: 500ms)
    pub greedy_interval_ms: u32,
    /// Minimum audio for stable processing in milliseconds (default: 1000ms)
    pub min_stable_audio_ms: u32,
    /// Silence duration to trigger stable processing (default: 500ms)
    /// Stable runs when speaker pauses, letting natural boundaries segment.
    pub silence_trigger_ms: u32,
    /// Silence threshold (RMS) - below this is considered silence (default: 0.01)
    pub silence_threshold: f32,
    /// Maximum audio to accumulate before forcing stable (default: 30000ms)
    pub max_accumulate_ms: u32,
    /// Long silence duration to trigger full rescan (default: 2000ms)
    /// When speaker stops for this long, do full rescan for best accuracy.
    pub long_silence_ms: u32,
    /// Periodic rescan interval in milliseconds (default: 30000ms)
    /// Full rescan every N ms for accumulated error correction.
    pub rescan_interval_ms: u32,
    /// Voice Activity Detection configuration (optional).
    /// When enabled, VAD filters out silence to prevent hallucinations
    /// and provides speech start/end events.
    #[cfg(feature = "vad")]
    pub vad: Option<VadConfig>,
}

impl Default for VerifiedStreamingConfig {
    fn default() -> Self {
        Self {
            greedy_window_ms: 10000,     // 10s window for better context
            greedy_interval_ms: 500,
            min_stable_audio_ms: 1000,
            silence_trigger_ms: 500,
            silence_threshold: 0.01,
            max_accumulate_ms: 30000,
            long_silence_ms: 2000,       // 2s silence triggers rescan
            rescan_interval_ms: 30000,   // Rescan every 30s
            #[cfg(feature = "vad")]
            vad: None,                   // VAD disabled by default
        }
    }
}

impl VerifiedStreamingConfig {
    /// Lower latency with faster updates.
    pub fn low_latency() -> Self {
        Self {
            greedy_window_ms: 5000,      // 5s window
            greedy_interval_ms: 300,
            min_stable_audio_ms: 500,
            silence_trigger_ms: 300,
            silence_threshold: 0.01,
            max_accumulate_ms: 20000,
            long_silence_ms: 1500,       // 1.5s for rescan
            rescan_interval_ms: 20000,   // Rescan every 20s
            #[cfg(feature = "vad")]
            vad: None,
        }
    }

    /// Higher accuracy with longer context.
    pub fn high_accuracy() -> Self {
        Self {
            greedy_window_ms: 15000,     // 15s window
            greedy_interval_ms: 500,
            min_stable_audio_ms: 2000,
            silence_trigger_ms: 800,
            silence_threshold: 0.01,
            max_accumulate_ms: 60000,
            long_silence_ms: 2500,       // 2.5s for rescan
            rescan_interval_ms: 45000,   // Rescan every 45s
            #[cfg(feature = "vad")]
            vad: None,
        }
    }

    /// Enable VAD with the given configuration.
    #[cfg(feature = "vad")]
    pub fn with_vad(mut self, vad_config: VadConfig) -> Self {
        self.vad = Some(vad_config);
        self
    }

    /// Enable VAD with default settings.
    #[cfg(feature = "vad")]
    pub fn with_default_vad(mut self) -> Self {
        self.vad = Some(VadConfig::default());
        self
    }
}

/// Result from verified streaming.
#[derive(Debug, Clone)]
pub struct VerifiedStreamingUpdate {
    /// Verified tokens (from stable/rescan, won't change)
    pub verified: Vec<TimestampedToken>,
    /// Tentative tokens (from greedy, may change)
    pub tentative: Vec<TimestampedToken>,
    /// Full text (verified + tentative)
    pub text: String,
    /// Verified text only
    pub verified_text: String,
    /// Tentative text only
    pub tentative_text: String,
    /// Verification frontier in milliseconds
    pub frontier_ms: u32,
    /// Processing latency for this update
    pub latency_ms: f32,
    /// Voice Activity Detection event (if VAD enabled).
    /// Indicates whether speech was detected in this audio chunk.
    #[cfg(feature = "vad")]
    pub vad_event: Option<VadEvent>,
}

/// Verified streaming session with greedy preview and stable verification.
pub struct VerifiedStreamingSession {
    // Model components
    encoder: ConformerEncoder,
    decoder: TdtDecoder,
    mel_config: rosellas_core::PreprocessConfig,
    vocabulary: Vec<String>,

    // Configuration
    config: VerifiedStreamingConfig,
    sample_rate: u32,

    // Audio buffers
    // complete_audio stores audio from `audio_base_samples` onward (not from absolute start)
    // This allows trimming confirmed audio to bound memory usage
    complete_audio: Vec<f32>,    // Audio from audio_base_samples to now
    audio_base_samples: usize,   // Samples trimmed from start (for absolute timestamp calculation)
    working_audio: Vec<f32>,     // Audio from last stable frontier - for stable
    greedy_buffer: Vec<f32>,     // Rolling window for greedy (10s default)

    // Timing
    total_samples: usize,        // Total samples received
    frontier_samples: usize,     // Samples up to stable verification frontier
    greedy_window_samples: usize,

    // CONFIRMED FRONTIER - audio we've definitively transcribed and won't reprocess
    // This is the key optimization: once stable confirms a sentence boundary,
    // we never need to re-decode that audio again.
    confirmed_samples: usize,                           // Samples we're 100% sure about
    confirmed_tokens: Vec<TimestampedToken>,            // Tokens from confirmed audio
    confirmed_encoder_frames: i32,                      // Encoder frames at confirmed point

    // Processing tracking (by samples)
    last_greedy_samples: usize,
    greedy_interval_samples: usize,

    // Rescan tracking
    last_rescan_samples: usize,       // When we last did full rescan
    rescan_interval_samples: usize,   // How often to rescan (e.g., 30s)
    long_silence_samples: usize,      // Silence threshold for rescan trigger (2s)

    // Silence detection for natural segmentation
    silence_samples: usize,       // Consecutive samples below threshold
    silence_threshold: f32,       // Energy threshold (RMS)
    silence_trigger_samples: usize, // Samples of silence to trigger stable (500ms)
    max_accumulate_samples: usize, // Safety limit for accumulation

    // Token state (by source)
    rescan_tokens: Vec<TimestampedToken>,    // From full rescan (highest quality)
    stable_tokens: Vec<TimestampedToken>,    // From stable passes
    tentative_tokens: Vec<TimestampedToken>, // From greedy (preview)

    // Merged output
    verified_tokens: Vec<TimestampedToken>,  // Best merged output

    // Frame timing
    frame_duration_ms: f32,

    // Debug flag (cached to avoid repeated env var lookups)
    debug: bool,

    // Voice Activity Detection (optional)
    #[cfg(feature = "vad")]
    vad: Option<VadProcessor>,
    #[cfg(feature = "vad")]
    last_vad_event: Option<VadEvent>,
}

impl VerifiedStreamingSession {
    /// Create a new verified streaming session.
    pub fn new(
        encoder: ConformerEncoder,
        decoder: TdtDecoder,
        model_config: &rosellas_core::ModelConfig,
        vocabulary: Vec<String>,
        config: VerifiedStreamingConfig,
    ) -> Result<Self> {
        let sample_rate = model_config.preprocessor.sample_rate;
        let greedy_window_samples = (config.greedy_window_ms as usize * sample_rate as usize) / 1000;

        // Frame duration for timestamp conversion
        let subsampling_factor = model_config.encoder.subsampling_factor as usize;
        let hop_length = model_config.preprocessor.hop_samples();
        let frame_duration_ms = (hop_length * subsampling_factor) as f32 * 1000.0 / sample_rate as f32;

        // Convert config to samples
        let greedy_interval_samples = (config.greedy_interval_ms as usize * sample_rate as usize) / 1000;
        let silence_trigger_samples = (config.silence_trigger_ms as usize * sample_rate as usize) / 1000;
        let max_accumulate_samples = (config.max_accumulate_ms as usize * sample_rate as usize) / 1000;
        let long_silence_samples = (config.long_silence_ms as usize * sample_rate as usize) / 1000;
        let rescan_interval_samples = (config.rescan_interval_ms as usize * sample_rate as usize) / 1000;

        // Initialize VAD if configured
        #[cfg(feature = "vad")]
        let vad = match &config.vad {
            Some(vad_config) => Some(VadProcessor::new(vad_config.clone())?),
            None => None,
        };

        Ok(Self {
            encoder,
            decoder,
            mel_config: model_config.preprocessor.clone(),
            vocabulary,
            config: config.clone(),
            sample_rate,
            // Audio buffers - capacity for ~60s unconfirmed audio (confirmed gets trimmed)
            complete_audio: Vec::with_capacity(sample_rate as usize * 60),
            audio_base_samples: 0,
            working_audio: Vec::with_capacity(sample_rate as usize * 60),
            greedy_buffer: Vec::with_capacity(greedy_window_samples * 2),
            // Timing
            total_samples: 0,
            frontier_samples: 0,
            greedy_window_samples,
            // Confirmed frontier (starts at 0 - nothing confirmed yet)
            confirmed_samples: 0,
            confirmed_tokens: Vec::new(),
            confirmed_encoder_frames: 0,
            // Processing tracking
            last_greedy_samples: 0,
            greedy_interval_samples,
            // Rescan tracking
            last_rescan_samples: 0,
            rescan_interval_samples,
            long_silence_samples,
            // Silence detection
            silence_samples: 0,
            silence_threshold: config.silence_threshold,
            silence_trigger_samples,
            max_accumulate_samples,
            // Token state
            rescan_tokens: Vec::new(),
            stable_tokens: Vec::new(),
            tentative_tokens: Vec::new(),
            verified_tokens: Vec::new(),
            frame_duration_ms,
            // Cache debug flag once at startup
            debug: std::env::var("ROSELLAS_DEBUG").is_ok(),
            // VAD
            #[cfg(feature = "vad")]
            vad,
            #[cfg(feature = "vad")]
            last_vad_event: None,
        })
    }

    /// Add audio samples and get transcription update.
    pub fn add_audio(&mut self, samples: &[f32]) -> Result<VerifiedStreamingUpdate> {
        let start = std::time::Instant::now();

        // Process VAD if enabled
        #[cfg(feature = "vad")]
        let vad_event = if let Some(ref mut vad) = self.vad {
            // Get the latest VAD event from processing this chunk
            let event = vad.process_latest(samples);
            if let Some(ref e) = event {
                self.last_vad_event = Some(*e);

                // Debug VAD events
                if self.debug {
                    match e {
                        VadEvent::SpeechStart => eprintln!("[DEBUG] VAD: Speech started"),
                        VadEvent::SpeechEnd => eprintln!("[DEBUG] VAD: Speech ended"),
                        VadEvent::Speaking { probability } => {
                            eprintln!("[DEBUG] VAD: Speaking (prob={probability:.2})");
                        }
                        VadEvent::Silent => { /* Don't spam silence */ }
                    }
                }
            }
            event
        } else {
            None
        };

        // Add to ALL buffers
        self.complete_audio.extend_from_slice(samples);  // Never trimmed - for rescans
        self.working_audio.extend_from_slice(samples);   // From last stable frontier
        self.greedy_buffer.extend_from_slice(samples);   // Rolling window
        self.total_samples += samples.len();

        // Trim greedy buffer to window size
        if self.greedy_buffer.len() > self.greedy_window_samples {
            let trim = self.greedy_buffer.len() - self.greedy_window_samples;
            self.greedy_buffer.drain(..trim);
        }

        // Detect silence for natural segmentation
        // Use VAD if enabled, otherwise fall back to RMS threshold
        #[cfg(feature = "vad")]
        let is_silence = if self.vad.is_some() {
            // Use VAD for silence detection
            vad_event.map_or(true, |e| e.is_silent())
        } else {
            // Fall back to RMS
            let rms: f32 = (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt();
            rms < self.silence_threshold
        };

        #[cfg(not(feature = "vad"))]
        let is_silence = {
            let rms: f32 = (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt();
            rms < self.silence_threshold
        };

        if is_silence {
            self.silence_samples += samples.len();
        } else {
            self.silence_samples = 0;
        }

        // Process greedy if interval elapsed (by samples) and enough audio
        let greedy_samples_since_last = self.total_samples - self.last_greedy_samples;
        if greedy_samples_since_last >= self.greedy_interval_samples
            && self.greedy_buffer.len() >= self.sample_rate as usize // At least 1s
        {
            self.process_greedy()?;
            self.last_greedy_samples = self.total_samples;
        }

        // Check for full rescan triggers:
        // 1. Long silence (2s+) - end of utterance, rescan everything
        // 2. Periodic interval (30s) - correct accumulated errors
        let samples_since_rescan = self.total_samples - self.last_rescan_samples;
        let long_silence_trigger = self.silence_samples >= self.long_silence_samples
            && self.complete_audio.len() >= self.sample_rate as usize * 2; // At least 2s audio
        let periodic_rescan_trigger = samples_since_rescan >= self.rescan_interval_samples
            && self.complete_audio.len() >= self.sample_rate as usize * 5; // At least 5s audio

        if long_silence_trigger || periodic_rescan_trigger {
            if self.debug {
                if long_silence_trigger {
                    eprintln!("[DEBUG] Long silence ({:.1}s), triggering FULL RESCAN from start",
                             self.silence_samples as f32 / self.sample_rate as f32);
                } else {
                    eprintln!("[DEBUG] Periodic rescan ({:.1}s since last), triggering FULL RESCAN",
                             samples_since_rescan as f32 / self.sample_rate as f32);
                }
            }
            self.full_rescan()?;
            self.last_rescan_samples = self.total_samples;
            self.silence_samples = 0;
            return Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0));
        }

        // Process stable when:
        // 1. Silence detected (natural pause) - let speaker's pauses segment, OR
        // 2. Max accumulation reached (safety limit)
        let min_stable_samples = (self.config.min_stable_audio_ms as usize * self.sample_rate as usize) / 1000;
        let silence_trigger = self.silence_samples >= self.silence_trigger_samples
            && self.working_audio.len() >= min_stable_samples;
        let max_trigger = self.working_audio.len() >= self.max_accumulate_samples;

        if silence_trigger || max_trigger {
            if self.debug {
                if silence_trigger {
                    eprintln!("[DEBUG] Silence detected ({:.0}ms), triggering stable",
                             self.silence_samples as f32 * 1000.0 / self.sample_rate as f32);
                } else {
                    eprintln!("[DEBUG] Max accumulation reached, triggering stable");
                }
            }
            self.process_stable()?;
            self.silence_samples = 0; // Reset after processing
        }

        Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0))
    }

    /// Process greedy window (fast tentative output).
    fn process_greedy(&mut self) -> Result<()> {
        use rosellas_audio::MlxLogMelExtractor;

        if self.greedy_buffer.is_empty() {
            return Ok(());
        }

        // Calculate offset: where does this buffer start in absolute time?
        let buffer_start_samples = self.total_samples - self.greedy_buffer.len();
        let offset_ms = (buffer_start_samples * 1000 / self.sample_rate as usize) as u32;

        // Extract mel using batch extractor
        let mel_extractor = MlxLogMelExtractor::new(&self.mel_config)?;
        let mel = mel_extractor.extract(&self.greedy_buffer, Dtype::Float32)?;

        // Debug
        if self.debug {
            let max_amp = self.greedy_buffer.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            eprintln!("[DEBUG] Greedy: {} samples from {}ms, {} mel frames, max_amp={:.4}",
                     self.greedy_buffer.len(), offset_ms, mel.shape()[1], max_amp);
        }

        // Run encoder and decoder
        let (encoder_output, _) = self.encoder.forward(&mel, None)?;
        let (tokens, _, _) = self.decoder.decode_chunk(&encoder_output, None, 0)?;

        // Convert to timestamped tokens with absolute times
        self.tentative_tokens = tokens
            .iter()
            .filter_map(|t| {
                let text = self.vocabulary.get(t.id as usize)?.clone();
                let frame_start_ms = (t.frame as f32 * self.frame_duration_ms) as u32;
                let frame_end_ms = frame_start_ms + (t.duration_frames.max(1) as f32 * self.frame_duration_ms) as u32;

                let mut token = TimestampedToken {
                    id: t.id,
                    text,
                    abs_start_ms: offset_ms + frame_start_ms,
                    abs_end_ms: offset_ms + frame_end_ms,
                    confidence: t.confidence,
                    verified: false,
                    source: TokenSource::Greedy,
                    is_anchor: false,
                    revisions: Vec::new(),
                };
                // Mark as anchor if high confidence
                token.is_anchor = token.anchor_confidence() > 0.8;
                Some(token)
            })
            .collect();

        // Debug: show what greedy produced
        if self.debug {
            let text: String = self.tentative_tokens.iter().map(|t| t.text.as_str()).collect();
            eprintln!("[DEBUG] Greedy output: {:?}", text);
        }

        Ok(())
    }

    /// Incremental rescan from confirmed frontier - avoids reprocessing confirmed audio.
    ///
    /// Only processes audio from `confirmed_samples` to end, then combines with
    /// `confirmed_tokens` for the final output. This is O(n) instead of O(n²).
    fn full_rescan(&mut self) -> Result<()> {
        use rosellas_audio::MlxLogMelExtractor;

        if self.complete_audio.is_empty() {
            return Ok(());
        }

        // Calculate absolute positions
        let total_absolute_samples = self.audio_base_samples + self.complete_audio.len();
        let total_duration_ms = total_absolute_samples * 1000 / self.sample_rate as usize;
        let confirmed_duration_ms = self.confirmed_samples * 1000 / self.sample_rate as usize;

        // Check if we have unconfirmed audio to process
        // complete_audio starts at audio_base_samples, so index relative to that
        let unconfirmed_start = self.confirmed_samples.saturating_sub(self.audio_base_samples);
        let unconfirmed_audio = if unconfirmed_start < self.complete_audio.len() {
            &self.complete_audio[unconfirmed_start..]
        } else {
            // Everything is confirmed - just use confirmed_tokens as output
            if self.debug {
                eprintln!("[DEBUG] RESCAN: All audio confirmed, using {} confirmed tokens",
                         self.confirmed_tokens.len());
            }
            self.verified_tokens = self.confirmed_tokens.clone();
            self.rescan_tokens = self.confirmed_tokens.clone();
            self.frontier_samples = self.complete_audio.len();
            self.working_audio.clear();
            return Ok(());
        };

        // Debug
        if self.debug {
            eprintln!("[DEBUG] INCREMENTAL RESCAN: {} samples from {}ms to {}ms ({:.1}s unconfirmed)",
                     unconfirmed_audio.len(),
                     confirmed_duration_ms,
                     total_duration_ms,
                     unconfirmed_audio.len() as f32 / self.sample_rate as f32);
            eprintln!("[DEBUG] Keeping {} confirmed tokens from 0-{}ms",
                     self.confirmed_tokens.len(), confirmed_duration_ms);
        }

        // Extract mel from UNCONFIRMED audio only
        let mel_extractor = MlxLogMelExtractor::new(&self.mel_config)?;
        let mel = mel_extractor.extract(unconfirmed_audio, Dtype::Float32)?;

        // Run encoder (fresh state for this segment)
        let (encoder_output, _) = self.encoder.forward(&mel, None)?;

        // Decode with fresh state (we don't need to continue from confirmed state
        // because we're doing a rescan - the decoder will re-establish context)
        let (tokens, _, _) = self.decoder.decode_chunk(&encoder_output, None, 0)?;

        // Convert to timestamped tokens with offset from confirmed position
        let offset_ms = confirmed_duration_ms as u32;
        let new_tokens: Vec<TimestampedToken> = tokens
            .iter()
            .filter_map(|t| {
                let text = self.vocabulary.get(t.id as usize)?.clone();
                // Skip blank/dot/space tokens
                if text.chars().all(|c| c == '.' || c == '▁' || c.is_whitespace()) {
                    return None;
                }
                let frame_start_ms = (t.frame as f32 * self.frame_duration_ms) as u32;
                let frame_end_ms = frame_start_ms + (t.duration_frames as f32 * self.frame_duration_ms) as u32;
                let mut token = TimestampedToken {
                    id: t.id,
                    text,
                    abs_start_ms: offset_ms + frame_start_ms,  // Offset from confirmed end
                    abs_end_ms: offset_ms + frame_end_ms,
                    confidence: t.confidence,
                    verified: true,  // Rescan = highest quality
                    source: TokenSource::Rescan,
                    is_anchor: false,
                    revisions: Vec::new(),
                };
                token.is_anchor = token.anchor_confidence() > 0.8;
                Some(token)
            })
            .collect();

        // Combine confirmed + new tokens
        let mut combined_tokens = self.confirmed_tokens.clone();
        combined_tokens.extend(new_tokens.clone());

        // Measure drift: compare old verified_tokens with new combined_tokens
        if std::env::var("ROSELLAS_DEBUG").is_ok() && !self.verified_tokens.is_empty() {
            self.measure_and_log_drift(&combined_tokens);
        }

        // Output is confirmed + new tokens
        self.rescan_tokens = combined_tokens.clone();
        self.verified_tokens = combined_tokens;

        // Reset stable tokens (will rebuild from new frontier)
        self.stable_tokens.clear();

        // Update frontier to end of rescan (absolute position)
        self.frontier_samples = total_absolute_samples;

        // Clear working audio (start fresh from new frontier)
        self.working_audio.clear();

        // Debug
        if self.debug {
            let text: String = self.verified_tokens.iter().map(|t| t.text.as_str()).collect();
            eprintln!("[DEBUG] RESCAN complete: {} confirmed + {} new = {} total tokens",
                     self.confirmed_tokens.len(), new_tokens.len(), self.verified_tokens.len());
            eprintln!("[DEBUG] Text: {:?}", text);
        }

        Ok(())
    }

    /// Process stable (authority, verifies and advances frontier).
    fn process_stable(&mut self) -> Result<()> {
        use rosellas_audio::MlxLogMelExtractor;

        if self.working_audio.is_empty() {
            return Ok(());
        }

        // Stable processes from frontier to now
        let offset_ms = (self.frontier_samples * 1000 / self.sample_rate as usize) as u32;

        // Debug
        if self.debug {
            eprintln!("[DEBUG] Stable: {} samples from frontier {}ms",
                     self.working_audio.len(), offset_ms);
        }

        // Extract mel using batch extractor (proper per-feature normalization)
        let mel_extractor = MlxLogMelExtractor::new(&self.mel_config)?;
        let mel = mel_extractor.extract(&self.working_audio, Dtype::Float32)?;

        // Run encoder and decoder
        let (encoder_output, _) = self.encoder.forward(&mel, None)?;
        let (tokens, _, _) = self.decoder.decode_chunk(&encoder_output, None, 0)?;

        // Convert to verified timestamped tokens
        let stable_tokens: Vec<TimestampedToken> = tokens
            .iter()
            .filter_map(|t| {
                let text = self.vocabulary.get(t.id as usize)?.clone();
                let frame_start_ms = (t.frame as f32 * self.frame_duration_ms) as u32;
                let frame_end_ms = frame_start_ms + (t.duration_frames.max(1) as f32 * self.frame_duration_ms) as u32;

                let mut token = TimestampedToken {
                    id: t.id,
                    text,
                    abs_start_ms: offset_ms + frame_start_ms,
                    abs_end_ms: offset_ms + frame_end_ms,
                    confidence: t.confidence,
                    verified: true, // Stable output is verified
                    source: TokenSource::Stable,
                    is_anchor: false,
                    revisions: Vec::new(),
                };
                token.is_anchor = token.anchor_confidence() > 0.8;
                Some(token)
            })
            .collect();

        // Filter out blank/space-only tokens, but keep punctuation
        let meaningful_tokens: Vec<_> = stable_tokens
            .into_iter()
            .filter(|t| {
                // Keep if it has any non-blank, non-space character
                t.text.chars().any(|c| c != '.' && c != '▁' && !c.is_whitespace())
                // OR if it's sentence-ending punctuation
                || t.text == "." || t.text == "?" || t.text == "!"
            })
            .collect();

        if !meaningful_tokens.is_empty() {
            // Find the last SENTENCE-ENDING token (., ?, !) for natural segmentation
            // Check both ends_with (for attached punctuation) and exact match (for standalone punctuation)
            let sentence_end_idx = meaningful_tokens.iter()
                .rposition(|t| {
                    t.text.ends_with('.') || t.text.ends_with('?') || t.text.ends_with('!')
                    || t.text == "." || t.text == "?" || t.text == "!"
                });

            if let Some(idx) = sentence_end_idx {
                // Natural sentence boundary found - verify up to there
                let tokens_to_verify: Vec<_> = meaningful_tokens[..=idx].to_vec();
                let frontier_ms = tokens_to_verify.last().map(|t| t.abs_end_ms).unwrap_or(0);

                // Check if we have actual speech content (not just dots/punctuation)
                let has_speech = tokens_to_verify.iter().any(|t| {
                    t.text.chars().any(|c| c.is_alphabetic())
                });

                if has_speech {
                    // Find the last WORD token (not punctuation) for frontier
                    // This prevents advancing past speech that follows punctuation
                    let last_word_end = tokens_to_verify.iter()
                        .filter(|t| t.text.chars().any(|c| c.is_alphabetic()))
                        .map(|t| t.abs_end_ms)
                        .max()
                        .unwrap_or(frontier_ms);

                    // Debug
                    if self.debug {
                        let text: String = tokens_to_verify.iter().map(|t| t.text.as_str()).collect();
                        eprintln!("[DEBUG] Stable verified (sentence): {:?}, frontier: {}ms (last word: {}ms)",
                                 text, frontier_ms, last_word_end);
                    }

                    // CONFIRMED FRONTIER UPDATE:
                    // This sentence boundary is now confirmed - we never need to reprocess this audio
                    let confirmed_end_ms = frontier_ms;
                    let new_confirmed_samples = (confirmed_end_ms as usize * self.sample_rate as usize) / 1000;

                    if new_confirmed_samples > self.confirmed_samples {
                        // Move these tokens to confirmed (they're final)
                        for tok in &tokens_to_verify {
                            let mut confirmed_tok = tok.clone();
                            confirmed_tok.verified = true;
                            confirmed_tok.source = TokenSource::Stable;
                            self.confirmed_tokens.push(confirmed_tok);
                        }

                        // Calculate encoder frames for confirmed audio
                        // (samples / hop_length) / subsampling_factor
                        let hop = self.mel_config.hop_samples();
                        let subsampling = 4; // Typical conformer subsampling
                        self.confirmed_encoder_frames =
                            (new_confirmed_samples / hop / subsampling) as i32;
                        self.confirmed_samples = new_confirmed_samples;

                        // MEMORY OPTIMIZATION: Trim confirmed audio from complete_audio
                        // to bound memory usage for long recordings
                        let samples_to_trim = new_confirmed_samples.saturating_sub(self.audio_base_samples);
                        if samples_to_trim > 0 && samples_to_trim < self.complete_audio.len() {
                            self.complete_audio.drain(..samples_to_trim);
                            self.audio_base_samples = new_confirmed_samples;

                            if self.debug {
                                eprintln!("[DEBUG] Trimmed {} samples, complete_audio now {} samples",
                                         samples_to_trim, self.complete_audio.len());
                            }
                        }

                        if self.debug {
                            eprintln!("[DEBUG] CONFIRMED {} tokens up to {}ms ({} samples, {} enc frames)",
                                     self.confirmed_tokens.len(), confirmed_end_ms,
                                     new_confirmed_samples, self.confirmed_encoder_frames);
                        }
                    }

                    // ACCUMULATE verified tokens from each sentence
                    self.verified_tokens.extend(tokens_to_verify);

                    // Advance frontier to last word end (not trailing punctuation)
                    self.advance_frontier(last_word_end);
                } else {
                    // Only dots/punctuation - don't advance, wait for real speech
                    if self.debug {
                        eprintln!("[DEBUG] Stable: dots only, not advancing frontier");
                    }
                }
            } else {
                // No sentence boundary yet - update tentative but don't finalize
                // Keep the current verified_tokens and frontier, just update what we show
                if self.debug {
                    let text: String = meaningful_tokens.iter().map(|t| t.text.as_str()).collect();
                    eprintln!("[DEBUG] Stable (no sentence boundary): {:?}, frontier stays at {}ms", text, self.frontier_ms());
                }
                // Store as tentative for display, will be replaced when sentence ends
                self.tentative_tokens = meaningful_tokens;
            }
        }

        Ok(())
    }

    /// Advance the verification frontier.
    fn advance_frontier(&mut self, new_frontier_ms: u32) {
        let new_frontier_samples = (new_frontier_ms as usize * self.sample_rate as usize) / 1000;

        if new_frontier_samples > self.frontier_samples {
            // Calculate how many samples to trim from working_audio
            let samples_to_trim = new_frontier_samples - self.frontier_samples;

            if samples_to_trim < self.working_audio.len() {
                self.working_audio.drain(..samples_to_trim);
            } else {
                self.working_audio.clear();
            }

            self.frontier_samples = new_frontier_samples;
        }
    }

    /// Finalize and get final transcription.
    /// Does a FULL RESCAN from start for highest accuracy.
    pub fn finalize(&mut self) -> Result<VerifiedStreamingUpdate> {
        let start = std::time::Instant::now();

        // FULL RESCAN from start - like batch mode
        if !self.complete_audio.is_empty() {
            if self.debug {
                eprintln!("[DEBUG] Finalize: FULL RESCAN of {} samples ({:.1}s)",
                         self.complete_audio.len(),
                         self.complete_audio.len() as f32 / self.sample_rate as f32);
            }
            self.full_rescan()?;
        }

        // If rescan produced nothing, fall back to tentative
        if self.verified_tokens.is_empty() && !self.tentative_tokens.is_empty() {
            for t in &mut self.tentative_tokens {
                t.verified = true;
            }
            self.verified_tokens = std::mem::take(&mut self.tentative_tokens);
        }

        Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0))
    }

    /// Reset for new utterance.
    pub fn reset(&mut self) {
        self.complete_audio.clear();
        self.audio_base_samples = 0;
        self.working_audio.clear();
        self.greedy_buffer.clear();
        self.total_samples = 0;
        self.frontier_samples = 0;
        // Reset confirmed frontier
        self.confirmed_samples = 0;
        self.confirmed_tokens.clear();
        self.confirmed_encoder_frames = 0;
        // Reset processing tracking
        self.last_greedy_samples = 0;
        self.last_rescan_samples = 0;
        self.silence_samples = 0;
        self.rescan_tokens.clear();
        self.stable_tokens.clear();
        self.tentative_tokens.clear();
        self.verified_tokens.clear();
    }

    /// Get current frontier in milliseconds.
    pub fn frontier_ms(&self) -> u32 {
        (self.frontier_samples * 1000 / self.sample_rate as usize) as u32
    }

    fn build_update(&self, latency_ms: f32) -> VerifiedStreamingUpdate {
        // Combine verified + tentative for full text
        // Only include tentative tokens AFTER the verified portion
        let frontier = self.frontier_ms();

        // Convert sentencepiece word boundary to space and clean up dots
        let cleanup = |s: &str| -> String {
            s.replace('▁', " ")
             .replace("...", " ")  // Remove ellipsis
             .replace("..", " ")
             .split_whitespace()
             .filter(|w| !w.chars().all(|c| c == '.'))  // Remove dot-only words
             .collect::<Vec<_>>()
             .join(" ")
        };

        let verified_raw: String = self.verified_tokens
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        let verified_text = cleanup(&verified_raw);

        let tentative_after_frontier: Vec<&TimestampedToken> = self.tentative_tokens
            .iter()
            .filter(|t| t.abs_start_ms >= frontier)
            .collect();

        let tentative_raw: String = tentative_after_frontier
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        let tentative_text = cleanup(&tentative_raw);

        let text = if !verified_text.is_empty() && !tentative_text.is_empty() {
            format!("{} {}", verified_text, tentative_text)
        } else {
            format!("{}{}", verified_text, tentative_text)
        };

        VerifiedStreamingUpdate {
            verified: self.verified_tokens.clone(),
            tentative: self.tentative_tokens.clone(),
            text,
            verified_text,
            tentative_text,
            frontier_ms: frontier,
            latency_ms,
            #[cfg(feature = "vad")]
            vad_event: self.last_vad_event,
        }
    }

    /// Measure and log timestamp drift between old verified tokens and new rescan tokens.
    /// This helps understand how much incremental processing drifted from ground truth.
    fn measure_and_log_drift(&self, rescan_tokens: &[TimestampedToken]) {
        // Find anchor tokens in both sequences (sentence boundaries)
        let old_anchors: Vec<_> = self.verified_tokens.iter()
            .filter(|t| t.is_sentence_end())
            .collect();
        let new_anchors: Vec<_> = rescan_tokens.iter()
            .filter(|t| t.is_sentence_end())
            .collect();

        if old_anchors.is_empty() || new_anchors.is_empty() {
            eprintln!("[DEBUG] Drift: No sentence boundaries to compare");
            return;
        }

        eprintln!("[DEBUG] === DRIFT ANALYSIS (sentence boundaries) ===");
        eprintln!("[DEBUG] Old boundaries: {}, New boundaries: {}", old_anchors.len(), new_anchors.len());

        // Match anchors by position (timestamp proximity) + text
        let mut total_drift_ms: i64 = 0;
        let mut drift_count = 0;
        let mut max_drift_ms: i32 = 0;
        let mut used_new: std::collections::HashSet<usize> = std::collections::HashSet::new();

        for old in &old_anchors {
            // Find the closest matching anchor in new tokens
            // Must have same punctuation type and be within 5s of expected position
            let best_match = new_anchors.iter().enumerate()
                .filter(|(i, _)| !used_new.contains(i))
                .filter(|(_, n)| {
                    // Same punctuation type
                    (old.text.contains('?') && n.text.contains('?'))
                    || (old.text.contains('.') && n.text.contains('.') && !old.text.contains('?'))
                    || (old.text.contains('!') && n.text.contains('!'))
                })
                .filter(|(_, n)| {
                    // Within 5 seconds of expected position
                    let time_diff = (n.abs_end_ms as i32 - old.abs_end_ms as i32).abs();
                    time_diff < 5000
                })
                .min_by_key(|(_, n)| {
                    (n.abs_end_ms as i32 - old.abs_end_ms as i32).abs()
                });

            if let Some((idx, new)) = best_match {
                used_new.insert(idx);
                let drift = new.abs_end_ms as i32 - old.abs_end_ms as i32;
                total_drift_ms += drift as i64;
                drift_count += 1;
                max_drift_ms = max_drift_ms.max(drift.abs());

                // Build context (previous word)
                let context = self.get_context_before(old);
                eprintln!("[DEBUG] Drift at {}{}': {}ms → {}ms (Δ{:+}ms)",
                         context,
                         old.text.trim_matches('▁'),
                         old.abs_end_ms,
                         new.abs_end_ms,
                         drift);
            }
        }

        if drift_count > 0 {
            let avg_drift = total_drift_ms / drift_count as i64;
            eprintln!("[DEBUG] Drift summary: {} boundaries matched, avg={:+}ms, max={}ms",
                     drift_count, avg_drift, max_drift_ms);
        }
    }

    /// Get a few words of context before a token for debugging
    fn get_context_before(&self, target: &TimestampedToken) -> String {
        let idx = self.verified_tokens.iter()
            .position(|t| std::ptr::eq(t, target))
            .unwrap_or(0);

        if idx == 0 {
            return String::new();
        }

        // Get up to 3 words before
        let start = idx.saturating_sub(3);
        self.verified_tokens[start..idx]
            .iter()
            .map(|t| t.text.trim_matches('▁'))
            .collect::<Vec<_>>()
            .join(" ")
            + " "
    }

    /// Get anchor tokens from the current verified output
    pub fn get_anchors(&self) -> Vec<&TimestampedToken> {
        self.verified_tokens.iter()
            .filter(|t| t.is_anchor)
            .collect()
    }

    /// Get statistics about the current session
    pub fn stats(&self) -> SessionStats {
        let anchor_count = self.verified_tokens.iter().filter(|t| t.is_anchor).count();
        let total_revisions: usize = self.verified_tokens.iter()
            .map(|t| t.revisions.len())
            .sum();
        let confirmed_ms = (self.confirmed_samples * 1000 / self.sample_rate as usize) as u32;

        SessionStats {
            total_samples: self.total_samples,
            frontier_ms: self.frontier_ms(),
            confirmed_samples: self.confirmed_samples,
            confirmed_ms,
            confirmed_token_count: self.confirmed_tokens.len(),
            verified_token_count: self.verified_tokens.len(),
            tentative_token_count: self.tentative_tokens.len(),
            anchor_count,
            total_revisions,
            rescan_count: if self.last_rescan_samples > 0 { 1 } else { 0 },
        }
    }

    /// Get confirmed milliseconds (audio that won't be reprocessed)
    pub fn confirmed_ms(&self) -> u32 {
        (self.confirmed_samples * 1000 / self.sample_rate as usize) as u32
    }
}

/// Statistics about the streaming session
#[derive(Debug, Clone)]
pub struct SessionStats {
    pub total_samples: usize,
    pub frontier_ms: u32,
    /// Samples that are confirmed (won't be reprocessed)
    pub confirmed_samples: usize,
    /// Milliseconds confirmed (won't be reprocessed)
    pub confirmed_ms: u32,
    /// Number of confirmed tokens
    pub confirmed_token_count: usize,
    pub verified_token_count: usize,
    pub tentative_token_count: usize,
    pub anchor_count: usize,
    pub total_revisions: usize,
    pub rescan_count: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_presets() {
        let default = CacheStreamingConfig::default();
        assert_eq!(default.left_context_ms, 3000);

        let low_lat = CacheStreamingConfig::low_latency();
        assert!(low_lat.left_context_ms < default.left_context_ms);

        let high_acc = CacheStreamingConfig::high_accuracy();
        assert!(high_acc.left_context_ms > default.left_context_ms);
    }

    #[test]
    fn test_update_empty() {
        let update = CacheStreamingUpdate::empty();
        assert!(update.finalized.is_empty());
        assert!(update.partial.is_empty());
    }

    #[test]
    fn test_encoder_cache_config_presets() {
        let default = EncoderCacheConfig::default();
        assert_eq!(default.attention_context_frames, 70);

        let low_lat = EncoderCacheConfig::low_latency();
        assert!(low_lat.attention_context_frames < default.attention_context_frames);

        let high_acc = EncoderCacheConfig::high_accuracy();
        assert!(high_acc.attention_context_frames > default.attention_context_frames);
    }
}
