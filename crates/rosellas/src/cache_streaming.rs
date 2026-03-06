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

use mlx_rs::{Array, Dtype, ops, ops::indexing::IndexOp};
use rosellas_align::AlignedToken;
use rosellas_audio::{StreamingMelExtractor, VadConfig, VadEvent, VadProcessor};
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
            left_context_ms: 3000, // 3 seconds of context
            chunk_size_ms: 500,    // Process every 0.5 seconds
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
            debug_assert!(
                start < total_frames,
                "cache trim start {} >= total {}",
                start,
                total_frames
            );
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
        let frame_duration =
            (hop as f32 * subsampling_factor as f32) / preprocess_config.sample_rate as f32;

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

        // 3. Run encoder on [context | new] mel (already normalized)
        let (encoder_output, _) = self.encoder.forward(&mel_with_context, None)?;
        let total_output_frames = encoder_output.shape()[1] as usize;

        // 4. Calculate how many output frames correspond to context
        // Use ceiling division to avoid leaking context into new output
        let context_output_frames =
            (context_frames + self.subsampling_factor - 1) / self.subsampling_factor;
        let new_output_frames = total_output_frames.saturating_sub(context_output_frames);

        if new_output_frames == 0 {
            return Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0));
        }

        // 5. Extract only NEW encoder output (skip context portion)
        debug_assert!(
            context_output_frames < total_output_frames,
            "context frames {} >= total {} when extracting new encoder output",
            context_output_frames,
            total_output_frames
        );
        let new_encoder_output = encoder_output.index((.., context_output_frames as i32.., ..));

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

            // Mel is already normalized by StreamingMelExtractor
            let (encoder_output, _) = self.encoder.forward(&mel_with_context, None)?;

            let total_output_frames = encoder_output.shape()[1] as usize;
            let context_output_frames =
                (context_frames + self.subsampling_factor - 1) / self.subsampling_factor;
            let new_output_frames = total_output_frames.saturating_sub(context_output_frames);

            if new_output_frames > 0 {
                let new_encoder_output =
                    encoder_output.index((.., context_output_frames as i32.., ..));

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

        let new_finalized = self
            .all_tokens
            .iter()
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

        let finalized_text: String = finalized.iter().map(|t| t.text.as_str()).collect();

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
        tokens
            .iter()
            .map(|t| {
                let text = self
                    .vocabulary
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

    /// Chunk size in encoder frames (after subsampling).
    /// Number of new frames processed each step.
    pub chunk_size: i32,
}

impl Default for EncoderCacheConfig {
    fn default() -> Self {
        Self {
            attention_context_frames: 70,
            finalization_delay_frames: 10,
            chunk_size: 32,
        }
    }
}

impl EncoderCacheConfig {
    /// Low latency preset.
    pub fn low_latency() -> Self {
        Self {
            attention_context_frames: 32,
            finalization_delay_frames: 5,
            chunk_size: 16,
        }
    }

    /// High accuracy preset.
    pub fn high_accuracy() -> Self {
        Self {
            attention_context_frames: 128,
            finalization_delay_frames: 15,
            chunk_size: 64,
        }
    }

    /// Convert to internal StreamingConfig.
    pub fn to_streaming_config(&self, conv_kernel_size: i32) -> StreamingConfig {
        StreamingConfig {
            attention_context_size: self.attention_context_frames,
            chunk_size: self.chunk_size,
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
        let frame_duration =
            (hop as f32 * subsampling_factor as f32) / preprocess_config.sample_rate as f32;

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

    /// Get vocabulary text for a token ID (direct lookup).
    #[allow(dead_code)]
    fn vocab_text(&self, id: i32) -> Option<String> {
        self.vocabulary.get(id as usize).cloned()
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

        // Mel is already normalized by StreamingMelExtractor's adaptive per-bin normalizer.
        // No additional normalization needed for encoder-cache mode.

        // 2. Run encoder with streaming state (handles caching internally)
        let (encoder_output, _) = self
            .encoder
            .forward_streaming(&mel_chunk, &mut self.encoder_state)?;

        let new_output_frames = encoder_output.shape()[1];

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
            let (encoder_output, _) = self
                .encoder
                .forward_streaming(&mel_chunk, &mut self.encoder_state)?;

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

        let new_finalized = self
            .all_tokens
            .iter()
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

        let finalized_text: String = finalized.iter().map(|t| t.text.as_str()).collect();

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
        tokens
            .iter()
            .map(|t| {
                let text = self
                    .vocabulary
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

    /// Get vocabulary text for a token ID (direct lookup).
    fn vocab_text(&self, id: i32) -> Option<String> {
        self.vocabulary.get(id as usize).cloned()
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

        // Run encoder (full forward, not streaming)
        let (encoder_output, _) = self.encoder.forward(&mel, None)?;

        // Decode (fresh decoder state for each window)
        let (tokens, _, _) = self.decoder.decode_chunk(&encoder_output, None, 0)?;

        // Convert tokens to text
        let text: String = tokens
            .iter()
            .filter_map(|t| self.vocab_text(t.id))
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
        self.text.ends_with('.')
            || self.text.ends_with('?')
            || self.text.ends_with('!')
            || self.text == "."
            || self.text == "?"
            || self.text == "!"
    }

    /// Check if this token starts with a plosive consonant (good timing anchor)
    pub fn starts_with_plosive(&self) -> bool {
        let text = self.text.trim_start_matches('▁').to_lowercase();
        text.starts_with('p')
            || text.starts_with('t')
            || text.starts_with('k')
            || text.starts_with('b')
            || text.starts_with('d')
            || text.starts_with('g')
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

/// Configuration for verified streaming with VAD-driven segmentation.
///
/// Uses Voice Activity Detection (VAD) for natural speech boundary detection.
/// SpeechEnd events trigger stable processing and rescans at natural utterance
/// boundaries. Greedy updates are skipped during silence to prevent hallucinations.
#[derive(Debug, Clone)]
pub struct VerifiedStreamingConfig {
    // =========================================================================
    // VAD configuration
    // =========================================================================
    /// Voice Activity Detection configuration.
    /// VAD events drive all segmentation decisions:
    /// - SpeechStart → begin utterance tracking
    /// - Speaking → run greedy updates
    /// - SpeechEnd → trigger stable/rescan
    /// - Silent → skip greedy (prevents hallucinations)
    pub vad: VadConfig,

    // =========================================================================
    // Greedy (live preview) settings
    // =========================================================================
    /// Greedy window size in milliseconds (default: 10000ms).
    /// Larger window = more context = better accuracy.
    pub greedy_window_ms: u32,

    /// Greedy update interval in milliseconds (default: 500ms).
    pub greedy_interval_ms: u32,

    /// Skip greedy processing during confirmed silence (default: true).
    /// Prevents hallucinations from background noise.
    pub skip_greedy_in_silence: bool,

    // =========================================================================
    // Speech boundary triggers
    // =========================================================================
    /// Process stable immediately on SpeechEnd (default: true).
    /// Natural segmentation at speech boundaries.
    pub stable_on_speech_end: bool,

    /// Minimum audio for stable processing in milliseconds (default: 500ms).
    /// Prevents processing very short utterances.
    pub min_stable_audio_ms: u32,

    // =========================================================================
    // Safety limits
    // =========================================================================
    /// Maximum audio to accumulate before forcing stable (default: 45000ms).
    /// Safety limit to prevent unbounded memory growth during long speech.
    pub max_accumulate_ms: u32,

    /// Periodic rescan interval in milliseconds (default: 120000ms).
    /// Safety rescan every N ms for accumulated error correction.
    /// Can be long since SpeechEnd naturally triggers rescans.
    pub rescan_interval_ms: u32,

    // =========================================================================
    // Utterance-based rescan and pruning
    // =========================================================================
    /// Trigger rescan after N utterances (default: 3).
    /// More responsive than time-based rescan for correcting drift.
    pub rescan_after_utterances: u32,

    /// Minimum consecutive stable rescans before pruning (default: 2).
    /// Ensures content is truly stable before discarding audio.
    pub min_stable_rescans_for_prune: u32,

    /// Safety margin for pruning in milliseconds (default: 5000ms).
    /// Keep this much audio after the stable frontier to allow corrections.
    pub prune_safety_margin_ms: u32,

    /// Enable automatic audio pruning (default: true).
    /// When stable content is confirmed, prune old audio to save memory.
    pub enable_pruning: bool,
}

impl Default for VerifiedStreamingConfig {
    fn default() -> Self {
        // Use responsive VAD for tighter timestamps:
        // - min_speech_ms: 100ms (not 250ms) for faster speech detection
        // - min_silence_ms: 400ms for reasonable pause detection
        let responsive_vad = VadConfig {
            threshold: 0.5,
            min_speech_ms: 100,  // Faster speech detection (was 250)
            min_silence_ms: 400, // Slightly faster silence detection (was 500)
            frame_size: 256,
        };

        Self {
            vad: responsive_vad,
            greedy_window_ms: 10000,
            greedy_interval_ms: 300, // More frequent updates (was 500)
            skip_greedy_in_silence: true,
            stable_on_speech_end: true,
            min_stable_audio_ms: 200, // Low threshold to catch short words like "Cool", "Yes" (was 400)
            max_accumulate_ms: 45000,
            rescan_interval_ms: 120000, // 2 min - SpeechEnd handles most rescans
            // Utterance-based rescan and pruning
            rescan_after_utterances: 3, // Rescan after every 3 utterances
            min_stable_rescans_for_prune: 2, // Need 2 stable rescans before pruning
            prune_safety_margin_ms: 5000, // Keep 5s of audio after stable point
            enable_pruning: false,      // Disabled until fully tested
        }
    }
}

impl VerifiedStreamingConfig {
    /// Lower latency with faster updates and more sensitive VAD.
    pub fn low_latency() -> Self {
        Self {
            vad: VadConfig::sensitive(),
            greedy_window_ms: 5000,
            greedy_interval_ms: 300,
            skip_greedy_in_silence: true,
            stable_on_speech_end: true,
            min_stable_audio_ms: 300,
            max_accumulate_ms: 30000,
            rescan_interval_ms: 90000,
            rescan_after_utterances: 2, // More frequent rescans
            min_stable_rescans_for_prune: 2,
            prune_safety_margin_ms: 3000, // Smaller safety margin
            enable_pruning: false,        // Disabled until fully tested
        }
    }

    /// Higher accuracy with longer context and more aggressive VAD filtering.
    pub fn high_accuracy() -> Self {
        Self {
            vad: VadConfig::aggressive(),
            greedy_window_ms: 15000,
            greedy_interval_ms: 500,
            skip_greedy_in_silence: true,
            stable_on_speech_end: true,
            min_stable_audio_ms: 1000,
            max_accumulate_ms: 60000,
            rescan_interval_ms: 180000,      // 3 min
            rescan_after_utterances: 5,      // Less frequent rescans
            min_stable_rescans_for_prune: 3, // More conservative pruning
            prune_safety_margin_ms: 10000,   // Larger safety margin
            enable_pruning: false,           // Disabled until fully tested
        }
    }

    /// Custom VAD configuration.
    pub fn with_vad(mut self, vad_config: VadConfig) -> Self {
        self.vad = vad_config;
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
    /// Voice Activity Detection event.
    /// Indicates speech state for this audio chunk.
    pub vad_event: VadEvent,
    /// Whether currently in an utterance (between SpeechStart and SpeechEnd)
    pub in_utterance: bool,
}

/// Verified streaming session with VAD-driven segmentation.
///
/// Uses Voice Activity Detection events (SpeechStart/SpeechEnd) for natural
/// speech boundary detection. Greedy updates provide live preview during speech,
/// while stable/rescan processing happens at utterance boundaries.
///
/// # Architecture
///
/// VAD events drive all processing decisions:
/// - **SpeechStart** → Begin utterance tracking, enable greedy updates
/// - **Speaking** → Continue greedy updates for live preview
/// - **SpeechEnd** → Trigger stable/rescan at natural boundary
/// - **Silent** → Skip greedy (prevents hallucinations)
///
/// This eliminates arbitrary RMS thresholds and provides natural segmentation
/// based on actual speech patterns.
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
    complete_audio: Vec<f32>,  // Full audio from audio_base_samples to now
    audio_base_samples: usize, // Samples trimmed from start (for timestamp calc)
    working_audio: Vec<f32>,   // Audio from last stable frontier
    greedy_buffer: Vec<f32>,   // Rolling window for greedy preview

    // Timing
    total_samples: usize,
    frontier_samples: usize,

    // Confirmed frontier - audio we've verified and won't reprocess
    confirmed_samples: usize,
    confirmed_tokens: Vec<TimestampedToken>,
    confirmed_encoder_frames: i32,

    // Processing tracking
    last_greedy_samples: usize,
    greedy_interval_samples: usize,
    last_rescan_samples: usize,
    rescan_interval_samples: usize,
    max_accumulate_samples: usize,
    min_stable_samples: usize,

    // Token state
    stable_tokens: Vec<TimestampedToken>,
    tentative_tokens: Vec<TimestampedToken>,
    verified_tokens: Vec<TimestampedToken>,

    // Frame timing
    frame_duration_ms: f32,

    // VAD state (required - drives all segmentation)
    vad: VadProcessor,
    last_vad_event: VadEvent,
    in_utterance: bool,
    utterance_start_samples: usize,

    // Pre-roll buffer: captures audio right before SpeechStart to avoid missing word beginnings
    pre_roll_buffer: Vec<f32>,
    pre_roll_samples: usize, // How many samples to keep (e.g., 500ms)

    // Speech regions for finalize: (start_sample, end_sample) of each utterance
    speech_regions: Vec<(usize, usize)>,

    // Silence tracking
    consecutive_silent_samples: usize,

    // Track whether first speech has been detected (for initial audio handling)
    first_speech_seen: bool,
    // Skip rolling window trim once after copying all audio for first speech
    skip_next_trim: bool,

    // Last displayed tokens (persist through silence for UI stability)
    last_displayed_tokens: Vec<TimestampedToken>,
    last_display_end_ms: u32,

    // Utterance-based rescan tracking
    utterances_since_rescan: u32,

    // Stability tracking for pruning
    stable_frontier_ms: u32, // Timestamp up to which content is confirmed stable
    previous_rescan_tokens: Vec<TimestampedToken>, // For comparing rescans
    consecutive_stable_rescans: u32, // How many rescans confirmed same content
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

        // Frame duration for timestamp conversion
        let subsampling_factor = model_config.encoder.subsampling_factor as usize;
        let hop_length = model_config.preprocessor.hop_samples();
        let frame_duration_ms =
            (hop_length * subsampling_factor) as f32 * 1000.0 / sample_rate as f32;

        // Convert config to samples
        let greedy_interval_samples =
            (config.greedy_interval_ms as usize * sample_rate as usize) / 1000;
        let max_accumulate_samples =
            (config.max_accumulate_ms as usize * sample_rate as usize) / 1000;
        let rescan_interval_samples =
            (config.rescan_interval_ms as usize * sample_rate as usize) / 1000;
        let min_stable_samples =
            (config.min_stable_audio_ms as usize * sample_rate as usize) / 1000;

        // Initialize VAD (required)
        let vad = VadProcessor::new(config.vad.clone())?;

        Ok(Self {
            encoder,
            decoder,
            mel_config: model_config.preprocessor.clone(),
            vocabulary,
            config: config.clone(),
            sample_rate,
            // Audio buffers - capacity for ~60s audio
            complete_audio: Vec::with_capacity(sample_rate as usize * 60),
            audio_base_samples: 0,
            working_audio: Vec::with_capacity(sample_rate as usize * 60),
            greedy_buffer: Vec::with_capacity(sample_rate as usize * 30), // Up to 30s utterance
            // Timing
            total_samples: 0,
            frontier_samples: 0,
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
            max_accumulate_samples,
            min_stable_samples,
            // Token state
            stable_tokens: Vec::new(),
            tentative_tokens: Vec::new(),
            verified_tokens: Vec::new(),
            frame_duration_ms,
            // VAD state (required - drives greedy segmentation)
            vad,
            last_vad_event: VadEvent::Silent,
            in_utterance: false,
            utterance_start_samples: 0,
            // Pre-roll buffer: 2000ms to catch word starts before VAD triggers
            // (VAD can have significant latency, so 500ms wasn't enough)
            pre_roll_buffer: Vec::with_capacity(sample_rate as usize * 2),
            pre_roll_samples: sample_rate as usize * 2, // 2000ms
            // Speech regions for finalize
            speech_regions: Vec::new(),
            // Silence tracking
            consecutive_silent_samples: 0,
            // First speech tracking
            first_speech_seen: false,
            skip_next_trim: false,
            // Last displayed tokens (for UI stability during silence)
            last_displayed_tokens: Vec::new(),
            last_display_end_ms: 0,
            // Utterance-based rescan tracking
            utterances_since_rescan: 0,
            // Stability tracking for pruning
            stable_frontier_ms: 0,
            previous_rescan_tokens: Vec::new(),
            consecutive_stable_rescans: 0,
        })
    }

    /// Get vocabulary text for a token ID (direct lookup).
    fn vocab_text(&self, id: i32) -> Option<String> {
        self.vocabulary.get(id as usize).cloned()
    }

    /// Add audio samples and get transcription update.
    ///
    /// Processing is driven entirely by VAD events:
    /// - **SpeechStart**: Begin utterance tracking
    /// - **Speaking**: Run greedy updates for live preview
    /// - **SpeechEnd**: Trigger stable/rescan at natural boundary
    /// - **Silent**: Skip greedy to prevent hallucinations
    pub fn add_audio(&mut self, samples: &[f32]) -> Result<VerifiedStreamingUpdate> {
        let start = std::time::Instant::now();

        // Process VAD - this drives all segmentation decisions
        // Process ALL events to catch SpeechStart/SpeechEnd transitions that might
        // occur in the middle of a large audio chunk
        let vad_events = self.vad.process(samples);
        let mut speech_ended_in_chunk = false; // Track if SpeechEnd occurred (not just last event)

        for event in &vad_events {
            // Handle state transitions for ALL events
            match event {
                VadEvent::SpeechStart => {
                    self.in_utterance = true;

                    if !self.first_speech_seen {
                        // First speech ever: use ALL audio from start (not just pre-roll)
                        // This captures speech that occurred before VAD triggered
                        self.first_speech_seen = true;
                        self.utterance_start_samples = 0; // Start from beginning
                        // DON'T clear greedy_buffer - let it accumulate continuously
                        // Instead, ensure it has all audio from start
                        if self.greedy_buffer.is_empty() {
                            self.greedy_buffer.extend_from_slice(&self.complete_audio);
                            // Skip the next rolling window trim to preserve this initial audio
                            // Otherwise we'd immediately trim the beginning and lose early speech
                            self.skip_next_trim = true;
                        }
                    } else {
                        // Subsequent speech: DON'T clear greedy buffer!
                        // Let timestamps define boundaries, not VAD events.
                        // This prevents gaps when VAD fires mid-speech.
                        let pre_roll_len = self.pre_roll_buffer.len();
                        let pre_roll_start = self.total_samples.saturating_sub(pre_roll_len);

                        // Get the end of the last recorded region to avoid overlap
                        let last_region_end =
                            self.speech_regions.last().map(|(_, end)| *end).unwrap_or(0);

                        // Start from pre-roll or last region end, whichever is later
                        self.utterance_start_samples = pre_roll_start.max(last_region_end);
                    }
                    // NOTE: Don't clear tentative_tokens here! Let them persist until
                    // greedy produces new tokens. This allows the UI to keep showing
                    // previous content during the transition to a new utterance.
                }
                VadEvent::SpeechEnd => {
                    self.in_utterance = false;
                    speech_ended_in_chunk = true; // Mark that SpeechEnd occurred

                    // Record this speech region for finalize
                    let region_end = self.total_samples;
                    if region_end > self.utterance_start_samples {
                        self.speech_regions
                            .push((self.utterance_start_samples, region_end));
                        // Track utterances for rescan trigger
                        self.utterances_since_rescan += 1;
                    }

                    // Store current tentative tokens for display during silence
                    // This prevents content from disappearing when utterance ends
                    if !self.tentative_tokens.is_empty() {
                        self.last_displayed_tokens = self.tentative_tokens.clone();
                        if let Some(last) = self.last_displayed_tokens.last() {
                            self.last_display_end_ms = last.abs_end_ms;
                        }
                    }
                }
                VadEvent::Speaking { .. } => {}
                VadEvent::Silent => { /* Don't spam silence */ }
            }
        }
        // Store the last event for display purposes
        if let Some(event) = vad_events.last() {
            self.last_vad_event = *event;
        }

        // Add to ALL buffers
        self.complete_audio.extend_from_slice(samples); // For rescans
        self.working_audio.extend_from_slice(samples); // From last stable frontier
        self.total_samples += samples.len();

        // Always maintain pre-roll buffer (rolling window of recent audio)
        // This catches word beginnings that occur before VAD triggers
        self.pre_roll_buffer.extend_from_slice(samples);
        if self.pre_roll_buffer.len() > self.pre_roll_samples {
            let trim = self.pre_roll_buffer.len() - self.pre_roll_samples;
            self.pre_roll_buffer.drain(..trim);
        }

        // Track consecutive silence FIRST
        if self.last_vad_event.is_silent() {
            self.consecutive_silent_samples += samples.len();
        } else {
            self.consecutive_silent_samples = 0;
        }

        // Check for SpeechEnd trigger (natural segmentation point)
        // Use speech_ended_in_chunk (not last_vad_event) to catch SpeechEnd even if
        // followed by SpeechStart in the same chunk (e.g., brief pause then new speech)
        let speech_ended = speech_ended_in_chunk;

        // Extended silence threshold: 2s of silence = stop accumulating
        // This prevents hallucinations but allows greedy during natural pauses
        let extended_silence = self.consecutive_silent_samples > self.sample_rate as usize * 2;

        // Greedy buffer accumulation:
        // - Always accumulate during speech
        // - Accumulate during brief silence (< 2s) to catch quiet speech VAD might miss
        // - Stop accumulating after extended silence (2s+) to prevent hallucinations
        if self.in_utterance || !extended_silence {
            self.greedy_buffer.extend_from_slice(samples);

            // Rolling window: limit to 3s for fast inference (was 10s but caused latency)
            // 3s is enough context for accurate greedy preview while keeping inference <300ms
            let max_greedy_samples = self.sample_rate as usize * 3;
            if self.greedy_buffer.len() > max_greedy_samples {
                if self.skip_next_trim {
                    // First speech: skip ONE trim to preserve initial audio that may contain
                    // early speech before VAD triggered. Next iteration will trim normally.
                    self.skip_next_trim = false;
                } else {
                    let trim = self.greedy_buffer.len() - max_greedy_samples;
                    self.greedy_buffer.drain(..trim);
                }
            }
        }

        // Clear after extended silence to prevent hallucinations on background noise
        if extended_silence && !self.greedy_buffer.is_empty() {
            // Save tentative tokens before clearing (for display persistence during silence)
            if !self.tentative_tokens.is_empty() {
                self.last_displayed_tokens = self.tentative_tokens.clone();
                if let Some(last) = self.last_displayed_tokens.last() {
                    self.last_display_end_ms = last.abs_end_ms;
                }
            }
            self.greedy_buffer.clear();
            self.tentative_tokens.clear();
        }
        // Note: greedy_buffer is cleared and pre-roll prepended on SpeechStart

        // Check for full rescan triggers FIRST (before greedy):
        // If we're about to rescan, skip greedy since rescan will replace everything
        // 1. Utterance-based - after N utterances for drift correction (primary trigger)
        // 2. Periodic interval - safety fallback for long recordings without speech ends
        let samples_since_rescan = self.total_samples - self.last_rescan_samples;
        let utterance_rescan = self.utterances_since_rescan >= self.config.rescan_after_utterances
            && self.complete_audio.len() >= self.sample_rate as usize * 2; // At least 2s
        let periodic_rescan = samples_since_rescan >= self.rescan_interval_samples
            && self.complete_audio.len() >= self.sample_rate as usize * 5; // At least 5s

        if utterance_rescan || periodic_rescan {
            self.full_rescan()?;
            self.last_rescan_samples = self.total_samples;
            self.utterances_since_rescan = 0; // Reset utterance counter
            return Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0));
        }

        // Process greedy for fast preview (ONLY if not doing rescan above):
        // Greedy provides low-latency tentative results during speech.
        // We check this AFTER rescan to avoid double inference on speech end.
        let greedy_samples_since_last = self.total_samples - self.last_greedy_samples;
        // 500ms minimum audio for greedy (was 1s which delayed initial response too much)
        // 500ms is enough context for the model to produce reasonable output
        let min_greedy_samples = self.sample_rate as usize / 2; // 500ms minimum
        let has_greedy_audio = self.greedy_buffer.len() >= min_greedy_samples;

        // Run greedy during speech OR during brief silence if we have audio
        let should_run_greedy = greedy_samples_since_last >= self.greedy_interval_samples
            && has_greedy_audio
            && (self.in_utterance || !extended_silence);

        if should_run_greedy {
            self.process_greedy()?;
            self.last_greedy_samples = self.total_samples;
        }

        // Process stable when:
        // 1. SpeechEnd detected - natural speech boundary
        // 2. Max accumulation reached - safety limit
        let speech_end_stable = speech_ended
            && self.config.stable_on_speech_end
            && self.working_audio.len() >= self.min_stable_samples;
        let max_trigger = self.working_audio.len() >= self.max_accumulate_samples;

        if speech_end_stable || max_trigger {
            self.process_stable()?;
        }

        Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0))
    }

    /// Process greedy on rolling audio window (fast tentative output).
    /// Greedy buffer is a continuous rolling window - timestamps define boundaries.
    fn process_greedy(&mut self) -> Result<()> {
        use rosellas_audio::MlxLogMelExtractor;

        if self.greedy_buffer.is_empty() {
            return Ok(());
        }

        // Calculate offset: greedy buffer is a rolling window of the last N samples.
        // The first sample in the buffer corresponds to (total_samples - buffer.len()).
        let buffer_start_samples = self.total_samples.saturating_sub(self.greedy_buffer.len());
        let offset_ms = (buffer_start_samples * 1000 / self.sample_rate as usize) as u32;

        // Extract mel using batch extractor
        let mel_extractor = MlxLogMelExtractor::new(&self.mel_config)?;
        let mel = mel_extractor.extract(&self.greedy_buffer, Dtype::Float32)?;

        // Run encoder and decoder
        let (encoder_output, _) = self.encoder.forward(&mel, None)?;
        let (tokens, _, _) = self.decoder.decode_chunk(&encoder_output, None, 0)?;

        // Convert to timestamped tokens with absolute times
        let new_tentative: Vec<TimestampedToken> = tokens
            .iter()
            .filter_map(|t| {
                let text = self.vocab_text(t.id)?;
                let frame_start_ms = (t.frame as f32 * self.frame_duration_ms) as u32;
                let frame_end_ms = frame_start_ms
                    + (t.duration_frames.max(1) as f32 * self.frame_duration_ms) as u32;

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

        // Only update tentative if we got meaningful output.
        // Model sometimes returns empty on valid audio - keep previous content.
        if !new_tentative.is_empty() {
            self.tentative_tokens = new_tentative;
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
        let confirmed_duration_ms = self.confirmed_samples * 1000 / self.sample_rate as usize;

        // Check if we have unconfirmed audio to process
        // complete_audio starts at audio_base_samples, so index relative to that
        let unconfirmed_start = self
            .confirmed_samples
            .saturating_sub(self.audio_base_samples);
        let unconfirmed_audio = if unconfirmed_start < self.complete_audio.len() {
            &self.complete_audio[unconfirmed_start..]
        } else {
            // Everything is confirmed - just use confirmed_tokens as output
            self.verified_tokens = self.confirmed_tokens.clone();
            self.frontier_samples = self.complete_audio.len();
            self.working_audio.clear();
            return Ok(());
        };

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
                let text = self.vocab_text(t.id)?;
                // Skip blank/space-only tokens but keep punctuation
                if text.chars().all(|c| c == '▁' || c.is_whitespace()) {
                    return None;
                }
                let frame_start_ms = (t.frame as f32 * self.frame_duration_ms) as u32;
                let frame_end_ms =
                    frame_start_ms + (t.duration_frames as f32 * self.frame_duration_ms) as u32;
                let mut token = TimestampedToken {
                    id: t.id,
                    text,
                    abs_start_ms: offset_ms + frame_start_ms, // Offset from confirmed end
                    abs_end_ms: offset_ms + frame_end_ms,
                    confidence: t.confidence,
                    verified: true, // Rescan = highest quality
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

        // Output is confirmed + new tokens
        self.verified_tokens = combined_tokens;

        // Reset stable tokens (will rebuild from new frontier)
        self.stable_tokens.clear();

        // Update frontier to end of rescan (absolute position)
        self.frontier_samples = total_absolute_samples;

        // Clear working audio (start fresh from new frontier)
        self.working_audio.clear();

        // Clear greedy buffer so new utterances start fresh
        // This prevents old audio from confusing the decoder after a pause
        self.greedy_buffer.clear();

        // Clear tentative tokens (they're now stale)
        self.tentative_tokens.clear();

        // Reset silence tracking (new utterance starts fresh)
        self.consecutive_silent_samples = 0;

        // Check stability and potentially prune old audio
        self.check_stability_and_prune();

        Ok(())
    }

    /// Check if rescan output is stable compared to previous, and prune if safe.
    ///
    /// Stability is determined by comparing token sequences from consecutive rescans.
    /// If the first N tokens match (same text, timestamps within tolerance), that
    /// content is considered stable. After multiple stable rescans, we can safely
    /// prune the audio for those tokens since they won't change.
    fn check_stability_and_prune(&mut self) {
        // Skip if pruning disabled
        if !self.config.enable_pruning {
            return;
        }

        // Compare with previous rescan
        let mut stable_token_count = 0;
        let mut stable_end_ms = 0u32;

        for (old, new) in self
            .previous_rescan_tokens
            .iter()
            .zip(self.verified_tokens.iter())
        {
            // Check text matches exactly
            if old.text != new.text {
                break;
            }
            // Check timestamps are close (within 100ms tolerance)
            let start_diff = (old.abs_start_ms as i32 - new.abs_start_ms as i32).abs();
            let end_diff = (old.abs_end_ms as i32 - new.abs_end_ms as i32).abs();
            if start_diff > 100 || end_diff > 100 {
                break;
            }
            stable_token_count += 1;
            stable_end_ms = new.abs_end_ms;
        }

        // If this rescan matches previous (at least as many stable tokens)
        if stable_token_count > 0
            && stable_token_count
                >= self
                    .previous_rescan_tokens
                    .len()
                    .min(self.verified_tokens.len())
                    / 2
        {
            self.consecutive_stable_rescans += 1;
        } else if !self.previous_rescan_tokens.is_empty() {
            // Content changed - reset stability counter
            self.consecutive_stable_rescans = 0;
        }

        // Update stable frontier if we have enough consecutive stable rescans
        if self.consecutive_stable_rescans >= self.config.min_stable_rescans_for_prune
            && stable_end_ms > self.stable_frontier_ms
        {
            self.stable_frontier_ms = stable_end_ms;

            // Try to prune
            self.try_prune_audio();
        }

        // Save current tokens for next comparison
        self.previous_rescan_tokens = self.verified_tokens.clone();
    }

    /// Prune audio that's older than stable_frontier - safety_margin.
    ///
    /// This safely removes audio that we know won't be needed anymore because:
    /// - Multiple rescans have confirmed the same content
    /// - We keep a safety margin for potential corrections
    fn try_prune_audio(&mut self) {
        // Don't prune during speech (could affect current utterance)
        if self.in_utterance {
            return;
        }

        // Calculate prune point (ms)
        let safety_margin_ms = self.config.prune_safety_margin_ms;
        let prune_point_ms = self.stable_frontier_ms.saturating_sub(safety_margin_ms);

        if prune_point_ms == 0 {
            return;
        }

        // Convert to samples
        let prune_point_samples = (prune_point_ms as usize * self.sample_rate as usize) / 1000;

        // Can only prune if prune point is ahead of our current audio_base
        if prune_point_samples <= self.audio_base_samples {
            return;
        }

        // Calculate how many samples to prune from complete_audio
        let prune_in_buffer = prune_point_samples - self.audio_base_samples;

        // Safety: don't prune more than half the buffer
        if prune_in_buffer >= self.complete_audio.len() / 2 {
            return;
        }

        // Prune!
        self.complete_audio.drain(..prune_in_buffer);
        self.audio_base_samples = prune_point_samples;

        // Also prune speech_regions that are now before our base
        self.speech_regions
            .retain(|(_start, end)| *end > prune_point_samples);

        // Update confirmed_samples if it was pruned
        if self.confirmed_samples < prune_point_samples {
            self.confirmed_samples = prune_point_samples;
        }
    }

    /// Process stable (authority, verifies and advances frontier).
    fn process_stable(&mut self) -> Result<()> {
        use rosellas_audio::MlxLogMelExtractor;

        if self.working_audio.is_empty() {
            return Ok(());
        }

        // Stable processes from frontier to now
        let offset_ms = (self.frontier_samples * 1000 / self.sample_rate as usize) as u32;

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
                let text = self.vocab_text(t.id)?;
                let frame_start_ms = (t.frame as f32 * self.frame_duration_ms) as u32;
                let frame_end_ms = frame_start_ms
                    + (t.duration_frames.max(1) as f32 * self.frame_duration_ms) as u32;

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
            let sentence_end_idx = meaningful_tokens.iter().rposition(|t| {
                t.text.ends_with('.')
                    || t.text.ends_with('?')
                    || t.text.ends_with('!')
                    || t.text == "."
                    || t.text == "?"
                    || t.text == "!"
            });

            if let Some(idx) = sentence_end_idx {
                // Natural sentence boundary found - verify up to there
                let tokens_to_verify: Vec<_> = meaningful_tokens[..=idx].to_vec();
                let frontier_ms = tokens_to_verify.last().map(|t| t.abs_end_ms).unwrap_or(0);

                // Check if we have actual speech content (not just dots/punctuation)
                let has_speech = tokens_to_verify
                    .iter()
                    .any(|t| t.text.chars().any(|c| c.is_alphabetic()));

                if has_speech {
                    // Find the last WORD token (not punctuation) for frontier
                    // This prevents advancing past speech that follows punctuation
                    let last_word_end = tokens_to_verify
                        .iter()
                        .filter(|t| t.text.chars().any(|c| c.is_alphabetic()))
                        .map(|t| t.abs_end_ms)
                        .max()
                        .unwrap_or(frontier_ms);

                    // CONFIRMED FRONTIER UPDATE:
                    // This sentence boundary is now confirmed - we never need to reprocess this audio
                    let confirmed_end_ms = frontier_ms;
                    let new_confirmed_samples =
                        (confirmed_end_ms as usize * self.sample_rate as usize) / 1000;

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

                        // NOTE: We intentionally do NOT trim confirmed audio here.
                        // Keeping all audio allows finalize() to do a TRUE batch rescan
                        // with proper per-feature mel normalization over the entire recording.
                        // This is critical for matching batch mode output exactly.
                        // Memory cost is bounded by typical recording lengths (minutes, not hours).
                    }

                    // ACCUMULATE verified tokens from each sentence
                    self.verified_tokens.extend(tokens_to_verify);

                    // Advance frontier to last word end (not trailing punctuation)
                    self.advance_frontier(last_word_end);
                } else {
                    // Only dots/punctuation - don't advance, wait for real speech
                }
            } else {
                // No sentence boundary yet - update tentative but don't finalize
                // Keep the current verified_tokens and frontier, just update what we show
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
    /// Processes each speech region separately for clean per-region mel normalization.
    ///
    /// Each speech region (identified by VAD) is processed as a mini-batch:
    /// 1. Extract mel with per-feature normalization over just that region
    /// 2. Run encoder and decoder
    /// 3. Combine tokens with proper absolute timestamps
    ///
    /// This produces output matching the quality of live greedy (which also processes
    /// per-utterance) while ensuring all audio is captured.
    pub fn finalize(&mut self) -> Result<VerifiedStreamingUpdate> {
        use rosellas_audio::MlxLogMelExtractor;

        let start = std::time::Instant::now();

        if self.complete_audio.is_empty() {
            // No audio - return empty or tentative
            if !self.tentative_tokens.is_empty() {
                for t in &mut self.tentative_tokens {
                    t.verified = true;
                }
                self.verified_tokens = std::mem::take(&mut self.tentative_tokens);
            }
            return Ok(self.build_update(start.elapsed().as_secs_f32() * 1000.0));
        }

        // FINAL VERIFICATION: Pure batch transcription without VAD regions
        // This gives the cleanest output by letting the model handle everything

        let mel_extractor = MlxLogMelExtractor::new(&self.mel_config)?;
        let mut all_tokens: Vec<TimestampedToken> = Vec::new();

        // Process all audio as one batch - let the model do its thing
        let regions = vec![(0usize, self.complete_audio.len())];
        for (region_start, region_end) in &regions {
            // Extract audio for this region
            let audio_start = region_start.saturating_sub(self.audio_base_samples);
            let audio_end = region_end
                .saturating_sub(self.audio_base_samples)
                .min(self.complete_audio.len());

            if audio_start >= audio_end || audio_start >= self.complete_audio.len() {
                continue;
            }

            let region_audio = &self.complete_audio[audio_start..audio_end];
            if region_audio.len() < self.sample_rate as usize / 4 {
                // Skip very short regions (< 250ms)
                continue;
            }

            // Calculate time offset for this region
            let offset_ms = (*region_start * 1000 / self.sample_rate as usize) as u32;

            // 1. BATCH MEL EXTRACTION (per-region normalization)
            let mel = mel_extractor.extract(region_audio, Dtype::Float32)?;

            // 2. ENCODER FORWARD
            let (encoder_output, _) = self.encoder.forward(&mel, None)?;

            // 3. DECODER (fresh state for each region)
            let (tokens, _, _) = self.decoder.decode_chunk(&encoder_output, None, 0)?;

            // Convert to timestamped tokens with proper offset
            for t in &tokens {
                let Some(text) = self.vocab_text(t.id) else {
                    continue;
                };

                // Skip blank/space-only tokens but keep punctuation
                if text.chars().all(|c| c == '▁' || c.is_whitespace()) {
                    continue;
                }

                let frame_start_ms = (t.frame as f32 * self.frame_duration_ms) as u32;
                let frame_end_ms = frame_start_ms
                    + (t.duration_frames.max(1) as f32 * self.frame_duration_ms) as u32;

                all_tokens.push(TimestampedToken {
                    id: t.id,
                    text,
                    abs_start_ms: offset_ms + frame_start_ms,
                    abs_end_ms: offset_ms + frame_end_ms,
                    confidence: t.confidence,
                    verified: true,
                    source: TokenSource::Rescan,
                    is_anchor: false,
                    revisions: Vec::new(),
                });
            }
        }

        self.verified_tokens = all_tokens;

        // Clear incremental state
        self.tentative_tokens.clear();
        self.confirmed_tokens.clear();
        self.frontier_samples = self.total_samples;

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
        // Reset token state
        self.stable_tokens.clear();
        self.tentative_tokens.clear();
        self.verified_tokens.clear();
        // Reset utterance-based rescan tracking
        self.utterances_since_rescan = 0;
        // Reset stability tracking
        self.stable_frontier_ms = 0;
        self.previous_rescan_tokens.clear();
        self.consecutive_stable_rescans = 0;
        // Reset VAD state
        self.vad.reset();
        self.last_vad_event = VadEvent::Silent;
        self.in_utterance = false;
        self.utterance_start_samples = 0;
        self.pre_roll_buffer.clear();
        self.speech_regions.clear();
        self.consecutive_silent_samples = 0;
        // Reset first speech tracking
        self.first_speech_seen = false;
        // Reset display state
        self.last_displayed_tokens.clear();
        self.last_display_end_ms = 0;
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
                .replace("...", " ") // Remove ellipsis
                .replace("..", " ")
                .split_whitespace()
                .filter(|w| !w.chars().all(|c| c == '.')) // Remove dot-only words
                .collect::<Vec<_>>()
                .join(" ")
        };

        let verified_raw: String = self
            .verified_tokens
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        let verified_text = cleanup(&verified_raw);

        // During silence, use last_displayed_tokens instead of empty tentative_tokens
        // This keeps the previous utterance visible during pauses
        let display_tokens = if !self.in_utterance
            && self.tentative_tokens.is_empty()
            && !self.last_displayed_tokens.is_empty()
        {
            &self.last_displayed_tokens
        } else {
            &self.tentative_tokens
        };

        let tentative_after_frontier: Vec<&TimestampedToken> = display_tokens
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
            tentative: display_tokens.clone(),
            text,
            verified_text,
            tentative_text,
            frontier_ms: frontier,
            latency_ms,
            vad_event: self.last_vad_event,
            in_utterance: self.in_utterance,
        }
    }

    /// Get anchor tokens from the current verified output
    pub fn get_anchors(&self) -> Vec<&TimestampedToken> {
        self.verified_tokens
            .iter()
            .filter(|t| t.is_anchor)
            .collect()
    }

    /// Get statistics about the current session
    pub fn stats(&self) -> SessionStats {
        let anchor_count = self.verified_tokens.iter().filter(|t| t.is_anchor).count();
        let total_revisions: usize = self.verified_tokens.iter().map(|t| t.revisions.len()).sum();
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
