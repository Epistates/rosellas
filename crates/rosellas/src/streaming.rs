//! Streaming transcription API for real-time ASR.
//!
//! This module provides a high-level API for processing audio in real-time,
//! emitting transcription updates as audio arrives.
//!
//! # Example
//!
//! ```ignore
//! use rosellas::{Parakeet, StreamingSession, SessionConfig};
//!
//! let model = Parakeet::from_pretrained("parakeet-tdt-0.6b-v3")?.build()?;
//! let mut session = StreamingSession::new(model, SessionConfig::default())?;
//!
//! // Process audio chunks as they arrive
//! for chunk in audio_stream {
//!     let update = session.add_audio(&chunk)?;
//!
//!     // Display partial results
//!     if !update.partial_text.is_empty() {
//!         print!("\r{}", update.partial_text);
//!     }
//!
//!     // Handle finalized tokens
//!     for token in update.finalized {
//!         println!("{}", token.text);
//!     }
//! }
//!
//! // Finalize at end of stream
//! let final_result = session.finalize()?;
//! ```

use mlx_rs::Dtype;
use rosellas_align::AlignedToken;
use rosellas_audio::StreamingMelExtractor;
use rosellas_core::{ModelConfig, Result};
use rosellas_decode::{DecodedToken, DecoderState, TdtDecoder};
use rosellas_nn::ConformerEncoder;

/// Configuration for streaming transcription session.
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Minimum audio duration before processing (seconds).
    /// Smaller = lower latency but more overhead.
    pub min_chunk_duration: f32,

    /// Number of frames to wait before finalizing tokens.
    /// Higher = more stable but higher latency.
    pub finalization_delay_frames: usize,

    /// Reset decoder state on silence longer than this (seconds).
    /// Set to 0 to disable.
    pub silence_reset_threshold: f32,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            min_chunk_duration: 0.5,
            finalization_delay_frames: 10,
            silence_reset_threshold: 2.0,
        }
    }
}

impl SessionConfig {
    /// Configuration optimized for low latency.
    pub fn low_latency() -> Self {
        Self {
            min_chunk_duration: 0.25,
            finalization_delay_frames: 5,
            silence_reset_threshold: 1.0,
        }
    }

    /// Configuration optimized for accuracy.
    pub fn high_accuracy() -> Self {
        Self {
            min_chunk_duration: 1.0,
            finalization_delay_frames: 20,
            silence_reset_threshold: 3.0,
        }
    }
}

/// Update returned by streaming transcription session.
#[derive(Debug, Clone)]
pub struct SessionUpdate {
    /// Newly finalized tokens (won't change).
    pub finalized: Vec<AlignedToken>,

    /// Current partial/draft tokens (may change).
    pub partial: Vec<AlignedToken>,

    /// Full text of finalized tokens so far.
    pub finalized_text: String,

    /// Full text including partial tokens.
    pub partial_text: String,

    /// Total audio duration processed (seconds).
    pub audio_duration: f32,
}

impl SessionUpdate {
    fn empty() -> Self {
        Self {
            finalized: vec![],
            partial: vec![],
            finalized_text: String::new(),
            partial_text: String::new(),
            audio_duration: 0.0,
        }
    }
}

/// Streaming transcription session.
///
/// Maintains state across audio chunks for real-time transcription.
pub struct StreamingSession {
    // Configuration
    config: SessionConfig,
    sample_rate: u32,

    // Feature extraction
    mel_extractor: StreamingMelExtractor,

    // Model components (owned for lifetime simplicity)
    encoder: ConformerEncoder,
    decoder: TdtDecoder,

    // Inference state
    decoder_state: Option<DecoderState>,
    last_token: Option<i32>,

    // Token tracking
    all_tokens: Vec<DecodedToken>,
    finalized_count: usize,
    total_frames: i32,

    // Audio tracking
    samples_processed: usize,

    // Model metadata
    vocabulary: Vec<String>,
    frame_duration: f32,
}

impl StreamingSession {
    /// Create a new streaming session.
    ///
    /// Note: This takes ownership of the model components.
    /// For a more ergonomic API, use `Parakeet::stream()`.
    pub fn new(
        config: SessionConfig,
        model_config: &ModelConfig,
        encoder: ConformerEncoder,
        decoder: TdtDecoder,
        vocabulary: Vec<String>,
        _dtype: Dtype,
    ) -> Result<Self> {
        let preprocess_config = &model_config.preprocessor;
        let mel_extractor = StreamingMelExtractor::new(preprocess_config)?;

        let hop = preprocess_config.hop_samples();
        let subsample = model_config.encoder.subsampling_factor;
        let frame_duration = (hop as f32 * subsample as f32) / preprocess_config.sample_rate as f32;

        Ok(Self {
            config,
            sample_rate: preprocess_config.sample_rate,
            mel_extractor,
            encoder,
            decoder,
            decoder_state: None,
            last_token: None,
            all_tokens: Vec::new(),
            finalized_count: 0,
            total_frames: 0,
            samples_processed: 0,
            vocabulary,
            frame_duration,
        })
    }

    /// Add audio samples and get transcription update.
    ///
    /// # Arguments
    /// * `samples` - Raw PCM audio samples (f32, mono, 16kHz)
    ///
    /// # Returns
    /// * `SessionUpdate` with any new finalized and partial tokens
    pub fn add_audio(&mut self, samples: &[f32]) -> Result<SessionUpdate> {
        if samples.is_empty() {
            return Ok(SessionUpdate::empty());
        }

        self.samples_processed += samples.len();

        // Extract mel features incrementally
        let mel_frames = self.mel_extractor.add_samples(samples, Dtype::Float32)?;

        let mel_frames = match mel_frames {
            Some(frames) => frames,
            None => return Ok(self.build_update()), // Not enough audio yet
        };

        // Run encoder on new frames
        let (encoder_out, _lengths) = self.encoder.forward(&mel_frames, None)?;
        let chunk_frames = encoder_out.shape()[1];

        // Run decoder with state persistence
        let (new_tokens, new_state, last_token) = self.decoder.decode_chunk(
            &encoder_out,
            self.decoder_state.take(),
            self.total_frames,
        )?;

        // Update state
        self.decoder_state = new_state;
        if last_token.is_some() {
            self.last_token = last_token;
        }
        self.total_frames += chunk_frames;

        // Add new tokens
        self.all_tokens.extend(new_tokens);

        // Determine finalization boundary
        self.update_finalization();

        Ok(self.build_update())
    }

    /// Finalize the stream and get final transcription.
    ///
    /// Processes any remaining audio and finalizes all tokens.
    pub fn finalize(&mut self) -> Result<SessionUpdate> {
        // Flush remaining mel frames
        if let Some(mel_frames) = self.mel_extractor.flush(Dtype::Float32)? {
            let (encoder_out, _) = self.encoder.forward(&mel_frames, None)?;
            let chunk_frames = encoder_out.shape()[1];

            let (new_tokens, _, _) = self.decoder.decode_chunk(
                &encoder_out,
                self.decoder_state.take(),
                self.total_frames,
            )?;

            self.total_frames += chunk_frames;
            self.all_tokens.extend(new_tokens);
        }

        // Finalize all remaining tokens
        self.finalized_count = self.all_tokens.len();

        Ok(self.build_update())
    }

    /// Reset the session for a new utterance.
    ///
    /// Clears all state while keeping the model loaded.
    pub fn reset(&mut self) {
        self.mel_extractor.reset();
        self.decoder_state = None;
        self.last_token = None;
        self.all_tokens.clear();
        self.finalized_count = 0;
        self.total_frames = 0;
        self.samples_processed = 0;
    }

    /// Get total audio duration processed (seconds).
    pub fn audio_duration(&self) -> f32 {
        self.samples_processed as f32 / self.sample_rate as f32
    }

    /// Get number of finalized tokens.
    pub fn finalized_token_count(&self) -> usize {
        self.finalized_count
    }

    /// Get total tokens (finalized + partial).
    pub fn total_token_count(&self) -> usize {
        self.all_tokens.len()
    }

    // =========================================================================
    // Internal methods
    // =========================================================================

    fn update_finalization(&mut self) {
        // Finalize tokens that are far enough in the past
        let delay = self.config.finalization_delay_frames;
        let current_frame = self.total_frames;

        let new_finalized = self
            .all_tokens
            .iter()
            .skip(self.finalized_count)
            .take_while(|t| (current_frame - t.frame) as usize >= delay)
            .count();

        self.finalized_count += new_finalized;
    }

    fn build_update(&self) -> SessionUpdate {
        let finalized_decoded = &self.all_tokens[..self.finalized_count];
        let partial_decoded = &self.all_tokens[self.finalized_count..];

        let finalized = self.decoded_to_aligned(finalized_decoded);
        let partial = self.decoded_to_aligned(partial_decoded);

        let finalized_text = finalized
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join("");

        let partial_text = format!(
            "{}{}",
            finalized_text,
            partial
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>()
                .join("")
        );

        SessionUpdate {
            finalized,
            partial,
            finalized_text,
            partial_text,
            audio_duration: self.audio_duration(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_session_config_presets() {
        let default = SessionConfig::default();
        assert!((default.min_chunk_duration - 0.5).abs() < 0.01);

        let low_latency = SessionConfig::low_latency();
        assert!(low_latency.min_chunk_duration < default.min_chunk_duration);

        let high_accuracy = SessionConfig::high_accuracy();
        assert!(high_accuracy.finalization_delay_frames > default.finalization_delay_frames);
    }

    #[test]
    fn test_session_update_empty() {
        let update = SessionUpdate::empty();
        assert!(update.finalized.is_empty());
        assert!(update.partial.is_empty());
        assert!(update.finalized_text.is_empty());
    }
}
