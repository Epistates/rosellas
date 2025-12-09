//! Three-phase inference pipeline with performance instrumentation.
//!
//! This module implements the DeepSeek-OCR-inspired three-phase pipeline pattern:
//! 1. **Prepare**: Audio loading and feature extraction (mel spectrogram)
//! 2. **Compute**: Neural network inference (encoder + decoder)
//! 3. **Output**: Token alignment and sentence segmentation
//!
//! Each phase is explicitly tracked with timing metrics for observability.

use std::path::Path;
use std::time::{Duration, Instant};

use mlx_rs::{Array, Dtype};
use rosellas_align::{segment_sentences, to_aligned_tokens, AlignedResult};
use rosellas_audio::audio_to_features;
use rosellas_core::{ModelConfig, Result};
use rosellas_decode::DecodingResult;

/// Performance metrics for pipeline phases.
///
/// Tracks timing for each phase of the inference pipeline, enabling
/// data-driven optimization and user visibility into processing time.
#[derive(Debug, Clone, Default)]
pub struct PipelineMetrics {
    /// Time spent loading and converting audio to mel spectrogram
    pub prepare_duration: Option<Duration>,
    /// Time spent in encoder forward pass
    pub encode_duration: Option<Duration>,
    /// Time spent in decoder (greedy search)
    pub decode_duration: Option<Duration>,
    /// Time spent aligning tokens and segmenting sentences
    pub output_duration: Option<Duration>,
    /// Total pipeline duration (all phases)
    pub total_duration: Option<Duration>,
    /// Number of audio frames processed
    pub num_frames: Option<usize>,
    /// Number of tokens decoded
    pub num_tokens: Option<usize>,
}

impl PipelineMetrics {
    /// Create new empty metrics.
    pub fn new() -> Self {
        Self::default()
    }

    /// Calculate tokens per second throughput.
    pub fn tokens_per_second(&self) -> Option<f64> {
        match (self.num_tokens, self.total_duration) {
            (Some(tokens), Some(duration)) if !duration.is_zero() => {
                Some(tokens as f64 / duration.as_secs_f64())
            }
            _ => None,
        }
    }

    /// Calculate real-time factor (processing time / audio duration).
    pub fn real_time_factor(&self, audio_duration_secs: f64) -> Option<f64> {
        self.total_duration
            .map(|d| d.as_secs_f64() / audio_duration_secs)
    }

    /// Format metrics as a human-readable summary.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();

        if let Some(d) = self.prepare_duration {
            parts.push(format!("prepare: {:.1}ms", d.as_secs_f64() * 1000.0));
        }
        if let Some(d) = self.encode_duration {
            parts.push(format!("encode: {:.1}ms", d.as_secs_f64() * 1000.0));
        }
        if let Some(d) = self.decode_duration {
            parts.push(format!("decode: {:.1}ms", d.as_secs_f64() * 1000.0));
        }
        if let Some(d) = self.output_duration {
            parts.push(format!("output: {:.1}ms", d.as_secs_f64() * 1000.0));
        }
        if let Some(d) = self.total_duration {
            parts.push(format!("total: {:.1}ms", d.as_secs_f64() * 1000.0));
        }
        if let Some(tps) = self.tokens_per_second() {
            parts.push(format!("{:.1} tok/s", tps));
        }

        parts.join(", ")
    }
}

/// Phase-specific context for error reporting.
#[derive(Debug, Clone)]
pub struct PhaseContext {
    /// Current phase name
    pub phase: &'static str,
    /// Current frame index (if applicable)
    pub frame: Option<usize>,
    /// Total frames (if known)
    pub total_frames: Option<usize>,
    /// Additional context message
    pub detail: Option<String>,
}

impl PhaseContext {
    pub fn prepare() -> Self {
        Self {
            phase: "prepare",
            frame: None,
            total_frames: None,
            detail: None,
        }
    }

    pub fn encode(frame: usize, total: usize) -> Self {
        Self {
            phase: "encode",
            frame: Some(frame),
            total_frames: Some(total),
            detail: None,
        }
    }

    pub fn decode(frame: usize, total: usize) -> Self {
        Self {
            phase: "decode",
            frame: Some(frame),
            total_frames: Some(total),
            detail: None,
        }
    }

    pub fn output() -> Self {
        Self {
            phase: "output",
            frame: None,
            total_frames: None,
            detail: None,
        }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }
}

impl std::fmt::Display for PhaseContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}]", self.phase)?;
        if let Some(frame) = self.frame {
            if let Some(total) = self.total_frames {
                write!(f, " frame {}/{}", frame, total)?;
            } else {
                write!(f, " frame {}", frame)?;
            }
        }
        if let Some(ref detail) = self.detail {
            write!(f, " {}", detail)?;
        }
        Ok(())
    }
}

/// Result of the prepare phase (audio → features).
#[derive(Debug)]
pub struct PrepareResult {
    /// Mel spectrogram features [batch, features, time]
    pub features: Array,
    /// Number of frames in the spectrogram
    pub num_frames: usize,
    /// Duration of this phase
    pub duration: Duration,
}

/// Result of the encode phase (features → encoder output).
#[derive(Debug)]
pub struct EncodeResult {
    /// Encoder output [batch, time, hidden]
    pub encoder_out: Array,
    /// Sequence lengths
    pub lengths: Array,
    /// Number of output frames
    pub num_frames: usize,
    /// Duration of this phase
    pub duration: Duration,
}

/// Result of the decode phase (encoder output → tokens).
#[derive(Debug)]
pub struct DecodeResult {
    /// Raw decoding result with tokens and durations
    pub decoded: DecodingResult,
    /// Number of tokens decoded
    pub num_tokens: usize,
    /// Duration of this phase
    pub duration: Duration,
}

/// Result of the output phase (tokens → aligned result).
#[derive(Debug)]
pub struct OutputResult {
    /// Aligned and segmented result
    pub aligned: AlignedResult,
    /// Duration of this phase
    pub duration: Duration,
}

/// Three-phase inference pipeline.
///
/// Orchestrates the prepare → compute → output flow with explicit phase
/// boundaries and performance instrumentation.
pub struct InferencePipeline<'a> {
    config: &'a ModelConfig,
    dtype: Dtype,
    vocabulary: &'a [String],
    frame_duration: f32,
    metrics_enabled: bool,
}

impl<'a> InferencePipeline<'a> {
    /// Create a new inference pipeline.
    pub fn new(
        config: &'a ModelConfig,
        dtype: Dtype,
        vocabulary: &'a [String],
        frame_duration: f32,
    ) -> Self {
        Self {
            config,
            dtype,
            vocabulary,
            frame_duration,
            metrics_enabled: true,
        }
    }

    /// Enable or disable metrics collection.
    pub fn with_metrics(mut self, enabled: bool) -> Self {
        self.metrics_enabled = enabled;
        self
    }

    /// Phase 1: Prepare - Load audio and extract features.
    ///
    /// Converts raw audio file to mel spectrogram features suitable for
    /// the encoder. Handles resampling, normalization, and feature extraction.
    pub fn prepare(&self, audio_path: &Path) -> Result<PrepareResult> {
        let start = Instant::now();

        let features = audio_to_features(audio_path, &self.config.preprocessor, self.dtype)?;
        let num_frames = features.dim(-1) as usize;

        Ok(PrepareResult {
            features,
            num_frames,
            duration: start.elapsed(),
        })
    }

    /// Phase 2a: Encode - Run encoder forward pass.
    ///
    /// Processes mel spectrogram through the Conformer encoder to produce
    /// contextualized audio representations.
    pub fn encode<E>(&self, features: &Array, encoder: &mut E) -> Result<EncodeResult>
    where
        E: Encoder,
    {
        let start = Instant::now();

        let (encoder_out, lengths) = encoder.forward(features)?;
        let num_frames = encoder_out.dim(-2) as usize;

        Ok(EncodeResult {
            encoder_out,
            lengths,
            num_frames,
            duration: start.elapsed(),
        })
    }

    /// Phase 2b: Decode - Run decoder to generate tokens.
    ///
    /// Uses greedy decoding to convert encoder outputs into token sequences.
    pub fn decode<D>(&self, encoder_out: &Array, decoder: &mut D) -> Result<DecodeResult>
    where
        D: Decoder,
    {
        let start = Instant::now();

        let decoded = decoder.decode(encoder_out)?;
        let num_tokens = decoded.tokens.len();

        Ok(DecodeResult {
            decoded,
            num_tokens,
            duration: start.elapsed(),
        })
    }

    /// Phase 3: Output - Align tokens and segment into sentences.
    ///
    /// Converts raw tokens into aligned tokens with timestamps, then
    /// segments into sentences based on configuration.
    pub fn output(
        &self,
        decoded: &DecodingResult,
        sentence_config: &rosellas_align::SentenceConfig,
    ) -> Result<OutputResult> {
        let start = Instant::now();

        // Convert to aligned tokens with timestamps
        let tokens = to_aligned_tokens(&decoded.tokens, self.vocabulary, self.frame_duration);

        // Segment into sentences
        let sentences = segment_sentences(tokens, sentence_config);

        let aligned = AlignedResult::new(sentences, None);

        Ok(OutputResult {
            aligned,
            duration: start.elapsed(),
        })
    }

    /// Run the complete pipeline and collect metrics.
    ///
    /// Executes all three phases in sequence, collecting timing metrics
    /// for each phase.
    pub fn run<E, D>(
        &self,
        audio_path: &Path,
        encoder: &mut E,
        decoder: &mut D,
        sentence_config: &rosellas_align::SentenceConfig,
    ) -> Result<(AlignedResult, PipelineMetrics)>
    where
        E: Encoder,
        D: Decoder,
    {
        let pipeline_start = Instant::now();
        let mut metrics = PipelineMetrics::new();

        // Phase 1: Prepare
        let prepare_result = self.prepare(audio_path)?;
        metrics.prepare_duration = Some(prepare_result.duration);

        // Phase 2a: Encode
        let encode_result = self.encode(&prepare_result.features, encoder)?;
        metrics.encode_duration = Some(encode_result.duration);
        metrics.num_frames = Some(encode_result.num_frames);

        // Phase 2b: Decode
        let decode_result = self.decode(&encode_result.encoder_out, decoder)?;
        metrics.decode_duration = Some(decode_result.duration);
        metrics.num_tokens = Some(decode_result.num_tokens);

        // Phase 3: Output
        let output_result = self.output(&decode_result.decoded, sentence_config)?;
        metrics.output_duration = Some(output_result.duration);

        metrics.total_duration = Some(pipeline_start.elapsed());

        Ok((output_result.aligned, metrics))
    }
}

/// Trait for encoder implementations.
pub trait Encoder {
    fn forward(&mut self, features: &Array) -> Result<(Array, Array)>;
}

/// Trait for decoder implementations.
pub trait Decoder {
    fn decode(&mut self, encoder_out: &Array) -> Result<DecodingResult>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metrics_summary() {
        let mut metrics = PipelineMetrics::new();
        metrics.prepare_duration = Some(Duration::from_millis(100));
        metrics.encode_duration = Some(Duration::from_millis(200));
        metrics.decode_duration = Some(Duration::from_millis(150));
        metrics.output_duration = Some(Duration::from_millis(50));
        metrics.total_duration = Some(Duration::from_millis(500));
        metrics.num_tokens = Some(50);

        let summary = metrics.summary();
        assert!(summary.contains("prepare:"));
        assert!(summary.contains("encode:"));
        assert!(summary.contains("decode:"));
        assert!(summary.contains("total:"));
        assert!(summary.contains("tok/s"));
    }

    #[test]
    fn test_phase_context_display() {
        let ctx = PhaseContext::decode(42, 171);
        let s = ctx.to_string();
        assert!(s.contains("decode"));
        assert!(s.contains("42"));
        assert!(s.contains("171"));
    }
}
