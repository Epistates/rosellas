use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::{Array, Dtype};
use rosellas_align::{segment_sentences, to_aligned_tokens, AlignedResult};
use rosellas_audio::audio_to_features;
use rosellas_core::{
    fetch_model, load_safetensors_with_dtype, ModelConfig, ModelKind, Result, WeightMap,
};
use rosellas_decode::{CtcDecoder, DecodingResult, RnntDecoder, TdtDecoder};
use rosellas_nn::ConformerEncoder;

use crate::inference::{Decoder, Encoder, PipelineMetrics};
use crate::{TranscribeOptions, Transcription};

/// Main Parakeet model
pub struct Parakeet {
    config: ModelConfig,
    encoder: ConformerEncoder,
    decoder: DecoderVariant,
    #[allow(dead_code)]
    weights: WeightMap,
    #[allow(dead_code)]
    dtype: Dtype,
    model_id: String,
}

enum DecoderVariant {
    Tdt(TdtDecoder),
    Rnnt(RnntDecoder),
    Ctc(CtcDecoder),
}

impl Parakeet {
    /// Load model from HuggingFace Hub
    pub fn from_pretrained(model_id: &str) -> Result<ParakeetBuilder> {
        ParakeetBuilder::new(model_id)
    }

    /// Get model configuration
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Get model kind (TDT, RNNT, CTC)
    pub fn kind(&self) -> ModelKind {
        self.config.model_kind()
    }

    /// Get vocabulary
    pub fn vocabulary(&self) -> &[String] {
        &self.config.joint.vocabulary
    }

    /// Transcribe audio file.
    ///
    /// This is the simple API that hides pipeline details.
    /// For performance metrics, use `transcribe_with_metrics`.
    pub fn transcribe(
        &mut self,
        audio_path: impl AsRef<std::path::Path>,
        options: TranscribeOptions,
    ) -> Result<Transcription> {
        let (transcription, _metrics) = self.transcribe_with_metrics(audio_path, options)?;
        Ok(transcription)
    }

    /// Transcribe audio file with performance metrics.
    ///
    /// Returns both the transcription result and detailed timing metrics
    /// for each phase of the inference pipeline.
    pub fn transcribe_with_metrics(
        &mut self,
        audio_path: impl AsRef<std::path::Path>,
        options: TranscribeOptions,
    ) -> Result<(Transcription, PipelineMetrics)> {
        let audio_path = audio_path.as_ref();
        let pipeline_start = Instant::now();
        let mut metrics = PipelineMetrics::new();

        // Phase 1: Prepare - Extract mel spectrogram
        // Always use float32 for mel extraction to match Python parakeet-mlx
        // The encoder will handle dtype conversion internally
        let prepare_start = Instant::now();
        let mel = audio_to_features(audio_path, &self.config.preprocessor, Dtype::Float32)?;
        metrics.prepare_duration = Some(prepare_start.elapsed());

        // Phase 2a: Encode - Run encoder forward pass
        let encode_start = Instant::now();
        let (encoder_out, _lengths) = self.encoder.forward(&mel, None)?;
        metrics.encode_duration = Some(encode_start.elapsed());
        metrics.num_frames = Some(encoder_out.dim(-2) as usize);

        // Phase 2b: Decode - Run decoder to generate tokens
        let decode_start = Instant::now();
        let decoded = self.run_decoder(&encoder_out)?;
        metrics.decode_duration = Some(decode_start.elapsed());
        metrics.num_tokens = Some(decoded.tokens.len());

        // Phase 3: Output - Align tokens and segment into sentences
        let output_start = Instant::now();
        let frame_duration = self.frame_duration();
        let tokens = to_aligned_tokens(&decoded.tokens, self.vocabulary(), frame_duration);
        let sentence_config = options.sentence_config.unwrap_or_default();
        let sentences = segment_sentences(tokens, &sentence_config);
        let result = AlignedResult::new(sentences, None);
        metrics.output_duration = Some(output_start.elapsed());

        metrics.total_duration = Some(pipeline_start.elapsed());

        let transcription = Transcription {
            result,
            model_id: self.model_id.clone(),
            kind: self.kind(),
        };

        Ok((transcription, metrics))
    }

    /// Run the decoder on encoder output.
    fn run_decoder(&mut self, encoder_out: &Array) -> Result<DecodingResult> {
        match &mut self.decoder {
            DecoderVariant::Tdt(dec) => dec.decode(encoder_out),
            DecoderVariant::Rnnt(dec) => dec.decode(encoder_out),
            DecoderVariant::Ctc(dec) => dec.decode(encoder_out),
        }
    }

    /// Calculate frame duration in seconds.
    pub fn frame_duration(&self) -> f32 {
        let hop = self.config.preprocessor.hop_samples();
        let subsample = self.config.encoder.subsampling_factor;
        (hop as f32 * subsample as f32) / self.config.preprocessor.sample_rate as f32
    }
}

// =============================================================================
// Trait Implementations for Pipeline Integration
// =============================================================================

/// Wrapper to implement Encoder trait for ConformerEncoder
#[allow(dead_code)]
struct EncoderWrapper<'a>(&'a mut ConformerEncoder);

impl Encoder for EncoderWrapper<'_> {
    fn forward(&mut self, features: &Array) -> Result<(Array, Array)> {
        self.0.forward(features, None)
    }
}

/// Wrapper to implement Decoder trait for DecoderVariant
#[allow(dead_code)]
struct DecoderWrapper<'a>(&'a mut DecoderVariant);

impl Decoder for DecoderWrapper<'_> {
    fn decode(&mut self, encoder_out: &Array) -> Result<DecodingResult> {
        match self.0 {
            DecoderVariant::Tdt(dec) => dec.decode(encoder_out),
            DecoderVariant::Rnnt(dec) => dec.decode(encoder_out),
            DecoderVariant::Ctc(dec) => dec.decode(encoder_out),
        }
    }
}

/// Builder for Parakeet model
pub struct ParakeetBuilder {
    model_id: String,
    cache_dir: Option<PathBuf>,
    dtype: Dtype,
}

impl ParakeetBuilder {
    pub fn new(model_id: impl Into<String>) -> Result<Self> {
        Ok(Self {
            model_id: model_id.into(),
            cache_dir: None,
            dtype: Dtype::Bfloat16,
        })
    }

    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    pub fn dtype(mut self, dtype: Dtype) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn fp32(self) -> Self {
        self.dtype(Dtype::Float32)
    }

    pub fn bf16(self) -> Self {
        self.dtype(Dtype::Bfloat16)
    }

    pub fn build(self) -> Result<Parakeet> {
        // Fetch model files
        let (config_path, weights_path) = fetch_model(&self.model_id, self.cache_dir)?;

        // Load config
        let config = ModelConfig::load(&config_path)?;

        // Load weights and cast to requested dtype
        let weights = load_safetensors_with_dtype(&weights_path, self.dtype)?;

        // Build encoder
        let mut encoder = ConformerEncoder::new(config.encoder.clone(), self.dtype)?;
        encoder.load_weights(&weights, "encoder")?;

        // Build decoder based on model kind
        let kind = config.model_kind();
        let decoder = match kind {
            ModelKind::Tdt | ModelKind::TdtCtc => {
                let mut dec = TdtDecoder::new(
                    &config.decoder,
                    &config.joint,
                    &config.model_defaults,
                    self.dtype,
                )?;
                dec.load_weights(&weights, "decoder")?;
                DecoderVariant::Tdt(dec)
            }
            ModelKind::Rnnt => {
                let mut dec = RnntDecoder::new(&config.decoder, &config.joint, self.dtype)?;
                dec.load_weights(&weights, "decoder")?;
                DecoderVariant::Rnnt(dec)
            }
            ModelKind::Ctc => {
                let dec = CtcDecoder::new(
                    config.encoder.d_model,
                    config.decoder.vocab_size,
                    self.dtype,
                )?;
                DecoderVariant::Ctc(dec)
            }
        };

        Ok(Parakeet {
            config,
            encoder,
            decoder,
            weights,
            dtype: self.dtype,
            model_id: self.model_id,
        })
    }
}
