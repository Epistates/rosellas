use std::path::PathBuf;

use mlx_rs::Dtype;
use rosellas_align::{segment_sentences, to_aligned_tokens, AlignedResult};
use rosellas_audio::audio_to_features;
use rosellas_core::{
    fetch_model, load_safetensors, ModelConfig, ModelKind, Result, WeightMap,
};
use rosellas_decode::{CtcDecoder, DecodingResult, RnntDecoder, TdtDecoder};
use rosellas_nn::ConformerEncoder;

use crate::{TranscribeOptions, Transcription};

/// Main Parakeet model
pub struct Parakeet {
    config: ModelConfig,
    encoder: ConformerEncoder,
    decoder: DecoderVariant,
    weights: WeightMap,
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

    /// Transcribe audio file
    pub fn transcribe(
        &mut self,
        audio_path: impl AsRef<std::path::Path>,
        options: TranscribeOptions,
    ) -> Result<Transcription> {
        let audio_path = audio_path.as_ref();

        // Extract mel spectrogram
        let mel = audio_to_features(audio_path, &self.config.preprocessor, self.dtype)?;
        eprintln!("DEBUG: mel shape = {:?}", mel.shape());

        // DEBUG: Dump last frame
        {
            let mel_slice = mel.as_slice::<f32>();
            let shape = mel.shape(); // [1, time, freq]
            let time_dim = shape[1] as usize;
            let freq_dim = shape[2] as usize;
            let last_frame_start = (time_dim - 1) * freq_dim;
            if last_frame_start + freq_dim <= mel_slice.len() {
                let last_frame = &mel_slice[last_frame_start..last_frame_start + freq_dim];
                eprintln!("DEBUG: Rust Last Frame ({}): {:?}", time_dim-1, last_frame);
            }
        }

        // Run encoder
        let (encoder_out, _lengths) = self.encoder.forward(&mel, None)?;
        eprintln!("DEBUG: encoder_out shape = {:?}", encoder_out.shape());

        // Debug encoder output values at multiple frames
        let enc_shape = encoder_out.shape();
        let hidden = enc_shape[2] as usize;
        let enc_vec: Vec<f32> = encoder_out.as_slice().to_vec();
        for frame in [0, 20, 50, 100] {
            if frame < enc_shape[1] as usize {
                let start = frame * hidden;
                eprintln!("DEBUG: Frame {} first 5: {:?}", frame, &enc_vec[start..start+5]);
            }
        }

        // Run decoder
        let decoded = self.decode(&encoder_out)?;
        eprintln!("DEBUG: decoded {} tokens", decoded.tokens.len());

        // Convert to aligned tokens
        let frame_duration = self.frame_duration();
        let tokens = to_aligned_tokens(&decoded.tokens, self.vocabulary(), frame_duration);

        // Segment into sentences
        let sentence_config = options.sentence_config.unwrap_or_default();
        let sentences = segment_sentences(tokens, &sentence_config);

        let result = AlignedResult::new(sentences, None);

        Ok(Transcription {
            result,
            model_id: self.model_id.clone(),
            kind: self.kind(),
        })
    }

    fn decode(&mut self, encoder_out: &mlx_rs::Array) -> Result<DecodingResult> {
        match &mut self.decoder {
            DecoderVariant::Tdt(dec) => dec.decode(encoder_out),
            DecoderVariant::Rnnt(dec) => dec.decode(encoder_out),
            DecoderVariant::Ctc(dec) => dec.decode(encoder_out),
        }
    }

    fn frame_duration(&self) -> f32 {
        let hop = self.config.preprocessor.hop_samples();
        let subsample = self.config.encoder.subsampling_factor;
        (hop as f32 * subsample as f32) / self.config.preprocessor.sample_rate as f32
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

        // Load weights
        let weights = load_safetensors(&weights_path)?;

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
