use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::{Array, Dtype};
use rosellas_align::{AlignedResult, segment_sentences, to_aligned_tokens};
use rosellas_audio::audio_to_features;
use rosellas_core::{
    ModelConfig, ModelKind, Result, WeightMap, fetch_model, load_safetensors_with_dtype,
};
use rosellas_decode::{CtcDecoder, DecodingResult, RnntDecoder, TdtDecoder};
use rosellas_nn::ConformerEncoder;

use crate::cache_streaming::{
    CacheStreamingConfig, CacheStreamingSession, EncoderCacheConfig, EncoderCacheStreamingSession,
    SlidingWindowConfig, SlidingWindowSession, VerifiedStreamingConfig, VerifiedStreamingSession,
};
use crate::inference::PipelineMetrics;
use crate::streaming::{SessionConfig, StreamingSession};
use crate::{TranscribeOptions, Transcription};

/// Main Parakeet model
///
/// This struct holds the loaded model weights and can create streaming sessions.
/// Use `clone()` to create a copy that can be used to create additional sessions
/// without reloading from disk.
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

impl Clone for Parakeet {
    /// Clone the model by rebuilding encoder/decoder from stored weights.
    ///
    /// This is useful for creating multiple streaming sessions from the same
    /// loaded model without reloading from disk (~3-5 seconds saved).
    ///
    /// Note: This rebuilds the neural network components from the cached weights,
    /// which takes ~50-100ms but avoids disk I/O and model fetching.
    fn clone(&self) -> Self {
        // Rebuild encoder from cached weights
        let mut encoder = ConformerEncoder::new(self.config.encoder.clone(), self.dtype)
            .expect("Failed to create encoder during clone");
        encoder
            .load_weights(&self.weights, "encoder")
            .expect("Failed to load encoder weights during clone");

        // Rebuild decoder from cached weights
        let kind = self.config.model_kind();
        let decoder = match kind {
            ModelKind::Tdt | ModelKind::TdtCtc => {
                let mut dec = TdtDecoder::new(
                    &self.config.decoder,
                    &self.config.joint,
                    &self.config.model_defaults,
                    self.dtype,
                )
                .expect("Failed to create TDT decoder during clone");
                dec.load_weights(&self.weights, "decoder")
                    .expect("Failed to load decoder weights during clone");
                DecoderVariant::Tdt(dec)
            }
            ModelKind::Rnnt => {
                let mut dec =
                    RnntDecoder::new(&self.config.decoder, &self.config.joint, self.dtype)
                        .expect("Failed to create RNNT decoder during clone");
                dec.load_weights(&self.weights, "decoder")
                    .expect("Failed to load decoder weights during clone");
                DecoderVariant::Rnnt(dec)
            }
            ModelKind::Ctc => {
                let dec = CtcDecoder::new(
                    self.config.encoder.d_model,
                    self.config.decoder.vocab_size,
                    self.dtype,
                )
                .expect("Failed to create CTC decoder during clone");
                DecoderVariant::Ctc(dec)
            }
        };

        Self {
            config: self.config.clone(),
            encoder,
            decoder,
            weights: self.weights.clone(),
            dtype: self.dtype,
            model_id: self.model_id.clone(),
        }
    }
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

    /// Get the model dtype
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Convert this model into a streaming session.
    ///
    /// This consumes the model because the streaming session needs ownership
    /// of the encoder and decoder components.
    ///
    /// Currently only TDT models are supported for streaming.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let model = Parakeet::from_pretrained("nvidia/parakeet-tdt-0.6b-v2")?
    ///     .bf16()
    ///     .build()?;
    ///
    /// let mut session = model.into_stream(SessionConfig::default())?;
    ///
    /// for chunk in audio_chunks {
    ///     let update = session.add_audio(&chunk)?;
    ///     println!("{}", update.partial_text);
    /// }
    ///
    /// let final_result = session.finalize()?;
    /// ```
    pub fn into_stream(self, config: SessionConfig) -> Result<StreamingSession> {
        // Only TDT models support streaming currently
        let decoder = match self.decoder {
            DecoderVariant::Tdt(dec) => dec,
            DecoderVariant::Rnnt(_) => {
                return Err(rosellas_core::Error::Config(
                    "Streaming is only supported for TDT models".into(),
                ));
            }
            DecoderVariant::Ctc(_) => {
                return Err(rosellas_core::Error::Config(
                    "Streaming is only supported for TDT models".into(),
                ));
            }
        };

        let vocabulary = self.config.joint.vocabulary.clone();
        let dtype = self.dtype;

        StreamingSession::new(
            config,
            &self.config,
            self.encoder,
            decoder,
            vocabulary,
            dtype,
        )
    }

    /// Create a cache-aware streaming session without consuming the model.
    ///
    /// This clones the model internally, allowing you to create multiple sessions.
    pub fn cache_stream(&self, config: CacheStreamingConfig) -> Result<CacheStreamingSession> {
        self.clone().into_cache_stream(config)
    }

    /// Convert this model into a cache-aware streaming session.
    ///
    /// This consumes the model. Use `cache_stream()` if you need to create
    /// multiple sessions from the same model.
    ///
    /// This uses mel context caching to provide better accuracy than
    /// basic streaming by including past audio context with each chunk.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
    ///     .bf16()
    ///     .build()?;
    ///
    /// let mut session = model.into_cache_stream(CacheStreamingConfig::default())?;
    ///
    /// for chunk in audio_chunks {
    ///     let update = session.add_audio(&chunk)?;
    ///     println!("{}", update.partial_text);
    /// }
    /// ```
    pub fn into_cache_stream(self, config: CacheStreamingConfig) -> Result<CacheStreamingSession> {
        // Only TDT models support streaming
        let decoder = match self.decoder {
            DecoderVariant::Tdt(dec) => dec,
            DecoderVariant::Rnnt(_) => {
                return Err(rosellas_core::Error::Config(
                    "Cache-aware streaming is only supported for TDT models".into(),
                ));
            }
            DecoderVariant::Ctc(_) => {
                return Err(rosellas_core::Error::Config(
                    "Cache-aware streaming is only supported for TDT models".into(),
                ));
            }
        };

        let vocabulary = self.config.joint.vocabulary.clone();
        let dtype = self.dtype;

        CacheStreamingSession::new(
            config,
            &self.config,
            self.encoder,
            decoder,
            vocabulary,
            dtype,
        )
    }

    /// Create an encoder-cache streaming session without consuming the model.
    ///
    /// This clones the model internally, allowing you to create multiple sessions.
    pub fn encoder_cache_stream(
        &self,
        config: EncoderCacheConfig,
    ) -> Result<EncoderCacheStreamingSession> {
        self.clone().into_encoder_cache_stream(config)
    }

    /// Convert this model into an encoder-cache streaming session.
    ///
    /// This consumes the model. Use `encoder_cache_stream()` if you need to create
    /// multiple sessions from the same model.
    ///
    /// This uses encoder-level caching (NeMo-style) for efficient streaming.
    /// Per-layer attention K/V and conv states are cached, avoiding the
    /// redundant re-processing of context that mel-level caching requires.
    ///
    /// This is more efficient than `into_cache_stream()` especially for
    /// long audio streams.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
    ///     .bf16()
    ///     .build()?;
    ///
    /// let mut session = model.into_encoder_cache_stream(EncoderCacheConfig::default())?;
    ///
    /// for chunk in audio_chunks {
    ///     let update = session.add_audio(&chunk)?;
    ///     println!("{}", update.partial_text);
    /// }
    /// ```
    pub fn into_encoder_cache_stream(
        self,
        config: EncoderCacheConfig,
    ) -> Result<EncoderCacheStreamingSession> {
        // Only TDT models support streaming
        let decoder = match self.decoder {
            DecoderVariant::Tdt(dec) => dec,
            DecoderVariant::Rnnt(_) => {
                return Err(rosellas_core::Error::Config(
                    "Encoder-cache streaming is only supported for TDT models".into(),
                ));
            }
            DecoderVariant::Ctc(_) => {
                return Err(rosellas_core::Error::Config(
                    "Encoder-cache streaming is only supported for TDT models".into(),
                ));
            }
        };

        let vocabulary = self.config.joint.vocabulary.clone();
        let dtype = self.dtype;

        EncoderCacheStreamingSession::new(
            config,
            &self.config,
            self.encoder,
            decoder,
            vocabulary,
            dtype,
        )
    }

    /// Convert to sliding window batch streaming session.
    ///
    /// This mode processes overlapping windows using true batch mode:
    /// - Each window is processed like a complete batch inference
    /// - Uses proper per-feature normalization (same as batch)
    /// - Higher latency (~1s) but better accuracy than streaming
    ///
    /// # Example
    ///
    /// ```ignore
    /// let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
    ///     .bf16()
    ///     .build()?;
    ///
    /// let mut session = model.into_sliding_window(SlidingWindowConfig::default())?;
    ///
    /// for chunk in audio_chunks {
    ///     let update = session.add_audio(&chunk)?;
    ///     println!("{}", update.partial_text);
    /// }
    /// ```
    pub fn into_sliding_window(self, config: SlidingWindowConfig) -> Result<SlidingWindowSession> {
        // Only TDT models support streaming
        let decoder = match self.decoder {
            DecoderVariant::Tdt(dec) => dec,
            DecoderVariant::Rnnt(_) => {
                return Err(rosellas_core::Error::Config(
                    "Sliding window streaming is only supported for TDT models".into(),
                ));
            }
            DecoderVariant::Ctc(_) => {
                return Err(rosellas_core::Error::Config(
                    "Sliding window streaming is only supported for TDT models".into(),
                ));
            }
        };

        let vocabulary = self.config.joint.vocabulary.clone();

        SlidingWindowSession::new(self.encoder, decoder, &self.config, vocabulary, config)
    }

    /// Create a verified streaming session without consuming the model.
    ///
    /// This clones the model internally, allowing you to create multiple sessions
    /// from the same loaded model. Useful for TUI applications with stop/start cycles.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
    ///     .bf16()
    ///     .build()?;
    ///
    /// // Create first session
    /// let mut session1 = model.verified_stream(VerifiedStreamingConfig::default())?;
    /// // ... use session1 ...
    ///
    /// // Create another session from the same model (no disk I/O)
    /// let mut session2 = model.verified_stream(VerifiedStreamingConfig::default())?;
    /// ```
    pub fn verified_stream(
        &self,
        config: VerifiedStreamingConfig,
    ) -> Result<VerifiedStreamingSession> {
        self.clone().into_verified_stream(config)
    }

    /// Convert to verified streaming session (greedy + stable with timestamps).
    ///
    /// This consumes the model. Use `verified_stream()` if you need to create
    /// multiple sessions from the same model.
    ///
    /// This mode provides:
    /// - Fast greedy output (5s window, updated every 500ms) - tentative
    /// - Stable verification (every 5s) - authoritative, advances frontier
    /// - Timestamp-based frontier tracking
    /// - Never reprocesses verified audio
    ///
    /// # Example
    ///
    /// ```ignore
    /// let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
    ///     .bf16()
    ///     .build()?;
    ///
    /// let mut session = model.into_verified_stream(VerifiedStreamingConfig::default())?;
    ///
    /// for chunk in audio_chunks {
    ///     let update = session.add_audio(&chunk)?;
    ///     // update.verified_text - stable, won't change
    ///     // update.text - verified + tentative
    ///     println!("[{}ms] {}", update.frontier_ms, update.text);
    /// }
    /// ```
    pub fn into_verified_stream(
        self,
        config: VerifiedStreamingConfig,
    ) -> Result<VerifiedStreamingSession> {
        // Only TDT models support streaming
        let decoder = match self.decoder {
            DecoderVariant::Tdt(dec) => dec,
            DecoderVariant::Rnnt(_) => {
                return Err(rosellas_core::Error::Config(
                    "Verified streaming is only supported for TDT models".into(),
                ));
            }
            DecoderVariant::Ctc(_) => {
                return Err(rosellas_core::Error::Config(
                    "Verified streaming is only supported for TDT models".into(),
                ));
            }
        };

        let vocabulary = self.config.joint.vocabulary.clone();

        VerifiedStreamingSession::new(self.encoder, decoder, &self.config, vocabulary, config)
    }
}

/// Builder for Rosellas model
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

    pub fn fp16(self) -> Self {
        self.dtype(Dtype::Float16)
    }

    pub fn bf16(self) -> Self {
        self.dtype(Dtype::Bfloat16)
    }

    /// Use 4-bit quantization (where supported).
    pub fn q4(self) -> Self {
        // In the current implementation, this sets the loading dtype.
        // Future versions will trigger nn::quantize for 4-bit weights.
        self.dtype(Dtype::Bfloat16) // Fallback for now
    }

    /// Use 8-bit quantization (where supported).
    pub fn q8(self) -> Self {
        self.dtype(Dtype::Bfloat16) // Fallback for now
    }

    pub fn build(self) -> Result<Parakeet> {
        // Check if model_id is a local path
        let local_path = PathBuf::from(&self.model_id);
        let (config_path, weights_path) = if local_path.is_dir() {
            // Load from local directory (e.g., converted nemotron model)
            let config = local_path.join("config.json");
            let weights = local_path.join("model.safetensors");
            if !config.exists() {
                return Err(rosellas_core::Error::Config(format!(
                    "Config not found: {}",
                    config.display()
                )));
            }
            if !weights.exists() {
                return Err(rosellas_core::Error::Config(format!(
                    "Weights not found: {}",
                    weights.display()
                )));
            }
            (config, weights)
        } else {
            // Fetch from HuggingFace
            fetch_model(&self.model_id, self.cache_dir)?
        };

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
