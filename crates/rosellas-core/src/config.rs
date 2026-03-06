use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub target: Option<String>,
    pub preprocessor: PreprocessConfig,
    pub encoder: ConformerConfig,
    pub decoder: DecoderConfig,
    pub joint: JointConfig,
    #[serde(default)]
    pub model_defaults: ModelDefaults,
}

impl ModelConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let contents = std::fs::read_to_string(path)?;
        serde_json::from_str(&contents).map_err(Error::from)
    }

    pub fn model_kind(&self) -> ModelKind {
        if let Some(target) = self.target.as_deref() {
            if target.contains("HybridRNNTCTC") && self.model_defaults.tdt_durations.is_some() {
                return ModelKind::TdtCtc;
            }
            if target.contains("RNNTBPE") && self.model_defaults.tdt_durations.is_some() {
                return ModelKind::Tdt;
            }
            if target.contains("RNNTBPE") {
                return ModelKind::Rnnt;
            }
            if target.contains("CTC") {
                return ModelKind::Ctc;
            }
        }

        // Fallback based on TDT durations presence
        if self.model_defaults.tdt_durations.is_some() {
            ModelKind::Tdt
        } else {
            ModelKind::Rnnt
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelKind {
    Tdt,
    TdtCtc,
    Rnnt,
    Ctc,
}

impl std::fmt::Display for ModelKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tdt => write!(f, "TDT"),
            Self::TdtCtc => write!(f, "TDT-CTC"),
            Self::Rnnt => write!(f, "RNN-T"),
            Self::Ctc => write!(f, "CTC"),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ModelDefaults {
    #[serde(default)]
    pub tdt_durations: Option<Vec<i32>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PreprocessConfig {
    pub sample_rate: u32,
    pub normalize: String,
    pub window_size: f32,
    pub window_stride: f32,
    pub window: String,
    pub features: usize,
    pub n_fft: usize,
    #[serde(default)]
    pub dither: f32,
    #[serde(default)]
    pub pad_to: usize,
    #[serde(default)]
    pub pad_value: f32,
    #[serde(default = "default_preemph")]
    pub preemph: Option<f32>,
    #[serde(default = "default_mag_power")]
    pub mag_power: f32,
    /// Magnitude mode for spectrogram computation:
    /// - "L1": |real| + |imag| (used by TDT models, default for backward compatibility)
    /// - "L2": sqrt(real² + imag²) (standard, used by NeMo RNNT models)
    #[serde(default = "default_magnitude_mode")]
    pub magnitude_mode: String,
}

fn default_magnitude_mode() -> String {
    "L1".to_string()
}

fn default_preemph() -> Option<f32> {
    Some(0.97)
}

fn default_mag_power() -> f32 {
    2.0
}

impl PreprocessConfig {
    pub fn window_samples(&self) -> usize {
        (self.window_size * self.sample_rate as f32) as usize
    }

    pub fn hop_samples(&self) -> usize {
        (self.window_stride * self.sample_rate as f32) as usize
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConformerConfig {
    pub feat_in: i32,
    pub n_layers: i32,
    pub d_model: i32,
    pub n_heads: i32,
    pub ff_expansion_factor: i32,
    pub subsampling_factor: i32,
    pub self_attention_model: String,
    pub subsampling: String,
    pub conv_kernel_size: i32,
    pub subsampling_conv_channels: i32,
    pub pos_emb_max_len: i32,
    #[serde(default)]
    pub causal_downsampling: bool,
    #[serde(default = "default_true")]
    pub use_bias: bool,
    #[serde(default)]
    pub xscaling: bool,
    #[serde(default)]
    pub subsampling_conv_chunking_factor: i32,
    #[serde(default)]
    pub att_context_size: Option<[i32; 2]>,
    /// Normalization type in conv module: "batch_norm" or "layer_norm"
    #[serde(default = "default_conv_norm_type")]
    pub conv_norm_type: String,
}

fn default_conv_norm_type() -> String {
    "batch_norm".to_string()
}

fn default_true() -> bool {
    true
}

impl ConformerConfig {
    pub fn ff_hidden(&self) -> i32 {
        self.d_model * self.ff_expansion_factor
    }

    pub fn head_dim(&self) -> i32 {
        self.d_model / self.n_heads
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    pub blank_as_pad: bool,
    pub prednet: PredictNetConfig,
    pub vocab_size: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PredictNetConfig {
    pub pred_hidden: i32,
    pub pred_rnn_layers: i32,
    #[serde(default)]
    pub rnn_hidden_size: Option<i32>,
}

impl PredictNetConfig {
    pub fn hidden_size(&self) -> i32 {
        self.rnn_hidden_size.unwrap_or(self.pred_hidden)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct JointConfig {
    pub jointnet: JointNetConfig,
    pub num_classes: i32,
    pub vocabulary: Vec<String>,
    #[serde(default)]
    pub num_extra_outputs: i32,
}

impl JointConfig {
    pub fn output_size(&self) -> i32 {
        self.num_classes + 1 + self.num_extra_outputs // +1 for blank
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct JointNetConfig {
    pub joint_hidden: i32,
    pub activation: String,
    pub encoder_hidden: i32,
    pub pred_hidden: i32,
}

// =============================================================================
// Runtime Configuration (DeepSeek-OCR Pattern)
// =============================================================================

/// Runtime configuration for inference.
///
/// Separate from ModelConfig to allow CLI overrides and runtime tuning
/// without modifying model configuration. Follows the DeepSeek-OCR pattern
/// of flexible, hierarchical configuration with sensible defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    /// Enable performance metrics collection
    pub metrics_enabled: bool,

    /// Print timing breakdown for each phase
    pub print_timings: bool,

    /// Verbose output (debug info to stderr)
    pub verbose: bool,

    /// Model precision: "bf16" or "fp32"
    pub precision: String,

    /// Audio chunking settings
    pub chunking: ChunkingConfig,

    /// Sentence segmentation settings
    pub sentence: SentenceSettings,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            metrics_enabled: true,
            print_timings: false,
            verbose: false,
            precision: "bf16".to_string(),
            chunking: ChunkingConfig::default(),
            sentence: SentenceSettings::default(),
        }
    }
}

impl RuntimeConfig {
    /// Load configuration from a JSON file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let contents = std::fs::read_to_string(path)?;
        serde_json::from_str(&contents).map_err(Error::from)
    }

    /// Load from file if it exists, otherwise use defaults.
    pub fn load_or_default(path: impl AsRef<Path>) -> Self {
        Self::load(path).unwrap_or_default()
    }

    /// Merge with CLI overrides.
    ///
    /// CLI values take precedence when provided (Some values).
    pub fn merge_cli(
        mut self,
        precision: Option<&str>,
        verbose: Option<bool>,
        chunk_duration: Option<f32>,
        overlap: Option<f32>,
        max_words: Option<usize>,
        silence_gap: Option<f32>,
        max_duration: Option<f32>,
    ) -> Self {
        if let Some(p) = precision {
            self.precision = p.to_string();
        }
        if let Some(v) = verbose {
            self.verbose = v;
            if v {
                self.print_timings = true;
            }
        }
        if let Some(d) = chunk_duration {
            self.chunking.chunk_duration = d;
        }
        if let Some(o) = overlap {
            self.chunking.overlap = o;
        }
        if let Some(w) = max_words {
            self.sentence.max_words = Some(w);
        }
        if let Some(g) = silence_gap {
            self.sentence.silence_gap = Some(g);
        }
        if let Some(d) = max_duration {
            self.sentence.max_duration = Some(d);
        }
        self
    }

    /// Save configuration to a JSON file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let contents = serde_json::to_string_pretty(self)?;
        std::fs::write(path, contents)?;
        Ok(())
    }

    /// Check if using bfloat16 precision.
    pub fn is_bf16(&self) -> bool {
        self.precision.to_lowercase() == "bf16" || self.precision.to_lowercase() == "bfloat16"
    }
}

/// Audio chunking configuration for long audio files.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ChunkingConfig {
    /// Chunk duration in seconds (0 to disable chunking)
    pub chunk_duration: f32,

    /// Overlap between chunks in seconds
    pub overlap: f32,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            chunk_duration: 120.0,
            overlap: 15.0,
        }
    }
}

/// Sentence segmentation settings.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SentenceSettings {
    /// Maximum words per sentence
    pub max_words: Option<usize>,

    /// Split on silence gaps longer than this (seconds)
    pub silence_gap: Option<f32>,

    /// Maximum sentence duration (seconds)
    pub max_duration: Option<f32>,
}
