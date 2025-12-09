use std::path::Path;

use serde::Deserialize;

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
