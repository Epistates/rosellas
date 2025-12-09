use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    #[error("{0}")]
    Message(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("MLX error: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),

    #[error("MLX IO error: {0}")]
    MlxIo(#[from] mlx_rs::error::IoError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HuggingFace Hub error: {0}")]
    HfHub(#[from] hf_hub::api::sync::ApiError),

    #[error("Audio processing error: {0}")]
    Audio(String),

    #[error("Model error: {0}")]
    Model(String),

    #[error("Weight loading error: {0}")]
    Weight(String),

    #[error("Config error: {0}")]
    Config(String),

    #[error("Decoding error: {0}")]
    Decode(String),

    #[error("Shape mismatch: expected {expected:?}, got {got:?}")]
    ShapeMismatch { expected: Vec<i32>, got: Vec<i32> },

    #[error("Missing weight: {0}")]
    MissingWeight(String),
}

impl Error {
    pub fn msg(s: impl Into<String>) -> Self {
        Self::Message(s.into())
    }

    pub fn audio(s: impl Into<String>) -> Self {
        Self::Audio(s.into())
    }

    pub fn model(s: impl Into<String>) -> Self {
        Self::Model(s.into())
    }

    pub fn weight(s: impl Into<String>) -> Self {
        Self::Weight(s.into())
    }

    pub fn config(s: impl Into<String>) -> Self {
        Self::Config(s.into())
    }

    pub fn decode(s: impl Into<String>) -> Self {
        Self::Decode(s.into())
    }

    pub fn missing_weight(name: impl Into<String>) -> Self {
        Self::MissingWeight(name.into())
    }

    pub fn shape_mismatch(expected: &[i32], got: &[i32]) -> Self {
        Self::ShapeMismatch {
            expected: expected.to_vec(),
            got: got.to_vec(),
        }
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Self::Message(s.to_string())
    }
}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Self::Message(s)
    }
}
