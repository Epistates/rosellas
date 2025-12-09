use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

/// Context for decoding errors with frame and tensor information.
///
/// Following the DeepSeek-OCR pattern of rich error context for debugging.
#[derive(Debug, Clone)]
pub struct DecodeContext {
    /// Current frame index being processed
    pub frame: usize,
    /// Total number of frames
    pub total_frames: usize,
    /// Current token index (if applicable)
    pub token_idx: Option<usize>,
    /// Tensor shape at error point (if applicable)
    pub tensor_shape: Option<Vec<i32>>,
    /// Additional detail message
    pub detail: Option<String>,
}

impl DecodeContext {
    /// Create a new decode context for the given frame.
    pub fn at_frame(frame: usize, total_frames: usize) -> Self {
        Self {
            frame,
            total_frames,
            token_idx: None,
            tensor_shape: None,
            detail: None,
        }
    }

    /// Add token index to context.
    pub fn with_token(mut self, idx: usize) -> Self {
        self.token_idx = Some(idx);
        self
    }

    /// Add tensor shape to context.
    pub fn with_shape(mut self, shape: &[i32]) -> Self {
        self.tensor_shape = Some(shape.to_vec());
        self
    }

    /// Add detail message to context.
    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }
}

impl std::fmt::Display for DecodeContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "frame {}/{}", self.frame, self.total_frames)?;
        if let Some(token) = self.token_idx {
            write!(f, ", token {}", token)?;
        }
        if let Some(ref shape) = self.tensor_shape {
            write!(f, ", shape {:?}", shape)?;
        }
        if let Some(ref detail) = self.detail {
            write!(f, ": {}", detail)?;
        }
        Ok(())
    }
}

/// Pipeline phase identifier for error context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Audio loading and feature extraction
    Prepare,
    /// Encoder forward pass
    Encode,
    /// Decoder token generation
    Decode,
    /// Token alignment and sentence segmentation
    Output,
}

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Prepare => write!(f, "prepare"),
            Self::Encode => write!(f, "encode"),
            Self::Decode => write!(f, "decode"),
            Self::Output => write!(f, "output"),
        }
    }
}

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

    /// Decoding error with rich context (frame, tensor info).
    #[error("Decoding error at {context}: {message}")]
    DecodeWithContext {
        message: String,
        context: DecodeContext,
    },

    /// Pipeline phase error with context.
    #[error("Pipeline error in {phase} phase: {message}")]
    Pipeline { phase: Phase, message: String },

    #[error("Shape mismatch: expected {expected:?}, got {got:?}")]
    ShapeMismatch { expected: Vec<i32>, got: Vec<i32> },

    /// Shape mismatch with operation context.
    #[error("Shape mismatch in {operation}: expected {expected:?}, got {got:?}")]
    ShapeMismatchInOp {
        operation: String,
        expected: Vec<i32>,
        got: Vec<i32>,
    },

    #[error("Missing weight: {0}")]
    MissingWeight(String),

    /// Token selection failed at specific frame.
    #[error("Token selection failed at frame {frame}/{total_frames}: {reason}")]
    TokenSelectionFailed {
        frame: usize,
        total_frames: usize,
        reason: String,
    },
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

    /// Create a decode error with frame context.
    ///
    /// Use this when a decoding error occurs at a specific frame
    /// to provide actionable debugging information.
    pub fn decode_at_frame(
        message: impl Into<String>,
        frame: usize,
        total_frames: usize,
    ) -> Self {
        Self::DecodeWithContext {
            message: message.into(),
            context: DecodeContext::at_frame(frame, total_frames),
        }
    }

    /// Create a decode error with full context.
    pub fn decode_with_context(message: impl Into<String>, context: DecodeContext) -> Self {
        Self::DecodeWithContext {
            message: message.into(),
            context,
        }
    }

    /// Create a pipeline phase error.
    pub fn pipeline(phase: Phase, message: impl Into<String>) -> Self {
        Self::Pipeline {
            phase,
            message: message.into(),
        }
    }

    /// Create a token selection failure error.
    pub fn token_selection_failed(
        frame: usize,
        total_frames: usize,
        reason: impl Into<String>,
    ) -> Self {
        Self::TokenSelectionFailed {
            frame,
            total_frames,
            reason: reason.into(),
        }
    }

    /// Create a shape mismatch error with operation context.
    pub fn shape_mismatch_in_op(
        operation: impl Into<String>,
        expected: &[i32],
        got: &[i32],
    ) -> Self {
        Self::ShapeMismatchInOp {
            operation: operation.into(),
            expected: expected.to_vec(),
            got: got.to_vec(),
        }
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
