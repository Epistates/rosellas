mod model;
mod transcribe;

// Re-export core types
pub use rosellas_core::{
    ConformerConfig, DecoderConfig, Error, JointConfig, ModelConfig, ModelKind,
    PreprocessConfig, Result, WeightMap,
};

// Re-export audio types
pub use rosellas_audio::{load_audio, LogMelConfig, LogMelExtractor};

// Re-export alignment types
pub use rosellas_align::{
    AlignedResult, AlignedSentence, AlignedToken, Format, Formatter, SentenceConfig,
};

// Re-export streaming types
pub use rosellas_stream::{StreamingConfig, StreamingContext, StreamingResult};

// Main API
pub use model::{Parakeet, ParakeetBuilder};
pub use transcribe::{TranscribeOptions, Transcription};

/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
