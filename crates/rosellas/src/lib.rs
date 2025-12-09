mod inference;
mod model;
mod transcribe;

// Re-export core types
pub use rosellas_core::{
    ChunkingConfig, ConformerConfig, DecodeContext, DecoderConfig, Error, JointConfig,
    ModelConfig, ModelKind, Phase, PreprocessConfig, Result, RuntimeConfig, SentenceSettings,
    WeightMap,
};

// Re-export audio types
pub use rosellas_audio::{load_audio, LogMelConfig, LogMelExtractor};

// Re-export alignment types
pub use rosellas_align::{
    AlignedResult, AlignedSentence, AlignedToken, DeltaTracker, Format, Formatter, SentenceConfig,
    StreamingEvent, StreamingTranscriptBuilder,
};

// Re-export streaming types
pub use rosellas_stream::{StreamingConfig, StreamingContext, StreamingResult};

// Re-export inference pipeline types
pub use inference::{
    Decoder, DecodeResult, EncodeResult, Encoder, InferencePipeline, OutputResult,
    PhaseContext, PipelineMetrics, PrepareResult,
};

// Main API
pub use model::{Parakeet, ParakeetBuilder};
pub use transcribe::{TranscribeOptions, Transcription};

/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
