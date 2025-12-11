mod cache_streaming;
mod inference;
mod model;
mod streaming;
mod transcribe;

// Re-export core types
pub use rosellas_core::{
    ChunkingConfig, ConformerConfig, DecodeContext, DecoderConfig, Error, JointConfig,
    ModelConfig, ModelKind, Phase, PreprocessConfig, Result, RuntimeConfig, SentenceSettings,
    WeightMap,
};

// Re-export audio types
pub use rosellas_audio::{load_audio, LogMelConfig, LogMelExtractor};

// Re-export VAD types (when feature enabled)
#[cfg(feature = "vad")]
pub use rosellas_audio::{VadConfig, VadEvent, VadProcessor, VadState};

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

// Streaming session API
pub use streaming::{SessionConfig, SessionUpdate, StreamingSession};

// Cache-aware streaming API
pub use cache_streaming::{
    CacheStreamingConfig, CacheStreamingSession, CacheStreamingUpdate,
    // Encoder-level cache streaming (NeMo-style)
    EncoderCacheConfig, EncoderCacheStreamingSession,
    // Sliding window batch streaming (processes windows like batch mode)
    SlidingWindowConfig, SlidingWindowSession,
    // Verified streaming (greedy + stable with timestamp-based frontier)
    VerifiedStreamingConfig, VerifiedStreamingSession, VerifiedStreamingUpdate,
    TimestampedToken, TokenSource, TokenRevision, SessionStats,
};

// Main API
pub use model::{Parakeet, ParakeetBuilder};
pub use transcribe::{TranscribeOptions, Transcription};

/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
