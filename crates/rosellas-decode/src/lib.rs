pub mod beam;
mod confidence;
mod greedy;
mod joint;
mod prediction;
mod token;

pub use beam::{
    BeamSearchConfig, Hypothesis, HypothesisPool, LanguageModel, NoLm, RnntBeamDecoder,
    TdtBeamDecoder,
};
pub use confidence::compute_confidence;
pub use greedy::{CtcDecoder, RnntDecoder, TdtDecoder};
pub use joint::JointNetwork;
pub use prediction::{CacheStats, LstmState, LstmStreamCache, PredictionNetwork};
pub use token::{DecodedToken, DecodingResult};

/// Re-export for streaming
pub type DecoderState = (mlx_rs::Array, mlx_rs::Array);

use mlx_rs::Array;
use rosellas_core::Result;

/// Common decoder trait
pub trait Decoder {
    fn decode(&self, encoder_output: &Array) -> Result<DecodingResult>;
}

/// Blank token ID (typically 0 or vocab_size)
pub const BLANK_ID: i32 = 0;
