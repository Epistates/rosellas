//! Beam search decoding for transducer models (RNN-T, TDT).
//!
//! This module implements state-of-the-art beam search algorithms inspired by:
//! - ALSD++ (Alignment-Length Synchronous Decoding) from Interspeech 2025
//! - Batched hypothesis processing for GPU efficiency
//! - Incremental hashing for O(1) prefix comparison
//!
//! # Architecture
//!
//! The beam search implementation uses several key optimizations:
//!
//! 1. **Tree-based hypothesis storage**: Backlinks avoid duplicate prefix storage
//! 2. **Incremental hashing**: Fast prefix comparison via `H_{t+1} = (H_t × P + T) mod M`
//! 3. **Parallel pruning**: Rayon-based parallel sorting and merging
//! 4. **State caching**: Shared LSTM states for common prefixes via Arc
//!
//! # Example
//!
//! ```ignore
//! use rosellas_decode::beam::{TdtBeamDecoder, BeamSearchConfig};
//!
//! let config = BeamSearchConfig::default();
//! let mut decoder = TdtBeamDecoder::new(&decoder_config, &joint_config, dtype)?;
//! let result = decoder.decode(&encoder_output, &config)?;
//! ```

mod config;
mod hypothesis;
mod lm;
mod rnnt;
mod tdt;

pub use config::BeamSearchConfig;
pub use hypothesis::{Hypothesis, HypothesisPool};
pub use lm::{LanguageModel, NoLm};
pub use rnnt::RnntBeamDecoder;
pub use tdt::TdtBeamDecoder;
