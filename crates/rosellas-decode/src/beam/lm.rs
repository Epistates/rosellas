//! Language model interface for shallow fusion in beam search.
//!
//! This module provides a trait for pluggable language models that can be
//! used during beam search decoding to improve transcription accuracy.
//!
//! # Supported LM Types
//!
//! - N-gram models (KenLM, etc.)
//! - Neural language models (future)
//! - Custom scoring functions
//!
//! # Example
//!
//! ```ignore
//! use rosellas_decode::beam::{LanguageModel, BeamSearchConfig};
//!
//! struct MyNgramLm { /* ... */ }
//!
//! impl LanguageModel for MyNgramLm {
//!     fn score(&self, tokens: &[i32]) -> f32 {
//!         // Return log probability of sequence
//!     }
//!     fn score_next(&self, history: &[i32], next_token: i32) -> f32 {
//!         // Return log P(next_token | history)
//!     }
//! }
//! ```

/// Trait for language models used in shallow fusion.
///
/// Language models provide sequence-level scoring to guide beam search
/// toward more linguistically plausible transcriptions.
pub trait LanguageModel: Send + Sync {
    /// Score an entire token sequence.
    ///
    /// Returns the log probability of the sequence under the LM.
    /// Used for final hypothesis ranking.
    fn score(&self, tokens: &[i32]) -> f32;

    /// Score a single token given history.
    ///
    /// Returns log P(next_token | history).
    /// Used during hypothesis expansion for incremental scoring.
    fn score_next(&self, history: &[i32], next_token: i32) -> f32;

    /// Get vocabulary size (for normalization if needed).
    fn vocab_size(&self) -> usize;

    /// Check if the LM has a valid state.
    fn is_ready(&self) -> bool {
        true
    }

    /// Optional: Get the LM's start-of-sequence token.
    fn bos_token(&self) -> Option<i32> {
        None
    }

    /// Optional: Get the LM's end-of-sequence token.
    fn eos_token(&self) -> Option<i32> {
        None
    }
}

/// No-op language model (returns 0 for all scores).
///
/// Used as default when no LM is provided.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoLm;

impl LanguageModel for NoLm {
    fn score(&self, _tokens: &[i32]) -> f32 {
        0.0
    }

    fn score_next(&self, _history: &[i32], _next_token: i32) -> f32 {
        0.0
    }

    fn vocab_size(&self) -> usize {
        0
    }

    fn is_ready(&self) -> bool {
        true
    }
}

/// Compute fused score using the improved blank scoring from ALSD++ paper.
///
/// For non-blank tokens:
///   ln p_tot[k] = ln p[k] + λ ln((1 - p[∅]) * p_LM[k])
///
/// For blank:
///   ln p_tot[∅] = (1 + λ) ln p[∅]
///
/// This approach prevents deletion rate increases at higher LM weights
/// by appropriately penalizing blank predictions.
#[inline]
pub fn fused_score_improved(
    asr_log_prob: f32,
    blank_prob: f32,
    lm_log_prob: f32,
    lm_weight: f32,
    is_blank: bool,
) -> f32 {
    if is_blank {
        // Blank: (1 + λ) * ln(p_blank)
        (1.0 + lm_weight) * blank_prob.ln()
    } else {
        // Token: ln(p_token) + λ * ln((1 - p_blank) * p_LM)
        let adjusted_lm = ((1.0 - blank_prob) * lm_log_prob.exp()).ln();
        asr_log_prob + lm_weight * adjusted_lm
    }
}

/// Compute standard fused score (simpler, but can increase deletion rate).
///
/// For non-blank tokens:
///   ln p_tot[k] = ln p[k] + λ * ln p_LM[k]
///
/// For blank:
///   ln p_tot[∅] = ln p[∅]  (no LM contribution)
#[inline]
pub fn fused_score_standard(
    asr_log_prob: f32,
    lm_log_prob: f32,
    lm_weight: f32,
    is_blank: bool,
) -> f32 {
    if is_blank {
        asr_log_prob
    } else {
        asr_log_prob + lm_weight * lm_log_prob
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_no_lm() {
        let lm = NoLm;
        assert_eq!(lm.score(&[1, 2, 3]), 0.0);
        assert_eq!(lm.score_next(&[1, 2], 3), 0.0);
        assert!(lm.is_ready());
    }

    #[test]
    fn test_fused_score_improved_blank() {
        let blank_prob = 0.5_f32;
        let lm_weight = 0.4;

        let score = fused_score_improved(0.0, blank_prob, 0.0, lm_weight, true);

        // Expected: (1 + 0.4) * ln(0.5) = 1.4 * -0.693 ≈ -0.97
        let expected = 1.4 * blank_prob.ln();
        assert!((score - expected).abs() < 1e-4);
    }

    #[test]
    fn test_fused_score_improved_token() {
        let asr_log_prob = -2.0_f32;
        let blank_prob = 0.3;
        let lm_log_prob = -1.5;
        let lm_weight = 0.5;

        let score = fused_score_improved(asr_log_prob, blank_prob, lm_log_prob, lm_weight, false);

        // Expected: -2.0 + 0.5 * ln((1-0.3) * exp(-1.5))
        let adjusted_lm = ((1.0 - blank_prob) * lm_log_prob.exp()).ln();
        let expected = asr_log_prob + lm_weight * adjusted_lm;
        assert!((score - expected).abs() < 1e-6);
    }

    #[test]
    fn test_fused_score_standard() {
        // Blank should not get LM contribution
        let blank_score = fused_score_standard(-1.0, -0.5, 0.4, true);
        assert!((blank_score - (-1.0)).abs() < 1e-6);

        // Token should get LM contribution
        let token_score = fused_score_standard(-2.0, -1.0, 0.5, false);
        // -2.0 + 0.5 * -1.0 = -2.5
        assert!((token_score - (-2.5)).abs() < 1e-6);
    }
}
