//! Configuration for beam search decoding.

/// Configuration for beam search decoding.
///
/// Provides control over beam width, pruning thresholds, and optimization strategies.
///
/// # Example
///
/// ```
/// use rosellas_decode::beam::BeamSearchConfig;
///
/// // Default configuration (beam_width=4)
/// let config = BeamSearchConfig::default();
///
/// // Custom configuration
/// let config = BeamSearchConfig::new(8)
///     .with_length_norm(0.6)
///     .with_score_threshold(-15.0);
/// ```
#[derive(Debug, Clone)]
pub struct BeamSearchConfig {
    /// Number of hypotheses to keep at each step.
    /// Higher values improve accuracy but increase computation.
    /// Typical values: 4-8 for real-time, 16-32 for batch processing.
    pub beam_width: usize,

    /// Maximum symbol emissions per encoder frame.
    /// Prevents infinite loops in the inner decoding loop.
    /// Default: 10 (sufficient for most audio).
    pub max_symbols_per_step: usize,

    /// Length normalization exponent (GNMT-style).
    /// Final score = log_prob / length^alpha
    /// - 0.0: No normalization (favors shorter sequences)
    /// - 0.6-0.7: Balanced (recommended)
    /// - 1.0: Full normalization (favors longer sequences)
    pub length_norm_alpha: f32,

    /// Pruning threshold in log-space.
    /// Hypotheses with score < best_score + threshold are pruned.
    /// More negative = more aggressive pruning.
    /// Default: -10.0
    pub score_threshold: f32,

    /// Enable prefix merging for hypotheses with identical transcripts.
    /// Reduces redundant computation by keeping only the highest-scoring
    /// hypothesis for each unique prefix.
    /// Default: true
    pub enable_prefix_merge: bool,

    /// Language model weight for shallow fusion.
    /// Score = ASR_score + lambda * LM_score
    /// Typical values: 0.3-0.5
    /// Default: 0.0 (no LM)
    pub lm_weight: f32,

    /// Use the improved blank scoring from ALSD++ paper.
    /// For blanks: (1 + lambda) * ln(p_blank)
    /// For tokens: ln(p_token) + lambda * ln((1 - p_blank) * p_lm)
    /// Default: true
    pub use_improved_blank_scoring: bool,

    /// Number of parallel workers for hypothesis expansion.
    /// None = use all available cores via rayon.
    pub parallel_workers: Option<usize>,
}

impl Default for BeamSearchConfig {
    fn default() -> Self {
        Self {
            beam_width: 4,
            max_symbols_per_step: 10,
            length_norm_alpha: 0.6,
            score_threshold: -10.0,
            enable_prefix_merge: true,
            lm_weight: 0.0,
            use_improved_blank_scoring: true,
            parallel_workers: None,
        }
    }
}

impl BeamSearchConfig {
    /// Create a new configuration with specified beam width.
    pub fn new(beam_width: usize) -> Self {
        Self {
            beam_width,
            ..Default::default()
        }
    }

    /// Set length normalization alpha.
    pub fn with_length_norm(mut self, alpha: f32) -> Self {
        self.length_norm_alpha = alpha;
        self
    }

    /// Set score pruning threshold.
    pub fn with_score_threshold(mut self, threshold: f32) -> Self {
        self.score_threshold = threshold;
        self
    }

    /// Set language model weight for shallow fusion.
    pub fn with_lm_weight(mut self, weight: f32) -> Self {
        self.lm_weight = weight;
        self
    }

    /// Enable or disable prefix merging.
    pub fn with_prefix_merge(mut self, enable: bool) -> Self {
        self.enable_prefix_merge = enable;
        self
    }

    /// Set maximum symbols per step.
    pub fn with_max_symbols(mut self, max: usize) -> Self {
        self.max_symbols_per_step = max;
        self
    }

    /// Create a fast configuration (smaller beam, aggressive pruning).
    pub fn fast() -> Self {
        Self {
            beam_width: 2,
            max_symbols_per_step: 5,
            length_norm_alpha: 0.0,
            score_threshold: -5.0,
            enable_prefix_merge: true,
            lm_weight: 0.0,
            use_improved_blank_scoring: true,
            parallel_workers: None,
        }
    }

    /// Create an accurate configuration (larger beam, less pruning).
    pub fn accurate() -> Self {
        Self {
            beam_width: 8,
            max_symbols_per_step: 15,
            length_norm_alpha: 0.7,
            score_threshold: -15.0,
            enable_prefix_merge: true,
            lm_weight: 0.0,
            use_improved_blank_scoring: true,
            parallel_workers: None,
        }
    }

    /// Check if LM fusion is enabled.
    #[inline]
    pub fn has_lm(&self) -> bool {
        self.lm_weight > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = BeamSearchConfig::default();
        assert_eq!(config.beam_width, 4);
        assert_eq!(config.max_symbols_per_step, 10);
        assert!((config.length_norm_alpha - 0.6).abs() < 1e-6);
        assert!(!config.has_lm());
    }

    #[test]
    fn test_builder_pattern() {
        let config = BeamSearchConfig::new(8)
            .with_length_norm(0.7)
            .with_lm_weight(0.4)
            .with_score_threshold(-12.0);

        assert_eq!(config.beam_width, 8);
        assert!((config.length_norm_alpha - 0.7).abs() < 1e-6);
        assert!((config.lm_weight - 0.4).abs() < 1e-6);
        assert!(config.has_lm());
    }

    #[test]
    fn test_presets() {
        let fast = BeamSearchConfig::fast();
        assert_eq!(fast.beam_width, 2);

        let accurate = BeamSearchConfig::accurate();
        assert_eq!(accurate.beam_width, 8);
    }
}
