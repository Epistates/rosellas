//! Hypothesis management for beam search decoding.
//!
//! Implements efficient hypothesis storage with:
//! - Incremental hashing for O(1) prefix comparison
//! - State sharing via Arc for common prefixes
//! - Parallel pruning and merging via rayon

use std::cmp::Ordering;
use std::sync::Arc;

use ahash::AHashMap;
use mlx_rs::Array;
use smallvec::SmallVec;

use super::BeamSearchConfig;
use crate::{DecodedToken, DecodingResult};

/// Hash constants for incremental prefix hashing.
/// Using formula: H_{t+1} = (H_t × P + T_{t+1}) mod M
const HASH_P: u64 = 31;
const HASH_M: u64 = 1_000_000_007;

/// Compute updated hash after appending a token.
#[inline]
pub fn update_hash(current: u64, token: i32) -> u64 {
    (current.wrapping_mul(HASH_P).wrapping_add(token as u64)) % HASH_M
}

/// LSTM state that can be shared between hypotheses with the same prefix.
pub type SharedState = Arc<(Array, Array)>;

/// A single hypothesis in the beam.
///
/// Uses several optimizations:
/// - `SmallVec` for stack-allocated tokens (common case < 64 tokens)
/// - Incremental hash for O(1) prefix comparison
/// - `Arc` for shared LSTM states
#[derive(Clone)]
pub struct Hypothesis {
    /// Token sequence (stack-allocated for common case).
    pub tokens: SmallVec<[i32; 64]>,

    /// Emission frames for each token.
    pub token_frames: SmallVec<[i32; 64]>,

    /// Cumulative log probability (ASR score).
    pub log_prob: f32,

    /// Language model score (accumulated).
    pub lm_score: f32,

    /// LSTM state (h, c) - shared via Arc when prefixes match.
    pub state: Option<SharedState>,

    /// Current frame position in encoder output.
    /// For TDT, this advances based on duration predictions.
    pub frame: i32,

    /// Incremental hash of token sequence for fast comparison.
    prefix_hash: u64,

    /// Number of blank emissions (for statistics).
    pub blank_count: i32,
}

impl Hypothesis {
    /// Create initial empty hypothesis.
    pub fn initial() -> Self {
        Self {
            tokens: SmallVec::new(),
            token_frames: SmallVec::new(),
            log_prob: 0.0,
            lm_score: 0.0,
            state: None,
            frame: 0,
            prefix_hash: 0,
            blank_count: 0,
        }
    }

    /// Create a new hypothesis by extending with a token.
    pub fn extend(&self, token: i32, log_prob: f32, state: Option<SharedState>) -> Self {
        let mut tokens = self.tokens.clone();
        tokens.push(token);

        let mut token_frames = self.token_frames.clone();
        token_frames.push(self.frame);

        Self {
            tokens,
            token_frames,
            log_prob: self.log_prob + log_prob,
            lm_score: self.lm_score,
            state,
            frame: self.frame,
            prefix_hash: update_hash(self.prefix_hash, token),
            blank_count: self.blank_count,
        }
    }

    /// Create a new hypothesis by emitting blank (advances frame).
    pub fn emit_blank(&self, log_prob: f32, frame_advance: i32) -> Self {
        Self {
            tokens: self.tokens.clone(),
            token_frames: self.token_frames.clone(),
            log_prob: self.log_prob + log_prob,
            lm_score: self.lm_score,
            state: self.state.clone(),
            frame: self.frame + frame_advance,
            prefix_hash: self.prefix_hash,
            blank_count: self.blank_count + 1,
        }
    }

    /// Create a new hypothesis with updated LM score.
    pub fn with_lm_score(&self, lm_score: f32) -> Self {
        let mut hyp = self.clone();
        hyp.lm_score = lm_score;
        hyp
    }

    /// Get the combined score (ASR + LM).
    #[inline]
    pub fn combined_score(&self, lm_weight: f32) -> f32 {
        self.log_prob + lm_weight * self.lm_score
    }

    /// Get length-normalized score.
    #[inline]
    pub fn normalized_score(&self, lm_weight: f32, length_alpha: f32) -> f32 {
        let raw = self.combined_score(lm_weight);
        if length_alpha > 0.0 && !self.tokens.is_empty() {
            raw / (self.tokens.len() as f32).powf(length_alpha)
        } else {
            raw
        }
    }

    /// Check if two hypotheses have the same prefix (for merging).
    /// Uses hash + length + last token for collision safety.
    #[inline]
    pub fn same_prefix(&self, other: &Self) -> bool {
        self.prefix_hash == other.prefix_hash
            && self.tokens.len() == other.tokens.len()
            && self.tokens.last() == other.tokens.last()
    }

    /// Get prefix hash.
    #[inline]
    pub fn hash(&self) -> u64 {
        self.prefix_hash
    }

    /// Get token count.
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Check if hypothesis has no tokens.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Convert to DecodingResult.
    pub fn to_result(&self, encoder_length: i32) -> DecodingResult {
        let tokens = self
            .tokens
            .iter()
            .zip(self.token_frames.iter())
            .map(|(&id, &frame)| {
                DecodedToken::new(
                    id, frame, 1.0, // Confidence placeholder
                )
            })
            .collect();

        DecodingResult::new(tokens, encoder_length)
    }
}

impl std::fmt::Debug for Hypothesis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hypothesis")
            .field("tokens", &self.tokens.len())
            .field("log_prob", &self.log_prob)
            .field("frame", &self.frame)
            .field("hash", &self.prefix_hash)
            .finish()
    }
}

/// Pool of hypotheses with efficient parallel operations.
///
/// Provides:
/// - Parallel pruning via rayon
/// - Prefix-based merging with hash map
/// - State caching for common prefixes
pub struct HypothesisPool {
    /// Active hypotheses.
    pub active: Vec<Hypothesis>,

    /// State cache: prefix_hash -> shared state.
    state_cache: AHashMap<u64, SharedState>,

    /// Configuration reference for scoring.
    lm_weight: f32,
    length_alpha: f32,
}

impl HypothesisPool {
    /// Create a new pool with capacity hint.
    pub fn new(capacity: usize) -> Self {
        Self {
            active: Vec::with_capacity(capacity),
            state_cache: AHashMap::with_capacity(capacity),
            lm_weight: 0.0,
            length_alpha: 0.6,
        }
    }

    /// Create a pool from configuration.
    pub fn from_config(config: &BeamSearchConfig) -> Self {
        Self {
            active: Vec::with_capacity(config.beam_width * 2),
            state_cache: AHashMap::with_capacity(config.beam_width * 4),
            lm_weight: config.lm_weight,
            length_alpha: config.length_norm_alpha,
        }
    }

    /// Push a hypothesis to the pool.
    pub fn push(&mut self, hyp: Hypothesis) {
        self.active.push(hyp);
    }

    /// Push multiple hypotheses.
    pub fn extend(&mut self, hyps: impl IntoIterator<Item = Hypothesis>) {
        self.active.extend(hyps);
    }

    /// Get the minimum frame position among active hypotheses.
    pub fn min_frame(&self) -> i32 {
        self.active
            .iter()
            .map(|h| h.frame)
            .min()
            .unwrap_or(i32::MAX)
    }

    /// Get the best hypothesis by normalized score.
    pub fn best(&self) -> Option<&Hypothesis> {
        self.active.iter().max_by(|a, b| {
            a.normalized_score(self.lm_weight, self.length_alpha)
                .partial_cmp(&b.normalized_score(self.lm_weight, self.length_alpha))
                .unwrap_or(Ordering::Equal)
        })
    }

    /// Check if pool is empty.
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Get number of active hypotheses.
    pub fn len(&self) -> usize {
        self.active.len()
    }

    /// Prune to top-k hypotheses by normalized score.
    /// Uses unstable sort for efficiency.
    ///
    /// Note: For typical beam sizes (4-16), sequential sorting is as fast or faster
    /// than parallel sorting due to thread overhead. Parallel sorting would require
    /// `Array: Send`, which isn't currently supported by mlx-rs.
    pub fn prune(&mut self, k: usize) {
        if self.active.len() <= k {
            return;
        }

        let lm_weight = self.lm_weight;
        let length_alpha = self.length_alpha;

        // Sort by descending score
        self.active.sort_unstable_by(|a, b| {
            b.normalized_score(lm_weight, length_alpha)
                .partial_cmp(&a.normalized_score(lm_weight, length_alpha))
                .unwrap_or(Ordering::Equal)
        });

        self.active.truncate(k);
    }

    /// Prune hypotheses below score threshold.
    pub fn prune_by_threshold(&mut self, threshold: f32) {
        if let Some(best) = self.best() {
            let best_score = best.normalized_score(self.lm_weight, self.length_alpha);
            let lm_weight = self.lm_weight;
            let length_alpha = self.length_alpha;

            self.active
                .retain(|h| h.normalized_score(lm_weight, length_alpha) >= best_score + threshold);
        }
    }

    /// Merge hypotheses with identical prefixes, keeping highest score.
    /// Uses hash-based grouping for O(n) complexity.
    pub fn merge_prefixes(&mut self) {
        if self.active.len() <= 1 {
            return;
        }

        let lm_weight = self.lm_weight;
        let length_alpha = self.length_alpha;

        // Group by (hash, length, last_token) tuple for collision safety
        let mut best: AHashMap<(u64, usize, Option<i32>), usize> =
            AHashMap::with_capacity(self.active.len());

        for (i, hyp) in self.active.iter().enumerate() {
            let key = (
                hyp.prefix_hash,
                hyp.tokens.len(),
                hyp.tokens.last().copied(),
            );

            best.entry(key)
                .and_modify(|existing_idx| {
                    let existing_score =
                        self.active[*existing_idx].normalized_score(lm_weight, length_alpha);
                    let new_score = hyp.normalized_score(lm_weight, length_alpha);
                    if new_score > existing_score {
                        *existing_idx = i;
                    }
                })
                .or_insert(i);
        }

        // Collect unique hypotheses
        let indices: Vec<_> = best.into_values().collect();
        let mut new_active = Vec::with_capacity(indices.len());

        for i in indices {
            new_active.push(std::mem::replace(
                &mut self.active[i],
                Hypothesis::initial(),
            ));
        }

        self.active = new_active;
    }

    /// Cache a state for potential reuse.
    pub fn cache_state(&mut self, hash: u64, state: (Array, Array)) -> SharedState {
        let shared = Arc::new(state);
        self.state_cache.insert(hash, shared.clone());
        shared
    }

    /// Get cached state if available.
    pub fn get_cached_state(&self, hash: u64) -> Option<SharedState> {
        self.state_cache.get(&hash).cloned()
    }

    /// Clear state cache (call periodically to free memory).
    pub fn clear_cache(&mut self) {
        self.state_cache.clear();
    }

    /// Get hypotheses at a specific frame.
    pub fn at_frame(&self, frame: i32) -> Vec<&Hypothesis> {
        self.active.iter().filter(|h| h.frame == frame).collect()
    }

    /// Partition hypotheses by frame position.
    pub fn partition_by_frame(&mut self, frame: i32) -> (Vec<Hypothesis>, Vec<Hypothesis>) {
        let (at_frame, advanced): (Vec<_>, Vec<_>) =
            self.active.drain(..).partition(|h| h.frame == frame);
        (at_frame, advanced)
    }
}

impl Default for HypothesisPool {
    fn default() -> Self {
        Self::new(8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hypothesis_initial() {
        let hyp = Hypothesis::initial();
        assert!(hyp.is_empty());
        assert_eq!(hyp.frame, 0);
        assert_eq!(hyp.log_prob, 0.0);
        assert_eq!(hyp.hash(), 0);
    }

    #[test]
    fn test_hypothesis_extend() {
        let hyp = Hypothesis::initial();
        let hyp2 = hyp.extend(42, -1.5, None);

        assert_eq!(hyp2.len(), 1);
        assert_eq!(hyp2.tokens[0], 42);
        assert!((hyp2.log_prob - (-1.5)).abs() < 1e-6);
        assert_ne!(hyp2.hash(), hyp.hash());
    }

    #[test]
    fn test_hypothesis_blank() {
        let hyp = Hypothesis::initial();
        let hyp2 = hyp.emit_blank(-0.5, 2);

        assert!(hyp2.is_empty()); // No new token
        assert_eq!(hyp2.frame, 2); // Frame advanced
        assert_eq!(hyp2.blank_count, 1);
        assert_eq!(hyp2.hash(), hyp.hash()); // Hash unchanged
    }

    #[test]
    fn test_incremental_hash() {
        let h0 = 0u64;
        let h1 = update_hash(h0, 10);
        let h2 = update_hash(h1, 20);

        // Hash changes with each token
        assert_ne!(h0, h1);
        assert_ne!(h1, h2);

        // Same sequence gives same hash
        let h1_alt = update_hash(0, 10);
        let h2_alt = update_hash(h1_alt, 20);
        assert_eq!(h2, h2_alt);

        // Different sequences give different hashes
        let h2_diff = update_hash(update_hash(0, 20), 10);
        assert_ne!(h2, h2_diff);
    }

    #[test]
    fn test_same_prefix() {
        let hyp1 = Hypothesis::initial()
            .extend(10, -1.0, None)
            .extend(20, -1.0, None);
        let hyp2 = Hypothesis::initial()
            .extend(10, -2.0, None)
            .extend(20, -2.0, None);
        let hyp3 = Hypothesis::initial()
            .extend(10, -1.0, None)
            .extend(30, -1.0, None);

        assert!(hyp1.same_prefix(&hyp2)); // Same tokens, different scores
        assert!(!hyp1.same_prefix(&hyp3)); // Different tokens
    }

    #[test]
    fn test_pool_prune() {
        let mut pool = HypothesisPool::new(4);

        // Add hypotheses with different scores
        for i in 0..10 {
            let mut hyp = Hypothesis::initial();
            hyp.log_prob = -(i as f32);
            pool.push(hyp);
        }

        pool.prune(4);

        assert_eq!(pool.len(), 4);
        // Best 4 should have scores 0, -1, -2, -3
        assert!(pool.active.iter().all(|h| h.log_prob >= -3.0));
    }

    #[test]
    fn test_pool_merge() {
        let mut pool = HypothesisPool::new(4);

        // Add duplicate prefixes with different scores
        let hyp1 = Hypothesis::initial().extend(10, -1.0, None);
        let hyp2 = Hypothesis::initial().extend(10, -0.5, None); // Better score

        pool.push(hyp1);
        pool.push(hyp2);

        assert_eq!(pool.len(), 2);
        pool.merge_prefixes();
        assert_eq!(pool.len(), 1);

        // Should keep the better one
        assert!((pool.active[0].log_prob - (-0.5)).abs() < 1e-6);
    }

    #[test]
    fn test_normalized_score() {
        let mut hyp = Hypothesis::initial();
        hyp.log_prob = -10.0;
        hyp.tokens.extend([1, 2, 3, 4, 5]); // 5 tokens

        // No normalization
        assert!((hyp.normalized_score(0.0, 0.0) - (-10.0)).abs() < 1e-6);

        // With alpha=1.0: -10 / 5 = -2
        assert!((hyp.normalized_score(0.0, 1.0) - (-2.0)).abs() < 1e-6);

        // With alpha=0.5: -10 / sqrt(5) ≈ -4.47
        let expected = -10.0 / 5.0_f32.sqrt();
        assert!((hyp.normalized_score(0.0, 0.5) - expected).abs() < 1e-4);
    }
}
