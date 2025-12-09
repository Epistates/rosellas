use mlx_rs::{Array, Dtype};
use parking_lot::Mutex;
use rosellas_align::AlignedToken;
use rosellas_core::Result;

use crate::cache::LayerCache;

/// Configuration for streaming inference
#[derive(Debug, Clone)]
pub struct StreamingConfig {
    /// Left context size in encoder frames
    pub left_context: i32,
    /// Right context size in encoder frames (lookahead)
    pub right_context: i32,
    /// Number of layers with exact cache equivalence
    pub depth: i32,
    /// Use local attention for streaming
    pub use_local_attention: bool,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            left_context: 256,
            right_context: 256,
            depth: 1,
            use_local_attention: true,
        }
    }
}

impl StreamingConfig {
    pub fn context_size(&self) -> (i32, i32) {
        (self.left_context, self.right_context)
    }
}

/// Result from streaming transcription with finalized/draft separation
#[derive(Debug, Clone)]
pub struct StreamingResult {
    /// Finalized tokens (won't change)
    pub finalized: Vec<AlignedToken>,
    /// Draft tokens (may change with more context)
    pub draft: Vec<AlignedToken>,
}

impl StreamingResult {
    pub fn new(finalized: Vec<AlignedToken>, draft: Vec<AlignedToken>) -> Self {
        Self { finalized, draft }
    }

    pub fn empty() -> Self {
        Self {
            finalized: vec![],
            draft: vec![],
        }
    }

    pub fn all_tokens(&self) -> Vec<&AlignedToken> {
        self.finalized.iter().chain(self.draft.iter()).collect()
    }

    pub fn text(&self) -> String {
        self.all_tokens()
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join("")
    }
}

/// Streaming transcription context
pub struct StreamingContext {
    config: StreamingConfig,
    layer_caches: Vec<LayerCache>,
    #[allow(dead_code)]
    dtype: Dtype,

    // Accumulated state
    finalized_tokens: Mutex<Vec<AlignedToken>>,
    draft_tokens: Mutex<Vec<AlignedToken>>,
    total_frames_processed: Mutex<i32>,
}

impl StreamingContext {
    pub fn new(
        config: StreamingConfig,
        num_layers: i32,
        num_heads: i32,
        head_dim: i32,
        dtype: Dtype,
    ) -> Self {
        let cache_capacity = (config.left_context + config.right_context) as usize;

        let layer_caches = (0..num_layers)
            .map(|_| LayerCache::new(cache_capacity, 64, num_heads, head_dim, dtype))
            .collect();

        Self {
            config,
            layer_caches,
            dtype,
            finalized_tokens: Mutex::new(vec![]),
            draft_tokens: Mutex::new(vec![]),
            total_frames_processed: Mutex::new(0),
        }
    }

    /// Add new audio chunk and get updated transcription
    pub fn add_chunk(&self, _mel_chunk: &Array) -> Result<StreamingResult> {
        // In full implementation:
        // 1. Run encoder with cached context
        // 2. Run decoder on new frames
        // 3. Separate finalized vs draft tokens based on context boundary
        // 4. Update caches

        let finalized = self.finalized_tokens.lock().clone();
        let draft = self.draft_tokens.lock().clone();

        Ok(StreamingResult::new(finalized, draft))
    }

    /// Finalize all remaining draft tokens
    pub fn finalize(&self) -> Result<StreamingResult> {
        let mut finalized = self.finalized_tokens.lock();
        let mut draft = self.draft_tokens.lock();

        // Move all draft to finalized
        finalized.extend(draft.drain(..));

        Ok(StreamingResult::new(finalized.clone(), vec![]))
    }

    /// Reset streaming state
    pub fn reset(&self) {
        for _cache in &self.layer_caches {
            // Note: Can't mutate through &self, would need RefCell or similar
        }
        self.finalized_tokens.lock().clear();
        self.draft_tokens.lock().clear();
        *self.total_frames_processed.lock() = 0;
    }

    pub fn config(&self) -> &StreamingConfig {
        &self.config
    }

    pub fn total_frames(&self) -> i32 {
        *self.total_frames_processed.lock()
    }
}
