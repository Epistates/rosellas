//! TDT (Token-and-Duration Transducer) beam search decoder.
//!
//! Implements ALSD++ style beam search with:
//! - Frame-synchronous decoding with bounded symbol expansions
//! - Duration-aware frame advancement
//! - Parallel hypothesis expansion via rayon
//! - Incremental hash-based prefix merging
//!
//! TDT models predict both tokens and durations, allowing efficient
//! frame skipping during decoding (1.28x faster than RNN-T).

use mlx_rs::{Array, Dtype, nn, ops, ops::indexing::IndexOp};
use rosellas_core::{DecoderConfig, JointConfig, ModelDefaults, Result, WeightMap};

use super::config::BeamSearchConfig;
use super::hypothesis::{Hypothesis, HypothesisPool, SharedState};
use super::lm::{LanguageModel, NoLm, fused_score_improved, fused_score_standard};
use crate::{DecodingResult, JointNetwork, PredictionNetwork};

/// TDT beam search decoder.
///
/// Uses ALSD++ (Alignment-Length Synchronous Decoding) algorithm:
/// 1. Process encoder frames sequentially
/// 2. For each frame, expand hypotheses up to max_symbols_per_step
/// 3. Prune and merge after each expansion round
/// 4. Advance frame based on duration predictions
///
/// # Example
///
/// ```ignore
/// let config = BeamSearchConfig::default();
/// let mut decoder = TdtBeamDecoder::new(&dec_cfg, &joint_cfg, &defaults, dtype)?;
/// decoder.load_weights(&weights, "decoder")?;
///
/// let result = decoder.decode(&encoder_output, &config)?;
/// ```
pub struct TdtBeamDecoder {
    prediction: PredictionNetwork,
    joint: JointNetwork,
    vocab_size: i32,
    blank_id: i32,
    durations: Vec<i32>,
    #[allow(dead_code)]
    dtype: Dtype,
}

impl TdtBeamDecoder {
    /// Create a new TDT beam decoder.
    pub fn new(
        decoder_config: &DecoderConfig,
        joint_config: &JointConfig,
        model_defaults: &ModelDefaults,
        dtype: Dtype,
    ) -> Result<Self> {
        let prediction = PredictionNetwork::new(decoder_config, dtype)?;
        let joint = JointNetwork::new(joint_config, dtype)?;

        let durations = model_defaults
            .tdt_durations
            .clone()
            .unwrap_or_else(|| vec![0, 1, 2, 3, 4]);

        // TDT: blank is at vocab_size position
        let blank_id = decoder_config.vocab_size;

        Ok(Self {
            prediction,
            joint,
            vocab_size: decoder_config.vocab_size,
            blank_id,
            durations,
            dtype,
        })
    }

    /// Decode using beam search (ALSD++ style).
    ///
    /// This is the main entry point for beam search decoding.
    pub fn decode(
        &mut self,
        encoder_output: &Array,
        config: &BeamSearchConfig,
    ) -> Result<DecodingResult> {
        self.decode_with_lm(encoder_output, config, &NoLm)
    }

    /// Decode with optional language model for shallow fusion.
    pub fn decode_with_lm<L: LanguageModel>(
        &mut self,
        encoder_output: &Array,
        config: &BeamSearchConfig,
        lm: &L,
    ) -> Result<DecodingResult> {
        let seq_len = encoder_output.shape()[1];
        let mut pool = HypothesisPool::from_config(config);
        pool.push(Hypothesis::initial());

        // Frame-synchronous decoding
        while pool.min_frame() < seq_len {
            let current_frame = pool.min_frame();

            // Inner loop: expand hypotheses at current frame
            for _step in 0..config.max_symbols_per_step {
                // Partition: hypotheses at current frame vs. advanced
                let (at_frame, advanced) = pool.partition_by_frame(current_frame);

                if at_frame.is_empty() {
                    pool.active = advanced;
                    break;
                }

                // Get encoder output for current frame
                let enc_frame = encoder_output.index((.., current_frame..current_frame + 1, ..));

                // Expand all hypotheses at this frame
                let candidates = self.expand_hypotheses(&at_frame, &enc_frame, config, lm)?;

                // Add candidates to pool
                pool.active = candidates;
                pool.active.extend(advanced);

                // Merge same-prefix hypotheses
                if config.enable_prefix_merge {
                    pool.merge_prefixes();
                }

                // Prune by threshold and beam width
                pool.prune_by_threshold(config.score_threshold);
                pool.prune(config.beam_width);

                // If no hypotheses remain at current frame, we're done with this frame
                if pool.at_frame(current_frame).is_empty() {
                    break;
                }
            }

            // Force-advance any hypotheses still at current frame
            for hyp in pool.active.iter_mut() {
                if hyp.frame == current_frame {
                    hyp.frame = current_frame + 1;
                }
            }
        }

        // Return best hypothesis
        pool.best()
            .map(|h| h.to_result(seq_len))
            .ok_or_else(|| rosellas_core::Error::msg("Empty beam"))
    }

    /// Expand hypotheses at a single frame using batching.
    fn expand_hypotheses<L: LanguageModel>(
        &mut self,
        hypotheses: &[Hypothesis],
        enc_frame: &Array,
        config: &BeamSearchConfig,
        lm: &L,
    ) -> Result<Vec<Hypothesis>> {
        if hypotheses.is_empty() {
            return Ok(vec![]);
        }

        let num_hyps = hypotheses.len();
        let num_durations = self.durations.len();

        // 1. Prepare batch of previous tokens and states
        let mut tokens_vec = Vec::with_capacity(num_hyps);
        let mut h_vec = Vec::with_capacity(num_hyps);
        let mut c_vec = Vec::with_capacity(num_hyps);

        for hyp in hypotheses {
            let token = hyp.tokens.last().copied().unwrap_or(self.blank_id); // Use blank for initial
            tokens_vec.push(token);

            if let Some(state) = &hyp.state {
                h_vec.push(state.0.clone());
                c_vec.push(state.1.clone());
            } else {
                // Initialize with zeros if no state
                let h = Array::zeros::<f32>(&[
                    self.prediction.num_layers() as i32,
                    1,
                    self.prediction.hidden_size(),
                ])?
                .as_dtype(self.dtype)?;
                let c = Array::zeros::<f32>(&[
                    self.prediction.num_layers() as i32,
                    1,
                    self.prediction.hidden_size(),
                ])?
                .as_dtype(self.dtype)?;
                h_vec.push(h);
                c_vec.push(c);
            }
        }

        // Token IDs: [batch]
        let tokens_batch = Array::from_slice(&tokens_vec, &[num_hyps as i32]);

        // States: [num_layers, batch, hidden]
        // Note: each h/c in h_vec/c_vec is [num_layers, 1, hidden]
        let h_batch = ops::concatenate_axis(&h_vec, 1)?;
        let c_batch = ops::concatenate_axis(&c_vec, 1)?;

        // 2. Run prediction network in batch
        let (pred_out, (next_h_batch, next_c_batch)) = self
            .prediction
            .batch_forward(&tokens_batch, Some((h_batch, c_batch)))?;

        // 3. Prepare encoder output for batching: [batch, 1, hidden]
        // enc_frame is [1, 1, hidden]
        let enc_batch = ops::broadcast_to(enc_frame, &[num_hyps as i32, 1, enc_frame.shape()[2]])?;

        // 4. Run joint network
        let logits = self.joint.forward(&enc_batch, &pred_out)?;

        // 5. Compute probabilities
        let log_probs = nn::log_softmax(&logits, -1)?;
        let probs_data: Option<Vec<f32>> = if config.has_lm() {
            let probs = ops::softmax_axis(&logits, -1, Some(true))?;
            Some(probs.as_slice::<f32>().to_vec())
        } else {
            None
        };

        // 6. Extract ALL results in one go (The only extraction)
        let log_probs_data: Vec<f32> = log_probs.as_slice::<f32>().to_vec();

        // 7. Expand each hypothesis from the batch results
        let row_size = log_probs.shape()[1] as usize; // vocab_size + durations
        let mut all_candidates =
            Vec::with_capacity(num_hyps * (self.vocab_size as usize + num_durations));

        for (i, hyp) in hypotheses.iter().enumerate() {
            let row_offset = i * row_size;
            let log_probs_row = &log_probs_data[row_offset..row_offset + row_size];

            let blank_prob = probs_data
                .as_ref()
                .map(|p| p[row_offset + self.blank_id as usize])
                .unwrap_or(0.0);
            let blank_log_prob = log_probs_row[self.blank_id as usize];

            // Extract this hypothesis's new state
            let h_i = next_h_batch.index((.., i as i32..i as i32 + 1, ..));
            let c_i = next_c_batch.index((.., i as i32..i as i32 + 1, ..));
            let shared_state: SharedState = std::sync::Arc::new((h_i, c_i));

            // Expand with blank + durations
            let token_end = (self.vocab_size + 1) as usize;
            for (dur_idx, &duration) in self.durations.iter().enumerate() {
                let dur_log_prob = log_probs_row[token_end + dur_idx];
                let combined_log_prob = blank_log_prob + dur_log_prob;

                let final_log_prob = if config.has_lm() {
                    if config.use_improved_blank_scoring {
                        fused_score_improved(
                            combined_log_prob,
                            blank_prob,
                            0.0,
                            config.lm_weight,
                            true,
                        )
                    } else {
                        fused_score_standard(combined_log_prob, 0.0, config.lm_weight, true)
                    }
                } else {
                    combined_log_prob
                };

                all_candidates.push(hyp.emit_blank(final_log_prob, duration.max(1)));
            }

            // Expand with tokens
            for token in 0..self.vocab_size {
                let token_log_prob = log_probs_row[token as usize];
                if token_log_prob < config.score_threshold {
                    continue;
                }

                let lm_log_prob = if config.has_lm() {
                    let history: Vec<i32> = hyp.tokens.to_vec();
                    lm.score_next(&history, token)
                } else {
                    0.0
                };

                let final_log_prob = if config.has_lm() {
                    if config.use_improved_blank_scoring {
                        fused_score_improved(
                            token_log_prob,
                            blank_prob,
                            lm_log_prob,
                            config.lm_weight,
                            false,
                        )
                    } else {
                        fused_score_standard(token_log_prob, lm_log_prob, config.lm_weight, false)
                    }
                } else {
                    token_log_prob
                };

                let mut new_hyp = hyp.extend(token, final_log_prob, Some(shared_state.clone()));
                if config.has_lm() {
                    new_hyp = new_hyp.with_lm_score(hyp.lm_score + lm_log_prob);
                }
                all_candidates.push(new_hyp);
            }
        }

        Ok(all_candidates)
    }

    /// Get durations used by this decoder.
    pub fn durations(&self) -> &[i32] {
        &self.durations
    }

    /// Load weights from a weight map.
    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        self.prediction
            .load_weights(weights, &format!("{}.prediction", prefix))?;
        self.joint.load_weights(weights, "joint")?;
        Ok(())
    }
}

/// Builder for TdtBeamDecoder with fluent API.
#[allow(dead_code)]
pub struct TdtBeamDecoderBuilder {
    decoder_config: DecoderConfig,
    joint_config: JointConfig,
    model_defaults: ModelDefaults,
    dtype: Dtype,
}

#[allow(dead_code)]
impl TdtBeamDecoderBuilder {
    /// Create a new builder.
    pub fn new(
        decoder_config: DecoderConfig,
        joint_config: JointConfig,
        model_defaults: ModelDefaults,
    ) -> Self {
        Self {
            decoder_config,
            joint_config,
            model_defaults,
            dtype: Dtype::Float32,
        }
    }

    /// Set dtype for decoder.
    pub fn dtype(mut self, dtype: Dtype) -> Self {
        self.dtype = dtype;
        self
    }

    /// Build the decoder.
    pub fn build(self) -> Result<TdtBeamDecoder> {
        TdtBeamDecoder::new(
            &self.decoder_config,
            &self.joint_config,
            &self.model_defaults,
            self.dtype,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_presets() {
        let fast = BeamSearchConfig::fast();
        assert_eq!(fast.beam_width, 2);

        let accurate = BeamSearchConfig::accurate();
        assert_eq!(accurate.beam_width, 8);
    }

    // Integration tests would require actual model weights
    // See examples/ for usage with real models
}
