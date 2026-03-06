//! RNN-T (Recurrent Neural Network Transducer) beam search decoder.
//!
//! Implements ALSD++ style beam search for standard RNN-T models:
//! - Frame-synchronous decoding
//! - Parallel hypothesis expansion
//! - Prefix merging for efficiency
//!
//! Unlike TDT, RNN-T does not predict durations, so frame advancement
//! is determined by blank emissions only.

use mlx_rs::{Array, Dtype, nn, ops, ops::indexing::IndexOp};
use rosellas_core::{DecoderConfig, JointConfig, Result, WeightMap};

use super::config::BeamSearchConfig;
use super::hypothesis::{Hypothesis, HypothesisPool, SharedState};
use super::lm::{LanguageModel, NoLm, fused_score_improved, fused_score_standard};
use crate::{DecodingResult, JointNetwork, PredictionNetwork};

/// RNN-T beam search decoder.
///
/// Uses ALSD++ algorithm for standard RNN-T models.
/// Key difference from TDT: blank always advances frame by 1.
///
/// # Example
///
/// ```ignore
/// let config = BeamSearchConfig::default();
/// let mut decoder = RnntBeamDecoder::new(&dec_cfg, &joint_cfg, dtype)?;
/// decoder.load_weights(&weights, "decoder")?;
///
/// let result = decoder.decode(&encoder_output, &config)?;
/// ```
pub struct RnntBeamDecoder {
    prediction: PredictionNetwork,
    joint: JointNetwork,
    vocab_size: i32,
    blank_id: i32,
    #[allow(dead_code)]
    dtype: Dtype,
}

impl RnntBeamDecoder {
    /// Create a new RNN-T beam decoder.
    pub fn new(
        decoder_config: &DecoderConfig,
        joint_config: &JointConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let prediction = PredictionNetwork::new(decoder_config, dtype)?;
        let joint = JointNetwork::new(joint_config, dtype)?;

        Ok(Self {
            prediction,
            joint,
            vocab_size: decoder_config.vocab_size,
            blank_id: decoder_config.vocab_size, // RNNT blank is always at vocab_size
            dtype,
        })
    }

    /// Decode using beam search.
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
                let (at_frame, advanced) = pool.partition_by_frame(current_frame);

                if at_frame.is_empty() {
                    pool.active = advanced;
                    break;
                }

                let enc_frame = encoder_output.index((.., current_frame..current_frame + 1, ..));

                // Expand hypotheses
                let candidates = self.expand_hypotheses(&at_frame, &enc_frame, config, lm)?;

                pool.active = candidates;
                pool.active.extend(advanced);

                if config.enable_prefix_merge {
                    pool.merge_prefixes();
                }

                pool.prune_by_threshold(config.score_threshold);
                pool.prune(config.beam_width);

                if pool.at_frame(current_frame).is_empty() {
                    break;
                }
            }

            // Force-advance remaining hypotheses
            for hyp in pool.active.iter_mut() {
                if hyp.frame == current_frame {
                    hyp.frame = current_frame + 1;
                }
            }
        }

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

        // 1. Prepare batch of previous tokens and states
        let mut tokens_vec = Vec::with_capacity(num_hyps);
        let mut h_vec = Vec::with_capacity(num_hyps);
        let mut c_vec = Vec::with_capacity(num_hyps);

        for hyp in hypotheses {
            let token = hyp.tokens.last().copied().unwrap_or(self.blank_id);
            tokens_vec.push(token);

            if let Some(state) = &hyp.state {
                h_vec.push(state.0.clone());
                c_vec.push(state.1.clone());
            } else {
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

        let tokens_batch = Array::from_slice(&tokens_vec, &[num_hyps as i32]);
        let h_batch = ops::concatenate_axis(&h_vec, 1)?;
        let c_batch = ops::concatenate_axis(&c_vec, 1)?;

        // 2. Run prediction network in batch
        let (pred_out, (next_h_batch, next_c_batch)) = self
            .prediction
            .batch_forward(&tokens_batch, Some((h_batch, c_batch)))?;

        // 3. Prepare encoder output for batching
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

        // 6. Extract results in one go
        let log_probs_data: Vec<f32> = log_probs.as_slice::<f32>().to_vec();

        // 7. Expand each hypothesis
        let row_size = log_probs.shape()[1] as usize;
        let mut all_candidates = Vec::with_capacity(num_hyps * self.vocab_size as usize);

        for (i, hyp) in hypotheses.iter().enumerate() {
            let row_offset = i * row_size;
            let log_probs_row = &log_probs_data[row_offset..row_offset + row_size];

            let blank_prob = probs_data
                .as_ref()
                .map(|p| p[row_offset + self.blank_id as usize])
                .unwrap_or(0.0);
            let blank_log_prob = log_probs_row[self.blank_id as usize];

            let h_i = next_h_batch.index((.., i as i32..i as i32 + 1, ..));
            let c_i = next_c_batch.index((.., i as i32..i as i32 + 1, ..));
            let shared_state: SharedState = std::sync::Arc::new((h_i, c_i));

            // Blank
            let blank_final = if config.has_lm() {
                if config.use_improved_blank_scoring {
                    fused_score_improved(blank_log_prob, blank_prob, 0.0, config.lm_weight, true)
                } else {
                    fused_score_standard(blank_log_prob, 0.0, config.lm_weight, true)
                }
            } else {
                blank_log_prob
            };
            all_candidates.push(hyp.emit_blank(blank_final, 1));

            // Tokens
            for token in 0..self.vocab_size {
                if token == self.blank_id {
                    continue;
                }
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

    /// Load weights from a weight map.
    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        self.prediction
            .load_weights(weights, &format!("{}.prediction", prefix))?;

        // Joint network weights - check both nested (decoder.joint.*) and root (joint.*)
        // NeMo models typically have joint at root level
        let nested_prefix = format!("{}.joint", prefix);
        let nested_key = format!("{}.enc.weight", nested_prefix);
        let root_key = "joint.enc.weight".to_string();

        let joint_prefix = if weights.contains_key(&nested_key) {
            nested_prefix
        } else if weights.contains_key(&root_key) {
            "joint".to_string()
        } else {
            nested_prefix
        };

        self.joint.load_weights(weights, &joint_prefix)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_beam_config() {
        let config = BeamSearchConfig::new(8);
        assert_eq!(config.beam_width, 8);
        assert!(!config.has_lm());
    }
}
