//! RNN-T (Recurrent Neural Network Transducer) beam search decoder.
//!
//! Implements ALSD++ style beam search for standard RNN-T models:
//! - Frame-synchronous decoding
//! - Parallel hypothesis expansion
//! - Prefix merging for efficiency
//!
//! Unlike TDT, RNN-T does not predict durations, so frame advancement
//! is determined by blank emissions only.

use mlx_rs::{nn, ops, ops::indexing::IndexOp, Array, Dtype};
use rosellas_core::{DecoderConfig, JointConfig, Result, WeightMap};
use smallvec::SmallVec;

use super::config::BeamSearchConfig;
use super::hypothesis::{Hypothesis, HypothesisPool, SharedState};
use super::lm::{fused_score_improved, fused_score_standard, LanguageModel, NoLm};
use crate::{DecodedToken, DecodingResult, JointNetwork, PredictionNetwork};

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
            blank_id: decoder_config.vocab_size,  // RNNT blank is always at vocab_size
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
            .map(|h| self.hypothesis_to_result(h, seq_len))
            .ok_or_else(|| rosellas_core::Error::msg("Empty beam"))
    }

    /// Expand hypotheses at a single frame.
    fn expand_hypotheses<L: LanguageModel>(
        &mut self,
        hypotheses: &[Hypothesis],
        enc_frame: &Array,
        config: &BeamSearchConfig,
        lm: &L,
    ) -> Result<Vec<Hypothesis>> {
        let candidates: Vec<Vec<Hypothesis>> = hypotheses
            .iter()
            .map(|hyp| self.expand_single(hyp, enc_frame, config, lm))
            .collect::<Result<Vec<_>>>()?;

        Ok(candidates.into_iter().flatten().collect())
    }

    /// Expand a single hypothesis.
    fn expand_single<L: LanguageModel>(
        &mut self,
        hyp: &Hypothesis,
        enc_frame: &Array,
        config: &BeamSearchConfig,
        lm: &L,
    ) -> Result<Vec<Hypothesis>> {
        // Run prediction network
        let state = hyp.state.as_ref().map(|s| (s.0.clone(), s.1.clone()));
        let last_token = hyp.tokens.last().copied();
        let (pred_out, new_state) = self.prediction.forward(last_token, state)?;

        // Run joint network
        let logits = self.joint.forward(enc_frame, &pred_out)?;

        // Get log probabilities
        let log_probs = nn::log_softmax(&logits, -1)?;
        let probs = ops::softmax_axis(&logits, -1, Some(true))?;

        let log_probs_data: Vec<f32> = log_probs.as_slice::<f32>().to_vec();
        let probs_data: Vec<f32> = probs.as_slice::<f32>().to_vec();

        let blank_prob = probs_data[self.blank_id as usize];

        let shared_state: SharedState = std::sync::Arc::new(new_state);

        let mut candidates: SmallVec<[Hypothesis; 32]> = SmallVec::new();

        // Blank: advances frame by 1
        let blank_log_prob = log_probs_data[self.blank_id as usize];
        let blank_final = if config.has_lm() {
            if config.use_improved_blank_scoring {
                fused_score_improved(blank_log_prob, blank_prob, 0.0, config.lm_weight, true)
            } else {
                fused_score_standard(blank_log_prob, 0.0, config.lm_weight, true)
            }
        } else {
            blank_log_prob
        };
        candidates.push(hyp.emit_blank(blank_final, 1));

        // Non-blank tokens: stay on frame
        for token in 0..self.vocab_size {
            if token == self.blank_id {
                continue;
            }

            let token_log_prob = log_probs_data[token as usize];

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

            candidates.push(new_hyp);
        }

        Ok(candidates.into_vec())
    }

    /// Convert hypothesis to DecodingResult.
    fn hypothesis_to_result(&self, hyp: &Hypothesis, encoder_length: i32) -> DecodingResult {
        let tokens: Vec<DecodedToken> = hyp
            .tokens
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let frame =
                    (i as f32 * encoder_length as f32 / hyp.tokens.len().max(1) as f32) as i32;
                DecodedToken::new(id, frame, 1.0)
            })
            .collect();

        DecodingResult::new(tokens, encoder_length)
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
