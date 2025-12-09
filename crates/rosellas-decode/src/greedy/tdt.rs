use mlx_rs::{ops, ops::indexing::IndexOp, Array, Dtype};
use rosellas_core::{DecoderConfig, JointConfig, ModelDefaults, Result, WeightMap};

use crate::{compute_confidence, DecodedToken, DecodingResult, JointNetwork, PredictionNetwork};

/// TDT (Token-and-Duration Transducer) decoder with greedy decoding
/// Key difference from RNN-T: outputs duration predictions alongside tokens
pub struct TdtDecoder {
    prediction: PredictionNetwork,
    joint: JointNetwork,
    vocab_size: i32,
    blank_id: i32,
    durations: Vec<i32>,
    max_symbols_per_step: i32,
}

impl TdtDecoder {
    pub fn new(
        decoder_config: &DecoderConfig,
        joint_config: &JointConfig,
        model_defaults: &ModelDefaults,
        dtype: Dtype,
    ) -> Result<Self> {
        let prediction = PredictionNetwork::new(decoder_config, dtype)?;
        let joint = JointNetwork::new(joint_config, dtype)?;

        // TDT durations: typically [0, 1, 2, 3, 4, ...]
        let durations = model_defaults
            .tdt_durations
            .clone()
            .unwrap_or_else(|| vec![0, 1, 2, 3, 4]);

        // In TDT, blank token is at position vocab_size (after all vocabulary tokens)
        let blank_id = decoder_config.vocab_size;

        Ok(Self {
            prediction,
            joint,
            vocab_size: decoder_config.vocab_size,
            blank_id,
            durations,
            max_symbols_per_step: 10,
        })
    }

    pub fn decode(&mut self, encoder_output: &Array) -> Result<DecodingResult> {
        // encoder_output: [1, seq, d_model]
        let seq_len = encoder_output.shape()[1];
        let mut tokens = Vec::new();

        // Initialize prediction network state
        let mut last_token: Option<i32> = None;
        let mut state: Option<(Array, Array)> = None;

        let mut frame = 0;
        let mut symbols_at_frame = 0;

        while frame < seq_len {
            // Get encoder output for current frame
            let enc_frame = encoder_output.index((.., frame..frame + 1, ..));

            // Prediction network forward
            let (pred_out, new_state) = self.prediction.forward(last_token, state.clone())?;
            
            // Joint network - returns [batch, vocab_size + num_durations]
            let logits = self.joint.forward(&enc_frame, &pred_out)?;

            // Split logits into token and duration parts
            let num_durations = self.durations.len() as i32;
            let token_logits = logits.index((.., ..self.vocab_size + 1));
            let duration_logits = logits.index((.., self.vocab_size + 1..));

            // Greedy: argmax for token and duration
            let pred_token: i32 = ops::indexing::argmax_axis(&token_logits, -1, None)?.item();
            let duration_idx: i32 = if num_durations > 0 {
                ops::indexing::argmax_axis(&duration_logits, -1, None)?.item()
            } else {
                1 // Default: advance by 1
            };

            let duration = self.durations.get(duration_idx as usize).copied().unwrap_or(1);

            // DEBUG
            if frame > 160 {
               // Get top 3
               let logits_slice = token_logits.as_slice::<f32>();
               let mut logits_vec: Vec<(usize, f32)> = logits_slice.iter().enumerate().map(|(i, &x)| (i, x)).collect();
               logits_vec.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
               println!("Frame {}: Top 3: {:?} (Blank: {})", frame, &logits_vec[..3], self.blank_id);
            }

            if pred_token != self.blank_id {
                // Emit token
                println!("  EMIT: {} at frame {}", pred_token, frame);
                let confidence = compute_confidence(&token_logits)?;
                tokens.push(DecodedToken::new(pred_token, frame, confidence));
                last_token = Some(pred_token);
                state = Some(new_state);
            }

            // Handle duration-based frame advancement
            if duration == 0 {
                // Duration 0 means stay on same frame for next symbol
                symbols_at_frame += 1;
                if symbols_at_frame >= self.max_symbols_per_step {
                    // Prevent infinite loop: force advance
                    frame += 1;
                    symbols_at_frame = 0;
                }
            } else {
                frame += duration;
                symbols_at_frame = 0;
            }
        }

        Ok(DecodingResult::new(tokens, seq_len))
    }

    pub fn durations(&self) -> &[i32] {
        &self.durations
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Prediction network weights are under decoder.prediction.*
        self.prediction.load_weights(weights, &format!("{}.prediction", prefix))?;
        // Joint network weights are at root level: joint.*
        self.joint.load_weights(weights, "joint")?;
        Ok(())
    }
}
