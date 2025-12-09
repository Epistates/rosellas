use mlx_rs::{ops, ops::indexing::IndexOp, Array, Dtype};
use rosellas_core::{DecoderConfig, JointConfig, Result, WeightMap};

use crate::{compute_confidence, DecodedToken, DecodingResult, JointNetwork, PredictionNetwork, BLANK_ID};

/// RNN-T decoder with greedy decoding
pub struct RnntDecoder {
    prediction: PredictionNetwork,
    joint: JointNetwork,
    #[allow(dead_code)]
    vocab_size: i32,
    blank_id: i32,
    max_symbols_per_step: i32,
}

impl RnntDecoder {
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
            blank_id: BLANK_ID,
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
        while frame < seq_len {
            // Get encoder output for current frame
            let enc_frame = encoder_output.index((.., frame..frame + 1, ..));

            // Prediction network forward
            let (pred_out, new_state) = self.prediction.forward(last_token, state.clone())?;

            // Joint network
            let logits = self.joint.forward(&enc_frame, &pred_out)?;

            // Greedy: argmax
            let pred_token: i32 = ops::indexing::argmax_axis(&logits, -1, None)?.item();

            if pred_token == self.blank_id {
                // Blank: move to next frame
                frame += 1;
            } else {
                // Non-blank: emit token, stay on same frame
                let confidence = compute_confidence(&logits)?;
                tokens.push(DecodedToken::new(pred_token, frame, confidence));
                last_token = Some(pred_token);
                state = Some(new_state);

                // Prevent infinite loops
                if tokens.len() > (seq_len * self.max_symbols_per_step as i32) as usize {
                    break;
                }
            }
        }

        Ok(DecodingResult::new(tokens, seq_len))
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        self.prediction.load_weights(weights, &format!("{}.prediction", prefix))?;
        self.joint.load_weights(weights, &format!("{}.joint", prefix))?;
        Ok(())
    }
}
