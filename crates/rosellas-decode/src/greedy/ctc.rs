use mlx_rs::{builder::Builder, module::Module, nn, ops, ops::indexing::IndexOp, Array, Dtype};
use rosellas_core::{Result, WeightMap};

use crate::{compute_confidence, DecodedToken, DecodingResult, BLANK_ID};

/// CTC decoder with greedy decoding
pub struct CtcDecoder {
    decoder: nn::Conv1d,
    #[allow(dead_code)]
    vocab_size: i32,
    blank_id: i32,
}

impl CtcDecoder {
    pub fn new(encoder_dim: i32, vocab_size: i32, _dtype: Dtype) -> Result<Self> {
        // CTC uses a simple 1x1 conv (or linear) to project to vocabulary
        let decoder = nn::Conv1dBuilder::new(encoder_dim, vocab_size + 1, 1)
            .bias(true)
            .build()?;

        Ok(Self {
            decoder,
            vocab_size,
            blank_id: BLANK_ID,
        })
    }

    pub fn decode(&mut self, encoder_output: &Array) -> Result<DecodingResult> {
        // encoder_output: [batch, seq, d_model]
        // Transpose for conv: [batch, d_model, seq]
        let x = encoder_output.transpose_axes(&[0, 2, 1])?;
        let logits = self.decoder.forward(&x)?;
        // Back to [batch, seq, vocab]
        let logits = logits.transpose_axes(&[0, 2, 1])?;

        // Greedy decode: argmax over vocabulary
        let predictions = ops::indexing::argmax_axis(&logits, -1, None)?;

        // Get sequence for first batch item
        let seq_len = predictions.shape()[1];
        let pred_data = predictions.index(0);
        let pred_vec: Vec<i32> = pred_data.as_slice::<i32>().to_vec();

        let mut tokens = Vec::new();
        let mut prev_token = self.blank_id;

        for (frame, &token_id) in pred_vec.iter().enumerate() {
            // Skip blanks and repeated tokens
            if token_id == self.blank_id || token_id == prev_token {
                prev_token = token_id;
                continue;
            }

            // Compute confidence for this frame
            let frame_logits = logits.index((0, frame as i32));
            let confidence = compute_confidence(&frame_logits)?;

            tokens.push(DecodedToken::new(token_id, frame as i32, confidence));
            prev_token = token_id;
        }

        Ok(DecodingResult::new(tokens, seq_len))
    }

    pub fn load_weights(&mut self, _weights: &WeightMap, _prefix: &str) -> Result<()> {
        // Weight loading...
        Ok(())
    }
}
