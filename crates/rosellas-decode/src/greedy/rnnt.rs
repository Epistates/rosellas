use mlx_rs::{Array, Dtype, ops, ops::indexing::IndexOp};
use rosellas_core::{DecoderConfig, JointConfig, Result, WeightMap};

use crate::{
    DecodedToken, DecodingResult, JointNetwork, LstmStreamCache, PredictionNetwork,
    compute_confidence,
};

/// RNN-T decoder with greedy decoding
///
/// RNNT processes encoder frames sequentially, emitting zero or more tokens per frame.
/// The key decoding rule:
/// - Blank token → advance to next frame
/// - Non-blank token → emit token, stay on same frame (allows multiple tokens per frame)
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

        // RNNT blank is always at vocab_size (last position in joint output)
        // Note: blank_as_pad only affects prediction network embedding, not output ordering
        let blank_id = decoder_config.vocab_size;

        Ok(Self {
            prediction,
            joint,
            vocab_size: decoder_config.vocab_size,
            blank_id,
            max_symbols_per_step: 10,
        })
    }

    /// Full batch decoding (processes entire encoder output at once)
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

            // Joint network
            let logits = self.joint.forward(&enc_frame, &pred_out)?;

            // Greedy: argmax
            let pred_token: i32 = ops::indexing::argmax_axis(&logits, -1, None)?.item();

            if pred_token == self.blank_id {
                // Blank: move to next frame
                frame += 1;
                symbols_at_frame = 0;
            } else {
                // Non-blank: emit token, stay on same frame
                let confidence = compute_confidence(&logits)?;
                tokens.push(DecodedToken::new(pred_token, frame, confidence));
                last_token = Some(pred_token);
                state = Some(new_state);

                // Prevent infinite loops
                symbols_at_frame += 1;
                if symbols_at_frame >= self.max_symbols_per_step {
                    frame += 1;
                    symbols_at_frame = 0;
                }
            }
        }

        Ok(DecodingResult::new(tokens, seq_len))
    }

    /// Decode with streaming cache for better memory efficiency.
    ///
    /// Uses `LstmStreamCache` to manage LSTM states efficiently.
    pub fn decode_streaming(
        &mut self,
        encoder_output: &Array,
        cache: &mut LstmStreamCache,
    ) -> Result<DecodingResult> {
        cache.reset();

        let seq_len = encoder_output.shape()[1];
        let mut tokens = Vec::new();
        let mut last_token: Option<i32> = None;

        let mut frame = 0;
        let mut symbols_at_frame = 0;

        while frame < seq_len {
            let enc_frame = encoder_output.index((.., frame..frame + 1, ..));

            // Use forward (not forward_streaming) to avoid unconditional cache push.
            // We only update cache state on non-blank tokens, matching decode() behavior.
            let state = cache.current_state();
            let (pred_out, new_state) = self.prediction.forward(last_token, state)?;

            let logits = self.joint.forward(&enc_frame, &pred_out)?;
            let pred_token: i32 = ops::indexing::argmax_axis(&logits, -1, None)?.item();

            if pred_token == self.blank_id {
                frame += 1;
                symbols_at_frame = 0;
            } else {
                // Only update cache state on non-blank (state advances with token emission)
                cache.push_state(new_state)?;
                let confidence = compute_confidence(&logits)?;
                tokens.push(DecodedToken::new(pred_token, frame, confidence));
                last_token = Some(pred_token);

                symbols_at_frame += 1;
                if symbols_at_frame >= self.max_symbols_per_step {
                    frame += 1;
                    symbols_at_frame = 0;
                }
            }
        }

        Ok(DecodingResult::new(tokens, seq_len))
    }

    /// Create a reusable cache for streaming decode.
    pub fn create_cache(&self) -> LstmStreamCache {
        self.prediction.create_cache()
    }

    /// Decode a single chunk of encoder output, maintaining state for streaming.
    ///
    /// Unlike `decode()` which processes complete audio, this method:
    /// - Accepts previous LSTM state and last token
    /// - Returns new LSTM state for the next chunk
    /// - Tracks frame offset for timestamp alignment
    ///
    /// # Arguments
    /// * `encoder_output` - Encoder output for this chunk [1, chunk_frames, d_model]
    /// * `state` - Previous LSTM state (None for first chunk)
    /// * `last_token` - Last token emitted (None for first chunk)
    /// * `frame_offset` - Starting frame index for this chunk (for timestamps)
    ///
    /// # Returns
    /// * Tuple of (decoded tokens, new LSTM state, last token emitted)
    pub fn decode_chunk(
        &mut self,
        encoder_output: &Array,
        state: Option<(Array, Array)>,
        last_token: Option<i32>,
        frame_offset: i32,
    ) -> Result<(Vec<DecodedToken>, Option<(Array, Array)>, Option<i32>)> {
        let seq_len = encoder_output.shape()[1];
        let mut tokens = Vec::new();

        let mut current_last_token = last_token;
        let mut current_state = state;

        let mut frame = 0;
        let mut symbols_at_frame = 0;

        while frame < seq_len {
            let enc_frame = encoder_output.index((.., frame..frame + 1, ..));

            let (pred_out, new_state) = self
                .prediction
                .forward(current_last_token, current_state.clone())?;

            let logits = self.joint.forward(&enc_frame, &pred_out)?;
            let pred_token: i32 = ops::indexing::argmax_axis(&logits, -1, None)?.item();

            if pred_token == self.blank_id {
                frame += 1;
                symbols_at_frame = 0;
            } else {
                let confidence = compute_confidence(&logits)?;
                // Use frame_offset for absolute frame position
                tokens.push(DecodedToken::new(
                    pred_token,
                    frame_offset + frame,
                    confidence,
                ));
                current_last_token = Some(pred_token);
                current_state = Some(new_state);

                symbols_at_frame += 1;
                if symbols_at_frame >= self.max_symbols_per_step {
                    frame += 1;
                    symbols_at_frame = 0;
                }
            }
        }

        Ok((tokens, current_state, current_last_token))
    }

    /// Get the prediction network's hidden size for cache creation.
    pub fn hidden_size(&self) -> i32 {
        self.prediction.hidden_size()
    }

    /// Get the number of LSTM layers.
    pub fn num_layers(&self) -> usize {
        self.prediction.num_layers()
    }

    /// Get the blank token ID.
    pub fn blank_id(&self) -> i32 {
        self.blank_id
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Prediction network weights are under decoder.prediction.*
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
            // Fall back to nested prefix (will fail gracefully if not found)
            nested_prefix
        };

        self.joint.load_weights(weights, &joint_prefix)?;
        Ok(())
    }
}
