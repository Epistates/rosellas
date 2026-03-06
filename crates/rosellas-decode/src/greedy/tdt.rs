use mlx_rs::{Array, Dtype, ops, ops::indexing::IndexOp};
use rosellas_core::{DecoderConfig, JointConfig, ModelDefaults, Result, WeightMap};

use crate::{
    DecodedToken, DecodingResult, JointNetwork, LstmStreamCache, PredictionNetwork,
    compute_confidence,
};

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

            let duration = self
                .durations
                .get(duration_idx as usize)
                .copied()
                .unwrap_or(1);

            if pred_token != self.blank_id {
                let confidence = compute_confidence(&token_logits)?;
                tokens.push(DecodedToken::with_duration(
                    pred_token, frame, confidence, duration,
                ));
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

    /// Decode with streaming cache for better memory efficiency.
    ///
    /// This variant uses `LstmStreamCache` to manage LSTM states, which provides:
    /// - Geometric growth for memory efficiency
    /// - Reusable cache across multiple transcriptions
    /// - Better memory locality for long sequences
    ///
    /// # Arguments
    /// * `encoder_output` - Encoder output tensor [1, seq_len, d_model]
    /// * `cache` - Reusable LSTM state cache (will be reset automatically)
    pub fn decode_streaming(
        &mut self,
        encoder_output: &Array,
        cache: &mut LstmStreamCache,
    ) -> Result<DecodingResult> {
        // Reset cache for new transcription
        cache.reset();

        let seq_len = encoder_output.shape()[1];
        let mut tokens = Vec::new();
        let mut last_token: Option<i32> = None;

        let mut frame = 0;
        let mut symbols_at_frame = 0;

        while frame < seq_len {
            let enc_frame = encoder_output.index((.., frame..frame + 1, ..));

            // Use streaming forward with cache
            let pred_out = self.prediction.forward_streaming(last_token, cache)?;

            let logits = self.joint.forward(&enc_frame, &pred_out)?;

            let num_durations = self.durations.len() as i32;
            let token_logits = logits.index((.., ..self.vocab_size + 1));
            let duration_logits = logits.index((.., self.vocab_size + 1..));

            let pred_token: i32 = ops::indexing::argmax_axis(&token_logits, -1, None)?.item();
            let duration_idx: i32 = if num_durations > 0 {
                ops::indexing::argmax_axis(&duration_logits, -1, None)?.item()
            } else {
                1
            };

            let duration = self
                .durations
                .get(duration_idx as usize)
                .copied()
                .unwrap_or(1);

            if pred_token != self.blank_id {
                let confidence = compute_confidence(&token_logits)?;
                tokens.push(DecodedToken::with_duration(
                    pred_token, frame, confidence, duration,
                ));
                last_token = Some(pred_token);
            }

            if duration == 0 {
                symbols_at_frame += 1;
                if symbols_at_frame >= self.max_symbols_per_step {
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

    /// Create a reusable cache for streaming decode.
    ///
    /// The returned cache can be passed to `decode_streaming()` and reused
    /// across multiple transcriptions for better memory efficiency.
    pub fn create_cache(&self) -> LstmStreamCache {
        self.prediction.create_cache()
    }

    /// Decode a single chunk of encoder output, maintaining state for streaming.
    ///
    /// Unlike `decode()` which processes complete audio, this method:
    /// - Accepts previous LSTM state
    /// - Returns new LSTM state for the next chunk
    /// - Tracks frame offset for timestamp alignment
    ///
    /// # Arguments
    /// * `encoder_output` - Encoder output for this chunk [1, chunk_frames, d_model]
    /// * `state` - Previous LSTM state (None for first chunk)
    /// * `frame_offset` - Starting frame index for this chunk (for timestamps)
    ///
    /// # Returns
    /// * Tuple of (decoded tokens, new LSTM state, last token emitted)
    pub fn decode_chunk(
        &mut self,
        encoder_output: &Array,
        state: Option<(Array, Array)>,
        frame_offset: i32,
    ) -> Result<(Vec<DecodedToken>, Option<(Array, Array)>, Option<i32>)> {
        let seq_len = encoder_output.shape()[1];
        let mut tokens = Vec::new();

        // Start with provided state
        let mut last_token: Option<i32> = None;
        let mut current_state: Option<(Array, Array)> = state;

        let mut frame = 0;
        let mut symbols_at_frame = 0;

        while frame < seq_len {
            let enc_frame = encoder_output.index((.., frame..frame + 1, ..));

            // Prediction network forward with current state (clone to preserve for next iteration)
            let (pred_out, new_state) =
                self.prediction.forward(last_token, current_state.clone())?;

            let logits = self.joint.forward(&enc_frame, &pred_out)?;

            let num_durations = self.durations.len() as i32;
            let token_logits = logits.index((.., ..self.vocab_size + 1));
            let duration_logits = logits.index((.., self.vocab_size + 1..));

            let pred_token: i32 = ops::indexing::argmax_axis(&token_logits, -1, None)?.item();
            let duration_idx: i32 = if num_durations > 0 {
                ops::indexing::argmax_axis(&duration_logits, -1, None)?.item()
            } else {
                1
            };

            let duration = self
                .durations
                .get(duration_idx as usize)
                .copied()
                .unwrap_or(1);

            if pred_token != self.blank_id {
                let confidence = compute_confidence(&token_logits)?;
                // Use frame_offset for absolute frame position
                tokens.push(DecodedToken::with_duration(
                    pred_token,
                    frame_offset + frame,
                    confidence,
                    duration,
                ));
                last_token = Some(pred_token);
                current_state = Some(new_state);
            }
            // Note: Don't update state on blank - prediction network models token sequence,
            // blank means no token emitted so LM state shouldn't advance

            if duration == 0 {
                symbols_at_frame += 1;
                if symbols_at_frame >= self.max_symbols_per_step {
                    frame += 1;
                    symbols_at_frame = 0;
                }
            } else {
                frame += duration;
                symbols_at_frame = 0;
            }
        }

        Ok((tokens, current_state, last_token))
    }

    /// Get the prediction network's hidden size for cache creation.
    pub fn hidden_size(&self) -> i32 {
        self.prediction.hidden_size()
    }

    /// Get the number of LSTM layers.
    pub fn num_layers(&self) -> usize {
        self.prediction.num_layers()
    }

    pub fn durations(&self) -> &[i32] {
        &self.durations
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Prediction network weights are under decoder.prediction.*
        self.prediction
            .load_weights(weights, &format!("{}.prediction", prefix))?;
        // Joint network weights are at root level: joint.*
        self.joint.load_weights(weights, "joint")?;
        Ok(())
    }
}
