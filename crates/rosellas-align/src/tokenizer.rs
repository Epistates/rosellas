use rosellas_decode::DecodedToken;

use crate::AlignedToken;

/// Decode token IDs to text using vocabulary
pub fn decode_tokens(tokens: &[i32], vocabulary: &[String]) -> String {
    tokens
        .iter()
        .filter_map(|&id| vocabulary.get(id as usize))
        .map(|s| s.replace('▁', " "))
        .collect()
}

/// Convert decoded tokens to aligned tokens with timing
pub fn to_aligned_tokens(
    tokens: &[DecodedToken],
    vocabulary: &[String],
    frame_duration: f32,
) -> Vec<AlignedToken> {
    tokens
        .iter()
        .map(|t| {
            let text = vocabulary
                .get(t.id as usize)
                .map(|s| s.replace('▁', " "))
                .unwrap_or_default();

            AlignedToken::from_frame(t.id, text, t.frame, frame_duration, t.confidence)
        })
        .collect()
}

/// Calculate frame duration based on sample rate and hop length
pub fn calculate_frame_duration(sample_rate: u32, hop_length: usize, subsample_factor: i32) -> f32 {
    (hop_length as f32 * subsample_factor as f32) / sample_rate as f32
}
