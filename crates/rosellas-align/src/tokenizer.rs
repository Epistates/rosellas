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
///
/// Token IDs from the decoder map directly to vocabulary indices (0-based).
/// Blank tokens are filtered out by the decoder before this function is called.
pub fn to_aligned_tokens(
    tokens: &[DecodedToken],
    vocabulary: &[String],
    frame_duration: f32,
) -> Vec<AlignedToken> {
    tokens
        .iter()
        .map(|t| {
            // Token IDs map directly to vocabulary indices
            let text = vocabulary
                .get(t.id as usize)
                .map(|s| s.replace('▁', " "))
                .unwrap_or_default();

            // Use duration from decoder (in frames), convert to seconds
            let duration_secs = t.duration_frames as f32 * frame_duration;
            let start = t.frame as f32 * frame_duration;
            AlignedToken::new(t.id, text, start, duration_secs, t.confidence)
        })
        .collect()
}

/// Calculate frame duration based on sample rate and hop length
pub fn calculate_frame_duration(sample_rate: u32, hop_length: usize, subsample_factor: i32) -> f32 {
    (hop_length as f32 * subsample_factor as f32) / sample_rate as f32
}
