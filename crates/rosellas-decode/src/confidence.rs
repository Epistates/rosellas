use mlx_rs::{ops, ops::indexing::IndexOp, Array};
use rosellas_core::Result;

/// Compute confidence score from logits using entropy
/// Lower entropy = higher confidence
pub fn compute_confidence(logits: &Array) -> Result<f32> {
    // Apply softmax to get probabilities
    // Use precise=true to enable numerically stable logsumexp implementation
    let probs = ops::softmax_axis(logits, -1, Some(true))?;

    // Compute entropy: -sum(p * log(p))
    let log_probs = ops::log(&ops::add(&probs, &Array::from_f32(1e-10))?)?;
    let entropy = ops::negative(&ops::sum_axis(
        &ops::multiply(&probs, &log_probs)?,
        -1,
        false,
    )?)?;

    // Get scalar value
    let entropy_val: f32 = entropy.item();

    // Normalize by max entropy (log(vocab_size))
    let vocab_size = logits.shape().last().copied().unwrap_or(1) as f32;
    let max_entropy = vocab_size.ln();

    // Confidence = 1 - normalized_entropy
    let confidence = 1.0 - (entropy_val / max_entropy).min(1.0);
    Ok(confidence.max(0.0))
}

/// Compute confidence for a specific token from logits
#[allow(dead_code)]
pub fn token_confidence(logits: &Array, token_id: i32) -> Result<f32> {
    // Use precise=true for more stable probability computation
    let probs = ops::softmax_axis(logits, -1, Some(true))?;
    let prob: f32 = probs.index(token_id).item();
    Ok(prob)
}
