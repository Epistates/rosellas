use rosellas_core::{Error, Result};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

pub fn resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>> {
    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }

    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };

    let ratio = to_rate as f64 / from_rate as f64;
    let chunk_size = 1024;
    let channels = 1;

    let mut resampler = SincFixedIn::<f32>::new(
        ratio,
        2.0, // Max relative ratio
        params,
        chunk_size,
        channels,
    )
    .map_err(|e| Error::audio(format!("Failed to create resampler: {}", e)))?;

    let input_frames_needed = resampler.input_frames_next();
    let output_frames = resampler.output_frames_next(); // Upper bound

    // Estimate output size
    let expected_len = (samples.len() as f64 * ratio).ceil() as usize;
    let mut output = Vec::with_capacity(expected_len + output_frames);

    let mut pos = 0;
    let mut input_buffer = vec![vec![0.0f32; input_frames_needed]];
    let mut output_buffer = vec![vec![0.0f32; output_frames]];

    while pos < samples.len() {
        let end = (pos + input_frames_needed).min(samples.len());
        let chunk_len = end - pos;

        // Fill input buffer
        input_buffer[0][..chunk_len].copy_from_slice(&samples[pos..end]);
        // Zero-pad if needed
        for i in chunk_len..input_frames_needed {
            input_buffer[0][i] = 0.0;
        }

        let (_, out_len) = resampler
            .process_into_buffer(&input_buffer, &mut output_buffer, None)
            .map_err(|e| Error::audio(format!("Resampling failed: {}", e)))?;

        output.extend_from_slice(&output_buffer[0][..out_len]);
        pos += input_frames_needed;
    }

    // Flush the resampler to get the tail
    // Push multiple zero chunks to ensure everything is flushed.
    input_buffer[0].fill(0.0);
    
    // Flush twice (safe margin)
    for _ in 0..2 {
        let (_, out_len) = resampler
            .process_into_buffer(&input_buffer, &mut output_buffer, None)
            .map_err(|e| Error::audio(format!("Resampling failed (flush): {}", e)))?;
            
        output.extend_from_slice(&output_buffer[0][..out_len]);
    }

    // Trim to expected length to avoid trailing silence affecting normalization
    if output.len() > expected_len {
        output.truncate(expected_len);
    } else if output.len() < expected_len {
        // Optional: Pad with zeros if we are short (rare with flush)
        output.resize(expected_len, 0.0);
    }

    Ok(output)
}
