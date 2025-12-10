//! MLX-native mel spectrogram extractor that matches parakeet-mlx exactly.
//!
//! This implementation uses mlx-rs operations for all computations to ensure
//! numerical parity with the Python reference implementation.

use mlx_rs::{fft, ops, ops::indexing::{IndexOp, IntoStrideBy}, Array, Dtype};
use rosellas_core::{PreprocessConfig, Result};

/// MLX-native log mel spectrogram extractor.
///
/// Uses the same operations as Python's parakeet-mlx:
/// - mx.fft.rfft for FFT
/// - mx.as_strided for frame extraction
/// - L1 magnitude (|real| + |imag|)
/// - librosa-compatible mel filterbank with Slaney normalization
pub struct MlxLogMelExtractor {
    #[allow(dead_code)]
    sample_rate: u32,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    #[allow(dead_code)]
    n_mels: usize,
    preemph: Option<f32>,
    mag_power: f32,
    normalize_mode: String,
    window: Array,
    mel_filterbank: Array,
}

impl MlxLogMelExtractor {
    /// Create a new extractor from preprocessor config.
    pub fn new(config: &PreprocessConfig) -> Result<Self> {
        let n_fft = config.n_fft;
        let win_length = config.window_samples();
        let hop_length = config.hop_samples();
        let n_mels = config.features;
        let sample_rate = config.sample_rate;

        // Generate Hann window matching numpy: np.hanning(n+1)[:-1]
        let window = generate_hann_window(win_length)?;

        // Pad window to n_fft if needed (zeros on the right)
        let window = if win_length < n_fft {
            let padding = n_fft - win_length;
            let zeros = Array::zeros::<f32>(&[padding as i32])?;
            ops::concatenate_axis(&[&window, &zeros], 0)?
        } else {
            window
        };

        // Generate mel filterbank using librosa-compatible Slaney normalization
        let mel_filterbank = build_slaney_mel_filterbank(
            sample_rate,
            n_fft,
            n_mels,
            0.0,                          // f_min
            sample_rate as f32 / 2.0,     // f_max
        )?;

        Ok(Self {
            sample_rate,
            n_fft,
            hop_length,
            win_length,
            n_mels,
            preemph: config.preemph,
            mag_power: config.mag_power,
            normalize_mode: config.normalize.clone(),
            window,
            mel_filterbank,
        })
    }

    /// Extract log mel spectrogram from audio samples.
    ///
    /// Matches Python's parakeet-mlx get_logmel() exactly.
    pub fn extract(&self, audio: &[f32], dtype: Dtype) -> Result<Array> {
        // Convert audio to MLX array
        let mut x = Array::from_slice(audio, &[audio.len() as i32]);

        // Apply pre-emphasis: y[0] = x[0], y[i] = x[i] - 0.97 * x[i-1]
        if let Some(coeff) = self.preemph {
            if coeff > 0.0 {
                x = self.apply_preemphasis(&x, coeff)?;
            }
        }

        // Reflect pad for STFT centering
        let padding = self.n_fft / 2;
        x = self.reflect_pad(&x, padding)?;

        // Create strided frames using as_strided
        let num_samples = x.shape()[0] as usize;
        let num_frames = (num_samples - self.win_length + self.hop_length) / self.hop_length;

        // as_strided: shape = [num_frames, n_fft], strides = [hop_length, 1]
        let frames = ops::as_strided(
            &x,
            &[num_frames as i32, self.n_fft as i32],
            &[self.hop_length as i64, 1],
            Some(0),
        )?;

        // Apply window and compute FFT
        let windowed = ops::multiply(&frames, &self.window)?;

        // rfft: [num_frames, n_fft] -> [num_frames, n_fft/2 + 1] complex
        let fft_out = fft::rfft(&windowed, None, Some(-1))?;

        // L1 magnitude: |real| + |imag|
        // Python: mx.abs(mx.view(x, float32))[::2] + mx.abs(mx.view(x, float32))[1::2]
        // This reinterprets complex as [real, imag, real, imag, ...] then does |real| + |imag|
        let magnitude = self.l1_magnitude(&fft_out)?;

        // Apply power (typically 2.0 for power spectrum)
        let power_spec = if (self.mag_power - 1.0).abs() > 1e-6 {
            ops::power(&magnitude, &Array::from_f32(self.mag_power))?
        } else {
            magnitude
        };

        // Apply mel filterbank: [n_mels, n_fft/2+1] @ [n_fft/2+1, num_frames]
        // Python does: matmul(filterbank, power_spec.T)
        let power_t = power_spec.transpose_axes(&[1, 0])?; // [257, num_frames]
        let mel = ops::matmul(&self.mel_filterbank, &power_t)?; // [128, num_frames]

        // Log transform with epsilon for stability
        let log_mel = ops::log(&ops::add(&mel, &Array::from_f32(1e-5))?)?;

        let debug = std::env::var("ROSELLAS_DEBUG").is_ok();
        if debug {
            let lm_data: Vec<f32> = log_mel.as_slice().to_vec();
            let lm_mean: f32 = lm_data.iter().sum::<f32>() / lm_data.len() as f32;
            let lm_min = lm_data.iter().cloned().fold(f32::INFINITY, f32::min);
            let lm_max = lm_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            eprintln!("[DEBUG] BATCH log_mel BEFORE norm: shape={:?}, mean={:.4}, min={:.4}, max={:.4}",
                     log_mel.shape(), lm_mean, lm_min, lm_max);
        }

        // Normalize (per-feature or global)
        let normalized = self.normalize(&log_mel)?;

        if debug {
            let norm_data: Vec<f32> = normalized.as_slice().to_vec();
            let norm_mean: f32 = norm_data.iter().sum::<f32>() / norm_data.len() as f32;
            let norm_min = norm_data.iter().cloned().fold(f32::INFINITY, f32::min);
            let norm_max = norm_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            eprintln!("[DEBUG] BATCH log_mel AFTER norm: shape={:?}, mean={:.4}, min={:.4}, max={:.4}",
                     normalized.shape(), norm_mean, norm_min, norm_max);
        }

        // Transpose to [num_frames, n_mels] and add batch dimension
        let output = normalized.transpose_axes(&[1, 0])?; // [num_frames, 128]
        let output = ops::expand_dims(&output, 0)?; // [1, num_frames, 128]

        // Cast to requested dtype
        output.as_dtype(dtype).map_err(Into::into)
    }

    /// Extract raw (unnormalized) log mel spectrogram.
    ///
    /// Returns shape [n_mels, num_frames] without normalization or transposition.
    /// Useful for computing per-bin statistics.
    pub fn extract_raw(&self, audio: &[f32], dtype: Dtype) -> Result<Array> {
        // Convert audio to MLX array
        let mut x = Array::from_slice(audio, &[audio.len() as i32]);

        // Apply pre-emphasis
        if let Some(coeff) = self.preemph {
            if coeff > 0.0 {
                x = self.apply_preemphasis(&x, coeff)?;
            }
        }

        // Reflect pad for STFT centering
        let padding = self.n_fft / 2;
        x = self.reflect_pad(&x, padding)?;

        // Create strided frames
        let num_samples = x.shape()[0] as usize;
        let num_frames = (num_samples - self.win_length + self.hop_length) / self.hop_length;

        let frames = ops::as_strided(
            &x,
            &[num_frames as i32, self.n_fft as i32],
            &[self.hop_length as i64, 1],
            Some(0),
        )?;

        // Apply window and compute FFT
        let windowed = ops::multiply(&frames, &self.window)?;
        let fft_out = fft::rfft(&windowed, None, Some(-1))?;

        // L1 magnitude
        let magnitude = self.l1_magnitude(&fft_out)?;

        // Apply power
        let power_spec = if (self.mag_power - 1.0).abs() > 1e-6 {
            ops::power(&magnitude, &Array::from_f32(self.mag_power))?
        } else {
            magnitude
        };

        // Apply mel filterbank
        let power_t = power_spec.transpose_axes(&[1, 0])?;
        let mel = ops::matmul(&self.mel_filterbank, &power_t)?;

        // Log transform with epsilon
        let log_mel = ops::log(&ops::add(&mel, &Array::from_f32(1e-5))?)?;

        // Return raw log_mel [n_mels, num_frames], no normalization
        log_mel.as_dtype(dtype).map_err(Into::into)
    }

    /// Apply pre-emphasis filter.
    fn apply_preemphasis(&self, x: &Array, coeff: f32) -> Result<Array> {
        // y[0] = x[0], y[i] = x[i] - coeff * x[i-1]
        // Python: mx.concat([x[:1], x[1:] - coeff * x[:-1]], axis=0)
        let first = x.index(..1);
        let rest = x.index(1..);
        let shifted = x.index(..-1);
        let scaled = ops::multiply(&shifted, &Array::from_f32(coeff))?;
        let filtered = ops::subtract(&rest, &scaled)?;
        ops::concatenate_axis(&[&first, &filtered], 0).map_err(Into::into)
    }

    /// Reflect pad the signal.
    fn reflect_pad(&self, x: &Array, padding: usize) -> Result<Array> {
        let len = x.shape()[0] as usize;

        // Prefix: x[1:padding+1][::-1]
        let prefix_end = (padding + 1).min(len);
        let prefix = x.index(1..prefix_end as i32);
        // Reverse using stride -1
        let prefix = prefix.index((..).stride_by(-1));

        // Suffix: x[-(padding+1):-1][::-1]
        let suffix_start = len.saturating_sub(padding + 1);
        let suffix = x.index(suffix_start as i32..-1);
        // Reverse using stride -1
        let suffix = suffix.index((..).stride_by(-1));

        ops::concatenate_axis(&[&prefix, x, &suffix], 0).map_err(Into::into)
    }

    /// Compute L1 magnitude of complex array.
    ///
    /// Python does: mx.abs(mx.view(x, float32))[::2] + mx.abs(mx.view(x, float32))[1::2]
    /// This reinterprets complex64 as pairs of float32 [real, imag, ...] then sums |real| + |imag|
    fn l1_magnitude(&self, complex_arr: &Array) -> Result<Array> {
        // View complex array as float32 (doubles the last dimension)
        // complex64 [N, M] -> float32 [N, M*2] where layout is [real0, imag0, real1, imag1, ...]
        let shape = complex_arr.shape();
        let new_shape: Vec<i32> = shape.iter().take(shape.len() - 1)
            .cloned()
            .chain(std::iter::once(shape[shape.len() - 1] * 2))
            .collect();

        let as_float = complex_arr.view_dtype(Dtype::Float32)?;
        let as_float = as_float.reshape(&new_shape)?;

        // Take absolute value
        let abs_vals = ops::abs(&as_float)?;

        // Sum alternating elements: real (even indices) + imag (odd indices)
        // For a 2D array [batch, features*2], we want:
        // reals = abs_vals[:, ::2]
        // imags = abs_vals[:, 1::2]
        let reals = abs_vals.index((.., (..).stride_by(2)));
        let imags = abs_vals.index((.., (1..).stride_by(2)));

        ops::add(&reals, &imags).map_err(Into::into)
    }

    /// Normalize mel spectrogram.
    fn normalize(&self, x: &Array) -> Result<Array> {
        let epsilon = Array::from_f32(1e-5);

        if self.normalize_mode == "per_feature" {
            // Per-feature: normalize each mel bin across time
            // x shape: [128, num_frames]
            let mean = x.mean_axis(1, true)?; // [128, 1]
            let std = ops::std_axis(x, 1, Some(true), None)?; // [128, 1]
            let centered = ops::subtract(x, &mean)?;
            let std_safe = ops::add(&std, &epsilon)?;
            ops::divide(&centered, &std_safe).map_err(Into::into)
        } else {
            // Global normalization
            let mean = x.mean(None)?;
            let std = ops::std(x, None, None)?;
            let centered = ops::subtract(x, &mean)?;
            let std_safe = ops::add(&std, &epsilon)?;
            ops::divide(&centered, &std_safe).map_err(Into::into)
        }
    }
}

impl MlxLogMelExtractor {
    /// Get the precomputed window array.
    pub fn window(&self) -> &Array {
        &self.window
    }

    /// Get the precomputed mel filterbank.
    pub fn mel_filterbank(&self) -> &Array {
        &self.mel_filterbank
    }
}

/// Generate Hann window matching numpy: np.hanning(n+1)[:-1]
fn generate_hann_window(size: usize) -> Result<Array> {
    use std::f32::consts::PI;

    let mut window = Vec::with_capacity(size);
    // numpy's hanning(n+1) uses formula: 0.5 - 0.5 * cos(2*pi*i/(n))
    // where n = size (not size-1)
    for i in 0..size {
        let val = 0.5 - 0.5 * (2.0 * PI * i as f32 / size as f32).cos();
        window.push(val);
    }

    Ok(Array::from_slice(&window, &[size as i32]))
}

/// Build mel filterbank with Slaney normalization (matching librosa).
fn build_slaney_mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) -> Result<Array> {
    let n_freqs = n_fft / 2 + 1;

    // Mel scale conversion (Slaney: linear below 1000 Hz, log above)
    fn hz_to_mel(hz: f32) -> f32 {
        const F_SP: f32 = 200.0 / 3.0; // ~66.67
        const MIN_LOG_HZ: f32 = 1000.0;
        const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP; // 15.0
        const LOGSTEP: f32 = 0.068751777; // ln(6.4) / 27.0

        if hz >= MIN_LOG_HZ {
            MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / LOGSTEP
        } else {
            hz / F_SP
        }
    }

    fn mel_to_hz(mel: f32) -> f32 {
        const F_SP: f32 = 200.0 / 3.0;
        const MIN_LOG_HZ: f32 = 1000.0;
        const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
        const LOGSTEP: f32 = 0.068751777;

        if mel >= MIN_LOG_MEL {
            MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * LOGSTEP).exp()
        } else {
            mel * F_SP
        }
    }

    // FFT bin frequencies
    let fft_freqs: Vec<f32> = (0..n_freqs)
        .map(|i| i as f32 * sample_rate as f32 / n_fft as f32)
        .collect();

    // Mel bin edges
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mel_points: Vec<f32> = (0..=n_mels + 1)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32))
        .collect();

    // Build triangular filterbank with Slaney normalization
    let mut filterbank = vec![0.0f32; n_mels * n_freqs];

    for m in 0..n_mels {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];

        // Slaney normalization factor: 2 / (f_right - f_left)
        let enorm = 2.0 / (f_right - f_left);

        for (k, &freq) in fft_freqs.iter().enumerate() {
            let weight = if freq >= f_left && freq <= f_center {
                // Rising slope
                (freq - f_left) / (f_center - f_left)
            } else if freq > f_center && freq <= f_right {
                // Falling slope
                (f_right - freq) / (f_right - f_center)
            } else {
                0.0
            };

            filterbank[m * n_freqs + k] = weight * enorm;
        }
    }

    Ok(Array::from_slice(&filterbank, &[n_mels as i32, n_freqs as i32]))
}
