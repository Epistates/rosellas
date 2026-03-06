//! MLX-native mel spectrogram extractor that matches parakeet-mlx exactly.
//!
//! This implementation uses mlx-rs operations for all computations to ensure
//! numerical parity with the Python reference implementation.

use mlx_rs::{
    Array, Dtype, fft, ops,
    ops::indexing::{IndexOp, IntoStrideBy},
};
use rosellas_core::{PreprocessConfig, Result};

/// Magnitude computation mode for spectrogram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MagnitudeMode {
    /// L1 magnitude: |real| + |imag| (used by parakeet-mlx/TDT models)
    #[default]
    L1,
    /// L2 magnitude: sqrt(real² + imag²) (standard, used by NeMo/RNNT models)
    L2,
}

/// MLX-native log mel spectrogram extractor.
///
/// Uses the same operations as Python's parakeet-mlx:
/// - mx.fft.rfft for FFT
/// - mx.as_strided for frame extraction
/// - L1 magnitude (|real| + |imag|) or L2 magnitude (sqrt(real² + imag²))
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
    magnitude_mode: MagnitudeMode,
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

        // Center-pad window to n_fft if needed (matching librosa's behavior)
        // librosa centers the window within the n_fft frame, padding equally on both sides
        let window = if win_length < n_fft {
            let total_padding = n_fft - win_length;
            let pad_left = total_padding / 2;
            let pad_right = total_padding - pad_left;
            let zeros_left = Array::zeros::<f32>(&[pad_left as i32])?;
            let zeros_right = Array::zeros::<f32>(&[pad_right as i32])?;
            ops::concatenate_axis(&[&zeros_left, &window, &zeros_right], 0)?
        } else {
            window
        };

        // Generate mel filterbank using librosa-compatible Slaney normalization
        let mel_filterbank = build_slaney_mel_filterbank(
            sample_rate,
            n_fft,
            n_mels,
            0.0,                      // f_min
            sample_rate as f32 / 2.0, // f_max
        )?;

        // Parse magnitude mode from config
        let magnitude_mode = match config.magnitude_mode.to_uppercase().as_str() {
            "L2" => MagnitudeMode::L2,
            _ => MagnitudeMode::L1, // Default to L1 for backward compatibility
        };

        Ok(Self {
            sample_rate,
            n_fft,
            hop_length,
            win_length,
            n_mels,
            preemph: config.preemph,
            mag_power: config.mag_power,
            normalize_mode: config.normalize.clone(),
            magnitude_mode,
            window,
            mel_filterbank,
        })
    }

    /// Set the magnitude computation mode.
    ///
    /// - `L1`: |real| + |imag| (used by parakeet-mlx TDT models)
    /// - `L2`: sqrt(real² + imag²) (standard, used by NeMo RNNT models)
    pub fn with_magnitude_mode(mut self, mode: MagnitudeMode) -> Self {
        self.magnitude_mode = mode;
        self
    }

    /// Set the magnitude computation mode (mutable reference version).
    pub fn set_magnitude_mode(&mut self, mode: MagnitudeMode) {
        self.magnitude_mode = mode;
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

        // Zero pad for STFT centering (matches NeMo's center=True, pad_mode="constant")
        let padding = self.n_fft / 2;
        x = self.zero_pad(&x, padding)?;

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

        // Compute magnitude based on mode
        let magnitude = match self.magnitude_mode {
            MagnitudeMode::L1 => {
                // L1 magnitude: |real| + |imag|
                // Python: mx.abs(mx.view(x, float32))[::2] + mx.abs(mx.view(x, float32))[1::2]
                self.l1_magnitude(&fft_out)?
            }
            MagnitudeMode::L2 => {
                // L2 magnitude: sqrt(real² + imag²) (standard, used by NeMo)
                // Python: torch.sqrt(x.pow(2).sum(-1))
                self.l2_magnitude(&fft_out)?
            }
        };

        // Apply power (typically 2.0 for power spectrum)
        let power_spec = if (self.mag_power - 1.0).abs() > 1e-6 {
            ops::power(&magnitude, &Array::from_f32(self.mag_power))?
        } else {
            magnitude
        };

        // Apply mel filterbank: [n_mels, n_fft/2+1] @ [n_fft/2+1, num_frames]
        // Python does: matmul(filterbank, power_spec.T)
        let power_t = power_spec.transpose_axes(&[1, 0])?; // [257, num_frames]

        // Force power_t to be contiguous before matmul using flatten + reshape.
        // MLX transpose creates a view; ops::add(x, 0.0) does NOT correctly handle non-contiguous arrays!
        let power_t_shape = power_t.shape();
        let power_t = power_t.flatten(None, None)?.reshape(&power_t_shape)?;

        let mel = ops::matmul(&self.mel_filterbank, &power_t)?; // [128, num_frames]

        // Log transform with floor guard to prevent log(0).
        // NeMo uses 2^-24 ≈ 5.96e-8 as log_zero_guard_value.
        // log(2^-24) = -16.6355
        let floor_guard: f32 = 5.96e-8; // 2^-24
        let noise_floor: f32 = 1e-9; // Threshold for numerical noise

        // Create a mask for values >= noise_floor (keep them), otherwise 0
        let threshold_mask = mel.ge(&Array::from_f32(noise_floor))?;
        let mel_thresholded = ops::multiply(&mel, &threshold_mask.as_dtype(mel.dtype())?)?;
        let mel_with_guard = ops::add(&mel_thresholded, &Array::from_f32(floor_guard))?;
        let log_mel = ops::log(&mel_with_guard)?;

        // Normalize (per-feature or global)
        let normalized = self.normalize(&log_mel)?;

        // Transpose to [num_frames, n_mels] and add batch dimension
        let output = normalized.transpose_axes(&[1, 0])?; // [num_frames, 128]

        // IMPORTANT: Make contiguous after transpose. MLX transpose creates a view with
        // different strides, and as_slice() returns data in memory order, not logical order.
        // Neither deep_clone() nor flatten+reshape handle non-contiguous arrays correctly.
        // We must explicitly copy data respecting the logical stride order.
        let output = {
            mlx_rs::transforms::eval([&output])?;
            let shape = output.shape();
            let strides = output.strides();
            let raw_data: Vec<f32> = output.as_slice().to_vec();

            let num_frames = shape[0] as usize;
            let n_mels = shape[1] as usize;
            let stride0 = strides[0] as usize;
            let stride1 = strides[1] as usize;

            // Copy data in logical order: output[i, j] = raw_data[i*stride0 + j*stride1]
            let mut contiguous_data = Vec::with_capacity(num_frames * n_mels);
            for i in 0..num_frames {
                for j in 0..n_mels {
                    let idx = i * stride0 + j * stride1;
                    contiguous_data.push(raw_data[idx]);
                }
            }

            Array::from_slice(&contiguous_data, shape)
        };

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

        // Zero pad for STFT centering (matches NeMo's center=True, pad_mode="constant")
        let padding = self.n_fft / 2;
        x = self.zero_pad(&x, padding)?;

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

        // Compute magnitude based on mode
        let magnitude = match self.magnitude_mode {
            MagnitudeMode::L1 => self.l1_magnitude(&fft_out)?,
            MagnitudeMode::L2 => self.l2_magnitude(&fft_out)?,
        };

        // Apply power
        let power_spec = if (self.mag_power - 1.0).abs() > 1e-6 {
            ops::power(&magnitude, &Array::from_f32(self.mag_power))?
        } else {
            magnitude
        };

        // Apply mel filterbank
        let power_t = power_spec.transpose_axes(&[1, 0])?;
        let mel = ops::matmul(&self.mel_filterbank, &power_t)?;

        // Log transform with NeMo's log zero guard (2^-24 ≈ 5.96e-8)
        let log_mel = ops::log(&ops::add(&mel, &Array::from_f32(5.96e-8))?)?;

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
    #[allow(dead_code)]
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

    /// Zero pad the signal (constant padding with zeros).
    /// This matches NeMo's center=True, pad_mode="constant" behavior.
    fn zero_pad(&self, x: &Array, padding: usize) -> Result<Array> {
        let prefix = Array::zeros::<f32>(&[padding as i32])?;
        let suffix = Array::zeros::<f32>(&[padding as i32])?;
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
        let new_shape: Vec<i32> = shape
            .iter()
            .take(shape.len() - 1)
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

    /// Compute L2 magnitude of complex array.
    ///
    /// Standard magnitude: sqrt(real² + imag²)
    /// NeMo: x = torch.sqrt(x.pow(2).sum(-1))
    fn l2_magnitude(&self, complex_arr: &Array) -> Result<Array> {
        // View complex array as float32 (doubles the last dimension)
        let shape = complex_arr.shape();
        let new_shape: Vec<i32> = shape
            .iter()
            .take(shape.len() - 1)
            .cloned()
            .chain(std::iter::once(shape[shape.len() - 1] * 2))
            .collect();

        let as_float = complex_arr.view_dtype(Dtype::Float32)?;
        let as_float = as_float.reshape(&new_shape)?;

        // Get real (even indices) and imag (odd indices)
        let reals = as_float.index((.., (..).stride_by(2)));
        let imags = as_float.index((.., (1..).stride_by(2)));

        // Compute sqrt(real² + imag²)
        let real_sq = ops::power(&reals, &Array::from_f32(2.0))?;
        let imag_sq = ops::power(&imags, &Array::from_f32(2.0))?;
        let sum_sq = ops::add(&real_sq, &imag_sq)?;
        ops::sqrt(&sum_sq).map_err(Into::into)
    }

    /// Normalize mel spectrogram.
    fn normalize(&self, x: &Array) -> Result<Array> {
        match self.normalize_mode.as_str() {
            "none" | "NA" | "" => {
                // No normalization - return input unchanged
                Ok(x.clone())
            }
            "per_feature" => {
                // Per-feature: normalize each mel bin across time
                // x shape: [128, num_frames]
                let epsilon = Array::from_f32(1e-5);
                let mean = x.mean_axis(1, true)?; // [128, 1]
                let std = ops::std_axis(x, 1, Some(true), None)?; // [128, 1]
                let centered = ops::subtract(x, &mean)?;
                let std_safe = ops::add(&std, &epsilon)?;
                ops::divide(&centered, &std_safe).map_err(Into::into)
            }
            _ => {
                // Global normalization (default for "global" and unrecognized modes)
                let epsilon = Array::from_f32(1e-5);
                let mean = x.mean(None)?;
                let std = ops::std(x, None, None)?;
                let centered = ops::subtract(x, &mean)?;
                let std_safe = ops::add(&std, &epsilon)?;
                ops::divide(&centered, &std_safe).map_err(Into::into)
            }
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

    Ok(Array::from_slice(
        &filterbank,
        &[n_mels as i32, n_freqs as i32],
    ))
}
