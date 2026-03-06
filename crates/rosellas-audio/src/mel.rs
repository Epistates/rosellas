use mlx_rs::{Array, Dtype};
use rosellas_core::{Error, PreprocessConfig, Result};
use rustfft::{num_complex::Complex32, FftPlanner};

use crate::window::WindowFunction;

#[derive(Debug, Clone)]
pub struct LogMelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_mels: usize,
    pub f_min: f32,
    pub f_max: f32,
    pub preemph: Option<f32>,
    pub mag_power: f32,
    pub normalize: NormalizeMode,
    pub window: WindowFunction,
    pub pad_to: usize,
    pub pad_value: f32,
    pub dither: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizeMode {
    None,
    Global,
    PerFeature,
}

impl From<&str> for NormalizeMode {
    fn from(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "per_feature" => Self::PerFeature,
            "global" => Self::Global,
            _ => Self::None,
        }
    }
}

impl From<&PreprocessConfig> for LogMelConfig {
    fn from(cfg: &PreprocessConfig) -> Self {
        Self {
            sample_rate: cfg.sample_rate,
            n_fft: cfg.n_fft,
            hop_length: cfg.hop_samples(),
            win_length: cfg.window_samples(),
            n_mels: cfg.features,
            f_min: 0.0,
            f_max: cfg.sample_rate as f32 / 2.0,
            preemph: cfg.preemph,
            mag_power: cfg.mag_power,
            normalize: NormalizeMode::from(cfg.normalize.as_str()),
            window: WindowFunction::from_str(&cfg.window),
            pad_to: cfg.pad_to,
            pad_value: cfg.pad_value,
            dither: cfg.dither,
        }
    }
}

pub struct LogMelExtractor {
    config: LogMelConfig,
    window: Vec<f32>,
    mel_filterbank: Vec<Vec<f32>>,
}

impl LogMelExtractor {
    pub fn new(config: LogMelConfig) -> Self {
        let window = config.window.generate(config.win_length);
        let mel_filterbank = build_mel_filterbank(
            config.sample_rate,
            config.n_fft,
            config.n_mels,
            config.f_min,
            config.f_max,
        );

        Self {
            config,
            window,
            mel_filterbank,
        }
    }

    pub fn extract(&self, audio: &[f32], dtype: Dtype) -> Result<Array> {
        let cfg = &self.config;

        if audio.is_empty() {
            return Err(Error::audio("Empty audio input"));
        }

        // Apply pre-emphasis
        let audio = self.apply_preemphasis(audio);

        // Pad to minimum length if specified
        let audio = self.apply_padding(audio);

        // Reflect-pad for STFT centering
        let padded = self.reflect_pad(&audio, cfg.n_fft / 2);

        // Compute STFT frames
        let mel_frames = self.compute_mel_frames(&padded)?;

        if mel_frames.is_empty() {
            return Err(Error::audio(
                "Audio too short for STFT with given parameters",
            ));
        }

        // Apply normalization
        let mel_frames = self.normalize(mel_frames);

        // Convert to MLX array [1, frames, features]
        let n_frames = mel_frames.len();
        let n_mels = cfg.n_mels;

        let flat: Vec<f32> = mel_frames.into_iter().flatten().collect();
        let array = Array::from_slice(&flat, &[n_frames as i32, n_mels as i32])
            .expand_dims(0)?
            .as_dtype(dtype)?;

        Ok(array)
    }

    fn apply_preemphasis(&self, audio: &[f32]) -> Vec<f32> {
        match self.config.preemph {
            Some(coeff) if coeff > 0.0 => {
                let mut out = Vec::with_capacity(audio.len());
                out.push(audio[0]);
                for i in 1..audio.len() {
                    out.push(audio[i] - coeff * audio[i - 1]);
                }
                out
            }
            _ => audio.to_vec(),
        }
    }

    fn apply_padding(&self, audio: Vec<f32>) -> Vec<f32> {
        let cfg = &self.config;
        if cfg.pad_to > 0 && audio.len() < cfg.pad_to {
            let mut padded = audio;
            padded.resize(cfg.pad_to, cfg.pad_value);
            padded
        } else {
            audio
        }
    }

    fn reflect_pad(&self, audio: &[f32], pad: usize) -> Vec<f32> {
        let mut padded = Vec::with_capacity(audio.len() + 2 * pad);

        // Reflect prefix: audio[pad..1] reversed
        for i in (1..=pad).rev() {
            let idx = i.min(audio.len().saturating_sub(1));
            padded.push(audio[idx]);
        }

        // Original audio
        padded.extend_from_slice(audio);

        // Reflect suffix
        for i in 0..pad {
            let idx = audio.len().saturating_sub(2 + i).max(0);
            padded.push(audio[idx]);
        }

        padded
    }

    fn compute_mel_frames(&self, padded: &[f32]) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.config;
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(cfg.n_fft);

        let mut mel_frames = Vec::new();
        let power_len = cfg.n_fft / 2 + 1;
        let mut max_mel_before_log: f32 = 0.0;
        let mut max_power: f32 = 0.0;

        let mut pos = 0;
        while pos + cfg.win_length <= padded.len() {
            let frame = &padded[pos..pos + cfg.win_length];

            // Apply window and prepare FFT input
            let mut input: Vec<Complex32> = frame
                .iter()
                .zip(self.window.iter())
                .map(|(s, w)| Complex32::new(s * w, 0.0))
                .collect();

            // Zero-pad to n_fft
            input.resize(cfg.n_fft, Complex32::new(0.0, 0.0));

            // Compute FFT
            fft.process(&mut input);

            // Compute power spectrum using L1 norm (|real| + |imag|) to match Python/librosa
            // Python does: abs = mx.abs(mx.view(x, dtype)); x = abs[::2] + abs[1::2]
            // This is the L1 norm, then raised to mag_power
            let power_spec: Vec<f32> = input
                .iter()
                .take(power_len)
                .map(|c| {
                    // L1 norm: |real| + |imag|
                    let l1_mag = c.re.abs() + c.im.abs();
                    if cfg.mag_power == 1.0 {
                        l1_mag
                    } else {
                        l1_mag.powf(cfg.mag_power)
                    }
                })
                .collect();

            // Track max power
            for &p in &power_spec {
                if p > max_power {
                    max_power = p;
                }
            }

            // Apply mel filterbank and log
            let mut mel_vec = vec![0.0f32; cfg.n_mels];
            for (m, fb_row) in self.mel_filterbank.iter().enumerate() {
                let mut acc = 0.0;
                for (w, p) in fb_row.iter().zip(power_spec.iter()) {
                    acc += w * p;
                }
                mel_vec[m] = (acc + 5.96e-8).ln(); // NeMo's log zero guard (2^-24)
            }

            // Track max mel_before_log
            for fb_row in self.mel_filterbank.iter() {
                let acc: f32 = fb_row.iter().zip(power_spec.iter()).map(|(w, p)| w * p).sum();
                if acc > max_mel_before_log {
                    max_mel_before_log = acc;
                }
            }

            mel_frames.push(mel_vec);
            pos += cfg.hop_length;
        }

        Ok(mel_frames)
    }

    fn normalize(&self, mut frames: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let n_frames = frames.len();
        let n_mels = self.config.n_mels;

        match self.config.normalize {
            NormalizeMode::PerFeature => {
                for feat in 0..n_mels {
                    let mean: f32 =
                        frames.iter().map(|f| f[feat]).sum::<f32>() / n_frames as f32;
                    let var: f32 = frames
                        .iter()
                        .map(|f| (f[feat] - mean).powi(2))
                        .sum::<f32>()
                        / n_frames as f32;
                    let std = var.sqrt() + 1e-5;

                    for frame in frames.iter_mut() {
                        frame[feat] = (frame[feat] - mean) / std;
                    }
                }
            }
            NormalizeMode::Global => {
                let total = n_frames * n_mels;
                let mean: f32 =
                    frames.iter().flat_map(|f| f.iter()).sum::<f32>() / total as f32;
                let var: f32 = frames
                    .iter()
                    .flat_map(|f| f.iter())
                    .map(|v| (v - mean).powi(2))
                    .sum::<f32>()
                    / total as f32;
                let std = var.sqrt() + 1e-5;

                for frame in frames.iter_mut() {
                    for v in frame.iter_mut() {
                        *v = (*v - mean) / std;
                    }
                }
            }
            NormalizeMode::None => {}
        }

        frames
    }
}

/// Convert Hz to mel using Slaney's formula (librosa default)
/// Linear below 1000 Hz, logarithmic above
fn hz_to_mel(freq: f32) -> f32 {
    const F_MIN: f32 = 0.0;
    const F_SP: f32 = 200.0 / 3.0; // 66.667 Hz per mel below 1000 Hz
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = (MIN_LOG_HZ - F_MIN) / F_SP; // 15.0 mel
    const LOGSTEP: f32 = 0.068751777; // log(6.4) / 27.0

    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + ((freq / MIN_LOG_HZ).ln() / LOGSTEP)
    } else {
        (freq - F_MIN) / F_SP
    }
}

/// Convert mel to Hz using Slaney's formula (librosa default)
fn mel_to_hz(mel: f32) -> f32 {
    const F_MIN: f32 = 0.0;
    const F_SP: f32 = 200.0 / 3.0; // 66.667 Hz per mel below 1000 Hz
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = (MIN_LOG_HZ - F_MIN) / F_SP; // 15.0 mel
    const LOGSTEP: f32 = 0.068751777; // log(6.4) / 27.0

    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * LOGSTEP).exp()
    } else {
        F_MIN + F_SP * mel
    }
}

/// Build mel filterbank matching librosa's implementation with slaney normalization
pub fn build_mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) -> Vec<Vec<f32>> {
    let n_fft_bins = n_fft / 2 + 1;

    // FFT frequencies (librosa style: linearly spaced from 0 to sr/2)
    let fft_freqs: Vec<f32> = (0..n_fft_bins)
        .map(|i| i as f32 * sample_rate as f32 / n_fft as f32)
        .collect();

    // Mel points: n_mels + 2 points linearly spaced in mel domain
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mel_points: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32)
        .collect();

    // Convert mel points back to Hz
    let hz_points: Vec<f32> = mel_points.iter().map(|m| mel_to_hz(*m)).collect();

    // Build triangular filterbank (librosa style with linear interpolation)
    let mut filterbank = vec![vec![0.0f32; n_fft_bins]; n_mels];

    for m in 0..n_mels {
        let f_left = hz_points[m];
        let f_center = hz_points[m + 1];
        let f_right = hz_points[m + 2];

        for (k, &freq) in fft_freqs.iter().enumerate() {
            if freq >= f_left && freq < f_center {
                // Rising slope
                filterbank[m][k] = (freq - f_left) / (f_center - f_left);
            } else if freq >= f_center && freq <= f_right {
                // Falling slope
                filterbank[m][k] = (f_right - freq) / (f_right - f_center);
            }
        }
    }

    // Apply slaney normalization: divide each filter by its bandwidth
    // This normalizes filters to have equal energy regardless of bandwidth
    for m in 0..n_mels {
        let f_left = hz_points[m];
        let f_right = hz_points[m + 2];
        let enorm = 2.0 / (f_right - f_left);

        for val in filterbank[m].iter_mut() {
            *val *= enorm;
        }
    }

    filterbank
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hz_to_mel_conversion() {
        // Slaney scale: 1000 Hz = 15 mel (linear below 1000 Hz)
        let mel = hz_to_mel(1000.0);
        assert!((mel - 15.0).abs() < 0.1);

        // Round-trip
        let hz = mel_to_hz(mel);
        assert!((hz - 1000.0).abs() < 1.0);

        // Test above 1000 Hz (logarithmic region)
        let mel_2000 = hz_to_mel(2000.0);
        let hz_back = mel_to_hz(mel_2000);
        assert!((hz_back - 2000.0).abs() < 1.0);
    }

    #[test]
    fn test_mel_filterbank_shape() {
        let fb = build_mel_filterbank(16000, 512, 80, 0.0, 8000.0);
        assert_eq!(fb.len(), 80);
        assert_eq!(fb[0].len(), 257); // 512/2 + 1
    }

    #[test]
    fn test_fft_normalization() {
        use rustfft::{num_complex::Complex32, FftPlanner};
        use std::f32::consts::PI;

        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(8);

        // Impulse test: FFT of [1,0,0,0,0,0,0,0] should be all 1s
        let mut input: Vec<Complex32> = vec![
            Complex32::new(1.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
        ];
        fft.process(&mut input);

        eprintln!("rustfft FFT of impulse:");
        for (i, c) in input.iter().take(5).enumerate() {
            let l1 = c.re.abs() + c.im.abs();
            eprintln!("  [{}]: re={:.4}, im={:.4}, L1={:.4}", i, c.re, c.im, l1);
        }

        // MLX/numpy: impulse FFT gives all 1s
        // rustfft should match
        assert!((input[0].re - 1.0).abs() < 0.001);

        // Sine test
        let mut input: Vec<Complex32> = (0..8)
            .map(|i| Complex32::new((2.0 * PI * i as f32 / 8.0).sin(), 0.0))
            .collect();
        fft.process(&mut input);

        eprintln!("\nrustfft FFT of sine:");
        for (i, c) in input.iter().take(5).enumerate() {
            let l1 = c.re.abs() + c.im.abs();
            eprintln!("  [{}]: re={:.4}, im={:.4}, L1={:.4}", i, c.re, c.im, l1);
        }

        // MLX/numpy: sine FFT gives bin 1 = -4j
        // Check L1 norm of bin 1 is 4
        let l1_bin1 = input[1].re.abs() + input[1].im.abs();
        eprintln!("L1 of bin 1: {}", l1_bin1);
        assert!((l1_bin1 - 4.0).abs() < 0.01);
    }
}
