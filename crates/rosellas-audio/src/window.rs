use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFunction {
    Hann,
    Hamming,
    Blackman,
    Bartlett,
}

impl WindowFunction {
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "hann" | "hanning" => Self::Hann,
            "hamming" => Self::Hamming,
            "blackman" => Self::Blackman,
            "bartlett" => Self::Bartlett,
            _ => Self::Hann,
        }
    }

    pub fn generate(&self, size: usize) -> Vec<f32> {
        match self {
            Self::Hann => hann_window(size),
            Self::Hamming => hamming_window(size),
            Self::Blackman => blackman_window(size),
            Self::Bartlett => bartlett_window(size),
        }
    }
}

fn hann_window(size: usize) -> Vec<f32> {
    (0..size)
        .map(|i| {
            let phase = TAU * i as f32 / size as f32;
            0.5 * (1.0 - phase.cos())
        })
        .collect()
}

fn hamming_window(size: usize) -> Vec<f32> {
    (0..size)
        .map(|i| {
            let phase = TAU * i as f32 / size as f32;
            0.54 - 0.46 * phase.cos()
        })
        .collect()
}

fn blackman_window(size: usize) -> Vec<f32> {
    const A0: f32 = 0.42;
    const A1: f32 = 0.5;
    const A2: f32 = 0.08;

    (0..size)
        .map(|i| {
            let phase = TAU * i as f32 / size as f32;
            A0 - A1 * phase.cos() + A2 * (2.0 * phase).cos()
        })
        .collect()
}

fn bartlett_window(size: usize) -> Vec<f32> {
    let half = (size - 1) as f32 / 2.0;
    (0..size)
        .map(|i| {
            let n = i as f32;
            if n <= half {
                n / half
            } else {
                (size as f32 - 1.0 - n) / half
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_window() {
        let window = hann_window(4);
        assert!((window[0] - 0.0).abs() < 1e-6);
        assert!((window[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_window_from_str() {
        assert_eq!(WindowFunction::from_str("hann"), WindowFunction::Hann);
        assert_eq!(WindowFunction::from_str("HAMMING"), WindowFunction::Hamming);
        assert_eq!(WindowFunction::from_str("unknown"), WindowFunction::Hann);
    }
}
