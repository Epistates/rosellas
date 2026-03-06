#![allow(clippy::excessive_precision)]
//! Voice Activity Detection (VAD) using TEN VAD.
//!
//! This module provides voice activity detection for streaming ASR, helping to:
//! - Detect speech vs silence to avoid processing dead air
//! - Eliminate hallucinations during silence
//! - Provide speech state events for UI feedback
//!
//! # Example
//!
//! ```ignore
//! use rosellas_audio::vad::{VadProcessor, VadConfig, VadEvent};
//!
//! let mut vad = VadProcessor::new(VadConfig::default())?;
//!
//! // Process audio chunks (16kHz, f32 samples)
//! let event = vad.process(&audio_samples);
//! match event {
//!     VadEvent::SpeechStart => println!("Speech started"),
//!     VadEvent::Speaking { probability } => println!("Speaking: {probability:.2}"),
//!     VadEvent::SpeechEnd => println!("Speech ended"),
//!     VadEvent::Silent => println!("Silence"),
//! }
//! ```

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::sync::Arc;

use ndarray::{Array1, Array2, Axis};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::TensorRef;
use rustfft::{Fft, FftPlanner, num_complex::Complex32};

use rosellas_core::Result;

// TEN VAD constants
const TARGET_SAMPLE_RATE: u32 = 16000;
const FFT_SIZE: usize = 1024;
const WINDOW_SIZE: usize = 768;
const MEL_FILTER_BANK_NUM: usize = 40;
const FEATURE_LEN: usize = MEL_FILTER_BANK_NUM + 1; // 40 mel + 1 pitch
const CONTEXT_WINDOW_LEN: usize = 3;
const MODEL_HIDDEN_DIM: usize = 64;
const MODEL_IO_NUM: usize = 5;
const EPS: f32 = 1e-20;
const PRE_EMPHASIS_COEFF: f32 = 0.97;

/// Embedded TEN VAD ONNX model (~315KB)
static MODEL_BYTES: &[u8] = include_bytes!("../models/ten-vad.onnx");

/// Feature normalization means (from TEN VAD training)
#[rustfmt::skip]
const FEATURE_MEANS: [f32; 41] = [
    -8.198236465454e+00, -6.265716552734e+00, -5.483818531036e+00,
    -4.758691310883e+00, -4.417088985443e+00, -4.142892837524e+00,
    -3.912850379944e+00, -3.845927953720e+00, -3.657090425491e+00,
    -3.723418712616e+00, -3.876134157181e+00, -3.843890905380e+00,
    -3.690405130386e+00, -3.756065845490e+00, -3.698696136475e+00,
    -3.650463104248e+00, -3.700468778610e+00, -3.567321300507e+00,
    -3.498900175095e+00, -3.477807044983e+00, -3.458816051483e+00,
    -3.444923877716e+00, -3.401328563690e+00, -3.306261301041e+00,
    -3.278556823730e+00, -3.233250856400e+00, -3.198616027832e+00,
    -3.204526424408e+00, -3.208798646927e+00, -3.257838010788e+00,
    -3.381376743317e+00, -3.534021377563e+00, -3.640867948532e+00,
    -3.726858854294e+00, -3.773730993271e+00, -3.804667234421e+00,
    -3.832901000977e+00, -3.871120452881e+00, -3.990592956543e+00,
    -4.480289459229e+00, 9.235690307617e+01
];

/// Feature normalization stds (from TEN VAD training)
#[rustfmt::skip]
const FEATURE_STDS: [f32; 41] = [
    5.166063785553e+00, 4.977209568024e+00, 4.698895931244e+00,
    4.630621433258e+00, 4.634347915649e+00, 4.641156196594e+00,
    4.640676498413e+00, 4.666367053986e+00, 4.650534629822e+00,
    4.640020847321e+00, 4.637400150299e+00, 4.620099067688e+00,
    4.596316337585e+00, 4.562654972076e+00, 4.554360389709e+00,
    4.566910743713e+00, 4.562489986420e+00, 4.562412738800e+00,
    4.585299491882e+00, 4.600179672241e+00, 4.592845916748e+00,
    4.585922718048e+00, 4.583496570587e+00, 4.626092910767e+00,
    4.626957893372e+00, 4.626289367676e+00, 4.637005805969e+00,
    4.683015823364e+00, 4.726813793182e+00, 4.734289646149e+00,
    4.753227233887e+00, 4.849722862244e+00, 4.869434833527e+00,
    4.884482860565e+00, 4.921327114105e+00, 4.959212303162e+00,
    4.996619224548e+00, 5.044823646545e+00, 5.072216987610e+00,
    5.096439361572e+00, 1.152136917114e+02
];

/// VAD configuration.
#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Speech probability threshold (0.0-1.0).
    /// Higher = more aggressive filtering (fewer false positives).
    /// Default: 0.5
    pub threshold: f32,

    /// Minimum consecutive speech frames before triggering SpeechStart.
    /// At 16kHz with 256-sample frames (16ms), 250ms = ~16 frames.
    /// Default: 250ms
    pub min_speech_ms: u32,

    /// Minimum consecutive silence frames before triggering SpeechEnd.
    /// Default: 500ms
    pub min_silence_ms: u32,

    /// Frame size in samples for VAD processing.
    /// TEN VAD uses 256 samples at 16kHz (16ms per frame).
    /// Default: 256
    pub frame_size: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_speech_ms: 250,
            min_silence_ms: 500,
            frame_size: 256,
        }
    }
}

impl VadConfig {
    /// Sensitive preset - detects more speech, may have more false positives.
    pub fn sensitive() -> Self {
        Self {
            threshold: 0.3,
            min_speech_ms: 150,
            min_silence_ms: 300,
            frame_size: 256,
        }
    }

    /// Aggressive preset - filters more noise, may miss quiet speech.
    pub fn aggressive() -> Self {
        Self {
            threshold: 0.7,
            min_speech_ms: 300,
            min_silence_ms: 800,
            frame_size: 256,
        }
    }
}

/// VAD state machine state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    /// Currently detecting speech.
    Speaking,
    /// Currently silent.
    Silent,
}

/// VAD event returned after processing audio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadEvent {
    /// Speech just started (transition from Silent to Speaking).
    SpeechStart,
    /// Currently speaking with given probability.
    Speaking {
        /// Speech probability (0.0-1.0).
        probability: f32,
    },
    /// Speech just ended (transition from Speaking to Silent).
    SpeechEnd,
    /// Currently silent.
    Silent,
}

impl VadEvent {
    /// Returns true if currently speaking (either SpeechStart or Speaking).
    pub fn is_speech(&self) -> bool {
        matches!(self, VadEvent::SpeechStart | VadEvent::Speaking { .. })
    }

    /// Returns true if currently silent (either SpeechEnd or Silent).
    pub fn is_silent(&self) -> bool {
        matches!(self, VadEvent::SpeechEnd | VadEvent::Silent)
    }
}

/// Voice Activity Detection processor using TEN VAD.
///
/// Processes audio in real-time and returns speech detection events.
pub struct VadProcessor {
    // Configuration
    config: VadConfig,

    // ONNX session
    session: Session,

    // Model state
    hidden_states: Vec<Array2<f32>>,
    feature_buffer: Array2<f32>,
    pre_emphasis_prev: f32,

    // Signal processing
    mel_filters: Array2<f32>,
    window: Array1<f32>,
    fft_instance: Arc<dyn Fft<f32>>,
    fft_buffer: Vec<Complex32>,

    // Audio buffering (for handling arbitrary input sizes)
    sample_buffer: VecDeque<f32>,

    // State machine
    state: VadState,
    speech_frame_count: u32,
    silence_frame_count: u32,

    // Timing (frames needed for min durations)
    min_speech_frames: u32,
    min_silence_frames: u32,
}

impl VadProcessor {
    /// Create a new VAD processor with the given configuration.
    pub fn new(config: VadConfig) -> Result<Self> {
        // Create ONNX session from embedded model
        let session = Session::builder()
            .map_err(|e| rosellas_core::Error::model(format!("VAD session builder: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| rosellas_core::Error::model(format!("VAD optimization: {e}")))?
            .with_intra_threads(1)
            .map_err(|e| rosellas_core::Error::model(format!("VAD intra threads: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| rosellas_core::Error::model(format!("VAD inter threads: {e}")))?
            .commit_from_memory(MODEL_BYTES)
            .map_err(|e| rosellas_core::Error::model(format!("VAD model load: {e}")))?;

        // Initialize hidden states
        let mut hidden_states = Vec::with_capacity(MODEL_IO_NUM - 1);
        for _ in 0..MODEL_IO_NUM - 1 {
            hidden_states.push(Array2::zeros((1, MODEL_HIDDEN_DIM)));
        }

        // Initialize feature buffer
        let feature_buffer = Array2::zeros((CONTEXT_WINDOW_LEN, FEATURE_LEN));

        // Generate mel filter bank
        let mel_filters = Self::generate_mel_filters();

        // Generate Hann window
        let window = Self::generate_hann_window();

        // Create FFT planner
        let mut fft_planner = FftPlanner::new();
        let fft_instance = fft_planner.plan_fft_forward(FFT_SIZE);
        let fft_buffer = vec![Complex32::new(0.0, 0.0); FFT_SIZE];

        // Calculate frame counts for min durations
        // Frame duration = frame_size / sample_rate = 256 / 16000 = 16ms
        let frame_duration_ms = (config.frame_size as f32 / TARGET_SAMPLE_RATE as f32) * 1000.0;
        let min_speech_frames = (config.min_speech_ms as f32 / frame_duration_ms).ceil() as u32;
        let min_silence_frames = (config.min_silence_ms as f32 / frame_duration_ms).ceil() as u32;

        Ok(Self {
            config,
            session,
            hidden_states,
            feature_buffer,
            pre_emphasis_prev: 0.0,
            mel_filters,
            window,
            fft_instance,
            fft_buffer,
            sample_buffer: VecDeque::new(),
            state: VadState::Silent,
            speech_frame_count: 0,
            silence_frame_count: 0,
            min_speech_frames,
            min_silence_frames,
        })
    }

    /// Process audio samples and return VAD events.
    ///
    /// Accepts f32 samples at 16kHz. Buffers internally and returns events
    /// as frames become available.
    ///
    /// # Arguments
    /// * `samples` - Audio samples (f32, 16kHz, mono)
    ///
    /// # Returns
    /// Vector of VAD events (may be empty if not enough samples for a frame,
    /// or multiple if the input contained several frames worth of audio).
    pub fn process(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        // Add samples to buffer
        self.sample_buffer.extend(samples.iter().copied());

        let mut events = Vec::new();

        // Process all available frames
        while self.sample_buffer.len() >= self.config.frame_size {
            // Extract frame
            let frame: Vec<f32> = self.sample_buffer.drain(..self.config.frame_size).collect();

            // Get VAD probability for this frame
            let probability = self.process_frame(&frame);

            // Update state machine
            let event = self.update_state(probability);
            events.push(event);
        }

        events
    }

    /// Process audio and return the latest VAD event.
    ///
    /// Convenience method that returns only the most recent event,
    /// or None if not enough samples for a frame.
    pub fn process_latest(&mut self, samples: &[f32]) -> Option<VadEvent> {
        self.process(samples).into_iter().last()
    }

    /// Get the current VAD state.
    pub fn state(&self) -> VadState {
        self.state
    }

    /// Check if currently detecting speech.
    pub fn is_speaking(&self) -> bool {
        self.state == VadState::Speaking
    }

    /// Reset VAD state (call when starting new audio stream).
    pub fn reset(&mut self) {
        // Reset hidden states
        for hidden_state in &mut self.hidden_states {
            hidden_state.fill(0.0);
        }

        // Reset feature buffer
        self.feature_buffer.fill(0.0);

        // Reset pre-emphasis
        self.pre_emphasis_prev = 0.0;

        // Clear sample buffer
        self.sample_buffer.clear();

        // Reset state machine
        self.state = VadState::Silent;
        self.speech_frame_count = 0;
        self.silence_frame_count = 0;
    }

    /// Get the sample rate required by VAD.
    pub const fn sample_rate() -> u32 {
        TARGET_SAMPLE_RATE
    }

    // =========================================================================
    // Internal methods
    // =========================================================================

    /// Process a single frame and return speech probability.
    fn process_frame(&mut self, frame: &[f32]) -> f32 {
        // Extract features
        let features = self.extract_features(frame);

        // Update feature buffer (sliding window)
        if CONTEXT_WINDOW_LEN > 1 {
            for i in 0..CONTEXT_WINDOW_LEN - 1 {
                let src_row = self.feature_buffer.row(i + 1).to_owned();
                self.feature_buffer.row_mut(i).assign(&src_row);
            }
        }
        self.feature_buffer
            .row_mut(CONTEXT_WINDOW_LEN - 1)
            .assign(&features);

        // Prepare ONNX input
        let input_features = self.feature_buffer.view().insert_axis(Axis(0));

        let input_tensors: [SessionInputValue; MODEL_IO_NUM] = [
            SessionInputValue::from(
                TensorRef::from_array_view(input_features).expect("Failed to create input tensor"),
            ),
            SessionInputValue::from(
                TensorRef::from_array_view(self.hidden_states[0].view())
                    .expect("Failed to create hidden state 0"),
            ),
            SessionInputValue::from(
                TensorRef::from_array_view(self.hidden_states[1].view())
                    .expect("Failed to create hidden state 1"),
            ),
            SessionInputValue::from(
                TensorRef::from_array_view(self.hidden_states[2].view())
                    .expect("Failed to create hidden state 2"),
            ),
            SessionInputValue::from(
                TensorRef::from_array_view(self.hidden_states[3].view())
                    .expect("Failed to create hidden state 3"),
            ),
        ];

        let session_inputs = SessionInputs::ValueArray(input_tensors);

        // Run inference
        let outputs = self
            .session
            .run(session_inputs)
            .expect("VAD inference failed");

        // Get VAD score
        let vad_score = outputs[0]
            .try_extract_array::<f32>()
            .expect("Failed to extract VAD score")[[0, 0, 0]];

        // Update hidden states
        for i in 0..MODEL_IO_NUM - 1 {
            let output_tensor = outputs[i + 1]
                .try_extract_array::<f32>()
                .expect("Failed to extract hidden state");
            self.hidden_states[i].assign(&output_tensor);
        }

        vad_score
    }

    /// Update state machine based on probability.
    fn update_state(&mut self, probability: f32) -> VadEvent {
        let is_speech = probability >= self.config.threshold;

        match self.state {
            VadState::Silent => {
                if is_speech {
                    self.speech_frame_count += 1;
                    self.silence_frame_count = 0;

                    if self.speech_frame_count >= self.min_speech_frames {
                        self.state = VadState::Speaking;
                        VadEvent::SpeechStart
                    } else {
                        // Still waiting for min speech duration
                        VadEvent::Silent
                    }
                } else {
                    self.speech_frame_count = 0;
                    VadEvent::Silent
                }
            }
            VadState::Speaking => {
                if is_speech {
                    self.silence_frame_count = 0;
                    VadEvent::Speaking { probability }
                } else {
                    self.silence_frame_count += 1;

                    if self.silence_frame_count >= self.min_silence_frames {
                        self.state = VadState::Silent;
                        self.speech_frame_count = 0;
                        VadEvent::SpeechEnd
                    } else {
                        // Still speaking (brief pause)
                        VadEvent::Speaking { probability }
                    }
                }
            }
        }
    }

    /// Generate mel filter bank coefficients.
    fn generate_mel_filters() -> Array2<f32> {
        let n_bins = FFT_SIZE / 2 + 1;

        let low_mel = 2595.0_f32 * (1.0_f32 + 0.0_f32 / 700.0_f32).log10();
        let high_mel = 2595.0_f32 * (1.0_f32 + 8000.0_f32 / 700.0_f32).log10();

        // Create mel points
        let mut mel_points = Vec::with_capacity(MEL_FILTER_BANK_NUM + 2);
        for i in 0..=MEL_FILTER_BANK_NUM + 1 {
            let mel = low_mel + (high_mel - low_mel) * i as f32 / (MEL_FILTER_BANK_NUM + 1) as f32;
            mel_points.push(mel);
        }

        // Convert to Hz
        let hz_points: Vec<f32> = mel_points
            .iter()
            .map(|&mel| 700.0_f32 * (10.0_f32.powf(mel / 2595.0_f32) - 1.0_f32))
            .collect();

        // Convert to FFT bin indices
        let bin_points: Vec<usize> = hz_points
            .iter()
            .map(|&hz| ((FFT_SIZE + 1) as f32 * hz / 16000.0_f32).floor() as usize)
            .collect();

        // Build mel filter bank
        let mut mel_filters = Array2::zeros((MEL_FILTER_BANK_NUM, n_bins));

        for i in 0..MEL_FILTER_BANK_NUM {
            // Left slope
            for j in bin_points[i]..bin_points[i + 1] {
                if j < n_bins {
                    mel_filters[[i, j]] =
                        (j - bin_points[i]) as f32 / (bin_points[i + 1] - bin_points[i]) as f32;
                }
            }

            // Right slope
            for j in bin_points[i + 1]..bin_points[i + 2] {
                if j < n_bins {
                    mel_filters[[i, j]] = (bin_points[i + 2] - j) as f32
                        / (bin_points[i + 2] - bin_points[i + 1]) as f32;
                }
            }
        }

        mel_filters
    }

    /// Generate Hann window coefficients.
    fn generate_hann_window() -> Array1<f32> {
        let mut window = Array1::zeros(WINDOW_SIZE);
        for i in 0..WINDOW_SIZE {
            window[i] = 0.5 * (1.0 - (2.0 * PI * i as f32 / (WINDOW_SIZE - 1) as f32).cos());
        }
        window
    }

    /// Extract features from audio frame.
    fn extract_features(&mut self, audio_frame: &[f32]) -> Array1<f32> {
        // Pre-emphasis
        let emphasized = self.pre_emphasis(audio_frame);

        // Zero-padding to window size
        let mut padded = Array1::zeros(WINDOW_SIZE);
        let copy_len = emphasized.len().min(WINDOW_SIZE);
        padded
            .slice_mut(ndarray::s![..copy_len])
            .assign(&emphasized.slice(ndarray::s![..copy_len]));

        // Windowing
        let windowed = &padded * &self.window;

        // Prepare FFT buffer
        self.fft_buffer.fill(Complex32::new(0.0, 0.0));
        for i in 0..WINDOW_SIZE.min(FFT_SIZE) {
            self.fft_buffer[i] = Complex32::new(windowed[i], 0.0);
        }

        // Perform FFT
        self.fft_instance.process(&mut self.fft_buffer);

        // Compute power spectrum
        let n_bins = FFT_SIZE / 2 + 1;
        let mut power_spectrum = Array1::zeros(n_bins);
        for i in 0..n_bins {
            power_spectrum[i] = self.fft_buffer[i].norm_sqr();
        }

        // Normalize (matching TEN VAD's powerNormal = 32768^2)
        let power_normal = 32768.0_f32.powi(2);
        power_spectrum /= power_normal;

        // Mel filter bank features
        let mel_features = self.mel_filters.dot(&power_spectrum);
        let mel_features = mel_features.mapv(|x| (x + EPS).ln());

        // Pitch (hardcoded to 0 for now, matching TEN VAD)
        let pitch_freq = 0.0_f32;

        // Combine features
        let mut features = Array1::zeros(FEATURE_LEN);
        features
            .slice_mut(ndarray::s![..MEL_FILTER_BANK_NUM])
            .assign(&mel_features);
        features[MEL_FILTER_BANK_NUM] = pitch_freq;

        // Feature normalization
        for i in 0..FEATURE_LEN {
            features[i] = (features[i] - FEATURE_MEANS[i]) / (FEATURE_STDS[i] + EPS);
        }

        features
    }

    /// Pre-emphasis filtering.
    fn pre_emphasis(&mut self, audio_frame: &[f32]) -> Array1<f32> {
        if audio_frame.is_empty() {
            return Array1::zeros(0);
        }

        // TEN VAD expects i16 range, scale f32 samples
        let scale = 32768.0_f32;

        let mut emphasized = Array1::zeros(audio_frame.len());

        // First sample
        emphasized[0] = audio_frame[0] * scale - PRE_EMPHASIS_COEFF * self.pre_emphasis_prev;

        // Remaining samples
        for i in 1..audio_frame.len() {
            emphasized[i] =
                audio_frame[i] * scale - PRE_EMPHASIS_COEFF * audio_frame[i - 1] * scale;
        }

        // Update previous value
        self.pre_emphasis_prev = audio_frame[audio_frame.len() - 1] * scale;

        emphasized
    }
}

impl std::fmt::Debug for VadProcessor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VadProcessor")
            .field("config", &self.config)
            .field("state", &self.state)
            .field("speech_frame_count", &self.speech_frame_count)
            .field("silence_frame_count", &self.silence_frame_count)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;

    #[test]
    fn test_vad_config_defaults() {
        let config = VadConfig::default();
        assert_eq!(config.threshold, 0.5);
        assert_eq!(config.min_speech_ms, 250);
        assert_eq!(config.min_silence_ms, 500);
        assert_eq!(config.frame_size, 256);
    }

    #[test]
    fn test_vad_config_presets() {
        let sensitive = VadConfig::sensitive();
        assert!(sensitive.threshold < VadConfig::default().threshold);

        let aggressive = VadConfig::aggressive();
        assert!(aggressive.threshold > VadConfig::default().threshold);
    }

    #[test]
    fn test_vad_event_helpers() {
        assert!(VadEvent::SpeechStart.is_speech());
        assert!(VadEvent::Speaking { probability: 0.8 }.is_speech());
        assert!(!VadEvent::SpeechEnd.is_speech());
        assert!(!VadEvent::Silent.is_speech());

        assert!(!VadEvent::SpeechStart.is_silent());
        assert!(VadEvent::SpeechEnd.is_silent());
        assert!(VadEvent::Silent.is_silent());
    }

    #[test]
    #[serial]
    fn test_vad_processor_creation() {
        let result = VadProcessor::new(VadConfig::default());
        assert!(result.is_ok());

        let vad = result.unwrap();
        assert_eq!(vad.state(), VadState::Silent);
        assert!(!vad.is_speaking());
    }

    #[test]
    #[serial]
    fn test_vad_processor_silence() {
        let mut vad = VadProcessor::new(VadConfig::default()).unwrap();

        // Process silence
        let silence = vec![0.0_f32; 256];
        let events = vad.process(&silence);

        // Should return Silent events
        assert!(!events.is_empty());
        assert!(events.iter().all(|e| matches!(e, VadEvent::Silent)));
    }

    #[test]
    #[serial]
    fn test_vad_processor_reset() {
        let mut vad = VadProcessor::new(VadConfig::default()).unwrap();

        // Process some audio
        let noise = vec![0.1_f32; 512];
        let _ = vad.process(&noise);

        // Reset
        vad.reset();

        assert_eq!(vad.state(), VadState::Silent);
        assert_eq!(vad.speech_frame_count, 0);
        assert_eq!(vad.silence_frame_count, 0);
    }

    #[test]
    fn test_mel_filters_generation() {
        let filters = VadProcessor::generate_mel_filters();
        assert_eq!(filters.shape(), &[MEL_FILTER_BANK_NUM, FFT_SIZE / 2 + 1]);

        // All values should be non-negative
        assert!(filters.iter().all(|&x| x >= 0.0));

        // Each filter should have some non-zero values
        for i in 0..MEL_FILTER_BANK_NUM {
            let sum: f32 = filters.row(i).sum();
            assert!(sum > 0.0, "Filter {i} should have non-zero values");
        }
    }

    #[test]
    fn test_hann_window_generation() {
        let window = VadProcessor::generate_hann_window();
        assert_eq!(window.len(), WINDOW_SIZE);

        // Values should be in [0, 1]
        assert!(window.iter().all(|&x| (0.0..=1.0).contains(&x)));

        // Should be symmetric
        for i in 0..WINDOW_SIZE / 2 {
            let diff = (window[i] - window[WINDOW_SIZE - 1 - i]).abs();
            assert!(diff < 1e-6, "Window should be symmetric");
        }
    }
}
