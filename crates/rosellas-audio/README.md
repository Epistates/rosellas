# rosellas-audio

Audio I/O and mel spectrogram extraction for the Rosellas ASR system.

## Overview

This crate handles the audio preprocessing pipeline:

- **Audio Decoding**: Load audio from WAV, MP3, FLAC, OGG, and other formats
- **Resampling**: High-quality conversion to 16kHz using rubato
- **Mel Spectrogram**: MLX-native log-mel feature extraction with Python parity

## Key Features

### MLX-Native Processing

All signal processing operations (STFT, mel filterbank, log compression) are implemented using MLX operations for GPU acceleration. This ensures numerical parity with the Python parakeet-mlx reference implementation.

### Audio Loading

```rust
use rosellas_audio::load_audio;

// Load and resample to 16kHz
let samples: Vec<f32> = load_audio("audio.wav", 16000)?;
```

Supported formats via Symphonia:
- WAV (PCM, IEEE float)
- MP3
- FLAC
- OGG Vorbis
- AAC/M4A
- And more...

### Mel Spectrogram Extraction

```rust
use rosellas_audio::{MlxLogMelExtractor, audio_to_features};
use rosellas_core::PreprocessConfig;
use mlx_rs::Dtype;

// Full pipeline: load audio and extract features
let config = PreprocessConfig { /* ... */ };
let features = audio_to_features("audio.wav", &config, Dtype::Float32)?;
// Shape: [1, n_frames, n_mels]

// Or use the extractor directly
let extractor = MlxLogMelExtractor::new(&config)?;
let samples = load_audio("audio.wav", 16000)?;
let features = extractor.extract(&samples, Dtype::Float32)?;
```

### Configuration

The `PreprocessConfig` controls all feature extraction parameters:

```rust
PreprocessConfig {
    sample_rate: 16000,      // Target sample rate
    window_size: 0.025,      // 25ms window
    window_stride: 0.01,     // 10ms hop
    features: 80,            // 80 mel bins
    n_fft: 512,              // FFT size
    window: "hann",          // Window function
    normalize: "per_feature",// Normalization mode
    preemph: Some(0.97),     // Pre-emphasis
    mag_power: 2.0,          // Power spectrum
    dither: 0.0,             // Dithering (disabled)
}
```

## Processing Pipeline

```
Audio File
    │
    ▼
┌─────────────────┐
│  Audio Decode   │  symphonia
│  (any format)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Resampling    │  rubato (sinc interpolation)
│   → 16kHz       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Pre-emphasis   │  x[n] - α·x[n-1]
│   (0.97)        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     STFT        │  Hann window, 512-pt FFT
│  (25ms/10ms)    │  MLX accelerated
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Mel Filterbank │  80 triangular filters
│   (log scale)   │  MLX matrix multiply
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Log + Clamp    │  log(max(x, 1e-10))
│  Normalization  │
└────────┬────────┘
         │
         ▼
  Mel Features [1, T, 80]
```

## Window Functions

```rust
use rosellas_audio::WindowFunction;

let hann = WindowFunction::hann(400);     // Hann window
let hamming = WindowFunction::hamming(400); // Hamming window
```

## Resampling

High-quality resampling using rubato's sinc interpolation:

```rust
use rosellas_audio::resample;

// Resample from 44.1kHz to 16kHz
let resampled = resample(&samples, 44100, 16000)?;
```

## Performance Notes

- **GPU Acceleration**: All mel spectrogram computation runs on Apple GPU via MLX
- **Batch Processing**: Designed for batch feature extraction
- **Memory Efficient**: Streaming-friendly resampling for long audio

## Dependencies

- `symphonia` - Audio decoding
- `rubato` - Sample rate conversion
- `rustfft` - CPU FFT (fallback)
- `mlx-rs` - MLX operations for GPU processing

## License

Licensed under MIT or Apache-2.0.
