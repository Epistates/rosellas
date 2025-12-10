# rosellas-core

Core types, configuration, and utilities for the Rosellas ASR system.

## Overview

This crate provides the foundational types used across all Rosellas crates:

- **Configuration Types**: Model configuration (`ModelConfig`), runtime settings (`RuntimeConfig`)
- **Error Handling**: Unified error types with context tracking
- **Weight Loading**: SafeTensors loading with dtype conversion
- **HuggingFace Integration**: Model fetching from HuggingFace Hub

## Key Types

### Model Configuration

```rust
use rosellas_core::{ModelConfig, ModelKind};

// Load configuration from JSON
let config = ModelConfig::load("model_config.json")?;

// Determine model architecture
match config.model_kind() {
    ModelKind::Tdt => println!("Token-and-Duration Transducer"),
    ModelKind::Rnnt => println!("RNN-T"),
    ModelKind::Ctc => println!("CTC"),
    ModelKind::TdtCtc => println!("Hybrid TDT-CTC"),
}
```

### Configuration Hierarchy

```
ModelConfig
├── PreprocessConfig     # Audio preprocessing (sample rate, mel features)
├── ConformerConfig      # Encoder architecture (layers, heads, dimensions)
├── DecoderConfig        # Prediction network settings
├── JointConfig          # Joint network and vocabulary
└── ModelDefaults        # TDT durations and other defaults
```

### Runtime Configuration

```rust
use rosellas_core::RuntimeConfig;

// Load or use defaults
let config = RuntimeConfig::load_or_default("config.json");

// Merge with CLI overrides
let config = config.merge_cli(
    Some("bf16"),   // precision
    Some(true),     // verbose
    Some(120.0),    // chunk_duration
    Some(15.0),     // overlap
    None, None, None,
);
```

### Error Handling

```rust
use rosellas_core::{Error, Result, Phase, DecodeContext};

// Errors track which phase they occurred in
fn process_audio() -> Result<()> {
    // ... processing
    Err(Error::msg("Invalid audio format"))
}

// Context can be attached
fn decode() -> Result<()> {
    let ctx = DecodeContext::new(Phase::Encode, 42);
    // ... use context for debugging
    Ok(())
}
```

### Weight Loading

```rust
use rosellas_core::{load_safetensors_with_dtype, WeightMap};
use mlx_rs::Dtype;

// Load weights with automatic dtype conversion
let weights: WeightMap = load_safetensors_with_dtype(
    "model.safetensors",
    Dtype::Bfloat16,
)?;

// Access individual tensors
if let Some(tensor) = weights.get("encoder.layer.0.weight") {
    println!("Shape: {:?}", tensor.shape());
}
```

### HuggingFace Hub Integration

```rust
use rosellas_core::fetch_model;

// Download model files (cached locally)
let (config_path, weights_path) = fetch_model(
    "mlx-community/parakeet-tdt-0.6b-v3",
    None,  // Use default cache dir
)?;
```

## Configuration Reference

### PreprocessConfig

| Field | Type | Description |
|-------|------|-------------|
| `sample_rate` | `u32` | Audio sample rate (typically 16000) |
| `window_size` | `f32` | STFT window size in seconds (0.025) |
| `window_stride` | `f32` | STFT hop size in seconds (0.01) |
| `features` | `usize` | Number of mel bins (80) |
| `n_fft` | `usize` | FFT size (512) |
| `preemph` | `Option<f32>` | Pre-emphasis coefficient (0.97) |

### ConformerConfig

| Field | Type | Description |
|-------|------|-------------|
| `n_layers` | `i32` | Number of Conformer layers |
| `d_model` | `i32` | Model dimension |
| `n_heads` | `i32` | Number of attention heads |
| `ff_expansion_factor` | `i32` | Feed-forward expansion (4) |
| `conv_kernel_size` | `i32` | Convolution kernel size (31) |
| `subsampling_factor` | `i32` | Frame subsampling factor (4) |

## Dependencies

- `serde` - Configuration serialization
- `thiserror` - Error derive macros
- `mlx-rs` - MLX bindings for weight types
- `hf-hub` - HuggingFace Hub client

## License

Licensed under MIT or Apache-2.0.
