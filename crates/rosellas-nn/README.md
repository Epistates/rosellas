# rosellas-nn

Neural network layers for the Rosellas ASR encoder, implemented with MLX.

## Overview

This crate provides the Conformer encoder architecture components:

- **Conformer Blocks**: Multi-head attention + convolution modules
- **Attention Layers**: Absolute and relative positional multi-head attention
- **Convolution Modules**: Depthwise separable convolutions
- **Subsampling**: Conv2D-based frame downsampling

## Architecture

The Conformer encoder combines attention and convolution for effective audio modeling:

```
Input Features [B, T, D]
       │
       ▼
┌──────────────────┐
│   Subsampling    │  4x temporal reduction via Conv2D
│   (Conv2D)       │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Conformer Block │  × N layers
│  ┌─────────────┐ │
│  │ FFN (½)     │ │  Feed-forward (expansion=4)
│  ├─────────────┤ │
│  │ MHSA        │ │  Multi-head self-attention
│  ├─────────────┤ │
│  │ ConvModule  │ │  Depthwise conv + GLU
│  ├─────────────┤ │
│  │ FFN (½)     │ │  Feed-forward (expansion=4)
│  └─────────────┘ │
└────────┬─────────┘
         │
         ▼
  Encoder Output [B, T/4, D]
```

## Key Components

### ConformerEncoder

The full encoder stack:

```rust
use rosellas_nn::ConformerEncoder;
use rosellas_core::ConformerConfig;
use mlx_rs::Dtype;

let config = ConformerConfig {
    n_layers: 18,
    d_model: 512,
    n_heads: 8,
    ff_expansion_factor: 4,
    conv_kernel_size: 31,
    subsampling_factor: 4,
    // ...
};

let mut encoder = ConformerEncoder::new(config, Dtype::Bfloat16)?;
encoder.load_weights(&weights, "encoder")?;

// Forward pass
let (output, lengths) = encoder.forward(&mel_features, None)?;
```

### ConformerBlock

Individual Conformer layer with Macaron-style feed-forward:

```rust
use rosellas_nn::ConformerBlock;

// Components in order:
// 1. LayerNorm + FFN (with 0.5 scale)
// 2. LayerNorm + Multi-Head Attention
// 3. LayerNorm + ConvModule
// 4. LayerNorm + FFN (with 0.5 scale)
// 5. Final LayerNorm
```

### Multi-Head Attention

Supports both absolute and relative positional encodings:

```rust
use rosellas_nn::{MultiHeadAttention, RelPosMultiHeadAttention};

// Standard attention with absolute position embeddings
let mha = MultiHeadAttention::new(d_model, n_heads, dtype)?;

// Relative position attention (for longer sequences)
let rel_mha = RelPosMultiHeadAttention::new(d_model, n_heads, max_len, dtype)?;
```

### Convolution Module

Depthwise convolutions with GLU activation:

```rust
use rosellas_nn::{ConvModule, DepthwiseConv1d};

// Full ConvModule pipeline:
// LayerNorm → Pointwise → GLU → DepthwiseConv → BatchNorm → Swish → Pointwise
let conv = ConvModule::new(d_model, kernel_size, dtype)?;
```

### Subsampling

Conv2D-based frame rate reduction:

```rust
use rosellas_nn::Subsampling;

// Reduces temporal dimension by 4x
// Conv2D(1, C, 3x3, stride=2) → ReLU → Conv2D(C, C, 3x3, stride=2) → ReLU
let subsample = Subsampling::new(feat_in, d_model, subsampling_factor, dtype)?;
```

## Module Traits

```rust
use rosellas_nn::{Module, ModuleWithMask};

/// Basic forward pass
pub trait Module {
    fn forward(&self, x: &Array) -> Result<Array>;
}

/// Forward pass with optional attention mask
pub trait ModuleWithMask {
    fn forward(&self, x: &Array, mask: Option<&Array>) -> Result<Array>;
}
```

## Weight Loading

All components support loading from SafeTensors:

```rust
// Load weights with hierarchical naming
encoder.load_weights(&weights, "encoder")?;
// Loads: encoder.layers.0.*, encoder.layers.1.*, etc.

// Individual component
block.load_weights(&weights, "encoder.layers.0")?;
```

## Configuration Reference

### ConformerConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `n_layers` | `i32` | - | Number of Conformer blocks |
| `d_model` | `i32` | - | Model hidden dimension |
| `n_heads` | `i32` | - | Number of attention heads |
| `ff_expansion_factor` | `i32` | 4 | FFN expansion multiplier |
| `conv_kernel_size` | `i32` | 31 | Depthwise conv kernel size |
| `subsampling_factor` | `i32` | 4 | Frame reduction factor |
| `pos_emb_max_len` | `i32` | 5000 | Max position embedding length |
| `use_bias` | `bool` | true | Use bias in projections |

## Performance Notes

- **BatchNorm in Eval Mode**: All BatchNorm layers use running statistics
- **BFloat16 Support**: Full BF16 inference for 2x memory reduction
- **Fused Operations**: Uses MLX fused ops where available

## Dependencies

- `mlx-rs` - MLX bindings for array operations
- `rosellas-core` - Configuration types

## License

Licensed under MIT or Apache-2.0.
