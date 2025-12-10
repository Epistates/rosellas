# rosellas-decode

Decoding algorithms for the Rosellas ASR system, including greedy and beam search.

## Overview

This crate provides decoders for different ASR architectures:

- **Greedy Decoding**: Fast, deterministic decoding for TDT, RNN-T, and CTC
- **Beam Search**: ALSD++ style beam search with LM fusion support
- **Joint Network**: Shared prediction and joint network implementations

## Decoder Types

### Greedy Decoders

Fast single-best decoding with O(T) complexity:

```rust
use rosellas_decode::{TdtDecoder, RnntDecoder, CtcDecoder};
use rosellas_core::{DecoderConfig, JointConfig, ModelDefaults};
use mlx_rs::Dtype;

// TDT decoder (Token-and-Duration Transducer)
let mut tdt = TdtDecoder::new(&dec_cfg, &joint_cfg, &defaults, Dtype::Bfloat16)?;
tdt.load_weights(&weights, "decoder")?;
let result = tdt.decode(&encoder_output)?;

// RNN-T decoder
let mut rnnt = RnntDecoder::new(&dec_cfg, &joint_cfg, Dtype::Bfloat16)?;
rnnt.load_weights(&weights, "decoder")?;
let result = rnnt.decode(&encoder_output)?;

// CTC decoder (simple argmax + collapse)
let ctc = CtcDecoder::new(d_model, vocab_size, Dtype::Bfloat16)?;
let result = ctc.decode(&encoder_output)?;
```

### Beam Search Decoders

ALSD++ style frame-synchronous beam search:

```rust
use rosellas_decode::{TdtBeamDecoder, RnntBeamDecoder, BeamSearchConfig};

// Configure beam search
let config = BeamSearchConfig::new(8)  // beam_width=8
    .with_length_norm(0.6)             // GNMT-style normalization
    .with_score_threshold(-15.0)       // Pruning threshold
    .with_prefix_merge(true);          // Merge identical prefixes

// Or use presets
let fast_config = BeamSearchConfig::fast();      // beam=2, aggressive pruning
let accurate_config = BeamSearchConfig::accurate(); // beam=8, less pruning

// TDT beam decoder
let mut decoder = TdtBeamDecoder::new(&dec_cfg, &joint_cfg, &defaults, dtype)?;
decoder.load_weights(&weights, "decoder")?;
let result = decoder.decode(&encoder_output, &config)?;
```

## Beam Search Features

### ALSD++ Algorithm

Frame-synchronous decoding with bounded symbol expansions:

1. Process encoder frames sequentially
2. For each frame, expand hypotheses up to `max_symbols_per_step`
3. Prune and merge after each expansion
4. Advance frame based on duration predictions (TDT) or blank emissions (RNN-T)

### Prefix Merging

O(1) prefix comparison using incremental hashing:

```
H_{t+1} = (H_t × P + T_{t+1}) mod M
```

Hypotheses with identical token sequences are merged, keeping the highest score.

### Language Model Fusion

Shallow fusion with external language models:

```rust
use rosellas_decode::{LanguageModel, BeamSearchConfig};

struct MyNgramLm { /* ... */ }

impl LanguageModel for MyNgramLm {
    fn score(&self, tokens: &[i32]) -> f32 { /* ... */ }
    fn score_next(&self, history: &[i32], next: i32) -> f32 { /* ... */ }
    fn vocab_size(&self) -> usize { /* ... */ }
}

let config = BeamSearchConfig::new(4)
    .with_lm_weight(0.4);  // LM interpolation weight

let result = decoder.decode_with_lm(&encoder_out, &config, &my_lm)?;
```

### Improved Blank Scoring

From the ALSD++ paper, prevents deletion rate increases at high LM weights:

- **Blank**: `(1 + λ) × ln(p_blank)`
- **Token**: `ln(p_token) + λ × ln((1 - p_blank) × p_LM)`

## Configuration

### BeamSearchConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `beam_width` | `usize` | 4 | Number of hypotheses to keep |
| `max_symbols_per_step` | `usize` | 10 | Max emissions per frame |
| `length_norm_alpha` | `f32` | 0.6 | Length normalization exponent |
| `score_threshold` | `f32` | -10.0 | Pruning threshold (log-space) |
| `enable_prefix_merge` | `bool` | true | Merge identical prefixes |
| `lm_weight` | `f32` | 0.0 | LM interpolation weight |
| `use_improved_blank_scoring` | `bool` | true | ALSD++ blank scoring |

## Hypothesis Management

### Hypothesis

Represents a partial transcription:

```rust
pub struct Hypothesis {
    pub tokens: SmallVec<[i32; 64]>,  // Token sequence (stack-allocated)
    pub log_prob: f32,                 // ASR log probability
    pub lm_score: f32,                 // LM score (if using LM)
    pub state: Option<SharedState>,    // LSTM state (Arc for sharing)
    pub frame: i32,                    // Current encoder frame
}
```

### HypothesisPool

Efficient pool with parallel operations:

```rust
let mut pool = HypothesisPool::from_config(&config);
pool.push(Hypothesis::initial());

// Pruning
pool.prune(k);                    // Keep top-k by score
pool.prune_by_threshold(-10.0);   // Remove low-scoring hypotheses

// Merging
pool.merge_prefixes();            // Merge identical sequences

// Queries
let best = pool.best();           // Get highest-scoring hypothesis
let at_frame = pool.at_frame(5);  // Get hypotheses at frame 5
```

## Decoding Result

```rust
pub struct DecodingResult {
    pub tokens: Vec<DecodedToken>,
    pub encoder_length: i32,
}

pub struct DecodedToken {
    pub id: i32,           // Token ID
    pub frame: i32,        // Frame index
    pub confidence: f32,   // Confidence score (0-1)
}
```

## Performance Notes

- **SmallVec**: Stack-allocated tokens for sequences < 64 tokens
- **Arc Sharing**: LSTM states shared via Arc for common prefixes
- **Incremental Hashing**: O(1) prefix comparison
- **Sequential Sorting**: For typical beam sizes (4-16), sequential is faster than parallel

## Dependencies

- `mlx-rs` - MLX operations
- `smallvec` - Stack-allocated vectors
- `ahash` - Fast hash map for prefix merging
- `rayon` - Parallel iteration (optional)

## License

Licensed under MIT or Apache-2.0.
