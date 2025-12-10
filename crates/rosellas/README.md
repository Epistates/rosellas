# rosellas

Main library crate for the Rosellas ASR system - the unified API for speech recognition.

## Overview

This crate provides the high-level API for transcribing audio:

- **Parakeet Model**: Unified interface for TDT, RNN-T, and CTC models
- **Transcription Pipeline**: End-to-end audio-to-text with timing
- **Builder Pattern**: Fluent API for model configuration
- **Format Export**: Output to TXT, SRT, VTT, JSON

## Quick Start

```rust
use rosellas::{Parakeet, TranscribeOptions, Format};

fn main() -> anyhow::Result<()> {
    // Load model from HuggingFace Hub
    let mut model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()  // Use BFloat16 for efficiency
        .build()?;

    // Transcribe audio file
    let options = TranscribeOptions::new();
    let result = model.transcribe("audio.wav", options)?;

    // Access results
    println!("Transcript: {}", result.text());

    // Export to formats
    result.write("output.srt", Format::Srt)?;
    result.write("output.vtt", Format::Vtt)?;
    result.write("output.json", Format::Json)?;

    Ok(())
}
```

## Parakeet Model

The main entry point for transcription:

```rust
use rosellas::{Parakeet, ModelKind};

// Load from HuggingFace Hub
let mut model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
    .cache_dir("~/.cache/rosellas")  // Custom cache location
    .bf16()                           // BFloat16 precision
    .build()?;

// Model information
println!("Kind: {}", model.kind());           // TDT, RNN-T, CTC
println!("Vocab size: {}", model.vocabulary().len());
println!("Frame duration: {}s", model.frame_duration());
```

### Supported Models

| Model ID | Type | Description |
|----------|------|-------------|
| `mlx-community/parakeet-tdt-0.6b-v3` | TDT | Best accuracy, duration prediction |
| `mlx-community/parakeet-rnnt-*` | RNN-T | Standard transducer |
| `mlx-community/parakeet-ctc-*` | CTC | Fastest, simpler architecture |

## Transcription Options

Configure transcription behavior:

```rust
use rosellas::{TranscribeOptions, SentenceConfig};

let options = TranscribeOptions::new()
    // Sentence segmentation
    .with_sentences(SentenceConfig {
        max_words: Some(50),       // Split after 50 words
        silence_gap: Some(0.5),    // Split on 500ms gaps
        max_duration: Some(10.0),  // Max 10s per sentence
    })
    // Long audio chunking
    .with_chunking(120.0, 15.0);  // 120s chunks, 15s overlap
```

## Transcription Results

Access transcription with rich metadata:

```rust
let result = model.transcribe("audio.wav", options)?;

// Full text
let text: String = result.text();

// Sentences with timing
for sentence in result.sentences() {
    println!("[{:.2}s - {:.2}s] {}",
        sentence.start_time,
        sentence.end_time,
        sentence.text
    );
}

// Individual tokens
for token in result.tokens() {
    println!("  {} @ {:.2}s (conf: {:.2})",
        token.text,
        token.start_time,
        token.confidence
    );
}
```

## Performance Metrics

Get detailed timing information:

```rust
let (result, metrics) = model.transcribe_with_metrics("audio.wav", options)?;

println!("Prepare (audio → mel):   {:?}", metrics.prepare_duration);
println!("Encode  (mel → hidden):  {:?}", metrics.encode_duration);
println!("Decode  (hidden → tok):  {:?}", metrics.decode_duration);
println!("Output  (tok → text):    {:?}", metrics.output_duration);
println!("Total:                   {:?}", metrics.total_duration);

if let Some(tps) = metrics.tokens_per_second() {
    println!("Throughput: {:.1} tokens/sec", tps);
}
```

## Inference Pipeline

For advanced use cases, access the pipeline stages directly:

```rust
use rosellas::{InferencePipeline, Encoder, Decoder};

// The model exposes the inference pipeline
let pipeline = model.pipeline();

// Stage 1: Prepare (audio → mel features)
let mel = pipeline.prepare("audio.wav")?;

// Stage 2: Encode (mel → encoder output)
let (encoder_out, lengths) = pipeline.encode(&mel)?;

// Stage 3: Decode (encoder output → tokens)
let tokens = pipeline.decode(&encoder_out)?;

// Stage 4: Output (tokens → aligned result)
let result = pipeline.output(&tokens)?;
```

## Re-exports

This crate re-exports types from component crates for convenience:

```rust
// From rosellas-core
pub use rosellas_core::{
    ModelConfig, ModelKind, PreprocessConfig, ConformerConfig,
    DecoderConfig, JointConfig, RuntimeConfig, Error, Result,
};

// From rosellas-audio
pub use rosellas_audio::{load_audio, LogMelExtractor};

// From rosellas-align
pub use rosellas_align::{
    AlignedResult, AlignedSentence, AlignedToken,
    Format, Formatter, SentenceConfig,
    StreamingEvent, DeltaTracker,
};

// From rosellas-stream
pub use rosellas_stream::{StreamingConfig, StreamingContext};
```

## Error Handling

```rust
use rosellas::{Error, Result};

fn transcribe() -> Result<()> {
    let model = Parakeet::from_pretrained("invalid-model")?;
    // Returns Err(Error::ModelNotFound(...))

    let result = model.transcribe("missing.wav", options)?;
    // Returns Err(Error::Io(...))

    Ok(())
}
```

## Dependencies

This crate depends on all component crates:

- `rosellas-core` - Configuration and error types
- `rosellas-audio` - Audio loading and feature extraction
- `rosellas-nn` - Neural network layers
- `rosellas-decode` - Decoding algorithms
- `rosellas-align` - Token alignment and formatting
- `rosellas-stream` - Streaming support

## License

Licensed under MIT or Apache-2.0.
