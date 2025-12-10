# rosellas-stream

Real-time streaming inference support for the Rosellas ASR system.

## Overview

This crate provides infrastructure for streaming (online) speech recognition:

- **Rotating Cache**: Efficient audio buffer management with overlap
- **Streaming Context**: State management for continuous transcription
- **Chunked Processing**: Process long audio in fixed-size segments

## Key Features

### Streaming Context

Manages state across streaming chunks:

```rust
use rosellas_stream::{StreamingContext, StreamingConfig, StreamingResult};

// Configure streaming
let config = StreamingConfig {
    chunk_duration: 2.0,    // 2 second chunks
    overlap: 0.5,           // 500ms overlap
    latency_frames: 10,     // Lookahead frames
};

let mut context = StreamingContext::new(config);

// Process audio stream
for audio_chunk in microphone.chunks() {
    let result = context.process(&audio_chunk, &model)?;

    match result {
        StreamingResult::Partial(tokens) => {
            // Tokens may still change
            display_partial(tokens);
        }
        StreamingResult::Final(tokens) => {
            // Tokens are finalized
            commit_transcript(tokens);
        }
        StreamingResult::Silence => {
            // No speech detected
        }
    }
}

// Finalize at end of stream
let final_tokens = context.finalize(&model)?;
```

### Rotating Cache

Efficient circular buffer for audio data:

```rust
use rosellas_stream::RotatingCache;

// Create cache with capacity
let mut cache = RotatingCache::new(
    16000 * 30,  // 30 seconds at 16kHz
);

// Push new audio
cache.push(&audio_samples);

// Get recent audio with overlap
let recent = cache.get_recent(16000 * 2);  // Last 2 seconds

// Clear old data
cache.rotate(16000 * 28);  // Keep last 2 seconds
```

### Configuration

```rust
use rosellas_stream::StreamingConfig;

let config = StreamingConfig {
    /// Duration of each processing chunk in seconds
    chunk_duration: 2.0,

    /// Overlap between chunks for context continuity
    overlap: 0.5,

    /// Number of frames to look ahead before committing
    /// Higher = more accurate but higher latency
    latency_frames: 10,

    /// Minimum speech probability to process
    vad_threshold: 0.5,

    /// Reset context on long silences
    silence_reset_ms: 2000,
};
```

## Streaming Architecture

```
Audio Stream
     │
     ▼
┌─────────────────┐
│  Rotating Cache │  Fixed-size circular buffer
│                 │  Holds last N seconds
└────────┬────────┘
         │
         ▼ (chunk + overlap)
┌─────────────────┐
│   Mel Extract   │  Feature extraction
│                 │  on current window
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Encoder      │  Conformer forward pass
│                 │  with cached context
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Decoder      │  Greedy/beam decode
│                 │  current segment
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Context Merge   │  Align with previous
│                 │  output, emit deltas
└────────┬────────┘
         │
         ▼
   StreamingResult
```

## Latency vs Accuracy Tradeoff

| `latency_frames` | Latency | Accuracy | Use Case |
|------------------|---------|----------|----------|
| 0 | ~100ms | Lower | Live captioning |
| 5 | ~200ms | Medium | Video calls |
| 10 | ~400ms | Higher | Dictation |
| 20 | ~800ms | Highest | Offline processing |

## State Management

The streaming context maintains:

1. **Audio Cache**: Recent audio for re-processing with context
2. **Encoder State**: Conformer layer caches (optional)
3. **Decoder State**: LSTM hidden states for continuity
4. **Token History**: Previous tokens for language model context

```rust
// Reset state (e.g., on speaker change)
context.reset();

// Get current state for serialization
let state = context.save_state();

// Restore state
context.load_state(state);
```

## Integration Example

```rust
use rosellas::{Parakeet, TranscribeOptions};
use rosellas_stream::{StreamingContext, StreamingConfig};

fn transcribe_stream(audio_receiver: Receiver<Vec<f32>>) -> Result<()> {
    let model = Parakeet::from_pretrained("...")?
        .bf16()
        .build()?;

    let config = StreamingConfig::default();
    let mut context = StreamingContext::new(config);

    loop {
        match audio_receiver.recv() {
            Ok(samples) => {
                let result = context.process(&samples, &model)?;
                handle_result(result);
            }
            Err(_) => break,
        }
    }

    // Process remaining audio
    let final_result = context.finalize(&model)?;
    handle_result(final_result);

    Ok(())
}
```

## Performance Notes

- **Memory Efficient**: Rotating cache prevents unbounded memory growth
- **Incremental Updates**: Only process new audio, reuse cached features
- **Configurable Latency**: Trade latency for accuracy based on use case

## Dependencies

- `rosellas-core` - Configuration types
- `parking_lot` - Efficient mutex for cache access

## License

Licensed under MIT or Apache-2.0.
