# rosellas-align

Token alignment, sentence segmentation, and output formatting for the Rosellas ASR system.

## Overview

This crate handles post-processing of decoded tokens:

- **Token Alignment**: Convert token IDs to text with timestamps
- **Sentence Segmentation**: Group tokens into sentences based on configurable rules
- **Output Formatting**: Export to TXT, SRT, VTT, and JSON formats
- **Streaming Support**: Incremental transcript building for real-time output

## Key Features

### Token Alignment

Convert decoded tokens to aligned text with timing information:

```rust
use rosellas_align::{to_aligned_tokens, AlignedToken};

let vocabulary = &["hello", "world", "▁the", ...];
let frame_duration = 0.04;  // 40ms per frame

let tokens = to_aligned_tokens(&decoded.tokens, vocabulary, frame_duration);
// Returns Vec<AlignedToken> with text, start_time, end_time
```

### Sentence Segmentation

Group tokens into sentences with configurable boundaries:

```rust
use rosellas_align::{segment_sentences, SentenceConfig, AlignedSentence};

let config = SentenceConfig {
    max_words: Some(50),        // Split after 50 words
    silence_gap: Some(0.5),     // Split on 500ms+ gaps
    max_duration: Some(10.0),   // Max 10s per sentence
};

let sentences: Vec<AlignedSentence> = segment_sentences(tokens, &config);

for sentence in &sentences {
    println!("[{:.2}s - {:.2}s] {}",
        sentence.start_time,
        sentence.end_time,
        sentence.text
    );
}
```

### Output Formats

Export to standard subtitle and transcript formats:

```rust
use rosellas_align::{Format, Formatter, get_formatter, AlignedResult};

let result = AlignedResult::new(sentences, None);

// Get appropriate formatter
let formatter = get_formatter(Format::Srt);

// Format to string
let srt_content = formatter.format(&result);

// Or write directly to file
result.write("output.srt", Format::Srt)?;
result.write("output.vtt", Format::Vtt)?;
result.write("output.json", Format::Json)?;
result.write("output.txt", Format::Txt)?;
```

#### Format Examples

**SRT (SubRip)**
```
1
00:00:00,000 --> 00:00:02,500
Hello world, this is the first sentence.

2
00:00:02,800 --> 00:00:05,200
And this is the second one.
```

**VTT (WebVTT)**
```
WEBVTT

00:00:00.000 --> 00:00:02.500
Hello world, this is the first sentence.

00:00:02.800 --> 00:00:05.200
And this is the second one.
```

**JSON**
```json
{
  "sentences": [
    {
      "text": "Hello world, this is the first sentence.",
      "start_time": 0.0,
      "end_time": 2.5,
      "tokens": [...]
    }
  ]
}
```

### Streaming Transcription

Build transcripts incrementally for real-time display:

```rust
use rosellas_align::{StreamingTranscriptBuilder, StreamingEvent, DeltaTracker};

let mut builder = StreamingTranscriptBuilder::new();

// Process chunks as they arrive
for chunk in audio_chunks {
    let tokens = decode_chunk(chunk);

    // Update builder with new tokens
    let events = builder.update(&tokens);

    // Handle events
    for event in events {
        match event {
            StreamingEvent::TokenAdded(token) => {
                print!("{}", token.text);
            }
            StreamingEvent::TokenFinalized(token) => {
                // Token is now complete (no more changes)
            }
            StreamingEvent::SentenceComplete(sentence) => {
                println!();  // New line after sentence
            }
        }
    }
}
```

### Delta Tracking

Track changes for efficient UI updates:

```rust
use rosellas_align::DeltaTracker;

let mut tracker = DeltaTracker::new();

// On each update
let delta = tracker.compute_delta(&old_tokens, &new_tokens);

println!("Added: {:?}", delta.added);
println!("Removed: {:?}", delta.removed);
println!("Changed: {:?}", delta.changed);
```

## Data Types

### AlignedToken

```rust
pub struct AlignedToken {
    pub text: String,      // Token text (e.g., "hello", "▁world")
    pub start_time: f32,   // Start time in seconds
    pub end_time: f32,     // End time in seconds
    pub confidence: f32,   // Confidence score (0-1)
}
```

### AlignedSentence

```rust
pub struct AlignedSentence {
    pub text: String,              // Full sentence text
    pub start_time: f32,           // Sentence start time
    pub end_time: f32,             // Sentence end time
    pub tokens: Vec<AlignedToken>, // Constituent tokens
}
```

### AlignedResult

```rust
pub struct AlignedResult {
    pub sentences: Vec<AlignedSentence>,
    pub audio_duration: Option<f32>,
}

impl AlignedResult {
    /// Get full transcript text
    pub fn text(&self) -> String;

    /// Write to file in specified format
    pub fn write(&self, path: &Path, format: Format) -> Result<()>;
}
```

## Configuration

### SentenceConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `max_words` | `Option<usize>` | None | Split after N words |
| `silence_gap` | `Option<f32>` | None | Split on gaps > N seconds |
| `max_duration` | `Option<f32>` | None | Maximum sentence duration |

When multiple rules are configured, the first matching rule triggers a split.

## Chunk Merging

For long audio processed in chunks with overlap:

```rust
use rosellas_align::merge_chunks;

let chunks: Vec<AlignedResult> = process_chunks(audio);
let merged = merge_chunks(&chunks, overlap_duration)?;
```

The merge algorithm:
1. Identifies overlapping regions
2. Aligns tokens using timestamp matching
3. Resolves conflicts by preferring higher-confidence tokens

## Frame Duration Calculation

```rust
use rosellas_align::calculate_frame_duration;

let hop_samples = 160;           // 10ms at 16kHz
let subsampling_factor = 4;      // Conformer subsampling
let sample_rate = 16000;

let frame_duration = calculate_frame_duration(
    hop_samples,
    subsampling_factor,
    sample_rate,
);
// Returns 0.04 (40ms)
```

## Dependencies

- `rosellas-core` - Error types
- `serde` - JSON serialization

## License

Licensed under MIT or Apache-2.0.
