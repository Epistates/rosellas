# rosellas-cli

Command-line interface for the Rosellas ASR system.

## Overview

A high-performance CLI for transcribing audio files using NVIDIA Parakeet models on Apple Silicon.

## Installation

```bash
# Build from source
cargo build --release

# Binary location
./target/release/rosellas
```

## Usage

### Basic Transcription

```bash
# Transcribe a single file
rosellas audio.wav

# Transcribe multiple files
rosellas audio1.wav audio2.mp3 audio3.flac

# Output to specific directory
rosellas -o transcripts/ audio.wav
```

### Output Formats

```bash
# SRT subtitles (default)
rosellas --format srt audio.wav

# Plain text
rosellas --format txt audio.wav

# WebVTT
rosellas --format vtt audio.wav

# JSON with full metadata
rosellas --format json audio.wav

# All formats at once
rosellas --format all audio.wav
```

### Model Selection

```bash
# Use specific model
rosellas --model mlx-community/parakeet-tdt-0.6b-v3 audio.wav

# Use local model
rosellas --model /path/to/model audio.wav

# Custom cache directory
rosellas --cache-dir ~/.cache/rosellas audio.wav
```

### Precision

```bash
# BFloat16 (default, faster)
rosellas --precision bf16 audio.wav

# Float32 (higher precision)
rosellas --precision fp32 audio.wav
```

### Long Audio Processing

```bash
# Process in 120s chunks with 15s overlap (default)
rosellas --chunk-duration 120 --overlap 15 audio.wav

# Disable chunking (load entire file)
rosellas --chunk-duration 0 audio.wav
```

### Sentence Segmentation

```bash
# Split on word count
rosellas --max-words 50 audio.wav

# Split on silence gaps
rosellas --silence-gap 0.5 audio.wav

# Maximum sentence duration
rosellas --max-duration 10.0 audio.wav

# Combine rules
rosellas --max-words 40 --silence-gap 0.3 --max-duration 8.0 audio.wav
```

### Verbose Output

```bash
# Show timing metrics
rosellas --verbose audio.wav

# Show only timing metrics (no transcript)
rosellas --timings-only audio.wav
```

Example verbose output:
```
Loading model: mlx-community/parakeet-tdt-0.6b-v3
Transcribing: audio.wav
--- Pipeline Metrics: audio.wav ---
  Prepare (audio → mel):      45.2ms
  Encode  (mel → hidden):    312.5ms
  Decode  (hidden → tok):     89.3ms
  Output  (tok → text):        2.1ms
  Total:                     449.1ms
  Frames processed: 1250
  Tokens decoded: 89
  Throughput: 198.2 tok/s
---
Wrote: audio.srt
```

### Model Information

```bash
# Print model info and exit
rosellas --info
```

Output:
```
Model: mlx-community/parakeet-tdt-0.6b-v3
Kind: TDT
Vocabulary size: 1024
Encoder layers: 18
Model dimension: 512
Frame duration: 0.0400s
```

## Configuration File

Create a JSON configuration file for persistent settings:

```json
{
  "precision": "bf16",
  "verbose": false,
  "chunking": {
    "chunk_duration": 120.0,
    "overlap": 15.0
  },
  "sentence": {
    "max_words": 50,
    "silence_gap": 0.5,
    "max_duration": 10.0
  }
}
```

Use with:
```bash
rosellas --config config.json audio.wav
```

## Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `ROSELLAS_MODEL` | Default model ID | `mlx-community/parakeet-tdt-0.6b-v3` |
| `ROSELLAS_FORMAT` | Default output format | `srt` |
| `ROSELLAS_CACHE_DIR` | Model cache directory | `~/.cache/rosellas` |
| `ROSELLAS_CONFIG` | Config file path | `~/.config/rosellas.json` |

## Full Option Reference

```
rosellas [OPTIONS] <AUDIO_FILES>...

Arguments:
  <AUDIO_FILES>...  Audio files to transcribe

Options:
  --model <MODEL>
          HuggingFace model ID or local path
          [env: ROSELLAS_MODEL]
          [default: mlx-community/parakeet-tdt-0.6b-v3]

  -o, --output-dir <DIR>
          Output directory for transcripts

  --format <FORMAT>
          Output format: txt, srt, vtt, json, all
          [env: ROSELLAS_FORMAT]
          [default: srt]

  --precision <PRECISION>
          Model precision: bf16, fp32
          [default: bf16]

  --cache-dir <DIR>
          HuggingFace cache directory
          [env: ROSELLAS_CACHE_DIR]

  --config <FILE>
          Runtime configuration file (JSON)
          [env: ROSELLAS_CONFIG]

  --chunk-duration <SECS>
          Chunk duration for long audio (0 to disable)
          [default: 120]

  --overlap <SECS>
          Overlap between chunks
          [default: 15]

  --max-words <N>
          Maximum words per sentence

  --silence-gap <SECS>
          Split on silence gaps longer than this

  --max-duration <SECS>
          Maximum sentence duration

  --info
          Print model info and exit

  -v, --verbose
          Verbose output with timing metrics

  --timings-only
          Print only timing metrics (no transcription)

  -h, --help
          Print help

  -V, --version
          Print version
```

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error (file not found, invalid args) |
| 2 | Model loading error |

## Supported Audio Formats

- WAV (PCM, IEEE float)
- MP3
- FLAC
- OGG Vorbis
- AAC/M4A
- WebM
- And more via Symphonia

## Performance Tips

1. **Use BFloat16**: Default precision, 2x faster than FP32
2. **Batch processing**: Pass multiple files to amortize model loading
3. **Appropriate chunking**: Default 120s works well for most audio
4. **SSD storage**: Model loading is I/O bound on first run

## Dependencies

- `clap` - Command-line argument parsing
- `rosellas` - Main library

## License

Licensed under MIT or Apache-2.0.
