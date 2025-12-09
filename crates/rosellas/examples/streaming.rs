//! Streaming transcription example.
//!
//! This example demonstrates real-time transcription output using the
//! DeltaTracker pattern. Tokens are emitted as they arrive, with UTF-8
//! safe delta extraction.
//!
//! Run with: cargo run --example streaming -- <audio_file.wav>

use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use rosellas::{
    AlignedToken, DeltaTracker, Parakeet, SentenceConfig, StreamingEvent,
    StreamingTranscriptBuilder, TranscribeOptions,
};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <audio_file.wav>", args[0]);
        std::process::exit(1);
    }

    let audio_path = PathBuf::from(&args[1]);

    // Demo 1: Simple DeltaTracker usage
    println!("=== Demo 1: DeltaTracker Basic Usage ===\n");
    demo_delta_tracker();

    // Demo 2: Real transcription with streaming output
    println!("\n=== Demo 2: Real-time Transcription ===\n");
    demo_streaming_transcription(&audio_path)?;

    // Demo 3: Streaming builder with callbacks
    println!("\n=== Demo 3: Streaming Builder with Callbacks ===\n");
    demo_streaming_builder(&audio_path)?;

    Ok(())
}

/// Demonstrates basic DeltaTracker usage with simulated tokens.
fn demo_delta_tracker() {
    let mut tracker = DeltaTracker::new();

    // Simulate tokens arriving one by one
    let tokens = [
        ("Hello", 0.0),
        (" world", 0.5),
        ("!", 1.0),
        (" How", 1.2),
        (" are", 1.5),
        (" you", 1.8),
        ("?", 2.0),
    ];

    print!("Streaming output: ");
    io::stdout().flush().unwrap();

    for (text, start) in tokens {
        let token = AlignedToken::new(0, text.to_string(), start, 0.3, 0.9);
        tracker.add_token(&token);

        // Get and print the delta
        let delta = tracker.get_delta();
        print!("{}", delta);
        io::stdout().flush().unwrap();

        // Small delay for visual effect
        std::thread::sleep(std::time::Duration::from_millis(200));
    }

    println!("\n");
    println!("Full text: \"{}\"", tracker.full_text());
    println!("Token count: {}", tracker.token_count());
}

/// Demonstrates real-time transcription with a model.
fn demo_streaming_transcription(audio_path: &PathBuf) -> anyhow::Result<()> {
    println!("Loading model...");
    let mut model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    println!("Transcribing: {}", audio_path.display());
    let start = Instant::now();

    // Use transcribe_with_metrics for full access
    let options = TranscribeOptions::new().with_sentences(SentenceConfig::default());
    let (result, metrics) = model.transcribe_with_metrics(audio_path, options)?;

    let elapsed = start.elapsed();

    // Show streaming-style output
    println!("\nOutput (simulated streaming):");
    let mut tracker = DeltaTracker::new();
    for token in result.result.all_tokens() {
        tracker.add_token(token);
        let delta = tracker.get_delta();
        if !delta.is_empty() {
            print!("{}", delta);
            io::stdout().flush().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
    }
    println!();

    // Show metrics
    println!("\nMetrics:");
    println!("  Total time: {:.1}ms", elapsed.as_secs_f64() * 1000.0);
    if let Some(tokens) = metrics.num_tokens {
        println!("  Tokens: {}", tokens);
    }
    if let Some(tps) = metrics.tokens_per_second() {
        println!("  Throughput: {:.1} tok/s", tps);
    }

    Ok(())
}

/// Demonstrates the StreamingTranscriptBuilder with callbacks.
fn demo_streaming_builder(audio_path: &PathBuf) -> anyhow::Result<()> {
    println!("Loading model...");
    let mut model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    let vocabulary = model.vocabulary().to_vec();
    let frame_duration = model.frame_duration();

    println!("Transcribing with callbacks: {}", audio_path.display());

    // Create a streaming builder with callback
    let mut builder = StreamingTranscriptBuilder::new(vocabulary, frame_duration, |event| {
        match event {
            StreamingEvent::TokenAdded { token, delta } => {
                if !delta.is_empty() {
                    print!("{}", delta);
                    io::stdout().flush().unwrap();
                }
                // Could also log: eprintln!("[Token: {} at {:.2}s]", token.text, token.start);
                let _ = token; // Silence unused warning
            }
            StreamingEvent::Delta { text, .. } => {
                print!("{}", text);
                io::stdout().flush().unwrap();
            }
            StreamingEvent::Complete {
                full_text,
                token_count,
                duration,
            } => {
                println!("\n\n--- Complete ---");
                println!("Full text: \"{}\"", full_text.trim());
                println!("Token count: {}", token_count);
                println!("Audio duration: {:.2}s", duration);
            }
        }
    });

    // Transcribe and feed tokens to builder
    let options = TranscribeOptions::new().with_sentences(SentenceConfig::default());
    let (result, _metrics) = model.transcribe_with_metrics(audio_path, options)?;

    print!("\nStreaming: ");
    for token in result.result.all_tokens() {
        builder.add_aligned_token(token.clone());
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    // Complete the transcription
    let audio_duration = result
        .result
        .audio_duration
        .unwrap_or(result.result.sentences.last().map(|s| s.end).unwrap_or(0.0));
    builder.complete(audio_duration);

    Ok(())
}
