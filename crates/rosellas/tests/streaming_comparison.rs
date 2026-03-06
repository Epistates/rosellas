//! Test comparing batch vs streaming transcription on the same audio file.
//!
//! This test helps identify differences between batch and streaming modes
//! to debug streaming ASR issues.

use mlx_rs::Dtype;
use rosellas::{Parakeet, SlidingWindowConfig, TranscribeOptions, VerifiedStreamingConfig};
use rosellas_audio::{StreamingMelExtractor, load_audio};
use rosellas_core::PreprocessConfig;
use std::path::PathBuf;

/// Get path to test audio file
fn test_audio_path() -> PathBuf {
    PathBuf::from("/Users/nickpaterno/work/reference/nvidia/input.wav")
}

/// Simulate streaming by chunking audio and feeding to mel extractor
fn simulate_streaming_mel(
    audio: &[f32],
    config: &PreprocessConfig,
    chunk_size_samples: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut extractor = StreamingMelExtractor::new(config)?;
    let mut all_mel: Vec<f32> = Vec::new();

    // Process in chunks
    for chunk in audio.chunks(chunk_size_samples) {
        if let Some(mel) = extractor.add_samples(chunk, Dtype::Float32)? {
            // mel shape: [1, frames, n_mels]
            let mel_data: Vec<f32> = mel.as_slice().to_vec();
            all_mel.extend(mel_data);
        }
    }

    // Flush remaining
    if let Some(mel) = extractor.flush(Dtype::Float32)? {
        let mel_data: Vec<f32> = mel.as_slice().to_vec();
        all_mel.extend(mel_data);
    }

    Ok(all_mel)
}

#[test]
fn test_batch_vs_streaming_mel() -> Result<(), Box<dyn std::error::Error>> {
    let audio_path = test_audio_path();
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    // Config matching model
    let config = PreprocessConfig {
        sample_rate: 16000,
        normalize: "per_feature".to_string(),
        window_size: 0.025,
        window_stride: 0.01,
        window: "hann".to_string(),
        features: 128,
        n_fft: 512,
        dither: 0.0,
        pad_to: 0,
        pad_value: 0.0,
        preemph: Some(0.97),
        mag_power: 2.0,
        magnitude_mode: "L1".to_string(),
    };

    // Load audio
    let audio = load_audio(&audio_path, config.sample_rate)?;
    println!("Audio samples: {}", audio.len());
    println!(
        "Audio duration: {:.2}s",
        audio.len() as f32 / config.sample_rate as f32
    );

    // Batch mel extraction
    let batch_extractor = rosellas_audio::MlxLogMelExtractor::new(&config)?;
    let batch_mel = batch_extractor.extract(&audio, Dtype::Float32)?;
    let batch_mel_data: Vec<f32> = batch_mel.as_slice().to_vec();
    println!("Batch mel shape: {:?}", batch_mel.shape());

    // Streaming mel extraction (500ms chunks = 8000 samples at 16kHz)
    let chunk_size = 8000;
    let streaming_mel = simulate_streaming_mel(&audio, &config, chunk_size)?;
    println!("Streaming mel total values: {}", streaming_mel.len());

    // Compare statistics
    let batch_mean: f32 = batch_mel_data.iter().sum::<f32>() / batch_mel_data.len() as f32;
    let batch_min = batch_mel_data.iter().cloned().fold(f32::INFINITY, f32::min);
    let batch_max = batch_mel_data
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);

    let stream_mean: f32 = streaming_mel.iter().sum::<f32>() / streaming_mel.len() as f32;
    let stream_min = streaming_mel.iter().cloned().fold(f32::INFINITY, f32::min);
    let stream_max = streaming_mel
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);

    println!("\n=== MEL COMPARISON ===");
    println!(
        "Batch:     mean={:.4}, min={:.4}, max={:.4}",
        batch_mean, batch_min, batch_max
    );
    println!(
        "Streaming: mean={:.4}, min={:.4}, max={:.4}",
        stream_mean, stream_min, stream_max
    );

    // With adaptive per-bin normalization, streaming should now have mean≈0 like batch

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_batch_transcription() -> Result<(), Box<dyn std::error::Error>> {
    let audio_path = test_audio_path();
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let mut model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    println!("Transcribing with batch mode...");
    let result = model.transcribe(&audio_path, TranscribeOptions::default())?;

    println!("\n=== BATCH TRANSCRIPTION ===");
    println!("{}", result.text());

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_streaming_transcription() -> Result<(), Box<dyn std::error::Error>> {
    use rosellas::CacheStreamingConfig;

    let audio_path = test_audio_path();
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    // Create streaming session (mel-cache mode)
    let streaming_config = CacheStreamingConfig::default();
    let mut session = model.into_cache_stream(streaming_config)?;

    // Load audio
    let audio = load_audio(&audio_path, 16000)?;

    // Process in 500ms chunks (8000 samples at 16kHz)
    let chunk_size = 8000;
    let mut all_text = String::new();

    println!("\n=== STREAMING TRANSCRIPTION (MEL-CACHE) ===");
    for (i, chunk) in audio.chunks(chunk_size).enumerate() {
        let update = session.add_audio(chunk)?;
        let text = &update.partial_text;
        if !text.is_empty() {
            print!("{}", text);
            all_text = text.clone();
        }
        if i % 10 == 0 {
            println!(" [chunk {}]", i);
        }
    }

    // Finalize
    let final_update = session.finalize()?;
    all_text.push_str(&final_update.finalized_text);
    println!("\n\nFinal: {}", all_text);

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_encoder_cache_streaming() -> Result<(), Box<dyn std::error::Error>> {
    use rosellas::EncoderCacheConfig;

    let audio_path = test_audio_path();
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    // Create encoder-cache streaming session
    let config = EncoderCacheConfig::default();
    let mut session = model.into_encoder_cache_stream(config)?;

    // Load audio
    let audio = load_audio(&audio_path, 16000)?;

    // Process in 500ms chunks (8000 samples at 16kHz)
    let chunk_size = 8000;
    let mut all_text = String::new();

    println!("\n=== STREAMING TRANSCRIPTION (ENCODER-CACHE) ===");
    for (i, chunk) in audio.chunks(chunk_size).enumerate() {
        let update = session.add_audio(chunk)?;
        let text = &update.partial_text;
        if !text.is_empty() {
            print!("{}", text);
            all_text = text.clone();
        }
        if i % 10 == 0 {
            println!(" [chunk {}]", i);
        }
    }

    // Finalize
    let final_update = session.finalize()?;
    all_text.push_str(&final_update.finalized_text);
    println!("\n\nFinal: {}", all_text);

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_sliding_window_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let audio_path = test_audio_path();
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    // Create sliding window session
    let config = SlidingWindowConfig::default();
    let mut session = model.into_sliding_window(config)?;

    // Load audio
    let audio = load_audio(&audio_path, 16000)?;

    // Process in 500ms chunks (8000 samples at 16kHz)
    let chunk_size = 8000;
    let mut all_text = String::new();

    println!("\n=== SLIDING WINDOW STREAMING ===");
    for (i, chunk) in audio.chunks(chunk_size).enumerate() {
        let update = session.add_audio(chunk)?;
        let text = &update.partial_text;
        if !text.is_empty() {
            print!("{}", text);
            all_text.push_str(text);
        }
        if i % 10 == 0 {
            println!(" [chunk {}]", i);
        }
    }

    // Finalize
    let final_update = session.finalize()?;
    println!("\n\nFinal: {}", final_update.finalized_text);

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_verified_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let audio_path = test_audio_path();
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    // Create verified streaming session
    let config = VerifiedStreamingConfig::default();
    let mut session = model.into_verified_stream(config)?;

    // Load audio
    let audio = load_audio(&audio_path, 16000)?;

    // Process in 500ms chunks (8000 samples at 16kHz)
    let chunk_size = 8000;

    println!("\n=== VERIFIED STREAMING ===");
    println!("Greedy: 5s window, ~500ms updates (tentative)");
    println!("Stable: every ~5s (verified, advances frontier)");
    println!();

    for (i, chunk) in audio.chunks(chunk_size).enumerate() {
        let update = session.add_audio(chunk)?;

        // Show verified text in brackets, tentative after
        if !update.text.is_empty() {
            let verified_len = update.verified_text.len();
            if verified_len > 0 {
                print!("\r[{}] ", update.verified_text);
            }
            // Show tentative portion differently
            let tentative = &update.text[verified_len..];
            if !tentative.is_empty() {
                print!("~{}~", tentative);
            }
            print!(" (frontier: {}ms)", update.frontier_ms);
            std::io::Write::flush(&mut std::io::stdout())?;
        }

        if i % 10 == 0 && i > 0 {
            println!(" [chunk {}]", i);
        }
    }

    // Finalize
    let final_update = session.finalize()?;
    println!("\n\nFinal verified: {}", final_update.verified_text);
    println!("Final full: {}", final_update.text);
    println!("Final frontier: {}ms", final_update.frontier_ms);

    // Print timestamps for comparison with batch
    println!("\n=== STREAMING TIMESTAMPS ===");
    for token in &final_update.verified {
        println!(
            "{:>6}ms - {:>6}ms: {}",
            token.abs_start_ms, token.abs_end_ms, token.text
        );
    }

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_batch_vs_streaming_input_wav() -> Result<(), Box<dyn std::error::Error>> {
    // Compare batch vs streaming on input.wav
    let audio_path = std::path::PathBuf::from("/Users/nickpaterno/work/reference/nvidia/input.wav");
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let mut model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    // First: Batch transcription
    println!("\n=== BATCH TRANSCRIPTION (input.wav) ===");
    let batch_result = model.transcribe(&audio_path, rosellas::TranscribeOptions::default())?;
    println!("Text: {}", batch_result.text());

    println!("\nBatch sentences:");
    for sentence in batch_result.sentences() {
        println!(
            "  {:.2}s - {:.2}s: {}",
            sentence.start, sentence.end, sentence.text
        );
    }

    // Second: Streaming transcription
    println!("\n=== STREAMING TRANSCRIPTION (input.wav) ===");
    let config = VerifiedStreamingConfig::default();
    let mut session = model.into_verified_stream(config)?;

    let audio = load_audio(&audio_path, 16000)?;
    println!("Audio: {:.1}s", audio.len() as f32 / 16000.0);

    // Process in 500ms chunks
    for chunk in audio.chunks(8000) {
        let _ = session.add_audio(chunk)?;
    }

    let final_update = session.finalize()?;
    println!("Text: {}", final_update.verified_text);

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_batch_vs_streaming_two_wav() -> Result<(), Box<dyn std::error::Error>> {
    // Compare batch vs streaming on two.wav
    let audio_path = std::path::PathBuf::from("/Users/nickpaterno/work/reference/nvidia/two.wav");
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let mut model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    // First: Batch transcription
    println!("\n=== BATCH TRANSCRIPTION (two.wav) ===");
    let batch_result = model.transcribe(&audio_path, rosellas::TranscribeOptions::default())?;
    println!("Text: {}", batch_result.text());

    // Print batch timestamps
    println!("\nBatch sentences:");
    for sentence in batch_result.sentences() {
        println!(
            "  {:.2}s - {:.2}s: {}",
            sentence.start, sentence.end, sentence.text
        );
    }

    // Second: Streaming transcription
    println!("\n=== STREAMING TRANSCRIPTION (two.wav) ===");
    let config = VerifiedStreamingConfig::default();
    let mut session = model.into_verified_stream(config)?;

    let audio = load_audio(&audio_path, 16000)?;
    println!("Audio: {:.1}s", audio.len() as f32 / 16000.0);

    // Process in 500ms chunks
    for chunk in audio.chunks(8000) {
        let _ = session.add_audio(chunk)?;
    }

    let final_update = session.finalize()?;
    println!("Text: {}", final_update.verified_text);

    // Print streaming timestamps
    println!("\nStreaming timestamps:");
    for token in &final_update.verified {
        println!(
            "  {}ms - {}ms: {}",
            token.abs_start_ms,
            token.abs_end_ms,
            token.text.replace('▁', " ")
        );
    }

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_verified_streaming_two_wav() -> Result<(), Box<dyn std::error::Error>> {
    // Test on two.wav to compare timestamps with batch
    let audio_path = std::path::PathBuf::from("/Users/nickpaterno/work/reference/nvidia/two.wav");
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    let config = VerifiedStreamingConfig::default();
    let mut session = model.into_verified_stream(config)?;

    let audio = load_audio(&audio_path, 16000)?;
    println!("Audio: {:.1}s", audio.len() as f32 / 16000.0);

    // Process in 500ms chunks
    for chunk in audio.chunks(8000) {
        let _ = session.add_audio(chunk)?;
    }

    let final_update = session.finalize()?;

    println!("\n=== STREAMING OUTPUT (two.wav) ===");
    println!("Text: {}", final_update.verified_text);

    // Output SRT format
    println!("\n=== SRT FORMAT ===\n");

    fn format_srt_time(ms: u32) -> String {
        let hours = ms / 3_600_000;
        let minutes = (ms % 3_600_000) / 60_000;
        let seconds = (ms % 60_000) / 1000;
        let millis = ms % 1000;
        format!("{:02}:{:02}:{:02},{:03}", hours, minutes, seconds, millis)
    }

    // Group tokens into sentences
    let mut current_sentence = Vec::new();
    let mut srt_idx = 1u32;

    for token in &final_update.verified {
        current_sentence.push(token);

        let is_sentence_end = token.text.ends_with('.')
            || token.text.ends_with('?')
            || token.text.ends_with('!')
            || token.text == "."
            || token.text == "?"
            || token.text == "!";

        if is_sentence_end && !current_sentence.is_empty() {
            let start_ms = current_sentence
                .first()
                .map(|t| t.abs_start_ms)
                .unwrap_or(0);
            let end_ms = current_sentence.last().map(|t| t.abs_end_ms).unwrap_or(0);
            let text: String = current_sentence
                .iter()
                .map(|t| t.text.replace('▁', " "))
                .collect::<String>()
                .trim()
                .to_string();

            if !text.is_empty() {
                println!("{}", srt_idx);
                println!(
                    "{} --> {}",
                    format_srt_time(start_ms),
                    format_srt_time(end_ms)
                );
                println!("{}", text);
                println!();
                srt_idx += 1;
            }
            current_sentence.clear();
        }
    }

    // Remaining tokens
    if !current_sentence.is_empty() {
        let start_ms = current_sentence
            .first()
            .map(|t| t.abs_start_ms)
            .unwrap_or(0);
        let end_ms = current_sentence.last().map(|t| t.abs_end_ms).unwrap_or(0);
        let text: String = current_sentence
            .iter()
            .map(|t| t.text.replace('▁', " "))
            .collect::<String>()
            .trim()
            .to_string();

        if !text.is_empty() {
            println!("{}", srt_idx);
            println!(
                "{} --> {}",
                format_srt_time(start_ms),
                format_srt_time(end_ms)
            );
            println!("{}", text);
            println!();
        }
    }

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_live_streaming_simulation() -> Result<(), Box<dyn std::error::Error>> {
    //! Simulates real-time streaming and shows what live display would show at each step.
    //! This helps diagnose issues where final output is good but live output is incomplete.

    let audio_path = std::path::PathBuf::from("/Users/nickpaterno/work/reference/nvidia/two.wav");
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    fn format_srt_time(ms: u32) -> String {
        let hours = ms / 3_600_000;
        let minutes = (ms % 3_600_000) / 60_000;
        let seconds = (ms % 60_000) / 1000;
        let millis = ms % 1000;
        format!("{:02}:{:02}:{:02},{:03}", hours, minutes, seconds, millis)
    }

    println!("Loading model...");
    let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    let config = VerifiedStreamingConfig::default();
    let mut session = model.into_verified_stream(config)?;

    let audio = load_audio(&audio_path, 16000)?;
    println!(
        "Audio: {:.1}s ({} samples)",
        audio.len() as f32 / 16000.0,
        audio.len()
    );

    println!("\n============================================================");
    println!("=== LIVE STREAMING SIMULATION ===");
    println!("============================================================\n");

    // Track state for SRT-like display
    let mut last_utterance_end_ms: u32 = 0;
    let mut pending_boundary: Option<u32> = None; // Applied on next utterance start
    let mut was_in_utterance = false;
    let mut utterance_count = 0;

    // Process in 500ms chunks (8000 samples at 16kHz) - like real-time
    for (chunk_idx, chunk) in audio.chunks(8000).enumerate() {
        let update = session.add_audio(chunk)?;

        let time_s = (chunk_idx + 1) as f32 * 0.5;

        // Detect utterance transitions
        let utterance_just_ended = was_in_utterance && !update.in_utterance;
        let utterance_just_started = !was_in_utterance && update.in_utterance;

        if utterance_just_started {
            utterance_count += 1;
            println!(
                "[{:.1}s] === UTTERANCE {} STARTED ===",
                time_s, utterance_count
            );
        }

        // Show VAD state
        let vad_indicator = match update.vad_event {
            rosellas::VadEvent::SpeechStart => "🎤 START",
            rosellas::VadEvent::Speaking { .. } => "🔊 SPEAKING",
            rosellas::VadEvent::SpeechEnd => "⏸ END",
            rosellas::VadEvent::Silent => "🔇 SILENT",
        };

        // Show what live display would show (filtered by last_utterance_end_ms)
        let current_tentative: Vec<_> = update
            .tentative
            .iter()
            .filter(|t| t.abs_start_ms >= last_utterance_end_ms)
            .collect();
        let current_verified: Vec<_> = update
            .verified
            .iter()
            .filter(|t| t.abs_start_ms >= last_utterance_end_ms)
            .collect();

        let display_text = if !current_tentative.is_empty() {
            current_tentative
                .iter()
                .map(|t| t.text.replace('▁', " "))
                .collect::<String>()
                .trim()
                .to_string()
        } else if !current_verified.is_empty() {
            current_verified
                .iter()
                .map(|t| t.text.replace('▁', " "))
                .collect::<String>()
                .trim()
                .to_string()
        } else {
            "(empty)".to_string()
        };

        let (start_ms, end_ms) = if !current_tentative.is_empty() {
            (
                current_tentative
                    .first()
                    .map(|t| t.abs_start_ms)
                    .unwrap_or(0),
                current_tentative.last().map(|t| t.abs_end_ms).unwrap_or(0),
            )
        } else if !current_verified.is_empty() {
            (
                current_verified
                    .first()
                    .map(|t| t.abs_start_ms)
                    .unwrap_or(0),
                current_verified.last().map(|t| t.abs_end_ms).unwrap_or(0),
            )
        } else {
            (0, 0)
        };

        // Print what live display would show
        println!(
            "[{:.1}s] {} | tentative={} verified={} | {} --> {} | {}",
            time_s,
            vad_indicator,
            update.tentative.len(),
            update.verified.len(),
            format_srt_time(start_ms),
            format_srt_time(end_ms),
            if display_text.len() > 60 {
                format!("{}...", &display_text[..60])
            } else {
                display_text.clone()
            }
        );

        // Update boundary when NEW utterance STARTS (not on utterance end)
        // This keeps previous utterance visible during silence
        if utterance_just_started {
            // Set boundary to previous utterance's end (or current if none)
            let new_boundary = if let Some(last) = pending_boundary {
                last
            } else {
                update.frontier_ms
            };
            if new_boundary > last_utterance_end_ms {
                println!(
                    "[{:.1}s] === NEW UTTERANCE, boundary updated: {}ms -> {}ms",
                    time_s, last_utterance_end_ms, new_boundary
                );
                last_utterance_end_ms = new_boundary;
            }
            pending_boundary = None;
        }

        // Record pending boundary when utterance ends (applied on next start)
        if utterance_just_ended {
            let new_boundary = update
                .verified
                .last()
                .map(|t| t.abs_end_ms)
                .or_else(|| update.tentative.last().map(|t| t.abs_end_ms))
                .unwrap_or(update.frontier_ms);
            pending_boundary = Some(new_boundary);
            println!(
                "[{:.1}s] === UTTERANCE ENDED === pending boundary: {}ms",
                time_s, new_boundary
            );
        }

        was_in_utterance = update.in_utterance;
    }

    // Finalize
    println!("\n============================================================");
    println!("=== FINAL BATCH OUTPUT ===");
    println!("============================================================\n");

    let final_update = session.finalize()?;

    // Group into sentences for SRT
    let mut current_sentence = Vec::new();
    let mut srt_idx = 1u32;

    for token in &final_update.verified {
        current_sentence.push(token);

        let text_trimmed = token.text.trim_start_matches('▁');
        let is_sentence_end = text_trimmed.ends_with('.')
            || text_trimmed.ends_with('?')
            || text_trimmed.ends_with('!')
            || text_trimmed == "."
            || text_trimmed == "?"
            || text_trimmed == "!";

        if is_sentence_end && !current_sentence.is_empty() {
            let start_ms = current_sentence
                .first()
                .map(|t| t.abs_start_ms)
                .unwrap_or(0);
            let end_ms = current_sentence.last().map(|t| t.abs_end_ms).unwrap_or(0);
            let text: String = current_sentence
                .iter()
                .map(|t| t.text.replace('▁', " "))
                .collect::<String>()
                .trim()
                .to_string();

            if !text.is_empty() {
                println!("{}", srt_idx);
                println!(
                    "{} --> {}",
                    format_srt_time(start_ms),
                    format_srt_time(end_ms)
                );
                println!("{}", text);
                println!();
                srt_idx += 1;
            }
            current_sentence.clear();
        }
    }

    if !current_sentence.is_empty() {
        let start_ms = current_sentence
            .first()
            .map(|t| t.abs_start_ms)
            .unwrap_or(0);
        let end_ms = current_sentence.last().map(|t| t.abs_end_ms).unwrap_or(0);
        let text: String = current_sentence
            .iter()
            .map(|t| t.text.replace('▁', " "))
            .collect::<String>()
            .trim()
            .to_string();

        if !text.is_empty() {
            println!("{}", srt_idx);
            println!(
                "{} --> {}",
                format_srt_time(start_ms),
                format_srt_time(end_ms)
            );
            println!("{}", text);
            println!();
        }
    }

    println!("Final text: {}", final_update.verified_text);

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_batch_vs_streaming_srt_two_wav() -> Result<(), Box<dyn std::error::Error>> {
    // Side-by-side comparison of batch vs streaming SRT output
    let audio_path = std::path::PathBuf::from("/Users/nickpaterno/work/reference/nvidia/two.wav");
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    fn format_srt_time(ms: u32) -> String {
        let hours = ms / 3_600_000;
        let minutes = (ms % 3_600_000) / 60_000;
        let seconds = (ms % 60_000) / 1000;
        let millis = ms % 1000;
        format!("{:02}:{:02}:{:02},{:03}", hours, minutes, seconds, millis)
    }

    println!("Loading model...");
    let mut model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    // =========================================================================
    // BATCH SRT
    // =========================================================================
    println!("\n============================================================");
    println!("=== BATCH SRT (two.wav) ===");
    println!("============================================================\n");

    let batch_result = model.transcribe(&audio_path, rosellas::TranscribeOptions::default())?;

    // Batch already produces sentences
    for (i, sentence) in batch_result.sentences().iter().enumerate() {
        println!("{}", i + 1);
        println!(
            "{} --> {}",
            format_srt_time((sentence.start * 1000.0) as u32),
            format_srt_time((sentence.end * 1000.0) as u32)
        );
        println!("{}", sentence.text);
        println!();
    }

    // =========================================================================
    // STREAMING SRT
    // =========================================================================
    println!("\n============================================================");
    println!("=== STREAMING SRT (two.wav) ===");
    println!("============================================================\n");

    let config = VerifiedStreamingConfig::default();
    let mut session = model.into_verified_stream(config)?;

    let audio = load_audio(&audio_path, 16000)?;

    // Process in 500ms chunks (simulating real-time)
    for chunk in audio.chunks(8000) {
        let _ = session.add_audio(chunk)?;
    }

    let final_update = session.finalize()?;

    // Group streaming tokens into sentences for SRT
    let mut current_sentence = Vec::new();
    let mut srt_idx = 1u32;

    for token in &final_update.verified {
        current_sentence.push(token);

        // Check for sentence boundary
        let text_trimmed = token.text.trim_start_matches('▁');
        let is_sentence_end = text_trimmed.ends_with('.')
            || text_trimmed.ends_with('?')
            || text_trimmed.ends_with('!')
            || text_trimmed == "."
            || text_trimmed == "?"
            || text_trimmed == "!";

        if is_sentence_end && !current_sentence.is_empty() {
            let start_ms = current_sentence
                .first()
                .map(|t| t.abs_start_ms)
                .unwrap_or(0);
            let end_ms = current_sentence.last().map(|t| t.abs_end_ms).unwrap_or(0);
            let text: String = current_sentence
                .iter()
                .map(|t| t.text.replace('▁', " "))
                .collect::<String>()
                .trim()
                .to_string();

            if !text.is_empty() {
                println!("{}", srt_idx);
                println!(
                    "{} --> {}",
                    format_srt_time(start_ms),
                    format_srt_time(end_ms)
                );
                println!("{}", text);
                println!();
                srt_idx += 1;
            }
            current_sentence.clear();
        }
    }

    // Output remaining tokens
    if !current_sentence.is_empty() {
        let start_ms = current_sentence
            .first()
            .map(|t| t.abs_start_ms)
            .unwrap_or(0);
        let end_ms = current_sentence.last().map(|t| t.abs_end_ms).unwrap_or(0);
        let text: String = current_sentence
            .iter()
            .map(|t| t.text.replace('▁', " "))
            .collect::<String>()
            .trim()
            .to_string();

        if !text.is_empty() {
            println!("{}", srt_idx);
            println!(
                "{} --> {}",
                format_srt_time(start_ms),
                format_srt_time(end_ms)
            );
            println!("{}", text);
            println!();
        }
    }

    // =========================================================================
    // COMPARISON SUMMARY
    // =========================================================================
    println!("\n============================================================");
    println!("=== COMPARISON ===");
    println!("============================================================");
    println!("Batch text:     {}", batch_result.text());
    println!("Streaming text: {}", final_update.verified_text);
    println!(
        "Match: {}",
        batch_result.text() == final_update.verified_text
    );

    Ok(())
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_long_pauses_streaming() -> Result<(), Box<dyn std::error::Error>> {
    //! Test streaming with long pauses between utterances.
    //! This file has multiple sentences with significant gaps between them.

    let audio_path =
        std::path::PathBuf::from("/Users/nickpaterno/work/reference/nvidia/long_pauses.wav");
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    fn format_srt_time(ms: u32) -> String {
        let hours = ms / 3_600_000;
        let minutes = (ms % 3_600_000) / 60_000;
        let seconds = (ms % 60_000) / 1000;
        let millis = ms % 1000;
        format!("{:02}:{:02}:{:02},{:03}", hours, minutes, seconds, millis)
    }

    println!("Loading model...");
    let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    let config = VerifiedStreamingConfig::default();
    let mut session = model.into_verified_stream(config)?;

    let audio = load_audio(&audio_path, 16000)?;
    println!(
        "Audio: {:.1}s ({} samples)",
        audio.len() as f32 / 16000.0,
        audio.len()
    );

    println!("\n============================================================");
    println!("=== LIVE STREAMING SIMULATION (long_pauses.wav) ===");
    println!("============================================================\n");

    // Track state for display
    let mut last_utterance_end_ms: u32 = 0;
    let mut pending_boundary: Option<u32> = None;
    let mut was_in_utterance = false;
    let mut utterance_count = 0;

    // Process in 500ms chunks (8000 samples at 16kHz)
    for (chunk_idx, chunk) in audio.chunks(8000).enumerate() {
        let update = session.add_audio(chunk)?;

        let time_s = (chunk_idx + 1) as f32 * 0.5;

        // Detect transitions
        let utterance_just_started = update.in_utterance && !was_in_utterance;
        let utterance_just_ended = !update.in_utterance && was_in_utterance;

        if utterance_just_started {
            utterance_count += 1;
            println!(
                "[{:.1}s] === UTTERANCE {} STARTED ===",
                time_s, utterance_count
            );
        }

        // Show VAD state (condensed for long files)
        let vad_indicator = if update.in_utterance {
            "SPEAKING"
        } else {
            "SILENT"
        };

        // Get display text
        let current_tentative: Vec<_> = update
            .tentative
            .iter()
            .filter(|t| t.abs_start_ms >= last_utterance_end_ms)
            .collect();

        let display_text = if !current_tentative.is_empty() {
            current_tentative
                .iter()
                .map(|t| t.text.replace('▁', " "))
                .collect::<String>()
                .trim()
                .to_string()
        } else {
            "(waiting)".to_string()
        };

        let (start_ms, end_ms) = if !current_tentative.is_empty() {
            (
                current_tentative
                    .first()
                    .map(|t| t.abs_start_ms)
                    .unwrap_or(0),
                current_tentative.last().map(|t| t.abs_end_ms).unwrap_or(0),
            )
        } else {
            (0, 0)
        };

        // Only print on transitions or during speech
        if utterance_just_started || utterance_just_ended || update.in_utterance {
            println!(
                "[{:.1}s] {} | {} --> {} | {}",
                time_s,
                vad_indicator,
                format_srt_time(start_ms),
                format_srt_time(end_ms),
                if display_text.len() > 70 {
                    format!("{}...", &display_text[..70])
                } else {
                    display_text.clone()
                }
            );
        }

        // Update boundary when NEW utterance STARTS
        if utterance_just_started {
            if let Some(last) = pending_boundary {
                if last > last_utterance_end_ms {
                    last_utterance_end_ms = last;
                }
            }
            pending_boundary = None;
        }

        // Record pending boundary when utterance ends
        if utterance_just_ended {
            let new_boundary = update
                .tentative
                .last()
                .map(|t| t.abs_end_ms)
                .unwrap_or(update.frontier_ms);
            pending_boundary = Some(new_boundary);
            println!(
                "[{:.1}s] === UTTERANCE {} ENDED ===",
                time_s, utterance_count
            );
        }

        was_in_utterance = update.in_utterance;
    }

    // Finalize
    println!("\n============================================================");
    println!("=== FINAL BATCH OUTPUT ===");
    println!("============================================================\n");

    let final_update = session.finalize()?;

    // Group into sentences for SRT
    let mut current_sentence = Vec::new();
    let mut srt_idx = 1u32;

    for token in &final_update.verified {
        current_sentence.push(token);

        let text_trimmed = token.text.trim_start_matches('▁');
        let is_sentence_end = text_trimmed.ends_with('.')
            || text_trimmed.ends_with('?')
            || text_trimmed.ends_with('!')
            || text_trimmed == "."
            || text_trimmed == "?"
            || text_trimmed == "!";

        if is_sentence_end && !current_sentence.is_empty() {
            let start_ms = current_sentence
                .first()
                .map(|t| t.abs_start_ms)
                .unwrap_or(0);
            let end_ms = current_sentence.last().map(|t| t.abs_end_ms).unwrap_or(0);
            let text: String = current_sentence
                .iter()
                .map(|t| t.text.replace('▁', " "))
                .collect::<String>()
                .trim()
                .to_string();

            if !text.is_empty() {
                println!("{}", srt_idx);
                println!(
                    "{} --> {}",
                    format_srt_time(start_ms),
                    format_srt_time(end_ms)
                );
                println!("{}", text);
                println!();
                srt_idx += 1;
            }
            current_sentence.clear();
        }
    }

    // Output remaining tokens
    if !current_sentence.is_empty() {
        let start_ms = current_sentence
            .first()
            .map(|t| t.abs_start_ms)
            .unwrap_or(0);
        let end_ms = current_sentence.last().map(|t| t.abs_end_ms).unwrap_or(0);
        let text: String = current_sentence
            .iter()
            .map(|t| t.text.replace('▁', " "))
            .collect::<String>()
            .trim()
            .to_string();

        if !text.is_empty() {
            println!("{}", srt_idx);
            println!(
                "{} --> {}",
                format_srt_time(start_ms),
                format_srt_time(end_ms)
            );
            println!("{}", text);
            println!();
        }
    }

    println!("Total utterances detected: {}", utterance_count);
    println!("Final text: {}", final_update.verified_text);

    Ok(())
}

/// Snapshot of streaming state at a point in time
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct StreamingSnapshot {
    chunk_idx: usize,
    time_s: f32,
    in_utterance: bool,
    vad_event: String,
    tentative_text: String,
    tentative_count: usize,
    verified_text: String,
    verified_count: usize,
    frontier_ms: u32,
    latency_ms: f32,
}

/// Analysis results for live streaming quality
#[derive(Debug, Default)]
struct LiveStreamingAnalysis {
    total_chunks: usize,
    chunks_with_content: usize,
    chunks_during_speech: usize,
    chunks_during_speech_with_content: usize,

    // Content stability
    content_disappeared_count: usize, // Text present then gone
    content_regression_examples: Vec<(usize, String, String)>, // (chunk, before, after)

    // Coverage gaps
    gap_chunks: Vec<usize>, // Chunks during speech with no content
    max_gap_duration_ms: u32,

    // Latency tracking
    first_content_chunk: Option<usize>,
    first_speech_chunk: Option<usize>,

    // Convergence
    tentative_changes: usize, // How often tentative text changed
    total_tentative_chars_changed: usize,
}

#[test]
#[ignore] // Requires model to be downloaded
fn test_live_streaming_quality() -> Result<(), Box<dyn std::error::Error>> {
    //! Comprehensive test of LIVE streaming output quality.
    //! This tests what users actually see during real-time transcription,
    //! NOT the final batch verification pass.

    let audio_path = std::path::PathBuf::from("/Users/nickpaterno/work/reference/nvidia/two.wav");
    if !audio_path.exists() {
        eprintln!("Skipping test, audio file not found: {:?}", audio_path);
        return Ok(());
    }

    println!("Loading model...");
    let model = Parakeet::from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")?
        .bf16()
        .build()?;

    let config = VerifiedStreamingConfig::default();
    let mut session = model.into_verified_stream(config)?;

    let audio = load_audio(&audio_path, 16000)?;
    let total_duration_s = audio.len() as f32 / 16000.0;
    println!("Audio: {:.1}s ({} samples)", total_duration_s, audio.len());

    println!("\n{}", "=".repeat(70));
    println!("=== LIVE STREAMING QUALITY TEST ===");
    println!("{}\n", "=".repeat(70));

    // Collect snapshots from each chunk
    let mut snapshots: Vec<StreamingSnapshot> = Vec::new();

    // Process in 500ms chunks (8000 samples at 16kHz) - simulating real-time
    for (chunk_idx, chunk) in audio.chunks(8000).enumerate() {
        let update = session.add_audio(chunk)?;
        let time_s = (chunk_idx + 1) as f32 * 0.5;

        let vad_event = match update.vad_event {
            rosellas::VadEvent::SpeechStart => "START",
            rosellas::VadEvent::Speaking { .. } => "SPEAKING",
            rosellas::VadEvent::SpeechEnd => "END",
            rosellas::VadEvent::Silent => "SILENT",
        };

        let tentative_text: String = update
            .tentative
            .iter()
            .map(|t| t.text.replace('▁', " "))
            .collect::<String>()
            .trim()
            .to_string();

        let verified_text: String = update
            .verified
            .iter()
            .map(|t| t.text.replace('▁', " "))
            .collect::<String>()
            .trim()
            .to_string();

        snapshots.push(StreamingSnapshot {
            chunk_idx,
            time_s,
            in_utterance: update.in_utterance,
            vad_event: vad_event.to_string(),
            tentative_text,
            tentative_count: update.tentative.len(),
            verified_text,
            verified_count: update.verified.len(),
            frontier_ms: update.frontier_ms,
            latency_ms: update.latency_ms,
        });
    }

    // Analyze the snapshots
    let analysis = analyze_live_streaming(&snapshots);

    // Get final batch output for comparison
    let final_update = session.finalize()?;
    let final_text = final_update.verified_text.clone();

    // Print detailed chunk-by-chunk log
    println!("=== CHUNK-BY-CHUNK LIVE OUTPUT ===\n");
    for snap in &snapshots {
        let content = if !snap.tentative_text.is_empty() {
            &snap.tentative_text
        } else if !snap.verified_text.is_empty() {
            &snap.verified_text
        } else {
            "(empty)"
        };

        let truncated = if content.len() > 60 {
            format!("{}...", &content[..60])
        } else {
            content.to_string()
        };

        let marker = if snap.in_utterance && content == "(empty)" {
            " ⚠️ GAP"
        } else {
            ""
        };

        println!(
            "[{:>5.1}s] {:>8} | tent={:<3} ver={:<3} | {}{}",
            snap.time_s,
            snap.vad_event,
            snap.tentative_count,
            snap.verified_count,
            truncated,
            marker
        );
    }

    // Print analysis summary
    println!("\n{}", "=".repeat(70));
    println!("=== LIVE STREAMING ANALYSIS ===");
    println!("{}\n", "=".repeat(70));

    println!("Coverage:");
    println!("  Total chunks: {}", analysis.total_chunks);
    println!(
        "  Chunks with content: {} ({:.1}%)",
        analysis.chunks_with_content,
        100.0 * analysis.chunks_with_content as f32 / analysis.total_chunks as f32
    );
    println!("  Chunks during speech: {}", analysis.chunks_during_speech);
    println!(
        "  Chunks during speech with content: {} ({:.1}%)",
        analysis.chunks_during_speech_with_content,
        if analysis.chunks_during_speech > 0 {
            100.0 * analysis.chunks_during_speech_with_content as f32
                / analysis.chunks_during_speech as f32
        } else {
            0.0
        }
    );

    println!("\nStability:");
    println!(
        "  Content disappeared: {} times",
        analysis.content_disappeared_count
    );
    if !analysis.content_regression_examples.is_empty() {
        println!("  Regression examples:");
        for (chunk, before, after) in &analysis.content_regression_examples {
            println!(
                "    Chunk {}: '{}' -> '{}'",
                chunk,
                if before.len() > 30 {
                    format!("{}...", &before[..30])
                } else {
                    before.clone()
                },
                if after.len() > 30 {
                    format!("{}...", &after[..30])
                } else {
                    after.clone()
                }
            );
        }
    }

    println!("\nGaps:");
    println!(
        "  Gap chunks (speech but no content): {:?}",
        analysis.gap_chunks
    );
    println!("  Max gap duration: {}ms", analysis.max_gap_duration_ms);

    println!("\nLatency:");
    if let (Some(first_speech), Some(first_content)) =
        (analysis.first_speech_chunk, analysis.first_content_chunk)
    {
        let latency_chunks = first_content as i32 - first_speech as i32;
        println!(
            "  First speech at chunk {}, first content at chunk {}",
            first_speech, first_content
        );
        println!(
            "  Content latency: {} chunks ({:.0}ms)",
            latency_chunks,
            latency_chunks as f32 * 500.0
        );
    }

    println!("\nConvergence:");
    println!("  Tentative text changes: {}", analysis.tentative_changes);
    println!(
        "  Total chars changed: {}",
        analysis.total_tentative_chars_changed
    );

    // Compare live output to final batch
    println!("\n{}", "=".repeat(70));
    println!("=== LIVE vs FINAL COMPARISON ===");
    println!("{}\n", "=".repeat(70));

    // Get the last non-empty live output
    let last_live_content: String = snapshots
        .iter()
        .rev()
        .find(|s| !s.tentative_text.is_empty() || !s.verified_text.is_empty())
        .map(|s| {
            if !s.tentative_text.is_empty() {
                &s.tentative_text
            } else {
                &s.verified_text
            }
        })
        .cloned()
        .unwrap_or_default();

    println!("Last live output: {}", last_live_content);
    println!("Final batch output: {}", final_text);
    println!("Match: {}", last_live_content == final_text);

    // Quality score
    let coverage_score = if analysis.chunks_during_speech > 0 {
        analysis.chunks_during_speech_with_content as f32 / analysis.chunks_during_speech as f32
    } else {
        1.0
    };
    let stability_score = 1.0
        - (analysis.content_disappeared_count as f32 / analysis.total_chunks.max(1) as f32)
            .min(1.0);
    let gap_score = 1.0
        - (analysis.gap_chunks.len() as f32 / analysis.chunks_during_speech.max(1) as f32).min(1.0);

    let overall_score = (coverage_score + stability_score + gap_score) / 3.0;

    println!("\n{}", "=".repeat(70));
    println!("=== QUALITY SCORES ===");
    println!("{}\n", "=".repeat(70));
    println!("  Coverage score:  {:.1}%", coverage_score * 100.0);
    println!("  Stability score: {:.1}%", stability_score * 100.0);
    println!("  Gap-free score:  {:.1}%", gap_score * 100.0);
    println!("  ─────────────────────");
    println!("  OVERALL SCORE:   {:.1}%", overall_score * 100.0);

    // Assert minimum quality thresholds
    assert!(
        coverage_score >= 0.5,
        "Coverage too low: {:.1}%",
        coverage_score * 100.0
    );
    assert!(
        stability_score >= 0.8,
        "Too many content regressions: {}",
        analysis.content_disappeared_count
    );
    assert!(gap_score >= 0.5, "Too many gaps during speech");

    Ok(())
}

fn analyze_live_streaming(snapshots: &[StreamingSnapshot]) -> LiveStreamingAnalysis {
    let mut analysis = LiveStreamingAnalysis::default();
    analysis.total_chunks = snapshots.len();

    let mut prev_content = String::new();
    let mut prev_had_content = false;
    let mut in_gap = false;
    let mut gap_start_ms: u32 = 0;

    for (i, snap) in snapshots.iter().enumerate() {
        let current_content = if !snap.tentative_text.is_empty() {
            snap.tentative_text.clone()
        } else {
            snap.verified_text.clone()
        };
        let has_content = !current_content.is_empty();

        // Track content presence
        if has_content {
            analysis.chunks_with_content += 1;
            if analysis.first_content_chunk.is_none() {
                analysis.first_content_chunk = Some(i);
            }
        }

        // Track speech chunks
        if snap.in_utterance {
            analysis.chunks_during_speech += 1;
            if analysis.first_speech_chunk.is_none() {
                analysis.first_speech_chunk = Some(i);
            }

            if has_content {
                analysis.chunks_during_speech_with_content += 1;
            } else {
                analysis.gap_chunks.push(i);
                if !in_gap {
                    in_gap = true;
                    gap_start_ms = (snap.time_s * 1000.0) as u32;
                }
            }
        }

        // Track gap duration
        if in_gap && (has_content || !snap.in_utterance) {
            let gap_end_ms = (snap.time_s * 1000.0) as u32;
            let gap_duration = gap_end_ms - gap_start_ms;
            if gap_duration > analysis.max_gap_duration_ms {
                analysis.max_gap_duration_ms = gap_duration;
            }
            in_gap = false;
        }

        // Track content disappearing (regression)
        if prev_had_content && !has_content && snap.in_utterance {
            analysis.content_disappeared_count += 1;
            if analysis.content_regression_examples.len() < 5 {
                analysis.content_regression_examples.push((
                    i,
                    prev_content.clone(),
                    current_content.clone(),
                ));
            }
        }

        // Track tentative changes
        if current_content != prev_content && has_content {
            analysis.tentative_changes += 1;
            // Calculate chars changed (simple diff)
            let chars_changed = if prev_content.is_empty() {
                current_content.len()
            } else {
                // Count chars that differ
                let common_prefix = prev_content
                    .chars()
                    .zip(current_content.chars())
                    .take_while(|(a, b)| a == b)
                    .count();
                (prev_content.len() - common_prefix) + (current_content.len() - common_prefix)
            };
            analysis.total_tentative_chars_changed += chars_changed;
        }

        prev_content = current_content;
        prev_had_content = has_content;
    }

    analysis
}
