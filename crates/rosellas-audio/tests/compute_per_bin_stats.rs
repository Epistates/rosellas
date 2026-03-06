//! Compute per-bin mel statistics from batch processing.
//!
//! This extracts the mean and std for each mel bin from batch-normalized audio,
//! which can be used as bootstrap values for streaming normalization.

use mlx_rs::Dtype;
use rosellas_audio::{MlxLogMelExtractor, load_audio};
use rosellas_core::PreprocessConfig;
use std::path::PathBuf;

#[test]
fn compute_per_bin_statistics() -> Result<(), Box<dyn std::error::Error>> {
    let audio_path = PathBuf::from("/Users/nickpaterno/work/reference/nvidia/input.wav");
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
    println!(
        "Audio duration: {:.2}s",
        audio.len() as f32 / config.sample_rate as f32
    );

    // Extract raw mel (before normalization)
    let _extractor = MlxLogMelExtractor::new(&config)?;

    // Get raw mel by temporarily using no normalization
    // Actually, let's compute stats from raw log-mel
    let raw_config = PreprocessConfig {
        normalize: "".to_string(), // No normalization
        ..config.clone()
    };

    // Extract raw and normalized mel
    let raw_extractor = MlxLogMelExtractor::new(&raw_config)?;
    let raw_mel = raw_extractor.extract_raw(&audio, Dtype::Float32)?;

    // raw_mel shape: [n_mels, num_frames] = [128, 1906]
    let shape = raw_mel.shape();
    let n_mels = shape[0] as usize;
    let num_frames = shape[1] as usize;

    println!("Raw mel shape: [{}, {}]", n_mels, num_frames);

    let raw_data: Vec<f32> = raw_mel.as_slice().to_vec();

    // Compute per-bin mean and std
    let mut means = vec![0.0f64; n_mels];
    let mut stds = vec![0.0f64; n_mels];

    for bin in 0..n_mels {
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;

        for frame in 0..num_frames {
            let idx = bin * num_frames + frame;
            let val = raw_data[idx] as f64;
            sum += val;
            sum_sq += val * val;
        }

        let mean = sum / num_frames as f64;
        let variance = (sum_sq / num_frames as f64) - mean * mean;
        let std = variance.sqrt().max(1e-6);

        means[bin] = mean;
        stds[bin] = std;
    }

    // Print statistics
    println!("\n=== PER-BIN RAW MEL STATISTICS ===");
    println!("(These are the values BEFORE batch normalization)");
    println!();

    // Print in chunks of 16 for readability
    println!("MEANS (per mel bin):");
    for chunk_start in (0..n_mels).step_by(16) {
        let chunk_end = (chunk_start + 16).min(n_mels);
        print!("  [{:3}-{:3}]: ", chunk_start, chunk_end - 1);
        for i in chunk_start..chunk_end {
            print!("{:7.2} ", means[i]);
        }
        println!();
    }

    println!("\nSTDS (per mel bin):");
    for chunk_start in (0..n_mels).step_by(16) {
        let chunk_end = (chunk_start + 16).min(n_mels);
        print!("  [{:3}-{:3}]: ", chunk_start, chunk_end - 1);
        for i in chunk_start..chunk_end {
            print!("{:7.3} ", stds[i]);
        }
        println!();
    }

    // Print as Rust arrays for copy-paste
    println!("\n=== RUST CODE FOR BOOTSTRAP VALUES ===");
    println!("const MEL_BIN_MEANS: [f64; 128] = [");
    for chunk_start in (0..n_mels).step_by(8) {
        let chunk_end = (chunk_start + 8).min(n_mels);
        print!("    ");
        for i in chunk_start..chunk_end {
            print!("{:.4}, ", means[i]);
        }
        println!();
    }
    println!("];");

    println!("\nconst MEL_BIN_STDS: [f64; 128] = [");
    for chunk_start in (0..n_mels).step_by(8) {
        let chunk_end = (chunk_start + 8).min(n_mels);
        print!("    ");
        for i in chunk_start..chunk_end {
            print!("{:.4}, ", stds[i]);
        }
        println!();
    }
    println!("];");

    // Summary stats
    let mean_min = means.iter().cloned().fold(f64::INFINITY, f64::min);
    let mean_max = means.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let std_min = stds.iter().cloned().fold(f64::INFINITY, f64::min);
    let std_max = stds.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    println!("\n=== SUMMARY ===");
    println!("Mean range: [{:.2}, {:.2}]", mean_min, mean_max);
    println!("Std range: [{:.3}, {:.3}]", std_min, std_max);

    Ok(())
}
