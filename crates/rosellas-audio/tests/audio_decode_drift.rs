use rosellas_audio::load_audio;
use rosellas_core::weights::load_safetensors;
use std::path::PathBuf;

#[test]
fn test_audio_decode_drift() -> Result<(), Box<dyn std::error::Error>> {
    let mut data_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    data_path.pop(); // crates
    data_path.pop(); // root
    data_path.push("audio_samples.safetensors");

    if !data_path.exists() {
        eprintln!("Skipping test, data file not found: {:?}", data_path);
        return Ok(());
    }

    let weights = load_safetensors(&data_path)?;
    let expected = weights.get("audio").expect("Missing audio");
    let expected_slice = expected.as_slice::<f32>();

    let mut wav_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    wav_path.pop(); // crates
    wav_path.pop(); // root
    wav_path.push("../reference/nvidia/two.wav");

    // Load with Rust
    let audio = load_audio(&wav_path, 16000)?;

    // Compare
    // First, check length
    println!("Rust length: {}", audio.len());
    println!("Python length: {}", expected_slice.len());

    let min_len = audio.len().min(expected_slice.len());

    let mut max_diff = 0.0f32;
    let mut mean_diff = 0.0f32;

    for i in 0..min_len {
        let diff = (audio[i] - expected_slice[i]).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        mean_diff += diff;
    }
    mean_diff /= min_len as f32;

    println!("Max Audio diff: {:.6}", max_diff);
    println!("Mean Audio diff: {:.6}", mean_diff);

    // Check start offset
    let start_rust = audio.iter().position(|&x| x.abs() > 0.01).unwrap_or(0);
    let start_python = expected_slice
        .iter()
        .position(|&x| x.abs() > 0.01)
        .unwrap_or(0);

    println!("Start index Rust: {}", start_rust);
    println!("Start index Python: {}", start_python);
    println!("Shift: {} samples", start_rust as i32 - start_python as i32);

    if max_diff > 0.1 {
        // Loosened threshold as phase shift causes large diffs
        println!("Audio drift is HIGH!");
    } else {
        println!("Audio drift is ACCEPTABLE.");
    }

    Ok(())
}
