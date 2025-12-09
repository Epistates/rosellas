use std::path::PathBuf;
use rosellas_core::weights::load_safetensors;
use rosellas_audio::build_mel_filterbank;

#[test]
fn test_mel_filterbank_drift() -> Result<(), Box<dyn std::error::Error>> {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop(); // crates
    path.pop(); // root
    path.push("mel_filters.safetensors");

    if !path.exists() {
        eprintln!("Skipping test, data file not found: {:?}", path);
        return Ok(());
    }

    let weights = load_safetensors(&path)?;
    let expected = weights.get("mel_filters").expect("Missing mel_filters");

    // Generate Rust filters
    // sr=16000, n_fft=512, n_mels=80, fmin=0.0, fmax=sr/2
    let filters = build_mel_filterbank(16000, 512, 80, 0.0, 8000.0);

    // Convert Vec<Vec<f32>> to linear slice for comparison
    let mut flat_rust = Vec::new();
    for row in &filters {
        flat_rust.extend_from_slice(row);
    }

    // Expected shape [80, 257]
    let expected_slice = expected.as_slice::<f32>();
    
    assert_eq!(flat_rust.len(), expected_slice.len(), "Size mismatch");

    let mut max_diff = 0.0f32;
    let mut mean_diff = 0.0f32;
    
    for (a, b) in flat_rust.iter().zip(expected_slice.iter()) {
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        mean_diff += diff;
    }
    mean_diff /= flat_rust.len() as f32;

    println!("Max Mel Filter diff: {:.9}", max_diff);
    println!("Mean Mel Filter diff: {:.9}", mean_diff);

    // Librosa and manual implementation should match very closely
    if max_diff > 1e-5 {
        panic!("Mel filterbank drift is too high!");
    }

    Ok(())
}
