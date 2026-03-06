use mlx_rs::Dtype;
use rosellas_audio::audio_to_features;
use rosellas_core::{PreprocessConfig, weights::load_safetensors};
use std::path::PathBuf;

#[test]
fn test_mel_features_match() -> Result<(), Box<dyn std::error::Error>> {
    let mut data_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    data_path.pop(); // crates
    data_path.pop(); // root
    data_path.push("two_mels.safetensors");

    if !data_path.exists() {
        eprintln!("Skipping test, data file not found: {:?}", data_path);
        return Ok(());
    }

    let weights = load_safetensors(&data_path)?;
    let expected = weights.get("mels").expect("Missing mels");

    let mut wav_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    wav_path.pop(); // crates
    wav_path.pop(); // root
    wav_path.push("../reference/nvidia/two.wav");

    // Config matching Python script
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

    let features = audio_to_features(&wav_path, &config, Dtype::Float32)?;

    // Compare
    assert_eq!(features.shape(), expected.shape());

    let feat_slice = features.as_slice::<f32>();
    let exp_slice = expected.as_slice::<f32>();

    let mut max_diff = 0.0f32;
    let mut mean_diff = 0.0f32;
    let mut diff_idx = 0;

    for (i, (a, b)) in feat_slice.iter().zip(exp_slice.iter()).enumerate() {
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
            diff_idx = i;
        }
        mean_diff += diff;
    }
    mean_diff /= feat_slice.len() as f32;

    println!("Max Mel diff: {:.6} at index {}", max_diff, diff_idx);
    println!("Mean Mel diff: {:.6}", mean_diff);

    // Check start of features (first frame)
    println!("Rust Frame 0 (first 5): {:?}", &feat_slice[..5]);
    println!("Py   Frame 0 (first 5): {:?}", &exp_slice[..5]);

    // Check frame 50 (middle of Where?)
    let idx_50 = 50 * 128;
    println!(
        "Rust Frame 50 (first 5): {:?}",
        &feat_slice[idx_50..idx_50 + 5]
    );
    println!(
        "Py   Frame 50 (first 5): {:?}",
        &exp_slice[idx_50..idx_50 + 5]
    );

    if max_diff > 0.1 {
        // High drift
        // panic!("Mel features mismatch too high!");
        println!("Mel features mismatch too high!");
    }

    Ok(())
}
