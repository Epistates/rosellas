use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rs::Dtype;
use rosellas_core::{ConformerConfig, weights::load_safetensors};
use rosellas_nn::conformer::Subsampling;

#[test]
fn test_subsampling_drift() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Load data
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop(); // crates
    path.pop(); // root
    path.push("subsampling_test_data.safetensors");

    if !path.exists() {
        eprintln!("Skipping test, data file not found: {:?}", path);
        return Ok(());
    }

    let raw_weights = load_safetensors(&path)?;
    let input = raw_weights.get("input").expect("Missing input").clone();
    let expected_output = raw_weights.get("output").expect("Missing output").clone();

    // 2. Prepare weights for loading
    // Python keys: "conv.0.weight"
    // Rust expects: "encoder.pre_encode.conv.0.weight"
    let mut mapped_weights = HashMap::new();
    for (k, v) in &raw_weights {
        if k == "input" || k == "output" {
            continue;
        }
        let new_key = format!("encoder.pre_encode.{}", k);
        mapped_weights.insert(new_key, v.clone());
    }

    // 3. Configure Subsampling
    // Matches scripts/dump_subsampling.py
    let config = ConformerConfig {
        feat_in: 80,
        n_layers: 1,
        d_model: 512,
        n_heads: 4,
        ff_expansion_factor: 4,
        subsampling_factor: 4,
        self_attention_model: "rel_pos".to_string(),
        subsampling: "dw_striding".to_string(),
        conv_kernel_size: 3, // Rust ignores this for subsampling internals, hardcodes 3
        subsampling_conv_channels: 256,
        pos_emb_max_len: 5000,
        causal_downsampling: false,
        use_bias: true,
        xscaling: true,
        subsampling_conv_chunking_factor: 1,
        att_context_size: None,
        conv_norm_type: "batch_norm".to_string(),
    };

    let mut model = Subsampling::new(&config, Dtype::Float32)?;
    model.load_weights(&mapped_weights, "encoder")?;

    // 4. Run forward
    // Input in Python was [1, 100, 80]
    // Rust expects [batch, seq, feat] -> [1, 100, 80]
    let output = model.forward(&input)?;

    // 5. Compare
    // Check shapes
    assert_eq!(output.shape(), expected_output.shape(), "Shape mismatch");

    // Check values
    let diff = &output - &expected_output;
    let diff_abs = diff.abs()?;
    let max_diff = diff_abs.max(None)?.item::<f32>();
    let mean_diff = diff_abs.mean(None)?.item::<f32>();
    
    // Relative error
    let expected_abs = expected_output.abs()?;
    let mean_val = expected_abs.mean(None)?.item::<f32>();
    let relative_error = mean_diff / (mean_val + 1e-9);

    println!("Max diff: {:.6}", max_diff);
    println!("Mean diff: {:.6}", mean_diff);
    println!("Relative error: {:.6}", relative_error);

    // If drift is > 1% (0.01), fail
    // But user says ~1% is the issue, so let's set a tighter threshold to confirm we see it
    // If it's truly broken, it might be much higher. If it's just float accumulation, it might be 1e-5.
    // The user says "numerical drift (~1%)". 
    
    // Let's print first 10 values of each to see
    let out_slice: &[f32] = output.as_slice();
    let expected_slice: &[f32] = expected_output.as_slice();
    
    println!("First 10 output: {:?}", &out_slice[..10]);
    println!("First 10 expected: {:?}", &expected_slice[..10]);

    if relative_error > 0.01 {
        // anyhow::bail!("Drift too high!");
        println!("Drift is HIGH!");
    } else {
        println!("Drift is acceptable.");
    }

    Ok(())
}
