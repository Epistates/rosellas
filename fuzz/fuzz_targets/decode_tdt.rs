#![no_main]
use libfuzzer_sys::fuzz_target;
use mlx_rs::{Array, Dtype};
use rosellas_decode::{TdtBeamDecoder, BeamSearchConfig};
use rosellas_core::{DecoderConfig, JointConfig, ModelDefaults};

fuzz_target!(|data: &[u8]| {
    if data.len() < 100 {
        return;
    }

    // Seed decoder with dummy configs
    let dec_cfg = DecoderConfig::default();
    let mut joint_cfg = JointConfig::default();
    joint_cfg.jointnet.encoder_hidden = 64;
    joint_cfg.jointnet.pred_hidden = 64;
    joint_cfg.jointnet.joint_hidden = 64;
    
    let defaults = ModelDefaults::default();
    
    let mut decoder = match TdtBeamDecoder::new(&dec_cfg, &joint_cfg, &defaults, Dtype::Float32) {
        Ok(d) => d,
        Err(_) => return,
    };

    // Create a dummy encoder output from fuzzer data
    let seq_len = (data.len() / 256).min(10).max(1) as i32;
    let enc_data: Vec<f32> = data.iter().map(|&b| b as f32 / 255.0).take((seq_len * 64) as usize).collect();
    if enc_data.len() < (seq_len * 64) as usize {
        return;
    }
    
    let encoder_output = match Array::from_slice(&enc_data, &[1, seq_len, 64]) {
        Ok(a) => a,
        Err(_) => return,
    };

    let config = BeamSearchConfig::fast();
    let _ = decoder.decode(&encoder_output, &config);
});
