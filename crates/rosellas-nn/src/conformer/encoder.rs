use mlx_rs::{Array, Dtype};
use rosellas_core::{ConformerConfig, Result, WeightMap};

use super::{ConformerBlock, Subsampling};

/// Full Conformer encoder
/// Structure: Subsampling -> N x ConformerBlock
pub struct ConformerEncoder {
    config: ConformerConfig,
    subsampling: Subsampling,
    layers: Vec<ConformerBlock>,
    dtype: Dtype,
}

impl ConformerEncoder {
    pub fn new(config: ConformerConfig, dtype: Dtype) -> Result<Self> {
        let subsampling = Subsampling::new(&config, dtype)?;

        let mut layers = Vec::with_capacity(config.n_layers as usize);
        for _ in 0..config.n_layers {
            let block = ConformerBlock::new(&config, dtype)?;
            layers.push(block);
        }

        Ok(Self {
            config,
            subsampling,
            layers,
            dtype,
        })
    }

    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<(Array, Array)> {
        // x: [batch, seq, feat_in] (mel spectrogram features)

        // Subsampling: reduces sequence length by factor of 4
        let x = self.subsampling.forward(x)?;

        // Debug: print subsampling output
        let sub_vec: Vec<f32> = x.as_slice().to_vec();
        let hidden = x.shape()[2] as usize;
        eprintln!("DEBUG subsampling output shape: {:?}", x.shape());
        eprintln!("DEBUG subsampling frame 0 first 5: {:?}", &sub_vec[..5]);
        eprintln!("DEBUG subsampling frame 20 first 5: {:?}", &sub_vec[20*hidden..20*hidden+5]);
        eprintln!("DEBUG subsampling frame 50 first 5: {:?}", &sub_vec[50*hidden..50*hidden+5]);

        // Compute output lengths (for CTC/alignment purposes)
        let input_len = x.shape()[1];
        let lengths = Array::from_int(input_len);

        // Apply conformer blocks
        let mut x = x;
        for layer in &mut self.layers {
            x = layer.forward(&x, mask)?;
        }

        Ok((x, lengths))
    }

    pub fn output_length(&self, input_length: i32) -> i32 {
        self.subsampling.output_length(input_length)
    }

    pub fn d_model(&self) -> i32 {
        self.config.d_model
    }

    pub fn n_layers(&self) -> i32 {
        self.config.n_layers
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        eprintln!("DEBUG: Loading encoder weights with prefix '{}'", prefix);
        eprintln!("DEBUG: Available weight keys (first 20):");
        for (i, key) in weights.keys().take(20).enumerate() {
            eprintln!("  {}: {}", i, key);
        }

        // Subsampling expects just the encoder prefix (e.g., "encoder")
        // It internally constructs {prefix}.pre_encode.conv and {prefix}.pre_encode.out
        self.subsampling.load_weights(weights, prefix)?;

        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.load_weights(weights, &format!("{}.layers.{}", prefix, i))?;
        }

        Ok(())
    }
}

/// Encoder output with optional caching for streaming
pub struct EncoderOutput {
    pub features: Array,
    pub lengths: Array,
}

impl EncoderOutput {
    pub fn new(features: Array, lengths: Array) -> Self {
        Self { features, lengths }
    }
}
