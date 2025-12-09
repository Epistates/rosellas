use mlx_rs::{Array, Dtype};
use rosellas_core::{ConformerConfig, Result, WeightMap};

use super::{ConformerBlock, Subsampling};

/// Full Conformer encoder
/// Structure: Subsampling -> N x ConformerBlock
pub struct ConformerEncoder {
    config: ConformerConfig,
    subsampling: Subsampling,
    layers: Vec<ConformerBlock>,
    #[allow(dead_code)]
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

        // Compute output lengths (for CTC/alignment purposes)
        let input_len = x.shape()[1];
        let lengths = Array::from_int(input_len);

        // Apply conformer blocks
        // Note: Keep computation in input dtype (float32) to match Python parakeet-mlx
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
#[allow(dead_code)]
pub struct EncoderOutput {
    pub features: Array,
    pub lengths: Array,
}

#[allow(dead_code)]
impl EncoderOutput {
    pub fn new(features: Array, lengths: Array) -> Self {
        Self { features, lengths }
    }
}
