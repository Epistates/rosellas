use mlx_rs::{Array, Dtype, builder::Builder, module::Module, nn, ops};
use rosellas_core::{Result, WeightHelper, WeightMap};

/// Conformer feed-forward module
/// Structure: Linear -> Swish -> Dropout -> Linear -> Dropout
/// Note: LayerNorm is applied in the ConformerBlock before calling this module
pub struct FeedForward {
    linear1: nn::Linear,
    linear2: nn::Linear,
    #[allow(dead_code)]
    dtype: Dtype,
}

impl FeedForward {
    pub fn new(d_model: i32, expansion_factor: i32, _dropout: f32, dtype: Dtype) -> Result<Self> {
        let d_ff = d_model * expansion_factor;

        let linear1 = nn::LinearBuilder::new(d_model, d_ff).bias(false).build()?;
        let linear2 = nn::LinearBuilder::new(d_ff, d_model).bias(false).build()?;

        Ok(Self {
            linear1,
            linear2,
            dtype,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let x = self.linear1.forward(x)?;
        let x = self.swish(&x)?;
        // Note: dropout would be applied here in training mode
        // Keep in input dtype (float32) to match Python parakeet-mlx
        let out = self.linear2.forward(&x)?;
        Ok(out)
    }

    fn swish(&self, x: &Array) -> Result<Array> {
        // swish(x) = x * sigmoid(x) = silu(x)
        let sigmoid_x = ops::sigmoid(x)?;
        Ok(ops::multiply(x, &sigmoid_x)?)
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Weight keys: {prefix}.linear1.weight, {prefix}.linear2.weight
        let helper = WeightHelper::new(weights, prefix);

        if let Some(w) = helper.get_optional("linear1.weight") {
            self.linear1.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(w) = helper.get_optional("linear2.weight") {
            self.linear2.weight = mlx_rs::module::Param::new(w.clone());
        }

        Ok(())
    }
}
