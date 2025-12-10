use mlx_rs::{builder::Builder, module::Module, nn, ops, Array, Dtype};
use rosellas_core::{Result, WeightMap};

use super::DepthwiseConv1d;

/// Conformer convolution module
/// Structure: LayerNorm -> Pointwise Conv (expand) -> GLU -> Depthwise Conv ->
///            BatchNorm -> Swish -> Pointwise Conv (project)
///
/// All convolutions operate in NLC format (batch, length, channels)
pub struct ConvModule {
    #[allow(dead_code)]
    d_model: i32,
    #[allow(dead_code)]
    kernel_size: i32,
    #[allow(dead_code)]
    padding: i32,

    // Layers
    pointwise1: nn::Conv1d, // Expansion: d_model -> 2*d_model
    depthwise: DepthwiseConv1d,
    batch_norm: nn::BatchNorm,
    pointwise2: nn::Conv1d, // Projection: d_model -> d_model
}

impl ConvModule {
    pub fn new(d_model: i32, kernel_size: i32, _expansion_factor: i32, _dtype: Dtype) -> Result<Self> {
        // Pointwise expansion: d_model -> 2 * d_model (for GLU)
        let pointwise1 = nn::Conv1dBuilder::new(d_model, 2 * d_model, 1)
            .bias(true)
            .build()?;

        // Depthwise conv
        let padding = (kernel_size - 1) / 2;
        let depthwise = DepthwiseConv1d::new(d_model, kernel_size, padding)?;

        // Batch norm (operates on features, which is last dim in NLC)
        let batch_norm = nn::BatchNormBuilder::new(d_model).build()?;

        // Pointwise projection: d_model -> d_model
        let pointwise2 = nn::Conv1dBuilder::new(d_model, d_model, 1)
            .bias(true)
            .build()?;

        Ok(Self {
            d_model,
            kernel_size,
            padding,
            pointwise1,
            depthwise,
            batch_norm,
            pointwise2,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        // Input: [batch, seq, d_model] (NLC format)

        // Pointwise expansion
        let x = self.pointwise1.forward(x)?;
        // x shape: [batch, seq, 2*d_model]

        // GLU: split in half along channel axis and apply gate
        let x = self.glu(&x)?;
        // x shape: [batch, seq, d_model]

        // Depthwise conv
        let x = self.depthwise.forward(&x)?;
        // x shape: [batch, seq, d_model]

        // Batch norm (uses running_mean/var in eval mode)
        let x = self.batch_norm.forward(&x)?;

        // Swish activation
        let x = nn::silu(&x)?;

        // Pointwise projection
        let x = self.pointwise2.forward(&x)?;
        // x shape: [batch, seq, d_model]

        Ok(x)
    }

    fn glu(&self, x: &Array) -> Result<Array> {
        // GLU along last dimension (channel axis)
        // Split x into two halves: a and b
        // Return a * sigmoid(b)
        let shape = x.shape();
        let half = shape[2] / 2;

        let (a, b) = self.split_half(x, half)?;

        let gate = ops::sigmoid(&b)?;
        Ok(ops::multiply(&a, &gate)?)
    }

    fn split_half(&self, x: &Array, _half: i32) -> Result<(Array, Array)> {
        // Use ops::split to split into 2 parts along axis -1 (last axis)
        // This produces contiguous arrays unlike take_axis
        let mut parts = ops::split(x, 2, -1)?;
        if parts.len() != 2 {
            return Err(rosellas_core::Error::msg(format!(
                "split returned {} parts, expected 2",
                parts.len()
            )));
        }
        let b = parts.pop().unwrap();
        let a = parts.pop().unwrap();
        Ok((a, b))
    }

    /// Streaming forward pass with causal convolution.
    ///
    /// Uses cache to maintain state for the depthwise convolution.
    /// The pointwise convolutions are stateless (kernel_size=1).
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch, seq, d_model]
    /// * `conv_cache` - Optional cache from previous chunk [batch, d_model, kernel_size-1]
    ///
    /// # Returns
    /// * Output tensor [batch, seq, d_model]
    /// * Updated cache for next chunk
    pub fn forward_streaming(
        &mut self,
        x: &Array,
        conv_cache: Option<&Array>,
    ) -> Result<(Array, Array)> {
        // Input: [batch, seq, d_model] (NLC format)

        // Pointwise expansion (stateless, kernel_size=1)
        let x = self.pointwise1.forward(x)?;
        // x shape: [batch, seq, 2*d_model]

        // GLU: split in half along channel axis and apply gate
        let x = self.glu(&x)?;
        // x shape: [batch, seq, d_model]

        // Depthwise conv with causal cache
        let (x, new_cache) = self.depthwise.forward_causal(&x, conv_cache)?;
        // x shape: [batch, seq, d_model]

        // Batch norm (uses running_mean/var in eval mode)
        let x = self.batch_norm.forward(&x)?;

        // Swish activation
        let x = nn::silu(&x)?;

        // Pointwise projection (stateless)
        let x = self.pointwise2.forward(&x)?;
        // x shape: [batch, seq, d_model]

        Ok((x, new_cache))
    }

    /// Get required cache size for streaming.
    pub fn cache_size(&self) -> i32 {
        self.depthwise.cache_size()
    }

    /// Get kernel size.
    pub fn kernel_size(&self) -> i32 {
        self.depthwise.kernel_size()
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Load pointwise conv1 (expansion): {prefix}.pointwise_conv1.weight/bias
        if let Some(w) = weights.get(&format!("{}.pointwise_conv1.weight", prefix)) {
            self.pointwise1.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = weights.get(&format!("{}.pointwise_conv1.bias", prefix)) {
            self.pointwise1.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        // Load depthwise conv
        self.depthwise.load_weights(weights, &format!("{}.depthwise_conv", prefix))?;

        // Load batch norm: {prefix}.batch_norm.{weight,bias,running_mean,running_var}
        if let Some(w) = weights.get(&format!("{}.batch_norm.weight", prefix)) {
            self.batch_norm.weight = mlx_rs::module::Param::new(Some(w.clone()));
        }
        if let Some(b) = weights.get(&format!("{}.batch_norm.bias", prefix)) {
            self.batch_norm.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }
        if let Some(rm) = weights.get(&format!("{}.batch_norm.running_mean", prefix)) {
            self.batch_norm.running_mean = mlx_rs::module::Param::new(Some(rm.clone()));
        }
        if let Some(rv) = weights.get(&format!("{}.batch_norm.running_var", prefix)) {
            self.batch_norm.running_var = mlx_rs::module::Param::new(Some(rv.clone()));
        }
        // Set batch norm to eval mode (use running_mean/var instead of computing batch stats)
        self.batch_norm.training = false;

        // Load pointwise conv2 (projection): {prefix}.pointwise_conv2.weight/bias
        if let Some(w) = weights.get(&format!("{}.pointwise_conv2.weight", prefix)) {
            self.pointwise2.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = weights.get(&format!("{}.pointwise_conv2.bias", prefix)) {
            self.pointwise2.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conv_module_streaming() {
        let mut conv = ConvModule::new(64, 31, 1, Dtype::Float32).unwrap();

        // First chunk
        let x1 = Array::ones::<f32>(&[1, 10, 64]).unwrap();
        let (out1, cache1) = conv.forward_streaming(&x1, None).unwrap();

        assert_eq!(out1.shape(), &[1, 10, 64]);
        assert_eq!(cache1.shape(), &[1, 64, 30]); // kernel_size - 1

        // Second chunk with cache
        let x2 = Array::ones::<f32>(&[1, 10, 64]).unwrap();
        let (out2, _cache2) = conv.forward_streaming(&x2, Some(&cache1)).unwrap();

        assert_eq!(out2.shape(), &[1, 10, 64]);
    }

    #[test]
    fn test_cache_size() {
        let conv = ConvModule::new(512, 31, 1, Dtype::Float32).unwrap();
        assert_eq!(conv.cache_size(), 30);
        assert_eq!(conv.kernel_size(), 31);
    }
}
