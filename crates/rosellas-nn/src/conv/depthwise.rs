use mlx_rs::{ops, Array};
use rosellas_core::{Result, WeightHelper, WeightMap};

/// Depthwise separable 1D convolution
/// Operates in NLC format (batch, length, channels)
pub struct DepthwiseConv1d {
    channels: i32,
    #[allow(dead_code)]
    kernel_size: i32,
    padding: i32,
    // Weight shape: [out_channels, kernel_size, in_channels/groups] = [channels, kernel, 1] for depthwise
    depthwise_weight: Array,
    depthwise_bias: Option<Array>,
}

impl DepthwiseConv1d {
    pub fn new(channels: i32, kernel_size: i32, padding: i32) -> Result<Self> {
        // For depthwise conv: groups = channels, so in_channels_per_group = 1
        // Weight shape: [out_channels, kernel_size, 1]
        let depthwise_weight =
            Array::zeros::<f32>(&[channels, kernel_size, 1])?;

        Ok(Self {
            channels,
            kernel_size,
            padding,
            depthwise_weight,
            depthwise_bias: None,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        // Input: [batch, seq, channels] (NLC format)
        // Conv1d expects NLC format - no transpose needed

        // Apply depthwise convolution with groups=channels
        // Padding is handled by the padding parameter
        let output = ops::conv1d(
            x,
            &self.depthwise_weight,
            1,              // stride
            self.padding,   // padding
            1,              // dilation
            self.channels,  // groups = channels for depthwise
        )?;

        // Add bias if present
        let output = if let Some(ref bias) = self.depthwise_bias {
            // bias shape: [channels], broadcast to [batch, seq, channels]
            ops::add(&output, bias)?
        } else {
            output
        };

        Ok(output)
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        let helper = WeightHelper::new(weights, prefix);

        if let Some(w) = helper.get_optional("weight") {
            // Safetensors already stores weights in correct format [out, kernel, in_per_group]
            // No transpose needed
            self.depthwise_weight = w.clone();
        }
        if let Some(b) = helper.get_optional("bias") {
            self.depthwise_bias = Some(b.clone());
        }

        Ok(())
    }
}
