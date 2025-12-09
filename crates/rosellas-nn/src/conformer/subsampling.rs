use mlx_rs::{builder::Builder, module::Module, nn, ops, Array, Dtype};
use rosellas_core::{ConformerConfig, Result, WeightMap};

/// Depthwise striding subsampling (DwStridingSubsampling)
/// Uses Conv2d to reduce both time and frequency dimensions
/// Matches NeMo/parakeet-mlx implementation
pub struct Subsampling {
    factor: i32,
    kernel_size: i32,
    stride: i32,
    padding: i32,
    #[allow(dead_code)]
    conv_channels: i32,
    #[allow(dead_code)]
    final_freq_dim: i32,
    #[allow(dead_code)]
    dtype: Dtype,

    // First conv: 1 -> conv_channels
    first_conv: nn::Conv2d,

    // Subsequent depthwise separable conv pairs
    // Each pair: depthwise Conv2d (groups=channels) + pointwise Conv2d (1x1)
    depthwise_convs: Vec<nn::Conv2d>,
    pointwise_convs: Vec<nn::Conv2d>,

    // Final projection to d_model
    out_proj: nn::Linear,
}

impl Subsampling {
    pub fn new(config: &ConformerConfig, dtype: Dtype) -> Result<Self> {
        let factor = config.subsampling_factor;
        let num_conv_stages = (factor as f64).log2() as usize;
        let conv_channels = config.subsampling_conv_channels;
        let kernel_size = 3;
        let stride = 2;
        let padding = 1;

        // Calculate final frequency dimension after all convolutions
        let mut final_freq_dim = config.feat_in;
        for _ in 0..num_conv_stages {
            final_freq_dim = (final_freq_dim + 2 * padding - kernel_size) / stride + 1;
        }

        // First conv: 1 channel -> conv_channels
        // Conv2d weight shape: [out_channels, kH, kW, in_channels]
        let first_conv = nn::Conv2dBuilder::new(1, conv_channels, kernel_size)
            .stride(stride)
            .padding(padding)
            .build()?;

        // Subsequent layers: depthwise separable convolutions
        let mut depthwise_convs = Vec::with_capacity(num_conv_stages - 1);
        let mut pointwise_convs = Vec::with_capacity(num_conv_stages - 1);

        for _ in 1..num_conv_stages {
            // Depthwise conv: groups = in_channels = out_channels
            // For depthwise conv, each group processes 1 channel, so we pass
            // input_channels=1 to get correct weight shape [out, kH, kW, 1]
            let depthwise = nn::Conv2dBuilder::new(1, conv_channels, kernel_size)
                .stride(stride)
                .padding(padding)
                .groups(conv_channels)
                .build()?;
            depthwise_convs.push(depthwise);

            // Pointwise conv (1x1): mix channels
            let pointwise = nn::Conv2dBuilder::new(conv_channels, conv_channels, 1)
                .stride(1)
                .padding(0)
                .build()?;
            pointwise_convs.push(pointwise);
        }

        // Final projection: (conv_channels * final_freq_dim) -> d_model
        let out_proj =
            nn::LinearBuilder::new(conv_channels * final_freq_dim, config.d_model).build()?;

        Ok(Self {
            factor,
            kernel_size,
            stride,
            padding,
            conv_channels,
            final_freq_dim,
            dtype,
            first_conv,
            depthwise_convs,
            pointwise_convs,
            out_proj,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        // Input: [batch, seq, feat_in]

        // Expand to add channel dim: [batch, seq, feat_in, 1] (NHWC format)
        let mut x = ops::expand_dims(x, -1)?;

        // First conv + ReLU
        x = self.first_conv.forward(&x)?;
        x = nn::relu(&x)?;

        // Subsequent depthwise separable convs
        for (dw, pw) in self
            .depthwise_convs
            .iter_mut()
            .zip(self.pointwise_convs.iter_mut())
        {
            x = dw.forward(&x)?;
            x = pw.forward(&x)?;
            x = nn::relu(&x)?;
        }

        // x shape should be: [batch, seq/factor, freq/factor, channels] in NHWC
        // We need [batch, seq/factor, channels, freq/factor] to match Python's layout before flattening
        let x = x.transpose_axes(&[0, 1, 3, 2])?;

        let shape = x.shape();
        let batch = shape[0];
        let seq_out = shape[1];

        // Flatten to [batch, seq, channels * freq]
        let x = x.reshape(&[batch, seq_out, -1])?;

        // Project to d_model
        // Note: Keep output in input dtype (float32) to match Python parakeet-mlx
        // Python MLX keeps computation in float32 even with bfloat16 weights
        let out = self.out_proj.forward(&x)?;
        Ok(out)
    }

    pub fn output_length(&self, input_length: i32) -> i32 {
        let mut length = input_length;
        let num_stages = (self.factor as f64).log2() as i32;
        for _ in 0..num_stages {
            length = (length + 2 * self.padding - self.kernel_size) / self.stride + 1;
        }
        length
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Weight names from parakeet-mlx safetensors:
        // encoder.pre_encode.conv.0.weight - first Conv2d
        // ...

        // Load first conv
        let conv_prefix = format!("{}.pre_encode.conv", prefix);

        let key = format!("{}.0.weight", conv_prefix);
        if let Some(w) = weights.get(&key) {
            // Safetensors stores weights in MLX format [out, kH, kW, in] (OHWI)
            self.first_conv.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = weights.get(&format!("{}.0.bias", conv_prefix)) {
            self.first_conv.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        // Load depthwise and pointwise convs
        // Python indices: [1]=ReLU, [2]=dw0, [3]=pw0, [4]=ReLU, [5]=dw1, [6]=pw1, [7]=ReLU
        let dw_indices = [2, 5]; // depthwise conv indices in Python list
        let pw_indices = [3, 6]; // pointwise conv indices in Python list

        for (i, (dw, pw)) in self
            .depthwise_convs
            .iter_mut()
            .zip(self.pointwise_convs.iter_mut())
            .enumerate()
        {
            let dw_idx = dw_indices.get(i).copied().unwrap_or(2 + i * 3);
            let pw_idx = pw_indices.get(i).copied().unwrap_or(3 + i * 3);

            let dw_key = format!("{}.{}.weight", conv_prefix, dw_idx);
            if let Some(w) = weights.get(&dw_key) {
                dw.weight = mlx_rs::module::Param::new(w.clone());
            }
            if let Some(b) = weights.get(&format!("{}.{}.bias", conv_prefix, dw_idx)) {
                dw.bias = mlx_rs::module::Param::new(Some(b.clone()));
            }

            let pw_key = format!("{}.{}.weight", conv_prefix, pw_idx);
            if let Some(w) = weights.get(&pw_key) {
                pw.weight = mlx_rs::module::Param::new(w.clone());
            }
            if let Some(b) = weights.get(&format!("{}.{}.bias", conv_prefix, pw_idx)) {
                pw.bias = mlx_rs::module::Param::new(Some(b.clone()));
            }
        }

        // Load output projection
        let out_prefix = format!("{}.pre_encode.out", prefix);
        if let Some(w) = weights.get(&format!("{}.weight", out_prefix)) {
            self.out_proj.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = weights.get(&format!("{}.bias", out_prefix)) {
            self.out_proj.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        Ok(())
    }
}
