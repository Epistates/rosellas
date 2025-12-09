use mlx_rs::{builder::Builder, module::Module, nn, ops, ops::indexing::IndexOp, Array, Dtype};
use rosellas_core::{Result, WeightHelper, WeightMap};

pub struct MultiHeadAttention {
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    query_proj: nn::Linear,
    key_proj: nn::Linear,
    value_proj: nn::Linear,
    out_proj: nn::Linear,
}

impl MultiHeadAttention {
    pub fn new(d_model: i32, num_heads: i32, bias: bool) -> Result<Self> {
        let head_dim = d_model / num_heads;
        let scale = (head_dim as f32).powf(-0.5);

        let query_proj = nn::LinearBuilder::new(d_model, d_model)
            .bias(bias)
            .build()?;
        let key_proj = nn::LinearBuilder::new(d_model, d_model)
            .bias(bias)
            .build()?;
        let value_proj = nn::LinearBuilder::new(d_model, d_model)
            .bias(bias)
            .build()?;
        let out_proj = nn::LinearBuilder::new(d_model, d_model)
            .bias(bias)
            .build()?;

        Ok(Self {
            num_heads,
            head_dim,
            scale,
            query_proj,
            key_proj,
            value_proj,
            out_proj,
        })
    }

    pub fn forward(
        &mut self,
        query: &Array,
        key: &Array,
        value: &Array,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let (batch, seq_len, _) = Self::get_dims(query)?;

        // Project Q, K, V
        let q = self.query_proj.forward(query)?;
        let k = self.key_proj.forward(key)?;
        let v = self.value_proj.forward(value)?;

        // Reshape to [batch, num_heads, seq_len, head_dim]
        let q = self.reshape_for_attention(&q, batch, seq_len)?;
        let k = self.reshape_for_attention(&k, batch, key.shape()[1])?;
        let v = self.reshape_for_attention(&v, batch, value.shape()[1])?;

        // Scaled dot-product attention
        let k_t = k.transpose_axes(&[0, 1, 3, 2])?;
        let mut scores = ops::matmul(&q, &k_t)?;
        scores = ops::multiply(&scores, &Array::from_f32(self.scale))?;

        if let Some(m) = mask {
            scores = ops::add(&scores, m)?;
        }

        let attn_weights = ops::softmax_axis(&scores, -1, Some(true))?;
        let attn_output = ops::matmul(&attn_weights, &v)?;

        // Reshape back: [batch, seq_len, d_model]
        let attn_output = attn_output.transpose_axes(&[0, 2, 1, 3])?;
        let attn_output =
            attn_output.reshape(&[batch, seq_len, self.num_heads * self.head_dim])?;

        Ok(self.out_proj.forward(&attn_output)?)
    }

    fn reshape_for_attention(&self, x: &Array, batch: i32, seq_len: i32) -> Result<Array> {
        let reshaped = x.reshape(&[batch, seq_len, self.num_heads, self.head_dim])?;
        Ok(reshaped.transpose_axes(&[0, 2, 1, 3])?)
    }

    fn get_dims(x: &Array) -> Result<(i32, i32, i32)> {
        let shape = x.shape();
        Ok((shape[0], shape[1], shape[2]))
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        let helper = WeightHelper::new(weights, prefix);

        // Load query projection
        let q_weight = helper.get("linear_q.weight")?;
        self.query_proj = nn::LinearBuilder::new(q_weight.shape()[1], q_weight.shape()[0])
            .bias(helper.get_optional("linear_q.bias").is_some())
            .build()?;
        // Set weights...

        Ok(())
    }
}
