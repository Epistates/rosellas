use mlx_rs::{builder::Builder, module::Module, nn, ops, ops::indexing::take_axis, Array, Dtype};
use rosellas_core::{Error, Result, WeightHelper, WeightMap};

use super::RelativePositionalEncoding;

/// Relative Positional Multi-Head Attention
/// Based on Shaw et al. "Self-Attention with Relative Position Representations"
/// Matches NeMo/parakeet-mlx implementation
pub struct RelPosMultiHeadAttention {
    num_heads: i32,
    head_dim: i32,
    d_model: i32,
    scale: f32,
    /// Input scaling factor (sqrt(d_model)) - only applied when xscaling=true
    input_scale: f32,
    /// Whether to apply input scaling (default: false, matching Python)
    xscaling: bool,

    // Projections
    query_proj: nn::Linear,
    key_proj: nn::Linear,
    value_proj: nn::Linear,
    out_proj: nn::Linear,

    // Position encoding projection
    pos_proj: nn::Linear,

    // Learnable position biases
    pos_bias_u: Array,
    pos_bias_v: Array,

    // Positional encoding generator
    pos_enc: RelativePositionalEncoding,
}

impl RelPosMultiHeadAttention {
    pub fn new(
        d_model: i32,
        num_heads: i32,
        max_len: i32,
        bias: bool,
        dtype: Dtype,
    ) -> Result<Self> {
        Self::with_xscaling(d_model, num_heads, max_len, bias, dtype, false)
    }

    pub fn with_xscaling(
        d_model: i32,
        num_heads: i32,
        max_len: i32,
        bias: bool,
        dtype: Dtype,
        xscaling: bool,
    ) -> Result<Self> {
        let head_dim = d_model / num_heads;
        let scale = (head_dim as f32).powf(-0.5);
        let input_scale = if xscaling {
            (d_model as f32).sqrt()
        } else {
            1.0
        };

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

        let pos_proj = nn::LinearBuilder::new(d_model, d_model)
            .bias(false)
            .build()?;

        // Initialize position biases
        let pos_bias_u = Array::zeros::<f32>(&[num_heads, head_dim])?.as_dtype(dtype)?;
        let pos_bias_v = Array::zeros::<f32>(&[num_heads, head_dim])?.as_dtype(dtype)?;

        let pos_enc = RelativePositionalEncoding::new(d_model, max_len, dtype)?;

        Ok(Self {
            num_heads,
            head_dim,
            d_model,
            scale,
            input_scale,
            xscaling,
            query_proj,
            key_proj,
            value_proj,
            out_proj,
            pos_proj,
            pos_bias_u,
            pos_bias_v,
            pos_enc,
        })
    }

    pub fn forward(
        &mut self,
        query: &Array,
        key: &Array,
        value: &Array,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let shape = query.shape();
        let (batch, q_seq) = (shape[0], shape[1]);
        let k_seq = key.shape()[1];

        // Conditionally apply input scaling (sqrt(d_model)) when xscaling=true
        let (q, k, v) = if self.xscaling {
            let query_scaled = ops::multiply(query, &Array::from_f32(self.input_scale))?;
            let key_scaled = ops::multiply(key, &Array::from_f32(self.input_scale))?;
            let value_scaled = ops::multiply(value, &Array::from_f32(self.input_scale))?;
            (
                self.query_proj.forward(&query_scaled)?,
                self.key_proj.forward(&key_scaled)?,
                self.value_proj.forward(&value_scaled)?,
            )
        } else {
            (
                self.query_proj.forward(query)?,
                self.key_proj.forward(key)?,
                self.value_proj.forward(value)?,
            )
        };

        // Get positional encoding based on input length
        let input_len = q_seq.max(k_seq);
        let (pos_emb, _scale_factor) = self.pos_enc.forward(input_len)?;
        // pos_emb shape: [1, 2*input_len-1, d_model]

        // Project position embeddings
        let p = self.pos_proj.forward(&pos_emb)?;
        // p shape: [1, pos_len, d_model]

        let pos_len = p.shape()[1];

        // Reshape Q for multi-head: [batch, seq, d_model] -> [batch, seq, heads, dim]
        let q = q.reshape(&[batch, q_seq, self.num_heads, self.head_dim])?;

        // Add position biases before transpose
        // q_with_bias_u and q_with_bias_v
        let q_u = ops::add(&q, &self.pos_bias_u)?;
        let q_v = ops::add(&q, &self.pos_bias_v)?;

        // Transpose to [batch, heads, seq, dim]
        let q_u = q_u.transpose_axes(&[0, 2, 1, 3])?;
        let q_v = q_v.transpose_axes(&[0, 2, 1, 3])?;

        // Reshape K, V: [batch, seq, heads, dim] -> [batch, heads, seq, dim]
        let k = k.reshape(&[batch, k_seq, self.num_heads, self.head_dim])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;

        let v = v.reshape(&[batch, k_seq, self.num_heads, self.head_dim])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;

        // Reshape P: [1, pos_len, d_model] -> [1, heads, pos_len, head_dim] -> transpose
        let p = p.reshape(&[batch, pos_len, self.num_heads, self.head_dim])?;
        let p = p.transpose_axes(&[0, 2, 1, 3])?;

        // Compute position-based attention: Q_v @ P^T
        let p_t = p.transpose_axes(&[0, 1, 3, 2])?;
        let matrix_bd = ops::matmul(&q_v, &p_t)?;
        // matrix_bd shape: [batch, heads, q_seq, pos_len]

        // Apply relative shift
        let matrix_bd = self.rel_shift(&matrix_bd)?;
        // Still [batch, heads, q_seq, pos_len]

        // Slice to key sequence length and scale
        // matrix_bd[:, :, :, :k_seq]
        let bd_indices: Vec<i32> = (0..k_seq).collect();
        let bd_idx = Array::from_slice(&bd_indices, &[k_seq]);
        let matrix_bd = take_axis(&matrix_bd, &bd_idx, 3)?;
        let matrix_bd = ops::multiply(&matrix_bd, &Array::from_f32(self.scale))?;

        // Apply mask to matrix_bd if provided
        let matrix_bd = if let Some(m) = mask {
            let m_expanded = m.expand_dims(0)?;
            // Where mask is true, set to -inf
            // For now, just add the mask (assuming it's already in additive form)
            ops::add(&matrix_bd, &m_expanded)?
        } else {
            matrix_bd
        };

        // Use scaled_dot_product_attention pattern:
        // Compute content attention (q_u @ k^T) and combine with position bias
        let k_t = k.transpose_axes(&[0, 1, 3, 2])?;
        let matrix_ac = ops::matmul(&q_u, &k_t)?;
        // matrix_ac shape: [batch, heads, q_seq, k_seq]

        // Combine content and position attention, then apply scale
        let content_scores = ops::multiply(&matrix_ac, &Array::from_f32(self.scale))?;

        // Add position bias (matrix_bd is already scaled)
        let scores = ops::add(&content_scores, &matrix_bd)?;

        // Softmax with precise=true for numerical stability
        // This matches Python MLX's logsumexp-based softmax
        let attn_weights = ops::softmax_axis(&scores, -1, Some(true))?;

        // Weighted sum
        let attn_out = ops::matmul(&attn_weights, &v)?;

        // Reshape back: [batch, heads, seq, dim] -> [batch, seq, d_model]
        let attn_out = attn_out.transpose_axes(&[0, 2, 1, 3])?;
        let attn_out = attn_out.reshape(&[batch, q_seq, self.d_model])?;

        Ok(self.out_proj.forward(&attn_out)?)
    }

    /// Relative shift operation for efficient position-based attention
    /// Following the parakeet-mlx implementation
    fn rel_shift(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let (batch, heads, q_len, pos_len) = (shape[0], shape[1], shape[2], shape[3]);

        // Pad on the left: add 1 column of zeros
        let pad_shape = [batch, heads, q_len, 1];
        let zeros = Array::zeros::<f32>(&pad_shape)?.as_dtype(x.dtype())?;
        let x_padded = ops::concatenate_axis(&[zeros, x.clone()], -1)?;
        // x_padded shape: [batch, heads, q_len, pos_len + 1]

        // Reshape: [batch, heads, q_len, pos_len+1] -> [batch, heads, pos_len+1, q_len]
        let x_padded = x_padded.reshape(&[batch, heads, pos_len + 1, q_len])?;

        // Slice from index 1 onwards on axis 2
        let indices: Vec<i32> = (1..=pos_len).collect();
        let idx_array = Array::from_slice(&indices, &[pos_len]);
        let x_shifted = take_axis(&x_padded, &idx_array, 2)?;
        // x_shifted shape: [batch, heads, pos_len, q_len]

        // Reshape back: [batch, heads, pos_len, q_len] -> [batch, heads, q_len, pos_len]
        let x_shifted = x_shifted.reshape(&[batch, heads, q_len, pos_len])?;

        Ok(x_shifted)
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        let helper = WeightHelper::new(weights, prefix);

        // Load position biases
        if let Some(bias_u) = helper.get_optional("pos_bias_u") {
            self.pos_bias_u = bias_u.clone();
        }
        if let Some(bias_v) = helper.get_optional("pos_bias_v") {
            self.pos_bias_v = bias_v.clone();
        }

        // Load projections (linear_q, linear_k, linear_v, linear_out, linear_pos)
        if let Some(w) = helper.get_optional("linear_q.weight") {
            self.query_proj.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(w) = helper.get_optional("linear_k.weight") {
            self.key_proj.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(w) = helper.get_optional("linear_v.weight") {
            self.value_proj.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(w) = helper.get_optional("linear_out.weight") {
            self.out_proj.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(w) = helper.get_optional("linear_pos.weight") {
            self.pos_proj.weight = mlx_rs::module::Param::new(w.clone());
        }

        Ok(())
    }
}
