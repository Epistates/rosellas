use mlx_rs::{
    Array, Dtype,
    builder::Builder,
    module::Module,
    nn, ops,
    ops::indexing::{IndexOp, take_axis},
};
use rosellas_core::{Result, WeightHelper, WeightMap};

use super::RelativePositionalEncoding;

/// Force an array to be contiguous in memory.
/// MLX transpose creates views with non-contiguous strides that can produce
/// incorrect results in subsequent matmul operations. This uses flatten→reshape
/// to force a proper contiguous copy.
fn force_contiguous(arr: &Array) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let shape = arr.shape();
    let shape_i32: Vec<i32> = shape.iter().map(|&x| x as i32).collect();
    arr.flatten(None, None)?.reshape(&shape_i32)
}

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

        // Transpose to [batch, heads, seq, dim] and force contiguous
        let q_u = q_u.transpose_axes(&[0, 2, 1, 3])?;
        let q_u_shape: Vec<i32> = q_u.shape().iter().map(|&x| x as i32).collect();
        let q_u_dtype = q_u.dtype();
        let q_u_data: Vec<f32> = q_u.flatten(None, None)?.as_slice().to_vec();
        let q_u = Array::from_slice(&q_u_data, &q_u_shape).as_dtype(q_u_dtype)?;

        let q_v = q_v.transpose_axes(&[0, 2, 1, 3])?;
        let q_v_shape: Vec<i32> = q_v.shape().iter().map(|&x| x as i32).collect();
        let q_v_dtype = q_v.dtype();
        let q_v_data: Vec<f32> = q_v.flatten(None, None)?.as_slice().to_vec();
        let q_v = Array::from_slice(&q_v_data, &q_v_shape).as_dtype(q_v_dtype)?;

        // Reshape K, V: [batch, seq, heads, dim] -> [batch, heads, seq, dim]
        let k = k.reshape(&[batch, k_seq, self.num_heads, self.head_dim])?;

        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        // Force contiguous memory by creating a new array from the flattened data
        let k_shape: Vec<i32> = k.shape().iter().map(|&x| x as i32).collect();
        let k_dtype = k.dtype();
        let k_data: Vec<f32> = k.flatten(None, None)?.as_slice().to_vec();
        let k = Array::from_slice(&k_data, &k_shape).as_dtype(k_dtype)?;

        let v = v.reshape(&[batch, k_seq, self.num_heads, self.head_dim])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let v_shape: Vec<i32> = v.shape().iter().map(|&x| x as i32).collect();
        let v_dtype = v.dtype();
        let v_data: Vec<f32> = v.flatten(None, None)?.as_slice().to_vec();
        let v = Array::from_slice(&v_data, &v_shape).as_dtype(v_dtype)?;

        // Reshape P: [1, pos_len, d_model] -> [1, heads, pos_len, head_dim] -> transpose
        let p = p.reshape(&[batch, pos_len, self.num_heads, self.head_dim])?;
        let p = p.transpose_axes(&[0, 2, 1, 3])?;
        let p_shape: Vec<i32> = p.shape().iter().map(|&x| x as i32).collect();
        let p_dtype = p.dtype();
        let p_data: Vec<f32> = p.flatten(None, None)?.as_slice().to_vec();
        let p = Array::from_slice(&p_data, &p_shape).as_dtype(p_dtype)?;

        // Compute position-based attention: Q_v @ P^T
        let p_t = p.transpose_axes(&[0, 1, 3, 2])?;
        let p_t_shape: Vec<i32> = p_t.shape().iter().map(|&x| x as i32).collect();
        let p_t_dtype = p_t.dtype();
        let p_t_data: Vec<f32> = p_t.flatten(None, None)?.as_slice().to_vec();
        let p_t = Array::from_slice(&p_t_data, &p_t_shape).as_dtype(p_t_dtype)?;
        let matrix_bd = ops::matmul(&q_v, &p_t)?;
        // matrix_bd shape: [batch, heads, q_seq, pos_len]

        // Apply relative shift
        let matrix_bd = self.rel_shift(&matrix_bd)?;
        // Still [batch, heads, q_seq, pos_len]

        // Slice to key sequence length (before scaling)
        // matrix_bd[:, :, :, :k_seq]
        // Force contiguous before slicing
        let bd_shape: Vec<i32> = matrix_bd.shape().iter().map(|&x| x as i32).collect();
        let bd_dtype = matrix_bd.dtype();
        let bd_data: Vec<f32> = matrix_bd.flatten(None, None)?.as_slice().to_vec();
        let matrix_bd = Array::from_slice(&bd_data, &bd_shape).as_dtype(bd_dtype)?;

        // Slice to key sequence length using IndexOp instead of take_axis
        // matrix_bd[:, :, :, :k_seq]
        let matrix_bd = matrix_bd.index((.., .., .., ..(k_seq as i32)));

        // Compute content attention (q_u @ k^T)
        let k_t = k.transpose_axes(&[0, 1, 3, 2])?;
        // Force contiguous memory by creating a new array from the flattened data
        let k_t_shape: Vec<i32> = k_t.shape().iter().map(|&x| x as i32).collect();
        let k_t_dtype = k_t.dtype();
        let k_t_data: Vec<f32> = k_t.flatten(None, None)?.as_slice().to_vec();
        let k_t = Array::from_slice(&k_t_data, &k_t_shape).as_dtype(k_t_dtype)?;
        let matrix_ac = ops::matmul(&q_u, &k_t)?;
        // matrix_ac shape: [batch, heads, q_seq, k_seq]

        // Combine content and position attention, then apply scale
        // NeMo does: scores = (matrix_ac + matrix_bd) / s_d_k
        let combined = ops::add(&matrix_ac, &matrix_bd)?;
        let scores = ops::multiply(&combined, &Array::from_f32(self.scale))?;

        // Apply mask to combined scores (not to matrix_bd alone)
        // NeMo uses boolean mask with masked_fill(-inf), we use additive mask
        let scores = if let Some(m) = mask {
            let m_expanded = m.expand_dims(0)?;
            ops::add(&scores, &m_expanded)?
        } else {
            scores
        };

        // Softmax with precise=true for numerical stability
        // This matches Python MLX's logsumexp-based softmax
        let attn_weights = ops::softmax_axis(&scores, -1, Some(true))?;

        // Weighted sum
        let attn_out = ops::matmul(&attn_weights, &v)?;

        // Reshape back: [batch, heads, seq, dim] -> [batch, seq, d_model]
        let attn_out = attn_out.transpose_axes(&[0, 2, 1, 3])?;
        let attn_out = attn_out.reshape(&[batch, q_seq, self.d_model])?;

        let output = self.out_proj.forward(&attn_out)?;

        Ok(output)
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

    /// Streaming forward pass with K/V caching.
    ///
    /// In streaming mode:
    /// - Only new frames are processed for queries
    /// - K/V are concatenated with cached values from previous chunks
    /// - Position encoding is offset-aware for correct relative positions
    ///
    /// # Arguments
    /// * `x` - New input frames [batch, new_seq, d_model]
    /// * `cache` - Optional cached K/V from previous chunk [batch, cached_seq, d_model * 2]
    ///             (K and V concatenated on last dim)
    /// * `max_cache_len` - Maximum cache size (attention context)
    ///
    /// # Returns
    /// * Output tensor [batch, new_seq, d_model]
    /// * Updated cache [batch, new_cache_seq, d_model * 2]
    pub fn forward_streaming(
        &mut self,
        x: &Array,
        cache: Option<&Array>,
        max_cache_len: i32,
    ) -> Result<(Array, Array)> {
        let shape = x.shape();
        let (batch, new_seq) = (shape[0], shape[1]);

        // Project new input to Q, K, V
        let (q, k_new, v_new) = if self.xscaling {
            let x_scaled = ops::multiply(x, &Array::from_f32(self.input_scale))?;
            (
                self.query_proj.forward(&x_scaled)?,
                self.key_proj.forward(&x_scaled)?,
                self.value_proj.forward(&x_scaled)?,
            )
        } else {
            (
                self.query_proj.forward(x)?,
                self.key_proj.forward(x)?,
                self.value_proj.forward(x)?,
            )
        };

        // Concatenate new K/V with cache
        let (k, v, cached_len) = match cache {
            Some(c) => {
                // Split cache into K and V
                let cached_k = c.index((.., .., ..self.d_model));
                let cached_v = c.index((.., .., self.d_model..));

                let k = ops::concatenate_axis(&[&cached_k, &k_new], 1)?;
                let v = ops::concatenate_axis(&[&cached_v, &v_new], 1)?;
                let cached_len = c.shape()[1];
                (k, v, cached_len)
            }
            None => (k_new.clone(), v_new.clone(), 0),
        };

        let total_k_len = k.shape()[1];

        // Reshape Q for multi-head: [batch, seq, d_model] -> [batch, heads, seq, dim]
        // Force contiguous after transpose to avoid MLX non-contiguous matmul issues
        let q = q.reshape(&[batch, new_seq, self.num_heads, self.head_dim])?;
        let q_u = ops::add(&q, &self.pos_bias_u)?;
        let q_v = ops::add(&q, &self.pos_bias_v)?;
        let q_u = q_u.transpose_axes(&[0, 2, 1, 3])?;
        let q_u = force_contiguous(&q_u)?;
        let q_v = q_v.transpose_axes(&[0, 2, 1, 3])?;
        let q_v = force_contiguous(&q_v)?;

        // Reshape K, V: [batch, seq, heads, dim] -> [batch, heads, seq, dim]
        let k = k.reshape(&[batch, total_k_len, self.num_heads, self.head_dim])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let k = force_contiguous(&k)?;
        let v = v.reshape(&[batch, total_k_len, self.num_heads, self.head_dim])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let v = force_contiguous(&v)?;

        // Compute content attention (q_u @ k^T) - this part is correct for streaming
        let k_t = k.transpose_axes(&[0, 1, 3, 2])?;
        let k_t = force_contiguous(&k_t)?;
        let matrix_ac = ops::matmul(&q_u, &k_t)?;
        let content_scores = ops::multiply(&matrix_ac, &Array::from_f32(self.scale))?;

        // Compute position-based attention for streaming
        // Q[i] is at actual position (cached_len + i), attending to K[j] at position j
        // Relative position = j - (cached_len + i)
        //
        // Build position index tensor: for each (q_idx, k_idx) pair,
        // compute the index into position embeddings.
        // pos_emb has 2*total_k_len-1 entries for relative positions -(total_k_len-1) to +(total_k_len-1)
        // Index for relative position r = r + (total_k_len - 1)
        // So index = (k - cached_len - q) + (total_k_len - 1)
        let pos_indices = self.build_streaming_pos_indices(new_seq, total_k_len, cached_len)?;

        // Get position embeddings and project
        let (pos_emb, _) = self.pos_enc.forward(total_k_len)?;
        let p = self.pos_proj.forward(&pos_emb)?; // [1, 2*total_k_len-1, d_model]

        // Reshape P for multi-head: [1, pos_len, heads, head_dim]
        let pos_len = p.shape()[1];
        let p = p.reshape(&[1, pos_len, self.num_heads, self.head_dim])?;

        // Gather position embeddings using indices: [new_seq, total_k_len] -> [new_seq, total_k_len, heads, head_dim]
        // First flatten pos_indices and gather, then reshape
        let flat_indices = pos_indices.reshape(&[-1])?; // [new_seq * total_k_len]
        let p_squeezed = p.index(0); // [pos_len, heads, head_dim] - remove batch dim
        let gathered = take_axis(&p_squeezed, &flat_indices, 0)?; // [new_seq * total_k_len, heads, head_dim]
        let gathered = gathered.reshape(&[new_seq, total_k_len, self.num_heads, self.head_dim])?;

        // Transpose to [heads, new_seq, total_k_len, head_dim] for batched matmul
        let gathered = gathered.transpose_axes(&[2, 0, 1, 3])?; // [heads, new_seq, total_k_len, head_dim]
        let gathered = force_contiguous(&gathered)?;

        // Compute Q_v @ P^T for each (q, k) pair
        // q_v: [batch, heads, new_seq, head_dim]
        // gathered: [heads, new_seq, total_k_len, head_dim]
        // We need: for each q, sum over head_dim of q_v[q] * gathered[q, k]
        // This is a batched dot product: q_v[:, :, q, :] · gathered[:, q, k, :]

        // Expand q_v for broadcasting: [batch, heads, new_seq, 1, head_dim]
        let q_v_exp = ops::expand_dims(&q_v, 3)?;
        // Expand gathered for batch dim: [1, heads, new_seq, total_k_len, head_dim]
        let gathered_exp = ops::expand_dims(&gathered, 0)?;

        // Element-wise multiply and sum over head_dim
        let prod = ops::multiply(&q_v_exp, &gathered_exp)?; // [batch, heads, new_seq, total_k_len, head_dim]
        let matrix_bd = prod.sum_axis(-1, false)?; // [batch, heads, new_seq, total_k_len]
        let matrix_bd = ops::multiply(&matrix_bd, &Array::from_f32(self.scale))?;

        // Combine content and position attention
        let scores = ops::add(&content_scores, &matrix_bd)?;

        // Softmax
        let attn_weights = ops::softmax_axis(&scores, -1, Some(true))?;

        // Weighted sum
        let attn_out = ops::matmul(&attn_weights, &v)?;

        // Reshape back: [batch, heads, seq, dim] -> [batch, seq, d_model]
        let attn_out = attn_out.transpose_axes(&[0, 2, 1, 3])?;
        let attn_out = force_contiguous(&attn_out)?;
        let attn_out = attn_out.reshape(&[batch, new_seq, self.d_model])?;

        let output = self.out_proj.forward(&attn_out)?;

        // Update cache: concatenate K and V, then trim to max_cache_len
        let k_for_cache = k.transpose_axes(&[0, 2, 1, 3])?;
        let k_for_cache = force_contiguous(&k_for_cache)?;
        let k_for_cache = k_for_cache.reshape(&[batch, total_k_len, self.d_model])?;
        let v_for_cache = v.transpose_axes(&[0, 2, 1, 3])?;
        let v_for_cache = force_contiguous(&v_for_cache)?;
        let v_for_cache = v_for_cache.reshape(&[batch, total_k_len, self.d_model])?;
        let new_cache = ops::concatenate_axis(&[&k_for_cache, &v_for_cache], 2)?;

        // Trim cache to max size
        let cache_len = new_cache.shape()[1];
        let trimmed_cache = if cache_len > max_cache_len {
            let start = cache_len - max_cache_len;
            new_cache.index((.., start as i32.., ..))
        } else {
            new_cache
        };

        Ok((output, trimmed_cache))
    }

    /// Build position indices for streaming attention.
    ///
    /// For Q[q] at position (cached_len + q) attending to K[k] at position k,
    /// relative position = k - (cached_len + q).
    ///
    /// Position embedding stores positions in DESCENDING order:
    /// - Index 0 → relative position +(total_k_len - 1)
    /// - Index center → relative position 0
    /// - Index (2*total_k_len - 2) → relative position -(total_k_len - 1)
    ///
    /// So for relative position r, the index is: center - r
    fn build_streaming_pos_indices(
        &self,
        new_seq: i32,
        total_k_len: i32,
        cached_len: i32,
    ) -> Result<Array> {
        let center = total_k_len - 1;
        let mut indices = Vec::with_capacity((new_seq * total_k_len) as usize);

        for q in 0..new_seq {
            for k in 0..total_k_len {
                // relative_pos = k - (cached_len + q)
                // index = center - relative_pos = center - k + cached_len + q
                let rel_pos = k - (cached_len + q);
                let idx = center - rel_pos;
                // Clamp to valid range [0, 2*total_k_len - 2]
                let idx = idx.max(0).min(2 * total_k_len - 2);
                indices.push(idx);
            }
        }

        Ok(Array::from_slice(&indices, &[new_seq, total_k_len]))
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

    /// Get d_model dimension.
    pub fn d_model(&self) -> i32 {
        self.d_model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Dtype;

    #[test]
    fn test_streaming_attention_basic() {
        let mut attn = RelPosMultiHeadAttention::new(64, 4, 1000, true, Dtype::Float32).unwrap();

        // First chunk: no cache
        let x1 = Array::ones::<f32>(&[1, 10, 64]).unwrap();
        let (out1, cache1) = attn.forward_streaming(&x1, None, 32).unwrap();

        assert_eq!(out1.shape(), &[1, 10, 64]);
        // Cache: [batch, seq, d_model * 2]
        assert_eq!(cache1.shape(), &[1, 10, 128]);
    }

    #[test]
    fn test_streaming_attention_with_cache() {
        let mut attn = RelPosMultiHeadAttention::new(64, 4, 1000, true, Dtype::Float32).unwrap();

        // First chunk
        let x1 = Array::ones::<f32>(&[1, 10, 64]).unwrap();
        let (_, cache1) = attn.forward_streaming(&x1, None, 32).unwrap();

        // Second chunk with cache
        let x2 = Array::ones::<f32>(&[1, 10, 64]).unwrap();
        let (out2, cache2) = attn.forward_streaming(&x2, Some(&cache1), 32).unwrap();

        assert_eq!(out2.shape(), &[1, 10, 64]);
        // Cache should have 20 frames now (10 + 10)
        assert_eq!(cache2.shape(), &[1, 20, 128]);
    }

    #[test]
    fn test_streaming_attention_cache_trimming() {
        let mut attn = RelPosMultiHeadAttention::new(64, 4, 1000, true, Dtype::Float32).unwrap();
        let max_cache = 15;

        // First chunk
        let x1 = Array::ones::<f32>(&[1, 10, 64]).unwrap();
        let (_, cache1) = attn.forward_streaming(&x1, None, max_cache).unwrap();

        // Second chunk - should trigger cache trimming
        let x2 = Array::ones::<f32>(&[1, 10, 64]).unwrap();
        let (_, cache2) = attn
            .forward_streaming(&x2, Some(&cache1), max_cache)
            .unwrap();

        // Cache should be trimmed to max_cache
        assert_eq!(cache2.shape()[1], max_cache);
    }
}
