use mlx_rs::{builder::Builder, module::Module, nn, ops, Array, Dtype};
use rosellas_core::{ConformerConfig, Result, WeightMap};

use crate::attention::RelPosMultiHeadAttention;
use crate::conv::ConvModule;

use super::FeedForward;

/// Conformer block with Macaron-style architecture
/// Structure: norm1->FF1(0.5) + norm_attn->Self-Attention + norm_conv->Conv + norm2->FF2(0.5) + norm_out
/// Matches NeMo/parakeet-mlx implementation
pub struct ConformerBlock {
    #[allow(dead_code)]
    d_model: i32,

    // LayerNorms (applied BEFORE each module)
    norm_ff1: nn::LayerNorm,
    norm_self_att: nn::LayerNorm,
    norm_conv: nn::LayerNorm,
    norm_ff2: nn::LayerNorm,
    norm_out: nn::LayerNorm,

    // Modules
    ff1: FeedForward,
    self_attn: RelPosMultiHeadAttention,
    conv_module: ConvModule,
    ff2: FeedForward,
}

impl ConformerBlock {
    pub fn new(config: &ConformerConfig, dtype: Dtype) -> Result<Self> {
        // Layer norms
        let norm_ff1 = nn::LayerNormBuilder::new(config.d_model).build()?;
        let norm_self_att = nn::LayerNormBuilder::new(config.d_model).build()?;
        let norm_conv = nn::LayerNormBuilder::new(config.d_model).build()?;
        let norm_ff2 = nn::LayerNormBuilder::new(config.d_model).build()?;
        let norm_out = nn::LayerNormBuilder::new(config.d_model).build()?;

        // Modules
        let ff1 = FeedForward::new(config.d_model, config.ff_expansion_factor, 0.0, dtype)?;
        let ff2 = FeedForward::new(config.d_model, config.ff_expansion_factor, 0.0, dtype)?;

        let self_attn = RelPosMultiHeadAttention::new(
            config.d_model,
            config.n_heads,
            config.pos_emb_max_len,
            config.use_bias,
            dtype,
        )?;

        let conv_module = ConvModule::new(config.d_model, config.conv_kernel_size, 1, dtype)?;

        Ok(Self {
            d_model: config.d_model,
            norm_ff1,
            norm_self_att,
            norm_conv,
            norm_ff2,
            norm_out,
            ff1,
            self_attn,
            conv_module,
            ff2,
        })
    }

    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array> {
        // Macaron-net style computation
        // All inputs/outputs are [batch, seq, d_model] = NLC format

        // x = x + 0.5 * FF1(norm_ff1(x))
        let ff1_in = self.norm_ff1.forward(x)?;
        let ff1_out = self.ff1.forward(&ff1_in)?;
        let ff1_scaled = ops::multiply(&ff1_out, &Array::from_f32(0.5))?;
        let x = ops::add(x, &ff1_scaled)?;

        // x = x + Self-Attention(norm_self_att(x))
        let attn_in = self.norm_self_att.forward(&x)?;
        let attn_out = self.self_attn.forward(&attn_in, &attn_in, &attn_in, mask)?;
        let x = ops::add(&x, &attn_out)?;

        // x = x + Conv(norm_conv(x))
        let conv_in = self.norm_conv.forward(&x)?;
        let conv_out = self.conv_module.forward(&conv_in)?;
        let x = ops::add(&x, &conv_out)?;

        // x = x + 0.5 * FF2(norm_ff2(x))
        let ff2_in = self.norm_ff2.forward(&x)?;
        let ff2_out = self.ff2.forward(&ff2_in)?;
        let ff2_scaled = ops::multiply(&ff2_out, &Array::from_f32(0.5))?;
        let x = ops::add(&x, &ff2_scaled)?;

        // Final LayerNorm
        Ok(self.norm_out.forward(&x)?)
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Load LayerNorm weights
        load_layer_norm(&mut self.norm_ff1, weights, &format!("{}.norm_feed_forward1", prefix))?;
        load_layer_norm(&mut self.norm_self_att, weights, &format!("{}.norm_self_att", prefix))?;
        load_layer_norm(&mut self.norm_conv, weights, &format!("{}.norm_conv", prefix))?;
        load_layer_norm(&mut self.norm_ff2, weights, &format!("{}.norm_feed_forward2", prefix))?;
        load_layer_norm(&mut self.norm_out, weights, &format!("{}.norm_out", prefix))?;

        // Load module weights
        self.ff1.load_weights(weights, &format!("{}.feed_forward1", prefix))?;
        self.ff2.load_weights(weights, &format!("{}.feed_forward2", prefix))?;
        self.self_attn.load_weights(weights, &format!("{}.self_attn", prefix))?;
        self.conv_module.load_weights(weights, &format!("{}.conv", prefix))?;

        Ok(())
    }
}

fn load_layer_norm(norm: &mut nn::LayerNorm, weights: &WeightMap, prefix: &str) -> Result<i32> {
    let mut count = 0;
    if let Some(w) = weights.get(&format!("{}.weight", prefix)) {
        norm.weight = mlx_rs::module::Param::new(Some(w.clone()));
        count += 1;
    }
    if let Some(b) = weights.get(&format!("{}.bias", prefix)) {
        norm.bias = mlx_rs::module::Param::new(Some(b.clone()));
        count += 1;
    }
    Ok(count)
}
