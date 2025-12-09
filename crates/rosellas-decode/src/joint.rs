use mlx_rs::{builder::Builder, module::Module, nn, ops, Array, Dtype};
use rosellas_core::{JointConfig, Result, WeightHelper, WeightMap};

/// Joint network combining encoder and decoder outputs
/// Matches the parakeet-mlx architecture:
///   enc: Linear(encoder_hidden -> joint_hidden)
///   pred: Linear(pred_hidden -> joint_hidden)
///   joint_net: [activation, Identity, Linear(joint_hidden -> num_classes)]
pub struct JointNetwork {
    enc: nn::Linear,
    pred: nn::Linear,
    output_proj: nn::Linear,
    activation: String,
    num_classes: i32,
}

impl JointNetwork {
    pub fn new(config: &JointConfig, _dtype: Dtype) -> Result<Self> {
        let jc = &config.jointnet;

        let enc = nn::LinearBuilder::new(jc.encoder_hidden, jc.joint_hidden)
            .bias(true)
            .build()?;

        let pred = nn::LinearBuilder::new(jc.pred_hidden, jc.joint_hidden)
            .bias(true)
            .build()?;

        let output_proj = nn::LinearBuilder::new(jc.joint_hidden, config.output_size())
            .bias(true)
            .build()?;

        Ok(Self {
            enc,
            pred,
            output_proj,
            activation: jc.activation.clone(),
            num_classes: config.num_classes,
        })
    }

    /// Combine encoder and decoder outputs to produce logits
    /// encoder_out: [batch, enc_seq, encoder_hidden]
    /// decoder_out: [batch, pred_seq, decoder_hidden]
    /// Returns: [batch, enc_seq, pred_seq, num_classes] for full computation
    /// For greedy decoding: squeeze to [batch, num_classes]
    pub fn forward(&mut self, encoder_out: &Array, decoder_out: &Array) -> Result<Array> {
        static mut FIRST_CALL: bool = true;

        // Project encoder output: [batch, enc_seq, joint_hidden]
        let enc = self.enc.forward(encoder_out)?;

        // Project decoder output: [batch, pred_seq, joint_hidden]
        let dec = self.pred.forward(decoder_out)?;

        // Debug output on first call
        unsafe {
            if FIRST_CALL {
                FIRST_CALL = false;
                let enc_vec: Vec<f32> = enc.as_slice().to_vec();
                let dec_vec: Vec<f32> = dec.as_slice().to_vec();
                eprintln!("DEBUG joint enc_proj shape: {:?}, first 5: {:?}", enc.shape(), &enc_vec[..5.min(enc_vec.len())]);
                eprintln!("DEBUG joint pred_proj shape: {:?}, first 5: {:?}", dec.shape(), &dec_vec[..5.min(dec_vec.len())]);

                // Print weight shapes and first values
                let enc_w: Vec<f32> = self.enc.weight.as_slice().to_vec();
                let pred_w: Vec<f32> = self.pred.weight.as_slice().to_vec();
                eprintln!("DEBUG enc weight shape: {:?}, first 5: {:?}", self.enc.weight.shape(), &enc_w[..5.min(enc_w.len())]);
                eprintln!("DEBUG pred weight shape: {:?}, first 5: {:?}", self.pred.weight.shape(), &pred_w[..5.min(pred_w.len())]);
            }
        }

        // Following Python: x = expand_dims(enc, 2) + expand_dims(pred, 1)
        // enc: [batch, enc_seq, hidden] -> [batch, enc_seq, 1, hidden]
        // pred: [batch, pred_seq, hidden] -> [batch, 1, pred_seq, hidden]
        // Result after broadcasting: [batch, enc_seq, pred_seq, hidden]
        let enc = enc.expand_dims(2)?;
        let dec = dec.expand_dims(1)?;

        // Combine with broadcasting addition
        let joint = ops::add(&enc, &dec)?;

        // Apply activation
        let joint = match self.activation.as_str() {
            "relu" => nn::relu(&joint)?,
            "sigmoid" => ops::sigmoid(&joint)?,
            _ => ops::tanh(&joint)?, // Default to tanh
        };

        // Final output projection: [batch, enc_seq, pred_seq, num_classes]
        let output = self.output_proj.forward(&joint)?;

        // For greedy decoding (single frame), squeeze to [batch, num_classes]
        let output = output.squeeze_axes(&[1, 2])?;

        Ok(output)
    }

    pub fn num_classes(&self) -> i32 {
        self.num_classes
    }

    pub fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()> {
        // Weight keys from safetensors:
        // joint.enc.weight/bias
        // joint.pred.weight/bias
        // joint.joint_net.2.weight/bias

        // Load enc projection
        let enc_prefix = format!("{}.enc", prefix);
        let helper = WeightHelper::new(weights, &enc_prefix);
        if let Some(w) = helper.get_optional("weight") {
            self.enc.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = helper.get_optional("bias") {
            self.enc.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        // Load pred projection
        let pred_prefix = format!("{}.pred", prefix);
        let helper = WeightHelper::new(weights, &pred_prefix);
        if let Some(w) = helper.get_optional("weight") {
            self.pred.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = helper.get_optional("bias") {
            self.pred.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        // Load output projection (joint_net.2)
        let out_prefix = format!("{}.joint_net.2", prefix);
        let helper = WeightHelper::new(weights, &out_prefix);
        if let Some(w) = helper.get_optional("weight") {
            self.output_proj.weight = mlx_rs::module::Param::new(w.clone());
        }
        if let Some(b) = helper.get_optional("bias") {
            self.output_proj.bias = mlx_rs::module::Param::new(Some(b.clone()));
        }

        Ok(())
    }
}
