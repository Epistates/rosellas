pub mod attention;
pub mod conformer;
pub mod conv;
pub mod streaming;

pub use attention::{MultiHeadAttention, RelPosMultiHeadAttention};
pub use conformer::{ConformerBlock, ConformerEncoder, Subsampling};
pub use conv::{ConvModule, DepthwiseConv1d};
pub use streaming::{
    EncoderStreamingState, LayerCache, StreamingConfig, StreamingModule,
    SubsamplingCache,
};

use mlx_rs::Array;
use rosellas_core::Result;

pub trait Module {
    fn forward(&self, x: &Array) -> Result<Array>;
}

pub trait ModuleWithMask {
    fn forward(&self, x: &Array, mask: Option<&Array>) -> Result<Array>;
}
