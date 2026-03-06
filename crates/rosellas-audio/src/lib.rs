mod decode;
mod mel;
mod mlx_mel;
mod resample;
mod streaming_mel;
#[cfg(feature = "vad")]
pub mod vad;
mod window;

pub use decode::load_audio;
pub use mel::{build_mel_filterbank, LogMelConfig, LogMelExtractor};
pub use mlx_mel::{MagnitudeMode, MlxLogMelExtractor};
pub use resample::resample;
pub use streaming_mel::{AdaptiveNormalizer, StreamingMelExtractor};
#[cfg(feature = "vad")]
pub use vad::{VadConfig, VadEvent, VadProcessor, VadState};
pub use window::WindowFunction;

use mlx_rs::{Array, Dtype};
use rosellas_core::{PreprocessConfig, Result};

/// Extract mel spectrogram features from audio file using MLX-native operations.
/// This matches Python's parakeet-mlx exactly for numerical parity.
pub fn audio_to_features(
    path: impl AsRef<std::path::Path>,
    config: &PreprocessConfig,
    dtype: Dtype,
) -> Result<Array> {
    let samples = load_audio(path, config.sample_rate)?;
    let extractor = MlxLogMelExtractor::new(config)?;
    extractor.extract(&samples, dtype)
}
