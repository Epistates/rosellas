mod decode;
mod mel;
mod resample;
mod window;

pub use decode::load_audio;
pub use mel::{build_mel_filterbank, LogMelConfig, LogMelExtractor};
pub use resample::resample;
pub use window::WindowFunction;

use mlx_rs::{Array, Dtype};
use rosellas_core::{PreprocessConfig, Result};

pub fn audio_to_features(
    path: impl AsRef<std::path::Path>,
    config: &PreprocessConfig,
    dtype: Dtype,
) -> Result<Array> {
    let samples = load_audio(path, config.sample_rate)?;
    let mel_config = LogMelConfig::from(config);
    let extractor = LogMelExtractor::new(mel_config);
    extractor.extract(&samples, dtype)
}
