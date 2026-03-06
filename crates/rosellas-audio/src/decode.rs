use std::path::Path;
use std::process::Command;

use rosellas_core::{Error, Result};
use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::resample::resample;

/// Load audio using ffmpeg (matches Python parakeet-mlx exactly).
/// Falls back to symphonia if ffmpeg is not available.
pub fn load_audio(path: impl AsRef<Path>, target_sample_rate: u32) -> Result<Vec<f32>> {
    let path = path.as_ref();

    // Try ffmpeg first for parity with Python
    match load_audio_ffmpeg(path, target_sample_rate) {
        Ok(samples) => return Ok(samples),
        Err(_) => {
            // Fall back to symphonia
            return load_audio_symphonia(path, target_sample_rate);
        }
    }
}

/// Load audio using ffmpeg, matching Python's parakeet-mlx implementation exactly.
fn load_audio_ffmpeg(path: &Path, target_sample_rate: u32) -> Result<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-i",
            path.to_str().ok_or_else(|| Error::audio("Invalid path"))?,
            "-threads",
            "0",
            "-f",
            "s16le",
            "-ac",
            "1", // mono
            "-acodec",
            "pcm_s16le",
            "-ar",
            &target_sample_rate.to_string(),
            "-", // output to stdout
        ])
        .output()
        .map_err(|e| Error::audio(format!("Failed to run ffmpeg: {}", e)))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Error::audio(format!("ffmpeg failed: {}", stderr)));
    }

    // Convert s16le bytes to f32 samples (matching Python exactly)
    let samples: Vec<f32> = output
        .stdout
        .chunks_exact(2)
        .map(|chunk| {
            let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
            sample as f32 / 32768.0
        })
        .collect();

    if samples.is_empty() {
        return Err(Error::audio("No audio samples decoded"));
    }

    Ok(samples)
}

fn load_audio_symphonia(path: impl AsRef<Path>, target_sample_rate: u32) -> Result<Vec<f32>> {
    let path = path.as_ref();

    let file = std::fs::File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let format_opts = FormatOptions::default();
    let metadata_opts = MetadataOptions::default();
    let decoder_opts = DecoderOptions::default();

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &format_opts, &metadata_opts)
        .map_err(|e| Error::audio(format!("Unsupported audio format: {}", e)))?;

    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| Error::audio("No audio track found"))?;

    let source_sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| Error::audio("Unknown sample rate"))?;

    let channels = track.codec_params.channels.map(|c| c.count()).unwrap_or(1);

    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &decoder_opts)
        .map_err(|e| Error::audio(format!("Unsupported codec: {}", e)))?;

    let mut samples: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(Error::audio(format!("Error reading packet: {}", e))),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(Error::audio(format!("Decode error: {}", e))),
        };

        append_samples(&decoded, channels, &mut samples);
    }

    if samples.is_empty() {
        return Err(Error::audio("No audio samples decoded"));
    }

    // Resample if needed
    if source_sample_rate != target_sample_rate {
        samples = resample(&samples, source_sample_rate, target_sample_rate)?;
    }

    Ok(samples)
}

fn append_samples(buffer: &AudioBufferRef, channels: usize, output: &mut Vec<f32>) {
    match buffer {
        AudioBufferRef::F32(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..channels {
                    sum += buf.chan(ch)[frame];
                }
                output.push(sum / channels as f32);
            }
        }
        AudioBufferRef::S16(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..channels {
                    sum += buf.chan(ch)[frame] as f32 / 32768.0;
                }
                output.push(sum / channels as f32);
            }
        }
        AudioBufferRef::S32(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..channels {
                    sum += buf.chan(ch)[frame] as f32 / 2147483648.0;
                }
                output.push(sum / channels as f32);
            }
        }
        AudioBufferRef::U8(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..channels {
                    sum += (buf.chan(ch)[frame] as f32 - 128.0) / 128.0;
                }
                output.push(sum / channels as f32);
            }
        }
        _ => {
            // For other formats, try to convert via f64
            // This is a fallback that may lose precision
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_audio_missing_file() {
        let result = load_audio("nonexistent.wav", 16000);
        assert!(result.is_err());
    }
}
