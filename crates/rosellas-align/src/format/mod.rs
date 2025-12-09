mod json;
mod srt;
mod txt;
mod vtt;

pub use json::JsonFormatter;
pub use srt::SrtFormatter;
pub use txt::TxtFormatter;
pub use vtt::VttFormatter;

use crate::AlignedResult;
use rosellas_core::Result;

/// Output format enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Txt,
    Srt,
    Vtt,
    Json,
}

impl Format {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "txt" | "text" => Some(Self::Txt),
            "srt" => Some(Self::Srt),
            "vtt" | "webvtt" => Some(Self::Vtt),
            "json" => Some(Self::Json),
            _ => None,
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Json => "json",
        }
    }
}

/// Formatter trait for different output formats
pub trait Formatter {
    fn format(&self, result: &AlignedResult) -> Result<String>;
}

/// Get formatter for a format
pub fn get_formatter(format: Format) -> Box<dyn Formatter> {
    match format {
        Format::Txt => Box::new(TxtFormatter),
        Format::Srt => Box::new(SrtFormatter::new(false)),
        Format::Vtt => Box::new(VttFormatter::new(false)),
        Format::Json => Box::new(JsonFormatter::new(true)),
    }
}
