use rosellas_align::{AlignedResult, Format, Formatter, SentenceConfig, get_formatter};
use rosellas_core::{ModelKind, Result};

/// Options for transcription
#[derive(Debug, Clone, Default)]
pub struct TranscribeOptions {
    /// Sentence segmentation configuration
    pub sentence_config: Option<SentenceConfig>,
    /// Chunk duration for long audio (seconds)
    pub chunk_duration: Option<f32>,
    /// Overlap between chunks (seconds)
    pub overlap_duration: f32,
}

impl TranscribeOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_sentences(mut self, config: SentenceConfig) -> Self {
        self.sentence_config = Some(config);
        self
    }

    pub fn with_chunking(mut self, chunk: f32, overlap: f32) -> Self {
        self.chunk_duration = Some(chunk);
        self.overlap_duration = overlap;
        self
    }
}

/// Transcription result
#[derive(Debug, Clone)]
pub struct Transcription {
    pub result: AlignedResult,
    pub model_id: String,
    pub kind: ModelKind,
}

impl Transcription {
    /// Get full transcription text
    pub fn text(&self) -> &str {
        &self.result.text
    }

    /// Get aligned result
    pub fn aligned(&self) -> &AlignedResult {
        &self.result
    }

    /// Format output
    pub fn format(&self, format: Format) -> Result<String> {
        let formatter = get_formatter(format);
        formatter.format(&self.result)
    }

    /// Write to file
    pub fn write(&self, path: impl AsRef<std::path::Path>, format: Format) -> Result<()> {
        let content = self.format(format)?;
        std::fs::write(path, content)?;
        Ok(())
    }

    /// Get all tokens
    pub fn tokens(&self) -> Vec<&rosellas_align::AlignedToken> {
        self.result.all_tokens()
    }

    /// Get all sentences
    pub fn sentences(&self) -> &[rosellas_align::AlignedSentence] {
        &self.result.sentences
    }
}
