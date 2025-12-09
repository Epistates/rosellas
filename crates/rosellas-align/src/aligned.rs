use serde::{Deserialize, Serialize};

/// A token with timing and confidence information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignedToken {
    pub id: i32,
    pub text: String,
    pub start: f32,
    pub duration: f32,
    pub confidence: f32,
    #[serde(skip_serializing)]
    pub end: f32,
}

impl AlignedToken {
    pub fn new(id: i32, text: String, start: f32, duration: f32, confidence: f32) -> Self {
        Self {
            id,
            text,
            start,
            duration,
            confidence,
            end: start + duration,
        }
    }

    pub fn from_frame(
        id: i32,
        text: String,
        frame: i32,
        frame_duration: f32,
        confidence: f32,
    ) -> Self {
        let start = frame as f32 * frame_duration;
        Self::new(id, text, start, frame_duration, confidence)
    }
}

/// A sentence with timing and token-level alignment
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignedSentence {
    pub text: String,
    pub tokens: Vec<AlignedToken>,
    #[serde(skip_serializing)]
    pub start: f32,
    #[serde(skip_serializing)]
    pub end: f32,
    #[serde(skip_serializing)]
    pub duration: f32,
    pub confidence: f32,
}

impl AlignedSentence {
    pub fn new(text: String, tokens: Vec<AlignedToken>) -> Self {
        let start = tokens.first().map(|t| t.start).unwrap_or(0.0);
        let end = tokens.last().map(|t| t.end).unwrap_or(start);
        let duration = end - start;

        // Geometric mean of confidences
        let confidence = if tokens.is_empty() {
            0.0
        } else {
            let log_sum: f32 = tokens
                .iter()
                .map(|t| (t.confidence + 1e-10).ln())
                .sum::<f32>()
                / tokens.len() as f32;
            log_sum.exp()
        };

        Self {
            text,
            tokens,
            start,
            end,
            duration,
            confidence,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Full transcription result with sentences and metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignedResult {
    pub text: String,
    pub sentences: Vec<AlignedSentence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_duration: Option<f32>,
}

impl AlignedResult {
    pub fn new(sentences: Vec<AlignedSentence>, audio_duration: Option<f32>) -> Self {
        let text = sentences
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        Self {
            text,
            sentences,
            audio_duration,
        }
    }

    pub fn from_tokens(tokens: Vec<AlignedToken>, audio_duration: Option<f32>) -> Self {
        let text = tokens
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join("");

        let sentence = AlignedSentence::new(text.clone(), tokens);
        Self {
            text,
            sentences: vec![sentence],
            audio_duration,
        }
    }

    pub fn all_tokens(&self) -> Vec<&AlignedToken> {
        self.sentences.iter().flat_map(|s| &s.tokens).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.sentences.is_empty() || self.sentences.iter().all(|s| s.is_empty())
    }
}
