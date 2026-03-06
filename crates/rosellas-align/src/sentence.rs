use crate::{AlignedSentence, AlignedToken};

/// Configuration for sentence segmentation
#[derive(Debug, Clone, Default)]
pub struct SentenceConfig {
    /// Maximum words per sentence
    pub max_words: Option<usize>,
    /// Split on silence gaps longer than this (seconds)
    pub silence_gap: Option<f32>,
    /// Maximum sentence duration (seconds)
    pub max_duration: Option<f32>,
}

/// Sentence-ending punctuation
const SENTENCE_ENDINGS: &[char] = &['.', '!', '?', '。', '？', '！'];

/// Segment tokens into sentences
pub fn segment_sentences(
    tokens: Vec<AlignedToken>,
    config: &SentenceConfig,
) -> Vec<AlignedSentence> {
    if tokens.is_empty() {
        return vec![];
    }

    let mut sentences = Vec::new();
    let mut current_tokens: Vec<AlignedToken> = Vec::new();
    let mut word_count = 0;
    let mut sentence_start: Option<f32> = None;

    for (_i, token) in tokens.into_iter().enumerate() {
        let is_word_start = token.text.starts_with(' ') || token.text.starts_with('▁');

        if sentence_start.is_none() {
            sentence_start = Some(token.start);
        }

        // Check for silence gap
        if let Some(max_gap) = config.silence_gap {
            if let Some(last) = current_tokens.last() {
                let gap = token.start - last.end;
                if gap > max_gap && !current_tokens.is_empty() {
                    sentences.push(build_sentence(&current_tokens));
                    current_tokens.clear();
                    word_count = 0;
                    sentence_start = Some(token.start);
                }
            }
        }

        // Check for max duration
        if let Some(max_dur) = config.max_duration {
            if let Some(start) = sentence_start {
                if token.end - start > max_dur && !current_tokens.is_empty() {
                    sentences.push(build_sentence(&current_tokens));
                    current_tokens.clear();
                    word_count = 0;
                    sentence_start = Some(token.start);
                }
            }
        }

        // Track word count
        if is_word_start {
            word_count += 1;
        }

        // Check for max words
        if let Some(max) = config.max_words {
            if word_count > max && !current_tokens.is_empty() {
                sentences.push(build_sentence(&current_tokens));
                current_tokens.clear();
                word_count = if is_word_start { 1 } else { 0 };
                sentence_start = Some(token.start);
            }
        }

        // Check for sentence-ending punctuation
        let ends_sentence = token
            .text
            .chars()
            .last()
            .map(|c| SENTENCE_ENDINGS.contains(&c))
            .unwrap_or(false);

        current_tokens.push(token);

        if ends_sentence {
            sentences.push(build_sentence(&current_tokens));
            current_tokens.clear();
            word_count = 0;
            sentence_start = None;
        }
    }

    // Add remaining tokens as final sentence
    if !current_tokens.is_empty() {
        sentences.push(build_sentence(&current_tokens));
    }

    sentences
}

fn build_sentence(tokens: &[AlignedToken]) -> AlignedSentence {
    let text = tokens
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join("")
        .trim()
        .to_string();

    AlignedSentence::new(text, tokens.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segment_by_punctuation() {
        let tokens = vec![
            AlignedToken::new(1, "Hello".into(), 0.0, 0.5, 0.9),
            AlignedToken::new(2, ".".into(), 0.5, 0.1, 0.9),
            AlignedToken::new(3, " World".into(), 0.6, 0.5, 0.9),
        ];

        let config = SentenceConfig::default();
        let sentences = segment_sentences(tokens, &config);

        assert_eq!(sentences.len(), 2);
        assert_eq!(sentences[0].text, "Hello.");
        assert_eq!(sentences[1].text, "World");
    }
}
