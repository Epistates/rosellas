use crate::{AlignedResult, Formatter};
use rosellas_core::Result;

pub struct SrtFormatter {
    highlight_words: bool,
}

impl SrtFormatter {
    pub fn new(highlight_words: bool) -> Self {
        Self { highlight_words }
    }
}

impl Formatter for SrtFormatter {
    fn format(&self, result: &AlignedResult) -> Result<String> {
        let mut output = String::new();

        for (i, sentence) in result.sentences.iter().enumerate() {
            // Sequence number
            output.push_str(&format!("{}\n", i + 1));

            // Timestamp: HH:MM:SS,mmm --> HH:MM:SS,mmm
            let start = format_srt_time(sentence.start);
            let end = format_srt_time(sentence.end);
            output.push_str(&format!("{} --> {}\n", start, end));

            // Text (with optional word highlighting)
            if self.highlight_words && !sentence.tokens.is_empty() {
                // Word-level timestamps as HTML-style tags
                for token in &sentence.tokens {
                    output.push_str(&format!(
                        "<{}><c>{}</c></{}>",
                        format_srt_time(token.start),
                        token.text,
                        format_srt_time(token.end)
                    ));
                }
                output.push('\n');
            } else {
                output.push_str(&sentence.text);
                output.push('\n');
            }

            output.push('\n');
        }

        Ok(output)
    }
}

fn format_srt_time(seconds: f32) -> String {
    let total_ms = (seconds * 1000.0) as u64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let secs = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;

    format!("{:02}:{:02}:{:02},{:03}", hours, minutes, secs, ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_srt_time() {
        assert_eq!(format_srt_time(0.0), "00:00:00,000");
        assert_eq!(format_srt_time(1.5), "00:00:01,500");
        assert_eq!(format_srt_time(65.123), "00:01:05,123");
        assert_eq!(format_srt_time(3661.5), "01:01:01,500");
    }
}
