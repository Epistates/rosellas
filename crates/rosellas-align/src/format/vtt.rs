use crate::{AlignedResult, Formatter};
use rosellas_core::Result;

pub struct VttFormatter {
    highlight_words: bool,
}

impl VttFormatter {
    pub fn new(highlight_words: bool) -> Self {
        Self { highlight_words }
    }
}

impl Formatter for VttFormatter {
    fn format(&self, result: &AlignedResult) -> Result<String> {
        let mut output = String::from("WEBVTT\n\n");

        for sentence in &result.sentences {
            // Timestamp: HH:MM:SS.mmm --> HH:MM:SS.mmm
            let start = format_vtt_time(sentence.start);
            let end = format_vtt_time(sentence.end);
            output.push_str(&format!("{} --> {}\n", start, end));

            // Text
            if self.highlight_words && !sentence.tokens.is_empty() {
                for token in &sentence.tokens {
                    output.push_str(&format!(
                        "<{}>{}",
                        format_vtt_time(token.start),
                        token.text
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

fn format_vtt_time(seconds: f32) -> String {
    let total_ms = (seconds * 1000.0) as u64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let secs = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;

    format!("{:02}:{:02}:{:02}.{:03}", hours, minutes, secs, ms)
}
