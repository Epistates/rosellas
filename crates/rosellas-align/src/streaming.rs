//! UTF-8 safe streaming transcript support.
//!
//! This module implements the DeepSeek-OCR-inspired DeltaTracker pattern
//! for real-time transcription output. It ensures:
//!
//! 1. **UTF-8 Safety**: Never emits broken unicode sequences
//! 2. **Delta Extraction**: Only emits new characters since last update
//! 3. **Web Compatibility**: Safe for SSE/WebSocket transmission
//! 4. **Control Character Filtering**: Removes problematic characters

use crate::AlignedToken;

/// Tracks transcript state and computes UTF-8 safe deltas.
///
/// The DeltaTracker maintains the full transcript text and efficiently
/// computes what's new since the last call to `get_delta()`.
///
/// # Example
///
/// ```ignore
/// let mut tracker = DeltaTracker::new();
///
/// // First token arrives
/// tracker.add_token(&token1);
/// let delta = tracker.get_delta(); // "Hello"
///
/// // Second token arrives
/// tracker.add_token(&token2);
/// let delta = tracker.get_delta(); // " world"
///
/// // Full text is always available
/// assert_eq!(tracker.full_text(), "Hello world");
/// ```
#[derive(Debug, Clone)]
pub struct DeltaTracker {
    /// Complete transcript text accumulated so far
    full_text: String,
    /// Byte position of last emitted delta
    last_emit_pos: usize,
    /// Number of tokens processed
    token_count: usize,
}

impl Default for DeltaTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl DeltaTracker {
    /// Create a new empty delta tracker.
    pub fn new() -> Self {
        Self {
            full_text: String::new(),
            last_emit_pos: 0,
            token_count: 0,
        }
    }

    /// Add a token's text to the transcript.
    ///
    /// The text is sanitized to remove control characters and ensure
    /// proper UTF-8 handling.
    pub fn add_token(&mut self, token: &AlignedToken) {
        let sanitized = sanitize_text(&token.text);
        self.full_text.push_str(&sanitized);
        self.token_count += 1;
    }

    /// Add raw text directly (for custom handling).
    pub fn add_text(&mut self, text: &str) {
        let sanitized = sanitize_text(text);
        self.full_text.push_str(&sanitized);
    }

    /// Get the delta (new text) since the last call to get_delta().
    ///
    /// Returns only complete UTF-8 characters. If the text ends with
    /// an incomplete multi-byte sequence, it will be held until complete.
    pub fn get_delta(&mut self) -> &str {
        // Find a safe UTF-8 boundary to emit up to
        let safe_end = find_safe_utf8_boundary(&self.full_text, self.full_text.len());

        if safe_end > self.last_emit_pos {
            let delta = &self.full_text[self.last_emit_pos..safe_end];
            self.last_emit_pos = safe_end;
            delta
        } else {
            ""
        }
    }

    /// Peek at the delta without advancing the emit position.
    pub fn peek_delta(&self) -> &str {
        let safe_end = find_safe_utf8_boundary(&self.full_text, self.full_text.len());
        if safe_end > self.last_emit_pos {
            &self.full_text[self.last_emit_pos..safe_end]
        } else {
            ""
        }
    }

    /// Get the full accumulated text.
    pub fn full_text(&self) -> &str {
        &self.full_text
    }

    /// Get the number of tokens processed.
    pub fn token_count(&self) -> usize {
        self.token_count
    }

    /// Check if there's any pending delta to emit.
    pub fn has_pending(&self) -> bool {
        self.last_emit_pos < self.full_text.len()
    }

    /// Flush any remaining text, even if incomplete.
    ///
    /// Use this at the end of transcription to emit any held characters.
    pub fn flush(&mut self) -> &str {
        if self.last_emit_pos < self.full_text.len() {
            let delta = &self.full_text[self.last_emit_pos..];
            self.last_emit_pos = self.full_text.len();
            delta
        } else {
            ""
        }
    }

    /// Reset the tracker to initial state.
    pub fn reset(&mut self) {
        self.full_text.clear();
        self.last_emit_pos = 0;
        self.token_count = 0;
    }
}

/// Builder for streaming transcript with callbacks.
///
/// Processes tokens as they arrive and invokes callbacks for real-time
/// output. Useful for SSE/WebSocket streaming or terminal display.
#[derive(Debug)]
pub struct StreamingTranscriptBuilder<F>
where
    F: FnMut(StreamingEvent),
{
    tracker: DeltaTracker,
    callback: F,
    emit_threshold: usize,
    vocabulary: Vec<String>,
    frame_duration: f32,
}

/// Events emitted during streaming transcription.
#[derive(Debug, Clone)]
pub enum StreamingEvent {
    /// New text delta available
    Delta {
        text: String,
        token_count: usize,
        timestamp: f32,
    },
    /// Token added (for detailed tracking)
    TokenAdded {
        token: AlignedToken,
        delta: String,
    },
    /// Transcription complete
    Complete {
        full_text: String,
        token_count: usize,
        duration: f32,
    },
}

impl<F> StreamingTranscriptBuilder<F>
where
    F: FnMut(StreamingEvent),
{
    /// Create a new streaming builder with the given callback.
    pub fn new(vocabulary: Vec<String>, frame_duration: f32, callback: F) -> Self {
        Self {
            tracker: DeltaTracker::new(),
            callback,
            emit_threshold: 1, // Emit after every token by default
            vocabulary,
            frame_duration,
        }
    }

    /// Set the minimum number of new characters before emitting a delta.
    ///
    /// Use this to batch small updates for efficiency.
    pub fn with_emit_threshold(mut self, threshold: usize) -> Self {
        self.emit_threshold = threshold;
        self
    }

    /// Process a decoded token.
    pub fn add_token(&mut self, token_id: i32, frame: i32, duration_frames: i32, confidence: f32) {
        let text = self
            .vocabulary
            .get(token_id as usize)
            .map(|s| s.replace('▁', " "))
            .unwrap_or_default();

        let start = frame as f32 * self.frame_duration;
        let duration = duration_frames as f32 * self.frame_duration;

        let token = AlignedToken::new(token_id, text, start, duration, confidence);
        self.add_aligned_token(token);
    }

    /// Process an already-aligned token.
    pub fn add_aligned_token(&mut self, token: AlignedToken) {
        self.tracker.add_token(&token);

        // Check if we should emit a delta
        let delta = self.tracker.peek_delta();
        if delta.len() >= self.emit_threshold {
            let delta_text = self.tracker.get_delta().to_string();
            let event = StreamingEvent::TokenAdded {
                token,
                delta: delta_text,
            };
            (self.callback)(event);
        }
    }

    /// Emit any pending delta regardless of threshold.
    pub fn flush(&mut self) {
        let delta = self.tracker.get_delta();
        if !delta.is_empty() {
            let event = StreamingEvent::Delta {
                text: delta.to_string(),
                token_count: self.tracker.token_count(),
                timestamp: 0.0, // Would need last token timestamp
            };
            (self.callback)(event);
        }
    }

    /// Complete the transcription and emit final event.
    pub fn complete(mut self, audio_duration: f32) {
        // Flush any remaining text
        let _ = self.tracker.flush();

        let event = StreamingEvent::Complete {
            full_text: self.tracker.full_text().to_string(),
            token_count: self.tracker.token_count(),
            duration: audio_duration,
        };
        (self.callback)(event);
    }

    /// Get the full text accumulated so far.
    pub fn full_text(&self) -> &str {
        self.tracker.full_text()
    }

    /// Get the number of tokens processed.
    pub fn token_count(&self) -> usize {
        self.tracker.token_count()
    }
}

/// Sanitize text for streaming output.
///
/// Removes control characters and other problematic content while
/// preserving valid whitespace.
fn sanitize_text(text: &str) -> String {
    text.chars()
        .filter(|c| {
            // Keep printable characters and common whitespace
            !c.is_control() || *c == ' ' || *c == '\t' || *c == '\n'
        })
        .collect()
}

/// Find a safe UTF-8 boundary at or before the given position.
///
/// This ensures we never split a multi-byte character sequence.
fn find_safe_utf8_boundary(s: &str, pos: usize) -> usize {
    if pos >= s.len() {
        return s.len();
    }

    // Walk backward from pos to find a char boundary
    let mut boundary = pos;
    while boundary > 0 && !s.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

/// Check if a string ends with an incomplete UTF-8 sequence.
///
/// This can happen when processing byte streams that split on
/// arbitrary boundaries.
#[allow(dead_code)]
fn has_incomplete_utf8(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }

    // Check the last few bytes for incomplete sequences
    let len = bytes.len();
    for i in 1..=4.min(len) {
        let idx = len - i;
        let byte = bytes[idx];

        // Check if this could be the start of a multi-byte sequence
        if byte & 0b1000_0000 == 0 {
            // ASCII byte - not incomplete
            return false;
        } else if byte & 0b1100_0000 == 0b1000_0000 {
            // Continuation byte - keep looking for start
            continue;
        } else {
            // Start byte - check if sequence is complete
            let expected_len = if byte & 0b1111_0000 == 0b1111_0000 {
                4
            } else if byte & 0b1110_0000 == 0b1110_0000 {
                3
            } else if byte & 0b1100_0000 == 0b1100_0000 {
                2
            } else {
                1
            };
            return len - idx < expected_len;
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_delta_tracker_basic() {
        let mut tracker = DeltaTracker::new();

        // Add first token
        let token1 = AlignedToken::new(1, "Hello".to_string(), 0.0, 0.5, 0.9);
        tracker.add_token(&token1);
        assert_eq!(tracker.get_delta(), "Hello");

        // Add second token
        let token2 = AlignedToken::new(2, " world".to_string(), 0.5, 0.5, 0.8);
        tracker.add_token(&token2);
        assert_eq!(tracker.get_delta(), " world");

        // Full text check
        assert_eq!(tracker.full_text(), "Hello world");
        assert_eq!(tracker.token_count(), 2);
    }

    #[test]
    fn test_delta_tracker_unicode() {
        let mut tracker = DeltaTracker::new();

        // Add token with unicode
        let token = AlignedToken::new(1, "日本語".to_string(), 0.0, 0.5, 0.9);
        tracker.add_token(&token);
        assert_eq!(tracker.get_delta(), "日本語");

        // Add more unicode
        let token2 = AlignedToken::new(2, "テスト".to_string(), 0.5, 0.5, 0.8);
        tracker.add_token(&token2);
        assert_eq!(tracker.get_delta(), "テスト");
    }

    #[test]
    fn test_sanitize_text() {
        // Control characters should be removed
        assert_eq!(sanitize_text("Hello\x00World"), "HelloWorld");
        assert_eq!(sanitize_text("Test\x1B[0m"), "Test[0m"); // ANSI escape

        // Whitespace should be preserved
        assert_eq!(sanitize_text("Hello World"), "Hello World");
        assert_eq!(sanitize_text("Line1\nLine2"), "Line1\nLine2");
    }

    #[test]
    fn test_find_safe_boundary() {
        let s = "Hello 日本語";

        // ASCII boundary
        assert_eq!(find_safe_utf8_boundary(s, 5), 5);

        // In the middle of a multi-byte char
        assert_eq!(find_safe_utf8_boundary(s, 7), 6); // Backs up to space
    }

    #[test]
    fn test_streaming_builder() {
        let mut events = Vec::new();
        let vocabulary = vec!["Hello".to_string(), " world".to_string()];

        {
            let mut builder = StreamingTranscriptBuilder::new(vocabulary, 0.01, |event| {
                events.push(event);
            });

            builder.add_token(0, 0, 50, 0.9);
            builder.add_token(1, 50, 50, 0.8);
            builder.complete(1.0);
        }

        // Should have received events
        assert!(!events.is_empty());

        // Last event should be Complete
        match events.last() {
            Some(StreamingEvent::Complete { full_text, .. }) => {
                assert_eq!(full_text, "Hello world");
            }
            _ => panic!("Expected Complete event"),
        }
    }
}
