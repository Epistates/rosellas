/// A decoded token with timing and confidence information
#[derive(Debug, Clone)]
pub struct DecodedToken {
    pub id: i32,
    pub frame: i32,
    pub confidence: f32,
    /// Duration in frames (from TDT/RNNT duration prediction or frame interval)
    pub duration_frames: i32,
}

impl DecodedToken {
    pub fn new(id: i32, frame: i32, confidence: f32) -> Self {
        Self {
            id,
            frame,
            confidence,
            duration_frames: 1,  // Default to 1 frame
        }
    }

    pub fn with_duration(id: i32, frame: i32, confidence: f32, duration_frames: i32) -> Self {
        Self {
            id,
            frame,
            confidence,
            duration_frames,
        }
    }
}

/// Result of decoding
#[derive(Debug, Clone)]
pub struct DecodingResult {
    pub tokens: Vec<DecodedToken>,
    pub encoder_length: i32,
}

impl DecodingResult {
    pub fn new(tokens: Vec<DecodedToken>, encoder_length: i32) -> Self {
        Self {
            tokens,
            encoder_length,
        }
    }

    pub fn token_ids(&self) -> Vec<i32> {
        self.tokens.iter().map(|t| t.id).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}
