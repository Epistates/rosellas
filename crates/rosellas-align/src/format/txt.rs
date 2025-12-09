use crate::{AlignedResult, Formatter};
use rosellas_core::Result;

pub struct TxtFormatter;

impl Formatter for TxtFormatter {
    fn format(&self, result: &AlignedResult) -> Result<String> {
        Ok(result.text.clone())
    }
}
