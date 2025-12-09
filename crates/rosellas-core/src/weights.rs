use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{Array, Dtype};

use crate::{Error, Result};

pub type WeightMap = HashMap<String, Array>;

pub fn load_safetensors(path: impl AsRef<Path>) -> Result<WeightMap> {
    let tensors = Array::load_safetensors(path.as_ref())?;
    Ok(tensors)
}

pub fn load_safetensors_with_dtype(path: impl AsRef<Path>, dtype: Dtype) -> Result<WeightMap> {
    let mut tensors = Array::load_safetensors(path.as_ref())?;

    // Cast all weights to the requested dtype if different
    for (_name, array) in tensors.iter_mut() {
        if array.dtype() != dtype {
            *array = array.as_dtype(dtype)?;
        }
    }

    Ok(tensors)
}

pub trait WeightLoader {
    fn load_weights(&mut self, weights: &WeightMap, prefix: &str) -> Result<()>;
}

pub struct WeightHelper<'a> {
    weights: &'a WeightMap,
    prefix: String,
}

impl<'a> WeightHelper<'a> {
    pub fn new(weights: &'a WeightMap, prefix: impl Into<String>) -> Self {
        Self {
            weights,
            prefix: prefix.into(),
        }
    }

    pub fn with_prefix(&self, suffix: &str) -> Self {
        let prefix = if self.prefix.is_empty() {
            suffix.to_string()
        } else {
            format!("{}.{}", self.prefix, suffix)
        };
        Self {
            weights: self.weights,
            prefix,
        }
    }

    pub fn get(&self, name: &str) -> Result<&Array> {
        let key = if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{}", self.prefix, name)
        };
        self.weights
            .get(&key)
            .ok_or_else(|| Error::missing_weight(&key))
    }

    pub fn get_optional(&self, name: &str) -> Option<&Array> {
        let key = if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{}", self.prefix, name)
        };
        self.weights.get(&key)
    }

    pub fn keys_with_prefix(&self) -> Vec<&String> {
        self.weights
            .keys()
            .filter(|k| k.starts_with(&self.prefix))
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct WeightSummary {
    pub total_tensors: usize,
    pub total_params: usize,
    pub tensors: Vec<TensorInfo>,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<i32>,
    pub params: usize,
}

impl WeightSummary {
    pub fn from_weights(weights: &WeightMap) -> Self {
        let mut tensors: Vec<_> = weights
            .iter()
            .map(|(name, arr)| {
                let shape = arr.shape().to_vec();
                let params = shape.iter().map(|&d| d as usize).product();
                TensorInfo {
                    name: name.clone(),
                    shape,
                    params,
                }
            })
            .collect();

        tensors.sort_by(|a, b| a.name.cmp(&b.name));

        let total_tensors = tensors.len();
        let total_params = tensors.iter().map(|t| t.params).sum();

        Self {
            total_tensors,
            total_params,
            tensors,
        }
    }

    pub fn print(&self) {
        println!("Weight Summary:");
        println!("  Total tensors: {}", self.total_tensors);
        println!(
            "  Total parameters: {} ({:.2}M)",
            self.total_params,
            self.total_params as f64 / 1_000_000.0
        );
        println!("\nTensors:");
        for t in &self.tensors {
            println!("  {}: {:?} ({} params)", t.name, t.shape, t.params);
        }
    }
}
