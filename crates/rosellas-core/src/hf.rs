use std::path::PathBuf;

use hf_hub::Repo;
use hf_hub::api::sync::{Api, ApiBuilder, ApiRepo};

use crate::Result;

pub struct HfClient {
    api: Api,
}

impl HfClient {
    pub fn new(cache_dir: Option<PathBuf>) -> Result<Self> {
        let mut builder = ApiBuilder::new();
        if let Some(dir) = cache_dir {
            builder = builder.with_cache_dir(dir);
        }
        let api = builder.build()?;
        Ok(Self { api })
    }

    pub fn repo(&self, model_id: &str) -> HfRepo {
        HfRepo {
            inner: self.api.repo(Repo::model(model_id.to_string())),
        }
    }
}

pub struct HfRepo {
    inner: ApiRepo,
}

impl HfRepo {
    pub fn get(&self, filename: &str) -> Result<PathBuf> {
        Ok(self.inner.get(filename)?)
    }

    pub fn config(&self) -> Result<PathBuf> {
        self.get("config.json")
    }

    pub fn weights(&self) -> Result<PathBuf> {
        self.get("model.safetensors")
    }

    /// Get NeMo checkpoint file (for nemotron models)
    pub fn nemo_checkpoint(&self, model_name: &str) -> Result<PathBuf> {
        self.get(&format!("{}.nemo", model_name))
    }
}

pub fn fetch_model(model_id: &str, cache_dir: Option<PathBuf>) -> Result<(PathBuf, PathBuf)> {
    let client = HfClient::new(cache_dir)?;
    let repo = client.repo(model_id);
    let config_path = repo.config()?;
    let weights_path = repo.weights()?;
    Ok((config_path, weights_path))
}
