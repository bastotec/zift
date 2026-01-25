use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProjectRegistry {
    pub projects: Vec<PathBuf>,
}

impl ProjectRegistry {
    pub fn path() -> Result<PathBuf> {
        let config_dir =
            dirs::config_dir().ok_or_else(|| anyhow::anyhow!("Could not find config directory"))?;
        Ok(config_dir.join("zift").join("projects.json"))
    }

    pub fn load() -> Result<Self> {
        let path = Self::path()?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let content = std::fs::read_to_string(&path)?;
        Ok(serde_json::from_str(&content)?)
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::path()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let content = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, content)?;
        Ok(())
    }

    pub fn add(&mut self, path: &Path) -> Result<bool> {
        let path = path.canonicalize()?;
        if self.projects.contains(&path) {
            return Ok(false);
        }
        self.projects.push(path);
        self.save()?;
        Ok(true)
    }

    pub fn remove(&mut self, path: &Path) -> Result<bool> {
        let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let len_before = self.projects.len();
        self.projects.retain(|p| p != &path);
        if self.projects.len() != len_before {
            self.save()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}
