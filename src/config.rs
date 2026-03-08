//! Configuration management with layered loading
//!
//! Precedence (highest to lowest):
//! 1. CLI flags
//! 2. Project config (.zift.json in current directory)
//! 3. Global config (~/.config/zift/config.json)
//! 4. Default values

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Configuration for zift
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Embedding model to use
    pub model: String,

    /// Maximum lines per chunk
    pub chunk_max_lines: usize,

    /// Overlap lines between chunks
    pub chunk_overlap: usize,

    /// Default number of search results
    pub default_limit: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "nomic".to_string(),
            chunk_max_lines: 100,
            chunk_overlap: 20,
            default_limit: 10,
        }
    }
}

impl Config {
    /// Load configuration with proper precedence
    pub fn load(project_path: Option<&Path>) -> Result<Self> {
        let mut config = Self::default();

        // Load global config first (lowest priority)
        if let Some(global_path) = Self::global_config_path() {
            if global_path.exists() {
                if let Ok(global_config) = Self::load_from_file(&global_path) {
                    config.merge(global_config);
                    tracing::debug!("Loaded global config from {}", global_path.display());
                }
            }
        }

        // Load project config (higher priority)
        let project_config_path = project_path
            .map(|p| p.join(".zift.json"))
            .unwrap_or_else(|| PathBuf::from(".zift.json"));

        if project_config_path.exists() {
            if let Ok(project_config) = Self::load_from_file(&project_config_path) {
                config.merge(project_config);
                tracing::debug!(
                    "Loaded project config from {}",
                    project_config_path.display()
                );
            }
        }

        Ok(config)
    }

    /// Load config from a specific file
    fn load_from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: Self = serde_json::from_str(&content)?;
        Ok(config)
    }

    /// Get global config path
    pub fn global_config_path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("zift").join("config.json"))
    }

    /// Get project config path for a directory
    pub fn project_config_path(project_path: &Path) -> PathBuf {
        project_path.join(".zift.json")
    }

    /// Merge another config into this one (other takes precedence for non-default values)
    fn merge(&mut self, other: Self) {
        let default = Self::default();

        if other.model != default.model {
            self.model = other.model;
        }
        if other.chunk_max_lines != default.chunk_max_lines {
            self.chunk_max_lines = other.chunk_max_lines;
        }
        if other.chunk_overlap != default.chunk_overlap {
            self.chunk_overlap = other.chunk_overlap;
        }
        if other.default_limit != default.default_limit {
            self.default_limit = other.default_limit;
        }
    }

    /// Apply CLI overrides
    pub fn with_model(mut self, model: Option<String>) -> Self {
        if let Some(m) = model {
            self.model = m;
        }
        self
    }

    /// Save config to a file
    pub fn save(&self, path: &Path) -> Result<()> {
        let content = serde_json::to_string_pretty(self)?;

        // Create parent directories if needed
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        std::fs::write(path, content)?;
        Ok(())
    }

    /// Get embedding dimension for the configured model
    pub fn embedding_dimension(&self) -> usize {
        match self.model.as_str() {
            "jina-code" | "jina" => 768,
            "bge-small" => 384,
            "minilm" => 384,
            "nomic" => 768,
            "qwen3" | "qwen3-embedding" => 1024,
            "gemma" => 1024,
            _ => 768, // Default fallback
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.model, "nomic");
        assert_eq!(config.chunk_max_lines, 100);
    }

    #[test]
    fn test_merge() {
        let mut base = Config::default();
        let override_config = Config {
            model: "minilm".to_string(),
            ..Default::default()
        };
        base.merge(override_config);
        assert_eq!(base.model, "minilm");
    }
}
