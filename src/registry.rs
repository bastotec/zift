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
        let path = resolve_project_path(path)?;
        if self.projects.contains(&path) {
            return Ok(false);
        }
        self.projects.push(path);
        self.save()?;
        Ok(true)
    }

    pub fn remove(&mut self, path: &Path) -> Result<bool> {
        let path = resolve_project_path(path).unwrap_or_else(|_| path.to_path_buf());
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

pub fn resolve_project_path(path: &Path) -> Result<PathBuf> {
    let canonical = path.canonicalize()?;
    let start = if canonical.is_file() {
        canonical.parent().unwrap_or(&canonical)
    } else {
        &canonical
    };

    Ok(find_git_root(start).unwrap_or_else(|| start.to_path_buf()))
}

fn find_git_root(path: &Path) -> Option<PathBuf> {
    path.ancestors()
        .find(|ancestor| ancestor.join(".git").exists())
        .map(Path::to_path_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_git_root_from_nested_directory() {
        let base = std::env::temp_dir().join(format!(
            "zift-registry-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let nested = base.join("repo/src/nested");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::create_dir_all(base.join("repo/.git")).unwrap();

        let resolved = resolve_project_path(&nested).unwrap();
        assert_eq!(resolved, base.join("repo").canonicalize().unwrap());

        std::fs::remove_dir_all(&base).unwrap();
    }
}
