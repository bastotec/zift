mod sqlite;

pub use sqlite::VectorStore;

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
    pub symbol_name: Option<String>,
    pub language: Option<String>,
}

impl Chunk {
    pub fn embedding_text(&self) -> String {
        format!("{}:{}\n{}", self.file_path, self.start_line, self.content)
    }

    pub fn embedding_fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};

        let mut hasher = Sha256::new();
        hasher.update(self.content.as_bytes());
        hasher.update([0]);
        hasher.update(self.symbol_name.as_deref().unwrap_or_default().as_bytes());
        hasher.update([0]);
        hasher.update(self.language.as_deref().unwrap_or_default().as_bytes());
        hex::encode(hasher.finalize())
    }

    pub fn split_for_embedding(&self, max_chars: usize) -> Vec<Chunk> {
        if self.embedding_text().len() <= max_chars {
            return vec![self.clone()];
        }

        let prefix = format!("{}:{}\n", self.file_path, self.start_line);
        let content_budget = max_chars.saturating_sub(prefix.len()).max(1);
        let mut parts = Vec::new();
        let mut current = String::new();
        let mut chunk_start_line = self.start_line;
        let mut chunk_end_line = self.start_line;

        for (line_offset, line) in self.content.lines().enumerate() {
            let line_number = self.start_line + line_offset;
            let segments = split_text_hard(line, content_budget);

            for segment in segments {
                let additional = if current.is_empty() {
                    segment.len()
                } else {
                    current.len() + 1 + segment.len()
                };

                if additional > content_budget && !current.is_empty() {
                    parts.push(Chunk {
                        file_path: self.file_path.clone(),
                        start_line: chunk_start_line,
                        end_line: chunk_end_line,
                        content: current,
                        symbol_name: self.symbol_name.clone(),
                        language: self.language.clone(),
                    });
                    current = String::new();
                    chunk_start_line = line_number;
                }

                if current.is_empty() {
                    chunk_start_line = line_number;
                    chunk_end_line = line_number;
                    current.push_str(&segment);
                } else {
                    current.push('\n');
                    current.push_str(&segment);
                    chunk_end_line = line_number;
                }
            }
        }

        if !current.is_empty() {
            parts.push(Chunk {
                file_path: self.file_path.clone(),
                start_line: chunk_start_line,
                end_line: chunk_end_line,
                content: current,
                symbol_name: self.symbol_name.clone(),
                language: self.language.clone(),
            });
        }

        if parts.is_empty() {
            vec![self.clone()]
        } else {
            parts
        }
    }
}

fn split_text_hard(text: &str, max_bytes: usize) -> Vec<String> {
    if text.len() <= max_bytes {
        return vec![text.to_string()];
    }

    let mut parts = Vec::new();
    let mut start = 0;

    while start < text.len() {
        let mut end = (start + max_bytes).min(text.len());
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            end = text[start..]
                .char_indices()
                .nth(1)
                .map(|(idx, _)| start + idx)
                .unwrap_or(text.len());
        }
        parts.push(text[start..end].to_string());
        start = end;
    }

    parts
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub score: f32,
    pub content: String,
    pub symbol_name: Option<String>,
}

#[derive(Debug)]
pub struct IndexStats {
    pub total_files: usize,
    pub total_chunks: usize,
    pub model_name: String,
    pub dimension: usize,
    pub last_updated: String,
}

/// Compute SHA256 hash of a file
pub fn compute_file_hash(path: &Path) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};

    let content = std::fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(&content);
    let result = hasher.finalize();
    Ok(hex::encode(result))
}

#[cfg(test)]
mod tests {
    use super::Chunk;

    #[test]
    fn splits_long_single_line_for_embedding() {
        let chunk = Chunk {
            file_path: "src/main.rs".to_string(),
            start_line: 10,
            end_line: 10,
            content: "x".repeat(5000),
            symbol_name: None,
            language: Some("rust".to_string()),
        };

        let parts = chunk.split_for_embedding(512);

        assert!(parts.len() > 1);
        assert!(parts.iter().all(|part| part.embedding_text().len() <= 512));
        assert!(parts
            .iter()
            .all(|part| part.start_line == 10 && part.end_line == 10));
    }
}
