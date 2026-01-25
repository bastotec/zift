//! Simple line-based chunking with overlap
//!
//! This is a fallback chunker that works for any file type.
//! For v1, we use this instead of tree-sitter to reduce complexity.

use crate::store::Chunk;
use std::path::Path;

pub struct CodeChunker {
    /// Maximum number of lines per chunk
    max_lines: usize,
    /// Number of lines to overlap between chunks
    overlap: usize,
    /// Maximum number of characters per chunk (model context limit)
    max_chars: Option<usize>,
}

impl CodeChunker {
    pub fn new() -> Self {
        Self {
            max_lines: 50,
            overlap: 10,
            max_chars: None,
        }
    }

    pub fn with_config(max_lines: usize, overlap: usize) -> Self {
        Self {
            max_lines,
            overlap,
            max_chars: None,
        }
    }

    pub fn with_max_chars(mut self, max_chars: usize) -> Self {
        self.max_chars = Some(max_chars);
        self
    }

    pub fn chunk(&self, file_path: &Path, content: &str) -> Vec<Chunk> {
        let file_path_str = file_path.to_string_lossy().to_string();
        let language = detect_language(file_path);
        let lines: Vec<&str> = content.lines().collect();

        if lines.is_empty() {
            return vec![];
        }

        let mut chunks = Vec::new();
        let mut start = 0;

        while start < lines.len() {
            let end = (start + self.max_lines).min(lines.len());
            let chunk_content = lines[start..end].join("\n");

            // If we have a char limit and this chunk exceeds it, we need to split it further
            if let Some(max_chars) = self.max_chars {
                if chunk_content.len() > max_chars {
                    let sub_chunks = self.split_by_chars(
                        &chunk_content,
                        max_chars,
                        start + 1,
                        &file_path_str,
                        &language,
                    );
                    chunks.extend(sub_chunks);

                    // Move start forward, accounting for overlap
                    let step = self.max_lines - self.overlap;
                    start += step.max(1);
                    continue;
                }
            }

            chunks.push(Chunk {
                file_path: file_path_str.clone(),
                start_line: start + 1, // 1-indexed
                end_line: end,
                content: chunk_content,
                symbol_name: None,
                language: language.clone(),
            });

            // Move start forward, accounting for overlap
            let step = self.max_lines - self.overlap;
            start += step.max(1); // Ensure we always make progress
        }

        chunks
    }

    fn split_by_chars(
        &self,
        content: &str,
        max_chars: usize,
        base_line: usize,
        file_path: &str,
        language: &Option<String>,
    ) -> Vec<Chunk> {
        let mut result = Vec::new();
        let lines: Vec<&str> = content.lines().collect();
        let mut current_chunk = String::new();
        let mut chunk_start_line = base_line;
        let mut current_line = base_line;

        for line in lines {
            // Check if adding this line would exceed limit
            let new_len = if current_chunk.is_empty() {
                line.len()
            } else {
                current_chunk.len() + 1 + line.len() // +1 for newline
            };

            if new_len > max_chars && !current_chunk.is_empty() {
                // Flush current chunk
                result.push(Chunk {
                    file_path: file_path.to_string(),
                    start_line: chunk_start_line,
                    end_line: current_line - 1,
                    content: current_chunk.clone(),
                    symbol_name: None,
                    language: language.clone(),
                });
                current_chunk = line.to_string();
                chunk_start_line = current_line;
            } else {
                if !current_chunk.is_empty() {
                    current_chunk.push('\n');
                }
                current_chunk.push_str(line);
            }
            current_line += 1;
        }

        // Don't forget last chunk
        if !current_chunk.is_empty() {
            result.push(Chunk {
                file_path: file_path.to_string(),
                start_line: chunk_start_line,
                end_line: current_line - 1,
                content: current_chunk,
                symbol_name: None,
                language: language.clone(),
            });
        }

        result
    }
}

impl Default for CodeChunker {
    fn default() -> Self {
        Self::new()
    }
}

fn detect_language(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?;

    let lang = match ext.to_lowercase().as_str() {
        "rs" => "rust",
        "py" => "python",
        "js" => "javascript",
        "ts" => "typescript",
        "tsx" => "tsx",
        "jsx" => "jsx",
        "go" => "go",
        "rb" => "ruby",
        "java" => "java",
        "c" => "c",
        "cpp" | "cc" | "cxx" => "cpp",
        "h" | "hpp" => "c-header",
        "cs" => "csharp",
        "php" => "php",
        "swift" => "swift",
        "kt" | "kts" => "kotlin",
        "scala" => "scala",
        "sh" | "bash" => "bash",
        "zsh" => "zsh",
        "fish" => "fish",
        "lua" => "lua",
        "sql" => "sql",
        "md" | "markdown" => "markdown",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        "toml" => "toml",
        "xml" => "xml",
        "html" => "html",
        "css" => "css",
        "scss" | "sass" => "scss",
        "vue" => "vue",
        "svelte" => "svelte",
        _ => return None,
    };

    Some(lang.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_small_file() {
        let chunker = CodeChunker::new();
        let content = "line 1\nline 2\nline 3";
        let chunks = chunker.chunk(Path::new("test.rs"), content);

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 3);
    }

    #[test]
    fn test_large_file_chunks() {
        let chunker = CodeChunker::with_config(10, 2);
        let lines: Vec<String> = (1..=25).map(|i| format!("line {}", i)).collect();
        let content = lines.join("\n");
        let chunks = chunker.chunk(Path::new("test.py"), &content);

        assert!(chunks.len() > 1);
        // Check overlap
        assert!(chunks[0].end_line >= chunks[1].start_line - 1);
    }

    #[test]
    fn test_language_detection() {
        assert_eq!(
            detect_language(Path::new("foo.rs")),
            Some("rust".to_string())
        );
        assert_eq!(
            detect_language(Path::new("bar.py")),
            Some("python".to_string())
        );
        assert_eq!(detect_language(Path::new("baz")), None);
    }
}
