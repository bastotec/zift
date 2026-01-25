pub mod ast;
mod simple;

pub use ast::AstChunker;
pub use simple::CodeChunker;

use crate::store::Chunk;
use std::path::Path;

/// Trait for code chunking strategies
pub trait Chunker {
    fn chunk(&self, file_path: &Path, content: &str) -> Vec<Chunk>;
}

/// Smart chunker that tries AST first, falls back to line-based
pub struct SmartChunker {
    max_lines: usize,
    overlap: usize,
    max_chars: Option<usize>,
}

impl SmartChunker {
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
        // Detect language
        let lang = detect_language(file_path);

        // Try AST chunking for supported languages
        if let Some(ref lang_name) = lang {
            let ast_chunker = if let Some(max) = self.max_chars {
                AstChunker::new().with_max_chars(max)
            } else {
                AstChunker::new()
            };

            if let Some(chunks) = ast_chunker.try_chunk(lang_name, file_path, content) {
                return chunks;
            }
        }

        // Fallback to line-based
        let mut line_chunker = CodeChunker::with_config(self.max_lines, self.overlap);
        if let Some(max) = self.max_chars {
            line_chunker = line_chunker.with_max_chars(max);
        }
        line_chunker.chunk(file_path, content)
    }
}

impl Default for SmartChunker {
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
