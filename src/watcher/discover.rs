//! File discovery using the `ignore` crate

use anyhow::Result;
use ignore::WalkBuilder;
use std::path::{Path, PathBuf};

/// Discover all indexable files in a directory
pub fn discover_files(path: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();

    let walker = WalkBuilder::new(path)
        .hidden(true) // Respect hidden files
        .git_ignore(true) // Respect .gitignore
        .git_global(true) // Respect global gitignore
        .git_exclude(true) // Respect .git/info/exclude
        .add_custom_ignore_filename(".ziftignore")
        .build();

    for entry in walker {
        let entry = entry?;
        let path = entry.path();

        // Skip directories
        if path.is_dir() {
            continue;
        }

        // Skip binary files (simple heuristic based on extension)
        if is_binary_extension(path) {
            continue;
        }

        // Skip very large files (>1MB)
        if let Ok(metadata) = path.metadata() {
            if metadata.len() > 1_000_000 {
                continue;
            }
        }

        files.push(path.to_path_buf());
    }

    Ok(files)
}

fn is_binary_extension(path: &Path) -> bool {
    const BINARY_EXTENSIONS: &[&str] = &[
        "png", "jpg", "jpeg", "gif", "bmp", "ico", "webp", "mp3", "mp4", "wav", "avi", "mkv",
        "mov", "zip", "tar", "gz", "rar", "7z", "exe", "dll", "so", "dylib", "pdf", "doc", "docx",
        "xls", "xlsx", "wasm", "pyc", "class", "o", "a", "lib", "db", "sqlite", "sqlite3",
    ];

    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| BINARY_EXTENSIONS.contains(&e.to_lowercase().as_str()))
        .unwrap_or(false)
}
