use crate::store::Chunk;
use std::path::Path;
use tree_sitter::{Language, Node, Parser};

pub struct AstChunker {
    max_chars: Option<usize>,
}

impl AstChunker {
    pub fn new() -> Self {
        Self { max_chars: None }
    }

    pub fn with_max_chars(mut self, max_chars: usize) -> Self {
        self.max_chars = Some(max_chars);
        self
    }

    /// Try to chunk using AST. Returns None if language not supported.
    pub fn try_chunk(&self, lang: &str, file_path: &Path, content: &str) -> Option<Vec<Chunk>> {
        let language = Self::get_language(lang)?;
        let mut parser = Parser::new();
        parser.set_language(&language).ok()?;

        let tree = parser.parse(content, None)?;
        let root = tree.root_node();

        let mut chunks = Vec::new();
        let file_path_str = file_path.to_string_lossy().to_string();

        // Extract top-level definitions
        self.extract_definitions(root, content.as_bytes(), &file_path_str, lang, &mut chunks);

        // If we got chunks, return them; otherwise None to trigger fallback
        if chunks.is_empty() {
            None
        } else {
            Some(chunks)
        }
    }

    fn get_language(lang: &str) -> Option<Language> {
        match lang {
            "rust" => Some(tree_sitter_rust::LANGUAGE.into()),
            "python" => Some(tree_sitter_python::LANGUAGE.into()),
            "javascript" | "jsx" => Some(tree_sitter_javascript::LANGUAGE.into()),
            "typescript" => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
            "tsx" => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
            _ => None,
        }
    }

    fn extract_definitions(
        &self,
        node: Node,
        source: &[u8],
        file_path: &str,
        lang: &str,
        chunks: &mut Vec<Chunk>,
    ) {
        // For Rust: function_item, impl_item, struct_item, enum_item, mod_item, trait_item
        let dominated_kinds = match lang {
            "rust" => vec![
                "function_item",
                "impl_item",
                "struct_item",
                "enum_item",
                "mod_item",
                "trait_item",
                "const_item",
                "static_item",
                "type_item",
            ],
            "python" => vec![
                "function_definition",
                "class_definition",
                "decorated_definition",
            ],
            "javascript" | "jsx" | "typescript" | "tsx" => vec![
                "function_declaration",
                "class_declaration",
                "method_definition",
                "lexical_declaration", // const/let with arrow functions
                "export_statement",
                "variable_declaration",
            ],
            _ => return,
        };

        // Collect preamble (use statements, etc.) at the start
        let mut preamble_end = 0;
        let mut cursor = node.walk();

        for child in node.children(&mut cursor) {
            if dominated_kinds.contains(&child.kind()) {
                break;
            }
            preamble_end = child.end_byte();
        }

        // Add preamble as first chunk if non-trivial
        if preamble_end > 0 {
            let preamble = &source[..preamble_end];
            if let Ok(text) = std::str::from_utf8(preamble) {
                let text = text.trim();
                if !text.is_empty() && text.lines().count() > 1 {
                    let line_count = text.lines().count();
                    chunks.push(Chunk {
                        file_path: file_path.to_string(),
                        start_line: 1,
                        end_line: line_count,
                        content: text.to_string(),
                        symbol_name: Some("imports".to_string()),
                        language: Some(lang.to_string()),
                    });
                }
            }
        }

        // Extract each top-level definition
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if dominated_kinds.contains(&child.kind()) {
                self.extract_definition(child, source, file_path, lang, chunks);
            }
        }
    }

    fn extract_definition(
        &self,
        node: Node,
        source: &[u8],
        file_path: &str,
        lang: &str,
        chunks: &mut Vec<Chunk>,
    ) {
        let start_byte = node.start_byte();
        let end_byte = node.end_byte();
        let start_line = node.start_position().row + 1;
        let end_line = node.end_position().row + 1;

        let content = match std::str::from_utf8(&source[start_byte..end_byte]) {
            Ok(s) => s.to_string(),
            Err(_) => return,
        };

        // Get symbol name
        let symbol_name = self.get_symbol_name(node, source, lang);

        // Check if chunk is too large
        if let Some(max) = self.max_chars {
            if content.len() > max {
                // Too large - fall back to line-based splitting for this definition
                self.split_large_definition(
                    &content,
                    start_line,
                    file_path,
                    lang,
                    &symbol_name,
                    max,
                    chunks,
                );
                return;
            }
        }

        chunks.push(Chunk {
            file_path: file_path.to_string(),
            start_line,
            end_line,
            content,
            symbol_name,
            language: Some(lang.to_string()),
        });
    }

    fn get_symbol_name(&self, node: Node, source: &[u8], lang: &str) -> Option<String> {
        match lang {
            "rust" => {
                // Look for name/identifier child
                let name_node = node.child_by_field_name("name")?;
                let name =
                    std::str::from_utf8(&source[name_node.start_byte()..name_node.end_byte()])
                        .ok()?;

                let prefix = match node.kind() {
                    "function_item" => "fn",
                    "impl_item" => "impl",
                    "struct_item" => "struct",
                    "enum_item" => "enum",
                    "mod_item" => "mod",
                    "trait_item" => "trait",
                    "const_item" => "const",
                    "static_item" => "static",
                    "type_item" => "type",
                    _ => "",
                };

                Some(format!("{} {}", prefix, name))
            }
            "python" => {
                let name_node = node.child_by_field_name("name")?;
                let name =
                    std::str::from_utf8(&source[name_node.start_byte()..name_node.end_byte()])
                        .ok()?;

                let prefix = match node.kind() {
                    "function_definition" => "def",
                    "class_definition" => "class",
                    "decorated_definition" => {
                        // For decorated, look inside for the actual definition
                        if let Some(inner) = node.child_by_field_name("definition") {
                            match inner.kind() {
                                "function_definition" => "def",
                                "class_definition" => "class",
                                _ => "",
                            }
                        } else {
                            ""
                        }
                    }
                    _ => "",
                };

                Some(format!("{} {}", prefix, name))
            }
            "javascript" | "jsx" | "typescript" | "tsx" => {
                // Try name field first
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name =
                        std::str::from_utf8(&source[name_node.start_byte()..name_node.end_byte()])
                            .ok()?;
                    let prefix = match node.kind() {
                        "function_declaration" => "function",
                        "class_declaration" => "class",
                        "method_definition" => "method",
                        _ => "",
                    };
                    return Some(format!("{} {}", prefix, name));
                }

                // For variable declarations, try to get the variable name
                if node.kind() == "lexical_declaration" || node.kind() == "variable_declaration" {
                    let mut cursor = node.walk();
                    for child in node.children(&mut cursor) {
                        if child.kind() == "variable_declarator" {
                            if let Some(name_node) = child.child_by_field_name("name") {
                                let name = std::str::from_utf8(
                                    &source[name_node.start_byte()..name_node.end_byte()],
                                )
                                .ok()?;
                                return Some(format!("const {}", name));
                            }
                        }
                    }
                }

                None
            }
            _ => None,
        }
    }

    fn split_large_definition(
        &self,
        content: &str,
        base_line: usize,
        file_path: &str,
        lang: &str,
        symbol_name: &Option<String>,
        max_chars: usize,
        chunks: &mut Vec<Chunk>,
    ) {
        // Simple line-based split for oversized definitions
        let lines: Vec<&str> = content.lines().collect();
        let mut current = String::new();
        let mut chunk_start = base_line;
        let mut current_line = base_line;
        let mut part = 1;

        for line in lines {
            let would_be = if current.is_empty() {
                line.len()
            } else {
                current.len() + 1 + line.len()
            };

            if would_be > max_chars && !current.is_empty() {
                let sym = symbol_name
                    .as_ref()
                    .map(|s| format!("{} (part {})", s, part));
                chunks.push(Chunk {
                    file_path: file_path.to_string(),
                    start_line: chunk_start,
                    end_line: current_line - 1,
                    content: current.clone(),
                    symbol_name: sym,
                    language: Some(lang.to_string()),
                });
                current = line.to_string();
                chunk_start = current_line;
                part += 1;
            } else {
                if !current.is_empty() {
                    current.push('\n');
                }
                current.push_str(line);
            }
            current_line += 1;
        }

        if !current.is_empty() {
            let sym = if part > 1 {
                symbol_name
                    .as_ref()
                    .map(|s| format!("{} (part {})", s, part))
            } else {
                symbol_name.clone()
            };
            chunks.push(Chunk {
                file_path: file_path.to_string(),
                start_line: chunk_start,
                end_line: current_line - 1,
                content: current,
                symbol_name: sym,
                language: Some(lang.to_string()),
            });
        }
    }
}
