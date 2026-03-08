use anyhow::Result;
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::store::SearchResult;
use crate::{Config, OutputFormat};

pub async fn run(
    query: &str,
    path: &Path,
    limit: usize,
    format: &OutputFormat,
    local: bool,
    exact: bool,
    regex: bool,
    config: &Config,
) -> Result<()> {
    let total_start = Instant::now();
    let path = crate::registry::resolve_project_path(path)?;
    let cwd = std::env::current_dir()?.canonicalize()?;
    tracing::debug!("Searching for '{}' in {}", query, path.display());

    let mut registry = crate::ProjectRegistry::load()?;
    let was_registered = registry.add(&path)?;
    if was_registered {
        eprintln!("Registered {}.", path.display());
    }

    ensure_index_ready(&path, config).await?;

    // Before searching, refresh stale files
    let index_start = Instant::now();
    let indexed_count = refresh_stale_files(&path, config).await?;
    let index_time = index_start.elapsed();

    // Get the store
    let store = crate::store::VectorStore::open(&path)?;

    // Search
    let search_limit = if local { limit * 10 } else { limit };
    let retrieval_start = Instant::now();

    let results = if regex {
        store.search_regex(query, search_limit)?
    } else if exact {
        store.search_exact(query, search_limit)?
    } else {
        // Get embedding for query using config
        let client = crate::embedding::EmbeddingClient::new(Some(&config.model))?;
        let query_embedding = client.embed(&[query.to_string()]).await?;
        let query_vec = &query_embedding[0];

        // Run both searches for hybrid RRF fusion
        let semantic_results = store.search(query_vec, search_limit * 2)?;
        let lexical_results = store
            .search_fts(query, search_limit * 2)
            .unwrap_or_default();

        // Fuse results
        rrf_fusion(semantic_results, lexical_results, 60.0)
    };

    // Filter to local directory if requested
    let results: Vec<_> = if local {
        let cwd_relative = cwd.strip_prefix(&path).unwrap_or(&cwd);
        results
            .into_iter()
            .filter(|r| {
                let result_path = Path::new(&r.file_path);
                result_path.starts_with(cwd_relative)
            })
            .take(limit)
            .collect()
    } else {
        results.into_iter().take(limit).collect()
    };

    let retrieval_time = retrieval_start.elapsed();

    if results.is_empty() {
        println!("No results found.");
        print_performance_summary(
            total_start.elapsed(),
            retrieval_time,
            index_time,
            indexed_count,
        );
        return Ok(());
    }

    // Format output
    for result in results {
        match format {
            OutputFormat::Grep => {
                // file:start_line-end_line:score
                println!(
                    "{}:{}-{}:{:.2}%",
                    result.file_path,
                    result.start_line,
                    result.end_line,
                    result.score * 100.0
                );
            }
            OutputFormat::Json => {
                println!("{}", serde_json::to_string(&result)?);
            }
            OutputFormat::Vim => {
                // +line file (vim-compatible)
                println!("+{} {}", result.start_line, result.file_path);
            }
        }
    }

    print_performance_summary(
        total_start.elapsed(),
        retrieval_time,
        index_time,
        indexed_count,
    );

    Ok(())
}

async fn ensure_index_ready(path: &Path, config: &Config) -> Result<()> {
    let store = crate::store::VectorStore::open(path)?;

    if !store.has_index()? {
        eprintln!("No index found for {}. Building one now...", path.display());
        crate::commands::index::run(path, false, true, config).await?;
        return Ok(());
    }

    let stats = store.stats()?;
    if stats.model_name != config.model {
        eprintln!(
            "Index model '{}' does not match configured model '{}'. Rebuilding...",
            stats.model_name, config.model
        );
        crate::commands::index::run(path, true, true, config).await?;
    }

    Ok(())
}

/// Reciprocal Rank Fusion - combines semantic and lexical results
/// Formula: score(d) = Σ 1/(k + rank)
fn rrf_fusion(
    semantic: Vec<SearchResult>,
    lexical: Vec<SearchResult>,
    k: f32,
) -> Vec<SearchResult> {
    let mut scores: HashMap<String, (f32, Option<SearchResult>)> = HashMap::new();

    // Score semantic results by rank
    for (rank, result) in semantic.into_iter().enumerate() {
        let key = format!(
            "{}:{}:{}",
            result.file_path, result.start_line, result.end_line
        );
        let rrf_score = 1.0 / (k + rank as f32 + 1.0);
        scores
            .entry(key.clone())
            .and_modify(|(s, _)| *s += rrf_score)
            .or_insert((rrf_score, Some(result)));
    }

    // Score lexical results by rank
    for (rank, result) in lexical.into_iter().enumerate() {
        let key = format!(
            "{}:{}:{}",
            result.file_path, result.start_line, result.end_line
        );
        let rrf_score = 1.0 / (k + rank as f32 + 1.0);
        scores
            .entry(key.clone())
            .and_modify(|(s, _)| *s += rrf_score)
            .or_insert((rrf_score, Some(result)));
    }

    // Sort by combined score and extract results
    let mut results: Vec<_> = scores
        .into_iter()
        .filter_map(|(_, (score, result))| {
            result.map(|mut r| {
                r.score = score;
                r
            })
        })
        .collect();

    results.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Normalize scores so 1.0 is the maximum possible RRF score (Rank 1 in both semantic & lexical)
    let max_possible = 2.0 / (k + 1.0);
    for r in &mut results {
        // Power-law scaling (gamma=2.5) + 95% cap
        let normalized = (r.score / max_possible).min(1.0);
        r.score = (normalized.powf(2.5) * 0.95).max(0.01);
    }

    results
}

fn print_performance_summary(
    total: Duration,
    retrieval: Duration,
    index: Duration,
    indexed_count: usize,
) {
    let total_ms = total.as_millis();
    let retrieval_ms = retrieval.as_millis();
    let index_ms = index.as_millis();

    if indexed_count > 0 {
        eprintln!(
            "⏱ {}ms total (retrieval: {}ms, indexed {} files: {}ms)",
            total_ms, retrieval_ms, indexed_count, index_ms
        );
    } else {
        eprintln!("⏱ {}ms total (retrieval: {}ms)", total_ms, retrieval_ms);
    }
}

/// Refresh stale files, returns count of files indexed
async fn refresh_stale_files(path: &Path, config: &Config) -> Result<usize> {
    let store = crate::store::VectorStore::open(path)?;

    let stats = store.stats()?;
    if stats.model_name != config.model {
        return Ok(0);
    }

    // Get list of files that need re-indexing
    let stale_files = store.get_stale_files(path)?;

    if stale_files.is_empty() {
        return Ok(0);
    }

    let count = stale_files.len();
    eprintln!("Refreshing {} stale files...", count);

    let client = crate::embedding::EmbeddingClient::new(Some(&config.model))?;

    let chunker =
        crate::chunker::SmartChunker::with_config(config.chunk_max_lines, config.chunk_overlap)
            .with_max_chars(client.max_chars());

    let store = crate::store::VectorStore::open(path)?;

    for file_path in &stale_files {
        let relative_path = file_path.strip_prefix(path).unwrap_or(file_path.as_path());
        let file_hash = crate::store::compute_file_hash(file_path)?;

        let content = match std::fs::read_to_string(file_path) {
            Ok(c) => c,
            Err(_) => {
                // Binary/unreadable file - mark as indexed so we don't retry
                store.mark_file_indexed(relative_path, &file_hash)?;
                continue;
            }
        };

        let chunks: Vec<_> = chunker
            .chunk(relative_path, &content)
            .into_iter()
            .flat_map(|chunk| chunk.split_for_embedding(client.max_chars()))
            .collect();
        let mut reusable_embeddings = store.get_file_chunk_embeddings(relative_path)?;
        let mut prepared_chunks: Vec<_> = chunks
            .iter()
            .cloned()
            .map(|chunk| {
                let embed_text = chunk.embedding_text();
                let embedding = reusable_embeddings
                    .get_mut(&chunk.embedding_fingerprint())
                    .and_then(Vec::pop);
                (chunk, embed_text, embedding)
            })
            .collect();

        let texts_to_embed: Vec<String> = prepared_chunks
            .iter()
            .filter(|(_, _, embedding)| embedding.is_none())
            .map(|(_, embed_text, _)| embed_text.clone())
            .collect();

        if !texts_to_embed.is_empty() {
            // Deduplicate within this file's refresh
            let mut embed_locs: std::collections::HashMap<String, Vec<usize>> =
                std::collections::HashMap::new();
            for (idx, (_, embed_text, embedding)) in prepared_chunks.iter().enumerate() {
                if embedding.is_none() {
                    embed_locs.entry(embed_text.clone()).or_default().push(idx);
                }
            }

            let unique_texts: Vec<_> = embed_locs.keys().cloned().collect();
            let embeddings = client.embed(&unique_texts).await?;

            for (text, embedding) in unique_texts.iter().zip(embeddings.into_iter()) {
                if let Some(idxs) = embed_locs.get(text) {
                    for &idx in idxs {
                        prepared_chunks[idx].2 = Some(embedding.clone());
                    }
                }
            }
        }

        store.delete_file_chunks(relative_path)?;

        for (chunk, _, embedding) in prepared_chunks {
            if let Some(embedding) = embedding {
                store.insert_chunk(&chunk, &embedding)?;
            }
        }

        store.mark_file_indexed(relative_path, &file_hash)?;
    }

    Ok(count)
}
