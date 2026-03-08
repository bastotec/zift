use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::registry::ProjectRegistry;
use crate::Config;

/// Run the add command.
///
/// Behavior:
/// - Registers project in ~/.config/zift/projects.json
/// - If --sync: Always do blocking index
/// - Otherwise: Just register and print message
pub async fn run(path: &Path, force: bool, sync: bool, config: &Config) -> Result<()> {
    let path = crate::registry::resolve_project_path(path)?;

    // Register project
    let mut registry = ProjectRegistry::load()?;
    let is_new = registry.add(&path)?;

    if sync {
        return run_blocking_mode(&path, force, config).await;
    }

    if is_new {
        println!("Added {} to zift.", path.display());
    } else {
        println!("{} is already registered.", path.display());
    }

    println!("Run 'zift query' to index and search.");
    Ok(())
}

/// Prepared chunk with text ready for embedding
struct PreparedChunk {
    chunk: crate::store::Chunk,
    embed_text: String,
}

/// Blocking mode: Index immediately with parallel file processing
async fn run_blocking_mode(path: &Path, force: bool, config: &Config) -> Result<()> {
    tracing::debug!("Indexing {}", path.display());

    let client = crate::embedding::EmbeddingClient::new(Some(&config.model))?;

    // Open/create store
    let mut store = crate::store::VectorStore::open(path)?;

    store.set_index_metadata(&config.model, config.embedding_dimension())?;

    if force {
        store.clear()?;
    }

    // Discover files
    let files = crate::watcher::discover_files(path)?;
    let total_files = files.len();

    if total_files == 0 {
        println!("No files to index.");
        return Ok(());
    }

    println!("Indexing {} files (model: {})", total_files, config.model);

    // Create progress bar
    let pb = ProgressBar::new(total_files as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template(
                "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
            )?
            .progress_chars("#>-"),
    );

    // Build chunker
    let chunker =
        crate::chunker::SmartChunker::with_config(config.chunk_max_lines, config.chunk_overlap)
            .with_max_chars(client.max_chars());

    let processed_count = AtomicUsize::new(0);

    // Phase 1: Parallel file reading and chunking
    // Collect file hashes we need to check (can't do DB access in parallel)
    let file_data: Vec<_> = files
        .iter()
        .filter_map(|file_path| {
            let relative_path = file_path.strip_prefix(path).unwrap_or(file_path);
            let file_hash = crate::store::compute_file_hash(file_path).ok()?;
            Some((file_path.clone(), relative_path.to_path_buf(), file_hash))
        })
        .collect();

    // Filter to files that need indexing (sequential DB check)
    let files_to_index: Vec<_> = file_data
        .into_iter()
        .filter(|(_, relative_path, file_hash)| {
            force
                || !store
                    .is_file_indexed(relative_path, file_hash)
                    .unwrap_or(false)
        })
        .collect();

    // Parallel: Read files and create chunks
    let prepared_chunks: Vec<PreparedChunk> = files_to_index
        .par_iter()
        .flat_map(|(file_path, relative_path, _file_hash)| {
            pb.inc(1);
            processed_count.fetch_add(1, Ordering::Relaxed);

            let content = match std::fs::read_to_string(file_path) {
                Ok(c) => c,
                Err(_) => return vec![],
            };

            chunker
                .chunk(relative_path, &content)
                .into_iter()
                .flat_map(|chunk| {
                    chunk
                        .split_for_embedding(client.max_chars())
                        .into_iter()
                        .map(|chunk| {
                            let embed_text = chunk.embedding_text();
                            PreparedChunk { chunk, embed_text }
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        .collect();

    pb.finish_and_clear();

    if prepared_chunks.is_empty() {
        // Mark binary/empty files as indexed
        for (_, relative_path, file_hash) in &files_to_index {
            store.mark_file_indexed(relative_path, file_hash)?;
        }
        println!("No text content to index.");
        return Ok(());
    }

    // Phase 2: Batch embedding (fastembed handles internal parallelism)
    println!("Embedding {} chunks...", prepared_chunks.len());

    const BATCH_SIZE: usize = 256;
    let embed_pb = ProgressBar::new(prepared_chunks.len() as u64);
    embed_pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len}")?
            .progress_chars("#>-"),
    );

    for batch in prepared_chunks.chunks(BATCH_SIZE) {
        let texts: Vec<String> = batch.iter().map(|p| p.embed_text.clone()).collect();

        let embeddings = client.embed(&texts).await?;

        for (prepared, embedding) in batch.iter().zip(embeddings.into_iter()) {
            store.insert_chunk(&prepared.chunk, &embedding)?;
        }

        embed_pb.inc(batch.len() as u64);
    }

    embed_pb.finish_and_clear();

    // Mark all processed files as indexed
    let mut indexed_files = std::collections::HashSet::new();
    for (_, relative_path, file_hash) in &files_to_index {
        if indexed_files.insert(relative_path.clone()) {
            store.mark_file_indexed(relative_path, file_hash)?;
        }
    }

    let stats = store.stats()?;
    println!(
        "Indexed {} chunks from {} files",
        stats.total_chunks, stats.total_files
    );

    Ok(())
}
