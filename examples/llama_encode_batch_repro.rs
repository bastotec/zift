use anyhow::{Context, Result};
use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use std::num::NonZeroU32;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut backend = LlamaBackend::init().context("Failed to init llama backend")?;
    backend.void_logs();

    let model_path = dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("zift/models/nomic-embed-text-v1.5.Q4_K_M.gguf");
    if !model_path.exists() {
        anyhow::bail!("Missing model at {}", model_path.display());
    }

    let model = LlamaModel::load_from_file(
        &backend,
        &model_path,
        &LlamaModelParams::default().with_n_gpu_layers(100),
    )
    .context("Failed to load model")?;

    let texts = [
        "search_document: how does configuration loading work",
        "search_document: how do we load config from disk",
    ];
    let tokens: Vec<_> = texts
        .iter()
        .map(|text| {
            model
                .str_to_token(text, AddBos::Always)
                .context("Tokenization failed")
        })
        .collect::<Result<_>>()?;

    println!(
        "token lengths: {:?}",
        tokens.iter().map(Vec::len).collect::<Vec<_>>()
    );

    let ctx_params = LlamaContextParams::default()
        .with_embeddings(true)
        .with_n_ctx(Some(NonZeroU32::new(2048).unwrap()))
        .with_n_batch(2048)
        .with_n_ubatch(2048)
        .with_n_seq_max(tokens.len() as u32)
        .with_pooling_type(LlamaPoolingType::Mean)
        .with_n_threads(8)
        .with_n_threads_batch(8);

    let mut single_ctx = model
        .new_context(&backend, ctx_params.clone())
        .context("Failed to create single context")?;
    for (idx, seq) in tokens.iter().enumerate() {
        let mut batch = LlamaBatch::new(seq.len(), 1);
        batch
            .add_sequence(seq, 0, false)
            .context("Failed to add single sequence")?;
        single_ctx
            .encode(&mut batch)
            .with_context(|| format!("Single encode failed for seq {idx}"))?;
        let embedding = single_ctx
            .embeddings_seq_ith(0)
            .context("Failed to read single embedding")?;
        println!("single seq {idx} embedding dims: {}", embedding.len());
    }

    let mut multi_ctx = model
        .new_context(&backend, ctx_params)
        .context("Failed to create multi context")?;
    let total_tokens: usize = tokens.iter().map(Vec::len).sum();
    let mut batch = LlamaBatch::new(total_tokens, tokens.len() as i32);
    for (idx, seq) in tokens.iter().enumerate() {
        batch
            .add_sequence(seq, idx as i32, false)
            .with_context(|| format!("Failed to add batched sequence {idx}"))?;
    }

    println!(
        "running multi-sequence encode for {} sequences",
        tokens.len()
    );
    match multi_ctx.encode(&mut batch) {
        Ok(()) => {
            for idx in 0..tokens.len() {
                let embedding = multi_ctx
                    .embeddings_seq_ith(idx as i32)
                    .with_context(|| format!("Failed to read batched embedding {idx}"))?;
                println!("batched seq {idx} embedding dims: {}", embedding.len());
            }
            println!("multi-sequence encode succeeded");
            Ok(())
        }
        Err(err) => {
            eprintln!("multi-sequence encode failed: {err:#}");
            Err(err).context("Batched encode repro failed")
        }
    }
}
