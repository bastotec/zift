use anyhow::{Result, Context};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::{LlamaModel, AddBos};
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_batch::LlamaBatch;
use std::sync::{OnceLock, Arc};
use std::path::PathBuf;

static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();

fn get_backend() -> &'static LlamaBackend {
    BACKEND.get_or_init(|| {
        let mut backend = LlamaBackend::init().expect("Failed to init llama backend");
        backend.void_logs(); // Suppress verbose llama.cpp output
        backend
    })
}

pub struct EmbeddingClient {
    model: Arc<LlamaModel>,
    model_name: String,
}

impl EmbeddingClient {
    /// Create a new embedding client.
    /// 
    /// Note: Users need to download GGUF models and place them in ~/.cache/zift/models/
    /// mkdir -p ~/.cache/zift/models
    /// cd ~/.cache/zift/models
    /// wget https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf
    pub fn new(model_name: Option<&str>) -> Result<Self> {
        let backend = get_backend();
        
        let model_name = model_name.unwrap_or("nomic-embed-text").to_string();
        let model_path = Self::get_model_path(&model_name)?;
        
        let model_params = LlamaModelParams::default()
            .with_n_gpu_layers(100); // Offload all to Metal
        
        let model = LlamaModel::load_from_file(backend, &model_path, &model_params)
            .context("Failed to load embedding model")?;
        
        Ok(Self { 
            model: Arc::new(model), 
            model_name 
        })
    }
    
    fn get_model_path(name: &str) -> Result<PathBuf> {
        // Check ~/.cache/zift/models/ for GGUF files
        let cache_dir = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("zift/models");
        
        let filename = match name {
            "nomic-embed-text" | "nomic" => "nomic-embed-text-v1.5.Q4_K_M.gguf",
            "bge-small" => "bge-small-en-v1.5.Q4_K_M.gguf",
            _ => "nomic-embed-text-v1.5.Q4_K_M.gguf",
        };
        
        let path = cache_dir.join(filename);
        if !path.exists() {
            anyhow::bail!(
                "Model not found: {}. Download from HuggingFace and place in {:?}",
                filename, cache_dir
            );
        }
        Ok(path)
    }
    
    pub fn max_chars(&self) -> usize {
        4096 // nomic supports 8k tokens
    }
    
    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        
        let model = self.model.clone();
        let texts = texts.to_vec();
        let model_name = self.model_name.clone();

        tokio::task::spawn_blocking(move || {
            let backend = get_backend();
            let mut embeddings = Vec::with_capacity(texts.len());
            
            for text in texts {
                // Add prefix for nomic-embed-text
                let prefixed = if model_name.contains("nomic") {
                    format!("search_document: {}", text)
                } else {
                    text
                };
                
                let ctx_params = LlamaContextParams::default()
                    .with_embeddings(true)
                    .with_n_ctx(Some(2048.try_into().unwrap()))
                    .with_n_batch(2048)
                    .with_n_ubatch(2048)
                    .with_n_threads(8);
                let mut ctx = model.new_context(backend, ctx_params)
                    .context("Failed to create llama context")?;
                
                let tokens = model.str_to_token(&prefixed, AddBos::Always)
                    .context("Failed to tokenize text")?;
                
                let mut batch = LlamaBatch::new(ctx.n_ctx() as usize, 1);
                batch.add_sequence(&tokens, 0, false)
                    .context("Failed to add sequence to batch")?;
                ctx.decode(&mut batch)
                    .context("Failed to decode batch")?;
                
                let embedding = ctx.embeddings_seq_ith(0)
                    .context("Failed to get embeddings")?;
                embeddings.push(embedding.to_vec());
            }
            
            Ok(embeddings)
        }).await?
    }
    
    pub fn dimension(&self) -> usize {
        768 // nomic-embed-text
    }
    
    pub fn model_name(&self) -> &str {
        &self.model_name
    }
}
