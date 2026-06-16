//! CoreML / Apple Neural Engine embedding backend (MiniLM-L6, 384-d).
//!
//! Runs a real transformer on the ANE through a small Objective-C++ shim (see
//! `coreml_shim.mm`). Mean-pooling + L2 normalization are baked into the CoreML
//! graph, so the model emits final embeddings directly.
//!
//! Chunks are routed to the smallest fixed-shape model that fits their token
//! length; longer chunks are truncated to the largest available bucket. Short
//! chunks therefore embed far cheaper than the long tail — the key to staying
//! under the index-time budget on the ANE.
//!
//! Provisioning: the tokenizer auto-downloads from HuggingFace; the (large)
//! compiled models are built once via `scripts/build-ane-models.sh`. The first
//! model load compiles the network for the Neural Engine (~60s, then cached on
//! disk by CoreML), so `zift setup --model minilm` pre-warms that compile and
//! every subsequent index runs warm.

use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::io::Write;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

extern "C" {
    fn zift_cml_load(path: *const c_char) -> *mut c_void;
    fn zift_cml_embed(
        model: *mut c_void,
        ids: *const i32,
        mask: *const i32,
        batch: c_int,
        seq: c_int,
        out: *mut f32,
        dim: c_int,
    ) -> c_int;
    fn zift_cml_free(model: *mut c_void);
}

const DIM: usize = 384;
const BATCH: usize = 64;
/// Candidate sequence-length buckets, ascending. Only the ones whose compiled
/// model is present on disk are actually loaded; a chunk routes to the smallest
/// bucket that fits and longer chunks are truncated to the largest.
///
/// Capped at 128 tokens: this is the speed/quality point that indexes docana
/// from scratch in ~42s (under the 60s target) with correct, discriminative
/// embeddings. Adding 256 (and provisioning `minilm_s256.mlmodelc`) embeds
/// longer chunks in full but pushes indexing to ~110s. 64 stays a candidate for
/// a faster short-chunk path once its conversion is reliable.
const CANDIDATE_BUCKETS: [usize; 2] = [64, 128];

const TOKENIZER_FILE: &str = "minilm-l6-tokenizer.json";
const TOKENIZER_URL: &str =
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json";

/// Directory where provisioned models + tokenizer live.
pub fn models_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("zift/models")
}

fn download_to(url: &str, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension("download");
    let mut resp = reqwest::blocking::get(url)
        .with_context(|| format!("Failed to start download {url}"))?
        .error_for_status()
        .with_context(|| format!("Failed to download {url}"))?;
    let mut f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    resp.copy_to(&mut f).with_context(|| format!("write {}", tmp.display()))?;
    f.flush()?;
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Ensure the tokenizer and at least one bucket model are present, downloading
/// the tokenizer if needed. The large compiled models can't be hosted/bundled
/// yet, so a missing model is a clear, actionable error.
pub fn provision() -> Result<()> {
    let dir = models_dir();
    std::fs::create_dir_all(&dir)?;

    let tok = dir.join(TOKENIZER_FILE);
    if !tok.exists() {
        eprintln!("Downloading MiniLM tokenizer...");
        download_to(TOKENIZER_URL, &tok)?;
    }

    let have_model = CANDIDATE_BUCKETS
        .iter()
        .any(|s| dir.join(format!("minilm_s{s}.mlmodelc")).exists());
    if !have_model {
        anyhow::bail!(
            "No CoreML ANE model found in {}.\n\
             Build it once (needs Python 3.11; ~2 min on a warm toolchain):\n    \
             bash scripts/build-ane-models.sh",
            dir.display()
        );
    }
    Ok(())
}

/// Owned CoreML model handle. MLModel predictions are thread-safe and the
/// handle lives for the process lifetime.
struct Model(*mut c_void);
unsafe impl Send for Model {}
unsafe impl Sync for Model {}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { zift_cml_free(self.0) }
    }
}

pub struct CoreMlEmbedder {
    tokenizer: Arc<Tokenizer>,
    models: Arc<HashMap<usize, Model>>,
    /// Loaded buckets, ascending.
    buckets: Arc<Vec<usize>>,
}

impl CoreMlEmbedder {
    pub fn new(_model_name: &str) -> Result<Self> {
        // Download the tokenizer / verify the model is built before loading.
        provision()?;

        let dir = models_dir();

        let tok_path = dir.join(TOKENIZER_FILE);
        let mut tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            anyhow!(
                "Failed to load tokenizer at {} ({e}). Build the ANE models first.",
                tok_path.display()
            )
        })?;
        // The tokenizer.json ships with fixed-length padding (and truncation)
        // enabled. We bucket + pad ourselves and derive the attention mask from the
        // real token count — so tokenizer-side padding would mask PAD tokens as real
        // and collapse every embedding toward the [PAD] vector. Disable both.
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("failed to disable tokenizer truncation: {e}"))?;

        // Loading each model compiles it for the Neural Engine on first use
        // (cached by CoreML afterwards) — this is the expensive one-time step.
        let mut models = HashMap::new();
        let mut buckets = Vec::new();
        for &seq in CANDIDATE_BUCKETS.iter() {
            let path = dir.join(format!("minilm_s{seq}.mlmodelc"));
            if !path.exists() {
                continue;
            }
            let cpath = CString::new(path.to_string_lossy().as_bytes())?;
            let handle = unsafe { zift_cml_load(cpath.as_ptr()) };
            if handle.is_null() {
                return Err(anyhow!("zift_cml_load failed for {}", path.display()));
            }
            models.insert(seq, Model(handle));
            buckets.push(seq);
        }

        if buckets.is_empty() {
            return Err(anyhow!(
                "No CoreML bucket models (minilm_s*.mlmodelc) found in {}",
                dir.display()
            ));
        }

        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            models: Arc::new(models),
            buckets: Arc::new(buckets),
        })
    }

    pub fn max_chars(&self) -> usize {
        1500
    }

    /// Run a tiny embed to force the ANE program compile + predict path through
    /// (CoreML caches the compiled program on disk, so this is the pre-warm).
    pub fn warm(&self) -> Result<()> {
        embed_blocking(
            &self.tokenizer,
            &self.models,
            &self.buckets,
            &["warm up the neural engine".to_string()],
        )
        .map(|_| ())
    }

    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let tokenizer = self.tokenizer.clone();
        let models = self.models.clone();
        let buckets = self.buckets.clone();
        let texts = texts.to_vec();

        tokio::task::spawn_blocking(move || embed_blocking(&tokenizer, &models, &buckets, &texts))
            .await?
    }
}

fn bucket_for(len: usize, buckets: &[usize]) -> usize {
    for &b in buckets.iter() {
        if len <= b {
            return b;
        }
    }
    *buckets.last().unwrap()
}

fn embed_blocking(
    tokenizer: &Tokenizer,
    models: &HashMap<usize, Model>,
    buckets: &[usize],
    texts: &[String],
) -> Result<Vec<Vec<f32>>> {
    let encodings = tokenizer
        .encode_batch(texts.to_vec(), true)
        .map_err(|e| anyhow!("tokenization failed: {e}"))?;

    let max_seq = *buckets.last().unwrap();
    let token_ids: Vec<Vec<i32>> = encodings
        .iter()
        .map(|enc| {
            let ids = enc.get_ids();
            let take = ids.len().min(max_seq);
            ids[..take].iter().map(|&x| x as i32).collect()
        })
        .collect();

    // Group chunk indices by the bucket (seq length) they route to.
    let mut by_bucket: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, ids) in token_ids.iter().enumerate() {
        by_bucket
            .entry(bucket_for(ids.len(), buckets))
            .or_default()
            .push(i);
    }

    let mut out: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];

    for (&seq, idxs) in by_bucket.iter() {
        let model = models
            .get(&seq)
            .ok_or_else(|| anyhow!("no CoreML model for bucket {seq}"))?;

        for batch_idx in idxs.chunks(BATCH) {
            let mut ids = vec![0i32; BATCH * seq];
            let mut mask = vec![0i32; BATCH * seq];
            for (row, &ci) in batch_idx.iter().enumerate() {
                let toks = &token_ids[ci];
                let l = toks.len().min(seq);
                ids[row * seq..row * seq + l].copy_from_slice(&toks[..l]);
                for m in &mut mask[row * seq..row * seq + l] {
                    *m = 1;
                }
            }

            let mut emb = vec![0f32; BATCH * DIM];
            let rc = unsafe {
                zift_cml_embed(
                    model.0,
                    ids.as_ptr(),
                    mask.as_ptr(),
                    BATCH as c_int,
                    seq as c_int,
                    emb.as_mut_ptr(),
                    DIM as c_int,
                )
            };
            if rc != 0 {
                return Err(anyhow!("zift_cml_embed failed (rc={rc}, seq={seq})"));
            }

            for (row, &ci) in batch_idx.iter().enumerate() {
                out[ci] = emb[row * DIM..row * DIM + DIM].to_vec();
            }
        }
    }

    Ok(out)
}
