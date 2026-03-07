<div align="center">
  <img src="https://raw.githubusercontent.com/brunobasto/zift/main/logo.svg" alt="zift logo" width="120" />

  # zift
  **Fast, Semantic, Hybrid Code Search.**

  [![Rust](https://img.shields.io/badge/Language-Rust-orange.svg?style=flat-square&logo=rust)](https://www.rust-lang.org/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](https://opensource.org/licenses/MIT)
  [![GPU Accelerated](https://img.shields.io/badge/Compute-Metal%20%2F%20GPU-blueviolet?style=flat-square&logo=apple)](https://github.com/ggerganov/llama.cpp)
  [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](http://makeapullrequest.com)

  <p align="center">
    <a href="#-key-features">Features</a> •
    <a href="#-quick-start">Quick Start</a> •
    <a href="#-how-it-works">Architecture</a> •
    <a href="#-license">License</a>
  </p>
</div>

---

### Why zift?
Modern codebases are massive. Grep is fast but dumb. Semantic search is smart but often slow or cloud-dependent. **zift** bridges the gap. It sifts through your code with the precision of a surgeon and the speed of a GPU, all while staying 100% local.

> [!TIP]
> **zift** works best on Apple Silicon (M1/M2/M3) using Metal, but supports any hardware via llama-cpp.

---

## ✨ Key Features

| | Feature | Description |
| :---: | :--- | :--- |
| 🧬 | **Hybrid RRF Fusion** | Combines **BM25 (Lexical)** and **Cosine Similarity (Semantic)** for results that match both keywords and intent. |
| 🔍 | **Exact Match** | Skip the AI and find the exact string. Near-instant search for specific function names or constants. |
| 🧪 | **Regex Support** | Powerful pattern matching across your entire codebase. Perfect for finding complex code structures. |
| 🏎️ | **GPU Acceleration** | Built-in support for `llama-cpp-2`. Offload embedding generation to your GPU for near-instant indexing. |
| 🌳 | **AST-Aware Chunking** | Uses Tree-sitter to understand code structure. It chunks functions and classes as logical units, not just lines. |
| 🛡️ | **Local & Private** | Zero data leaves your machine. No API keys, no subscriptions, no telemetry. Just your code. |
| 📂 | **Zero-Config** | Point it at a directory and go. Automatic language detection and `.gitignore` respect. |

---

## 📸 Demo

![zift demo placeholder](https://raw.githubusercontent.com/brunobasto/zift/main/demo.gif)
*A preview of zift searching through a large Rust workspace.*

---

## 🚀 Quick Start

### 📦 Installation

**One-Liner (Recommended)**
Install **zift** instantly on macOS or Linux:

```bash
curl -sSL https://raw.githubusercontent.com/brunobasto/zift/main/scripts/install.sh | sh
```

**Platform Support**
- **macOS**: Apple Silicon (Metal-optimized) & Intel.
- **Linux**: x86_64 & ARM64.

> [!NOTE]
> **Developers:** You can also install manually via `cargo install --path .` from the root of this repository.

### 2. Search Immediately

You can search right away. On first run, **zift** will:

- detect the nearest Git root
- register that project automatically
- build the index if it does not exist yet
- download the default embedding model on demand

```bash
zift "how to handle auth"
```

If you want to pre-index a project explicitly, you can still do that:

```bash
zift add . --sync
```

### 3. Search Modes

**zift** supports three primary search modes to balance between "meaning" and "precision".

```bash
# 1. Semantic Search (Default)
# Uses Hybrid RRF to find code by intent or natural language
zift "how to handle auth"

# 2. Exact Match (--exact)
# Near-instant literal string search (skips embeddings)
zift --exact "fn main()"

# 3. Regex Support (--regex)
# Powerful pattern matching for complex code structures
zift --regex "pub (async )?fn"
```

> [!TIP]
> **Performance:** Exact and Regex searches are near-instant as they skip the embedding generation phase and search the index directly.

---

## 🧠 How it Works

**zift** doesn't just index text; it indexes *meaning*.

1.  **Parsing**: We use **Tree-sitter** to build an Abstract Syntax Tree (AST) of your source files.
2.  **Sifting**: Code is "sifted" into logical chunks (e.g., a whole function) to preserve semantic context.
3.  **Embedding**: Chunks are converted into high-dimensional vectors using local models (like `nomic-embed-text`) via **llama-cpp**.
4.  **Hybrid Retrieval**:
    *   **Lexical Path**: SQLite FTS5 handles keyword matches.
    *   **Semantic Path**: Vector similarity identifies conceptually related code.
    *   **Fusion**: **Reciprocal Rank Fusion (RRF)** merges both lists into a single, highly accurate ranking.

---

## 🛠 Tech Stack

*   **Language**: [Rust](https://www.rust-lang.org/) for memory safety and speed.
*   **Engine**: [llama-cpp-2](https://github.com/ali-shayesteh/llama-cpp-2) for cross-platform GPU inference.
*   **Persistence**: [SQLite](https://www.sqlite.org/) with [FTS5](https://www.sqlite.org/fts5.html) for lightning-fast metadata/lexical search.
*   **Parsing**: [Tree-sitter](https://tree-sitter.github.io/tree-sitter/) for robust multi-language support.

---

## 🤝 Contributing

Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## ⚖️ License

Distributed under the MIT License. See `LICENSE` for more information.

<div align="center">
  <sub>Built with 🦀 and ⚡️ by the zift team.</sub>
</div>
