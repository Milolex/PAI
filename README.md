# PAI — Local AI Router

[![CI](https://github.com/Milolex/PAI/actions/workflows/ci.yml/badge.svg)](https://github.com/Milolex/PAI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

> Building a 100% local, private, open-source Personal Artificial Intelligence (PAI), designed to evolve and learn alongside its user.

This repository currently implements the **core local routing engine** of **PAI**: a lightweight, offline, open-source AI router that analyzes incoming English or Spanish context by complexity and urgency and classifies it into `LOW PRIORITY`, `MEDIUM PRIORITY`, or `HIGH PRIORITY` in **~15–30 ms on a standard home CPU** — with no GPU, no PyTorch, and no external cloud APIs.

---

## Key Features

- **Two-Layer Hybrid Architecture:**
  - **Layer 1 — Deterministic Heuristic Engine (`< 1 ms`):** Unicode NFKD normalization, non-trivial code detection, stack trace & structured error code (`ERR-`/`ORA-`) matching, multi-step quantitative/financial reasoning detection, and multi-constraint deductive reasoning detection.
  - **Layer 2 — Local ONNX Semantic Classifier (`~15 ms` on CPU):** Multilingual 384-dim embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, Apache 2.0) running 100% offline-first via `fastembed` + `onnxruntime` with SHA-256 disk index caching.
- **Safe Incremental Learning (Active Learning):**
  - **Hot updates (`:teach`):** Embeds only the single new example (`~15 ms`) and updates the in-memory index and class centroid immediately without restarting.
  - **Anti-drift guardrails:** Semantic cosine deduplication (`>= 0.94`), bounded FIFO memory (`200` examples per priority), atomic file writes, and strict separation between base examples (`config/semantic_examples.json`) and private learned memory (`config/learned_examples.json`, gitignored).
  - **Automatic uncertainty capture (`:review`):** Prompts with low confidence (`< 70%`) or low similarity (`< 0.38`) are automatically queued in `.cache/review_queue.jsonl` for fast human validation.
- **Obsidian-Style Personal Memory Vault + Rolling Session Memory:**
  - Plain Markdown notes (`memory/` — gitignored for privacy, with templates in `memory.example/`) supporting YAML frontmatter, `[[wikilinks]]` 1-hop graph traversal, `##` heading chunking, and recency-weighted hybrid search (SQLite FTS5 + shared local ONNX embeddings).
  - Strict per-tier token budgets (`450 / 800 / 1200` tokens), relevance threshold gating (`>= 0.42`), conflict detection before saving (`:remember`), and non-blocking background rolling summaries (`threading.Thread`).
  - Point `vault_dir` (`--memory-dir`) anywhere on disk—including directly to an existing Obsidian vault outside the repo—backed by a local `.githooks/pre-commit` privacy guardrail.
- **Extensible by Design:** Clean `ContextAnalyzer`, `EmbeddingBackend`, `MemoryStore`, and `RouteProvider` abstractions ready for local LLMs (Ollama), local RAG, and future providers.

---

## Project Structure

```text
PAI/
├── .github/workflows/ci.yml          # Automated CI matrix (Python 3.10–3.13)
├── benchmarks/
│   ├── cases.json                    # 20 general evaluation prompts
│   ├── adversarial_cases.json        # 12 adversarial / edge-case prompts
│   └── eval_suite.py                 # Reproducible offline benchmark runner
├── config/
│   ├── rules.json                    # Thresholds, structural weights, rules & local tiers
│   ├── semantic_examples.json        # Multilingual base reference examples
│   └── learned_examples.example.json # Schema template for private learned memory
├── src/local_ai_router/
│   ├── analyzers/                    # base, embeddings, heuristic, semantic, hybrid
│   ├── providers/                    # RouteProvider ABC + LocalDryRunProvider
│   ├── cli.py                        # CLI + interactive console (REPL)
│   ├── config.py                     # Strict JSON configuration loader & validator
│   ├── exceptions.py                 # Domain exceptions
│   ├── learning.py                   # LearningStore & ReviewQueue (atomic persistence)
│   ├── models.py                     # Immutable dataclasses & Priority enum
│   └── router.py                     # AIRouter orchestrator
├── tests/                            # 37 unit & integration tests
├── LICENSE
├── main.py
└── pyproject.toml
```

---

## Quick Start

```bash
git clone https://github.com/Milolex/PAI.git
cd PAI

python3 -m venv .venv
source .venv/bin/activate

# Full hybrid mode (Heuristics + local ONNX embeddings)
pip install -e ".[semantic]"

# Optional ultra-lightweight mode (zero external dependencies, heuristic-only)
pip install -e .
```

> On the first hybrid/semantic run, the compact multilingual ONNX model (`~220 MB`) is downloaded once into `.cache/models/`. Every run after that operates **100% offline**.

---

## Console Usage

### Interactive Mode (Recommended)
```bash
.venv/bin/python main.py -v
```

Interactive commands:
- `:remember <fact>` — save/update an Obsidian-compatible `.md` note with conflict detection (`[U] Update / [N] New / [C] Cancel`).
- `:memory [query]` — inspect vault stats or search relevant notes (`[[wikilinks]]` included).
- `:save-session` — preview and save a Markdown summary of the current conversation into `memory/sessions/`.
- `:sync-memory` — incrementally re-index `.md` files edited externally (e.g., in Obsidian or VS Code).
- `:teach low|medium|high [optional text]` — hot-learn the last analyzed prompt (or custom text; Spanish aliases `baja|media|alta` also work).
- `:review` — review uncertain prompts captured by Active Learning (`1=LOW`, `2=MEDIUM`, `3=HIGH`, `d=Dismiss`, `s=Skip`).
- `:stats` — show learned memory, vault, and review queue stats.
- `:models` — inspect local Ollama server status, installed models, and tier mapping.
- `:reset` — clear sliding conversation memory and rolling summary for a fresh topic.
- `:multi` — multiline input mode (type `END` on a new line to submit).
- `:verbose` / `:json` / `:config` / `:help` / `:quit`.

### Local LLM Responses via Native Ollama (Tier `LOW PRIORITY`)
```bash
# 1. Install Ollama natively on macOS (https://ollama.com/download) and pull the LOW tier model
ollama pull qwen2.5:3b

# 2. Verify Ollama connection and tier mapping
.venv/bin/python main.py --provider ollama --models

# 3. Start interactive mode with conversation memory and live streaming
.venv/bin/python main.py --provider ollama -v
```

### Direct CLI Commands
```bash
.venv/bin/python main.py -v "Your context here"
.venv/bin/python main.py --provider ollama -v "What does HTTP 404 mean?"
.venv/bin/python main.py --json "Your context here"
.venv/bin/python main.py --only-priority --no-auto-review "Hello"
.venv/bin/python main.py --mode heuristic -v "Your context here"
.venv/bin/python main.py --file prompt.txt -v
.venv/bin/python main.py --teach high "Your custom high-priority example"
.venv/bin/python main.py --review
.venv/bin/python main.py --stats
```

---

## Testing & Benchmarks

```bash
# Unit & integration test suite (37 tests, no model downloads required)
.venv/bin/python -m unittest discover -s tests -v

# General offline benchmark (20 cases)
.venv/bin/python benchmarks/eval_suite.py

# Adversarial edge-case benchmark (12 cases)
.venv/bin/python benchmarks/eval_suite.py --adversarial

# Complete benchmark (32 cases)
.venv/bin/python benchmarks/eval_suite.py --all
```

---

## Roadmap

1. **Local LLM Provider (`OllamaProvider`):** connect local models sized for home hardware (e.g., 8 GB RAM Macs) mapped by priority tier (`LOW PRIORITY` → lightweight fast model, `MEDIUM PRIORITY` → balanced model, `HIGH PRIORITY` → higher-reasoning model).
2. **Local RAG:** index personal documents (PDF/Markdown/notes) reusing the existing local ONNX embedding engine.
3. **Local Tools & HTTP Service:** expose the router and local assistant over `localhost` with structured local observability.

---

## License

Released under the [MIT License](LICENSE).
