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
  - **Layer 2 — Local ONNX Semantic Classifier (`~15 ms` on CPU):** Multilingual 384-dim embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, Apache 2.0) running strictly offline by default via `fastembed` + `onnxruntime` with SHA-256 disk index caching (explicit `--download-model` required for first-time download).
- **Safe Incremental Learning (Active Learning):**
  - **Hot updates (`:teach`):** Embeds only the single new example (`~15 ms`) and updates the in-memory index, centroid, and disk cache in sync with FIFO bounds (`200` examples per priority) without restarting.
  - **Anti-drift guardrails:** Semantic cosine deduplication (`>= 0.94`), bounded FIFO memory, atomic file writes, and strict separation between base examples (`config/semantic_examples.json`) and private learned memory (`config/learned_examples.json`, gitignored).
  - **Automatic uncertainty capture (`:review`):** Prompts with low confidence (`< 70%`) or low similarity (`< 0.38`) are queued in `.cache/review_queue.jsonl` for human validation (disable completely with `--private`).
- **Obsidian-Style Personal Memory Vault + Rolling Session Memory:**
  - Plain Markdown notes (`memory/` — gitignored for privacy, with templates in `memory.example/`) supporting YAML frontmatter, `[[wikilinks]]` 1-hop graph traversal, `##` heading chunking, `no_ai` opt-out tags, and recency-weighted hybrid search (SQLite FTS5 + shared local ONNX embeddings).
  - Strict per-tier token budgets (`450 / 800 / 1200` tokens), relevance threshold gating (`>= 0.42`), conflict detection before saving (`:remember`), and non-blocking background rolling summaries (`threading.Thread`).
  - **Security & Privacy Hardening:** isolated SQLite index per `--memory-dir` vault, path-traversal & symlink escape protection, loopback-only Ollama enforcement by default (`allow_remote_host: false`), untrusted vault notes delimited inside `<personal_memory>` outside `role: "system"`, `--private` ephemeral mode, and `.githooks/pre-commit` blocking `memory/`, `.cache/`, `config/learned_examples.json`, and `.env`.
- **Extensible by Design:** Clean `ContextAnalyzer`, `EmbeddingBackend`, `MemoryStore`, and `RouteProvider` abstractions ready for local LLMs (Ollama), local RAG, and future providers/APIs.

---

## Project Structure

```text
PAI/
├── .githooks/pre-commit              # Privacy hook blocking memory/, .cache/, learned_examples.json, .env
├── .github/workflows/ci.yml          # Automated CI matrix (Python 3.10–3.13)
├── benchmarks/
│   ├── cases.json                    # 20 general regression prompts
│   ├── adversarial_cases.json        # 12 adversarial / edge-case regression prompts
│   └── eval_suite.py                 # Reproducible offline regression runner (--base-only / --all)
├── config/
│   ├── rules.json                         # Thresholds, structural weights, rules & local tiers
│   ├── providers.json                     # 8 GB laptop Ollama profile (single_resident_model, loopback)
│   ├── providers.16gb-server.example.json # Template profile for 16 GB RAM Ubuntu Server deployment
│   ├── memory.json                        # Vault dir, token budgets, thresholds & rolling summary config
│   ├── semantic_examples.json             # Multilingual base reference examples
│   └── learned_examples.example.json      # Schema template for private learned memory
├── memory.example/                        # Tracked Markdown templates for Obsidian-style vault
├── src/local_ai_router/
│   ├── analyzers/                         # base, embeddings, heuristic, semantic, hybrid
│   ├── memory/                            # base, config, markdown, models, session, sqlite_store
│   ├── providers/                         # base, config, context (ContextAssembler), ollama
│   ├── cli.py                             # CLI + interactive console (REPL)
│   ├── config.py                          # Strict JSON configuration loader & validator
│   ├── exceptions.py                      # Domain exceptions
│   ├── learning.py                        # LearningStore & ReviewQueue (atomic persistence)
│   ├── models.py                          # Immutable dataclasses & Priority enum
│   └── router.py                          # AIRouter orchestrator (with follow-up routing context)
├── tests/                                 # 77 unit & integration tests (offline, mocked HTTP/embeddings)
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

> PAI operates **offline-strict by default**. On a fresh machine, run once with `--download-model` (or `PAI_ALLOW_MODEL_DOWNLOAD=1`) to download the compact multilingual ONNX model (`~220 MB`) into `.cache/models/`. Every run after that uses only local files with zero network calls.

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
.venv/bin/python main.py --private --provider ollama "Temporary question with no memory or queue logging"
.venv/bin/python main.py --download-model -v "First-time ONNX cache setup"
.venv/bin/python main.py --json "Your context here"
.venv/bin/python main.py --only-priority --no-auto-review "Hello"
.venv/bin/python main.py --mode heuristic -v "Your context here"
.venv/bin/python main.py --file prompt.txt -v
.venv/bin/python main.py --teach high "Your custom high-priority example"
.venv/bin/python main.py --review
.venv/bin/python main.py --stats
```

---

## Testing & Regression Suite

```bash
# Unit & integration test suite (77 tests, offline, zero ResourceWarnings)
.venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -v

# Reproducible base-only regression suite (ignores local learned_examples.json)
.venv/bin/python benchmarks/eval_suite.py --all --base-only

# Regression suite including local learned examples
.venv/bin/python benchmarks/eval_suite.py --all
```

> **Note:** The 32-case suite in `benchmarks/` is an internal regression/smoke suite verifying routing invariants and edge cases, not an independent generalization benchmark.

---

## External Model & Dependency Licenses

PAI's own source code is released under the [MIT License](LICENSE). Optional local models downloaded separately carry their own upstream licenses:

| Component / Model | Purpose | Upstream License | Notes |
|---|---|---|---|
| `fastembed` / `tokenizers` | Local ONNX embedding runtime | Apache 2.0 | `onnxruntime` is MIT; `numpy` is BSD-3-Clause |
| `paraphrase-multilingual-MiniLM-L12-v2` | Local 384d multilingual embeddings | Apache 2.0 | Cached locally in `.cache/models/` |
| `qwen2.5:1.5b` / `qwen2.5:7b` / `qwen2.5-coder:7b` | Local Ollama LLM options | Apache 2.0 | Permissive commercial & personal use |
| `qwen2.5:3b` / `qwen2.5-coder:3b` | Current default `LOW` / planned `MEDIUM` Ollama models | **Qwen Research License** | **Not Apache 2.0** — review upstream terms before commercial use; swap models in `config/providers.json` if strict Apache 2.0 is required |

---

## Roadmap

1. **A/B Evaluation & Holdout Benchmark:** measure single modern local model vs. multi-tier routing on real developer prompts (latency including model load, RAM, and quality).
2. **Global Context Budget & 8 GB RAM Policy:** unified `num_ctx` token assembler and single-active-model summarization before enabling `MEDIUM` / `HIGH` tiers.
3. **Local Server API (`feat/api-server`):** expose PAI over authenticated HTTP (e.g., for Ubuntu Server deployment and editor integrations).

---

## License

PAI source code is released under the [MIT License](LICENSE). See the table above for third-party model licenses.
