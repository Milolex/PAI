# PAI — Local AI Router (`v0.6.1`)

[![CI](https://github.com/Milolex/PAI/actions/workflows/ci.yml/badge.svg)](https://github.com/Milolex/PAI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

> Building a 100% local, private, open-source Personal Artificial Intelligence (PAI), designed to evolve and learn alongside its user.

This repository implements the **local routing, personal memory vault, and Ollama execution core of PAI (`v0.6.1`)**: a lightweight, offline-first AI router and assistant engine that classifies English or Spanish context into `LOW PRIORITY`, `MEDIUM PRIORITY`, or `HIGH PRIORITY` in **~12–20 ms on a standard home CPU**, retrieves relevant Obsidian-style Markdown notes via SQLite FTS5 + shared ONNX embeddings, enforces a unified `num_ctx` token budget via `ContextAssembler`, and executes local LLMs through native Ollama — with no PyTorch and no cloud APIs.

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
│   ├── defaults/                          # Packaged default JSON configs loaded via importlib.resources
│   ├── memory/                            # base, config, markdown, models, session, sqlite_store
│   ├── providers/                         # base, config, context (ContextAssembler), ollama
│   ├── cli.py                             # CLI + interactive console (REPL)
│   ├── config.py                          # Strict JSON configuration loader & validator
│   ├── exceptions.py                      # Domain exceptions
│   ├── learning.py                        # LearningStore & ReviewQueue (atomic persistence)
│   ├── models.py                          # Immutable dataclasses & Priority enum
│   ├── paths.py                           # Checkout vs. installed wheel resource & user-data paths
│   └── router.py                          # AIRouter orchestrator (with follow-up routing context)
├── tests/                                 # 83 unit & integration tests (offline, mocked HTTP/embeddings)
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
# Unit & integration test suite (83 tests, offline, zero ResourceWarnings)
.venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -v

# Reproducible base-only regression suite (ignores local learned_examples.json)
.venv/bin/python benchmarks/eval_suite.py --all --base-only

# Regression suite including local learned examples
.venv/bin/python benchmarks/eval_suite.py --all
```

> **Note:** The 32-case suite in `benchmarks/` is an internal regression/smoke suite verifying routing invariants and edge cases, not an independent generalization benchmark. Independent holdout evaluation (`81` bilingual developer prompts, `--base-only`) measured `68/81` (`84.0%`, `0% HIGH→LOW`) for both `semantic` and `hybrid` modes.

---

## Known Limitations & Pending Follow-Ups (`v0.6.0`)

- **Follow-up routing edge cases (observed on the 81-case holdout, kept separate from training):**
  1. **Self-contained short title / format variations:** Phrasings outside the current standalone patterns (e.g., *"Give this conversation a three-word title"* immediately after a technical turn) can still inherit prior context and elevate from `LOW` to `MEDIUM`.
  2. **Constraint-heavy follow-ups:** Short follow-ups that depend on complex multi-constraint history (e.g., requesting a migration rollback that preserves concurrent writes) can route to `MEDIUM` instead of `HIGH` until richer goal/constraint tracking is added.
- **RAG paraphrase & cross-language recall:** Hybrid search (`MiniLM + FTS5`) achieved `81.8%` Recall@3 with `0%` false positives on irrelevant prompts, but cross-language paraphrases scoring near `0.32–0.42` can be filtered by the `0.42` relevance gate.
- **`single_resident_model` policy scope:** This setting is a per-provider local summary-selection policy (reusing the provider instance's last loaded model or falling back to extractive summaries on `>= 7B` models); it does not monitor global Ollama memory residency across external processes or multiple PAI instances.
- **Live tier & server coverage:** `MEDIUM`, `HIGH` (`7B`), and `config/providers.16gb-server.example.json` are schema- and mock-validated, but have not yet been benchmarked live on target 16 GB server hardware.
- **Token estimation contract:** `estimate_tokens_conservative()` models prose, single-digit BPE tokenization (`1.0 tok/char`), mixed-case/low-vowel identifiers, UUIDs/hex, JSON, and Unicode (`token_counting_mode: "heuristic-conservative"`). It is a conservative heuristic upper bound rather than an exact per-model tokenizer count; inject a model-specific `token_counter` into `ContextAssembler` (`token_counting_mode: "exact-counter"`) when exact counting is required.

---

## External Model & Dependency Licenses

PAI's own original source code is released under the **[MIT License](LICENSE)**. External embedding models and local LLMs are **not bundled in this repository**: users download them separately (via FastEmbed or Ollama) and each model **retains its own upstream license**.

### Scope of the Qwen Research License (`3B` variants)

The `qwen2.5:3b` and `qwen2.5-coder:3b` variants are published under the **Qwen Research License Agreement**, **not** Apache 2.0:
- Under Section 1(i) of the Qwen Research License, *"Non-Commercial"* is defined strictly as **research and evaluation purposes only**.
- **Personal & commercial scope:** Personal experimentation, learning, benchmarking, and local evaluation align with research/evaluation use; however, **general-purpose everyday personal/productivity deployment or any commercial use outside research and evaluation is not granted under permissive Apache 2.0 terms** and requires reviewing the upstream license text and requesting a separate license from Alibaba Cloud.
- **Current default configuration notice:** The current default `LOW PRIORITY` model in `config/providers.json` (`qwen2.5:3b`) is an **evaluation baseline configuration subject to the Qwen Research License terms**. Selecting a permissive (e.g., Apache 2.0) model for general use—such as non-thinking 4B candidates like [`Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)—will be determined by empirical benchmarking in the next stage.

### Verified License Matrix (All Profiles & Fallback Variants)

| Component / Model | Where Used (`8 GB` & `16 GB` profiles) | Upstream License | Official Reference |
|---|---|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | Local 384d ONNX router & vault embeddings | Apache 2.0 | [Hugging Face](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) |
| `fastembed` / `tokenizers` / `onnxruntime` / `numpy` | Optional `[semantic]` CPU runtime | Apache 2.0 / MIT / BSD-3-Clause | [FastEmbed](https://github.com/qdrant/fastembed) |
| `qwen2.5:0.5b` (`Qwen2.5-0.5B-Instruct`) | `8 GB` `LOW` fallback | Apache 2.0 | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| `qwen2.5:1.5b` (`Qwen2.5-1.5B-Instruct`) | `8 GB` & `16 GB` `LOW` / `MEDIUM` fallback | Apache 2.0 | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| `qwen2.5:3b` (`Qwen2.5-3B-Instruct`) | Current default `LOW` & `MEDIUM`/`HIGH` fallback (both profiles) | **Qwen Research License** *(research & evaluation only)* | [Model Card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) · [License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) |
| `qwen2.5-coder:3b` (`Qwen2.5-Coder-3B-Instruct`) | Planned `MEDIUM` & `HIGH` fallback (both profiles) | **Qwen Research License** *(research & evaluation only)* | [Model Card](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) · [License](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE) |
| `qwen2.5:7b` (`Qwen2.5-7B-Instruct`) | `8 GB` & `16 GB` `HIGH` fallback | Apache 2.0 | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| `qwen2.5-coder:7b` (`Qwen2.5-Coder-7B-Instruct`) | Planned `HIGH` (both profiles) | Apache 2.0 | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) |

If your use case requires strictly permissive (Apache 2.0) weights immediately, override the model names in `config/providers.json` to Apache 2.0 variants (e.g., `qwen2.5:1.5b` or `qwen2.5-coder:7b` on 16 GB hardware) until a permissive 3B–4B non-thinking model is validated.

---

## Roadmap

1. **Permissive Model Benchmarking & Tier Activation (`MEDIUM`/`HIGH`):** benchmark Apache 2.0 non-thinking candidates (e.g., `Qwen3-4B-Instruct-2507`) and live `7B` performance on target 16 GB hardware, plus resolve pending follow-up and RAG paraphrase edge cases.
2. **Local Authenticated HTTP API (`feat/api-server`):** expose PAI over authenticated HTTP with per-`session_id` state for Ubuntu Server deployment and editor integrations.

---

## License

PAI's original source code is released under the [MIT License](LICENSE). Third-party models are downloaded separately and remain subject to their respective upstream licenses listed above.
