# Stitch

### Enterprise Document Intelligence & Knowledge Retrieval Platform

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://stitch-rag-m957y2ihszcpccmp48j78y.streamlit.app/)
[![CI](https://github.com/KoppisettiGnanaVishnu/Stitch-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/KoppisettiGnanaVishnu/Stitch-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> *Connecting the threads of knowledge.*

**Category:** Retrieval-Augmented Generation (RAG)

Stitch is a Retrieval-Augmented Generation (RAG) system that answers questions **strictly from your own documents** — PDFs, Word files and plain text — with source citations and per-answer confidence scoring. Embeddings run locally; generation is hosted through the Gemini API (with Ollama available for fully offline use), so end users need no installs and no GPU.

**What makes it different:** most RAG demos only show an answer. Stitch also tells you *how much to trust it* — every answer comes with a confidence, groundedness and completeness score, plus automatic flags for unsupported claims, missing citations, contradictions and dropped caveats.

**Try it live → [stitch-rag.streamlit.app](https://stitch-rag-m957y2ihszcpccmp48j78y.streamlit.app/)**

---

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Tests](#tests)
- [Configuration](#configuration)
- [Deployment](#deployment-with-the-gemini-api-no-ollama-for-users)
- [Docker](#deployment-docker)
- [API mode](#api-mode-fastapi)
- [Benchmarks](#benchmarks)
- [Roadmap](#roadmap)
- [License](#license)

## Features

- 📄 **Multi-document workspace** — upload any mix of PDF / DOCX / TXT and query them together
- 🔎 **Two retrieval strategies** — plain similarity search and Maximal Marginal Relevance (MMR) for diverse results
- 🧲 **Hybrid + reranked retrieval** — BM25 keyword matching fused with dense vectors, then a cross-encoder reranker; neighbouring passages are pulled in for context
- 🛑 **Refusal gate** — questions with no relevant passages are refused instead of answered from noise; a false "unavailable" is flagged when the context does contain the answer
- 🧩 **Multi-part answers** — "A vs B" and multi-year questions retrieve an anchor query per part and the evaluator checks that every part is covered
- 📊 **Table-aware chunking** — DOCX tables are extracted and table rows stay with their header, so column comparisons survive chunking
- 📚 **Citations by default** — answers cite source filename and page number
- 🚦 **Answer quality panel** — confidence, groundedness and completeness scores with issue detection (self-contradiction, missing figures, dropped caveats, hallucination and citation checks)
- 🔒 **Local-first** — Ollama for local generation, `bge-small-en-v1.5` for embeddings; pluggable Gemini API for hosted deployments
- ⚙️ **Configurable** — chunk size, overlap, top-k, models and more via a single config class

## Architecture

```
                      ┌──────────────────────────────┐
                      │   Streamlit app (app/main.py) │
                      │   upload · chat · quality UI  │
                      └──────────────┬───────────────┘
                                     │
                      ┌──────────────▼───────────────┐
                      │      RAGPipeline (src/rag)   │
                      └──────────────────────────────┘

  1. document_loader  → PDF/DOCX/TXT (incl. DOCX tables) → {text, source, page}
  2. chunker          → structure-aware chunks: tables/lists kept intact, header repeated when split
  3. embeddings       → BAAI/bge-small-en-v1.5 (falls back to MiniLM)
  4. retriever        → hybrid BM25 + dense (RRF), top-k or MMR; anchor queries for multi-part questions
  5. reranker         → cross-encoder; weak matches are refused
  6. generator        → Ollama (local) or Gemini (hosted), shared grounded prompt
  7. evaluator        → confidence · groundedness · issues
```

## Project structure

```
app/            Streamlit chat interface
src/rag/        Core pipeline (loader, chunker, embeddings, retriever, generator, evaluator, config)
evaluation/     Retrieval comparison (normal vs MMR) and confidence benchmarks
tests/          pytest suite (evaluator unit tests + pipeline integration tests)
notebook/       Exploration and prototyping scripts
data/           Sample documents
```

## Setup

Requirements: Python 3.11+, uv, and either Ollama or Google Gemini API.

```bash
# 1. Install dependencies (uv)
uv sync

# ...or with pip
pip install -r requirements.txt

# 2. Choose your backend:
#   - Local (default): Ollama pull llama3.2:3b
#   - Hosted: set STITCH_LLM_PROVIDER=gemini in .streamlit/secrets.toml
```

If using Gemini, ensure `.streamlit/secrets.toml` contains `GEMINI_API_KEY`, `STITCH_LLM_PROVIDER = "gemini"`, `STITCH_GEMINI_MODEL = "gemini-3.5-flash-lite"`.

## Usage

### Web app

```bash
streamlit run app/main.py
```

1. Upload documents in the sidebar → **PROCESS DOCUMENTS**
2. Ask questions in the chat; expand **VIEW SOURCES** to see the passages behind each answer
3. Check the **ANSWER QUALITY** panel (🟢 confident / 🟡 partial / 🔴 unconfident) and detected issues
4. Switch retrieval strategy in the sidebar: *normal* vs *diverse (MMR)*

### Deploy your own copy

The public demo runs on [Streamlit Community Cloud](https://share.streamlit.io/). To deploy your own:

1. Push this repository to GitHub.
2. Create a new app on [share.streamlit.io](https://share.streamlit.io/), selecting branch `main` and main file `app/main.py`.
3. In **Settings → Secrets**, paste:

   ```toml
   GEMINI_API_KEY = "AIza..."
   STITCH_LLM_PROVIDER = "gemini"
   STITCH_GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

4. Deploy and share the generated `https://<app>.streamlit.app` URL.

> The app must be set to **public** in Streamlit Cloud (Settings → Sharing)
> for anonymous visitors to open it.

Alternative hosts: Docker on a VPS, or Oracle Cloud Always Free ARM for a fully self-hosted, private deployment.

### Quick local tunnel (optional)

For a temporary share from your own machine:

```bash
streamlit run app/main.py --server.port 8501 &
ngrok http 8501
```

The `https://...ngrok-free.dev` URL works only while your machine and the tunnel stay running.

### Python API

```python
import sys; sys.path.insert(0, "src")

from rag.pipeline import RAGPipeline
from rag.config import RAGConfig

pipeline = RAGPipeline(
    ["data/sample.txt"],
    source_name=["sample.txt"],
    config=RAGConfig(top_k=3, chunk_size=200, chunk_overlap=40),
)

# Simple answer
print(pipeline.ask("What are the library timings?"))

# Answer with sources and quality evaluation
result = pipeline.ask_detailed("What are the library timings?")
print(result["answer"])
print(result["evaluation"])   # confidence, groundedness, verdict, issues
```

## Tests

```bash
pytest tests/ -q
```

Note: the pipeline integration tests (`test_rag_pipeline.py`) use `data/psy-ca1.pdf` and require a running Ollama model (or a configured provider). The evaluator, safety, and provider tests run instantly with no external services.

## Configuration

All defaults live in `src/rag/config.py` (`RAGConfig`):

| Setting | Default | Purpose |
|---|---|---|
| `chunk_size` / `chunk_overlap` | 1000 / 200 | Structure-aware chunking (tables/lists kept intact) |
| `top_k` | 6 | Passages retrieved per query |
| `compound_top_k` | 10 | Wider context for multi-part questions |
| `multi_query_enabled` / `max_subqueries` | true / 4 | Anchor queries per year/item in multi-part questions |
| `candidate_k`, `lambda_param` | 20, 0.7 | MMR candidate pool and relevance/diversity balance |
| `hybrid_enabled` / `rerank_enabled` | true / true | BM25 + dense fusion and cross-encoder reranking |
| `neighbor_expansion` | 1 | Neighbouring chunks added around each hit |
| `min_relevance` / `min_dense_score` | 0.01 / 0.52 | Refuse when both signals are weak |
| `llm_provider` | `ollama` | Answer backend: `ollama` (local) or `gemini` (hosted) |
| `generator_model` | `llama3.2:3b` / `gemini-3.5-flash-lite` | Model used for answers (per provider) |
| `embedding_model` | `BAAI/bge-small-en-v1.5` | sentence-transformers model (MiniLM fallback) |
| `temperature` | 0.1 | Low = strictly grounded answers |

## Roadmap

- [x] Hybrid BM25 + dense retrieval with cross-encoder reranking
- [x] Relevance gate + document-scoped conversation (no cross-document leakage)
- [x] Evaluator wired into the UI with per-answer quality scores
- [x] Central config (`RAGConfig`) for all pipeline settings
- [x] Streaming answers and conversation memory
- [x] Embedding persistence (no re-indexing per session)
- [x] NumPy-vectorized similarity search
- [x] Structured logging, request metrics, basic auth + rate limiting (API)
- [x] File-size validation + published evaluation benchmark (see Benchmarks)
- [ ] Repeatable evaluation benchmark with published metrics
- [x] Docker Compose setup (app + Ollama sidecar, persistent volumes)
- [x] FastAPI service mode (platform API: /index, /ask, /health)

## Deployment with the Gemini API (no Ollama for users)

For a public deployment, end users should not install anything. Keep
retrieval on the server and use a hosted LLM for generation:

```
Browser → Streamlit server → local retrieval (bge + BM25 + reranker)
                           → Gemini API → grounded answer
```

Only the retrieved passages are sent to Gemini. Users just open the URL.

### 1. Get a Gemini API key

1. Open [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Sign in with a Google account.
3. Click **Create API key** and copy the value (starts with `AIza...`).
4. Check the free-tier limits on the [pricing page](https://ai.google.dev/pricing).

### 2. Provide the key (server-side only)

Never commit the key or expose it to the browser. Pick one method:

**Local / self-hosted** — create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "AIza..."
STITCH_LLM_PROVIDER = "gemini"
STITCH_GEMINI_MODEL = "gemini-3.5-flash-lite"
```

A template lives at `.streamlit/secrets.toml.example`; the real file is
git-ignored. Alternatively use environment variables:

```bash
export GEMINI_API_KEY="AIza..."
export STITCH_LLM_PROVIDER=gemini
export STITCH_GEMINI_MODEL=gemini-3.5-flash-lite
```

**Streamlit Community Cloud** — in the app dashboard open
**Settings → Secrets** and paste the same TOML. The app copies those
values into the environment before initializing the pipeline.

**FastAPI mode** — export the same variables (or use your host's
secret manager) before running `uvicorn rag.api:app`.

### 3. Run

```bash
# Local development (Ollama, fully private)
STITCH_LLM_PROVIDER=ollama streamlit run app/main.py

# Hosted generation (Gemini API — no Ollama needed)
STITCH_LLM_PROVIDER=gemini streamlit run app/main.py
```

### Notes

- `STITCH_GENERATOR_MODEL` overrides the model for whichever provider is active.
- The free tier has rate limits; add per-session limits for public traffic.
- On the free tier, prompts may be used by Google under their terms. For
  confidential documents, use a paid tier or keep `STITCH_LLM_PROVIDER=ollama`.
- Embeddings and reranking stay local, so no document vectors leave the server.

## Deployment (Docker)

Run Stitch + Ollama with one command. The index and chat history are
persisted in a named volume.

```bash
# Start everything (first run pulls llama3.2:3b — takes a few minutes)
docker compose up -d

# Open the app
open http://localhost:8501

# Stop
docker compose down
```

Override the model or port:

```bash
STITCH_GENERATOR_MODEL=mistral:7b STITCH_PORT=9090 docker compose up -d
```

To use the hosted Gemini backend in Docker, pass the environment
variables to the `stitch` service (the bundled Ollama sidecar then
simply goes unused):

```bash
export GEMINI_API_KEY="AIza..."
export STITCH_LLM_PROVIDER=gemini
export STITCH_GEMINI_MODEL=gemini-3.5-flash-lite
docker compose up -d
```

## API mode (FastAPI)

Stitch also ships as a REST service:

```bash
uvicorn rag.api:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health` — liveness check
- `POST /index` — multipart upload of PDF/DOCX/TXT files → returns `index_id`
- `POST /ask` — `{index_id, question, strategy, history}` → answer + sources + evaluation
- `DELETE /index/{index_id}` — drop a cached index

Interactive docs at `http://localhost:8000/docs`.

## Benchmarks

Measured on `data/sample.txt` (5 answerable + 2 unanswerable questions),
`gemini-3.5-flash-lite` via Gemini API, CPU (Apple Silicon):

| Metric | Result |
|---|---|
| Retrieval hit@k (k=3) | 5/5 (100%) |
| Answer keyword coverage | 5/5 (100%) |
| Refusal accuracy (unanswerable) | 2/2 (100%) |
| Citation rate | 5/7 (71%) |
| Avg. answer latency | ~3.6 s |

Reproduce: `python scripts/benchmark.py` (requires Gemini API or Ollama).

## License

MIT
