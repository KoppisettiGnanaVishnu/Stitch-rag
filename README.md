<div align="center">

# Stitch

**Enterprise document intelligence & knowledge retrieval.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://stitch-rag-m957y2ihszcpccmp48j78y.streamlit.app/)
[![CI](https://github.com/KoppisettiGnanaVishnu/Stitch-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/KoppisettiGnanaVishnu/Stitch-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Live Demo](https://stitch-rag-m957y2ihszcpccmp48j78y.streamlit.app/) ·
[Quick Start](#quick-start) ·
[Architecture](#architecture) ·
[API](#api-mode) ·
[Deployment](#deployment)

</div>

---

Stitch is a Retrieval-Augmented Generation (RAG) system that answers questions
**strictly from your own documents** — PDFs, Word files and plain text — with
source citations and per-answer confidence scoring. Retrieval runs locally;
generation is hosted through the Gemini API (with Ollama available for fully
offline use), so end users need no installs and no GPU.

Most RAG demos only show an answer. Stitch also tells you **how much to trust
it** — every answer comes with confidence, groundedness and completeness
scores, plus automatic flags for unsupported claims, missing citations,
self-contradictions and dropped caveats.

<p align="center">
  <img src="docs/stitch-home.jpeg" alt="Stitch web interface" width="900">
</p>

## Table of Contents

- [Why Stitch](#why-stitch)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [Deployment](#deployment)
- [Testing](#testing)
- [Benchmarks](#benchmarks)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Why Stitch

Document assistants are easy to demo and hard to trust. Stitch is built around
the questions teams actually ask before relying on an answer:

- **Is the answer grounded?** Every sentence is checked against retrieved passages.
- **Is it complete?** Multi-part and comparison questions are decomposed, and
  missing parts are flagged.
- **Is it current and exact?** Names, figures, years and caveats are preserved —
  not rounded or paraphrased.
- **Is it safe to say “I don’t know”?** A relevance gate refuses questions the
  documents cannot answer instead of inventing one.

## Features

- **Multi-document workspace** — upload any mix of PDF, DOCX and TXT files and query them together.
- **Hybrid retrieval** — BM25 keyword matching fused with dense vectors (RRF), followed by a cross-encoder reranker.
- **Two strategies** — standard similarity search or Maximal Marginal Relevance (MMR) for diverse results.
- **Structure-aware chunking** — tables and lists stay intact; table headers are repeated when a table is split.
- **DOCX table extraction** — tables are read in document order instead of being skipped.
- **Multi-part answers** — “A vs B” and multi-year questions retrieve an anchor query per part and verify coverage.
- **Relevance gate** — refuses when both dense and cross-encoder signals are weak.
- **Answer quality panel** — confidence, groundedness and completeness with an issue list.
- **Detailed evaluator** — detects false “unavailable” answers, contradictions, missing comparison sides, vague quantities, dropped caveats and uncited claims.
- **Streaming UI** — answers render token-by-token with expandable sources.
- **Pluggable LLM backend** — local Ollama or hosted Gemini behind one interface.
- **Two interfaces** — Streamlit web app and FastAPI REST service.

## Architecture

```mermaid
flowchart TD
    A[Upload PDF / DOCX / TXT] --> B[Document loader]
    B --> C[Structure-aware chunker]
    C --> D[Embeddings<br/>bge-small-en-v1.5]
    C --> E[BM25 index]
    D --> F[Hybrid retriever<br/>dense + BM25 · RRF]
    E --> F
    F --> G[Cross-encoder reranker]
    G --> H{Relevance gate}
    H -- weak --> I[Refusal]
    H -- strong --> J[Context builder]
    J --> K[Generator<br/>Gemini or Ollama]
    K --> L[Grounded answer]
    L --> M[Answer evaluator<br/>confidence · groundedness · issues]
```

```
app/            Streamlit chat interface
src/rag/        Core pipeline
  document_loader.py   PDF / DOCX / TXT + DOCX tables
  chunker.py           structure-aware, table/list preserving
  embeddings.py        bge-small-en-v1.5 (MiniLM fallback)
  retriever.py         hybrid BM25 + dense, RRF, MMR
  reranker.py          cross-encoder (lazy-loaded, optional)
  providers.py         Ollama + Gemini adapters
  generator.py         grounded prompt, streaming, query rewriting
  evaluator.py         confidence, groundedness, issue detection
  pipeline.py          end-to-end orchestration
  api.py               FastAPI service
benchmarks/     QA benchmark data
scripts/        Benchmark runner
tests/          pytest suite
data/           Sample documents and runtime index
docs/           README assets
```

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Orchestration | Python 3.11 |
| Embeddings | `BAAI/bge-small-en-v1.5` (MiniLM fallback) |
| Retrieval | NumPy dense search + BM25 (`rank-bm25`), RRF fusion, MMR |
| Reranking | `sentence-transformers` cross-encoder |
| Generation | Google Gemini API, or Ollama locally |
| Parsing | `pypdf`, `python-docx` |
| API | FastAPI + Uvicorn |
| Testing | pytest |
| Packaging | `uv`, `pyproject.toml` |

## Quick Start

### Prerequisites

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- Either a [Gemini API key](https://aistudio.google.com/app/apikey) or a local
  [Ollama](https://ollama.com/) installation

### Install and run

```bash
git clone https://github.com/KoppisettiGnanaVishnu/Stitch-rag.git
cd Stitch-rag

uv sync
# or: pip install -r requirements.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Edit `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "AIza..."
STITCH_LLM_PROVIDER = "gemini"
STITCH_GEMINI_MODEL = "gemini-3.5-flash-lite"
```

Then start the app:

```bash
streamlit run app/main.py
```

Open <http://localhost:8501>.

<details>
<summary><strong>Prefer fully local generation with Ollama?</strong></summary>

```bash
ollama pull llama3.2:3b
STITCH_LLM_PROVIDER=ollama streamlit run app/main.py
```

No API key or network access is required in this mode.
</details>

### First run

1. Upload one or more documents in the sidebar.
2. Click **PROCESS DOCUMENTS**.
3. Ask a question in the chat.
4. Expand **VIEW SOURCES** to inspect the passages behind the answer.
5. Check the **ANSWER QUALITY** panel for confidence and detected issues.

## Configuration

All defaults live in `src/rag/config.py` (`RAGConfig`) and can be overridden
through environment variables.

| Setting | Default | Purpose |
|---|---|---|
| `chunk_size` / `chunk_overlap` | `1000` / `200` | Structure-aware chunking |
| `top_k` | `6` | Passages retrieved per query |
| `compound_top_k` | `10` | Wider context for multi-part questions |
| `multi_query_enabled` / `max_subqueries` | `true` / `4` | Anchor queries per year/item |
| `candidate_k` / `lambda_param` | `20` / `0.7` | MMR pool and diversity balance |
| `hybrid_enabled` / `rerank_enabled` | `true` / `true` | BM25+dense fusion and reranking |
| `neighbor_expansion` | `1` | Neighbouring chunks around each hit |
| `min_relevance` / `min_dense_score` | `0.01` / `0.52` | Relevance gate thresholds |
| `llm_provider` | `ollama` | `ollama` or `gemini` |
| `generator_model` | provider default | Overrides the active model |
| `embedding_model` | `BAAI/bge-small-en-v1.5` | sentence-transformers model |
| `temperature` | `0.1` | Lower = more grounded answers |

Common environment variables:

```bash
STITCH_LLM_PROVIDER=gemini
STITCH_GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=...
STITCH_INDEX_DIR=data/.index
STITCH_RERANK=true
STITCH_HYBRID=true
```

## Usage

### Web app

```bash
streamlit run app/main.py
```

### Python API

```python
import sys

sys.path.insert(0, "src")

from rag.config import RAGConfig
from rag.pipeline import RAGPipeline

pipeline = RAGPipeline(
    ["data/sample.txt"],
    source_name=["sample.txt"],
    config=RAGConfig(top_k=3, chunk_size=200, chunk_overlap=40),
)

# Plain answer
print(pipeline.ask("What are the library timings?"))

# Answer + sources + evaluation
result = pipeline.ask_detailed("What are the library timings?")
print(result["answer"])
print(result["evaluation"])  # confidence, groundedness, verdict, issues
```

### API mode

```bash
uvicorn rag.api:app --host 0.0.0.0 --port 8000
```

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/index` | Upload PDF/DOCX/TXT files → `index_id` |
| `POST` | `/ask` | `{index_id, question, strategy, history}` → answer, sources, evaluation |
| `DELETE` | `/index/{index_id}` | Drop a cached index |

Interactive docs: <http://localhost:8000/docs>.

## Deployment

### Streamlit Community Cloud (recommended)

1. Fork or push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create a new app.
3. Select branch `main` and main file `app/main.py`.
4. Open **Settings → Secrets** and paste:

   ```toml
   GEMINI_API_KEY = "AIza..."
   STITCH_LLM_PROVIDER = "gemini"
   STITCH_GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

5. Set the app to **public** under **Settings → Sharing**.
6. Deploy and share the generated `https://<app>.streamlit.app` URL.

> Community Cloud provides roughly 1 GB of RAM. If the cross-encoder and
> embedding models are too heavy, set `STITCH_RERANK=false` or deploy to a
> larger host.

### Docker

```bash
docker compose up -d
open http://localhost:8501
```

The bundle starts Stitch with an Ollama sidecar and persists the index and chat
history in a named volume. To use Gemini instead:

```bash
export GEMINI_API_KEY="AIza..."
export STITCH_LLM_PROVIDER=gemini
export STITCH_GEMINI_MODEL=gemini-3.5-flash-lite
docker compose up -d
```

### Self-hosted

For a fully private deployment, run Stitch on a VM (for example Oracle Cloud
Always Free ARM), keep Ollama local, and place Streamlit behind a reverse proxy
with TLS.

### Security notes

- API keys are read server-side from `.streamlit/secrets.toml` or environment
  variables. The real file is git-ignored and excluded from Docker builds.
- Never commit keys. Use the provided `.streamlit/secrets.toml.example` as a
  template.
- On Gemini’s free tier, prompts may be used by Google under their terms. For
  confidential documents, use a paid tier or `STITCH_LLM_PROVIDER=ollama`.

## Testing

```bash
pytest tests/ -q
```

Expected: **59 passed**.

| Suite | Covers |
|---|---|
| `test_evaluator.py` | Confidence, groundedness, issue detection |
| `test_answer_quality.py` | Table chunking, DOCX tables, multi-part anchors, refusals, caveats |
| `test_safety.py` | Prompt isolation and relevance gate |
| `test_providers.py` | Ollama/Gemini adapters and query rewriting |
| `test_rag_pipeline.py` | End-to-end pipeline (requires Ollama or a configured provider) |

## Benchmarks

Measured on `data/sample.txt` (5 answerable + 2 unanswerable questions),
`gemini-3.5-flash-lite`, CPU (Apple Silicon):

| Metric | Result |
|---|---|
| Retrieval hit@k (k=3) | 5/5 (100%) |
| Answer keyword coverage | 5/5 (100%) |
| Refusal accuracy (unanswerable) | 2/2 (100%) |
| Citation rate | 5/7 (71%) |
| Average answer latency | ~3.6 s |

Reproduce with `python scripts/benchmark.py` (Gemini API or Ollama required).

## Project Structure

```
.
├── app/                  Streamlit application
├── src/rag/              Core RAG package
├── benchmarks/           QA benchmark data
├── scripts/              Benchmark runner
├── tests/                pytest suite
├── data/                 Sample documents and runtime index
├── docs/                 README assets
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── LICENSE
```

## Roadmap

- [x] Hybrid BM25 + dense retrieval with cross-encoder reranking
- [x] Relevance gate and document-scoped conversation
- [x] Evaluator wired into the UI with per-answer quality scores
- [x] Central configuration (`RAGConfig`)
- [x] Streaming answers and conversation memory
- [x] Embedding persistence (no re-indexing per session)
- [x] NumPy-vectorized similarity search
- [x] Structured logging, request metrics, auth and rate limiting (API)
- [x] File-size validation and published benchmark
- [x] Docker Compose setup
- [x] FastAPI service mode
- [x] Pluggable Ollama + Gemini providers
- [ ] Repeatable evaluation benchmark with published precision@k
- [ ] Chunk inspector in the UI
- [ ] Summarize / key-points mode

## Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a branch: `git checkout -b feature/my-change`.
3. Install dependencies and run the tests.
4. Open a pull request with a clear description and reproduction steps.

Please keep changes focused and add tests for behavior changes.

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

- [Streamlit](https://streamlit.io/) for the UI framework
- [sentence-transformers](https://www.sbert.net/) for embeddings and reranking
- [rank-bm25](https://github.com/dorianbrown/rank_bm25) for sparse retrieval
- [Google Gemini](https://ai.google.dev/) and [Ollama](https://ollama.com/) for generation
