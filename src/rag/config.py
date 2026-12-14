
import os
from dataclasses import dataclass
from pathlib import Path


def _load_local_secrets():
    """
    Streamlit puts secrets into st.secrets; outside the
    Streamlit runtime (API mode, scripts, tests) they are
    invisible. Read .streamlit/secrets.toml into the
    environment so every entry point sees the same values.
    Real environment variables always win.
    """

    root = Path(__file__).resolve().parents[2]
    path = root / ".streamlit" / "secrets.toml"

    if not path.exists():
        return

    try:

        import tomllib

        data = tomllib.loads(path.read_text(encoding="utf-8"))

    except Exception:

        return

    for key, value in data.items():

        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


_load_local_secrets()


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


@dataclass
class RAGConfig:
    """
    Central configuration for the RAG pipeline.

    Every value has a sensible default, so the pipeline
    works out of the box. Override anything by passing
    a config instance to RAGPipeline.

    Values can also be set via environment variables
    (STITCH_*) which take precedence over defaults —
    this is how the Docker image picks up the Ollama
    sidecar URL without code changes.
    """

    # Chunking — larger chunks give the model enough
    # surrounding text to answer "how many / list all"
    # style questions instead of isolated fragments.

    chunk_size: int = int(os.environ.get("STITCH_CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.environ.get("STITCH_CHUNK_OVERLAP", "200"))

    # Retrieval

    top_k: int = int(os.environ.get("STITCH_TOP_K", "6"))
    candidate_k: int = int(os.environ.get("STITCH_CANDIDATE_K", "20"))
    lambda_param: float = 0.7

    # Multi-part questions ("A vs B", "June 2024 and
    # October 2026", "list all X and Y") are retrieved with
    # extra anchor queries so every part has a chance to
    # surface, and a wider final context is kept.

    multi_query_enabled: bool = _env_bool(
        "STITCH_MULTI_QUERY", True
    )
    max_subqueries: int = int(
        os.environ.get("STITCH_MAX_SUBQUERIES", "4")
    )
    compound_top_k: int = int(
        os.environ.get("STITCH_COMPOUND_TOP_K", "10")
    )

    # Hybrid retrieval (BM25 keyword + dense vectors) and
    # cross-encoder reranking. Both are CPU-only.

    hybrid_enabled: bool = _env_bool("STITCH_HYBRID", True)
    rerank_enabled: bool = _env_bool("STITCH_RERANK", True)
    rerank_model: str = os.environ.get(
        "STITCH_RERANK_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # Pull in neighbouring chunks so the model sees the
    # full section a passage came from.

    neighbor_expansion: int = int(
        os.environ.get("STITCH_EXPAND_NEIGHBORS", "1")
    )

    # Relevance gate: a passage is kept when EITHER the
    # cross-encoder is reasonably sure it is relevant OR
    # the dense similarity is strong (which catches
    # paraphrases the cross-encoder under-scores). If no
    # passage clears either bar, we refuse instead of
    # feeding the model noise.

    min_relevance: float = float(
        os.environ.get("STITCH_MIN_RELEVANCE", "0.01")
    )
    min_dense_score: float = float(
        os.environ.get("STITCH_MIN_DENSE_SCORE", "0.52")
    )

    no_answer_message: str = (
        "The information is unavailable in the provided documents."
    )

    # Answer generation
    #
    # STITCH_LLM_PROVIDER selects the backend:
    #   ollama  -> local, free, private (default)
    #   gemini  -> hosted API, no Ollama install needed
    #
    # For Gemini, set GEMINI_API_KEY (or GOOGLE_API_KEY).
    # STITCH_GENERATOR_MODEL overrides the model for
    # whichever provider is active.

    llm_provider: str = os.environ.get(
        "STITCH_LLM_PROVIDER", "ollama"
    ).strip().lower()

    generator_model: str = os.environ.get(
        "STITCH_GENERATOR_MODEL", ""
    )

    ollama_model: str = os.environ.get(
        "STITCH_OLLAMA_MODEL", "llama3.2:3b"
    )

    gemini_model: str = os.environ.get(
        "STITCH_GEMINI_MODEL", "gemini-3.5-flash-lite"
    )

    gemini_api_key: str = (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY", "")
    )

    gemini_api_base: str = os.environ.get(
        "STITCH_GEMINI_API_BASE",
        "https://generativelanguage.googleapis.com/v1beta"
    )

    ollama_url: str = os.environ.get(
        "STITCH_OLLAMA_URL",
        "http://localhost:11434/api/generate"
    )
    temperature: float = float(os.environ.get(
        "STITCH_TEMPERATURE", "0.1"
    ))
    request_timeout: int = int(os.environ.get(
        "STITCH_REQUEST_TIMEOUT", "180"
    ))
    max_output_tokens: int = int(os.environ.get(
        "STITCH_MAX_OUTPUT_TOKENS", "1024"
    ))

    # Embeddings — bge-small scores noticeably better than
    # MiniLM for retrieval; the wrapper falls back to
    # MiniLM if the model cannot be loaded.

    embedding_model: str = os.environ.get(
        "STITCH_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
    )

    # Persistence — local flat vector store directory.

    index_dir: str = os.environ.get(
        "STITCH_INDEX_DIR", "data/.index"
    )
