
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.generator import Generator
from rag.pipeline import RAGPipeline
from rag.config import RAGConfig


def test_prior_answers_never_enter_the_prompt():
    """
    Regression: prior assistant answers used to be
    injected into the grounding prompt, which made the
    model copy them and cite the wrong document.
    """

    generator = Generator()

    prompt = generator._build_prompt(
        "What is the title of the project?",
        "[Source: sample.txt]\nCollege attendance policy.",
        history=[
            {"role": "user", "content": "what is the title"},
            {
                "role": "assistant",
                "content": "SECRET_WRONG_ANSWER about another PDF",
            },
        ],
    )

    assert "SECRET_WRONG_ANSWER" not in prompt


def test_relevance_gate_keeps_strong_either_signal():

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = RAGConfig()

    # Cross-encoder confident
    assert pipeline._is_relevant(
        {"rerank_score": 0.9, "dense_score": 0.1}
    )

    # Dense similarity strong (paraphrase the reranker under-scores)
    assert pipeline._is_relevant(
        {"rerank_score": 0.0, "dense_score": 0.7}
    )

    # Neither signal is strong -> refuse
    assert not pipeline._is_relevant(
        {"rerank_score": 0.0, "dense_score": 0.1}
    )
