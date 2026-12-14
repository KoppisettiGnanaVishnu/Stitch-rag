
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.chunker import create_chunks
from rag.evaluator import AnswerEvaluator
from rag.pipeline import RAGPipeline
from rag.config import RAGConfig


def make_pipeline():

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = RAGConfig()

    return pipeline


# ----------------------------------------------
# Structured retrieval (tables / lists)
# ----------------------------------------------

def test_table_rows_stay_with_their_header():

    text = (
        "Feature | June 2024 | October 2026\n"
        "Accuracy | 91% | 94%\n"
        "Latency | 120ms | 95ms\n"
    )

    chunks = create_chunks(
        [{"text": text, "source": "metrics.txt", "page": None}],
        chunk_size=1000,
        chunk_overlap=100
    )

    assert len(chunks) == 1

    body = chunks[0]["text"]

    assert "Feature | June 2024 | October 2026" in body
    assert "Accuracy | 91% | 94%" in body
    assert "Latency | 120ms | 95ms" in body


def test_large_table_repeats_the_header_in_every_chunk():

    rows = "\n".join(
        f"Metric{i} | value{i} | unit{i}"
        for i in range(80)
    )

    text = "Metric | Value | Unit\n" + rows

    chunks = create_chunks(
        [{"text": text, "source": "big.txt", "page": None}],
        chunk_size=200,
        chunk_overlap=20
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk["text"].startswith("Metric | Value | Unit")


def test_column_aligned_table_keeps_row_order():

    text = (
        "Year  Revenue  Profit\n"
        "2024  100      20\n"
        "2025  150      30\n"
    )

    chunks = create_chunks(
        [{"text": text, "source": "table.txt", "page": None}],
        chunk_size=1000,
        chunk_overlap=100
    )

    joined = "\n".join(chunk["text"] for chunk in chunks)

    assert "Year  Revenue  Profit" in joined
    assert joined.index("Year") < joined.index("2024")
    assert joined.index("2024") < joined.index("2025")


def test_docx_tables_are_extracted(tmp_path):

    from docx import Document
    from rag.document_loader import load_document_with_metadata

    document = Document()
    document.add_paragraph("Quarterly report")

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Accuracy"
    table.cell(1, 1).text = "94%"

    path = tmp_path / "report.docx"
    document.save(path)

    documents = load_document_with_metadata(str(path))
    text = documents[0]["text"]

    assert "Quarterly report" in text
    assert "Metric | Value" in text
    assert "Accuracy | 94%" in text


# ----------------------------------------------
# Multi-part query analysis
# ----------------------------------------------

def test_compound_comparison_is_detected():

    pipeline = make_pipeline()

    assert pipeline.is_compound(
        "Compare revenue in June 2024 and October 2026"
    )

    anchors = pipeline.anchor_queries(
        "Compare revenue in June 2024 and October 2026"
    )

    assert "June 2024" in anchors
    assert "October 2026" in anchors


def test_vs_comparison_sides_are_extracted():

    pipeline = make_pipeline()

    sides = pipeline.comparison_sides("Compare cats vs dogs")

    assert any("cats" in side for side in sides), sides
    assert any("dogs" in side for side in sides), sides


def test_simple_question_is_not_compound():

    pipeline = make_pipeline()

    assert not pipeline.is_compound(
        "What is the minimum attendance?"
    )


# ----------------------------------------------
# Refusal normalisation
# ----------------------------------------------

def test_refusal_phrasings_are_normalised():

    pipeline = make_pipeline()
    pipeline.config = RAGConfig()

    answer = (
        "There is no mention of an exact budget in the "
        "provided document. No specific figure is provided."
    )

    assert pipeline.normalize_answer(answer) == (
        pipeline.config.no_answer_message
    )


def test_answer_with_evidence_is_not_normalised():

    pipeline = make_pipeline()
    pipeline.config = RAGConfig()

    answer = (
        "The 2024 report does not mention a budget, but the "
        "2026 report lists $500."
    )

    assert pipeline.normalize_answer(answer) == answer


# ----------------------------------------------
# Answer structure evaluation
# ----------------------------------------------

def test_false_unavailable_is_flagged():

    evaluator = AnswerEvaluator()

    context = (
        "[Source: report.pdf, Page: 2]\n"
        "The upgrade was not possible because funding "
        "was withdrawn."
    )

    results = [{
        "score": 0.9,
        "text": context,
        "source": "report.pdf",
        "page": 2,
    }]

    evaluation = evaluator.evaluate_answer(
        "Was the upgrade possible?",
        context,
        "The information is unavailable in the provided documents.",
        results
    )

    assert any(
        "unavailable" in issue.lower()
        for issue in evaluation["issues"]
    )


def test_affirmative_contradiction_is_flagged():

    evaluator = AnswerEvaluator()

    context = (
        "[Source: report.pdf, Page: 1]\n"
        "The upgrade was not possible because of budget limits."
    )

    results = [{
        "score": 0.9,
        "text": context,
        "source": "report.pdf",
        "page": 1,
    }]

    evaluation = evaluator.evaluate_answer(
        "Was the upgrade possible?",
        context,
        "Yes, the upgrade was not possible due to budget "
        "limits. [Source: report.pdf, Page: 1]",
        results
    )

    assert any(
        "self-contradiction" in issue.lower()
        for issue in evaluation["issues"]
    )


def test_missing_comparison_side_is_flagged():

    evaluator = AnswerEvaluator()

    context = (
        "[Source: metrics.pdf, Page: 1]\n"
        "June 2024 revenue was 100. "
        "October 2026 revenue was 250."
    )

    results = [{
        "score": 0.9,
        "text": context,
        "source": "metrics.pdf",
        "page": 1,
    }]

    evaluation = evaluator.evaluate_answer(
        "Compare revenue in June 2024 and October 2026",
        context,
        "June 2024 revenue was 100. "
        "[Source: metrics.pdf, Page: 1]",
        results
    )

    combined = " ".join(
        issue.lower() for issue in evaluation["issues"]
    )

    assert "only one side" in combined or "omits" in combined


def test_omitted_caveat_is_flagged():

    evaluator = AnswerEvaluator()

    context = (
        "[Source: study.pdf, Page: 4]\n"
        "The results are based on synthetic data. "
        "Accuracy was 94%."
    )

    results = [{
        "score": 0.9,
        "text": context,
        "source": "study.pdf",
        "page": 4,
    }]

    evaluation = evaluator.evaluate_answer(
        "What accuracy was reported?",
        context,
        "Accuracy was 94%. [Source: study.pdf, Page: 4]",
        results
    )

    assert any(
        "caveat" in issue.lower()
        for issue in evaluation["issues"]
    )


def test_vague_quantity_is_flagged():

    evaluator = AnswerEvaluator()

    context = (
        "[Source: survey.pdf, Page: 1]\n"
        "The survey collected 50 responses."
    )

    results = [{
        "score": 0.9,
        "text": context,
        "source": "survey.pdf",
        "page": 1,
    }]

    evaluation = evaluator.evaluate_answer(
        "How many responses were collected?",
        context,
        "The survey collected several responses. "
        "[Source: survey.pdf, Page: 1]",
        results
    )

    assert any(
        "vague" in issue.lower()
        for issue in evaluation["issues"]
    )
