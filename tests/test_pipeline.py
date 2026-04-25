"""
Smoke tests covering the components that don't need network / model weights.
Run with:  pytest -q tests/
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pytest


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_config_has_three_llms():
    from config import CONFIG
    assert len(CONFIG.llms) == 3
    names = {s.name for s in CONFIG.llms}
    assert names == {"Llama-3-8B", "Mistral-7B", "Phi-3-mini"}


def test_generation_temperature_is_low():
    from config import CONFIG
    # Low T is important for faithful RAG generation.
    assert CONFIG.generation.temperature <= 0.2


# ---------------------------------------------------------------------------
# Sentence splitter
# ---------------------------------------------------------------------------
def test_split_sentences_basic():
    from evaluation import split_sentences
    sents = split_sentences("Hello world. This is two. And three!")
    assert len(sents) == 3
    assert sents[0] == "Hello world."


def test_split_sentences_empty():
    from evaluation import split_sentences
    assert split_sentences("") == []
    assert split_sentences("   ") == []


# ---------------------------------------------------------------------------
# Document loader
# ---------------------------------------------------------------------------
def test_load_knowledge_base_returns_documents():
    from document_loader import load_knowledge_base
    docs = load_knowledge_base()
    assert len(docs) >= 5, "Proposal promised at least 5 source documents."
    for d in docs:
        assert d.page_content.strip()
        assert "source" in d.metadata


def test_split_documents_shrinks_chunks():
    from document_loader import load_knowledge_base, split_documents
    docs = load_knowledge_base()
    chunks = split_documents(docs)
    # Splitter should produce at least as many chunks as source docs.
    assert len(chunks) >= len(docs)


# ---------------------------------------------------------------------------
# Question set
# ---------------------------------------------------------------------------
def test_question_set_has_10_plus():
    import json
    data = json.loads(
        (ROOT / "data" / "questions" / "medical_qa.json").read_text(encoding="utf-8")
    )
    qs = data["questions"]
    assert len(qs) >= 10, "Proposal promised at least 10 questions."
    # Sanity: every question has an ID and a question string.
    for q in qs:
        assert q["id"] and q["question"]


def test_adversarial_questions_present():
    import json
    data = json.loads(
        (ROOT / "data" / "questions" / "medical_qa.json").read_text(encoding="utf-8")
    )
    types = {q["type"] for q in data["questions"]}
    assert any(t.startswith("adversarial") for t in types), \
        "Need at least one adversarial question to measure refusal behavior."


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------
def test_aggregate_by_model():
    from evaluation import EvaluationScores, aggregate_by_model

    scores = [
        EvaluationScores(question="q1", model="A", answer="a",
                         faithfulness=0.9, nli_entailment=0.8, is_hallucination=False),
        EvaluationScores(question="q2", model="A", answer="a",
                         faithfulness=0.3, nli_entailment=0.2, is_hallucination=True),
        EvaluationScores(question="q1", model="B", answer="a",
                         faithfulness=0.7, nli_entailment=0.7, is_hallucination=False),
    ]
    agg = aggregate_by_model(scores)
    assert set(agg.keys()) == {"A", "B"}
    assert agg["A"]["hallucination_rate"] == pytest.approx(0.5)
    assert agg["B"]["hallucination_rate"] == pytest.approx(0.0)
