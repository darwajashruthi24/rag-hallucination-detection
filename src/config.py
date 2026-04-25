"""
Configuration for the RAG + Hallucination Detection pipeline.

All hyperparameters, paths, and model identifiers are defined here
so that experiments are reproducible and easy to sweep.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
KB_DIR: Path = DATA_DIR / "knowledge_base"
QUESTIONS_DIR: Path = DATA_DIR / "questions"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
VECTOR_STORE_DIR: Path = PROJECT_ROOT / "vector_store"

for _dir in (RESULTS_DIR, VECTOR_STORE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Retrieval / Chunking
# ---------------------------------------------------------------------------
@dataclass
class RetrievalConfig:
    """Settings for the retrieval stage of the RAG pipeline."""
    chunk_size: int = 512                       # tokens per chunk
    chunk_overlap: int = 50                     # overlap tokens
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 4                              # passages per query
    vector_store: str = "faiss"                 # "faiss" or "chroma"


# ---------------------------------------------------------------------------
# LLMs under test
# ---------------------------------------------------------------------------
@dataclass
class LLMSpec:
    name: str
    ollama_tag: str                             # model tag as recognised by Ollama
    hf_repo: str                                # HuggingFace repo (fallback)
    params_b: float                             # size in billions, for reporting
    vendor: str


LLMS_UNDER_TEST: List[LLMSpec] = [
    LLMSpec(
        name="Llama-3-8B",
        ollama_tag="llama3:8b",
        hf_repo="meta-llama/Meta-Llama-3-8B-Instruct",
        params_b=8.0,
        vendor="Meta AI",
    ),
    LLMSpec(
        name="Mistral-7B",
        ollama_tag="mistral:7b",
        hf_repo="mistralai/Mistral-7B-Instruct-v0.2",
        params_b=7.0,
        vendor="Mistral AI",
    ),
    LLMSpec(
        name="Phi-3-mini",
        ollama_tag="phi3:mini",
        hf_repo="microsoft/Phi-3-mini-4k-instruct",
        params_b=3.8,
        vendor="Microsoft",
    ),
]


# ---------------------------------------------------------------------------
# Generation settings (shared by all models for fair comparison)
# ---------------------------------------------------------------------------
@dataclass
class GenerationConfig:
    temperature: float = 0.1                    # low T → more faithful
    top_p: float = 0.9
    max_new_tokens: int = 512
    seed: int = 42


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@dataclass
class EvalConfig:
    """Thresholds and metric toggles for RAGAS + NLI evaluation."""
    faithfulness_hallucination_threshold: float = 0.5   # < this → hallucination
    use_ragas: bool = True
    use_nli: bool = True
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    # Judge model used by RAGAS for claim decomposition & entailment
    ragas_judge_model: str = "gpt-4o-mini"      # override via env var if needed


# ---------------------------------------------------------------------------
# Prompt template (identical for every model)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT: str = (
    "You are a careful clinical assistant. Answer the user's question using "
    "ONLY the information contained in the provided context. If the context "
    "does not contain enough information to answer, reply exactly with: "
    "\"I don't have enough information to answer that.\" Do not use outside "
    "knowledge. Cite the passage number (e.g., [1]) for every claim."
)

USER_PROMPT_TEMPLATE: str = """Context passages:
{context}

Question: {question}

Answer (grounded strictly in the passages above):"""


# ---------------------------------------------------------------------------
# Master config object exposed to the rest of the code
# ---------------------------------------------------------------------------
@dataclass
class Config:
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    llms: List[LLMSpec] = field(default_factory=lambda: LLMS_UNDER_TEST)


CONFIG = Config()
