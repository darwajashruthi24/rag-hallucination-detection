"""
Vector store construction and retrieval.

Exposes a single `Retriever` class that wraps either FAISS or Chroma
behind a common interface, so the downstream RAG code does not care
which backend is in use.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import CONFIG, VECTOR_STORE_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embeddings (shared across backends)
# ---------------------------------------------------------------------------
def get_embeddings() -> HuggingFaceEmbeddings:
    """Sentence-transformers embeddings run locally — no API key required."""
    return HuggingFaceEmbeddings(
        model_name=CONFIG.retrieval.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ---------------------------------------------------------------------------
# Retriever wrapper
# ---------------------------------------------------------------------------
class Retriever:
    """Thin wrapper around FAISS / Chroma with a unified .retrieve() API."""

    def __init__(self, backend: Optional[str] = None) -> None:
        self.backend = (backend or CONFIG.retrieval.vector_store).lower()
        self.embeddings = get_embeddings()
        self._store = None

    # ---- construction -----------------------------------------------------
    def build(self, chunks: List[Document]) -> None:
        if self.backend == "faiss":
            from langchain_community.vectorstores import FAISS
            self._store = FAISS.from_documents(chunks, self.embeddings)
            self._store.save_local(str(VECTOR_STORE_DIR / "faiss"))
            logger.info("FAISS index built with %d vectors", len(chunks))
        elif self.backend == "chroma":
            from langchain_chroma import Chroma
            self._store = Chroma.from_documents(
                chunks,
                self.embeddings,
                persist_directory=str(VECTOR_STORE_DIR / "chroma"),
            )
            logger.info("Chroma collection built with %d vectors", len(chunks))
        else:
            raise ValueError(f"Unknown vector store backend: {self.backend}")

    # ---- loading ---------------------------------------------------------
    def load(self) -> None:
        if self.backend == "faiss":
            from langchain_community.vectorstores import FAISS
            path = VECTOR_STORE_DIR / "faiss"
            if not path.exists():
                raise FileNotFoundError(
                    f"FAISS index not found at {path}. Run build_kb.py first."
                )
            self._store = FAISS.load_local(
                str(path),
                self.embeddings,
                # allow_dangerous_deserialization=True,
            )
        elif self.backend == "chroma":
            from langchain_chroma import Chroma
            self._store = Chroma(
                persist_directory=str(VECTOR_STORE_DIR / "chroma"),
                embedding_function=self.embeddings,
            )
        else:
            raise ValueError(f"Unknown vector store backend: {self.backend}")
        logger.info("Loaded %s index", self.backend)

    # ---- retrieval -------------------------------------------------------
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        if self._store is None:
            raise RuntimeError("Retriever not initialised. Call build() or load().")
        k = k or CONFIG.retrieval.top_k
        results = self._store.similarity_search(query, k=k)
        logger.debug("Retrieved %d chunks for query: %s", len(results), query[:80])
        return results
