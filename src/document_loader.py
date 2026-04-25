"""
Document ingestion for the medical knowledge base.

Supports .txt, .md and .json files. For PubMed abstracts stored as JSON,
each record is converted into a LangChain-compatible Document.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CONFIG, KB_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def _load_text_file(path: Path) -> Document:
    text = path.read_text(encoding="utf-8")
    return Document(
        page_content=text,
        metadata={
            "source": path.name,
            "path": str(path),
            "type": "guideline" if "guideline" in path.name.lower() else "abstract",
        },
    )


def _load_json_file(path: Path) -> List[Document]:
    """Each record is expected to have at minimum: {id, title, abstract}."""
    data = json.loads(path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = data if isinstance(data, list) else [data]

    docs: List[Document] = []
    for rec in records:
        content_parts = []
        if rec.get("title"):
            content_parts.append(f"Title: {rec['title']}")
        if rec.get("abstract"):
            content_parts.append(f"Abstract: {rec['abstract']}")
        if rec.get("content"):
            content_parts.append(rec["content"])

        docs.append(
            Document(
                page_content="\n\n".join(content_parts),
                metadata={
                    "source": path.name,
                    "pmid": rec.get("id") or rec.get("pmid", ""),
                    "title": rec.get("title", ""),
                    "type": "pubmed_abstract",
                },
            )
        )
    return docs


def load_knowledge_base(kb_dir: Path = KB_DIR) -> List[Document]:
    """Walks the knowledge base directory and returns all loaded documents."""
    if not kb_dir.exists():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {kb_dir}. "
            "Run `python src/build_kb.py` first."
        )

    docs: List[Document] = []
    for path in sorted(kb_dir.rglob("*")):
        if path.is_dir():
            continue
        try:
            if path.suffix.lower() in {".txt", ".md"}:
                docs.append(_load_text_file(path))
            elif path.suffix.lower() == ".json":
                docs.extend(_load_json_file(path))
            else:
                logger.debug("Skipping unsupported file: %s", path)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to load %s: %s", path, exc)

    logger.info("Loaded %d documents from %s", len(docs), kb_dir)
    return docs


# ---------------------------------------------------------------------------
# Splitter
# ---------------------------------------------------------------------------
def split_documents(docs: List[Document]) -> List[Document]:
    """Token-aware recursive splitter matching the proposal's 512 / 50 config."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG.retrieval.chunk_size * 4,  # ~4 chars/token approx.
        chunk_overlap=CONFIG.retrieval.chunk_overlap * 4,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    logger.info(
        "Split %d documents into %d chunks (chunk≈%d tokens, overlap≈%d)",
        len(docs), len(chunks),
        CONFIG.retrieval.chunk_size, CONFIG.retrieval.chunk_overlap,
    )
    return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    docs = load_knowledge_base()
    chunks = split_documents(docs)
    print(f"✅  Loaded {len(docs)} docs → {len(chunks)} chunks")
