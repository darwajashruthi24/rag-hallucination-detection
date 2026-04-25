"""
Build the vector store from the medical knowledge base.

Usage:
    python src/build_kb.py              # FAISS (default)
    python src/build_kb.py --backend chroma
"""
from __future__ import annotations

import argparse
import logging

from document_loader import load_knowledge_base, split_documents
from vector_store import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAG vector store.")
    parser.add_argument("--backend", choices=["faiss", "chroma"], default="faiss")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    docs = load_knowledge_base()
    chunks = split_documents(docs)

    retriever = Retriever(backend=args.backend)
    retriever.build(chunks)
    print(f"✅  Vector store ({args.backend}) built with {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
