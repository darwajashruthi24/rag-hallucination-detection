"""
End-to-end RAG pipeline.

The key design point: `retrieve_once` caches the top-k passages for each
question, then `generate_answer` is called once per LLM with the SAME
context. This enforces the experimental control stated in the proposal —
only the generator varies.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

from langchain_core.documents import Document

from config import CONFIG, LLMSpec, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from llm_clients import LLMClient, get_llm_client
from vector_store import Retriever

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed records
# ---------------------------------------------------------------------------
@dataclass
class RetrievedContext:
    question: str
    passages: List[str]
    metadata: List[Dict[str, Any]]

    def to_prompt_block(self) -> str:
        return "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(self.passages))


@dataclass
class RAGAnswer:
    question: str
    model: str
    answer: str
    contexts: List[str]
    context_metadata: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class RAGPipeline:
    """Retriever + generator, decoupled so retrieval is shared across LLMs."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    # ---- retrieval -------------------------------------------------------
    def retrieve_once(self, question: str) -> RetrievedContext:
        docs: List[Document] = self.retriever.retrieve(question)
        return RetrievedContext(
            question=question,
            passages=[d.page_content for d in docs],
            metadata=[d.metadata for d in docs],
        )

    # ---- generation ------------------------------------------------------
    def generate_answer(
        self,
        llm: LLMClient,
        context: RetrievedContext,
    ) -> RAGAnswer:
        user_prompt = USER_PROMPT_TEMPLATE.format(
            context=context.to_prompt_block(),
            question=context.question,
        )
        try:
            answer = llm.generate(SYSTEM_PROMPT, user_prompt)
        except Exception as exc:  # pragma: no cover - network failures
            logger.error("Generation failed for %s: %s", llm.spec.name, exc)
            answer = f"[ERROR: {exc}]"
        return RAGAnswer(
            question=context.question,
            model=llm.spec.name,
            answer=answer,
            contexts=context.passages,
            context_metadata=context.metadata,
        )

    # ---- full run --------------------------------------------------------
    def run(
        self,
        questions: List[str],
        llm_specs: List[LLMSpec] = None,
        backend: str = "auto",
    ) -> List[RAGAnswer]:
        llm_specs = llm_specs or CONFIG.llms
        clients = [get_llm_client(s, backend=backend) for s in llm_specs]

        results: List[RAGAnswer] = []
        for qi, q in enumerate(questions, 1):
            logger.info("[%d/%d] Retrieving for: %s", qi, len(questions), q[:80])
            ctx = self.retrieve_once(q)
            for client in clients:
                logger.info("  ↳ generating with %s", client.spec.name)
                results.append(self.generate_answer(client, ctx))
        return results
