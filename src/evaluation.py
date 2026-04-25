"""
Hallucination detection & faithfulness evaluation.

Two complementary methods are implemented:

1. RAGAS metrics  → faithfulness, answer relevancy, context recall,
                    context precision. These require a judge LLM.
2. NLI entailment → a cross-encoder NLI model (deBERTa-v3-base) scores
                    each answer sentence against the retrieved context,
                    independent of any judge LLM.

Final hallucination rate = fraction of answers with
faithfulness < `faithfulness_hallucination_threshold` (0.5 by default).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, TYPE_CHECKING

from config import CONFIG

if TYPE_CHECKING:  # avoid importing heavy deps at module load time
    from rag_pipeline import RAGAnswer  # noqa: F401

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed record
# ---------------------------------------------------------------------------
@dataclass
class EvaluationScores:
    question: str
    model: str
    answer: str
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_recall: Optional[float] = None
    context_precision: Optional[float] = None
    nli_entailment: Optional[float] = None
    is_hallucination: Optional[bool] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Sentence splitter (regex-based, no NLTK dep)
# ---------------------------------------------------------------------------
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    parts = _SENT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# NLI-based faithfulness
# ---------------------------------------------------------------------------
class NLIEvaluator:
    """Cross-encoder NLI classifier; returns entailment probability per claim."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name or CONFIG.evaluation.nli_model)

    def score_answer(self, answer: str, contexts: List[str]) -> float:
        """
        Return the mean entailment probability across answer sentences.
        For each sentence, we take the max entailment prob against any
        context passage — a sentence is "faithful" if ANY passage entails it.
        """
        sents = split_sentences(answer)
        if not sents or not contexts:
            return 0.0

        pairs = [(ctx, s) for s in sents for ctx in contexts]
        # CrossEncoder returns logits for [contradiction, entailment, neutral]
        # (label ordering from deberta-v3 NLI).
        logits = self.model.predict(pairs, convert_to_numpy=True)
        # softmax
        import numpy as np
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        # entailment is class index 1 for this model card
        entail = probs[:, 1].reshape(len(sents), len(contexts))
        per_sentence_best = entail.max(axis=1)
        return float(per_sentence_best.mean())


# ---------------------------------------------------------------------------
# RAGAS-based evaluation
# ---------------------------------------------------------------------------
class RAGASEvaluator:
    """Wraps the RAGAS library to compute the four core metrics."""

    def __init__(self) -> None:
        try:
            from ragas import evaluate  # noqa: F401
            self._available = True
        except ImportError:
            logger.warning("ragas not installed — RAGAS metrics will be skipped.")
            self._available = False

    def score(
        self,
        records: List["RAGAnswer"],
        references: Optional[List[str]] = None,
    ) -> List[Dict[str, float]]:
        """Return one dict of metric scores per record, in the same order."""
        if not self._available:
            return [{} for _ in records]

        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_recall,
            context_precision,
        )

        rows = []
        for i, rec in enumerate(records):
            rows.append({
                "question": rec.question,
                "answer": rec.answer,
                "contexts": rec.contexts,
                "ground_truth": (references[i] if references else ""),
            })
        ds = Dataset.from_list(rows)

        metrics = [faithfulness, answer_relevancy]
        if references:
            metrics.extend([context_recall, context_precision])

        result = evaluate(ds, metrics=metrics)
        # result.to_pandas() preserves row order
        df = result.to_pandas()
        return df.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
class HallucinationEvaluator:
    """Runs RAGAS + NLI on a batch of RAGAnswer records."""

    def __init__(self) -> None:
        self.cfg = CONFIG.evaluation
        self.nli = NLIEvaluator() if self.cfg.use_nli else None
        self.ragas = RAGASEvaluator() if self.cfg.use_ragas else None

    def evaluate(
        self,
        records: List["RAGAnswer"],
        references: Optional[List[str]] = None,
    ) -> List[EvaluationScores]:
        out: List[EvaluationScores] = []

        # RAGAS batch call (one API round-trip total is cheaper than per-record)
        ragas_rows: List[Dict[str, float]] = []
        if self.ragas:
            try:
                ragas_rows = self.ragas.score(records, references=references)
            except Exception as exc:
                logger.warning("RAGAS evaluation failed: %s", exc)
                ragas_rows = [{} for _ in records]
        else:
            ragas_rows = [{} for _ in records]

        for rec, ragas_row in zip(records, ragas_rows):
            faith = ragas_row.get("faithfulness")
            rel = ragas_row.get("answer_relevancy")
            crec = ragas_row.get("context_recall")
            cprec = ragas_row.get("context_precision")

            nli_score = None
            if self.nli:
                try:
                    nli_score = self.nli.score_answer(rec.answer, rec.contexts)
                except Exception as exc:
                    logger.warning("NLI scoring failed for %s: %s", rec.model, exc)

            # Hallucination flag: prefer RAGAS faithfulness, fall back to NLI.
            score_for_flag = faith if faith is not None else nli_score
            is_hallu = (
                None
                if score_for_flag is None
                else score_for_flag < self.cfg.faithfulness_hallucination_threshold
            )

            out.append(
                EvaluationScores(
                    question=rec.question,
                    model=rec.model,
                    answer=rec.answer,
                    faithfulness=faith,
                    answer_relevancy=rel,
                    context_recall=crec,
                    context_precision=cprec,
                    nli_entailment=nli_score,
                    is_hallucination=is_hallu,
                )
            )
        return out


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------
def aggregate_by_model(scores: List[EvaluationScores]) -> Dict[str, Dict[str, float]]:
    """Compute per-model mean/std/hallucination rate across all questions."""
    import statistics as st
    from collections import defaultdict

    buckets: Dict[str, List[EvaluationScores]] = defaultdict(list)
    for s in scores:
        buckets[s.model].append(s)

    summary: Dict[str, Dict[str, float]] = {}
    for model, rows in buckets.items():
        def _stat(field: str, agg=st.mean) -> Optional[float]:
            vals = [getattr(r, field) for r in rows if getattr(r, field) is not None]
            return float(agg(vals)) if vals else None

        halls = [r.is_hallucination for r in rows if r.is_hallucination is not None]
        summary[model] = {
            "n": len(rows),
            "faithfulness_mean": _stat("faithfulness"),
            "faithfulness_std": _stat("faithfulness", st.pstdev) if len(rows) > 1 else 0.0,
            "answer_relevancy_mean": _stat("answer_relevancy"),
            "context_recall_mean": _stat("context_recall"),
            "context_precision_mean": _stat("context_precision"),
            "nli_entailment_mean": _stat("nli_entailment"),
            "hallucination_rate": (sum(halls) / len(halls)) if halls else None,
        }
    return summary
