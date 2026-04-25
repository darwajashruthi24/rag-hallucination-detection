"""
Run the full RAG + hallucination detection experiment.

Usage:
    python src/run_experiment.py
    python src/run_experiment.py --backend huggingface
    python src/run_experiment.py --questions data/questions/medical_qa.json

Outputs:
    results/raw_answers.json       - every (question, model) answer
    results/evaluation_scores.json - RAGAS + NLI scores per record
    results/summary.json           - per-model aggregate metrics
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any

from config import CONFIG, RESULTS_DIR, QUESTIONS_DIR
from rag_pipeline import RAGPipeline
from vector_store import Retriever
from evaluation import HallucinationEvaluator, aggregate_by_model


# ---------------------------------------------------------------------------
# Question loading
# ---------------------------------------------------------------------------
def load_questions(path: Path) -> (List[str], List[str]):
    """Returns (questions, references). References may be [] if absent."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    questions = [r["question"] for r in data]
    references = [r.get("reference_answer", "") for r in data]
    if not any(references):
        references = []
    return questions, references


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full RAG experiment.")
    parser.add_argument(
        "--questions",
        default=str(QUESTIONS_DIR / "medical_qa.json"),
        help="Path to JSON file of questions.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "ollama", "huggingface"],
        default="auto",
        help="LLM inference backend.",
    )
    parser.add_argument("--skip-eval", action="store_true",
                        help="Run RAG only, skip evaluation.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("experiment")

    # --- 1. Load retriever ------------------------------------------------
    retriever = Retriever()
    retriever.load()

    # --- 2. Load questions -----------------------------------------------
    questions, references = load_questions(Path(args.questions))
    log.info("Loaded %d questions.", len(questions))

    # --- 3. RAG pipeline -------------------------------------------------
    pipeline = RAGPipeline(retriever)
    answers = pipeline.run(questions, backend=args.backend)

    raw_path = RESULTS_DIR / "raw_answers.json"
    raw_path.write_text(
        json.dumps([a.to_dict() for a in answers], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log.info("Saved %d raw answers → %s", len(answers), raw_path)

    if args.skip_eval:
        return

    # --- 4. Evaluation ---------------------------------------------------
    evaluator = HallucinationEvaluator()
    scores = evaluator.evaluate(answers, references=references or None)

    scores_path = RESULTS_DIR / "evaluation_scores.json"
    scores_path.write_text(
        json.dumps([s.to_dict() for s in scores], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log.info("Saved per-record scores → %s", scores_path)

    # --- 5. Aggregate ----------------------------------------------------
    summary = aggregate_by_model(scores)
    summary_path = RESULTS_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log.info("Saved summary → %s", summary_path)

    # Pretty print
    print("\n" + "=" * 70)
    print(" PER-MODEL SUMMARY")
    print("=" * 70)
    for model, m in summary.items():
        print(f"\n {model}")
        for k, v in m.items():
            print(f"   {k:<28s} {v}")


if __name__ == "__main__":
    main()
