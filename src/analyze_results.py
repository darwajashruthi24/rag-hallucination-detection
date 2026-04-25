"""
Generate comparison plots and a markdown report from experiment results.

Usage:
    python src/analyze_results.py

Outputs to results/:
    hallucination_rate.png
    faithfulness_comparison.png
    metric_heatmap.png
    report.md
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_all() -> Dict[str, Any]:
    return {
        "answers": _load_json(RESULTS_DIR / "raw_answers.json"),
        "scores": _load_json(RESULTS_DIR / "evaluation_scores.json"),
        "summary": _load_json(RESULTS_DIR / "summary.json"),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_hallucination_rate(summary: Dict[str, Dict], out: Path) -> None:
    models = list(summary.keys())
    rates = [summary[m].get("hallucination_rate") or 0.0 for m in models]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(models, rates, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    ax.set_ylabel("Hallucination rate (faithfulness < 0.5)")
    ax.set_ylim(0, 1)
    ax.set_title("Hallucination Rate by Model (identical RAG context)")
    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{r:.1%}", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_faithfulness_comparison(scores: List[Dict], out: Path) -> None:
    df = pd.DataFrame(scores)
    # Box plot of faithfulness + NLI entailment per model.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric, title in [
        (axes[0], "faithfulness", "RAGAS Faithfulness"),
        (axes[1], "nli_entailment", "NLI Entailment (LYNX-style)"),
    ]:
        if metric not in df or df[metric].isna().all():
            ax.text(0.5, 0.5, f"No {metric} data", ha="center")
            ax.set_axis_off()
            continue
        data = [df[df["model"] == m][metric].dropna().values for m in df["model"].unique()]
        ax.boxplot(data, labels=list(df["model"].unique()))
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color="red", linestyle="--", alpha=0.4, label="threshold")
        ax.legend(loc="lower left", fontsize=8)

    fig.suptitle("Faithfulness distributions across 3 open-source LLMs")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_metric_heatmap(summary: Dict[str, Dict], out: Path) -> None:
    metric_keys = [
        "faithfulness_mean",
        "answer_relevancy_mean",
        "context_recall_mean",
        "context_precision_mean",
        "nli_entailment_mean",
    ]
    df = pd.DataFrame(summary).T[metric_keys]
    df = df.apply(pd.to_numeric, errors="coerce")

    fig, ax = plt.subplots(figsize=(8, 3 + 0.5 * len(df)))
    im = ax.imshow(df.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

    ax.set_xticks(range(len(metric_keys)))
    ax.set_xticklabels([k.replace("_mean", "").replace("_", "\n") for k in metric_keys],
                       rotation=0)
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index)

    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="black" if 0.3 < v < 0.7 else "white", fontsize=9)

    ax.set_title("Per-model mean metric scores")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def write_report(data: Dict[str, Any], out: Path) -> None:
    summary = data["summary"]
    scores = data["scores"]
    answers = data["answers"]

    lines: List[str] = []
    lines.append("# Experiment Report — RAG with Hallucination Detection\n")
    lines.append(f"**Questions evaluated:** {len({a['question'] for a in answers})}")
    lines.append(f"**Models under test:** {', '.join(summary.keys())}\n")

    # Summary table
    lines.append("## Per-model summary\n")
    lines.append("| Model | Faithfulness | Ans. Relevancy | NLI Entailment | Halluc. Rate |")
    lines.append("|-------|--------------|----------------|-----------------|---------------|")
    for m, s in summary.items():
        def f(x):
            return f"{x:.3f}" if isinstance(x, (int, float)) else "—"
        lines.append(
            f"| {m} | {f(s['faithfulness_mean'])} | "
            f"{f(s['answer_relevancy_mean'])} | {f(s['nli_entailment_mean'])} | "
            f"{f(s['hallucination_rate'])} |"
        )

    # Low-faithfulness examples
    low = [s for s in scores
           if s.get("faithfulness") is not None and s["faithfulness"] < 0.5]
    if low:
        lines.append("\n## Low-faithfulness examples (error analysis)\n")
        for ex in low[:6]:
            lines.append(f"### {ex['model']} — faithfulness={ex['faithfulness']:.2f}\n")
            lines.append(f"**Q:** {ex['question']}\n")
            lines.append(f"**A:** {ex['answer'][:500]}{'…' if len(ex['answer'])>500 else ''}\n")

    out.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote report → %s", out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = load_all()

    plot_hallucination_rate(data["summary"], RESULTS_DIR / "hallucination_rate.png")
    plot_faithfulness_comparison(data["scores"], RESULTS_DIR / "faithfulness_comparison.png")
    plot_metric_heatmap(data["summary"], RESULTS_DIR / "metric_heatmap.png")
    write_report(data, RESULTS_DIR / "report.md")

    print(f"✅  Analysis complete — see {RESULTS_DIR}")


if __name__ == "__main__":
    main()
