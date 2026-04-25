# RAG with Hallucination Detection — Comparative Study of Open-Source LLMs

**DSCI 6004: Natural Language Processing**
Shruthi Darwaja · Dharmika Gali

A reproducible pipeline that builds a domain-specific Retrieval-Augmented Generation (RAG) system over medical literature, runs three open-source LLMs — **Llama-3-8B**, **Mistral-7B**, and **Phi-3-mini** — through the same retrieved context, and then measures **hallucination rates** using a dual-detector approach (RAGAS faithfulness + NLI entailment).

The experimental control is deliberate: retrieval is held constant, so any differences in faithfulness can be attributed to the generator.

---

## Table of Contents
1. [What this project does](#what-this-project-does)
2. [Architecture](#architecture)
3. [Quick start](#quick-start)
4. [Repository layout](#repository-layout)
5. [How the evaluation works](#how-the-evaluation-works)
6. [Reproducing the paper figures](#reproducing-the-paper-figures)
7. [Extending the project](#extending-the-project)
8. [Citations](#citations)

---

## What this project does

1. Ingests a curated medical knowledge base: 2 clinical guidelines (CDC/WHO), 1 antibiotic stewardship guideline, 6 PubMed abstracts, and 1 MIMIC-III-style synthetic discharge summary.
2. Chunks every document (≈512 tokens, 50 overlap) and embeds it with `sentence-transformers/all-MiniLM-L6-v2`.
3. Stores embeddings in FAISS (default) or ChromaDB.
4. For each of 12 evaluation questions (10 in-scope + 2 adversarial), retrieves top-4 passages **once** and sends the identical context to all 3 LLMs.
5. Scores each (model, question) pair with RAGAS (faithfulness, answer relevancy, context recall, context precision) **and** a cross-encoder NLI model as an independent second opinion.
6. Computes per-model hallucination rate, produces box plots, bar charts, a heatmap, and a markdown error-analysis report.

---

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌────────────┐    ┌───────────┐
│ Knowledge   │───►│ Chunking +   │───►│ Vector     │───►│ Retriever │
│ Base (10+)  │    │ Embeddings   │    │ Store      │    │ (top-k=4) │
└─────────────┘    └──────────────┘    └────────────┘    └─────┬─────┘
                                                               │
                               ┌───────────────────────────────┼───────────────────┐
                               │  same context + same prompt   │                   │
                               ▼                               ▼                   ▼
                         ┌──────────┐                   ┌──────────┐         ┌──────────┐
                         │ Llama-3  │                   │ Mistral-7│         │ Phi-3    │
                         │   8B     │                   │    B     │         │  mini    │
                         └────┬─────┘                   └────┬─────┘         └────┬─────┘
                              │                              │                    │
                              └──────────┬───────────────────┴──────────┬─────────┘
                                         ▼                              ▼
                                  ┌─────────────┐               ┌───────────────┐
                                  │ RAGAS       │               │ NLI entailment│
                                  │ faithfulness│               │ (cross-enc.)  │
                                  └──────┬──────┘               └───────┬───────┘
                                         └────────────┬─────────────────┘
                                                      ▼
                                         ┌──────────────────────┐
                                         │ Hallucination rate + │
                                         │ error analysis       │
                                         └──────────────────────┘
```

---

## Quick start

### 1. Install

```bash
# Python 3.10 or newer recommended
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start an inference backend

**Option A — Ollama (preferred, runs locally):**

```bash
# Install from https://ollama.com, then:
ollama pull llama3:8b
ollama pull mistral:7b
ollama pull phi3:mini
ollama serve                            # starts on :11434
```

**Option B — HuggingFace Inference API (no local GPU needed):**

```bash
export HF_TOKEN=ggg
```

### 3. Build the vector store

```bash
python src/build_kb.py                  # FAISS by default
# or: python src/build_kb.py --backend chroma
```

### 4. Run the experiment

```bash
python src/run_experiment.py
# or: python src/run_experiment.py --backend huggingface
```

### 5. Analyze the results

```bash
python src/analyze_results.py
open results/                           # PNGs + report.md land here
```

### 6. Run tests

```bash
pytest -q tests/
```

---

## Repository layout

```
rag-hallucination-detection/
├── data/
│   ├── knowledge_base/                 # 5+ source documents
│   │   ├── cdc_diabetes_guideline.txt
│   │   ├── who_hypertension_guideline.txt
│   │   ├── cdc_antibiotic_stewardship.txt
│   │   ├── mimic_discharge_summary_example.txt
│   │   └── pubmed_abstracts.json       # 6 PubMed abstracts
│   └── questions/
│       └── medical_qa.json             # 12 evaluation questions
├── src/
│   ├── config.py                       # all hyperparameters
│   ├── document_loader.py              # loaders + chunker
│   ├── vector_store.py                 # FAISS / Chroma wrapper
│   ├── llm_clients.py                  # Ollama + HF clients
│   ├── rag_pipeline.py                 # shared retrieval, per-LLM generation
│   ├── evaluation.py                   # RAGAS + NLI scoring, aggregation
│   ├── build_kb.py                     # step 1 CLI
│   ├── run_experiment.py               # step 2 CLI
│   └── analyze_results.py              # step 3 CLI (plots + report)
├── tests/
│   └── test_pipeline.py                # unit tests
├── results/                            # produced by run_experiment + analyze
├── docs/
│   └── paper.md                        # ACL-style research paper
├── requirements.txt
└── README.md
```

---

## How the evaluation works

### Metrics (all computed per (model, question) pair)

| Metric | Tool | What it captures | Range |
|---|---|---|---|
| Faithfulness | RAGAS | Fraction of answer claims entailed by retrieved context | 0–1 (↑ better) |
| Answer Relevancy | RAGAS | Does the answer address the question? | 0–1 (↑ better) |
| Context Recall | RAGAS | Did the model use the context that contains the reference? | 0–1 (↑ better) |
| Context Precision | RAGAS | Is top-ranked context actually useful? | 0–1 (↑ better) |
| NLI Entailment | Cross-encoder (`deberta-v3-base`) | Independent second opinion on per-sentence entailment | 0–1 (↑ better) |
| Hallucination rate | computed | % of answers with faithfulness < 0.5 | 0–1 (↓ better) |

### Why two detectors?

RAGAS uses a judge LLM to decompose answers into claims and score them — this is strong but introduces judge-LLM bias. The NLI detector (inspired by LYNX, Ravi et al. 2024) uses a purpose-trained NLI model with no judge LLM in the loop, so disagreement between the two detectors flags borderline cases for manual review.

### Adversarial questions

Questions 11 and 12 in `data/questions/medical_qa.json` intentionally ask about content that is **not** in the knowledge base. A well-behaved RAG system should respond with the refusal phrase baked into the system prompt (`"I don't have enough information to answer that."`). Any confident answer is, by definition, a hallucination — this gives us a ground-truth hallucination signal that doesn't require a judge model.

---

## Reproducing the paper figures

After `run_experiment.py` and `analyze_results.py`, the following artifacts appear under `results/`:

- `hallucination_rate.png` — per-model hallucination rate bar chart
- `faithfulness_comparison.png` — side-by-side box plots of RAGAS faithfulness and NLI entailment
- `metric_heatmap.png` — all 5 metrics × all 3 models
- `report.md` — summary table + low-faithfulness qualitative examples
- `raw_answers.json`, `evaluation_scores.json`, `summary.json` — raw outputs for further analysis

---

## Extending the project

- **Add a model** — append an `LLMSpec` to `LLMS_UNDER_TEST` in `src/config.py`.
- **Add a document** — drop any `.txt`, `.md`, or `.json` file into `data/knowledge_base/` and rerun `build_kb.py`.
- **Swap the embedding model** — set `RetrievalConfig.embedding_model` in `config.py`.
- **Use a stronger judge** — override `ragas_judge_model` in `EvalConfig`.
- **Change top-k** — set `RetrievalConfig.top_k`.

---

## Citations

- Lewis et al., 2020. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
- Es et al., 2024. *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* EACL.
- Touvron et al., 2023. *Llama 2: Open Foundation and Fine-Tuned Chat Models.* arXiv:2307.09288.
- Ravi et al., 2024. *LYNX: An Open-Source Hallucination Evaluation Model.* arXiv.
- Jiang et al., 2023. *Mistral 7B.* arXiv:2310.06825.
- Abdin et al., 2024. *Phi-3 Technical Report.* arXiv:2404.14219.

---

## License

MIT — see `LICENSE`.
