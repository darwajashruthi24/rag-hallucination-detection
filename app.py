"""
Streamlit frontend for RAG + Hallucination Detection.

Fixes vs. the original app.py / app_final.py:
  1. Uses HallucinationEvaluator.evaluate() (the real API) instead of the
     non-existent score_answer() method.
  2. Shows progress during knowledge-base load so the UI never silently
     hangs on "Loading knowledge base..." while sentence-transformers
     downloads weights.
  3. Uses @st.cache_resource so the retriever is loaded ONCE per process,
     not on every rerun — Streamlit reruns the whole script on every
     widget interaction.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Path + page setup (must be the first Streamlit call)
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent / "src"))

st.set_page_config(
    page_title="RAG Hallucination Detection",
    page_icon="🏥",
    layout="wide",
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Imports (after st.set_page_config so errors render nicely)
# ---------------------------------------------------------------------------
try:
    from config import CONFIG
    from rag_pipeline import RAGPipeline
    from vector_store import Retriever
    from evaluation import HallucinationEvaluator
    from llm_clients import get_llm_client
except ImportError as e:
    st.error(f"❌ Import error: {e}")
    st.info("Run `pip install -r requirements.txt` from the project root.")
    st.stop()


# ---------------------------------------------------------------------------
# Cached heavy-weight loaders — Streamlit reruns the whole script on every
# interaction, so without caching we'd reload the embedding model each time.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_retriever() -> Retriever:
    """Load the FAISS index + embedding model exactly once."""
    retriever = Retriever()
    retriever.load()
    return retriever


@st.cache_resource(show_spinner=False)
def get_evaluator() -> HallucinationEvaluator:
    """Load the NLI cross-encoder once."""
    return HallucinationEvaluator()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    backend = st.selectbox("LLM backend", ["auto", "ollama", "huggingface"])
    skip_eval = st.checkbox(
        "Skip evaluation (faster)",
        value=False,
        help="If checked, answers are generated but not scored.",
    )
    st.divider()
    st.subheader("🤖 Models under test")
    for llm in CONFIG.llms:
        st.caption(f"• {llm.name} ({llm.params_b}B) — {llm.vendor}")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏥 RAG + Hallucination Detection")
st.caption("Compare three open-source LLMs on the same retrieved medical context.")

# ---------------------------------------------------------------------------
# Load the retriever with visible progress, then cache it
# ---------------------------------------------------------------------------
try:
    with st.status("Loading knowledge base…", expanded=True) as status:
        st.write("• Loading sentence-transformer embeddings (may download ~90 MB first run)")
        st.write("• Loading FAISS index")
        retriever = get_retriever()
        status.update(label="✅ Knowledge base ready", state="complete", expanded=False)
except FileNotFoundError:
    st.error(
        "❌ Vector store not found.\n\n"
        "Build it first:\n\n"
        "```bash\npython src/build_kb.py\n```"
    )
    st.stop()
except Exception as e:
    st.error(f"❌ Failed to load retriever: {e}")
    logger.exception(e)
    st.stop()

pipeline = RAGPipeline(retriever)


# ---------------------------------------------------------------------------
# Question input
# ---------------------------------------------------------------------------
st.subheader("❓ Ask a medical question")

col1, col2 = st.columns([4, 1])
with col1:
    question = st.text_input(
        "Question",
        placeholder="e.g., What is the first-line agent for type 2 diabetes?",
        label_visibility="collapsed",
        key="question_input",
    )
with col2:
    submitted = st.button("🔍 Search", use_container_width=True, type="primary")

with st.expander("📚 Example questions"):
    examples = [
        "What is the recommended first-line agent for type 2 diabetes?",
        "When should WHO recommend starting antihypertensive therapy?",
        "Are antibiotics recommended for uncomplicated acute bronchitis?",
        "What dose of semaglutide is recommended for weight loss?",  # adversarial
    ]
    for i, ex in enumerate(examples):
        if st.button(ex, key=f"ex{i}", use_container_width=True):
            question = ex
            submitted = True


# ---------------------------------------------------------------------------
# Process question
# ---------------------------------------------------------------------------
if submitted and question:
    # --- 1. Retrieve (shared across all LLMs) ------------------------------
    with st.spinner("Retrieving relevant passages…"):
        ctx = pipeline.retrieve_once(question)

    st.subheader("📄 Retrieved passages")
    for i, (p, m) in enumerate(zip(ctx.passages, ctx.metadata), 1):
        with st.expander(f"[{i}] {m.get('source', 'unknown')}"):
            st.write(p)

    st.divider()

    # --- 2. Generate from every model -------------------------------------
    st.subheader("🤖 Model answers")
    answers = []
    progress = st.progress(0.0, text="Starting…")

    for idx, spec in enumerate(CONFIG.llms):
        progress.progress(idx / len(CONFIG.llms),
                          text=f"Generating with {spec.name}…")
        try:
            client = get_llm_client(spec, backend=backend)
            answers.append(pipeline.generate_answer(client, ctx))
        except Exception as e:
            logger.exception(e)
            st.warning(f"{spec.name} failed: {e}")
            # Make a placeholder so the tab still renders
            from rag_pipeline import RAGAnswer
            answers.append(RAGAnswer(
                question=question, model=spec.name,
                answer=f"[ERROR: {e}]", contexts=ctx.passages,
                context_metadata=ctx.metadata,
            ))
    progress.empty()

    # --- 3. Evaluate (one batch call across all models) --------------------
    scores_by_model = {}
    if not skip_eval:
        with st.spinner("Scoring faithfulness (RAGAS + NLI)…"):
            try:
                evaluator = get_evaluator()
                scored = evaluator.evaluate(answers)
                scores_by_model = {s.model: s for s in scored}
            except Exception as e:
                logger.exception(e)
                st.warning(f"Evaluation failed: {e}. Showing answers only.")

    # --- 4. Render per-model tabs -----------------------------------------
    tabs = st.tabs([a.model for a in answers])
    for tab, ans in zip(tabs, answers):
        with tab:
            st.markdown(f"**{ans.model}**")
            st.info(ans.answer)

            s = scores_by_model.get(ans.model)
            if s is None:
                if skip_eval:
                    st.caption("Evaluation skipped.")
                continue

            c1, c2, c3 = st.columns(3)
            c1.metric("Faithfulness (RAGAS)",
                      f"{s.faithfulness:.3f}" if s.faithfulness is not None else "—")
            c2.metric("NLI entailment",
                      f"{s.nli_entailment:.3f}" if s.nli_entailment is not None else "—")
            c3.metric("Answer relevancy",
                      f"{s.answer_relevancy:.3f}" if s.answer_relevancy is not None else "—")

            if s.is_hallucination is True:
                st.error("⚠️  Flagged as likely hallucination "
                         f"(faithfulness below {CONFIG.evaluation.faithfulness_hallucination_threshold}).")
            elif s.is_hallucination is False:
                st.success("✅ Answer appears grounded in the retrieved context.")

    # --- 5. Summary table --------------------------------------------------
    if scores_by_model:
        import pandas as pd
        rows = []
        for a in answers:
            s = scores_by_model.get(a.model)
            rows.append({
                "Model": a.model,
                "Faithfulness": f"{s.faithfulness:.3f}" if s and s.faithfulness is not None else "—",
                "NLI Entailment": f"{s.nli_entailment:.3f}" if s and s.nli_entailment is not None else "—",
                "Answer Relevancy": f"{s.answer_relevancy:.3f}" if s and s.answer_relevancy is not None else "—",
                "Hallucination?": "YES" if s and s.is_hallucination else "no",
            })
        st.divider()
        st.subheader("📊 Summary")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Models: Llama-3-8B · Mistral-7B · Phi-3-mini  |  "
    "Evaluation: RAGAS + NLI cross-encoder  |  "
    "Stack: LangChain, FAISS, Streamlit"
)