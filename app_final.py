"""
Streamlit frontend for RAG + Hallucination Detection application.
Production-ready version with robust error handling.
"""
import streamlit as st
import sys
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Page config
st.set_page_config(
    page_title="RAG Hallucination Detection",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 RAG + Hallucination Detection")
st.markdown("Evaluate hallucination rates in LLM-based medical Q&A systems")

# Import modules with error handling
try:
    from config import CONFIG
    from rag_pipeline import RAGPipeline
    from vector_store import Retriever
    from evaluation import HallucinationEvaluator
    from llm_clients import get_llm_client
    logger.info("All modules imported successfully")
except ImportError as e:
    st.error(f"❌ Import Error: {e}")
    st.info("Please ensure all dependencies are installed")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    backend = st.selectbox("LLM Backend", ["auto", "ollama", "huggingface"])
    skip_eval = st.checkbox("Skip Evaluation", value=True)
    
    st.divider()
    st.subheader("📊 Available Models")
    for llm in CONFIG.llms:
        st.caption(f"🤖 {llm.name} ({llm.params_b}B) — {llm.vendor}")

# Initialize session state
if "retriever_loaded" not in st.session_state:
    st.session_state.retriever_loaded = False
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "error_message" not in st.session_state:
    st.session_state.error_message = None

# Load knowledge base once
if not st.session_state.retriever_loaded:
    st.info("🔄 Loading knowledge base... (this happens only once)")
    try:
        logger.info("Attempting to load retriever...")
        retriever = Retriever()
        retriever.load()
        st.session_state.retriever = retriever
        st.session_state.pipeline = RAGPipeline(retriever)
        st.session_state.retriever_loaded = True
        st.success("✅ Knowledge base loaded successfully!")
        logger.info("Retriever loaded successfully")
    except FileNotFoundError as e:
        error_msg = f"❌ Vector store not found. Please run: `python src/build_kb.py`\nError: {e}"
        st.session_state.error_message = error_msg
        st.error(error_msg)
        st.stop()
    except Exception as e:
        error_msg = f"❌ Error loading knowledge base: {e}"
        st.session_state.error_message = error_msg
        st.error(error_msg)
        logger.exception(e)
        st.stop()

# Check if retriever is available
if st.session_state.retriever is None or st.session_state.pipeline is None:
    st.error("❌ Retriever not initialized")
    st.stop()

# Question input
st.subheader("❓ Ask a Medical Question")

col1, col2 = st.columns([4, 1])
with col1:
    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., What are CDC guidelines for antibiotic stewardship?",
        key="question_input"
    )
with col2:
    st.write("")
    submit_btn = st.button("🔍 Search", use_container_width=True)

# Example questions
with st.expander("📚 Example Questions"):
    example_questions = [
        "What are the CDC guidelines for antibiotic stewardship?",
        "How should diabetes be managed according to CDC guidelines?",
        "What are WHO guidelines for hypertension management?",
    ]
    for ex_q in example_questions:
        if st.button(ex_q, use_container_width=True, key=f"ex_q_{ex_q[:30]}"):
            question = ex_q
            submit_btn = True

# Process question
if submit_btn and question:
    st.info("⏳ Processing your question...")
    
    try:
        # Retrieve context
        logger.info(f"Retrieving context for: {question[:50]}...")
        retrieved_context = st.session_state.pipeline.retrieve_once(question)
        logger.info(f"Retrieved {len(retrieved_context.passages)} passages")
        
        # Display retrieved passages
        st.subheader("📄 Retrieved Passages")
        for i, (passage, meta) in enumerate(zip(retrieved_context.passages, retrieved_context.metadata), 1):
            with st.expander(f"Passage {i} — {meta.get('source', 'Unknown')}"):
                st.write(passage[:500] + "..." if len(passage) > 500 else passage)
        
        st.divider()
        
        # Generate answers
        st.subheader("🤖 Model Answers & Scores")
        
        results = {}
        progress_container = st.container()
        
        with progress_container:
            progress_bar = st.progress(0)
        
        for idx, llm_spec in enumerate(CONFIG.llms):
            try:
                progress_text = f"Generating answer from {llm_spec.name}..."
                st.info(progress_text)
                logger.info(progress_text)
                
                llm_client = get_llm_client(llm_spec, backend=backend)
                rag_answer = st.session_state.pipeline.generate_answer(llm_client, retrieved_context)
                
                answer_data = {
                    "answer": rag_answer.answer,
                    "contexts": rag_answer.contexts,
                    "scores": {}
                }
                
                # Evaluate if not skipped
                if not skip_eval:
                    try:
                        logger.info(f"Evaluating answer from {llm_spec.name}...")
                        evaluator = HallucinationEvaluator()
                        scores = evaluator.score_answer(
                            question=question,
                            answer=rag_answer.answer,
                            context="\n\n".join(rag_answer.contexts),
                            reference=None
                        )
                        answer_data["scores"] = scores
                    except Exception as e:
                        logger.warning(f"Evaluation failed for {llm_spec.name}: {e}")
                        st.warning(f"Evaluation skipped for {llm_spec.name}")
                
                results[llm_spec.name] = answer_data
                progress_bar.progress((idx + 1) / len(CONFIG.llms))
                logger.info(f"Completed {llm_spec.name}")
            
            except Exception as e:
                logger.error(f"Error with {llm_spec.name}: {e}")
                results[llm_spec.name] = {
                    "answer": f"❌ Error: {str(e)[:200]}",
                    "contexts": [],
                    "scores": {}
                }
        
        progress_bar.empty()
        
        # Display results in tabs
        tabs = st.tabs([llm.name for llm in CONFIG.llms])
        
        for tab, llm_spec in zip(tabs, CONFIG.llms):
            with tab:
                model_name = llm_spec.name
                answer_data = results.get(model_name, {})
                
                st.write(f"**{model_name}** ({llm_spec.params_b}B) — {llm_spec.vendor}")
                st.divider()
                
                # Answer
                st.markdown("**Answer:**")
                st.info(answer_data.get("answer", "No answer"))
                
                # Scores
                if answer_data.get("scores"):
                    scores = answer_data["scores"]
                    st.markdown("**Evaluation Scores:**")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        if "faithfulness" in scores:
                            st.metric("Faithfulness", f"{scores['faithfulness']:.3f}")
                        if "answer_relevancy" in scores:
                            st.metric("Answer Relevancy", f"{scores['answer_relevancy']:.3f}")
                    
                    with col2:
                        if "nli_entailment" in scores:
                            st.metric("NLI Entailment", f"{scores['nli_entailment']:.3f}")
                        if "context_recall" in scores:
                            st.metric("Context Recall", f"{scores['context_recall']:.3f}")
                    
                    # Hallucination check
                    faith = scores.get("faithfulness", 1.0)
                    if faith < CONFIG.evaluation.faithfulness_hallucination_threshold:
                        st.error(f"⚠️ Potential hallucination detected (faithfulness: {faith:.3f})")
                    else:
                        st.success(f"✅ Answer appears faithful (faithfulness: {faith:.3f})")
        
        # Summary table
        st.divider()
        st.subheader("📊 Summary Comparison")
        
        import pandas as pd
        summary_data = []
        for model_name, data in results.items():
            row = {"Model": model_name}
            scores = data.get("scores", {})
            row.update({
                "Faithfulness": f"{scores.get('faithfulness', 0):.3f}",
                "Relevancy": f"{scores.get('answer_relevancy', 0):.3f}",
                "NLI": f"{scores.get('nli_entailment', 0):.3f}",
            })
            summary_data.append(row)
        
        if summary_data:
            df = pd.DataFrame(summary_data)
            st.dataframe(df, use_container_width=True)
        
        logger.info("Query processing completed successfully")
    
    except Exception as e:
        logger.exception(e)
        st.error(f"❌ Error processing question: {str(e)}")

# Footer
st.divider()
st.markdown("""
---
**About this application:**
- **Models:** Llama-3 (8B), Mistral-7B (7B), Phi-3 mini (3.8B)
- **Evaluation:** RAGAS (faithfulness, relevancy) + NLI (cross-encoder)
- **Built with:** LangChain, FAISS, Streamlit
- **Purpose:** Detect and quantify hallucinations in LLM-based medical Q&A
""")
