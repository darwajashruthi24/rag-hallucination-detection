"""
Streamlit frontend for RAG + Hallucination Detection application.
Simplified version to avoid context issues.
"""
import streamlit as st
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import CONFIG
from rag_pipeline import RAGPipeline
from vector_store import Retriever
from evaluation import HallucinationEvaluator
from llm_clients import get_llm_client

# Page config
st.set_page_config(
    page_title="RAG Hallucination Detection",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 RAG + Hallucination Detection")
st.markdown("Evaluate hallucination rates in LLM-based medical Q&A systems")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    backend = st.selectbox("LLM Backend", ["auto", "ollama", "huggingface"])
    skip_eval = st.checkbox("Skip Evaluation", value=False)
    
    st.divider()
    st.subheader("📊 Available Models")
    for llm in CONFIG.llms:
        st.caption(f"🤖 {llm.name} ({llm.params_b}B) — {llm.vendor}")

# Initialize session state
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

# Load knowledge base
if st.session_state.retriever is None:
    st.info("Loading knowledge base...")
    try:
        retriever = Retriever()
        retriever.load()
        st.session_state.retriever = retriever
        st.session_state.pipeline = RAGPipeline(retriever)
        st.success("✅ Knowledge base loaded!")
    except Exception as e:
        st.error(f"❌ Error loading knowledge base: {e}")
        st.stop()

# Question input
st.subheader("❓ Ask a Medical Question")
question = st.text_input(
    "Enter your question:",
    placeholder="e.g., What are the CDC guidelines for antibiotic stewardship?",
    key="question_input"
)

# Submit button
if st.button("🔍 Search", use_container_width=True):
    if not question:
        st.warning("Please enter a question")
    else:
        st.info("Processing...")
        
        try:
            # Retrieve context
            retrieved_context = st.session_state.pipeline.retrieve_once(question)
            
            st.subheader("📄 Retrieved Passages")
            for i, (passage, meta) in enumerate(zip(retrieved_context.passages, retrieved_context.metadata), 1):
                with st.expander(f"Passage {i} — {meta.get('source', 'Unknown')}"):
                    st.write(passage)
            
            st.divider()
            
            # Generate answers
            st.subheader("🤖 Model Answers & Scores")
            
            results = {}
            
            for llm_spec in CONFIG.llms:
                try:
                    st.info(f"Generating answer from {llm_spec.name}...")
                    
                    llm_client = get_llm_client(llm_spec, backend=backend)
                    rag_answer = st.session_state.pipeline.generate_answer(llm_client, retrieved_context)
                    
                    answer_data = {
                        "answer": rag_answer.answer,
                        "contexts": rag_answer.contexts,
                        "scores": {}
                    }
                    
                    # Evaluate
                    if not skip_eval:
                        try:
                            evaluator = HallucinationEvaluator()
                            scores = evaluator.score_answer(
                                question=question,
                                answer=rag_answer.answer,
                                context="\n\n".join(rag_answer.contexts),
                                reference=None
                            )
                            answer_data["scores"] = scores
                        except Exception as e:
                            st.warning(f"Evaluation error: {e}")
                    
                    results[llm_spec.name] = answer_data
                
                except Exception as e:
                    results[llm_spec.name] = {
                        "answer": f"Error: {str(e)}",
                        "contexts": [],
                        "scores": {}
                    }
            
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
                    if not skip_eval and answer_data.get("scores"):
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
                            st.error(f"⚠️ Potential hallucination (faithfulness: {faith:.3f})")
                        else:
                            st.success(f"✅ Appears faithful (faithfulness: {faith:.3f})")
            
            # Summary table
            st.divider()
            st.subheader("📊 Summary")
            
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
        
        except Exception as e:
            st.error(f"❌ Error: {e}")

# Footer
st.divider()
st.markdown("""
**About:**
- Powered by open-source LLMs (Llama-3, Mistral-7B, Phi-3)
- Evaluated with RAGAS + NLI cross-encoder
- Built with LangChain, FAISS, and Streamlit
""")
