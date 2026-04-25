"""
Simple test to identify app.py issues
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("Testing imports...")
try:
    from config import CONFIG, RESULTS_DIR, KB_DIR
    print("✓ Config loaded")
except Exception as e:
    print(f"✗ Config error: {e}")
    sys.exit(1)

try:
    from rag_pipeline import RAGPipeline
    print("✓ RAG Pipeline loaded")
except Exception as e:
    print(f"✗ RAG Pipeline error: {e}")
    sys.exit(1)

try:
    from vector_store import Retriever
    print("✓ Retriever loaded")
except Exception as e:
    print(f"✗ Retriever error: {e}")
    sys.exit(1)

try:
    from evaluation import HallucinationEvaluator
    print("✓ HallucinationEvaluator loaded")
except Exception as e:
    print(f"✗ HallucinationEvaluator error: {e}")
    sys.exit(1)

try:
    from llm_clients import get_llm_client
    print("✓ LLM clients loaded")
except Exception as e:
    print(f"✗ LLM clients error: {e}")
    sys.exit(1)

print("\nAll modules loaded successfully!")
print(f"Config LLMs: {[llm.name for llm in CONFIG.llms]}")
print(f"Vector store backend: {CONFIG.retrieval.vector_store}")
