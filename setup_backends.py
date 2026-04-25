"""
Setup and test both LLM backends (Ollama and HuggingFace).
Run this to diagnose and configure your LLM backends.
"""
import os
import sys
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import CONFIG

print("=" * 70)
print("RAG Hallucination Detection - LLM Backend Setup & Test")
print("=" * 70)

# Test Ollama
print("\n1️⃣  OLLAMA BACKEND")
print("-" * 70)
ollama_url = "http://localhost:11434"
try:
    resp = requests.get(f"{ollama_url}/api/tags", timeout=3)
    resp.raise_for_status()
    models = resp.json().get("models", [])
    print(f"✅ Ollama is running at {ollama_url}")
    print(f"   Available models: {len(models)}")
    
    required_models = [llm.ollama_tag for llm in CONFIG.llms]
    for model in required_models:
        found = any(m.get("name", "").startswith(model.split(":")[0]) for m in models)
        status = "✅" if found else "❌"
        print(f"   {status} {model}")
    
    if not all(any(m.get("name", "").startswith(model.split(":")[0]) for m in models) for model in required_models):
        print("\n   📥 Pull missing models:")
        for model in required_models:
            print(f"      ollama pull {model}")
except requests.exceptions.ConnectionError:
    print(f"❌ Ollama not running at {ollama_url}")
    print("\n   📥 Setup Ollama:")
    print("      1. Install from https://ollama.com")
    print("      2. Start: ollama serve")
    print("      3. In another terminal, pull models:")
    for llm in CONFIG.llms:
        print(f"         ollama pull {llm.ollama_tag}")
except Exception as e:
    print(f"❌ Error checking Ollama: {e}")

# Test HuggingFace
print("\n2️⃣  HUGGINGFACE BACKEND")
print("-" * 70)
hf_token = os.getenv("HF_TOKEN")

if not hf_token:
    print("❌ HF_TOKEN environment variable not set")
    print("\n   🔑 Setup HuggingFace:")
    print("      1. Get token from https://huggingface.co/settings/tokens")
    print("      2. Set environment variable:")
    print("         Windows: set HF_TOKEN=hf_...")
    print("         Linux/Mac: export HF_TOKEN=hf_...")
    print("      3. Verify: echo $HF_TOKEN (or echo %HF_TOKEN% on Windows)")
else:
    print(f"✅ HF_TOKEN is set (token length: {len(hf_token)})")
    
    # Test connection
    try:
        headers = {"Authorization": f"Bearer {hf_token}"}
        resp = requests.get("https://api-inference.huggingface.co/models/gpt2", 
                          headers=headers, timeout=5)
        if resp.status_code == 401:
            print("❌ Invalid HF_TOKEN (unauthorized)")
        elif resp.status_code == 403:
            print("❌ HF_TOKEN valid but model access denied")
        else:
            print("✅ HuggingFace API connection successful")
            print(f"   Available models to use:")
            for llm in CONFIG.llms:
                print(f"      - {llm.hf_repo}")
    except requests.exceptions.Timeout:
        print("⚠️  HuggingFace API timeout (may be due to slow connection)")
    except requests.exceptions.ConnectionError:
        print("❌ Cannot reach HuggingFace API")
    except Exception as e:
        print(f"⚠️  Error testing HuggingFace: {e}")

# Summary
print("\n" + "=" * 70)
print("SUMMARY & RECOMMENDATIONS")
print("=" * 70)

ollama_available = False
try:
    resp = requests.get(f"{ollama_url}/api/tags", timeout=2)
    ollama_available = resp.status_code == 200
except:
    pass

hf_available = bool(hf_token)

print("\nCurrent status:")
print(f"  Ollama:     {'✅ Available' if ollama_available else '❌ Not available'}")
print(f"  HuggingFace: {'✅ Available' if hf_available else '❌ Not available'}")

if ollama_available and hf_available:
    print("\n✨ Both backends are ready! Use --backend=auto to use whichever is available.")
elif ollama_available:
    print("\n✨ Ollama is ready. Use --backend=ollama")
    print("   To enable HuggingFace fallback, set HF_TOKEN.")
elif hf_available:
    print("\n✨ HuggingFace is ready. Use --backend=huggingface")
    print("   For faster local inference, install Ollama.")
else:
    print("\n⚠️  No backends available! Please set up at least one:")
    print("   1. Option A: Start Ollama (recommended for local use)")
    print("   2. Option B: Set HF_TOKEN (for cloud-based inference)")

print("\n" + "=" * 70)
