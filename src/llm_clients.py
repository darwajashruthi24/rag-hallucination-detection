"""
LLM client abstraction.

Every model under test is wrapped in a common interface:

    client = get_llm_client(llm_spec)
    answer = client.generate(system_prompt, user_prompt)

Two backends are supported: Ollama (preferred, local inference) and
HuggingFace Inference API (fallback when Ollama is unavailable).
"""
from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Optional

import requests

from config import CONFIG, LLMSpec

logger = logging.getLogger(__name__)

# Suppress noisy urllib3 warnings
logging.getLogger("urllib3").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------
class LLMClient(ABC):
    def __init__(self, spec: LLMSpec) -> None:
        self.spec = spec

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------
class OllamaClient(LLMClient):
    """Client that talks to a local Ollama server at http://localhost:11434."""

    def __init__(self, spec: LLMSpec, host: str = "http://localhost:11434") -> None:
        super().__init__(spec)
        self.host = host.rstrip("/")
        self.available = False
        self._check_availability()

    def _check_availability(self) -> None:
        """Check if Ollama server is reachable."""
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=3)
            resp.raise_for_status()
            self.available = True
            logger.info(f"Ollama available at {self.host}")
        except Exception as exc:
            self.available = False
            logger.warning(f"Ollama unavailable at {self.host}: {exc}")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self.available:
            raise RuntimeError(
                f"Ollama server not available at {self.host}. "
                "Please start Ollama: https://ollama.com"
            )
        
        gen = CONFIG.generation
        payload = {
            "model": self.spec.ollama_tag,
            "prompt": user_prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": gen.temperature,
                "top_p": gen.top_p,
                "num_predict": gen.max_new_tokens,
                "seed": gen.seed,
            },
        }
        
        try:
            resp = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=300
            )
            resp.raise_for_status()
            data = resp.json()
            
            if "response" in data:
                return data["response"].strip()
            elif "result" in data:
                return data["result"].strip()
            else:
                logger.warning(f"Unexpected Ollama response: {data}")
                return str(data).strip()
        
        except requests.exceptions.Timeout:
            raise RuntimeError(f"Ollama request timed out after 300s")
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(f"Failed to connect to Ollama at {self.host}: {e}")
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            raise


# ---------------------------------------------------------------------------
# HuggingFace Inference API backend (fallback)
# ---------------------------------------------------------------------------
class HuggingFaceClient(LLMClient):
    """Free-tier HF Inference API (requires HF_TOKEN env var)."""

    def __init__(self, spec: LLMSpec, token: Optional[str] = None) -> None:
        super().__init__(spec)
        self.token = token or os.getenv("HF_TOKEN")
        if not self.token:
            logger.warning(
                "HF_TOKEN not set. HuggingFace backend will not work. "
                "Set it: export HF_TOKEN=hf_..."
            )
        self.url = f"https://api-inference.huggingface.co/models/{spec.hf_repo}"
        self.max_retries = 3
        self.retry_delay = 2

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self.token:
            raise RuntimeError(
                "HuggingFace backend requires HF_TOKEN environment variable. "
                "Get a token from https://huggingface.co/settings/tokens"
            )
        
        gen = CONFIG.generation
        prompt = f"<|system|>\n{system_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>\n"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "temperature": gen.temperature,
                "top_p": gen.top_p,
                "max_new_tokens": gen.max_new_tokens,
                "return_full_text": False,
            },
        }
        
        headers = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "RAG-Hallucination-Detection",
        }
        
        # Retry logic for API failures
        last_error = None
        for attempt in range(self.max_retries):
            try:
                logger.info(f"HF request (attempt {attempt + 1}/{self.max_retries}): {self.spec.hf_repo}")
                resp = requests.post(
                    self.url,
                    headers=headers,
                    json=payload,
                    timeout=120
                )
                
                # Handle different response codes
                if resp.status_code == 403:
                    raise RuntimeError(
                        "Invalid HF_TOKEN or model access denied. "
                        "Check https://huggingface.co/settings/tokens"
                    )
                elif resp.status_code == 404:
                    raise RuntimeError(
                        f"Model {self.spec.hf_repo} not found on HuggingFace. "
                        "Check the repo name."
                    )
                elif resp.status_code == 429:
                    # Rate limit - retry with backoff
                    wait_time = self.retry_delay * (2 ** attempt)
                    logger.warning(f"Rate limited. Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                    continue
                elif resp.status_code == 500:
                    # Server error - retry
                    logger.warning("HF server error. Retrying...")
                    time.sleep(self.retry_delay)
                    continue
                
                resp.raise_for_status()
                
                # Parse response
                data = resp.json()
                
                if isinstance(data, list) and len(data) > 0:
                    item = data[0]
                    if isinstance(item, dict):
                        if "generated_text" in item:
                            return item["generated_text"].strip()
                        elif "text" in item:
                            return item["text"].strip()
                elif isinstance(data, dict):
                    if "generated_text" in data:
                        return data["generated_text"].strip()
                    elif "text" in data:
                        return data["text"].strip()
                    elif "error" in data:
                        raise RuntimeError(f"HF API Error: {data['error']}")
                
                logger.warning(f"Unexpected HF response format: {data}")
                return str(data).strip()
            
            except requests.exceptions.Timeout:
                last_error = RuntimeError("HuggingFace request timed out after 120s")
                logger.warning(f"Timeout. Retrying... ({attempt + 1}/{self.max_retries})")
                time.sleep(self.retry_delay)
            
            except requests.exceptions.ConnectionError as e:
                last_error = RuntimeError(f"Failed to connect to HuggingFace API: {e}")
                logger.warning(f"Connection error. Retrying... ({attempt + 1}/{self.max_retries})")
                time.sleep(self.retry_delay)
            
            except Exception as e:
                if isinstance(e, RuntimeError):
                    raise
                last_error = e
                logger.error(f"HF generation error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
        
        if last_error:
            raise last_error
        raise RuntimeError("HuggingFace generation failed after all retries")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def get_llm_client(spec: LLMSpec, backend: str = "auto") -> LLMClient:
    """Return the right client for a model spec.

    backend="auto"  → try Ollama first, fall back to HuggingFace.
    backend="ollama" or "huggingface" forces a specific backend.
    
    Raises:
        RuntimeError: If the requested backend is unavailable.
    """
    if backend == "ollama":
        client = OllamaClient(spec)
        if not client.available:
            raise RuntimeError(
                f"Ollama backend requested but not available at {client.host}. "
                "Please start Ollama: https://ollama.com"
            )
        return client
    
    if backend == "huggingface":
        return HuggingFaceClient(spec)
    
    # auto: try Ollama first, fall back to HuggingFace
    try:
        client = OllamaClient(spec)
        if client.available:
            logger.info(f"Using Ollama backend for {spec.name}")
            return client
    except Exception as e:
        logger.debug(f"Ollama setup failed: {e}")
    
    try:
        logger.info(f"Falling back to HuggingFace backend for {spec.name}")
        return HuggingFaceClient(spec)
    except Exception as e:
        logger.error(f"Both backends failed: {e}")
        raise RuntimeError(
            "No LLM backend available. "
            "Please either:\n"
            "1. Start Ollama: https://ollama.com\n"
            "2. Set HF_TOKEN: export HF_TOKEN=hf_..."
        )
