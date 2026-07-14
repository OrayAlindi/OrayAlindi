"""
services/local_llm.py

A small adapter to call a local LLM runtime. By default it attempts to call an Ollama HTTP endpoint
at http://localhost:11434/api/generate. If you prefer Hugging Face local models, set LOCAL_LLM_PROVIDER=hf
and LOCAL_LLM_MODEL to a model name available locally.

This adapter is intentionally defensive: if the local provider isn't reachable it raises a clear error
with next steps in the message.
"""
import os
from typing import Optional

LOCAL_PROVIDER = os.getenv("LOCAL_LLM_PROVIDER", "ollama")
LOCAL_MODEL = os.getenv("LOCAL_LLM_MODEL", "local-model")


class LocalLLM:
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        self.provider = provider or LOCAL_PROVIDER
        self.model = model or LOCAL_MODEL

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
        if self.provider == "ollama":
            # Try calling a local Ollama HTTP endpoint. If your Ollama runtime uses a different API,
            # update this code or run the server/CLI as documented in docs/local.md
            try:
                import requests
                api_url = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
                payload = {
                    "model": self.model,
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                resp = requests.post(api_url, json=payload, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                # Many local runtimes return different shapes. Try a few common keys:
                if isinstance(data, dict):
                    for k in ("generated_text", "completion", "text", "output"):
                        if k in data:
                            return data[k]
                    # if 'choices' style
                    if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
                        c = data["choices"][0]
                        return c.get("text") or c.get("message") or str(c)
                return str(data)
            except Exception as e:
                raise RuntimeError(
                    "Failed to call Ollama endpoint at http://localhost:11434. Make sure Ollama is running and the API URL is correct. "
                    f"Original error: {e}"
                )
        elif self.provider == "hf":
            # Use Hugging Face transformers locally (requires transformers and a model downloaded locally)
            try:
                from transformers import pipeline
                gen = pipeline("text-generation", model=self.model)
                out = gen(prompt, max_new_tokens=max_tokens)
                if isinstance(out, list) and out:
                    return out[0].get("generated_text", str(out[0]))
                return str(out)
            except Exception as e:
                raise RuntimeError("Failed to run local HF model. Ensure transformers is installed and the model is available locally. " + str(e))
        else:
            raise NotImplementedError(f"Local provider '{self.provider}' is not supported. Set LOCAL_LLM_PROVIDER to 'ollama' or 'hf'.")
