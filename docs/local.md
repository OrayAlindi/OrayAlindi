# Local-only setup

This branch adds a minimal adapter to use a local model runtime (default: Ollama) and an example FastAPI app.

Usage (Ollama)
1. Install and run the Ollama runtime locally (see https://ollama.com for installation instructions).
2. Start a model you want to use, for example:
   ollama pull your-model-name
3. Set environment variables in .env or the shell:
   LOCAL_LLM_PROVIDER=ollama
   LOCAL_LLM_MODEL=your-model-name
   OLLAMA_API_URL=http://localhost:11434/api/generate
4. Run the app:
   uvicorn app_local:app --reload
5. Call the endpoint:
   curl -X POST "http://localhost:8000/chat-local" -H "Content-Type: application/json" -d '{"user_message":"Hello local model"}'

Notes
- If you prefer Hugging Face transformers locally, set LOCAL_LLM_PROVIDER=hf and LOCAL_LLM_MODEL to a local model id and install transformers.
- The adapter is intentionally lightweight; if your local runtime uses a different API shape, edit services/local_llm.py accordingly.
