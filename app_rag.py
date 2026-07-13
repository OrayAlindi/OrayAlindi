"""
app_rag.py

FastAPI app exposing /chat-rag which performs retrieval from FAISS then calls Anthropic (Claude) to generate an answer.
"""
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from anthropic import Anthropic, HUMAN_PROMPT, AI_PROMPT
from services import rag

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-2")
INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss.index")
META_PATH = os.getenv("FAISS_META_PATH", "faiss_meta.json")

if not ANTHROPIC_API_KEY:
    raise RuntimeError("Set ANTHROPIC_API_KEY environment variable")

client = Anthropic(api_key=ANTHROPIC_API_KEY)

app = FastAPI(title="Personal AI — RAG (FAISS)")

# Load index at startup
index = None
metas = []
try:
    index, metas = rag.load_faiss_index(INDEX_PATH, META_PATH)
except Exception as e:
    # Index may not exist yet; ingestion step is required before /chat-rag will work
    index = None
    metas = []

class ChatRequest(BaseModel):
    user_message: str

@app.post("/chat-rag")
async def chat_rag(req: ChatRequest):
    user_msg = req.user_message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")

    # simple local history load (no long-term memory here)
    history = []

    if index is None:
        raise HTTPException(status_code=500, detail="FAISS index not found. Run scripts/ingest.py first.")

    retrieved = rag.search(index, metas, user_msg, k=4)
    # Build Anthropic prompt with retrieved docs
    prompt_context = rag.build_prompt_with_docs(history, retrieved, user_msg)

    # Wrap context using Anthropic tokens
    full_prompt = HUMAN_PROMPT + prompt_context + "\n\n" + AI_PROMPT

    resp = client.completions.create(
        model=ANTHROPIC_MODEL,
        prompt=full_prompt,
        max_tokens_to_sample=512,
        temperature=0.2,
    )
    assistant_text = resp.get("completion", "").strip()
    return {"reply": assistant_text, "retrieved": [r[0] for r in retrieved]}
