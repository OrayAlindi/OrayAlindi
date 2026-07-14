"""
app_local.py

FastAPI app exposing /chat-local which uses the LocalLLM adapter to generate replies from a local model.
This is an example that mirrors the Anthropic-based /chat endpoint so swapping providers is straightforward.
"""
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker
from services.local_llm import LocalLLM
from dotenv import load_dotenv

load_dotenv()

LOCAL_PROVIDER = os.getenv("LOCAL_LLM_PROVIDER", "ollama")
LOCAL_MODEL = os.getenv("LOCAL_LLM_MODEL", "local-model")

app = FastAPI(title="Personal AI — Local LLM Starter")

# --- simple SQLite memory (reuse same schema as main.py) ---
DATABASE_URL = "sqlite:///./memory.db"
engine = sa.create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
metadata = sa.MetaData()
conversations = sa.Table(
    "conversations",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("role", sa.String, nullable=False),
    sa.Column("content", sa.Text, nullable=False),
    sa.Column("created_at", sa.DateTime, default=datetime.utcnow),
)
metadata.create_all(engine)
SessionLocal = sessionmaker(bind=engine)

class ChatRequest(BaseModel):
    user_message: str

llm = LocalLLM(provider=LOCAL_PROVIDER, model=LOCAL_MODEL)


def save_message(role: str, content: str):
    db = SessionLocal()
    ins = conversations.insert().values(role=role, content=content, created_at=datetime.utcnow())
    db.execute(ins)
    db.commit()
    db.close()


def load_history(limit: int = 20):
    db = SessionLocal()
    q = sa.select(conversations.c.role, conversations.c.content).order_by(conversations.c.id.desc()).limit(limit)
    rows = db.execute(q).fetchall()
    db.close()
    return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

@app.post("/chat-local")
async def chat_local(req: ChatRequest):
    user_msg = req.user_message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")
    save_message("user", user_msg)

    history = load_history(limit=20)
    # build a simple prompt from history
    prompt_parts = []
    for m in history:
        prompt_parts.append(f"{m['role']}: {m['content']}\n")
    prompt_parts.append(f"user: {user_msg}\nassistant:")
    prompt = "\n".join(prompt_parts)

    try:
        assistant_text = llm.generate(prompt, max_tokens=512, temperature=0.2)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    save_message("assistant", assistant_text)
    return {"reply": assistant_text}
