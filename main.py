import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker
from anthropic import Anthropic, HUMAN_PROMPT, AI_PROMPT
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-2")

if not ANTHROPIC_API_KEY:
    raise RuntimeError("Set ANTHROPIC_API_KEY environment variable")

client = Anthropic(api_key=ANTHROPIC_API_KEY)

app = FastAPI(title="Personal AI — Anthropic Starter")

# --- simple SQLite memory ---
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
    # return in chronological order
    return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

@app.post("/chat")
async def chat(req: ChatRequest):
    user_msg = req.user_message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")
    save_message("user", user_msg)

    history = load_history(limit=20)

    # Build Anthropic-style prompt from history:
    # Anthropic expects alternating HUMAN_PROMPT / AI_PROMPT tokens.
    prompt_parts = []
    for m in history:
        if m["role"] == "user":
            prompt_parts.append(HUMAN_PROMPT + m["content"] + "\n\n")
        else:
            prompt_parts.append(AI_PROMPT + m["content"] + "\n\n")
    # add current user message and an AI_PROMPT to invite the assistant to respond
    prompt_parts.append(HUMAN_PROMPT + user_msg + "\n\n" + AI_PROMPT)

    prompt = "".join(prompt_parts)

    resp = client.completions.create(
        model=ANTHROPIC_MODEL,
        prompt=prompt,
        max_tokens_to_sample=512,
        temperature=0.2,
    )

    # The SDK returns a dict-like result with a "completion" field
    assistant_text = resp.get("completion", "").strip()
    save_message("assistant", assistant_text)
    return {"reply": assistant_text}
