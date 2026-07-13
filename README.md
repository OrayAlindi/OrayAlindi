# Personal AI — Anthropic (Claude) Starter Template

What this does
- Simple FastAPI-based assistant that talks to Anthropic (Claude) via the official Python client.
- Stores conversation history locally (SQLite).
- Example endpoint: POST /chat with JSON { "user_message": "..." }.

Requirements
- Python 3.10+
- Set environment variable ANTHROPIC_API_KEY
- Optionally set ANTHROPIC_MODEL (defaults to `claude-2`).

Quickstart
1. pip install -r requirements.txt
2. export ANTHROPIC_API_KEY="sk-..."
3. export ANTHROPIC_MODEL="claude-2"  # optional
4. uvicorn main:app --reload
5. curl -X POST "http://localhost:8000/chat" -H "Content-Type: application/json" -d '{"user_message":"Hello"}'

Notes
- Replace Anthropic usage with another provider or a local model if desired.
- Add a vector DB (FAISS, Milvus, Pinecone, Weaviate) and document ingestion for RAG.
- Implement structured memory, tools (calendar, email), and moderation for production use.
