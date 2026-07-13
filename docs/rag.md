# Retrieval-Augmented Generation (RAG)

This branch adds a simple FAISS-based RAG pipeline using sentence-transformers.

How to use

1. Create a docs/ directory and place plain-text (.txt) or Markdown (.md) files there.
2. Install requirements (preferably inside a virtualenv):
   pip install -r requirements.txt
3. Build the FAISS index:
   python scripts/ingest.py --docs docs/ --index faiss.index --meta faiss_meta.json
4. Run the RAG app:
   export ANTHROPIC_API_KEY="your_key"
   uvicorn app_rag:app --reload
5. Call the endpoint:
   curl -X POST "http://localhost:8000/chat-rag" -H "Content-Type: application/json" -d '{"user_message":"Explain topic X"}'

Notes
- For PDF ingestion, extend scripts/ingest.py to convert PDF to text (e.g., using pdfminer.six or pypdf).
- You can swap embedding model by setting EMBEDDING_MODEL environment variable (defaults to all-MiniLM-L6-v2).
