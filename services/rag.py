"""
services/rag.py

Utilities for building/loading a FAISS index using sentence-transformers embeddings
and running similarity search to support Retrieval-Augmented Generation (RAG).
"""
from pathlib import Path
from typing import List, Tuple
import os
import json
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

EMBED_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBED_DIM = None  # will be set after model loads

_model = None


def _ensure_model():
    global _model, EMBED_DIM
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_NAME)
        EMBED_DIM = _model.get_sentence_embedding_dimension()
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """Return embeddings for a list of texts as a numpy array (n x d)."""
    model = _ensure_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings


def build_faiss_index(docs_dir: str, index_path: str = "faiss.index", metadata_path: str = "faiss_meta.json") -> None:
    """Ingest plaintext files from docs_dir and build a FAISS index saved to index_path.
    Saves simple metadata (list of documents) to metadata_path.
    Supports .txt and .md files.
    """
    p = Path(docs_dir)
    assert p.exists(), f"Docs directory {docs_dir} does not exist"

    texts = []
    metas = []
    for f in sorted(p.rglob("*")):
        if f.suffix.lower() not in (".txt", ".md"):
            continue
        content = f.read_text(encoding="utf-8")
        if not content.strip():
            continue
        texts.append(content)
        metas.append({"path": str(f), "source": f.name})

    if not texts:
        raise RuntimeError("No documents found to index")

    emb = embed_texts(texts)
    d = emb.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(emb.astype(np.float32))
    faiss.write_index(index, index_path)

    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metas, fh, ensure_ascii=False, indent=2)


def load_faiss_index(index_path: str = "faiss.index", metadata_path: str = "faiss_meta.json") -> Tuple[faiss.Index, List[dict]]:
    """Load FAISS index and associated metadata list."""
    if not Path(index_path).exists() or not Path(metadata_path).exists():
        raise RuntimeError("Index or metadata missing. Run scripts/ingest.py to create them.")
    index = faiss.read_index(index_path)
    with open(metadata_path, "r", encoding="utf-8") as fh:
        metas = json.load(fh)
    return index, metas


def search(index: faiss.Index, metas: List[dict], query: str, k: int = 4) -> List[Tuple[dict, float, str]]:
    """Return top-k documents with scores for a query.
    Returns list of tuples: (meta, score, excerpt)
    """
    q_emb = embed_texts([query]).astype(np.float32)
    D, I = index.search(q_emb, k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(metas):
            continue
        meta = metas[idx]
        try:
            text = Path(meta["path"]).read_text(encoding="utf-8")
            excerpt = text[:1000]
        except Exception:
            excerpt = ""
        results.append((meta, float(dist), excerpt))
    return results


def build_prompt_with_docs(history_messages: List[dict], retrieved_docs: List[Tuple[dict, float, str]], user_message: str) -> str:
    """Compose an Anthropic-style prompt by injecting retrieved docs as context before the conversation.
    Returns a string prompt using HUMAN_PROMPT / AI_PROMPT tokens (the caller should add them).
    """
    parts = []
    # Add retrieved documents as a "Context:" section
    if retrieved_docs:
        parts.append("Context:\n")
        for i, (meta, score, excerpt) in enumerate(retrieved_docs, start=1):
            parts.append(f"[{i}] Source: {meta.get('path')}\n")
            parts.append(excerpt.strip() + "\n---\n")

    # Add conversation history
    for m in history_messages:
        role = m.get("role")
        content = m.get("content")
        parts.append(f"{role}: {content}\n")

    parts.append(f"user: {user_message}\n")
    return "\n".join(parts)
