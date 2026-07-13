"""
scripts/ingest.py

Simple script to ingest .txt/.md files under a directory into a FAISS index using sentence-transformers.
Usage:
  python scripts/ingest.py --docs docs/ --index faiss.index --meta faiss_meta.json
"""
import argparse
from services import rag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", required=True, help="Directory containing documents to index")
    parser.add_argument("--index", default="faiss.index", help="Output FAISS index path")
    parser.add_argument("--meta", default="faiss_meta.json", help="Output metadata JSON path")
    args = parser.parse_args()

    print(f"Building FAISS index from {args.docs} -> {args.index}")
    rag.build_faiss_index(args.docs, index_path=args.index, metadata_path=args.meta)
    print("Done")

if __name__ == '__main__':
    main()
