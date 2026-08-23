#!/usr/bin/env python3
"""Convert the demo documents into embeddings and store them in Chroma."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent
DOCUMENT_DIR = ROOT / "knowledge_base"
DATABASE_DIR = ROOT / "vector_db"
COLLECTION_NAME = "medical_demo"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LOCAL_FILES_ONLY = os.environ.get("HF_HUB_OFFLINE") == "1"


def read_chunks() -> list[dict[str, str]]:
    """Read text files and treat each blank-line-separated paragraph as a chunk."""
    chunks: list[dict[str, str]] = []
    for path in sorted(DOCUMENT_DIR.glob("*.txt")):
        paragraphs = path.read_text(encoding="utf-8").split("\n\n")
        title = " ".join(paragraphs[0].split())
        for position, paragraph in enumerate(paragraphs[1:], start=1):
            body = " ".join(paragraph.split())
            if not body or "software demonstration only" in body:
                continue
            # Repeating the title keeps each independently retrieved chunk in context.
            text = f"{title}\n{body}"
            chunk_id = hashlib.sha256(
                f"{path.name}:{position}:{text}".encode()
            ).hexdigest()[:16]
            chunks.append(
                {
                    "id": chunk_id,
                    "text": text,
                    "source": path.name,
                    "position": str(position),
                }
            )
    return chunks


def main() -> None:
    chunks = read_chunks()
    if not chunks:
        raise RuntimeError(f"No .txt documents found in {DOCUMENT_DIR}")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(
        EMBEDDING_MODEL,
        local_files_only=LOCAL_FILES_ONLY,
    )
    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        normalize_embeddings=True,
    ).tolist()

    client = chromadb.PersistentClient(path=str(DATABASE_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {"source": chunk["source"], "position": chunk["position"]}
            for chunk in chunks
        ],
        embeddings=embeddings,
    )
    print(f"Indexed {len(chunks)} chunks in {DATABASE_DIR}")


if __name__ == "__main__":
    main()
