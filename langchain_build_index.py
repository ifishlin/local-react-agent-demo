#!/usr/bin/env python3
"""Build a separate Chroma index through LangChain components.

Flow / 流程：

    knowledge_base/*.txt
      -> LangChain Document
      -> RecursiveCharacterTextSplitter
      -> HuggingFaceEmbeddings
      -> LangChain Chroma wrapper
      -> langchain_vector_db/

The database is separate from ``vector_db/`` so the manual and LangChain
implementations can be studied and tested side by side.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from build_index import EMBEDDING_MODEL, LOCAL_FILES_ONLY


ROOT = Path(__file__).resolve().parent
DOCUMENT_DIR = ROOT / "knowledge_base"
DATABASE_DIR = ROOT / "langchain_vector_db"
COLLECTION_NAME = "medical_demo_langchain"


def load_and_split_documents():
    """Load every demo text file and split it into retrieval-sized documents."""
    documents = []
    for path in sorted(DOCUMENT_DIR.glob("*.txt")):
        documents.append(
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={"source": path.name},
            )
        )

    if not documents:
        raise RuntimeError(f"No .txt documents found in {DOCUMENT_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=75,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def main() -> None:
    chunks = load_and_split_documents()
    print(f"[index] Loaded and split {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": LOCAL_FILES_ONLY},
        encode_kwargs={"normalize_embeddings": True},
    )
    print(f"[index] Embedding model: {EMBEDDING_MODEL}")

    client = chromadb.PersistentClient(path=str(DATABASE_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    ids = [
        hashlib.sha256(
            f"{chunk.metadata}:{chunk.page_content}".encode()
        ).hexdigest()[:16]
        for chunk in chunks
    ]
    vector_store.add_documents(chunks, ids=ids)
    print(f"[index] Stored {len(chunks)} chunks in {DATABASE_DIR}")


if __name__ == "__main__":
    main()
