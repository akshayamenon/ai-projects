"""
vectorstore.py
──────────────
Sets up ChromaDB as the local vector store.
Embeddings are generated using nomic-embed-text via Ollama.

Called once at server startup:
  - Loads documents via loader.py
  - Embeds them using nomic-embed-text
  - Stores in local ChromaDB folder (./chroma_db)

On restart:
  - If chroma_db folder exists → loads existing embeddings
  - If chroma_db folder deleted → re-embeds from scratch

To force re-embedding:
  rm -rf ./chroma_db
  restart server
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import rag_config
from lg_core.rag.loader import load_documents

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# Global vectorstore — built once at startup
_vectorstore: Chroma = None


def get_embedding_model():
    """
    Returns OllamaEmbeddings using nomic-embed-text.
    nomic-embed-text is already on your machine.
    Runs locally — no external API calls.
    """
    return OllamaEmbeddings(
        model=rag_config.EMBEDDING_MODEL,
        base_url=rag_config.EMBEDDING_URL,
    )


def init_vectorstore():
    """
    Called once at server startup.
    Builds or loads ChromaDB vector store.

    Flow:
      chroma_db exists? → load existing vectors (fast)
      chroma_db missing? → embed documents + create (slow first time)
    """
    global _vectorstore

    if not rag_config.RAG_ENABLED:
        print("RAG disabled — skipping vectorstore init")
        return

    embeddings = get_embedding_model()

    # ── Load existing vectorstore if it exists ──
    if os.path.exists(rag_config.CHROMA_DIR):
        print(f"✓  Loading existing vectorstore from {rag_config.CHROMA_DIR}")
        _vectorstore = Chroma(
            persist_directory=rag_config.CHROMA_DIR,
            embedding_function=embeddings,
            collection_name=rag_config.COLLECTION_NAME,
        )
        count = _vectorstore._collection.count()
        print(f"✓  Vectorstore loaded — {count} chunks ready")
        return

    # ── First time — load docs + embed + store ──
    print("⚙️  First run — loading and embedding documents...")
    chunks = load_documents()

    if not chunks:
        print("⚠️  No chunks to embed — vectorstore not created")
        return

    print(f"⚙️  Embedding {len(chunks)} chunks using {rag_config.EMBEDDING_MODEL}...")

    _vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=rag_config.CHROMA_DIR,
        collection_name=rag_config.COLLECTION_NAME,
    )

    print(f"✓  Vectorstore created — {len(chunks)} chunks stored in {rag_config.CHROMA_DIR}")


def get_vectorstore() -> Chroma:
    """Returns the global vectorstore. Used by retriever.py"""
    return _vectorstore