"""
loader.py
─────────
Reads RAG_SOURCES from rag_config.py.
Loads each file based on extension.
Returns list of LangChain Document objects.

Supported formats:
  .pdf  → PyPDFLoader
  .md   → TextLoader
  .txt  → TextLoader

To add a new format — add an elif block below.
"""

import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
import rag_config


def load_documents():
    """
    Loads all documents defined in rag_config.RAG_SOURCES.
    Chunks them using RecursiveCharacterTextSplitter.
    Returns list of Document chunks ready for embedding.
    """

    if not rag_config.RAG_ENABLED:
        print("RAG is disabled in rag_config.py — skipping document load")
        return []

    all_docs = []

    for source in rag_config.RAG_SOURCES:
        if not os.path.exists(source):
            print(f"⚠️  File not found — skipping: {source}")
            continue

        ext = os.path.splitext(source)[-1].lower()

        try:
            if ext == ".pdf":
                loader = PyPDFLoader(source)
            elif ext in [".md", ".txt"]:
                loader = TextLoader(source, encoding="utf-8")
            else:
                print(f"⚠️  Unsupported file type — skipping: {source}")
                continue

            docs = loader.load()
            all_docs.extend(docs)
            print(f"✓  Loaded: {source} ({len(docs)} pages/sections)")

        except Exception as e:
            print(f"✗  Failed to load {source}: {e}")

    if not all_docs:
        print("⚠️  No documents loaded — RAG will return empty results")
        return []

    # ── Chunk documents ──
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=rag_config.CHUNK_SIZE,
        chunk_overlap=rag_config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_documents(all_docs)
    print(f"✓  Total chunks created: {len(chunks)}")
    return chunks