"""Wraps the existing document_loader / chunker / embedder / vector_store
pipeline (all-MiniLM-L6-v2 embeddings + Claude generation) behind the
RAGBackend interface, so the GUI can drive it.
"""
import os
from pathlib import Path

from anthropic import Anthropic

from backends.base import RAGBackend
from chunker import chunk_text
from document_loader import load_document
from embedder import Embedder
from vector_stores.vector_store import VectorStore

CLAUDE_MODEL = "claude-sonnet-4-6"


class MiniLMClaudeBackend(RAGBackend):
    name = "MiniLM (local) + Claude"

    def __init__(self, index_path: str = "index.pkl"):
        self.index_path = index_path
        self._embedder: Embedder | None = None
        self._store: VectorStore | None = None

    def _get_embedder(self) -> Embedder:
        # Lazy-loaded: model only loads into memory once the user actually
        # ingests or queries, not when the GUI starts up.
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    def get_settings_schema(self) -> dict:
        return {
            "chunk_size": {"type": "int", "default": 200},
            "overlap": {"type": "int", "default": 20},
        }

    def ingest(self, file_path: str, chunk_size: int = 200, overlap: int = 20) -> str:
        text = load_document(file_path)
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError(
                f"No extractable text found in {Path(file_path).name}. "
                "If this is a scanned/image PDF with no text layer, it needs OCR first."
            )

        embedder = self._get_embedder()
        vectors = embedder.embed(chunks)

        store = VectorStore()
        store.add(vectors, chunks)
        store.save(self.index_path)
        self._store = store

        return f"{Path(file_path).name}: {len(text)} chars -> {len(chunks)} chunks indexed"

    def is_ready(self) -> bool:
        return self._store is not None or Path(self.index_path).exists()

    def query(self, question: str, top_k: int = 4) -> dict:
        store = self._store
        if store is None:
            store = VectorStore()
            store.load(self.index_path)
            self._store = store

        embedder = self._get_embedder()
        query_vector = embedder.embed([question])[0]
        results = store.search(query_vector, top_k=top_k)

        context = "\n\n---\n\n".join(chunk for chunk, _score in results)
        answer = self._ask_claude(question, context)
        return {"chunks": results, "answer": answer}

    def _ask_claude(self, question: str, context: str) -> str:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return "ERROR: ANTHROPIC_API_KEY not set (check your .env file)."

        client = Anthropic(api_key=api_key)
        prompt = (
            "Answer the question using only the context below. "
            "If the context doesn't contain the answer, say so explicitly.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text