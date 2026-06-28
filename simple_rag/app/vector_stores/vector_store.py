"""In-memory vector store with cosine similarity search.

No external vector DB needed at this scale (a few thousand chunks) — a
normalized numpy matrix + dot product gives exact cosine similarity and
is fast enough for a single-document RAG project.
"""
import pickle
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self):
        self.vectors: np.ndarray | None = None  # shape (n_chunks, dim), L2-normalized
        self.chunks: list[str] = []

    def add(self, vectors: np.ndarray, chunks: list[str]) -> None:
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list[tuple[str, float]]:
        if self.vectors is None or not self.chunks:
            return []
        query_vector = query_vector / np.linalg.norm(query_vector)
        scores = self.vectors @ query_vector  # cosine similarity, vectors already normalized
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_indices]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"vectors": self.vectors, "chunks": self.chunks}, f)

    def load(self, path: str) -> None:
        if not Path(path).exists():
            raise FileNotFoundError(f"No index at {path}. Run `ingest` first.")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.vectors = data["vectors"]
        self.chunks = data["chunks"]