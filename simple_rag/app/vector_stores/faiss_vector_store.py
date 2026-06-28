"""Vector store using FAISS's HNSW index instead of brute-force search.

Same public interface as vector_store.VectorStore (add/search/save/load),
so it's a drop-in swap inside a backend — the rest of the pipeline
(chunker, embedder, the RAGBackend contract) doesn't change at all.

HNSW (Hierarchical Navigable Small World): a multi-layer graph where
each vector is linked to a small set of nearby vectors. Search walks
the graph greedily from sparse top layers down to the dense bottom
layer, checking a small fraction of vectors instead of all of them —
O(log n) instead of O(n). Approximate: can occasionally miss the true
single best match in favor of a very close second-best, in exchange
for large speed gains at scale.
"""
import pickle
from pathlib import Path

import faiss
import numpy as np


class FaissVectorStore:
    def __init__(self, dim: int = 384, M: int = 32):
        """
        dim: embedding dimension (384 for all-MiniLM-L6-v2)
        M: number of graph connections per node. Higher M = better
           recall, more memory. 16-64 is the typical production range.
        """
        self.dim = dim
        # METRIC_INNER_PRODUCT, not the default L2 — with L2-normalized
        # vectors, inner product == cosine similarity. Using the default
        # would silently return L2 distance instead (lower = closer, and
        # on a totally different scale than the cosine scores elsewhere
        # in this project).
        self.index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
        self.chunks: list[str] = []

    def add(self, vectors: np.ndarray, chunks: list[str]) -> None:
        vectors = vectors.astype("float32")
        faiss.normalize_L2(vectors)  # so inner product == cosine similarity
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list[tuple[str, float]]:
        if self.index.ntotal == 0:
            return []
        query_vector = query_vector.astype("float32").reshape(1, -1)
        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(query_vector, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS pads with -1 if fewer than top_k matches exist
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def save(self, path: str) -> None:
        faiss.write_index(self.index, path + ".faiss")
        with open(path + ".meta", "wb") as f:
            pickle.dump({"chunks": self.chunks, "dim": self.dim}, f)

    def load(self, path: str) -> None:
        if not Path(path + ".faiss").exists():
            raise FileNotFoundError(f"No index at {path}.faiss. Run ingest first.")
        self.index = faiss.read_index(path + ".faiss")
        with open(path + ".meta", "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.dim = data["dim"]