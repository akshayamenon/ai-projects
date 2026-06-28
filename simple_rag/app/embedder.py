"""Generate embeddings locally.

Anthropic has no embeddings endpoint, so embedding generation runs locally
with a small open-source model (free, offline, no API key needed). Claude
is used only for the final generation step in rag.py.
"""
import numpy as np
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "all-MiniLM-L6-v2"  # 384-dim, small, fast on CPU


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)