"""Registry of available RAG backends.

To plug in a new RAG script: write backends/your_backend.py implementing
RAGBackend, then add one line below. The GUI reads this list and never
needs to change.
"""
from backends.minilm_claude import MiniLMClaudeBackend
from backends.minilm_claude_faiss import MiniLMClaudeFaissBackend

AVAILABLE_BACKENDS = [
    MiniLMClaudeBackend,
    MiniLMClaudeFaissBackend,
    # Future backends go here, e.g.:
    # VoyageClaudeBackend,
    # OpenAIBackend,
]