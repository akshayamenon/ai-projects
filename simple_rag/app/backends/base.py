"""Interface every RAG variant must implement to plug into the GUI.

To add a new RAG script later: create a new file in backends/, subclass
RAGBackend, implement the 4 methods below, register it in backends/__init__.py.
The GUI never changes.
"""
from abc import ABC, abstractmethod


class RAGBackend(ABC):
    """One concrete RAG pipeline (a specific embedder/chunker/LLM combo)."""

    name: str = "Unnamed Backend"  # shown in the GUI dropdown

    @abstractmethod
    def ingest(self, file_path: str, **kwargs) -> str:
        """Load + chunk + embed + index a document.

        Returns a short status string for the GUI log (e.g. chunk count).
        """
        raise NotImplementedError

    @abstractmethod
    def query(self, question: str, top_k: int = 4) -> dict:
        """Run retrieval + generation for one question.

        Returns: {"chunks": [(text, score), ...], "answer": str}
        """
        raise NotImplementedError

    @abstractmethod
    def is_ready(self) -> bool:
        """Whether an index has been built and queries can run."""
        raise NotImplementedError

    def get_settings_schema(self) -> dict:
        """Optional. Settings this backend exposes to the GUI as input fields.

        Returns: {"setting_name": {"type": "int"|"str", "default": value}}
        Override in subclasses that have tunable params (chunk_size, etc).
        """
        return {}