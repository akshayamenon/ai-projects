"""
state.py
────────
Updated state for the chatbot with RAG support.

New fields added:
  - rag_enabled    → whether RAG is active for this session
  - retrieved_docs → chunks fetched from vector store
  - is_knowledge_q → did intent check flag this as a knowledge question
"""

from typing import TypedDict, Annotated, Optional
import operator


class ChatState(TypedDict):

    # ── Conversation history ──
    # Annotated[list, operator.add] → each node APPENDS
    # never overwrites — this is how history accumulates
    messages: Annotated[list, operator.add]

    # ── RAG fields ──
    rag_enabled:    bool        # loaded from rag_config.RAG_ENABLED
    is_knowledge_q: bool        # True → retrieve, False → skip
    retrieved_docs: str         # top-k chunks joined as string