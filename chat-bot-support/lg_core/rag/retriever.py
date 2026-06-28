"""
retriever.py
────────────
Handles similarity search against ChromaDB.

Called by rag_nodes.py during the retrieve step.
Returns top-k most relevant chunks as a single string
ready to be injected into the LLM prompt.

TOP_K is controlled by rag_config.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import rag_config
from lg_core.rag.vectorstore import get_vectorstore


def retrieve(query: str) -> str:
    """
    Searches ChromaDB for chunks relevant to the query.

    Returns:
      - String of top-k chunks joined together
      - Empty string if RAG disabled or vectorstore not ready

    The returned string is injected into the LLM prompt
    as context — exactly like standard RAG.
    """

    vectorstore = get_vectorstore()

    # ── Guards ──
    if not rag_config.RAG_ENABLED:
        return ""

    if vectorstore is None:
        print("⚠️  Vectorstore not initialised — skipping retrieval")
        return ""

    try:
        # similarity_search returns list of Document objects
        docs = vectorstore.similarity_search(
            query=query,
            k=rag_config.TOP_K
        )

        if not docs:
            return ""

        # Join chunks into a single context string
        # Each chunk separated by a divider for clarity
        context = "\n\n---\n\n".join([doc.page_content for doc in docs])

        print(f"✓  Retrieved {len(docs)} chunks for query: '{query[:50]}...'")
        return context

    except Exception as e:
        print(f"✗  Retrieval failed: {e}")
        return ""