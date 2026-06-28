"""
rag_nodes.py
────────────
Two nodes that handle the RAG layer in the graph:

  intent_check  → LLM decides if question needs knowledge retrieval
  retrieve_node → fetches relevant chunks from ChromaDB

Flow:
  intent_check
      ↓
  knowledge question? → retrieve_node → chat_node
  general question?   → skip          → chat_node

This means RAG only fires when needed — not on every message.
"Hi", "thanks", "how are you" → no retrieval
"What is your refund policy?" → retrieval
"""

import rag_config
from lg_core.agents.state import ChatState
from lg_core.rag.retriever import retrieve


# ══════════════════════════════════════════════════
# NODE 1 — intent_check
# ══════════════════════════════════════════════════
async def intent_check(state: ChatState, llm) -> dict:
    """
    Runs on every user message.
    LLM decides: does this need knowledge retrieval?

    Returns:
      is_knowledge_q = True  → graph routes to retrieve_node
      is_knowledge_q = False → graph skips to chat_node directly

    If RAG is disabled in rag_config → always returns False.
    """

    # RAG disabled — skip intent check entirely
    if not rag_config.RAG_ENABLED:
        return {
            "rag_enabled":    False,
            "is_knowledge_q": False,
            "retrieved_docs": ""
        }

    user_message = state["messages"][-1].content

    prompt = f"""You are a routing assistant. Decide if this message 
needs knowledge retrieval from documents.

Message: "{user_message}"

Answer with ONLY one word:
- "yes" if the message is asking about specific information, 
  facts, policies, features, pricing, or product details
  that would require looking up in a document
- "no" if it is general conversation, greetings, thanks,
  small talk, or questions answerable from chat history

Answer:"""

    try:
        response = await llm.ainvoke(prompt)
        answer   = response.content.strip().lower()
        is_knowledge = "yes" in answer

        return {
            "rag_enabled":    True,
            "is_knowledge_q": is_knowledge,
            "retrieved_docs": ""   # cleared — retrieve_node fills this
        }

    except Exception:
        # Safe fallback — skip retrieval on error
        return {
            "rag_enabled":    True,
            "is_knowledge_q": False,
            "retrieved_docs": ""
        }


# ══════════════════════════════════════════════════
# NODE 2 — retrieve_node
# ══════════════════════════════════════════════════
async def retrieve_node(state: ChatState) -> dict:
    """
    Fetches relevant document chunks from ChromaDB.
    Uses the last user message as the search query.

    Only reached when intent_check returns is_knowledge_q = True.
    No LLM call here — pure vector similarity search.

    Returns retrieved chunks as a single string in state.
    chat_node reads this and injects it into the prompt.
    """

    user_message = state["messages"][-1].content

    # retrieve() handles all guards internally
    # returns "" if vectorstore not ready or RAG disabled
    context = retrieve(user_message)

    return {"retrieved_docs": context}