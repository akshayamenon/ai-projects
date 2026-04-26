"""
core_agent.py
─────────────
Pure LangGraph logic. No FastAPI. No HTTP.
This is the brain — import it anywhere.

Graph topology:
  __start__ → chat_node → __end__

State accumulates messages across turns via
Annotated[list, operator.add] — the key to memory.
"""

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated
import operator

from app.core.config import settings


# ════════════════════════════════════════
# 1. STATE
# ════════════════════════════════════════
class ChatState(TypedDict):
    """
    Shared state across all nodes.

    messages: Annotated[list, operator.add]
      → operator.add means each node APPENDS to the list
      → never overwrites — this is how history accumulates
      → LangGraph handles the merge automatically
    """
    messages: Annotated[list, operator.add]


# ════════════════════════════════════════
# 2. LLM
# ════════════════════════════════════════
def get_llm() -> ChatOllama:
    """
    Returns a ChatOllama instance pointing at local Ollama server.
    Swap this for ChatOpenAI / ChatAnthropic in production.
    """
    return ChatOllama(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.OLLAMA_MODEL,
        temperature=settings.OLLAMA_TEMPERATURE,
    )


# ════════════════════════════════════════
# 3. NODES
# ════════════════════════════════════════
def chat_node(state: ChatState) -> dict:
    """
    The only node in this graph.

    Receives:  state["messages"] — full conversation history
    Returns:   {"messages": [ai_response]} — appended to history

    Why send the full history every time?
    → The LLM is stateless. It has no memory on its own.
    → We recreate context by sending all past messages on every call.
    → LangGraph + checkpointer handles loading that history.
    """
    llm = get_llm()

    # System prompt prepended to every call
    system = SystemMessage(
        content=(
            "You are a helpful, concise customer support assistant. "
            "Be friendly. Never make up information you don't know."
        )
    )

    # Full history: [system] + all past messages
    full_context = [system] + state["messages"]

    response = llm.invoke(full_context)
    return {"messages": [response]}


# ════════════════════════════════════════
# 4. GRAPH
# ════════════════════════════════════════
def build_graph():
    """
    Constructs and compiles the LangGraph StateGraph.

    Graph:  __start__ → chat_node → __end__

    Checkpointer is attached at compile time.
    It saves state after every node execution.
    thread_id in config determines which conversation to load/save.
    """
    graph = StateGraph(ChatState)

    # Register nodes
    graph.add_node("chat", chat_node)

    # Wire edges
    graph.set_entry_point("chat")
    graph.add_edge("chat", END)

    # Checkpointer — swap for PostgresSaver in production
    memory = MemorySaver()

    return graph.compile(checkpointer=memory)


# ════════════════════════════════════════
# 5. SINGLETON — one graph instance per server
# ════════════════════════════════════════
# Built once at import time, reused on every request.
# Do NOT rebuild on every API call — expensive.
graph_app = build_graph()