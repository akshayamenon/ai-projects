"""
core_agent.py
─────────────
Updated LangGraph graph — wires RAG nodes into the chatbot flow.

Old graph:
  __start__ → chat_node → __end__

New graph:
  __start__ → intent_check → retrieve_node (if knowledge question)
                    ↓                ↓
                chat_node ←─────────┘
                    ↓
               __end__

LLM is now loaded from llm_config.py
Supports both vLLM and Ollama via LLM_PROVIDER setting.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from lg_core.agents.state import ChatState
from lg_core.nodes.rag_nodes import intent_check, retrieve_node

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import rag_config
import llm_config


# ════════════════════════════════════════
# LLM — loads from llm_config.py
# ════════════════════════════════════════
def get_llm() -> ChatOpenAI:
    """
    Builds LLM client based on llm_config.LLM_PROVIDER.

    "vllm"   → points to local vLLM server (Qwen2.5-3B)
    "ollama" → points to local Ollama server (llama3.2)

    Both use OpenAI-compatible API — code is identical.
    Only the base_url changes.
    """
    if llm_config.LLM_PROVIDER == "vllm":
        base_url = llm_config.VLLM_BASE_URL
        model    = llm_config.VLLM_MODEL
    else:
        base_url = llm_config.OLLAMA_BASE_URL
        model    = llm_config.OLLAMA_MODEL

    return ChatOpenAI(
        base_url=base_url,
        api_key=llm_config.LLM_API_KEY,
        model=model,
        temperature=llm_config.TEMPERATURE,
        max_tokens=llm_config.MAX_TOKENS,
    )


# ════════════════════════════════════════
# NODES
# ════════════════════════════════════════
async def chat_node(state: ChatState) -> dict:
    """
    Main chat node — generates the response.

    Two modes depending on RAG:

    With RAG context:
      System prompt includes retrieved document chunks
      LLM answers grounded in your documents
      Cannot hallucinate facts not in the docs

    Without RAG context:
      Standard conversational response
      LLM answers from training knowledge + chat history
    """
    llm = get_llm()

    # ── Build system prompt ──
    if state.get("retrieved_docs"):
        # Knowledge question — inject retrieved context
        system_content = f"""You are a helpful customer support assistant.
Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I don't have that information 
in my knowledge base. Please contact support directly."
Be concise and friendly.

Context from knowledge base:
{state['retrieved_docs']}"""
    else:
        # General conversation — no context needed
        system_content = (
            "You are a helpful, concise customer support assistant. "
            "Be friendly. If you don't know something specific about "
            "the product, be honest and suggest contacting support."
        )

    system  = SystemMessage(content=system_content)
    history = state["messages"]

    response = await llm.ainvoke([system] + history)
    return {"messages": [response]}


# ════════════════════════════════════════
# ROUTING
# ════════════════════════════════════════
def route_after_intent(state: ChatState) -> str:
    """
    After intent_check runs:
    - knowledge question + RAG enabled → retrieve first
    - general question or RAG disabled → go straight to chat
    """
    if state.get("is_knowledge_q") and state.get("rag_enabled"):
        return "retrieve"
    return "chat"


# ════════════════════════════════════════
# BUILD GRAPH
# ════════════════════════════════════════
def build_graph():
    """
    Builds and compiles the LangGraph StateGraph.

    Topology:
      __start__
          ↓
      intent_check
          ↓
      knowledge? → retrieve_node → chat_node → __end__
      general?   →                 chat_node → __end__
    """
    graph = StateGraph(ChatState)

    # ── Async node wrappers ──
    async def run_intent_check(state):
        return await intent_check(state, get_llm())

    # ── Register nodes ──
    graph.add_node("intent_check",  run_intent_check)
    graph.add_node("retrieve_node", retrieve_node)
    graph.add_node("chat_node",     chat_node)

    # ── Entry point ──
    graph.set_entry_point("intent_check")

    # ── Conditional edge after intent check ──
    graph.add_conditional_edges(
        "intent_check",
        route_after_intent,
        {
            "retrieve": "retrieve_node",
            "chat":     "chat_node",
        }
    )

    # ── Fixed edges ──
    graph.add_edge("retrieve_node", "chat_node")
    graph.add_edge("chat_node",     END)

    # ── Checkpointer ──
    memory = MemorySaver()
    return graph.compile(checkpointer=memory)


# ════════════════════════════════════════
# SINGLETON
# ════════════════════════════════════════
# Built once at import time — reused on every request
graph_app = build_graph()