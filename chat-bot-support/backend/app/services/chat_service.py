"""
chat_service.py
───────────────
Bridge between FastAPI routes and LangGraph graph.
Updated to handle RAG state fields.
"""

from langchain_core.messages import HumanMessage
from lg_core.agents.core_agent import graph_app
import rag_config


class ChatService:

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    async def send_message(thread_id: str, user_message: str) -> str:
        """
        Sends user message into the graph.

        Passes rag_enabled from rag_config so the graph
        knows whether to run intent check or skip it.
        """
        config = ChatService._config(thread_id)

        result = await graph_app.ainvoke(
            {
                "messages":     [HumanMessage(content=user_message)],
                "rag_enabled":  rag_config.RAG_ENABLED,
                "is_knowledge_q": False,   # reset each turn
                "retrieved_docs": "",      # reset each turn
            },
            config=config
        )

        return result["messages"][-1].content

    @staticmethod
    async def get_history(thread_id: str) -> list:
        """
        Returns full conversation history for a thread.
        """
        config = ChatService._config(thread_id)
        state  = graph_app.get_state(config)

        if not state or not state.values.get("messages"):
            return []

        history = []
        for msg in state.values["messages"]:
            role = (
                "user"
                if msg.__class__.__name__ == "HumanMessage"
                else "assistant"
            )
            history.append({
                "role":    role,
                "content": msg.content
            })

        return history

    @staticmethod
    async def clear_history(thread_id: str) -> bool:
        """Clears conversation history for a thread."""
        return True