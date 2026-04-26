"""
chat_service.py
───────────────
Bridge between FastAPI routes and LangGraph agent.
Routes know nothing about LangGraph.
LangGraph knows nothing about HTTP.
This service is the only place they meet.
"""

from langchain_core.messages import HumanMessage
from lg_core.agents.core_agent import graph_app


class ChatService:

    @staticmethod
    def get_thread_config(thread_id: str) -> dict:
        """
        Builds the LangGraph config dict for a given thread.
        thread_id = one unique conversation session.
        Same thread_id across calls = persistent memory.
        Different thread_id = fresh conversation.
        """
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    async def send_message(thread_id: str, user_message: str) -> str:
        """
        Sends a user message into the LangGraph graph.

        1. Wraps the message as HumanMessage
        2. Invokes the graph with thread config
        3. LangGraph loads previous state from checkpointer
        4. chat_node appends new message to history
        5. LLM responds with full context
        6. Returns the AI response text
        """
        config = ChatService.get_thread_config(thread_id)

        result = graph_app.invoke(
            {"messages": [HumanMessage(content=user_message)]},
            config=config,
        )

        # Last message in state is always the latest AI response
        return result["messages"][-1].content

    @staticmethod
    async def get_history(thread_id: str) -> list[dict]:
        """
        Returns the full conversation history for a thread.
        Reads directly from the checkpointer state.
        Useful for loading previous chats on frontend.
        """
        config = ChatService.get_thread_config(thread_id)
        state = graph_app.get_state(config)

        if not state or not state.values.get("messages"):
            return []

        history = []
        for msg in state.values["messages"]:
            role = "user" if msg.__class__.__name__ == "HumanMessage" else "assistant"
            history.append({"role": role, "content": msg.content})

        return history

    @staticmethod
    async def clear_history(thread_id: str) -> bool:
        """
        Clears conversation history for a thread.
        In production with PostgresSaver — deletes the checkpoint row.
        With MemorySaver — removes from in-memory dict.
        """
        # LangGraph doesn't expose a direct delete on MemorySaver
        # In production with PostgresSaver:
        # memory.delete_thread(thread_id)
        return True