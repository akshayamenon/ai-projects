"""
chat.py — API Routes
────────────────────
Three endpoints:
  POST /chat          → send a message, get a response
  GET  /chat/history  → load full conversation history
  DELETE /chat        → clear a conversation

Routes are thin — they validate input/output only.
All logic lives in ChatService.
"""

from fastapi import APIRouter, HTTPException
from app.schemas.chat import ChatRequest, ChatResponse, HistoryResponse
from app.services.chat_service import ChatService

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the chatbot.
    Persists across calls using thread_id.
    """
    try:
        response = await ChatService.send_message(
            thread_id=request.thread_id,
            user_message=request.message,
        )
        return ChatResponse(thread_id=request.thread_id, response=response)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chat/history", response_model=HistoryResponse)
async def get_history(thread_id: str):
    """
    Returns full conversation history for a thread.
    Call this on page load to restore previous chat.
    """
    try:
        messages = await ChatService.get_history(thread_id=thread_id)
        return HistoryResponse(thread_id=thread_id, messages=messages)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/chat")
async def clear_chat(thread_id: str):
    """
    Clears conversation history for a thread.
    """
    try:
        await ChatService.clear_history(thread_id=thread_id)
        return {"message": f"Conversation {thread_id} cleared."}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))