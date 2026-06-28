"""
chat.py — API Routes
────────────────────
Same three endpoints — no change in structure.
Thin layer — all logic in ChatService.

POST   /api/v1/chat            → send message, get response
GET    /api/v1/chat/history    → load conversation history
DELETE /api/v1/chat            → clear session
"""

from fastapi import APIRouter, HTTPException
from app.schemas.chat import ChatRequest, ChatResponse, HistoryResponse
from app.services.chat_service import ChatService

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message.
    RAG kicks in automatically based on rag_config.py.
    No change needed here when you swap RAG documents.
    """
    try:
        response = await ChatService.send_message(
            thread_id=request.thread_id,
            user_message=request.message
        )
        return ChatResponse(
            thread_id=request.thread_id,
            response=response
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chat/history", response_model=HistoryResponse)
async def get_history(thread_id: str):
    """
    Returns full conversation history for a session.
    """
    try:
        messages = await ChatService.get_history(thread_id=thread_id)
        return HistoryResponse(thread_id=thread_id, messages=messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/chat")
async def clear_chat(thread_id: str):
    """Clears conversation history."""
    try:
        await ChatService.clear_history(thread_id=thread_id)
        return {"message": f"Session {thread_id} cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))