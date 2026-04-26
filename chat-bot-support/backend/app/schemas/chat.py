from pydantic import BaseModel, Field
from typing import Literal


class ChatRequest(BaseModel):
    thread_id: str = Field(..., description="Unique session/conversation ID")
    message: str = Field(..., min_length=1, description="User message")


class ChatResponse(BaseModel):
    thread_id: str
    response: str
    role: Literal["assistant"] = "assistant"


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]