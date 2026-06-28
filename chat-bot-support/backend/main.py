import sys
import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "backend"))

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.api.routes import chat


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting up...")

    try:
        from lg_core.rag.vectorstore import init_vectorstore
        init_vectorstore()
        print("✓ Vectorstore init complete")
    except Exception as e:
        print(f"✗ Vectorstore init failed: {e}")
        import traceback
        traceback.print_exc()

    print("✓ App ready")
    yield
    print("Shutting down...")


app = FastAPI(
    title="LangGraph Chatbot",
    description="Stateful chatbot with plug and play RAG + vLLM",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, prefix="/api/v1", tags=["chat"])


@app.get("/health")
async def health():
    import llm_config
    import rag_config
    return {
        "status":       "ok",
        "llm_provider": llm_config.LLM_PROVIDER,
        "llm_model":    llm_config.VLLM_MODEL if llm_config.LLM_PROVIDER == "vllm" else llm_config.OLLAMA_MODEL,
        "rag_enabled":  rag_config.RAG_ENABLED,
        "rag_sources":  rag_config.RAG_SOURCES,
    }