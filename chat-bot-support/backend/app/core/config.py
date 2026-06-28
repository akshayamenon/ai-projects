"""
config.py
─────────
App configuration via environment variables.
All LLM settings now come from llm_config.py at root.
This file handles FastAPI-specific settings only.
"""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):

    # ── App ──
    APP_ENV: str  = "development"
    DEBUG:   bool = True

    # ── CORS ──
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
    ]

    # ── Checkpointer ──
    # "memory"   → in-RAM, resets on restart (dev)
    # "postgres" → persistent across restarts (prod)
    CHECKPOINTER_TYPE: str = "memory"
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/chatbot"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()