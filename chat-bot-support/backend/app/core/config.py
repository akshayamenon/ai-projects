from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # App
    APP_ENV: str = "development"
    DEBUG: bool = True

    # Ollama
    OLLAMA_BASE_URL: str = "http://ollama:11434"
    OLLAMA_MODEL: str = "llama3.2"
    OLLAMA_TEMPERATURE: float = 0.7

    # CORS
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000"]

    # Checkpointer
    # "memory"   → in-RAM (dev)
    # "postgres" → persistent (prod)
    CHECKPOINTER_TYPE: str = "memory"
    DATABASE_URL: str = "postgresql://postgres:postgres@db:5432/chatbot"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()