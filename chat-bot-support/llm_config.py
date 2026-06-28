"""
llm_config.py
─────────────
LLM provider configuration.

Switch LLM_PROVIDER to swap between vLLM and Ollama.
No other file needs to change.

LLM_PROVIDER = "vllm"   → production (Qwen2.5-3B via vLLM)
LLM_PROVIDER = "ollama" → local dev fallback
"""

# ── Provider switch ──
LLM_PROVIDER = "vllm"       # "vllm" | "ollama"

# ── vLLM settings ──
# Inside Docker: backend reaches vLLM by service name on the internal port (8000)
# For local dev outside Docker: change to http://localhost:8001/v1
VLLM_BASE_URL = "http://vllm:8000/v1"
VLLM_MODEL    = "Qwen/Qwen2.5-3B-Instruct"

# ── Ollama fallback settings ──
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL    = "llama3.2"

# ── Shared ──
LLM_API_KEY   = "EMPTY"
TEMPERATURE   = 0.7
MAX_TOKENS    = 1024