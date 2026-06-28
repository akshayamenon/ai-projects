"""
rag_config.py
─────────────
The ONLY file you edit to change chatbot behaviour.

Add/remove files in RAG_SOURCES → restart → bot changes.
Set RAG_ENABLED = False → pure chatbot, no retrieval.

Sits at project root — same level as lg_core/ and backend/
"""

# ── Toggle RAG on/off ──
RAG_ENABLED = True

# ── Documents to load ──
# Add any PDF, .md, or .txt file path here
# Paths are relative to project root
RAG_SOURCES = [
    "docs/faq.md"
]

# ── Embedding model ──
# Uses Ollama — nomic-embed-text already on your machine
# host.docker.internal → reaches the Windows/WSL host from inside a Docker container
EMBEDDING_MODEL  = "nomic-embed-text"
EMBEDDING_URL    = "http://host.docker.internal:11434"

# ── Chunking ──
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50

# ── Retrieval ──
TOP_K = 4   # how many chunks to retrieve per query

# ── Vector store ──
# ChromaDB stores locally in this folder
# Delete this folder to force re-embedding on next restart
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "chatbot_rag"