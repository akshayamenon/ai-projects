# AI Engineering Projects

A hands-on learning repository built during my transition into AI engineering.
Each project is production-structured — not just tutorial code.

Built with: **Python · LangChain · LangGraph · Ollama · FastAPI · React**

---

## Project 01 — LangGraph Chatbot

A stateful chatbot with persistent memory across sessions.
Built to understand how LangGraph manages state, checkpointers, and thread identity.

### Architecture

```
frontend/          React UI
  components/      ChatWindow — pure UI, no API knowledge
  hooks/           useChat    — all chat state and logic
  services/        chatApi    — all fetch() calls

backend/           FastAPI
  api/routes/      HTTP endpoints — thin, validation only
  services/        ChatService — bridge between HTTP and LangGraph
  schemas/         Pydantic request/response models
  core/            Config, settings

langgraph/         Pure LangGraph — no FastAPI dependency
  agents/          core_agent.py — StateGraph, nodes, checkpointer
```

### Key concepts demonstrated

| Concept | Where |
|---|---|
| `AgentState` with `Annotated[list, operator.add]` | `langgraph/agents/core_agent.py` |
| `MemorySaver` checkpointer | `langgraph/agents/core_agent.py` |
| `thread_id` for session isolation | `backend/app/services/chat_service.py` |
| Singleton graph instance | `langgraph/agents/core_agent.py` |
| Service layer separating HTTP from LangGraph | `backend/app/services/chat_service.py` |
| Optimistic UI updates | `frontend/src/hooks/useChat.js` |
| History restore on page load | `frontend/src/hooks/useChat.js` |

---

## Running locally

### Option A — Docker (recommended)

```bash
# Clone repo
git clone https://github.com/yourusername/ai-projects
cd ai-projects

# Start everything — Ollama + Backend + Frontend
docker compose up --build

# First run pulls llama3.2 (~2GB) — takes a few minutes
```

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |
| Ollama | http://localhost:11434 |

---

### Option B — Manual

```bash
# 1. Start Ollama (must be installed)
ollama pull llama3.2
ollama serve

# 2. Backend
cd backend
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000

# 3. Frontend
cd frontend
npm install
npm start
```

---

## What I learned building this

- **Stateless vs stateful** — LangChain chains lose context between calls. LangGraph's checkpointer + `thread_id` solves this natively.
- **`operator.add` on messages** — the mechanism that makes history accumulate without overwriting.
- **Singleton pattern for graphs** — building the graph once at startup vs per-request is the difference between a production service and a slow prototype.
- **Separation of concerns** — keeping LangGraph code completely separate from FastAPI means you can swap either without touching the other.

---

## Roadmap

- [ ] Corrective RAG agent with grading + retry loop
- [ ] Multi-agent supervisor pattern
- [ ] PostgresSaver for persistent cross-session memory
- [ ] Streaming responses via SSE
- [ ] LLM observability with Langfuse

---

## Tech Stack

| Layer | Tech |
|---|---|
| LLM | Ollama (llama3.2) — local, free |
| Agent framework | LangGraph 0.2 |
| Backend | FastAPI + Uvicorn |
| Frontend | React 18 |
| Containerisation | Docker + Docker Compose |
| Memory | MemorySaver (dev) → PostgresSaver (prod) |

---

*30-day AI Engineering learning journal — Akshay A Menon*