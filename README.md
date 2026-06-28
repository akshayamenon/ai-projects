# Simple Local RAG (Claude-powered)

A minimal RAG pipeline you run locally. Embeddings run on your machine
(free, offline). Claude does the final answer generation.

Why local embeddings: Anthropic has no embeddings API. Generation
(answering) and embedding (semantic search) are two different jobs —
this project keeps them separate on purpose so you see that split.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your real ANTHROPIC_API_KEY in .env
```

First run downloads the embedding model (~80MB) from Hugging Face —
needs internet once, then it's cached locally.

## Usage

**CLI:**
```bash
python rag.py ingest --file mydoc.pdf
python rag.py query --question "What does the document say about X?"
```

**GUI:**
```bash
python gui_app.py
```
Pick a backend from the dropdown, browse to a document, click "Ingest
document," then type a question and click "Ask." Same pipeline underneath
as the CLI — the GUI just wraps it.

## Project structure

```
simple_rag/
  document_loader.py      core: load .txt/.md/.pdf -> raw text
  chunker.py               core: raw text -> overlapping chunks
  embedder.py               core: chunks -> vectors (local MiniLM model)
  vector_store.py           core: brute-force cosine search + persistence
  faiss_vector_store.py     core: FAISS HNSW (ANN) search + persistence
  rag.py                    CLI entry point, calls the brute-force path directly
  gui_app.py                GUI entry point, calls backends/ only
  backends/
    base.py                  RAGBackend interface (4 methods every backend implements)
    minilm_claude.py          MiniLM + brute-force VectorStore + Claude
    minilm_claude_faiss.py    MiniLM + FaissVectorStore (HNSW) + Claude
    __init__.py               registry list the GUI reads to populate the dropdown
```

Dependency direction is one-way: `gui_app.py` -> `backends/` -> core files.
Core files never import the GUI or any backend — they don't know either exists.

## Brute-force vs. FAISS HNSW search

Two vector stores exist side by side, both with the same interface
(`add` / `search` / `save` / `load`):

| | `vector_store.py` | `faiss_vector_store.py` |
|---|---|---|
| Algorithm | Brute-force: compares query to every vector | HNSW: graph-based approximate search |
| Cost | O(n) — scales linearly with chunk count | O(log n) — scales sub-linearly |
| Accuracy | Exact — always finds the true top-k | Approximate — occasionally near-best, not always exact best |
| Good for | Single documents, learning the fundamentals | Large corpora, production scale |
| Used by backend | `MiniLMClaudeBackend` | `MiniLMClaudeFaissBackend` |

HNSW works by building a multi-layer graph: sparse upper layers for
long jumps across the vector space, a dense bottom layer linking each
vector to only its nearest neighbors. Search walks greedily from the
top layer down, narrowing in on the right neighborhood before
checking just a handful of candidates at the bottom — instead of
comparing against every single vector. `M` (set in `get_settings_schema`,
default 32) controls how many graph connections each vector gets:
higher M = better recall, more memory.

Switch between them from the GUI's backend dropdown — same document,
same questions, compare retrieved chunks and speed directly.

## Adding a new RAG variant later

1. Create `backends/your_backend.py`, subclass `RAGBackend` from `backends/base.py`.
2. Implement `ingest()`, `query()`, `is_ready()` (and optionally
   `get_settings_schema()` for tunable params shown in the GUI).
3. Add one line to `backends/__init__.py`'s `AVAILABLE_BACKENDS` list.

It shows up in the GUI dropdown automatically. `gui_app.py` and the
existing backend's files are never touched — each backend is fully
independent, even if two backends both happen to reuse `chunker.py`
or `vector_store.py` internally.

## The pipeline (what each core file does)

```
document.pdf
     |
     v
document_loader.py   -> raw text (handles .txt, .md, .pdf)
     |
     v
chunker.py            -> list[str], overlapping word windows
     |
     v
embedder.py            -> np.ndarray, one vector per chunk (local model)
     |
     v
vector_store.py        -> stores vectors, saved to index.pkl
```

At query time:

```
question
     |
     v
embedder.py             -> 1 vector for the question
     |
     v
vector_store.search()   -> top_k most similar chunks (cosine similarity)
     |
     v
rag.py:ask_claude()      -> question + retrieved chunks sent to Claude
     |
     v
answer
```

## The knobs that matter (play with these to learn RAG)

- `--chunk_size`: words per chunk. Too small -> chunks lose surrounding
  context. Too large -> embedding gets "blurry," mixing unrelated ideas.
- `--overlap`: words shared between consecutive chunks. Too low -> a
  sentence spanning a chunk boundary can get split and lose meaning.
- `--top_k`: how many chunks get sent to Claude. Too low -> the chunk
  with the actual answer might not make the cut. Too high -> noise
  dilutes the context and costs more tokens.

Try the same question with `chunk_size 50` vs `chunk_size 500`, or
`top_k 1` vs `top_k 8`, and watch the retrieved chunks and answer
change. That's the whole intuition behind RAG tuning.

## Why no FAISS / LangChain here

`vector_store.py` is ~30 lines of numpy: normalize vectors, dot
product, sort. That's literally what FAISS does under the hood for
small datasets. Skipping the library here so the mechanics are visible
— swap in FAISS/Pinecone/pgvector later once this makes sense; the
RAG logic itself doesn't change, just where vectors are stored.

## Known limitation

`all-MiniLM-L6-v2` is a small, fast embedding model — good for
learning, not the strongest for nuanced semantic search. If retrieval
quality bottoms out, try a larger sentence-transformers model, or
Voyage AI's embeddings API (Anthropic's recommended embeddings
partner) later.