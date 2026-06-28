FROM python:3.12-slim

WORKDIR /app

# Install curl + C++ build tools (needed for chromadb)
RUN apt-get update && apt-get install -y \
    curl \
    gcc \
    g++ \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy FastAPI app
COPY backend/app/ ./app/

# Copy LangGraph core
COPY lg_core/ ./lg_core/

# Copy config files
COPY rag_config.py .
COPY llm_config.py .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]