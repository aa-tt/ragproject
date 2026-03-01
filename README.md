# RAG LLM Project

A **Retrieval Augmented Generation (RAG)** system built with Python, LangChain, ChromaDB, and FastAPI.

## Architecture

```
Documents → Ingest → Split → Embed → ChromaDB
                                         ↓
User Question → Embed → Retrieve Top-K Chunks → LLM → Answer
```

## Project Structure

```
ragproject/
├── app/                  # FastAPI application
│   ├── main.py           # App entry point
│   ├── routes.py         # API endpoints
│   └── schemas.py        # Request/response models
├── rag/                  # Core RAG logic
│   ├── config.py         # Settings from .env
│   ├── llm.py            # LLM & embeddings factory
│   ├── ingestion.py      # Load → Split → Embed → Store
│   ├── retrieval.py      # Vectorstore retriever
│   └── chain.py          # RAG chain (ask a question)
├── data/                 # Drop documents here
├── vectorstore/          # ChromaDB persistence (auto-created)
├── tests/                # Unit & API tests
├── main.py               # Run the server
├── requirements.txt      # Dependencies
└── env.template          # Copy to .env and fill in values
```

## Quick Start

> ⚠️ **Python 3.14+ is not supported** by ML libraries (scipy, scikit-learn, sentence-transformers).
> Use the **`ragenv` conda environment (Python 3.11)** as shown below.

### 1. Setup Python Environment (one-time)
```bash
# Create conda environment with Python 3.11
conda create -n ragenv python=3.11 -y

# Install dependencies (bypasses any corporate pip config)
PIP_CONFIG_FILE=/dev/null \
  /opt/homebrew/Caskroom/miniconda/base/envs/ragenv/bin/pip install \
  -r requirements.txt \
  --trusted-host pypi.org \
  --trusted-host files.pythonhosted.org
```

### 2. Configure Environment Variables
```bash
cp env.template .env
# Edit .env and set your OPENAI_API_KEY
# Or set LLM_PROVIDER=ollama if using local Ollama
```

### 3. Start the API Server

**Foreground (development):**
```bash
cd /Users/ananindy/code/ragproject
/opt/homebrew/Caskroom/miniconda/base/envs/ragenv/bin/python main.py
```

**Background (keep running after terminal close):**
```bash
cd /Users/ananindy/code/ragproject
nohup /opt/homebrew/Caskroom/miniconda/base/envs/ragenv/bin/python main.py \
  > server.log 2>&1 &

# Check it started
cat server.log

# Stop the server when needed
kill $(lsof -ti:8000)
```

**Verify server is running:**
```bash
curl -s http://localhost:8000/health
# Expected: {"status":"ok","version":"1.0.0"}
```

API docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

### 4. Ingest Documents
```bash
# Ingest the sample document from data/ directory
curl -X POST "http://localhost:8000/api/v1/ingest/directory?directory=./data"

# Or upload a specific file
curl -X POST http://localhost:8000/api/v1/ingest/upload \
  -F "file=@data/sample.txt"
```

### 5. Ask a Question
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG and how does it work?"}'
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/api/v1/ingest/upload` | Upload & ingest a document |
| `POST` | `/api/v1/ingest/directory` | Ingest all docs in a directory |
| `POST` | `/api/v1/query` | Ask a question |

## Configuration (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | `openai` or `ollama` |
| `OPENAI_API_KEY` | - | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `CHUNK_SIZE` | `1000` | Document chunk size |
| `RETRIEVER_TOP_K` | `4` | Number of chunks to retrieve |

## Run Tests
```bash
pytest tests/ -v
```
