# RAG LLM Project - Copilot Instructions

## Project Overview
A Retrieval Augmented Generation (RAG) system built with Python, LangChain, ChromaDB, and FastAPI.

## Architecture
- **Ingestion Pipeline**: Load documents → Split → Embed → Store in ChromaDB
- **RAG Chain**: Query → Retrieve relevant chunks → LLM generates answer
- **API Layer**: FastAPI REST endpoints for document upload and querying

## Tech Stack
- Python 3.11+
- LangChain + LangChain-community
- ChromaDB (vector store)
- OpenAI / Ollama (LLM)
- FastAPI (REST API)
- Sentence Transformers (embeddings)

## Project Structure
- `app/` - FastAPI application
- `rag/` - Core RAG logic (ingestion, retrieval, chain)
- `data/` - Document storage
- `vectorstore/` - ChromaDB persistence
- `tests/` - Unit and integration tests

## Checklist
- [x] Create copilot-instructions.md
- [x] Scaffold project structure
- [x] Customize project files
- [x] Install dependencies
- [ ] Run and verify
