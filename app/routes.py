import os
import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.schemas import IngestResponse, QueryRequest, QueryResponse
from rag.ingestion import ingest
from rag.chain import ask

router = APIRouter()

UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/ingest/upload", response_model=IngestResponse)
async def ingest_upload(file: UploadFile = File(...)):
    """Upload a document (PDF, TXT, DOCX) and ingest into vector store."""
    allowed = {".pdf", ".txt", ".docx"}
    suffix = Path(file.filename).suffix.lower()

    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}",
        )

    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        chunks = ingest(str(save_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return IngestResponse(
        message="Document ingested successfully",
        chunks_stored=chunks,
        source=file.filename,
    )


@router.post("/ingest/directory", response_model=IngestResponse)
async def ingest_directory(directory: str = "./data"):
    """Ingest all documents from a local directory path."""
    if not Path(directory).exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {directory}")

    try:
        chunks = ingest(directory)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return IngestResponse(
        message="Directory ingested successfully",
        chunks_stored=chunks,
        source=directory,
    )


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the RAG system with a question."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        result = ask(request.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

    return QueryResponse(**result)
