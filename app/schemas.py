from pydantic import BaseModel
from typing import List, Optional


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    num_docs_retrieved: int


class IngestResponse(BaseModel):
    message: str
    chunks_stored: int
    source: str


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
