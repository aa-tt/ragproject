import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)
from langchain_chroma import Chroma

from rag.config import settings
from rag.llm import get_embeddings


def load_documents(source: str) -> List[Document]:
    """Load documents from a file path or directory."""
    path = Path(source)

    if path.is_dir():
        loaders = [
            DirectoryLoader(source, glob="**/*.pdf", loader_cls=PyPDFLoader),
            DirectoryLoader(source, glob="**/*.txt", loader_cls=TextLoader),
            DirectoryLoader(source, glob="**/*.docx", loader_cls=Docx2txtLoader),
        ]
        docs = []
        for loader in loaders:
            try:
                docs.extend(loader.load())
            except Exception:
                pass
        return docs

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(source).load()
    elif suffix == ".txt":
        return TextLoader(source).load()
    elif suffix == ".docx":
        return Docx2txtLoader(source).load()
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def get_vectorstore() -> Chroma:
    """Return the persistent ChromaDB vectorstore."""
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )


def ingest(source: str) -> int:
    """
    Full ingestion pipeline:
    Load → Split → Embed → Store in ChromaDB
    Returns number of chunks stored.
    """
    print(f"Loading documents from: {source}")
    documents = load_documents(source)
    print(f"Loaded {len(documents)} document(s)")

    chunks = split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    print(f"Stored {len(chunks)} chunks in ChromaDB")

    return len(chunks)
