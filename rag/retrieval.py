from langchain_core.vectorstores import VectorStoreRetriever

from rag.config import settings
from rag.ingestion import get_vectorstore


def get_retriever() -> VectorStoreRetriever:
    """Return a retriever from the ChromaDB vectorstore."""
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retriever_top_k},
    )
