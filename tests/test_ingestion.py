from rag.ingestion import split_documents
from langchain_core.documents import Document


def test_split_documents():
    docs = [Document(page_content="word " * 500, metadata={"source": "test"})]
    chunks = split_documents(docs)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.page_content) <= 1200  # chunk_size + some tolerance


def test_split_small_document():
    docs = [Document(page_content="Short content.", metadata={"source": "test"})]
    chunks = split_documents(docs)
    assert len(chunks) == 1
    assert chunks[0].page_content == "Short content."
