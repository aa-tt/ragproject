from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableSerializable
from langchain_core.documents import Document
from typing import List

from rag.llm import get_llm
from rag.retrieval import get_retriever


RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant that answers questions based on the provided context.
If the context does not contain enough information, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""
)


def format_docs(docs: List[Document]) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )


def build_rag_chain() -> RunnableSerializable:
    """Build and return the RAG chain."""
    retriever = get_retriever()
    llm = get_llm()

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain


def ask(question: str) -> dict:
    """
    Run a question through the RAG pipeline.
    Returns answer and source documents.
    """
    retriever = get_retriever()
    docs = retriever.invoke(question)

    chain = build_rag_chain()
    answer = chain.invoke(question)

    sources = list(
        {doc.metadata.get("source", "unknown") for doc in docs}
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "num_docs_retrieved": len(docs),
    }
