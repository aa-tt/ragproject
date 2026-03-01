import warnings

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.llms.ollama import Ollama
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from langchain_community.embeddings import OllamaEmbeddings, HuggingFaceEmbeddings
from langchain_core.language_models import BaseLanguageModel
from langchain_core.embeddings import Embeddings

from rag.config import settings


def get_llm() -> BaseLanguageModel:
    """Return LLM based on configured provider."""
    if settings.llm_provider == "ollama":
        return Ollama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
        )
    if settings.llm_provider == "local":
        # Local mode: use a simple echo LLM placeholder
        # Replace with Ollama or set LLM_PROVIDER=openai for real generation
        raise NotImplementedError(
            "Local LLM not configured. "
            "Set LLM_PROVIDER=ollama (with Ollama running) or "
            "LLM_PROVIDER=openai with OPENAI_API_KEY for query support. "
            "Ingestion works fully offline."
        )
    # Default: OpenAI
    return ChatOpenAI(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        temperature=0,
    )


def get_embeddings() -> Embeddings:
    """Return embedding model based on configured provider."""
    if settings.llm_provider == "ollama":
        return OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
        )
    if settings.llm_provider == "local":
        # Fully offline: uses sentence-transformers (already installed)
        # Downloads model on first use (~90MB), cached locally after that
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return HuggingFaceEmbeddings(
                model_name=settings.local_embedding_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
    # Default: OpenAI
    return OpenAIEmbeddings(
        api_key=settings.openai_api_key,
        model=settings.openai_embedding_model,
    )
