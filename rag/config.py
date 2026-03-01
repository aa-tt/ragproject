from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # LLM Provider: "openai", "ollama", or "local"
    # Use "local" for fully offline mode (no API key needed)
    llm_provider: str = Field(default="local", env="LLM_PROVIDER")

    # OpenAI
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", env="OPENAI_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", env="OPENAI_EMBEDDING_MODEL"
    )

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434", env="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3", env="OLLAMA_MODEL")

    # Local (HuggingFace - no API key needed)
    local_embedding_model: str = Field(
        default="all-MiniLM-L6-v2", env="LOCAL_EMBEDDING_MODEL"
    )

    # ChromaDB
    chroma_persist_dir: str = Field(default="./vectorstore", env="CHROMA_PERSIST_DIR")
    chroma_collection_name: str = Field(
        default="rag_documents", env="CHROMA_COLLECTION_NAME"
    )

    # RAG
    chunk_size: int = Field(default=1000, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, env="CHUNK_OVERLAP")
    retriever_top_k: int = Field(default=4, env="RETRIEVER_TOP_K")

    # API
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
