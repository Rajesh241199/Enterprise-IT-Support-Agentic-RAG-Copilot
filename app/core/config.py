
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    # Application Configuration
    app_name: str = "Enterprise IT Support Agentic RAG Copilot"
    app_env: str = "development"

    # API Keys
    groq_api_key: str = ""
    tavily_api_key: str = ""
    pinecone_api_key: str = ""

    # Groq LLM Configuration
    groq_model: str = "openai/gpt-oss-20b"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Hugging Face Embedding Configuration
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Pinecone Configuration
    pinecone_index_name: str = "industry-agentic-rag-kb-hf"
    pinecone_namespace: str = "langgraph-agentic-rag"

    # RAG Configuration
    top_k: int = 4
    max_retries: int = 1

    # Security Configuration
    admin_api_key: str = "change-me"

    # File Paths
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")

    # Environment Configuration
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
