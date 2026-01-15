# config.py
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

# load local .env for development (pydantic-settings will still read env vars)


class Settings(BaseSettings):
    """
    Use pydantic-settings (Pydantic v2) idiomatic mapping: let the settings system
    read env vars and do coercion. Explicitly map env names where necessary.
    """

    database_dsn: Optional[str] = Field(default=None, env="DATABASE_DSN")
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")

    default_llm_model: str = Field(default="gpt-5", env="DEFAULT_LLM_MODEL")
    max_context_tokens: int = Field(default=272000, env="MAX_CONTEXT_TOKENS")
    max_completion_tokens: int = Field(
        default=10000, env="MAX_COMPLETION_TOKENS")

    port: int = Field(default=8080, env="PORT")

    supabase_url: Optional[str] = Field(default=None, env="SUPABASE_URL")
    supabase_service_role_key: Optional[str] = Field(
        default=None, env="SUPABASE_SERVICE_ROLE_KEY")

    rag_top_k: int = Field(default=12, env="RAG_TOP_K")

    include_vectors: bool = Field(default=True, env="INCLUDE_VECTORS")

    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
    }


# single global instance
settings = Settings()
