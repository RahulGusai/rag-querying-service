# config.py
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings

# load local .env for development (pydantic-settings will still read env vars)


class Settings(BaseSettings):
    """
    Use pydantic-settings (Pydantic v2) idiomatic mapping: let the settings system
    read env vars and do coercion. Explicitly map env names where necessary.
    """

    provider: Literal["openrouter"] = Field(validation_alias="PROVIDER")
    model: str = Field(min_length=1, validation_alias="MODEL")
    api_key: str = Field(min_length=1, validation_alias="API_KEY")

    database_dsn: Optional[str] = Field(
        default=None, validation_alias="DATABASE_DSN")

    max_context_tokens: int = Field(
        default=272000, validation_alias="MAX_CONTEXT_TOKENS")
    max_completion_tokens: int = Field(
        default=10000, validation_alias="MAX_COMPLETION_TOKENS")

    port: int = Field(default=8080, validation_alias="PORT")

    supabase_url: Optional[str] = Field(
        default=None, validation_alias="SUPABASE_URL")
    supabase_service_role_key: Optional[str] = Field(
        default=None, validation_alias="SUPABASE_SERVICE_ROLE_KEY")

    rag_top_k: int = Field(default=12, validation_alias="RAG_TOP_K")

    include_vectors: bool = Field(
        default=True, validation_alias="INCLUDE_VECTORS")

    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore",
    }


# single global instance
settings = Settings()
