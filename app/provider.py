from openai import OpenAI

from .config import settings


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_EMBEDDING_MODEL = "openai/text-embedding-3-small"

client = OpenAI(
    api_key=settings.api_key,
    base_url=OPENROUTER_BASE_URL,
)
