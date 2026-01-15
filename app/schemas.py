from pydantic import BaseModel, Field
from typing import Optional, List, Any

class QueryRequest(BaseModel):
    workspace_id: str
    query: str
    model: Optional[str] = None

class ContextSource(BaseModel):
    file_id: str
    chunk_id: str
    score: float
    text_excerpt: Optional[str] = None

class QueryResponse(BaseModel):
    response: str
    used_embeddings: bool
    context_sources: List[ContextSource] = Field(default_factory=list)
    model: str
    raw_llm_response: Optional[Any] = None
