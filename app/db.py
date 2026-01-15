# db.py (fixed)
from __future__ import annotations
import logging
import asyncio
from typing import Optional, List, Dict, Any
from .config import settings
from supabase import create_async_client  # type: ignore

logger = logging.getLogger("query_service")

_async_supabase: Optional[Any] = None
_supabase_lock = asyncio.Lock()

SUCCESSFUL_JOB_STATUS = "completed"


async def get_async_supabase():
    """
    Return a cached async Supabase client. Must be awaited.
    Uses a lock to avoid concurrent initialisation races.
    """
    global _async_supabase
    if _async_supabase is not None:
        return _async_supabase

    async with _supabase_lock:
        if _async_supabase is not None:
            return _async_supabase

        if not settings.supabase_url or not settings.supabase_service_role_key:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in env"
            )

        # create_async_client may be async in modern supabase-py; await if it is awaitable
        maybe_client = create_async_client(
            settings.supabase_url, settings.supabase_service_role_key
        )
        # If the factory returns an awaitable (coroutine), await it; otherwise use directly.
        if asyncio.iscoroutine(maybe_client):
            _async_supabase = await maybe_client
        else:
            _async_supabase = maybe_client

        logger.info("Created async Supabase client")
        return _async_supabase


async def match_and_fetch(
    job_id: str,
    query_embedding: List[float],
    top_k: Optional[int] = None,
    model: Optional[str] = None,
    include_vectors: Optional[bool] = None
) -> List[Dict[str, Any]]:
    supabase = await get_async_supabase()
    match_count = top_k or settings.rag_top_k
    include_vectors_flag = include_vectors if include_vectors is not None else settings.include_vectors_in_rpc

    payload = {
        "p_query": query_embedding,
        "p_match_count": match_count,
        "p_job_id": job_id,
        "p_model": model,
        "p_include_vectors": include_vectors_flag
    }

    resp = await supabase.rpc("match_embeddings", payload).execute()

    # Modern supabase response objects typically expose `.error` and `.data`.
    resp_error = getattr(resp, "error", None)
    rows = getattr(resp, "data", None)

    if resp_error:
        # include error detail if present
        logger.warning("match_embeddings RPC returned error: %s", resp_error)
        raise RuntimeError(f"match_embeddings RPC failed: {resp_error}")

    # If no explicit error but no rows either, return empty list (or raise if that's more appropriate)
    if rows is None:
        # Log the whole response for debugging — don't assume status_code exists anymore
        logger.warning(
            "match_embeddings RPC returned no data. full response: %s", resp)
        return []

    return rows


async def get_latest_successful_job(workspace_id: str) -> Optional[Dict[str, Any]]:
    supabase = await get_async_supabase()

    # NOTE: modern supabase query builder uses order(column, desc=True/False)
    try:
        resp = await (
            supabase.table("jobs")
            .select("id, workspace_id, status, finished_at, pipeline_version")
            .eq("workspace_id", workspace_id)
            .eq("status", SUCCESSFUL_JOB_STATUS)
            .not_.is_("finished_at", None)
            .order("finished_at", desc=True)
            .limit(1)
            .execute()
        )
    except Exception as exc:
        logger.exception("get_latest_successful_job: query failed: %s", exc)
        return None

    resp_error = getattr(resp, "error", None)
    data = getattr(resp, "data", None)

    if resp_error:
        logger.warning(
            "get_latest_successful_job: supabase returned error: %s", resp_error
        )
        return None

    if not data:
        # empty result or no data field
        return None

    row = data[0]
    return {
        "id": row.get("id"),
        "workspace_id": row.get("workspace_id"),
        "status": row.get("status"),
        "finished_at": row.get("finished_at"),
        "pipeline_version": row.get("pipeline_version"),
    }
