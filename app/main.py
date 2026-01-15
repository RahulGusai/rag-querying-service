import logging
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .config import settings
from .schemas import QueryRequest, QueryResponse, ContextSource
from .db import get_latest_successful_job, match_and_fetch
from .embeddings import embed_text
from .utils import clamp_context_chunks, estimate_tokens_from_text
from openai import OpenAI


client = OpenAI(api_key=settings.openai_api_key)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('query_service')

app = FastAPI(title='RAG Query Service', version='0.1')

# CORS - for Lovable frontend; configure origin as needed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.post('/query', response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    workspace_id = req.workspace_id
    qtext = req.query.strip()
    model = req.model or settings.default_llm_model

    if not qtext:
        raise HTTPException(status_code=400, detail='Empty query provided')

    # 1) find latest successful job for workspace
    job = await get_latest_successful_job(workspace_id)
    if not job:
        # Fallback: call LLM without embeddings
        logger.info(
            'No successful job found for workspace %s; calling LLM without context', workspace_id)
        resp, _ = await call_llm_inference(qtext, model, context=None)

        return QueryResponse(response=resp, used_embeddings=False, context_sources=[], model=model, raw_llm_response=None)

    job_id = job['id']

    # 2) compute query embedding BEFORE fetching matches (server-side ANN expects query)
    try:
        query_vec = await embed_text(qtext)
    except Exception as e:
        logger.exception('Query embedding failed; falling back to LLM-only')
        resp, _ = await call_llm_inference(qtext, model, context=None)
        return QueryResponse(response=resp, used_embeddings=False, context_sources=[], model=model, raw_llm_response=None)

    # 3) fetch top-k matching chunks + embeddings from DB (server-side ANN + rerank)
    # use include_vectors according to config or request
    candidates = await match_and_fetch(job_id, query_vec, top_k=settings.rag_top_k, model=None, include_vectors=settings.include_vectors)

    if not candidates:
        logger.info(
            'No embeddings available for job %s; falling back to LLM-only', job_id)
        resp, _ = await call_llm_inference(qtext, model, context=None)
        return QueryResponse(response=resp, used_embeddings=False, context_sources=[], model=model, raw_llm_response=None)

    # candidates are already ordered by score/distance from DB
    # attach _query_vec only if reranker (client-side) required later; for now we don't rerank client-side
    for c in candidates:
        # keep compatibility if any code expects this
        c['_query_vec'] = query_vec

    # 4) use DB-side ranking; no client-side reranker
    ranked = candidates  # already ordered by DB (score/distance)

    # 5) clamp context window and prepare final context
    selected = clamp_context_chunks(ranked, settings.max_context_tokens)

    # prepare context text and sources
    context_text_parts = []
    context_sources = []
    for c in selected:
        excerpt = c.get('chunk_text') or ''
        context_text_parts.append(excerpt)
        context_sources.append(ContextSource(file_id=c.get('file_id') or '', chunk_id=c.get(
            'chunk_id') or '', score=c.get('score') or 0.0, text_excerpt=excerpt))

    context_payload = '\n\n'.join(
        context_text_parts) if context_text_parts else None

    resp_text, raw = await call_llm_inference(qtext, model, context=context_payload)

    return QueryResponse(response=resp_text, used_embeddings=bool(context_payload), context_sources=context_sources, model=model, raw_llm_response=raw)


async def call_llm_inference(query: str, model: str, context: str = None):
    """Call OpenAI LLM with optional context. Returns (response_text, raw_response)"""
    system_prompt = "You are an assistant that answers queries. Use provided context if available and state when you do."
    if context:
        prompt = f"Context:\n{context}\n\nUser Query:\n{query}\n\nAnswer using the context if relevant. If the answer is not in the context, be honest about it."
    else:
        prompt = query

    try:
        resp = client.chat.completions.create(model=model,
                                              messages=[{'role': 'system', 'content': system_prompt},
                                                        {'role': 'user', 'content': prompt}],
                                              max_completion_tokens=settings.max_completion_tokens
                                              )
        text = ''
        if hasattr(resp, "choices") and len(resp.choices) > 0:
            choice = resp.choices[0]
            msg = getattr(choice, "message", None)
            if msg is not None and getattr(msg, "content", None) is not None:
                text = msg.content
            else:
                text = getattr(choice, "text", "") or getattr(
                    choice, "message", {}).get("content", "") or ""
        return text, resp

    except Exception as e:
        logger.exception('LLM inference failed')
        raise


@app.get('/health')
async def health():
    return JSONResponse({'status': 'ok'})
