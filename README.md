# FastAPI RAG Query Service

This FastAPI service runs the query side of a Supabase-backed RAG pipeline. It
uses OpenRouter as its only inference provider through OpenRouter's
OpenAI-compatible API.

The `/query` endpoint:

- accepts `workspace_id` and `query`;
- finds the latest completed indexing job in Supabase;
- embeds the query and retrieves matching chunks when an index is available;
- calls the configured OpenRouter model with the selected context; and
- returns the answer, context sources, model, and `used_embeddings` flag.

## Configuration

Copy `.env.example` to `.env` for local development. These OpenRouter settings
are required:

```dotenv
PROVIDER=openrouter
MODEL=openai/gpt-5
API_KEY=replace-with-openrouter-api-key
```

`MODEL` must be an OpenRouter model slug. The service rejects any `PROVIDER`
other than `openrouter`, and callers cannot override `MODEL` in a query request.
Query embeddings also go through OpenRouter using
`openai/text-embedding-3-small`, preserving compatibility with existing
1536-dimension vectors.

See `.env.example` for the Supabase, retrieval, token-limit, and runtime
settings.

## Railway migration

In the existing Railway service variables:

1. Add `PROVIDER=openrouter`.
2. Add `MODEL` with the selected OpenRouter model slug.
3. Add `API_KEY` with an OpenRouter API key.
4. Remove the obsolete `OPENAI_API_KEY` and `DEFAULT_LLM_MODEL` variables.
5. Redeploy the current service.

The HTTP endpoints and response schema remain unchanged. The `openai` Python
package remains installed only as the OpenAI-compatible transport client; all
inference and embedding requests use `https://openrouter.ai/api/v1`.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

The database must have pgvector and the existing `match_embeddings` RPC
configured. Check service availability at `GET /health`.
