# FastAPI Querying Service (MVP)

This repository contains a FastAPI-based querying service intended to run on Cloud Run.
It implements the MVP querying pipeline you specified:

- Accepts workspace_id and query
- Looks up latest successful job for workspace in Postgres (Supabase)
- If no index exists, calls LLM (default GPT-5) without context
- If index exists, fetches job_files_snapshot -> file_chunks -> embeddings
- Computes query embedding, finds similar embeddings, reranks, respects context window limit
- Calls LLM with context and returns response, with `used_embeddings` flag

Files:

- app/main.py : FastAPI entrypoint
- app/config.py : Environment-based configuration
- app/db.py : Async DB helpers
- app/embeddings.py : Embedding + similarity helpers
- app/rerank.py : Simple reranker
- app/schemas.py : Pydantic request/response models
- app/utils.py : utility helpers (token estimation, logging)
- Dockerfile
- requirements.txt
- .env.example

Notes:

- This is an opinionated but minimal production-ready service for MVP.
- You must provide the following environment variables at runtime:
  DATABASE_DSN : Postgres connection string (Supabase)
  OPENAI_API_KEY : OpenAI API key (or proxy)
  DEFAULT_LLM_MODEL : default LLM model (defaults to gpt-5)
  MAX_CONTEXT_TOKENS : integer, tokens to reserve for context (defaults to 3000)
  PORT : server port (default 8080 for Cloud Run)
- The code assumes pgvector is installed and configured in the database.

Use this project as the starting point for Cloud Run deployment.
