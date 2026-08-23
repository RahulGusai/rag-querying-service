# embeddings.py
import logging
import numpy as np
from .provider import client, OPENROUTER_EMBEDDING_MODEL


logger = logging.getLogger('query_service')


async def embed_text(text: str) -> list:
    # Uses OpenRouter's OpenAI-compatible endpoint and returns a unit vector.
    try:
        resp = client.embeddings.create(
            input=[text], model=OPENROUTER_EMBEDDING_MODEL)
        vec = resp.data[0].embedding
        # normalize
        arr = np.array(vec, dtype=float)
        norm = np.linalg.norm(arr)
        if norm == 0:
            return arr.tolist()
        return (arr / norm).tolist()
    except Exception:
        logger.exception('Embedding generation failed')
        raise


def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if np.all(a == 0) or np.all(b == 0):
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def batch_cosine_similarity(query_vec, candidates):
    # candidates: list of {'chunk_id', 'embedding_vector', 'chunk_text', ...}
    scores = []
    q = np.array(query_vec, dtype=float)
    qnorm = np.linalg.norm(q)
    for c in candidates:
        vec = np.array(c.get('embedding_vector') or [], dtype=float)
        denom = (qnorm * np.linalg.norm(vec))
        score = 0.0
        if denom != 0:
            score = float(np.dot(q, vec) / denom)
        scores.append(score)
    return scores
