# embeddings.py
import logging
import numpy as np
from .config import settings
from openai import OpenAI

client = OpenAI(api_key=settings.openai_api_key)


logger = logging.getLogger('query_service')


async def embed_text(text: str, model: str = 'text-embedding-3-small') -> list:
    # Uses OpenAI embeddings endpoint. Returns a normalized vector (unit length).
    try:
        resp = client.embeddings.create(input=[text], model=model)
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
