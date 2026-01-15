import re
from .embeddings import batch_cosine_similarity
from typing import List, Dict, Any

WORD_RE = re.compile(r"\\w+", re.UNICODE)

def tokenize(text: str):
    return [w.lower() for w in WORD_RE.findall(text)]

def lexical_overlap_score(query: str, text: str) -> float:
    q = set(tokenize(query))
    t = set(tokenize(text))
    if not q or not t:
        return 0.0
    overlap = q.intersection(t)
    return len(overlap) / float(min(len(q), len(t)))

def rerank(query: str, candidates: List[Dict[str, Any]], alpha: float = 0.7):
    """Simple reranker combining cosine similarity and lexical overlap.
       alpha controls weight for semantic score; (1-alpha) for lexical overlap."""
    semantic_scores = batch_cosine_similarity_from_candidates(query, candidates)
    ranked = []
    for c, sem in zip(candidates, semantic_scores):
        lex = lexical_overlap_score(query, c.get('chunk_text') or '')
        score = alpha * sem + (1.0 - alpha) * lex
        ranked.append((score, c))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return [{'score': s, **c} for s, c in ranked]

def batch_cosine_similarity_from_candidates(query: str, candidates):
    # Here we expect query vector to be already computed outside; this is placeholder.
    # To keep signature simple, expect that candidates already have 'embedding_vector' and
    # query vector is provided in candidates meta under '_query_vec' on first candidate.
    if not candidates:
        return []
    qvec = None
    if '_query_vec' in candidates[0]:
        qvec = candidates[0]['_query_vec']
    else:
        # fallback: use zeros
        qvec = [0.0]
    return batch_cosine_similarity(qvec, candidates)
