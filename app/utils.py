import logging
from .config import settings
logger = logging.getLogger('query_service')


def estimate_tokens_from_text(text: str) -> int:
    # rough heuristic: 1 token ~= 4 chars (very rough) -> safer to use smaller estimate
    # or 1 token per 0.75 words approx. We'll use chars/4 as an appr
    if not text:
        return 0
    return max(1, int(len(text) / 4))


def clamp_context_chunks(chunks, max_tokens, reserve_for_query=512, reserve_for_completion=settings.max_completion_tokens):
    # chunks: list of dicts with 'token_count' if available
    # returns selected chunks that fit into max_tokens - reserve
    allowed = max_tokens - reserve_for_query - reserve_for_completion
    selected = []
    current = 0
    for c in chunks:
        t = c.get('token_count') or estimate_tokens_from_text(
            c.get('chunk_text') or '')
        if current + t > allowed:
            break
        selected.append(c)
        current += t
    logger.info('Selected %d chunks totalling %d tokens for context',
                len(selected), current)
    return selected
