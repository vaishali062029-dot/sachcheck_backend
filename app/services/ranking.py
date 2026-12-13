"""Semantic relevance ranking with a multilingual Sentence-Transformers model (Hindi + English + Hinglish).

Falls back to transparent lexical overlap if the model cannot be loaded (reported in integrations)."""
from __future__ import annotations

import asyncio
import logging
import re
import threading

from app.config import get_settings

log = logging.getLogger("sachcheck.ranking")
_model = None
_model_error: str | None = None
_lock = threading.Lock()


def _load():
    global _model, _model_error
    with _lock:
        if _model is not None or _model_error is not None:
            return _model
        s = get_settings()
        if not s.enable_embeddings:
            _model_error = "disabled by configuration"
            return None
        try:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(s.embedding_model, device="cpu")
            log.info("Embedding model loaded: %s", s.embedding_model)
        except Exception as exc:  # pragma: no cover - environment dependent
            _model_error = f"{type(exc).__name__}: {exc}"[:200]
            log.error("Embedding model unavailable: %s", _model_error)
        return _model


def warm_up() -> None:
    threading.Thread(target=_load, daemon=True).start()


def status() -> tuple[str, str]:
    s = get_settings()
    if _model is not None:
        return "live", f"Sentence-Transformers {s.embedding_model.split('/')[-1]} (local CPU)"
    # A deliberate opt-out is not a failure: report it as skipped, not as an error.
    if not s.enable_embeddings:
        return "skipped", "Disabled by configuration (ENABLE_EMBEDDINGS=false); lexical overlap ranking in use"
    if _model_error:
        return "error", f"Embeddings unavailable ({_model_error}); lexical overlap fallback in use"
    return "unavailable", "Embedding model loading…; lexical overlap fallback until ready"


def _lexical(a: str, b: str) -> float:
    ta = {w for w in re.findall(r"\w+", a.lower()) if len(w) > 2}
    tb = {w for w in re.findall(r"\w+", b.lower()) if len(w) > 2}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta)


def _score_sync(query: str, docs: list[str]) -> tuple[list[float], str]:
    model = _model if _model is not None else (_load() if _model_error is None else None)
    if model is None:
        return [_lexical(query, d) for d in docs], "lexical"
    from sentence_transformers import util

    emb = model.encode([query] + docs, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    sims = util.cos_sim(emb[0:1], emb[1:])[0].tolist()
    return [max(0.0, min(1.0, float(x))) for x in sims], "embedding"


async def score(query: str, docs: list[str]) -> tuple[list[float], str]:
    if not docs:
        return [], "none"
    return await asyncio.to_thread(_score_sync, query, docs)


async def similarity_matrix(texts: list[str]) -> list[list[float]] | None:
    """Pairwise cosine similarity (for near-duplicate detection); None when embeddings are unavailable."""
    if _model is None or len(texts) < 2:
        return None

    def _run():
        from sentence_transformers import util

        emb = _model.encode(texts, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
        return util.cos_sim(emb, emb).tolist()

    return await asyncio.to_thread(_run)
