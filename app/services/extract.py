"""Input intelligence: safe article extraction from URLs and OCR for screenshots."""
from __future__ import annotations

import asyncio

import trafilatura

from app.security import UnsafeURLError, safe_fetch
from app.services import llm
from app.services.nlp import detect_language


class ExtractionError(ValueError):
    pass


async def extract_article(url: str) -> dict:
    try:
        final_url, html = await safe_fetch(url)
    except UnsafeURLError as exc:
        raise ExtractionError(str(exc)) from exc
    except Exception as exc:
        raise ExtractionError(f"Could not fetch the page ({type(exc).__name__}).") from exc

    def _parse():
        text = trafilatura.extract(html, include_comments=False, include_tables=False, favor_precision=True) or ""
        meta = trafilatura.extract_metadata(html)
        return text, (meta.title if meta else None), (meta.date if meta else None)

    text, title, published = await asyncio.to_thread(_parse)
    warnings = []
    if not text.strip():
        raise ExtractionError("No readable article text found at this URL (it may require JavaScript or a login).")
    if len(text) > 6000:
        text = text[:6000]
        warnings.append("Article truncated to the first 6000 characters.")
    if published:
        warnings.append(f"Page metadata publication date: {published}")
    return {"text": text, "title": title, "source_url": final_url, "language": detect_language(text),
            "method": "trafilatura main-text extraction (scripts never executed)", "warnings": warnings, "published": published}


async def extract_image(data: bytes, mime: str) -> dict:
    if not llm.ai_available():
        raise ExtractionError("Screenshot OCR requires the Gemini AI engine (GEMINI_API_KEY is not configured).")
    try:
        res = await llm.ocr_image(data, mime)
    except llm.LLMUnavailable as exc:
        raise ExtractionError(f"OCR failed: {exc}") from exc
    text = (res.get("text") or "").strip()
    if not text:
        raise ExtractionError("No readable text was found in the image.")
    clues = [c for c in res.get("context_clues", []) if c][:8]
    warnings = ["Visible context clues: " + "; ".join(clues)] if clues else []
    warnings.append("Review the extracted text and correct OCR mistakes before verifying.")
    return {"text": text[:6000], "title": None, "source_url": None, "language": res.get("language") or detect_language(text),
            "method": "Gemini vision OCR", "warnings": warnings, "context_clues": clues}
