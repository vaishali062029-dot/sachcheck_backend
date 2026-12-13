"""SachCheck AI — FastAPI application (contract: docs/architecture/API_CONTRACT.md)."""
from __future__ import annotations

import asyncio
import logging
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from app import __version__
from app.config import get_settings
from app.db import get_store, init_store
from app.models import VERDICTS, Integration, Investigation, summarize
from app.pipeline import run_with_deadline
from app.security import RateLimiter, UnsafeURLError, sniff_image, validate_public_url, visible_text
from app.services import ranking
from app.services.retrieval import LAST_STATUS
from app.services.extract import ExtractionError, extract_article, extract_image
from app.services.llm import ai_available
from app.services.report import build_markdown

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for _noisy in ("httpx", "httpcore", "httpx2"):  # these log full request URLs; never let a credential reach the logs
    logging.getLogger(_noisy).setLevel(logging.WARNING)
log = logging.getLogger("sachcheck")
settings = get_settings()
limiter = RateLimiter(settings.rate_limit_per_minute)
_tasks: set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = await init_store()
    # Recover jobs interrupted by a restart so nothing stays "running" forever.
    for d in await store.all_docs():
        if d.get("status") not in ("completed", "failed"):
            await store.update(d["id"], {"status": "failed", "error": "Interrupted by a server restart. Please run it again."})
    ranking.warm_up()
    yield


app = FastAPI(title="SachCheck AI", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["GET", "POST", "DELETE"],
                   allow_headers=["*"], allow_credentials=False)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(p) for p in first.get("loc", []) if p not in ("body", "query", "path"))
    return JSONResponse(status_code=422, content={"detail": f"Invalid request: {field or 'input'} — {first.get('msg', 'invalid value')}"})


MAX_BODY = settings.max_upload_bytes + 512 * 1024


@app.middleware("http")
async def security_headers(request: Request, call_next):
    # Reject oversized bodies before parsing multipart (also counts toward nothing in the rate limiter).
    if request.method == "POST":
        try:
            if int(request.headers.get("content-length") or 0) > MAX_BODY:
                return JSONResponse(status_code=413, content={"detail": "Request body too large (max 5 MB)."})
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def _rate_limit(request: Request) -> None:
    key = request.client.host if request.client else "unknown"
    if not limiter.allow(key):
        raise HTTPException(429, "Too many requests — please wait a minute and try again.")


async def _read_image(file: UploadFile | None) -> tuple[bytes, str]:
    if file is None:
        raise HTTPException(400, "An image file is required.")
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, "Image exceeds the 5 MB limit.")
    mime = sniff_image(data)
    if not mime:
        raise HTTPException(415, "Only PNG, JPEG or WebP images are accepted.")
    return data, mime


def _integration_status() -> list[Integration]:
    s = settings
    store = get_store()
    r_status, r_detail = ranking.status()

    def provider(name: str, enabled: bool, off_detail: str, off_status: str = "unavailable") -> Integration:
        """Status = last OBSERVED outcome of a real call; configured-but-unused providers are 'skipped'."""
        if not enabled:
            return Integration(name=name, status=off_status, detail=off_detail)
        if name in LAST_STATUS:
            st, detail, at = LAST_STATUS[name]
            return Integration(name=name, status=st, detail=f"{'Last call succeeded' if st == 'live' else 'Last call failed: ' + detail} ({at} UTC)")
        return Integration(name=name, status="skipped", detail="Configured — not queried yet in this session")

    return [
        Integration(name="Database", status="live" if store.kind == "mongodb" else "unavailable", detail=store.detail),
        Integration(name="Semantic ranking", status=r_status, detail=r_detail),
        provider("Google Fact Check Tools", bool(s.factcheck_api_key), "No FACTCHECK_API_KEY configured"),
        provider("Tavily Search", bool(s.tavily_api_key), "No TAVILY_API_KEY configured"),
        provider("Google News (RSS)", s.enable_google_news_rss, "Disabled by configuration", "skipped"),
        provider("Wikipedia", s.enable_wikipedia and bool(s.wikimedia_contact.strip()),
                 "Disabled by configuration" if not s.enable_wikipedia else "Set WIKIMEDIA_CONTACT (Wikimedia User-Agent policy)",
                 "skipped" if not s.enable_wikipedia else "unavailable"),
        provider("Gemini · Google Search grounding", s.gemini_grounding and bool(s.gemini_api_key),
                 "Off (not available on the Gemini free tier)", "skipped"),
    ]


@app.get("/api/health")
async def health():
    s = settings
    ai = Integration(name="Gemini AI engine", status="live" if ai_available() else "unavailable",
                     detail=f"Models: {', '.join(s.gemini_models)}" if ai_available() else "GEMINI_API_KEY not configured")
    return {"status": "ok", "version": __version__, "ai_engine": ai.model_dump(),
            "integrations": [i.model_dump() for i in _integration_status()]}


@app.post("/api/extract")
async def extract(request: Request, mode: str = Form(...), url: str | None = Form(None), file: UploadFile | None = File(None)):
    _rate_limit(request)
    try:
        if mode == "url":
            if not url:
                raise HTTPException(400, "URL is required.")
            res = await extract_article(url)
        elif mode == "image":
            data, mime = await _read_image(file)
            res = await extract_image(data, mime)
        else:
            raise HTTPException(400, "mode must be 'url' or 'image'.")
    except ExtractionError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {k: res.get(k) for k in ("text", "title", "source_url", "language", "method", "warnings")}


@app.post("/api/investigations", status_code=202)
async def create_investigation(
    request: Request,
    mode: str = Form(...),
    text: str | None = Form(None),
    url: str | None = Form(None),
    output_language: str = Form("en"),
    file: UploadFile | None = File(None),
):
    _rate_limit(request)
    if mode not in ("text", "url", "image"):
        raise HTTPException(400, "mode must be text, url or image.")
    if output_language not in ("en", "hi"):
        output_language = "en"
    text = visible_text(text) or None
    if text and len(text) > settings.max_text_chars:
        raise HTTPException(413, f"Text exceeds {settings.max_text_chars} characters.")
    image = None
    original = text or ""
    if mode == "text":
        if not text or len(text) < 10:
            raise HTTPException(400, "Please enter at least 10 characters of text to investigate.")
    elif mode == "url":
        if not url:
            raise HTTPException(400, "URL is required.")
        try:
            url = await validate_public_url(url)
        except UnsafeURLError as exc:
            raise HTTPException(422, str(exc)) from exc
        original = url
    else:
        if not text:
            image = await _read_image(file)
        original = (file.filename if file and file.filename else "uploaded image")[:200]

    inv = Investigation(input_type=mode, original_input=original, output_language=output_language,
                        source_url=url if mode == "url" else None, analyzed_text=text or "")
    doc = inv.model_dump()
    await get_store().create(doc)
    task = asyncio.create_task(run_with_deadline(inv.id, mode, text, url, image, output_language))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"id": inv.id}


@app.get("/api/investigations")
async def list_investigations(limit: int = Query(50, ge=1, le=200), q: str | None = Query(None, max_length=200),
                              verdict: str | None = Query(None)):
    if verdict and verdict not in VERDICTS:
        raise HTTPException(400, "Invalid verdict filter.")
    items, total = await get_store().list(q, verdict, limit)
    return {"items": items, "total": total}


@app.get("/api/investigations/{inv_id}")
async def get_investigation(inv_id: str):
    doc = await get_store().get(inv_id[:64])
    if not doc:
        raise HTTPException(404, "Investigation not found.")
    doc.pop("_id", None)
    return doc


@app.delete("/api/investigations/{inv_id}")
async def delete_investigation(inv_id: str):
    if not await get_store().delete(inv_id[:64]):
        raise HTTPException(404, "Investigation not found.")
    return {"ok": True}


@app.get("/api/investigations/{inv_id}/report.md")
async def report(inv_id: str):
    doc = await get_store().get(inv_id[:64])
    if not doc:
        raise HTTPException(404, "Investigation not found.")
    if doc.get("status") != "completed":
        raise HTTPException(409, "Report is available once the investigation is complete.")
    return Response(build_markdown(doc), media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="sachcheck-{doc["id"]}.md"'})


@app.get("/api/stats")
async def stats():
    docs = await get_store().all_docs()
    done = [d for d in docs if d.get("status") == "completed"]
    verdicts = Counter()
    ev_kind, ev_cat, domains = Counter(), Counter(), Counter()
    total_claims = 0
    for d in done:
        for c in d.get("claims", []):
            if not c.get("checkworthy", True):
                continue
            total_claims += 1
            verdicts[c.get("verdict", "UNVERIFIED")] += 1
            for e in c.get("evidence", []):
                ev_kind[e.get("kind")] += 1
                ev_cat[e.get("source_category")] += 1
                domains[e.get("domain")] += 1
    today = datetime.now(timezone.utc).date()
    day_counts = Counter((d.get("created_at") or "")[:10] for d in docs)
    daily = [{"date": (today - timedelta(days=i)).isoformat(), "count": day_counts.get((today - timedelta(days=i)).isoformat(), 0)}
             for i in range(13, -1, -1)]
    recent = sorted(docs, key=lambda d: d.get("created_at", ""), reverse=True)[:8]
    return {
        "total_investigations": len(docs),
        "total_claims": total_claims,
        "verdicts": {v: verdicts.get(v, 0) for v in VERDICTS},
        "by_input_type": dict(Counter(d.get("input_type") for d in docs)),
        "by_language": dict(Counter(d.get("detected_language", "unknown") for d in docs)),
        "evidence_by_kind": dict(ev_kind),
        "evidence_by_category": dict(ev_cat),
        "top_domains": [{"domain": k, "count": v} for k, v in domains.most_common(10) if k],
        "daily": daily,
        "recent": [summarize(d) for d in recent],
    }
