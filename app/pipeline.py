"""Investigation pipeline orchestrator.

intake -> language & rule signals -> claim extraction -> evidence retrieval -> relevance ranking ->
source intelligence -> stance & verdict (+ guardrails) -> persist
Every stage writes a progress event so the UI can show live analysis progress.
"""
from __future__ import annotations

import asyncio
import logging

from app.config import get_settings
from app.db import get_store
from app.models import VERDICTS, Claim, Evidence, Integration, ProgressEvent
from app.security import visible_text
from app.services import analysis, ranking
from app.services.claims import extract_claims, _heuristic_claims
from app.services.extract import ExtractionError, extract_article, extract_image
from app.services.llm import LLMUnavailable, ai_available
from app.services.nlp import detect_language, merge_signals, rule_signals
from app.services.retrieval import ProviderResult, retrieve_for_claim
from app.services.sources import assign_independence, categorize

log = logging.getLogger("sachcheck.pipeline")


def _aggregate(results: list[ProviderResult]) -> list[Integration]:
    by: dict[str, list[ProviderResult]] = {}
    for r in results:
        by.setdefault(r.name, []).append(r)
    out = []
    for name, rs in by.items():
        live = [r for r in rs if r.status == "live"]
        if live:
            total = sum(len(r.items) for r in live)
            out.append(Integration(name=name, status="live", detail=f"Queried live · {total} results across {len(rs)} queries"))
        elif any(r.status == "error" for r in rs):
            out.append(Integration(name=name, status="error", detail=next(r.detail for r in rs if r.status == "error")))
        else:
            out.append(Integration(name=name, status=rs[0].status, detail=rs[0].detail))
    return out


PIPELINE_DEADLINE_SECONDS = 300


async def run_with_deadline(inv_id: str, *args) -> None:
    """Hard overall deadline so no investigation can stay in a running state forever."""
    try:
        await asyncio.wait_for(run_investigation(inv_id, *args), timeout=PIPELINE_DEADLINE_SECONDS)
    except asyncio.TimeoutError:
        store = get_store()
        msg = "Analysis exceeded the 5-minute time limit (external sources too slow). Please retry."
        await store.update(inv_id, {"status": "failed", "error": msg})
        await store.push_progress(inv_id, ProgressEvent(stage="failed", status="error", message=msg).model_dump())


async def run_investigation(inv_id: str, mode: str, text: str | None, url: str | None,
                            image: tuple[bytes, str] | None, out_lang: str) -> None:
    s = get_settings()
    store = get_store()

    async def progress(stage: str, status: str, message: str) -> None:
        await store.push_progress(inv_id, ProgressEvent(stage=stage, status=status, message=message).model_dump())

    try:
        await store.update(inv_id, {"status": "extracting"})
        # ---- 1. intake ------------------------------------------------------------------
        source_title = None
        if mode == "url":
            if not text:
                await progress("intake", "running", "Fetching article with SSRF-safe fetcher…")
                art = await extract_article(url or "")
                text, source_title = art["text"], art["title"]
                await store.update(inv_id, {"source_url": art["source_url"], "source_title": source_title})
            await progress("intake", "done", "Article text ready for analysis")
        elif mode == "image":
            if not text:
                await progress("intake", "running", "Running OCR on the uploaded image…")
                ocr = await extract_image(*image)  # type: ignore[misc]
                text = ocr["text"]
            await progress("intake", "done", "Image text extracted")
        else:
            await progress("intake", "done", "Text received")
        text = visible_text(text)[: s.max_text_chars]
        if not text:
            raise ExtractionError("No text to analyse.")
        await store.update(inv_id, {"analyzed_text": text})

        # ---- 2. language + rule signals --------------------------------------------------
        lang = detect_language(text)
        signals = rule_signals(text)
        await progress("signals", "done", f"Language detected: {lang}; {len(signals)} rule-based warning signals")

        # ---- 3. claim extraction ---------------------------------------------------------
        await progress("claim_extraction", "running", "Decomposing the message into atomic, verifiable claims…")
        ai_signals = []
        try:
            claims, ai_signals, lang2, method = await extract_claims(text)
            lang = lang2 or lang
        except (LLMUnavailable, ValueError, TypeError, KeyError) as exc:  # incl. pydantic ValidationError
            log.warning("claim extraction AI failure: %s", type(exc).__name__)
            claims, ai_signals, method = _heuristic_claims(text, s.max_claims), [], "heuristic (AI error)"
            await progress("claim_extraction", "error", "AI engine error — fell back to sentence-level heuristic extraction")
        signals = merge_signals(signals, ai_signals)
        checkworthy = [c for c in claims if c.checkworthy]
        await progress("claim_extraction", "done", f"{len(claims)} claims extracted ({len(checkworthy)} check-worthy) via {method}")
        await store.update(inv_id, {"detected_language": lang, "status": "retrieving",
                                    "signals": [x.model_dump() for x in signals],
                                    "claims": [c.model_dump() for c in claims]})

        # ---- 4. evidence retrieval --------------------------------------------------------
        await progress("evidence_retrieval", "running", "Querying fact-check databases and live sources…")
        sem = asyncio.Semaphore(2)

        async def fetch(c: Claim):
            async with sem:
                return await retrieve_for_claim(c.normalized, c.search_queries or [c.normalized], c.language)

        per_claim = await asyncio.gather(*(fetch(c) for c in checkworthy))
        all_results = [r for rs in per_claim for r in rs]
        integrations = _aggregate(all_results)
        n_raw = sum(len(r.items) for r in all_results)
        await progress("evidence_retrieval", "done", f"{n_raw} candidate evidence items retrieved from {sum(1 for i in integrations if i.status == 'live')} live providers")

        # ---- 5. relevance ranking + 6. source intelligence --------------------------------
        await progress("ranking", "running", "Ranking evidence by multilingual semantic relevance…")
        rank_method = "none"
        for c, results in zip(checkworthy, per_claim):
            seen: set[str] = set()
            raw = []
            for r in results:
                for it in r.items:
                    if it["url"] in seen:
                        continue
                    seen.add(it["url"])
                    raw.append(it)
            docs = [f"{x['title']}. {x['excerpt']}" for x in raw]
            scores, rank_method = await ranking.score(c.normalized, docs)
            if c.original_text and c.original_text.strip() != c.normalized.strip():
                # also rank against the original-language wording so Hindi sources compete fairly
                alt, _ = await ranking.score(c.original_text, docs)
                scores = [max(a, b) for a, b in zip(scores, alt)]
            ranked = []
            for it, sc in sorted(zip(raw, scores), key=lambda p: p[1], reverse=True):
                floor = 0.15 if rank_method == "lexical" else (0.35 if it["kind"] == "fact_check" else 0.25)
                if sc >= floor:
                    it["relevance"] = round(sc, 3)
                    ranked.append(it)
            # Published fact-checks are the strongest evidence type: reserve up to 4 slots for them, then fill by score.
            fact_checks = [it for it in ranked if it["kind"] == "fact_check"][:4]
            others = [it for it in ranked if it["kind"] != "fact_check"]
            kept = sorted(fact_checks + others[: max(0, s.max_evidence_per_claim - len(fact_checks))],
                          key=lambda it: it["relevance"], reverse=True)
            for it in kept:
                cat, primary = categorize("https://" + it["domain"] if it["domain"] else it["url"], it["kind"])
                it.update(source_category=cat, is_primary=primary)
            assign_independence(kept)
            c.evidence = [Evidence(**{k: v for k, v in it.items() if k in Evidence.model_fields}) for it in kept]
        total_kept = sum(len(c.evidence) for c in checkworthy)
        await progress("ranking", "done", f"{total_kept} relevant evidence items kept ({rank_method} ranking); sources categorised")

        # ---- 7. stance & verdict ----------------------------------------------------------
        await store.update(inv_id, {"status": "analyzing", "claims": [c.model_dump() for c in claims]})
        await progress("verdict", "running", "Analysing stance of each source and generating explainable verdicts…")
        try:
            summary, vmethod = await analysis.analyze(claims, out_lang)
        except (LLMUnavailable, ValueError, TypeError, KeyError) as exc:
            log.warning("verdict AI failure: %s", type(exc).__name__)
            for c in claims:  # discard any partial model output before the deterministic fallback
                c.qualifiers, c.contradiction_notes = [], None
                for e in c.evidence:
                    e.stance, e.stance_reason = "unrelated", None
            summary = analysis._fallback_verdicts([c for c in claims if c.checkworthy], out_lang, reason="request failed")
            vmethod = "rules (AI error)"
            await progress("verdict", "error", "AI engine error — verdicts limited to matching published fact-checks")
        for c in claims:
            c.evidence.sort(key=lambda e: e.relevance, reverse=True)
        counts = {v: sum(1 for c in claims if c.checkworthy and c.verdict == v) for v in VERDICTS}
        await progress("verdict", "done", f"Verdicts generated via {vmethod}")

        # ---- integrations panel -----------------------------------------------------------
        r_status, r_detail = ranking.status()
        meta = [
            Integration(name="Gemini AI engine", status="live" if ai_available() and "AI error" not in method + vmethod else ("error" if ai_available() else "unavailable"),
                        detail=f"claims: {method}; verdicts: {vmethod}" if ai_available() else "GEMINI_API_KEY not configured — heuristic extraction and fact-check-only verdicts"),
            Integration(name="Semantic ranking", status=r_status, detail=r_detail),
        ]
        await store.update(inv_id, {
            "status": "completed", "claims": [c.model_dump() for c in claims], "counts": counts,
            "overall_verdict": analysis.overall_verdict(claims), "overall_summary": summary,
            "integrations": [i.model_dump() for i in meta + integrations],
        })
        await progress("complete", "done", "Investigation complete")
        doc = await store.get(inv_id)
        if doc:
            try:
                await store.index_claims(doc)
            except Exception as exc:  # analytics index is best-effort
                log.warning("claim index failed: %s", type(exc).__name__)
    except ExtractionError as exc:
        await store.update(inv_id, {"status": "failed", "error": str(exc)})
        await progress("failed", "error", str(exc))
    except Exception as exc:
        log.exception("investigation %s failed", inv_id)
        msg = f"Internal error during analysis ({type(exc).__name__}). Please retry."
        await store.update(inv_id, {"status": "failed", "error": msg})
        await progress("failed", "error", msg)
