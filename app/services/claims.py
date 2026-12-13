"""Claim extraction: atomic, decontextualised, check-worthy claims (FActScore / Choi et al. decontextualisation style)."""
from __future__ import annotations

import re

from app.config import get_settings
from app.models import Claim, Signal
from app.security import INJECTION_GUARD, fence_untrusted
from app.services import llm
from app.services.nlp import detect_language, split_sentences

SIGNAL_TYPES = ["sensational_language", "artificial_urgency", "missing_date", "unsupported_statistic",
                "emotional_manipulation", "missing_attribution", "forward_chain", "recycled_content", "misleading_headline", "other"]

EXTRACTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "language": {"type": "STRING", "enum": ["en", "hi", "hinglish", "other"]},
        "claims": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "original_text": {"type": "STRING", "description": "Exact span from the submission (verbatim, original script)"},
                    "normalized": {"type": "STRING", "description": "Self-contained atomic claim in clear English; pronouns resolved; keep all numbers, dates, qualifiers"},
                    "language": {"type": "STRING", "enum": ["en", "hi", "hinglish", "other"]},
                    "entities": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "dates": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "locations": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "checkworthy": {"type": "BOOLEAN", "description": "True only for verifiable factual assertions (not opinions, questions, greetings or calls to action)"},
                    "search_queries": {"type": "ARRAY", "items": {"type": "STRING"},
                                       "description": "1st: concise English web-search query (<=12 words). 2nd: same query in the claim's original language if not English"},
                },
                "required": ["original_text", "normalized", "language", "entities", "dates", "locations", "checkworthy", "search_queries"],
            },
        },
        "signals": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "type": {"type": "STRING", "enum": SIGNAL_TYPES},
                    "severity": {"type": "STRING", "enum": ["low", "medium", "high"]},
                    "excerpt": {"type": "STRING"},
                    "explanation": {"type": "STRING"},
                },
                "required": ["type", "severity", "excerpt", "explanation"],
            },
        },
    },
    "required": ["language", "claims", "signals"],
}

SYSTEM = f"""You are the claim-extraction stage of a professional fact-checking pipeline.
Task: decompose the submitted message into ATOMIC, independently verifiable factual claims.
Rules:
- One fact per claim. Split compound sentences ("X announced a scheme that gives Y" -> two claims).
- Decontextualise: each normalized claim must be understandable alone (resolve "it", "they", "this scheme").
- Preserve meaning exactly: keep numbers, amounts, dates, places, quantities, hedges ("may", "reportedly"). Never add facts.
- original_text must be copied verbatim from the submission in its original script (Hindi stays Devanagari).
- Mark opinions, predictions without factual basis, questions, greetings and calls-to-action as checkworthy=false.
- Return at most {{max_claims}} claims, most important first.
- Also list manipulation warning signals present in the text (urgency, sensationalism, unsupported statistics, missing
  attribution, missing dates, emotional manipulation, recycled/old-news cues, misleading headline). Signals are warnings, not proof.
- Hinglish = Hindi written in Latin script; treat it as Hindi for meaning.
{INJECTION_GUARD}"""

STOP = {"the", "a", "an", "is", "are", "was", "were", "will", "be", "to", "of", "and", "in", "on", "for", "that", "this", "it",
        "with", "by", "from", "as", "at", "has", "have", "had", "all", "every", "hai", "ke", "ki", "ka", "ko", "se", "mein", "aur"}


CTA_RE = re.compile(
    r"^(please|share|forward|send|like|subscribe|jaldi|sabko|kripya)\b|"
    r"(forward (this|to)|share (this|with)|sabko bhejo|share karo|forward karo|"
    r"कृपया|शेयर करें|सभी को भेजें|आगे भेजें|फॉरवर्ड करें|भेजें!?$)", re.I)


def keyword_query(text: str, n: int = 10) -> str:
    words = [w for w in re.findall(r"[\w₹%]+", text) if w.lower() not in STOP]
    return " ".join(words[:n])


def _heuristic_claims(text: str, max_claims: int) -> list[Claim]:
    claims = []
    for sent in split_sentences(text):
        words = sent.split()
        if len(words) < 5 or sent.endswith("?"):
            continue
        if CTA_RE.search(sent) and len(words) < 12:
            continue
        lang = detect_language(sent)
        queries = [keyword_query(sent)]
        if lang in ("hi", "hinglish"):
            queries.append(sent[:150])  # original-language query enables the hi-IN news search
        claims.append(Claim(original_text=sent, normalized=sent, language=lang if lang in ("en", "hi", "hinglish") else "other",
                            search_queries=queries))
        if len(claims) >= max_claims:
            break
    if not claims and text.strip():
        t = text.strip()[:400]
        claims.append(Claim(original_text=t, normalized=t, language="en", search_queries=[keyword_query(t)]))
    return claims


async def extract_claims(text: str) -> tuple[list[Claim], list[Signal], str, str]:
    """Returns (claims, ai_signals, detected_language, method)."""
    s = get_settings()
    rule_lang = detect_language(text)
    if not llm.ai_available():
        return _heuristic_claims(text, s.max_claims), [], rule_lang, "heuristic"
    data = await llm.generate_json(
        SYSTEM.replace("{max_claims}", str(s.max_claims)),
        [{"text": "Extract claims from this submission:\n" + fence_untrusted("submission", text, s.max_text_chars)}],
        EXTRACTION_SCHEMA,
    )
    claims: list[Claim] = []
    for i, c in enumerate(data.get("claims", [])[: s.max_claims]):
        norm = (c.get("normalized") or "").strip()
        if not norm:
            continue
        qs = [q.strip() for q in c.get("search_queries", []) if q and q.strip()][:2] or [keyword_query(norm)]
        lang = c.get("language") if c.get("language") in ("en", "hi", "hinglish", "other") else "other"
        claims.append(Claim(index=i, original_text=(c.get("original_text") or norm).strip(), normalized=norm, language=lang,
                            entities=c.get("entities", [])[:8], dates=c.get("dates", [])[:5], locations=c.get("locations", [])[:5],
                            checkworthy=bool(c.get("checkworthy", True)), search_queries=qs))
    signals = []
    for sg in data.get("signals", [])[:8]:
        if sg.get("type") in SIGNAL_TYPES:
            signals.append(Signal(type=sg["type"], label=sg["type"].replace("_", " ").capitalize(),
                                  severity=sg.get("severity", "low") if sg.get("severity") in ("low", "medium", "high") else "low",
                                  excerpt=(sg.get("excerpt") or "")[:200], explanation=(sg.get("explanation") or "")[:400], detector="ai"))
    lang = data.get("language") if data.get("language") in ("en", "hi", "hinglish", "other") else rule_lang
    if not claims:
        claims = _heuristic_claims(text, s.max_claims)
    for i, c in enumerate(claims):
        c.index = i
    return claims, signals, lang, "gemini"
