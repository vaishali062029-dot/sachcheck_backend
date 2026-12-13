"""Pydantic schemas mirroring docs/architecture/API_CONTRACT.md."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

Verdict = Literal["TRUE", "FALSE", "MISLEADING", "UNVERIFIED"]
Qualifier = Literal["PARTIALLY_TRUE", "OUTDATED", "MISSING_CONTEXT", "DISPUTED"]
Confidence = Literal["low", "medium", "high"]
Stance = Literal["supports", "contradicts", "context", "unrelated"]
SourceCategory = Literal["government", "fact_checker", "wire", "news", "reference", "user_generated", "other"]
EvidenceKind = Literal["fact_check", "live_search", "reference"]
IntegrationStatus = Literal["live", "unavailable", "error", "skipped"]

VERDICTS: tuple[str, ...] = ("TRUE", "FALSE", "MISLEADING", "UNVERIFIED")
QUALIFIERS: tuple[str, ...] = ("PARTIALLY_TRUE", "OUTDATED", "MISSING_CONTEXT", "DISPUTED")

DISCLAIMER = (
    "SachCheck AI is an automated research assistant. Verdicts are based only on the evidence it could "
    "retrieve at the time of analysis and may be incomplete. Absence of evidence is not evidence that a "
    "claim is false. Always open the cited sources and use your own judgement."
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid4().hex[:12]}"


class Evidence(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ev_"))
    kind: EvidenceKind
    provider: str
    title: str
    url: str
    domain: str
    publisher: str | None = None
    published_at: str | None = None
    retrieved_at: str = Field(default_factory=now_iso)
    excerpt: str = ""
    fact_check_rating: str | None = None  # publisher's ORIGINAL textual rating, verbatim
    claim_reviewed: str | None = None     # fact_check only: the claim text the publisher reviewed
    claimant: str | None = None
    claim_date: str | None = None
    review_language: str | None = None
    stance: Stance = "unrelated"
    stance_reason: str | None = None
    relevance: float = 0.0
    source_category: SourceCategory = "other"
    is_primary: bool = False
    independence_group: str = ""


class Claim(BaseModel):
    id: str = Field(default_factory=lambda: new_id("cl_"))
    index: int = 0
    original_text: str
    normalized: str
    language: Literal["en", "hi", "hinglish", "other"] = "en"
    entities: list[str] = []
    dates: list[str] = []
    locations: list[str] = []
    checkworthy: bool = True
    verdict: Verdict = "UNVERIFIED"
    qualifiers: list[Qualifier] = []
    confidence: Confidence = "low"
    explanation: str = ""
    what_is_unknown: str = ""
    evidence_needed: str = ""
    contradiction_notes: str | None = None
    evidence: list[Evidence] = []
    supporting_ids: list[str] = []
    contradicting_ids: list[str] = []
    # internal (not part of the public contract, stripped before output)
    search_queries: list[str] = Field(default=[], exclude=True)


class Signal(BaseModel):
    type: Literal[
        "sensational_language", "artificial_urgency", "missing_date", "unsupported_statistic",
        "emotional_manipulation", "missing_attribution", "forward_chain", "recycled_content",
        "misleading_headline", "other",
    ]
    label: str
    severity: Literal["low", "medium", "high"] = "low"
    excerpt: str = ""
    explanation: str = ""
    detector: Literal["rules", "ai"] = "rules"


class Integration(BaseModel):
    name: str
    status: IntegrationStatus
    detail: str


class ProgressEvent(BaseModel):
    stage: str
    status: Literal["running", "done", "error", "skipped"]
    message: str
    at: str = Field(default_factory=now_iso)


class Investigation(BaseModel):
    id: str = Field(default_factory=lambda: new_id("inv_"))
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)
    status: Literal["queued", "extracting", "retrieving", "analyzing", "completed", "failed"] = "queued"
    input_type: Literal["text", "url", "image"]
    original_input: str
    analyzed_text: str = ""
    source_url: str | None = None
    source_title: str | None = None
    detected_language: str = "unknown"
    output_language: Literal["en", "hi"] = "en"
    overall_verdict: Verdict | None = None
    overall_summary: str | None = None
    counts: dict[str, int] = Field(default_factory=lambda: {v: 0 for v in VERDICTS})
    claims: list[Claim] = []
    signals: list[Signal] = []
    integrations: list[Integration] = []
    progress: list[ProgressEvent] = []
    error: str | None = None
    disclaimer: str = DISCLAIMER


def summarize(doc: dict) -> dict:
    """InvestigationSummary projection."""
    title = doc.get("source_title") or (doc.get("analyzed_text") or doc.get("original_input") or "").strip()
    title = " ".join(title.split())
    return {
        "id": doc["id"],
        "created_at": doc.get("created_at"),
        "status": doc.get("status"),
        "input_type": doc.get("input_type"),
        "title": title[:120] + ("…" if len(title) > 120 else ""),
        "overall_verdict": doc.get("overall_verdict"),
        "claim_count": len(doc.get("claims") or []),
        "counts": doc.get("counts") or {v: 0 for v in VERDICTS},
        "detected_language": doc.get("detected_language", "unknown"),
    }
