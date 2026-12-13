"""Evidence-grounded stance detection and explainable verdict generation, plus deterministic guardrails.

Guardrails (applied after the model, see docs/architecture/AI_PIPELINE.md):
 G1  The model may only reference evidence IDs we supplied; unknown IDs are dropped (no fabricated citations).
 G2  TRUE requires >=1 supporting item; FALSE requires >=1 contradicting item; MISLEADING requires >=1 supporting,
     contradicting or fact-check context item. Otherwise the verdict is downgraded to UNVERIFIED.
 G3  'high' confidence requires >=2 independent groups behind the verdict, or a matching published fact-check.
 G4  Credible supporting AND contradicting evidence from different independence groups -> DISPUTED qualifier.
 G5  Absence of evidence never yields FALSE.
"""
from __future__ import annotations

import re
from datetime import date

from app.models import QUALIFIERS, VERDICTS, Claim, Evidence
from app.security import INJECTION_GUARD, fence_untrusted
from app.services import llm

VERDICT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "overall_summary": {"type": "STRING"},
        "claims": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "claim_id": {"type": "STRING"},
                    "verdict": {"type": "STRING", "enum": list(VERDICTS)},
                    "qualifiers": {"type": "ARRAY", "items": {"type": "STRING", "enum": list(QUALIFIERS)}},
                    "confidence": {"type": "STRING", "enum": ["low", "medium", "high"]},
                    "explanation": {"type": "STRING"},
                    "what_is_unknown": {"type": "STRING"},
                    "evidence_needed": {"type": "STRING"},
                    "contradiction_notes": {"type": "STRING", "description": "Empty string if no conflicting sources"},
                    "stances": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "evidence_id": {"type": "STRING"},
                                "stance": {"type": "STRING", "enum": ["supports", "contradicts", "context", "unrelated"]},
                                "reason": {"type": "STRING"},
                            },
                            "required": ["evidence_id", "stance", "reason"],
                        },
                    },
                },
                "required": ["claim_id", "verdict", "qualifiers", "confidence", "explanation", "what_is_unknown",
                             "evidence_needed", "contradiction_notes", "stances"],
            },
        },
    },
    "required": ["overall_summary", "claims"],
}

SYSTEM = f"""You are the verdict stage of a professional, IFCN-style fact-checking pipeline.
For each claim you receive retrieved evidence items, each with an ID. Decide, using ONLY those items:
1. stance of EVERY evidence item toward the claim: supports | contradicts | context (relevant background, partial, or about a
   related but different event/date) | unrelated. Be strict: an item about a different event, place or date is not support.
2. verdict:
   - TRUE: credible evidence directly confirms the claim as stated.
   - FALSE: credible evidence directly refutes it (e.g. an official denial or a published fact-check rating it false).
   - MISLEADING: contains some truth but is distorted, exaggerated, outdated, cherry-picked or missing crucial context.
   - UNVERIFIED: evidence is insufficient, off-topic, or too conflicting to decide. ABSENCE OF EVIDENCE IS NOT EVIDENCE OF FALSITY.
   Qualifiers (optional): PARTIALLY_TRUE, OUTDATED, MISSING_CONTEXT, DISPUTED.
3. Published fact-checks (kind=fact_check) carry the publisher's ORIGINAL rating of the claim THEY reviewed. First decide
   whether claim_the_publisher_reviewed is actually the same claim (same subject, numbers, place and time); a rating of a
   different or broader claim is only context. Never copy a rating as the verdict without that check; quote it in the
   explanation. Previously published fact-checks and newly retrieved live web results are different kinds of evidence.
4. Weigh sources transparently: official/primary sources and published fact-checks outweigh headlines; items sharing an
   independence_group are NOT independent corroboration; a bare headline is weak evidence; note publication dates vs claim dates.
4. confidence = confidence in YOUR ASSESSMENT given the evidence (not probability the claim is true).
5. explanation: 2-4 sentences citing evidence by its exact ID in square brackets, e.g. [ev_1a2b3c4d5e6f]. Never cite
   anything that is not in the list, never write URLs. what_is_unknown: what remains unverified.
   evidence_needed: what would settle it. contradiction_notes: what exactly conflicts between sources and whether it is a
   genuine conflict or a difference in date/context (empty string if none).
6. overall_summary: 2-3 sentences on the message as a whole.
Write explanation, what_is_unknown, evidence_needed, contradiction_notes and overall_summary in {{lang}}.
Today's date is {{today}}.
{INJECTION_GUARD}"""

FALSE_WORDS = re.compile(r"\b(false|fake|incorrect|wrong|pants on fire|fabricated|hoax|baseless|not true|scam|misattributed)\b|(झूठ|फर्जी|गलत)", re.I)
MISLEADING_WORDS = re.compile(r"\b(misleading|missing context|partly|partially|half|distorted|exaggerat\w*|out of context|mixture|altered|edited|satire|outdated|old)\b|(भ्रामक|आधा|संदर्भ)", re.I)
TRUE_WORDS = re.compile(r"\b(true|correct|accurate|verified|mostly true)\b|(सच|सही)", re.I)
NEGATED = re.compile(r"\b(not|no|isn'?t)\s+(false|fake|misleading|true|correct)\b|\bno evidence\b|\bunproven\b|\bunverified\b", re.I)
HEDGE = re.compile(r"\b(but|however|although)\b", re.I)


def map_rating(rating: str | None) -> str | None:
    """Conservative mapping of free-text ClaimReview ratings; ambiguous/negated ratings map to None."""
    if not rating:
        return None
    if NEGATED.search(rating):
        return None
    if MISLEADING_WORDS.search(rating):
        return "MISLEADING"
    if FALSE_WORDS.search(rating):
        return "FALSE"
    if TRUE_WORDS.search(rating):
        return "MISLEADING" if HEDGE.search(rating) else "TRUE"
    return None


CITE_RE = re.compile(r"\[([^\[\]]{1,200})\]")
URL_RE = re.compile(r"https?://\S+", re.I)


def sanitize_citations(text: str | None, valid_ids: set[str]) -> str:
    """G1: keep only bracketed citations that reference server-issued evidence IDs; drop invented refs and raw URLs."""
    if not text:
        return ""

    def _fix(m: re.Match) -> str:
        ids = [t.strip() for t in re.split(r"[,;\s]+", m.group(1)) if t.strip()]
        if ids and all(re.fullmatch(r"ev_\w+", i, re.I) for i in ids):
            kept = [i for i in ids if i in valid_ids]
            return f"[{', '.join(kept)}]" if kept else ""
        if re.fullmatch(r"\s*E\d+\s*", m.group(1), re.I):
            return ""
        return m.group(0)

    out = CITE_RE.sub(_fix, text)
    out = re.sub(r"\(\s*ev_\w+\s*\)", lambda m: m.group(0) if m.group(0).strip("() ") in valid_ids else "", out, flags=re.I)
    out = URL_RE.sub("[link removed: cite evidence by ID]", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _evidence_block(claims: list[Claim]) -> str:
    lines = []
    for c in claims:
        lines.append(f"### CLAIM {c.id}\nnormalized: {c.normalized}\noriginal: {c.original_text}\ndates in claim: {', '.join(c.dates) or 'none'}")
        if not c.evidence:
            lines.append("(no evidence retrieved)")
        for e in c.evidence:
            lines.append(
                f"[{e.id}] kind={e.kind} provider={e.provider} category={e.source_category} domain={e.domain} "
                f"publisher={e.publisher or '-'} published={e.published_at or 'unknown'} independence_group={e.independence_group} "
                f"relevance={e.relevance:.2f}"
                + (f" publisher_original_rating=\"{e.fact_check_rating}\"" if e.fact_check_rating else "")
                + (f"\n    claim_the_publisher_reviewed: {e.claim_reviewed}" if e.claim_reviewed else "")
                + f"\n    title: {e.title}\n    excerpt: {e.excerpt}")
    return "\n".join(lines)


def is_decisive(e: Evidence) -> bool:
    """Evidence that may *carry* a TRUE/FALSE verdict: not user-generated (forums, social, chatbot posts) and not a
    headline-only RSS item (a headline without body text cannot show what the article actually establishes)."""
    return e.source_category != "user_generated" and not (e.excerpt or "").startswith("Headline:")


def apply_guardrails(c: Claim) -> None:
    ids = {e.id: e for e in c.evidence}
    sup = [ids[i] for i in c.supporting_ids if i in ids]
    con = [ids[i] for i in c.contradicting_ids if i in ids]
    fc_context = [e for e in c.evidence if e.kind == "fact_check" and e.stance == "context"]
    note = ""
    original = c.verdict
    if c.verdict == "TRUE" and not sup:
        c.verdict, note = "UNVERIFIED", "Downgraded: no retrieved evidence directly supports this claim."
    elif c.verdict == "FALSE" and not con:
        c.verdict, note = "UNVERIFIED", "Downgraded: no retrieved evidence directly contradicts this claim (absence of evidence is not proof of falsity)."
    elif c.verdict == "MISLEADING" and not (sup or con or fc_context):
        c.verdict, note = "UNVERIFIED", "Downgraded: no retrieved evidence substantiates the 'misleading' assessment."
    elif c.verdict in ("TRUE", "FALSE") and not any(is_decisive(e) for e in (sup if c.verdict == "TRUE" else con)):
        c.verdict, note = "UNVERIFIED", ("Downgraded: the only backing items are headline-only or user-generated "
                                         "(forum/social/chatbot) posts, which cannot by themselves establish the verdict.")
    if note:
        c.confidence = "low"
        c.qualifiers = [q for q in c.qualifiers if q not in ("PARTIALLY_TRUE",)]
        c.explanation = (f"[Guardrail] The model proposed {original}, but this was changed to UNVERIFIED. {note} "
                         f"Model reasoning, kept for transparency: {c.explanation}").strip()
        c.what_is_unknown = (c.what_is_unknown + " " + note).strip()
    backing = sup if c.verdict == "TRUE" else con if c.verdict == "FALSE" else sup + con
    groups = {e.independence_group for e in backing if is_decisive(e)}  # G3 counts decisive, independent items only
    has_fc = any(e.kind == "fact_check" for e in backing)
    if c.confidence == "high" and len(groups) < 2 and not has_fc:
        c.confidence = "medium"
    if c.verdict == "UNVERIFIED" and c.confidence == "high":
        c.confidence = "medium"
    # G4: DISPUTED only for a *substantive* conflict — the minority side must have >=2 independent groups or include
    # an authoritative source (published fact-check / government). A lone outlier is recorded, not used to dispute.
    strong_sup = [e for e in sup if e.relevance >= 0.45]
    strong_con = [e for e in con if e.relevance >= 0.45]
    def substantive(es: list) -> bool:
        return len({e.independence_group for e in es}) >= 2 or any(
            e.kind == "fact_check" or e.source_category in ("government", "fact_checker") for e in es)

    if strong_sup and strong_con:
        if substantive(strong_sup) and substantive(strong_con):
            if "DISPUTED" not in c.qualifiers:
                c.qualifiers.append("DISPUTED")
        elif not c.contradiction_notes:
            minority = strong_con if substantive(strong_sup) else strong_sup
            c.contradiction_notes = (f"{len(minority)} lower-weight source(s) point the other way "
                                     f"({', '.join(e.domain for e in minority[:3])}); outweighed by independent evidence.")


def _fallback_verdicts(claims: list[Claim], out_lang: str, reason: str = "not configured") -> str:
    """No AI engine. Published fact-check ratings are SURFACED VERBATIM but never converted automatically into a
    verdict: whether a publisher's rating of the claim *they* reviewed applies to this exact claim needs analysis we
    cannot do here. Every claim therefore stays UNVERIFIED; disagreeing publishers are flagged DISPUTED."""
    hi = out_lang == "hi"
    for c in claims:
        close = [e for e in c.evidence if e.kind == "fact_check" and e.fact_check_rating and e.relevance >= 0.6]
        for e in c.evidence:
            e.stance = "context" if e.relevance >= 0.5 else "unrelated"
            if e.kind == "fact_check" and e.fact_check_rating:
                e.stance_reason = (f"Published fact-check; the publisher's original rating of the claim it reviewed is "
                                   f"“{e.fact_check_rating}”. Applicability to this exact claim not assessed (AI engine unavailable).")
            else:
                e.stance_reason = "Relevance-based classification (AI stance analysis unavailable)."
        c.verdict, c.confidence = "UNVERIFIED", "low"
        families = {map_rating(e.fact_check_rating) for e in close} - {None}
        if len(families) > 1:
            c.qualifiers = ["DISPUTED"]
            c.contradiction_notes = "Closely matching published fact-checks give different ratings: " + "; ".join(
                f"{e.publisher or e.domain}: “{e.fact_check_rating}”" for e in close)
        if close:
            ratings = "; ".join(f"{e.publisher or e.domain} rated a closely matching claim “{e.fact_check_rating}” [{e.id}]" for e in close[:4])
            ratings_hi = "; ".join(f"{e.publisher or e.domain} ने मिलते-जुलते दावे को “{e.fact_check_rating}” बताया [{e.id}]" for e in close[:4])
            c.explanation = (f"प्रकाशित फैक्ट-चेक मिले: {ratings_hi}। AI इंजन उपलब्ध न होने ({reason}) के कारण यह तय नहीं किया गया कि ये रेटिंग इसी दावे पर लागू होती हैं; मूल लेख खोलकर देखें।"
                             if hi else f"Published fact-checks found: {ratings}. Because the AI analysis engine is unavailable ({reason}), "
                             "SachCheck does not convert these original ratings into its own verdict; open the fact-checks to confirm they address this exact claim.")
        else:
            c.explanation = (f"कोई मेल खाता प्रकाशित फैक्ट-चेक नहीं मिला; AI विश्लेषण इंजन उपलब्ध नहीं ({reason})।" if hi else
                             f"No closely matching published fact-check was found and the AI analysis engine is unavailable ({reason}), so no verdict can be drawn.")
        c.what_is_unknown = c.what_is_unknown or "Whether retrieved sources support or contradict this exact claim was not analysed (AI engine unavailable)."
        c.evidence_needed = c.evidence_needed or "An official statement or a published fact-check addressing this exact claim."
        c.supporting_ids = [e.id for e in c.evidence if e.stance == "supports"]
        c.contradicting_ids = [e.id for e in c.evidence if e.stance == "contradicts"]
    return (f"AI इंजन उपलब्ध नहीं ({reason}); प्रकाशित फैक्ट-चेक की मूल रेटिंग दिखाई गई हैं, पर उन्हें स्वतः निर्णय नहीं माना गया।" if hi else
            f"AI analysis engine unavailable ({reason}): published fact-check ratings are shown verbatim but are not automatically treated as verdicts.")


async def analyze(claims: list[Claim], out_lang: str) -> tuple[str, str]:
    """Fills verdict fields on claims in place. Returns (overall_summary, method)."""
    targets = [c for c in claims if c.checkworthy]
    for c in claims:
        if not c.checkworthy:
            c.verdict, c.confidence = "UNVERIFIED", "low"
            c.explanation = "Not a verifiable factual assertion (opinion, question or call to action)." if out_lang != "hi" else "यह सत्यापन योग्य तथ्यात्मक दावा नहीं है (राय, प्रश्न या अपील)।"
    if not targets:
        return ("No verifiable factual claims were found." if out_lang != "hi" else "कोई सत्यापन योग्य दावा नहीं मिला।"), "none"
    if not llm.ai_available():
        return _fallback_verdicts(targets, out_lang), "rules"
    system = SYSTEM.replace("{lang}", "Hindi (Devanagari)" if out_lang == "hi" else "English").replace("{today}", date.today().isoformat())
    data = await llm.generate_json(system, [{"text": fence_untrusted("evidence", _evidence_block(targets), 60000)}], VERDICT_SCHEMA)
    by_id = {c.id: c for c in targets}
    if not isinstance(data.get("claims"), list):
        raise llm.LLMUnavailable("Gemini verdict response had an unexpected shape")
    for row in data["claims"]:
        if not isinstance(row, dict):
            continue
        c = by_id.get(row.get("claim_id"))
        if not c:
            continue
        ev_ids = {e.id: e for e in c.evidence}
        for st in row.get("stances") or []:
            if not isinstance(st, dict):
                continue
            e = ev_ids.get(st.get("evidence_id"))  # G1: ignore unknown IDs
            if e and st.get("stance") in ("supports", "contradicts", "context", "unrelated"):
                e.stance, e.stance_reason = st["stance"], (st.get("reason") or "")[:400]
        c.verdict = row.get("verdict") if row.get("verdict") in VERDICTS else "UNVERIFIED"
        c.qualifiers = [q for q in row.get("qualifiers", []) if q in QUALIFIERS]
        c.confidence = row.get("confidence") if row.get("confidence") in ("low", "medium", "high") else "low"
        valid_refs = set(ev_ids)
        c.explanation = sanitize_citations(str(row.get("explanation") or ""), valid_refs)
        c.what_is_unknown = sanitize_citations(str(row.get("what_is_unknown") or ""), valid_refs)
        c.evidence_needed = sanitize_citations(str(row.get("evidence_needed") or ""), valid_refs)
        c.contradiction_notes = sanitize_citations(str(row.get("contradiction_notes") or ""), valid_refs) or None
    returned = {r.get("claim_id") for r in data.get("claims", []) if isinstance(r, dict)}
    for c in targets:
        if c.id not in returned:
            c.verdict, c.confidence = "UNVERIFIED", "low"
            c.explanation = c.explanation or "The analysis engine did not return an assessment for this claim."
        c.supporting_ids = [e.id for e in c.evidence if e.stance == "supports"]
        c.contradicting_ids = [e.id for e in c.evidence if e.stance == "contradicts"]
        apply_guardrails(c)
    all_ids = {e.id for c in targets for e in c.evidence}
    summary = sanitize_citations(str(data.get("overall_summary") or ""), all_ids)
    if any(c.explanation.startswith("[Guardrail]") for c in targets):
        summary += (" Note: automated guardrails changed one or more model verdicts to UNVERIFIED because the retrieved "
                    "evidence did not substantiate them; see the individual claims.")
    return summary.strip(), "gemini"


def overall_verdict(claims: list[Claim]) -> str | None:
    checked = [c for c in claims if c.checkworthy]
    if not checked:
        return "UNVERIFIED"
    vs = {c.verdict for c in checked}
    for v in ("FALSE", "MISLEADING", "UNVERIFIED"):
        if v in vs:
            return v
    return "TRUE"
