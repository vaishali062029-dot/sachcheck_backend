"""Markdown investigation report (downloadable)."""
from __future__ import annotations


def _esc(s: str | None) -> str:
    return (s or "").replace("\r", "").strip()


def build_markdown(doc: dict) -> str:
    L: list[str] = []
    L.append("# SachCheck AI — Investigation Report")
    L.append("*Evidence Before Belief.*\n")
    L.append(f"- **Investigation ID:** `{doc['id']}`")
    L.append(f"- **Created:** {doc.get('created_at')}")
    L.append(f"- **Input type:** {doc.get('input_type')}  ·  **Language:** {doc.get('detected_language')}")
    if doc.get("source_url"):
        L.append(f"- **Source URL:** {doc['source_url']}")
    L.append(f"- **Overall verdict:** **{doc.get('overall_verdict') or 'n/a'}**\n")
    if doc.get("overall_summary"):
        L.append(f"> {_esc(doc['overall_summary'])}\n")
    L.append("## Original submission\n")
    # quote each line instead of a code fence so user text cannot break out of the block
    L.append("\n".join("> " + ln for ln in _esc(doc.get("analyzed_text"))[:6000].split("\n")) + "\n")
    L.append("## Claims\n")
    for c in doc.get("claims", []):
        quals = ", ".join(c.get("qualifiers", []))
        L.append(f"### Claim {c['index'] + 1}: {c['verdict']}" + (f" ({quals})" if quals else ""))
        L.append(f"- **Original:** {_esc(c['original_text'])}")
        L.append(f"- **Normalized:** {_esc(c['normalized'])}")
        L.append(f"- **Assessment confidence:** {c.get('confidence')} *(confidence in the assessment, not probability of truth)*")
        L.append(f"\n{_esc(c.get('explanation'))}\n")
        if c.get("contradiction_notes"):
            L.append(f"**Conflicting sources:** {_esc(c['contradiction_notes'])}\n")
        evs = {e["id"]: e for e in c.get("evidence", [])}
        for label, key in (("Supporting evidence", "supporting_ids"), ("Contradicting evidence", "contradicting_ids")):
            L.append(f"**{label}:**")
            ids = c.get(key, [])
            if not ids:
                L.append("- none retrieved")
            for i in ids:
                e = evs.get(i)
                if e:
                    rating = f" — rated “{e['fact_check_rating']}”" if e.get("fact_check_rating") else ""
                    L.append(f"- [{_esc(e['title'])}]({e['url']}) — {e.get('publisher') or e['domain']}, {e.get('published_at') or 'date unknown'} ({e['kind']}){rating}")
            L.append("")
        ctx = [e for e in c.get("evidence", []) if e.get("stance") == "context"]
        if ctx:
            L.append("**Context:**")
            for e in ctx:
                L.append(f"- [{_esc(e['title'])}]({e['url']}) — {e.get('publisher') or e['domain']}")
            L.append("")
        L.append(f"**What remains unknown:** {_esc(c.get('what_is_unknown')) or '—'}  ")
        L.append(f"**Evidence that would help:** {_esc(c.get('evidence_needed')) or '—'}\n")
    if doc.get("signals"):
        L.append("## Manipulation warning signals\n*Warning signals are not proof that information is false.*\n")
        for s in doc["signals"]:
            L.append(f"- **{s['label']}** ({s['severity']}, {s['detector']}): {_esc(s['explanation'])} — “{_esc(s.get('excerpt'))[:160]}”")
        L.append("")
    L.append("## Evidence sources consulted\n")
    for i in doc.get("integrations", []):
        L.append(f"- {i['name']}: **{i['status']}** — {i['detail']}")
    L.append("\n## Limitations\n")
    L.append(_esc(doc.get("disclaimer")))
    L.append("\n**Recommended next steps:** open each cited source, check publication dates against the claim, and look for an "
             "official statement from the body the claim is about before sharing.")
    return "\n".join(L) + "\n"
