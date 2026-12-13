"""End-to-end evaluation harness (scikit-learn metrics).

Runs every labelled claim through the LIVE running API (same path a user takes) and reports precision / recall / F1 /
confusion matrix plus evidence coverage. Results are written only from real runs — nothing is estimated or invented.

Usage (from backend/):  .venv/Scripts/python eval/evaluate.py --api http://127.0.0.1:8000
Input  : eval/seed_claims.jsonl  — one JSON object per line: {"claim", "label", "lang", "note"}
Output : ../docs/evaluation/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

LABELS = ["TRUE", "FALSE", "MISLEADING", "UNVERIFIED"]


def run_one(client: httpx.Client, api: str, text: str) -> dict:
    r = client.post(f"{api}/api/investigations", data={"mode": "text", "text": text, "output_language": "en"})
    r.raise_for_status()
    inv_id = r.json()["id"]
    for _ in range(180):
        d = client.get(f"{api}/api/investigations/{inv_id}").json()
        if d["status"] in ("completed", "failed"):
            return d
        time.sleep(1.5)
    raise TimeoutError(inv_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default=str(Path(__file__).with_name("seed_claims.jsonl")))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "docs" / "evaluation" / "RESULTS.md"))
    ap.add_argument("--pause", type=float, default=8.0, help="seconds between items (free-tier + API rate limits)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    y_true, y_pred, details = [], [], []
    with httpx.Client(timeout=60) as client:
        for i, row in enumerate(rows):
            t0 = time.time()
            try:
                d = run_one(client, args.api, row["claim"])
                pred = d.get("overall_verdict") or "UNVERIFIED"
                n_ev = sum(len(c.get("evidence", [])) for c in d.get("claims", []))
                n_fc = sum(1 for c in d.get("claims", []) for e in c.get("evidence", []) if e.get("kind") == "fact_check")
                note = d.get("id", "") + ("" if d.get("status") == "completed" else f" FAILED: {d.get('error')}")
            except Exception as exc:  # a failed run is scored as UNVERIFIED and reported, never silently dropped
                pred, n_ev, n_fc, note = "UNVERIFIED", 0, 0, f"ERROR {type(exc).__name__}"
            secs = time.time() - t0
            y_true.append(row["label"])
            y_pred.append(pred)
            details.append((row, pred, n_ev, n_fc, secs, note))
            print(f"[{i + 1}/{len(rows)}] gold={row['label']:<10} pred={pred:<10} ev={n_ev} fc={n_fc} {secs:5.0f}s {note} :: {row['claim'][:60]}", flush=True)
            time.sleep(args.pause)
        health = client.get(f"{args.api}/api/health").json()  # after the run, so provider status is the observed one

    present = [l for l in LABELS if l in y_true or l in y_pred]
    report = classification_report(y_true, y_pred, labels=present, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=present)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="macro", zero_division=0)
    decided = [(t, pr) for t, pr in zip(y_true, y_pred) if pr != "UNVERIFIED"]
    precision_when_decided = sum(t == pr for t, pr in decided) / len(decided) if decided else 0.0
    coverage = sum(1 for d in details if d[2] > 0) / len(details)
    fc_cov = sum(1 for d in details if d[3] > 0) / len(details)
    lat = sorted(d[4] for d in details)
    lat_med = lat[len(lat) // 2]

    L = ["# SachCheck AI — End-to-end evaluation results", "",
         f"- Run at: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
         f"- Dataset: `{Path(args.data).name}` (n = {len(rows)}), provenance in docs/evaluation/EVALUATION_METHOD.md",
         f"- AI engine: {health['ai_engine']['status']} ({health['ai_engine']['detail']})",
         "- Providers: " + ", ".join(f"{i['name']}={i['status']}" for i in health["integrations"]), "",
         "> Small hand-curated seed set: results show pipeline behaviour; they are NOT a statistically significant benchmark.", "",
         "## Summary", "", "| Metric | Value |", "|---|---|",
         f"| Macro precision | {p:.3f} |", f"| Macro recall | {r:.3f} |", f"| Macro F1 | {f:.3f} |",
         f"| Accuracy when a decisive verdict was given (non-UNVERIFIED) | {precision_when_decided:.3f} ({len(decided)} items) |",
         f"| Evidence coverage (items with >=1 retrieved evidence) | {coverage:.3f} |",
         f"| Published fact-check coverage (items with >=1 Google Fact Check match kept) | {fc_cov:.3f} |",
         f"| End-to-end latency per item (median / max, seconds) | {lat_med:.0f} / {lat[-1]:.0f} |", "",
         "## Classification report", "", "```", report, "```", "",
         "## Confusion matrix (rows = gold, cols = predicted)", "",
         "| gold \\ pred | " + " | ".join(present) + " |", "|---|" + "---|" * len(present)]
    for lab, row in zip(present, cm):
        L.append(f"| {lab} | " + " | ".join(str(x) for x in row) + " |")
    L += ["", "## Per-item results", "",
          "| # | Lang | Gold | Predicted | Evidence | Fact-checks | Seconds | Investigation | Claim |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, (row, pred, n, nfc, secs, note) in enumerate(details):
        mark = "" if pred == row["label"] else " ✗"
        L.append(f"| {i + 1} | {row.get('lang', '')} | {row['label']} | {pred}{mark} | {n} | {nfc} | {secs:.0f} | {note} | {row['claim'][:80]} |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(report)
    print("written:", out)


if __name__ == "__main__":
    main()
