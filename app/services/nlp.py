"""Lightweight, transparent text heuristics: language detection, sentence splitting, rule-based manipulation signals.

Signals are *warning indicators*, never proof of falsity. Every rule is documented in docs/architecture/AI_PIPELINE.md.
"""
from __future__ import annotations

import re

from app.models import Signal

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")
HINGLISH_MARKERS = {
    "hai", "hain", "nahi", "nahin", "kya", "ke", "ki", "ka", "ko", "se", "mein", "me", "aur", "bhi", "sab", "log",
    "sarkar", "yojana", "karo", "kare", "karein", "jaldi", "bhai", "abhi", "kal", "milega", "milenge", "diya", "gaya",
    "wala", "wali", "hoga", "hogi", "raha", "rahi", "sirf", "sabhi", "apne", "apko", "aapko", "kyunki", "lekin", "toh",
}


def detect_language(text: str) -> str:
    t = text or ""
    dev, lat = len(DEVANAGARI.findall(t)), len(LATIN.findall(t))
    if dev + lat == 0:
        return "other"
    if dev / (dev + lat) > 0.3:
        return "hi"
    tokens = re.findall(r"[a-z]+", t.lower())
    hits = sum(1 for tok in tokens if tok in HINGLISH_MARKERS)
    if tokens and (hits >= 3 or hits / max(len(tokens), 1) > 0.12):
        return "hinglish"
    return "en"


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text or "")
    return [p.strip(" \t-•*") for p in parts if len(p.strip()) > 3]


def _first(pattern: re.Pattern, text: str) -> str | None:
    m = pattern.search(text)
    if not m:
        return None
    start, end = max(0, m.start() - 40), min(len(text), m.end() + 40)
    return text[start:end].strip()


URGENCY = re.compile(
    r"\b(urgent|breaking|immediately|share (this )?(before|now|with)|forward (this|to)|send (this )?to (all|every)|"
    r"before (it'?s|it is) deleted|last date|hurry|jaldi|turant|abhi share|sabko bhejo|share karo|forward karo)\b|"
    r"(जल्दी|तुरंत|शेयर करें|आगे भेजें|सभी को भेजें|फॉरवर्ड करें)", re.I)
SENSATIONAL = re.compile(
    r"\b(shocking|unbelievable|miracle|100% (true|guaranteed|confirmed)|exposed|you won'?t believe|bombshell|"
    r"secret(ly)? revealed|chaunk|sansani|viral sach)\b|(चौंकाने|सनसनी|बड़ा खुलासा|हैरान)", re.I)
EMOTIONAL = re.compile(
    r"\b(outrage|shame|traitor|destroy|danger(ous)?|panic|scared|disgusting|wake up|beware|alert)\b|"
    r"(शर्म|गद्दार|खतरा|सावधान|डर)", re.I)
FORWARD_CHAIN = re.compile(r"\b(forwarded( many times)?|fwd:|as received|copy ?paste|copied)\b|(फॉरवर्डेड|जैसा मिला)", re.I)
STATISTIC = re.compile(r"(\d+(\.\d+)?\s?%|₹\s?[\d,]+|rs\.?\s?[\d,]+|\b\d[\d,]*\s?(lakh|crore|million|billion|लाख|करोड़))", re.I)
ATTRIBUTION = re.compile(
    r"\b(according to|said|says|stated|reported|report|source[sd]?|study|survey|official(ly)?|announced|"
    r"press release|ministry|department|pib|reuters|pti|ani)\b|(के अनुसार|ने कहा|बताया|रिपोर्ट|मंत्रालय|सूत्रों)", re.I)
ABS_DATE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}|"
    r"\d{1,2} (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*|(19|20)\d{2})\b|"
    r"(जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर)", re.I)
REL_DATE = re.compile(
    r"\b(yesterday|today|tomorrow|next week|last week|this week|recently|kal|aaj|parso|agle hafte)\b|(कल|आज|अगले हफ्ते|हाल ही)", re.I)


def rule_signals(text: str) -> list[Signal]:
    t = text or ""
    out: list[Signal] = []
    if ex := _first(URGENCY, t):
        out.append(Signal(type="artificial_urgency", label="Artificial urgency / share pressure", severity="medium", excerpt=ex,
                          explanation="Pressure to act or share quickly is a common tactic in viral misinformation; it discourages checking."))
    caps = re.findall(r"\b[A-Z]{4,}\b", t)
    if (ex := _first(SENSATIONAL, t)) or len(caps) >= 4 or t.count("!") >= 4:
        out.append(Signal(type="sensational_language", label="Sensational language", severity="medium",
                          excerpt=ex or (" ".join(caps[:6]) if caps else "multiple exclamation marks"),
                          explanation="Exaggerated wording, ALL-CAPS or repeated exclamation marks aim at emotion rather than information."))
    if ex := _first(EMOTIONAL, t):
        out.append(Signal(type="emotional_manipulation", label="Emotionally charged framing", severity="low", excerpt=ex,
                          explanation="Fear, anger or outrage cues can reduce critical evaluation of a claim."))
    if ex := _first(FORWARD_CHAIN, t):
        out.append(Signal(type="forward_chain", label="Forwarded-message pattern", severity="low", excerpt=ex,
                          explanation="The text looks like a chain forward; its original author and source are unknown."))
    has_attr = bool(ATTRIBUTION.search(t))
    if (ex := _first(STATISTIC, t)) and not has_attr:
        out.append(Signal(type="unsupported_statistic", label="Statistic without a cited source", severity="medium", excerpt=ex,
                          explanation="Specific numbers are presented without saying where they come from."))
    if not has_attr and len(t) > 60:
        out.append(Signal(type="missing_attribution", label="No attribution to a source", severity="medium", excerpt=t[:100],
                          explanation="The message does not name who said it or where it was published, so it cannot be traced to an origin."))
    if (ex := _first(REL_DATE, t)) and not ABS_DATE.search(t):
        out.append(Signal(type="missing_date", label="Relative time without a date", severity="medium", excerpt=ex,
                          explanation="Words like 'yesterday' or 'next week' without an actual date let old news be recirculated as new."))
    return out


def merge_signals(rules: list[Signal], ai: list[Signal]) -> list[Signal]:
    seen = {s.type for s in rules}
    return rules + [s for s in ai if s.type not in seen or s.type == "other"]
