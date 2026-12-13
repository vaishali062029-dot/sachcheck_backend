"""Source intelligence: transparent, documented source categorisation and independence grouping.

We deliberately do NOT compute an opaque numeric "credibility score". Instead each source gets:
- a category (government / fact_checker / wire / news / reference / other) from a published allow-list,
- a primary/secondary flag (official government & intergovernmental domains = primary),
- an independence group so syndicated / same-publisher items are not counted as independent corroboration.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

GOVERNMENT_SUFFIXES = (".gov.in", ".nic.in", ".gov", ".gov.uk", ".mil", ".europa.eu")
GOVERNMENT_DOMAINS = {"pib.gov.in", "who.int", "un.org", "rbi.org.in", "eci.gov.in", "mygov.in", "india.gov.in", "worldbank.org", "imf.org", "isro.gov.in"}
# IFCN signatories / established fact-checkers (see docs/research/RESEARCH_REPORT.md)
FACT_CHECKERS = {
    "altnews.in", "boomlive.in", "factly.in", "vishvasnews.com", "newschecker.in", "factcrescendo.com", "newsmeter.in",
    "newsmobile.in", "dfrac.org", "snopes.com", "politifact.com", "fullfact.org", "factcheck.org", "leadstories.com",
    "factcheck.afp.com", "logicallyfacts.com", "thip.media", "youturn.in", "digiteye.in",
}
FACT_CHECK_PATHS = (("indiatoday.in", "/fact-check"), ("reuters.com", "/fact-check"), ("thequint.com", "/webqoof"),
                    ("aajtak.in", "/fact-check"), ("newsmeter.in", "/fact-check"), ("thelogicalindian.com", "/fact-check"),
                    ("indianexpress.com", "/fact-check"), ("timesofindia.indiatimes.com", "/fact-check"))
WIRE = {"reuters.com", "apnews.com", "afp.com", "ptinews.com", "aninews.in", "ians.in", "uniindia.com", "bloomberg.com"}
REFERENCE = {"wikipedia.org", "britannica.com"}
# Forums, social networks, video platforms and blog hosts: anyone (or any chatbot) can post there, so such items are
# shown as context but never count as decisive evidence for a verdict (see analysis.apply_guardrails).
USER_GENERATED = {"quora.com", "reddit.com", "threads.com", "threads.net", "x.com", "twitter.com", "facebook.com",
                  "instagram.com", "youtube.com", "youtu.be", "medium.com", "blogspot.com", "wordpress.com",
                  "linkedin.com", "t.me", "telegram.me", "sharechat.com", "kooapp.com", "tumblr.com", "substack.com"}
NEWS = {
    "thehindu.com", "indianexpress.com", "hindustantimes.com", "timesofindia.indiatimes.com", "ndtv.com", "indiatoday.in",
    "livemint.com", "economictimes.indiatimes.com", "business-standard.com", "thequint.com", "scroll.in", "thewire.in",
    "news18.com", "aajtak.in", "bhaskar.com", "jagran.com", "amarujala.com", "zeenews.india.com", "abplive.com",
    "deccanherald.com", "theprint.in", "firstpost.com", "moneycontrol.com", "bbc.com", "bbc.co.uk", "cnn.com",
    "nytimes.com", "theguardian.com", "washingtonpost.com", "aljazeera.com", "dw.com", "france24.com", "npr.org",
    "indiatvnews.com", "republicworld.com", "tribuneindia.com", "telegraphindia.com", "newindianexpress.com",
    "news.google.com", "financialexpress.com", "outlookindia.com", "lokmat.com", "navbharattimes.indiatimes.com",
}
TWO_LEVEL_SLD = {"co", "gov", "nic", "ac", "org", "net", "com", "edu", "res", "gen", "firm", "ind"}
WIRE_DOMAIN_NAMES = {"reuters.com": "REUTERS", "apnews.com": "AP", "afp.com": "AFP", "ptinews.com": "PTI",
                      "aninews.in": "ANI", "ians.in": "IANS", "uniindia.com": "UNI"}
WIRE_MARKERS = re.compile(r"\((PTI|ANI|IANS|Reuters|AP|AFP|UNI)\)|\b(PTI|ANI|IANS)\b", re.I)


def host_of(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def registrable_domain(host: str) -> str:
    labels = [p for p in host.split(".") if p]
    if len(labels) >= 3 and labels[-2] in TWO_LEVEL_SLD and len(labels[-1]) == 2:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else host


def _matches(host: str, domains: set[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def categorize(url: str, kind: str) -> tuple[str, bool]:
    """Return (source_category, is_primary)."""
    host = host_of(url)
    path = urlparse(url).path.lower() if url else ""
    if host.endswith(GOVERNMENT_SUFFIXES) or _matches(host, GOVERNMENT_DOMAINS):
        return "government", True
    if _matches(host, FACT_CHECKERS) or any(_matches(host, {d}) and path.startswith(p) for d, p in FACT_CHECK_PATHS):
        return "fact_checker", False
    if kind == "fact_check":
        return "fact_checker", False
    if _matches(host, WIRE):
        return "wire", False
    if _matches(host, REFERENCE):
        return "reference", False
    if _matches(host, USER_GENERATED):
        return "user_generated", False
    if _matches(host, NEWS):
        return "news", False
    return "other", False


def _title_tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"\w+", title.lower()) if len(w) > 2}


def assign_independence(evidence: list[dict]) -> None:
    """Group items that are not independent: same registrable publisher domain, same wire-service origin,
    or near-duplicate headlines (Jaccard >= 0.7) across outlets (syndication/copying)."""
    groups: list[tuple[str, set[str]]] = []
    for ev in evidence:
        text = f"{ev.get('title', '')} {ev.get('excerpt', '')}"
        wire = WIRE_MARKERS.search(text)
        pub_domain = registrable_domain(ev.get("publisher_domain") or ev.get("domain") or "")
        if pub_domain in WIRE_DOMAIN_NAMES:  # the wire agency itself and its syndicated copies share one group
            group = f"wire:{WIRE_DOMAIN_NAMES[pub_domain]}"
        elif wire:
            group = f"wire:{wire.group(0).strip('()').upper()}"
        else:
            group = f"pub:{pub_domain}"
        toks = _title_tokens(ev.get("title", ""))
        for gname, gtoks in groups:
            if toks and gtoks and len(toks & gtoks) / len(toks | gtoks) >= 0.7:
                group = gname
                break
        groups.append((group, toks))
        ev["independence_group"] = group
