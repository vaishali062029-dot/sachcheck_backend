"""Google Fact Check Tools (claims:search) integration tests.

- Contract tests use httpx.MockTransport (deterministic, offline): field mapping, verbatim ratings, empty results,
  HTTP errors, quota retry, timeouts, Hindi languageCode.
- test_real_api_connectivity calls the REAL API with the key from backend/.env (skipped when no key is configured).
"""
from __future__ import annotations

import asyncio
import os

import httpx
import pytest

from app.config import get_settings
from app.services import retrieval
from app.services.retrieval import FACTCHECK_ENDPOINT, google_fact_check, parse_claim_reviews

SAMPLE = {
    "claims": [
        {
            "text": "UNESCO declared Jana Gana Mana the best national anthem in the world",
            "claimant": "Viral social media posts",
            "claimDate": "2016-03-10T00:00:00Z",
            "claimReview": [
                {"publisher": {"name": "Snopes.com", "site": "snopes.com"}, "url": "https://www.snopes.com/fact-check/unesco-india-national-anthem/",
                 "title": "Did UNESCO Declare India's National Anthem the World's Best?", "reviewDate": "2016-03-14T03:44:58Z",
                 "textualRating": "False", "languageCode": "en"},
                {"publisher": {"site": "factly.in"}, "url": "https://factly.in/x", "title": "", "reviewDate": "2019-03-19T00:00:00Z",
                 "textualRating": "Mostly False — old hoax", "languageCode": "en"},
                {"publisher": {"name": "Dup"}, "url": "https://www.snopes.com/fact-check/unesco-india-national-anthem/", "textualRating": "False"},
                {"publisher": {"name": "NoUrl"}, "textualRating": "False"},
                {"publisher": {"name": "Bad"}, "url": "javascript:alert(1)", "textualRating": "False"},
            ],
        }
    ]
}


@pytest.fixture()
def fc_key(monkeypatch):
    monkeypatch.setenv("FACTCHECK_API_KEY", "test-key-not-real")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _run(handler, query="UNESCO anthem", lang="en", language_code=None):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await google_fact_check(client, query, lang, language_code=language_code)
    return asyncio.run(go())


def test_field_mapping_and_verbatim_ratings():
    items = parse_claim_reviews(SAMPLE)
    assert len(items) == 2  # duplicate URL, missing URL and non-http URL dropped
    a, b = items
    assert a["kind"] == "fact_check" and a["provider"] == "Google Fact Check Tools"
    assert a["publisher"] == "Snopes.com" and a["fact_check_rating"] == "False"
    assert a["claim_reviewed"].startswith("UNESCO declared") and a["claimant"] == "Viral social media posts"
    assert a["published_at"] == "2016-03-14T03:44:58Z" and a["claim_date"] == "2016-03-10T00:00:00Z"
    assert a["review_language"] == "en" and a["url"].startswith("https://www.snopes.com/")
    assert b["publisher"] == "factly.in"                      # falls back to publisher.site
    assert b["fact_check_rating"] == "Mostly False — old hoax"  # original rating preserved verbatim
    assert b["title"]                                          # empty title falls back to the reviewed claim text


def test_request_uses_official_endpoint_and_params(fc_key):
    seen = {}

    def handler(req: httpx.Request):
        seen["url"] = str(req.url).split("?")[0]
        seen["params"] = dict(req.url.params)
        seen["header_key"] = req.headers.get("x-goog-api-key")
        return httpx.Response(200, json=SAMPLE)

    res = _run(handler, query="यूनेस्को राष्ट्रगान", lang="hi", language_code="hi")
    assert seen["url"] == FACTCHECK_ENDPOINT
    assert seen["params"]["query"] == "यूनेस्को राष्ट्रगान" and seen["params"]["languageCode"] == "hi"
    assert seen["header_key"] == "test-key-not-real"   # key travels in a header...
    assert "key" not in seen["params"]                 # ...never in the URL, which ends up in logs
    assert res.status == "live" and len(res.items) == 2 and "HTTP 200" in res.detail


def test_empty_result_is_never_fabricated(fc_key):
    res = _run(lambda req: httpx.Response(200, json={}))
    assert res.status == "live" and res.items == [] and "no published fact-check matched" in res.detail


@pytest.mark.parametrize("code,expect", [(400, "invalid request"), (403, "API key rejected"), (404, "unexpected response")])
def test_http_errors_reported(fc_key, code, expect):
    res = _run(lambda req: httpx.Response(code, json={"error": {"message": "secret details"}}))
    assert res.status == "error" and expect in res.detail and "secret" not in res.detail and res.items == []


def test_quota_retry_then_success(fc_key, monkeypatch):
    _orig_sleep = asyncio.sleep; monkeypatch.setattr(retrieval.asyncio, "sleep", lambda s: _orig_sleep(0))
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(429) if calls["n"] == 1 else httpx.Response(200, json=SAMPLE)

    res = _run(handler)
    assert calls["n"] == 2 and res.status == "live" and len(res.items) == 2


def test_quota_exhausted(fc_key, monkeypatch):
    _orig_sleep = asyncio.sleep; monkeypatch.setattr(retrieval.asyncio, "sleep", lambda s: _orig_sleep(0))
    res = _run(lambda req: httpx.Response(429))
    assert res.status == "error" and "quota" in res.detail


def test_timeout(fc_key):
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)

    res = _run(handler)
    assert res.status == "error" and "timed out" in res.detail


def test_malformed_json(fc_key):
    res = _run(lambda req: httpx.Response(200, content=b"<html>not json</html>"))
    assert res.status == "error" and "malformed" in res.detail


def test_missing_key(monkeypatch):
    monkeypatch.setenv("FACTCHECK_API_KEY", "")
    get_settings.cache_clear()
    res = _run(lambda req: httpx.Response(200, json=SAMPLE))
    get_settings.cache_clear()
    assert res.status == "unavailable" and res.items == []


def test_fallback_preserves_rating_without_auto_verdict():
    from app.models import Claim, Evidence
    from app.services import analysis

    ev = Evidence(id="ev_1", kind="fact_check", provider="Google Fact Check Tools", title="t", url="https://factly.in/x",
                  domain="factly.in", publisher="FACTLY", fact_check_rating="FALSE", relevance=0.8)
    c = Claim(original_text="x", normalized="x", evidence=[ev])
    analysis._fallback_verdicts([c], "en")
    assert c.verdict == "UNVERIFIED"                     # rating NOT auto-converted into a verdict
    assert "“FALSE”" in c.explanation and "FACTLY" in c.explanation
    assert "FALSE" in ev.stance_reason and ev.stance == "context"


# ---------------- REAL API connectivity ----------------
def _real_key() -> str:
    get_settings.cache_clear()
    key = get_settings().factcheck_api_key
    return key if key and not os.environ.get("CI_OFFLINE") else ""


@pytest.mark.skipif(not _real_key(), reason="FACTCHECK_API_KEY not configured in backend/.env")
def test_real_api_connectivity():
    async def go():
        async with httpx.AsyncClient(timeout=15) as client:
            en = await google_fact_check(client, "UNESCO Jana Gana Mana best national anthem", "en")
            hi = await google_fact_check(client, "यूनेस्को राष्ट्रगान", "hi", language_code="hi")
            none = await google_fact_check(client, "zzqxv nonexistent claim 98765 qwpl", "en")
            return en, hi, none

    en, hi, none = asyncio.run(go())
    print("\nREAL API:", en.detail, "|", hi.detail, "|", none.detail)
    assert en.status == "live", en.detail
    assert en.items and all(i["url"].startswith("https://") and i["fact_check_rating"] for i in en.items)
    assert hi.status == "live" and all(i["review_language"] in (None, "hi") for i in hi.items)
    assert none.status == "live" and none.items == []
