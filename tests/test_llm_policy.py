"""Gemini retry/failover policy (mock transport; no network)."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from app.services import llm


class _Settings:
    gemini_api_key = "test-key"
    gemini_models = ["primary-model", "fallback-model"]


def _patch(monkeypatch, handler):
    calls: list[str] = []
    real_client = httpx.AsyncClient

    def wrapped(request: httpx.Request) -> httpx.Response:
        model = request.url.path.rsplit("/", 1)[-1].split(":")[0]
        calls.append(model)
        return handler(model, len([c for c in calls if c == model]))

    monkeypatch.setattr(llm, "get_settings", lambda: _Settings())
    monkeypatch.setattr(llm, "RETRY_PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(llm.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(wrapped), **kw))
    return calls


OK = {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}


def test_overloaded_model_fails_over_after_one_retry(monkeypatch):
    calls = _patch(monkeypatch, lambda m, n: httpx.Response(503) if m == "primary-model" else httpx.Response(200, json=OK))
    _resp, model = asyncio.run(llm._call({}))
    assert model == "fallback-model"
    assert calls == ["primary-model", "primary-model", "fallback-model"]


def test_transient_503_recovers_on_same_model(monkeypatch):
    calls = _patch(monkeypatch, lambda m, n: httpx.Response(503) if n == 1 else httpx.Response(200, json=OK))
    _resp, model = asyncio.run(llm._call({}))
    assert model == "primary-model" and calls == ["primary-model", "primary-model"]


def test_timeout_fails_over_immediately(monkeypatch):
    def handler(m, n):
        if m == "primary-model":
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json=OK)
    calls = _patch(monkeypatch, handler)
    _resp, model = asyncio.run(llm._call({}))
    assert model == "fallback-model" and calls == ["primary-model", "fallback-model"]


def test_all_models_down_raises_without_leaking_body(monkeypatch):
    _patch(monkeypatch, lambda m, n: httpx.Response(503, text="secret upstream detail"))
    with pytest.raises(llm.LLMUnavailable) as exc:
        asyncio.run(llm._call({}))
    assert "secret" not in str(exc.value) and "HTTP 503" in str(exc.value)
