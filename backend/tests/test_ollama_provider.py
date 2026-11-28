"""OllamaProvider + provider configuration — unit tests with mocked HTTP.

No Ollama server is needed: every httpx.post call is intercepted. Passing these
tests does NOT show that a real Ollama server works; see the README for the
separate real-integration check.
"""
import json
import logging

import httpx
import pytest
from pydantic import ValidationError

from app.config import SUPPORTED_LLM_PROVIDERS, Settings
from app.services import llm as llm_mod
from app.services.llm import AnthropicProvider, LLMError, OllamaProvider, OpenAICompatibleProvider, Usage

OK_BODY = {"model": "qwen3:4b", "message": {"role": "assistant", "content": '{"answer": 5}'},
           "done": True, "done_reason": "stop", "prompt_eval_count": 31, "eval_count": 9}


class Recorder:
    """Stands in for httpx.post; records every call and returns a canned response."""

    def __init__(self, status=200, body=OK_BODY, raw: bytes | None = None, exc: Exception | None = None):
        self.status, self.body, self.raw, self.exc, self.calls = status, body, raw, exc, []

    def __call__(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.exc:
            raise self.exc
        req = httpx.Request("POST", url)
        if self.raw is not None:
            return httpx.Response(self.status, content=self.raw, request=req)
        return httpx.Response(self.status, json=self.body, request=req)

    @property
    def last(self):
        return self.calls[-1]


@pytest.fixture
def http(monkeypatch):
    def install(**kw):
        rec = Recorder(**kw)
        monkeypatch.setattr(llm_mod.httpx, "post", rec)
        return rec
    return install


def provider(**kw):
    args = {"model": "qwen3:4b", "api_key": "", "base_url": "", "timeout": 42.0, "max_tokens": 321} | kw
    return OllamaProvider(**args)


# ------------------------------------------------------------------ construction
def test_initialises_without_key_and_discards_any_key():
    assert provider().api_key == ""
    assert provider(api_key="sk-should-not-be-used").api_key == ""
    assert provider().base_url == "http://localhost:11434"
    assert provider(base_url="http://gpu-box:11434/").base_url == "http://gpu-box:11434"


# ------------------------------------------------------------------ request shape
def test_complete_json_request(http):
    rec = http()
    out = provider().complete_json("You are a planner.", "plan this")
    assert out == {"answer": 5}
    call = rec.last
    assert call["url"] == "http://localhost:11434/api/chat"
    assert call["timeout"] == 42.0
    body = call["json"]
    assert body["model"] == "qwen3:4b"
    assert body["stream"] is False
    assert body["format"] == "json"                         # native structured output
    assert body["options"] == {"num_predict": 321}          # max_tokens mapping (no extra options set)
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][1]["content"] == "plan this"
    system = body["messages"][0]["content"]
    assert system.startswith("You are a planner.")
    assert system.count(llm_mod.UNTRUSTED_NOTE) == 1        # applied exactly once


def test_schema_is_sent_as_format(http):
    rec = http()
    schema = {"type": "object", "properties": {"answer": {"type": "number"}}, "required": ["answer"]}
    assert provider().complete_json("s", "u", schema=schema) == {"answer": 5}
    assert rec.last["json"]["format"] == schema


def test_hosted_providers_accept_and_ignore_schema(http):
    rec = http(body={"content": [{"type": "text", "text": '{"a": 1}'}], "usage": {}})
    assert AnthropicProvider("m", "k", "", 5, 10).complete_json("s", "u", schema={"type": "object"}) == {"a": 1}
    assert "format" not in rec.last["json"]


def test_plain_complete_has_no_json_format_and_no_note(http):
    rec = http(body=OK_BODY | {"message": {"role": "assistant", "content": "hello"}})
    text, i, o = provider().complete("sys", "hi")
    assert text == "hello" and (i, o) == (31, 9)
    assert "format" not in rec.last["json"]
    assert llm_mod.UNTRUSTED_NOTE not in rec.last["json"]["messages"][0]["content"]


def test_never_sends_authorization_header(http):
    rec = http()
    provider(api_key="sk-secret").complete_json("s", "u")
    headers = {k.lower() for k in (rec.last.get("headers") or {})}
    assert "authorization" not in headers and "x-api-key" not in headers
    assert "sk-secret" not in json.dumps(rec.last["json"])


def test_custom_base_url(http):
    rec = http()
    provider(base_url="http://10.0.0.5:11434/").complete_json("s", "u")
    assert rec.last["url"] == "http://10.0.0.5:11434/api/chat"


# ------------------------------------------------------------------ response handling
def test_usage_extraction(http):
    http()
    usage = Usage()
    provider().complete_json("s", "u", usage)
    provider().complete_json("s", "u", usage)
    assert (usage.input_tokens, usage.output_tokens, usage.calls, usage.total) == (62, 18, 2, 80)


def test_missing_usage_counts_default_to_zero(http):
    http(body={"message": {"role": "assistant", "content": "{}"}, "done": True})
    assert provider().complete("s", "u")[1:] == (0, 0)


def test_thinking_is_never_returned_or_logged(http, caplog):
    secret_thoughts = "SECRET-CHAIN-OF-THOUGHT"
    http(body=OK_BODY | {"message": {"role": "assistant", "content": '{"answer": 5}',
                                     "thinking": secret_thoughts}})
    with caplog.at_level(logging.DEBUG):
        text, *_ = provider().complete("s", "u")
        out = provider().complete_json("s", "u")
    assert secret_thoughts not in text and out == {"answer": 5}
    assert secret_thoughts not in caplog.text


def test_inline_think_block_is_stripped(http):
    http(body=OK_BODY | {"message": {"role": "assistant",
                                     "content": '<think>private reasoning</think>\n{"answer": 7}'}})
    text, *_ = provider().complete("s", "u")
    assert "private reasoning" not in text
    assert provider().complete_json("s", "u") == {"answer": 7}


def test_python_json_validation_still_runs(http):
    http(body=OK_BODY | {"message": {"role": "assistant", "content": '{"answer": '}})
    with pytest.raises(LLMError, match="JSON"):
        provider().complete_json("s", "u")


@pytest.mark.parametrize("kw,match", [
    ({"raw": b"<html>bad gateway</html>"}, "not JSON"),
    ({"body": {"done": True}}, "missing message.content"),
    ({"body": {"message": {"role": "assistant", "content": None}}}, "missing message.content"),
    ({"body": ["not", "an", "object"]}, "missing message.content"),
])
def test_malformed_responses(http, kw, match):
    http(**kw)
    with pytest.raises(LLMError, match=match):
        provider().complete("s", "u")


def test_truncated_output(http):
    http(body=OK_BODY | {"done_reason": "length"})
    with pytest.raises(LLMError, match="cut off at num_predict=321"):
        provider().complete_json("s", "u")


# ------------------------------------------------------------------ failures -> LLMError
def test_http_errors(http):
    http(status=500, body={"error": "boom"})
    with pytest.raises(LLMError, match="Ollama API error 500: boom"):
        provider().complete("s", "u")
    http(status=404, body={"error": "model 'qwen3:4b' not found"})
    with pytest.raises(LLMError, match="ollama pull qwen3:4b"):
        provider().complete("s", "u")


@pytest.mark.parametrize("exc,match", [
    (httpx.ConnectError("Connection refused"), "Cannot connect to Ollama"),
    (httpx.ReadTimeout("timed out"), "did not respond within 42s"),
    (httpx.RemoteProtocolError("server disconnected"), "Cannot connect to Ollama"),
])
def test_connection_errors(http, exc, match):
    http(exc=exc)
    with pytest.raises(LLMError, match=match):
        provider().complete_json("s", "u")


# ------------------------------------------------------------------ configuration
def test_config_enables_ollama_with_empty_key():
    s = Settings(llm_provider="ollama", llm_model="qwen3:4b", llm_api_key="")
    assert s.llm_enabled
    assert Settings(llm_provider="  Ollama ", llm_model="qwen3:4b").llm_provider == "ollama"


def test_config_hosted_providers_still_need_a_key():
    assert Settings(llm_provider="anthropic", llm_model="m", llm_api_key="k").llm_enabled
    assert Settings(llm_provider="openai", llm_model="m", llm_api_key="k").llm_enabled
    with pytest.raises(ValidationError, match="requires LLM_API_KEY"):
        Settings(llm_provider="anthropic", llm_model="m", llm_api_key="")


def test_config_unsupported_provider_is_a_clear_error():
    with pytest.raises(ValidationError, match="Unsupported LLM_PROVIDER 'gemini'.*ollama, anthropic, openai"):
        Settings(llm_provider="gemini", llm_model="x")


def test_config_provider_without_model_is_an_error():
    with pytest.raises(ValidationError, match="requires LLM_MODEL"):
        Settings(llm_provider="ollama", llm_model="")


def test_config_and_registry_agree():
    assert set(SUPPORTED_LLM_PROVIDERS) == set(llm_mod._PROVIDERS)


def test_get_llm_builds_ollama_from_settings(monkeypatch):
    s = Settings(llm_provider="ollama", llm_model="qwen3:4b", llm_api_key="", llm_base_url="http://h:11434",
                 llm_timeout_s=99, llm_max_tokens=777)
    monkeypatch.setattr(llm_mod, "get_settings", lambda: s)
    p = llm_mod.get_llm()
    assert isinstance(p, OllamaProvider)
    assert (p.model, p.base_url, p.timeout, p.max_tokens, p.api_key) == ("qwen3:4b", "http://h:11434", 99, 777, "")


def test_unknown_provider_message_lists_ollama(monkeypatch):
    class Fake:                     # bypasses Settings validation to reach get_llm's own guard
        llm_enabled, llm_provider = True, "gemini"
    monkeypatch.setattr(llm_mod, "get_settings", lambda: Fake())
    with pytest.raises(LLMError, match="ollama, anthropic, openai"):
        llm_mod.get_llm()


# ------------------------------------------------------------------ extractive fallback
def test_no_provider_means_extractive(monkeypatch, library):
    s = Settings(llm_provider="", llm_model="", llm_api_key="")
    assert not s.llm_enabled
    monkeypatch.setattr(llm_mod, "get_settings", lambda: s)
    assert llm_mod.get_llm() is None
    from app.models.schemas import ResearchRequest
    from app.services import research
    run = research.get_run(research.run_sync(ResearchRequest(query="Northwind revenue")))
    assert run["status"] == "completed" and run["mode"] == "deterministic" and run["tokens"] == 0


# ------------------------------------------------------------------ Anthropic / OpenAI unchanged
def test_anthropic_request_unchanged(http):
    rec = http(body={"content": [{"type": "text", "text": '{"a": 1}'}],
                     "usage": {"input_tokens": 5, "output_tokens": 2}})
    usage = Usage()
    assert AnthropicProvider("claude-x", "sk-a", "", 30, 100).complete_json("sys", "u", usage) == {"a": 1}
    c = rec.last
    assert c["url"] == "https://api.anthropic.com/v1/messages"
    assert c["headers"]["x-api-key"] == "sk-a" and c["headers"]["anthropic-version"] == "2023-06-01"
    assert c["json"]["system"].count(llm_mod.UNTRUSTED_NOTE) == 1 and "format" not in c["json"]
    assert (usage.input_tokens, usage.output_tokens) == (5, 2)


def test_openai_request_unchanged(http):
    rec = http(body={"choices": [{"message": {"content": '{"b": 2}'}}],
                     "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    usage = Usage()
    assert OpenAICompatibleProvider("gpt-x", "sk-o", "", 30, 100).complete_json("sys", "u", usage) == {"b": 2}
    c = rec.last
    assert c["url"] == "https://api.openai.com/v1/chat/completions"
    assert c["headers"]["Authorization"] == "Bearer sk-o"
    assert c["json"]["messages"][0]["content"].count(llm_mod.UNTRUSTED_NOTE) == 1
    assert (usage.input_tokens, usage.output_tokens) == (7, 3)


# ------------------------------------------------------------------ tuning options, gate, health
def test_ollama_tuning_options(http):
    rec = http()
    provider(num_ctx=8192, temperature=0.2, think=False).complete_json("s", "u")
    body = rec.last["json"]
    assert body["options"] == {"num_predict": 321, "num_ctx": 8192, "temperature": 0.2}
    assert body["think"] is False


def test_get_llm_passes_ollama_tuning(monkeypatch):
    s = Settings(llm_provider="ollama", llm_model="qwen3:4b", llm_num_ctx=4096, llm_temperature=0.0, llm_think=False)
    monkeypatch.setattr(llm_mod, "get_settings", lambda: s)
    p = llm_mod.get_llm()
    assert (p.num_ctx, p.temperature, p.think) == (4096, 0.0, False)


def test_llm_calls_are_serialised_by_default(monkeypatch):
    import threading
    import time as _t
    s = Settings(max_concurrent_llm_calls=1)
    monkeypatch.setattr(llm_mod, "get_settings", lambda: s)
    state, lock = {"now": 0, "max": 0}, threading.Lock()

    class Slow(llm_mod.LLMProvider):
        def complete(self, system, user):
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            _t.sleep(0.05)
            with lock:
                state["now"] -= 1
            return "{}", 1, 1
    p = Slow("m", "", "", 1, 1)
    threads = [threading.Thread(target=p.complete_json, args=("s", "u")) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert state["max"] == 1
    s2 = Settings(max_concurrent_llm_calls=3)
    monkeypatch.setattr(llm_mod, "get_settings", lambda: s2)
    state["max"] = 0
    threads = [threading.Thread(target=p.complete_json, args=("s", "u")) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert 1 < state["max"] <= 3


def test_ollama_health_states(monkeypatch):
    p = provider(base_url="http://h:1")
    ok = lambda status, body, m="GET": httpx.Response(status, json=body, request=httpx.Request(m, "http://h"))
    monkeypatch.setattr(llm_mod.httpx, "get", lambda *a, **k: ok(200, {"version": "0.9.0"}))
    monkeypatch.setattr(llm_mod.httpx, "post", lambda *a, **k: ok(200, {}, "POST"))
    h = p.health()
    assert h["reachable"] and h["model_available"] and h["version"] == "0.9.0" and h["error"] is None
    monkeypatch.setattr(llm_mod.httpx, "post", lambda *a, **k: ok(404, {"error": "not found"}, "POST"))
    h = p.health()
    assert h["reachable"] and not h["model_available"] and "ollama pull qwen3:4b" in h["error"]

    def down(*a, **k):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(llm_mod.httpx, "get", down)
    assert not p.health()["reachable"]


def test_hosted_health_makes_no_api_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not call a paid API")
    monkeypatch.setattr(llm_mod.httpx, "post", boom)
    monkeypatch.setattr(llm_mod.httpx, "get", boom)
    h = AnthropicProvider("m", "sk-x", "", 5, 10).health()
    assert h["checked"] is False and h["reachable"] is None


def test_status_endpoint_never_exposes_key(library, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    s = Settings(llm_provider="anthropic", llm_model="m", llm_api_key="sk-secret-999")
    monkeypatch.setattr(llm_mod, "get_settings", lambda: s)
    with TestClient(app) as c:
        r = c.get("/api/llm/status")
        assert r.status_code == 200 and "sk-secret-999" not in r.text
        assert r.json()["provider"] == "anthropic" and r.json()["health"]["checked"] is False


def test_runner_crash_is_retried_once(monkeypatch):
    calls = []

    def post(url, **kw):
        calls.append(1)
        req = httpx.Request("POST", url)
        if len(calls) == 1:
            return httpx.Response(500, json={"error": "model runner has unexpectedly stopped"}, request=req)
        return httpx.Response(200, json=OK_BODY, request=req)
    monkeypatch.setattr(llm_mod.httpx, "post", post)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    assert provider().complete_json("s", "u") == {"answer": 5} and len(calls) == 2


def test_runner_crash_twice_is_an_error(monkeypatch):
    monkeypatch.setattr(llm_mod.httpx, "post", lambda url, **kw: httpx.Response(
        500, json={"error": "model runner has unexpectedly stopped"}, request=httpx.Request("POST", url)))
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    with pytest.raises(LLMError, match="unexpectedly stopped"):
        provider().complete("s", "u")
