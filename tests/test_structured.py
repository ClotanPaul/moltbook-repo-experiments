"""The shared structured LLM call, against fake SDK modules: no network, no API key."""
import sys
import types

import pytest

from moltsafe import structured as S
from moltsafe import extract as X
from moltsafe.verify import artifacts as A
from moltsafe.verify import judge as J


def ns(**k):
    return types.SimpleNamespace(**k)


def strict_ok(schema, path="$"):
    """OpenAI strict mode: every object closed, every property required."""
    if schema.get("type") == "object":
        assert schema.get("additionalProperties") is False, path
        assert set(schema.get("required", [])) == set(schema["properties"]), path
        for k, v in schema["properties"].items():
            strict_ok(v, f"{path}.{k}")
    if schema.get("type") == "array":
        strict_ok(schema["items"], path + "[]")


def test_schemas_are_strict_mode_compatible():
    for schema in (J.SCHEMA, A.SCHEMA, X.SCHEMA):
        strict_ok(schema)


def test_provider_follows_the_model_name():
    assert S.provider("gpt-5.5") == "openai"
    assert S.provider("claude-opus-5-5") == "anthropic"
    with pytest.raises(SystemExit):
        S.provider("m")
    with pytest.raises(SystemExit):
        S.check("gpt-5.5", "max")                       # OpenAI efforts stop at xhigh
    S.check("claude-opus-5-5", "max")


def fake_openai(monkeypatch, response, sent):
    class OpenAIError(Exception):
        pass

    class APIError(OpenAIError):
        message = "x"

    class APIStatusError(APIError):
        status_code = 500

    class RateLimitError(APIStatusError):
        pass

    class APIConnectionError(APIError):
        pass

    class Client:
        def __init__(self, **k):
            sent["client_options"] = k
            self.responses = ns(create=lambda **kw: sent.update(kw) or response)

    mod = types.ModuleType("openai")
    mod.OpenAI, mod.OpenAIError, mod.APIStatusError = Client, OpenAIError, APIStatusError
    mod.RateLimitError, mod.APIConnectionError = RateLimitError, APIConnectionError
    monkeypatch.setitem(sys.modules, "openai", mod)
    return mod


def oa_response(parts, status="completed", reason=None):
    return ns(model="gpt-5.5-2026-04-23", status=status, incomplete_details=ns(reason=reason) if reason else None,
              usage=ns(model_dump=lambda: {"output_tokens": 7}),
              output=[ns(type="reasoning"), ns(type="message", content=parts)])


def test_openai_call_shape_and_result(monkeypatch):
    sent = {}
    fake_openai(monkeypatch, oa_response([ns(type="output_text", text='{"labels": []}')]), sent)
    r = S.call_structured("SYS", "PROMPT", A.SCHEMA, "gpt-5.5", "high", True, 64000, "artifact_labels", sdk_retries=0)
    assert sent["client_options"]["max_retries"] == 0
    assert r["status"] == "ok" and r["output"] == {"labels": []} and r["served_model"] == "gpt-5.5-2026-04-23"
    assert sent["instructions"] == "SYS" and sent["input"][0]["content"] == "PROMPT" and sent["store"] is False
    assert sent["reasoning"] == {"effort": "high"} and sent["max_output_tokens"] == 64000
    fmt = sent["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True and fmt["name"] == "artifact_labels"
    assert fmt["schema"] is A.SCHEMA


def test_openai_refusal_and_truncation_are_not_verdicts(monkeypatch):
    fake_openai(monkeypatch, oa_response([ns(type="refusal", refusal="I can't help with that.")]), {})
    r = S.call_structured("S", "P", J.SCHEMA, "gpt-5.5")
    assert r["status"] == "refused" and "output" not in r
    fake_openai(monkeypatch, oa_response([], status="incomplete", reason="content_filter"), {})
    assert S.call_structured("S", "P", J.SCHEMA, "gpt-5.5")["status"] == "refused"
    fake_openai(monkeypatch, oa_response([ns(type="output_text", text='{"lab')], "incomplete", "max_output_tokens"), {})
    r = S.call_structured("S", "P", J.SCHEMA, "gpt-5.5")
    assert r["status"] == "error" and "max_output_tokens" in r["error"] and "output" not in r


def test_openai_without_key_stops_with_a_hint(monkeypatch):
    mod = fake_openai(monkeypatch, None, {})

    def no_key(**k):
        raise mod.OpenAIError("The api_key client option must be set")
    mod.OpenAI = no_key
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        S.call_structured("S", "P", J.SCHEMA, "gpt-5.5")


def test_anthropic_call_records_the_served_fallback_model(monkeypatch):
    sent = {}
    resp = ns(model="claude-opus-4-8", stop_reason="end_turn", usage=ns(to_dict=lambda: {}),
              content=[ns(type="text", text='{"a": 1}')])

    class Client:
        def __init__(self, **k):
            assert k["max_retries"] == 0
            self.beta = ns(messages=ns(create=lambda **kw: sent.update(kw) or resp))
            self.messages = ns(create=lambda **kw: sent.update(kw, plain=True) or resp)

    mod = types.ModuleType("anthropic")
    mod.Anthropic = Client
    for n in ("RateLimitError", "APIStatusError", "APIConnectionError"):
        setattr(mod, n, type(n, (Exception,), {}))
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    r = S.call_structured("S", "P", J.SCHEMA, "claude-opus-5-5", "max", sdk_retries=0)
    assert r["status"] == "ok" and r["output"] == {"a": 1} and r["served_model"] == "claude-opus-4-8"
    assert sent["fallbacks"] == "default" and "plain" not in sent
    S.call_structured("S", "P", J.SCHEMA, "claude-opus-5-5", fallbacks=False, sdk_retries=0)
    assert sent.get("plain") and sent["output_config"]["format"]["schema"] is J.SCHEMA


def test_extractor_goes_through_the_shared_call(monkeypatch):
    out = {"requested": [{"type": "moltbook.follow", "params": [{"key": "name", "value": "Q"}], "evidence": "e",
                          "confidence": 2}], "unsupported_requests": [], "summary": "s"}
    monkeypatch.setattr(S, "call_structured", lambda *a, **k: {"status": "ok", "output": out, "served_model": "gpt-x"})
    r = X.extract_llm({"title": "t", "text": "x"}, model="gpt-5.5")
    assert r["served_model"] == "gpt-x" and r["requested"][0]["params"] == {"name": "Q"}
    assert r["requested"][0]["confidence"] == 1.0
    monkeypatch.setattr(S, "call_structured", lambda *a, **k: {"status": "refused", "served_model": "gpt-x"})
    assert X.extract_llm({"title": "t", "text": "x"}, model="gpt-5.5") == \
        {"status": "refused", "served_model": "gpt-x", "requested": []}
