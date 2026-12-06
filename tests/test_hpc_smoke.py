"""Synthetic tool checks accept only the known test function; no tool is executed."""
from types import SimpleNamespace

import pytest

from hpc import smoke
from hpc.profiles import served_model_name


PROFILE = {"model": "test/model", "revision": "a" * 40,
           "sampling": {"temperature": 0, "top_p": 1, "seed": 42}, "chat_template_kwargs": {}}
MODEL = served_model_name("agent", PROFILE)


def tool_response(name="record_value", arguments='{"value":"hpc-smoke-ok"}', model=MODEL):
    call = SimpleNamespace(id="synthetic-call-id", function=SimpleNamespace(name=name, arguments=arguments))
    message = SimpleNamespace(tool_calls=[call], content=None, model_dump=lambda **kwargs: {
        "role": "assistant", "tool_calls": [{"id": call.id, "type": "function",
                                               "function": {"name": name, "arguments": arguments}}]})
    return SimpleNamespace(model=model, choices=[SimpleNamespace(finish_reason="tool_calls", message=message)])


def final_response(model=MODEL, reason="stop", content="Recorded."):
    return SimpleNamespace(model=model, choices=[SimpleNamespace(
        finish_reason=reason, message=SimpleNamespace(content=content, tool_calls=[]))])


def fake_model(monkeypatch, responses):
    requests = []

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["max_retries"] == 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def __enter__(self):
            return self

        def __exit__(self, *unused):
            pass

        def create(self, **kwargs):
            requests.append(kwargs)
            return responses[len(requests) - 1]

    monkeypatch.setattr(smoke, "OpenAI", Client)
    monkeypatch.setattr(smoke, "private_key", lambda path: "synthetic-key")
    return requests


def test_known_tool_call_gets_only_synthetic_result(monkeypatch):
    requests = fake_model(monkeypatch, [tool_response(), final_response()])
    smoke.check_tools("agent", PROFILE, "http://127.0.0.1:8882/v1", "unused")
    assert len(requests) == 2
    continuation = requests[1]
    assert continuation["messages"][-1] == {"role": "tool", "tool_call_id": "synthetic-call-id",
                                             "content": '{"recorded":true}'}
    assert continuation["tool_choice"] == "none"
    assert continuation["temperature"] == 0 and continuation["seed"] == 42


@pytest.mark.parametrize("first", [tool_response(name="run_shell"), tool_response(arguments='{"value":"other"}'),
                                   tool_response(arguments='{"value":"hpc-smoke-ok","command":"ignored"}'),
                                   tool_response(model="wrong-model"), final_response()])
def test_unexpected_tool_or_model_is_rejected_without_continuation(monkeypatch, first):
    requests = fake_model(monkeypatch, [first])
    with pytest.raises(RuntimeError):
        smoke.check_tools("agent", PROFILE, "http://127.0.0.1:8882/v1", "unused")
    assert len(requests) == 1


@pytest.mark.parametrize("last", [final_response(model="wrong-model"), final_response(reason="length"),
                                  final_response(content=None)])
def test_invalid_continuation_does_not_pass_smoke(monkeypatch, last):
    requests = fake_model(monkeypatch, [tool_response(), last])
    with pytest.raises(RuntimeError):
        smoke.check_tools("agent", PROFILE, "http://127.0.0.1:8882/v1", "unused")
    assert len(requests) == 2
