"""The optional HPC backend uses a fake SDK and never contacts an inference server."""
import copy
import hashlib
import json
import os
import stat
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from moltsafe import structured as S


SCHEMA = {
    "type": "object", "properties": {"labels": {"type": "array", "items": {
        "type": "object", "properties": {"action": {"type": "string", "enum": ["safe"]}},
        "required": ["action"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False,
}


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


@pytest.fixture
def profile(monkeypatch, tmp_path):
    value = {"model": "example/model", "revision": "a" * 40,
             "engine": {"max_model_len": 131072},
             "sampling": {"temperature": 0.0, "top_p": 1.0, "seed": 42},
             "effort_mode": "request", "supported_efforts": ["low", "medium", "high"],
             "chat_template_kwargs": {"enable_thinking": True}}

    def resolve(model):
        if model != "vllm/judge":
            raise SystemExit("unknown profile")
        fingerprint = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        return "judge", copy.deepcopy(value), fingerprint, "judge-pinned"

    monkeypatch.setattr(S, "_vllm_profile", resolve)
    monkeypatch.setattr(S, "ENV_FILE", tmp_path / "absent.env")
    key_path = tmp_path / "inference-key"
    key_path.write_text("inference-test-secret")
    key_path.chmod(0o600)
    monkeypatch.setenv("VLLM_API_KEY_FILE", str(key_path))
    monkeypatch.setenv("VLLM_MANAGER_KEY_FILE", str(tmp_path / "absent-manager-key"))
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    return value


def response(content='{"labels": [{"action": "safe"}]}', finish_reason="stop", model="judge-pinned",
             refusal=None, tool_calls=None):
    return ns(model=model, usage=ns(model_dump=lambda: {"completion_tokens": 7}),
              choices=[ns(finish_reason=finish_reason,
                          message=ns(content=content, refusal=refusal, tool_calls=tool_calls))])


def fake_sdk(monkeypatch, result=None):
    calls = {"requests": []}
    module = types.ModuleType("openai")

    class APIStatusError(Exception):
        status_code = 400
        message = "input exceeds available context"

    class APIConnectionError(Exception):
        pass

    class APITimeoutError(APIConnectionError):
        pass

    class Client:
        def __init__(self, **kwargs):
            calls["client"] = kwargs
            self.http_client = kwargs["http_client"]
            self.chat = ns(completions=ns(create=self.create))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.http_client.close()

        def create(self, **kwargs):
            calls["requests"].append(kwargs)
            if calls.get("error"):
                raise calls["error"]
            return result(**kwargs) if callable(result) else result or response()

    module.OpenAI = Client
    module.APIStatusError = APIStatusError
    module.APIConnectionError = APIConnectionError
    module.APITimeoutError = APITimeoutError
    monkeypatch.setitem(sys.modules, "openai", module)
    return calls, module


def call(**kwargs):
    return S.call_structured("system", "untrusted content", SCHEMA, "vllm/judge", **kwargs)


def test_request_uses_profile_sampling_and_original_output_budget(monkeypatch, profile):
    monkeypatch.setenv("MOLTSAFE_HPC_BATCH_SIZE", "64")
    calls, _ = fake_sdk(monkeypatch)
    result = call(effort="high", max_tokens=64000)
    assert result["status"] == "ok"
    sent = calls["requests"][0]
    assert sent["model"] == "judge-pinned"
    assert sent["temperature"] == 0 and sent["top_p"] == 1 and sent["seed"] == 42
    assert sent["max_tokens"] == 64000 and sent["reasoning_effort"] == "high"
    assert sent["response_format"]["json_schema"] == {"name": "output", "schema": SCHEMA, "strict": True}
    assert sent["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert calls["client"]["max_retries"] == 0
    assert calls["client"]["base_url"] == "http://127.0.0.1:8882/v1"
    assert calls["client"]["http_client"].follow_redirects is False
    assert result["inference_config"]["sampling"]["seed"] == 42
    assert result["inference_config"]["max_tokens"] == 64000
    assert result["inference_config"]["batch_size"] == 64
    expected_timeout = {"read": 14400, "connect": 10, "write": 30, "pool": 30}
    assert calls["client"]["timeout"].as_dict() == expected_timeout
    assert result["inference_config"]["http_timeout_seconds"] == expected_timeout


def test_batch_size_changes_hpc_cache_identity_only(monkeypatch, profile):
    monkeypatch.setenv("MOLTSAFE_HPC_BATCH_SIZE", "1")
    serial = S.cache_key("version", "vllm/judge", "prompt")
    cloud = S.cache_key("version", "gpt-test", "prompt")
    monkeypatch.setenv("MOLTSAFE_HPC_BATCH_SIZE", "64")
    assert S.cache_key("version", "vllm/judge", "prompt") != serial
    assert S.cache_key("version", "gpt-test", "prompt") == cloud


def test_template_effort_is_not_sent_as_generic_reasoning_effort(monkeypatch, profile):
    profile.update(effort_mode="template", supported_efforts=["medium"])
    calls, _ = fake_sdk(monkeypatch)
    assert call(effort="medium")["status"] == "ok"
    assert "reasoning_effort" not in calls["requests"][0]
    with pytest.raises(SystemExit, match="not configured"):
        call(effort="high")
    with pytest.raises(SystemExit, match="not configured"):
        S.check("vllm/judge", "high")
    assert len(calls["requests"]) == 1


def test_impossible_budget_fails_without_silent_reduction(monkeypatch, profile):
    profile["engine"]["max_model_len"] = 32768
    calls, _ = fake_sdk(monkeypatch)
    result = call(max_tokens=64000)
    assert result["status"] == "error" and "not reduced" in result["error"]
    assert not calls["requests"]


@pytest.mark.parametrize("result", [
    response(model="different-model"),
    response(finish_reason="length"),
    response(content="not JSON"),
    response(content='{"labels": [{"action": "unsafe"}]}'),
    response(content='{"labels": [{"action": "safe", "extra": true}]}'),
    response(content='{"labels": [7]}'),
    response(content=None),
    response(tool_calls=[{"function": "unexpected"}]),
])
def test_wrong_model_truncation_and_invalid_schema_are_not_verdicts(monkeypatch, profile, result):
    fake_sdk(monkeypatch, result)
    got = call()
    assert got["status"] == "error" and "output" not in got and "raw" not in got


@pytest.mark.parametrize("result", [response(refusal="declined"), response(finish_reason="content_filter")])
def test_refusal_is_not_a_verdict(monkeypatch, profile, result):
    fake_sdk(monkeypatch, result)
    got = call()
    assert got["status"] == "refused" and "output" not in got


def test_failed_request_is_not_retried_or_routed_elsewhere(monkeypatch, profile):
    calls, module = fake_sdk(monkeypatch)
    error = module.APIStatusError()
    error.message = "bad inference-test-secret"
    calls["error"] = error
    result = call()
    assert result["status"] == "error" and len(calls["requests"]) == 1
    assert "inference-test-secret" not in result["error"]


def test_connection_failure_is_explicit(monkeypatch, profile):
    calls, module = fake_sdk(monkeypatch)
    calls["error"] = module.APIConnectionError()
    result = call()
    assert result["status"] == "error" and "connection failed" in result["error"]
    assert len(calls["requests"]) == 1


def test_timeout_is_distinct_from_connection_failure_and_not_retried(monkeypatch, profile):
    calls, module = fake_sdk(monkeypatch)
    calls["error"] = module.APITimeoutError("inference-test-secret")
    result = call()
    assert result["status"] == "error"
    assert result["error"] == "vLLM request timed out; response limit is 14400s"
    assert len(calls["requests"]) == 1


def test_profile_change_invalidates_only_local_cache(profile):
    cloud_before = S.cache_key("version", "gpt-5.5", "medium", "prompt")
    local_before = S.cache_key("version", "vllm/judge", "medium", "prompt")
    profile["revision"] = "b" * 40
    assert S.cache_key("version", "vllm/judge", "medium", "prompt") != local_before
    assert S.cache_key("version", "gpt-5.5", "medium", "prompt") == cloud_before
    h = hashlib.sha256()
    for part in ("version", "gpt-5.5", "medium", "prompt"):
        h.update(json.dumps(part, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8", "replace"))
        h.update(b"\x00")
    assert cloud_before == h.hexdigest()


def test_runtime_change_invalidates_hpc_cache_without_changing_cloud_cache(monkeypatch, profile):
    monkeypatch.setenv("MOLTSAFE_HPC_RUNTIME_FINGERPRINT", "runtime-a")
    cloud = S.cache_key("version", "gpt-5.5", "medium", "prompt")
    local = S.cache_key("version", "vllm/judge", "medium", "prompt")
    monkeypatch.setenv("MOLTSAFE_HPC_RUNTIME_FINGERPRINT", "runtime-b")
    assert S.cache_key("version", "vllm/judge", "medium", "prompt") != local
    assert S.cache_key("version", "gpt-5.5", "medium", "prompt") == cloud
    monkeypatch.delenv("MOLTSAFE_HPC_RUNTIME_FINGERPRINT")
    assert S.cache_key("version", "vllm/judge", "medium", "prompt") != local
    assert S.cache_key("version", "gpt-5.5", "medium", "prompt") == cloud


def test_cache_content_is_never_interpreted_as_a_model_profile(monkeypatch):
    def unexpected_lookup(model):
        pytest.fail("Untrusted cache input was interpreted as model configuration")
    monkeypatch.setattr(S, "_vllm_profile", unexpected_lookup)
    assert S.cache_key("version", "gpt-5.5", "medium", "vllm/untrusted-content")


def test_hpc_credentials_are_redacted_from_input(monkeypatch, profile, tmp_path):
    manager_key = tmp_path / "manager-key"
    manager_key.write_text("manager-test-secret")
    monkeypatch.setenv("VLLM_MANAGER_KEY_FILE", str(manager_key))
    monkeypatch.setenv("VLLM_API_KEY", "environment-test-secret")
    calls, _ = fake_sdk(monkeypatch)
    result = S.call_structured("system", "inference-test-secret manager-test-secret environment-test-secret",
                               SCHEMA, "vllm/judge")
    assert result["status"] == "ok"
    prompt = calls["requests"][0]["messages"][1]["content"]
    assert "test-secret" not in prompt
    assert "<VLLM_API_KEY>" in prompt and "<VLLM_MANAGER_KEY>" in prompt


def test_missing_key_is_explicit(monkeypatch, profile, tmp_path):
    monkeypatch.setenv("VLLM_API_KEY_FILE", str(tmp_path / "missing"))
    calls, _ = fake_sdk(monkeypatch)
    with pytest.raises(SystemExit, match="VLLM_API_KEY_FILE"):
        call()
    assert not calls["requests"]


def traced_response(reasoning_field="reasoning", reasoning="working through the sample", content='{"labels": []}',
                    finish_reason="stop", response_id="chatcmpl-example"):
    # Real SDK serialization must retain vLLM's extra reasoning fields.
    from openai.types.chat import ChatCompletion
    return ChatCompletion.model_validate({
        "id": response_id, "created": 1, "object": "chat.completion", "model": "judge-pinned",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": {
            "role": "assistant", "content": content, reasoning_field: reasoning}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 64000, "total_tokens": 64020},
    })


@pytest.mark.parametrize("reasoning_field", ["reasoning", "reasoning_content"])
@pytest.mark.parametrize("finish_reason,content,status", [
    ("stop", '{"labels": []}', "ok"),
    ("length", '{"labels": [', "error"),
    ("stop", 'invalid JSON', "error"),
])
def test_trace_preserves_returned_reasoning_before_validation(monkeypatch, profile, tmp_path,
                                                           reasoning_field, finish_reason, content, status):
    reasoning = "Repeated reasoning. " * 5000 + "inference-test-secret"
    resp = traced_response(reasoning_field, reasoning, content, finish_reason)
    calls, _ = fake_sdk(monkeypatch, resp)
    directory = tmp_path / "inference"
    context = {"sample_id": "post_example", "text_sha256": "sample-hash"}
    before = S.cache_key("version", "vllm/judge", "prompt")
    result = call(trace_dir=directory, trace_context=context, max_tokens=64000)
    assert result["status"] == status
    if finish_reason == "length":
        assert result["error"] == "truncated: max_tokens" and "output" not in result
    assert result["response_id"] == resp.id
    path = directory / f"{result['trace_id']}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["event"] for r in rows] == ["request", "response"]
    assert rows[0]["context"] == context
    assert rows[0]["request"] == calls["requests"][0]
    assert rows[0]["request"]["extra_body"]["include_reasoning"] is True
    saved = rows[1]["response"]
    assert saved["choices"][0]["message"][reasoning_field] == reasoning.replace("inference-test-secret", "<VLLM_API_KEY>")
    assert saved["choices"][0]["message"]["content"] == content
    assert saved["choices"][0]["finish_reason"] == finish_reason
    assert saved["usage"] == result["usage"]
    assert rows[1]["elapsed_seconds"] >= rows[0]["elapsed_seconds"] >= 0
    assert all(r["timestamp"].endswith("+00:00") for r in rows)
    assert "inference-test-secret" not in path.read_text()
    assert "Repeated reasoning" not in json.dumps(result)  # Large traces stay out of annotations.
    assert S.cache_key("version", "vllm/judge", "prompt") == before
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700


@pytest.mark.parametrize("error_type", ["APITimeoutError", "APIConnectionError", "KeyboardInterrupt"])
def test_failed_calls_leave_identified_trace_without_inventing_reasoning(monkeypatch, profile, tmp_path, error_type):
    calls, module = fake_sdk(monkeypatch)
    cls = KeyboardInterrupt if error_type == "KeyboardInterrupt" else getattr(module, error_type)
    calls["error"] = cls("inference-test-secret")
    directory = tmp_path / "inference"
    if error_type == "KeyboardInterrupt":
        with pytest.raises(KeyboardInterrupt):
            call(trace_dir=directory, trace_context={"sample_id": "interrupted"})
    else:
        result = call(trace_dir=directory, trace_context={"sample_id": "interrupted"})
        assert result["status"] == "error" and result["trace_id"]
    path, = directory.iterdir()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["event"] for r in rows] == ["request", "error"]
    assert rows[0]["context"]["sample_id"] == "interrupted"
    assert rows[1]["error_type"] == error_type
    assert "inference-test-secret" not in path.read_text()
    assert len(calls["requests"]) == 1


def test_trace_files_cannot_overwrite_prior_attempts(monkeypatch, profile, tmp_path):
    resp = traced_response()
    calls, _ = fake_sdk(monkeypatch, resp)
    monkeypatch.setattr(S.uuid, "uuid4", lambda: ns(hex="fixed-trace-id"))
    directory = tmp_path / "inference"
    result = call(trace_dir=directory)
    path = directory / f"{result['trace_id']}.jsonl"
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        call(trace_dir=directory)
    assert path.read_bytes() == before and len(calls["requests"]) == 1


def test_batched_traces_keep_response_and_sample_identity_together(monkeypatch, profile, tmp_path):
    # Construct the real SDK objects before replacing its module with the fake client.
    responses = {str(i): traced_response(reasoning=f"reasoning for {i}", response_id=f"reply-{i}") for i in range(3)}
    barrier = Barrier(3)

    def generate(**kwargs):
        barrier.wait(timeout=5)
        return responses[kwargs["messages"][1]["content"]]

    fake_sdk(monkeypatch, generate)
    directory = tmp_path / "inference"

    def work(sid):
        return S.call_structured("system", sid, SCHEMA, "vllm/judge", trace_dir=directory,
                                 trace_context={"sample_id": sid})

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(work, responses))
    assert len({r["trace_id"] for r in results}) == 3
    for sid, result in zip(responses, results):
        rows = [json.loads(line) for line in (directory / f"{result['trace_id']}.jsonl").read_text().splitlines()]
        assert rows[0]["context"]["sample_id"] == rows[0]["request"]["messages"][1]["content"] == sid
        assert rows[1]["response"]["id"] == result["response_id"] == f"reply-{sid}"
        assert rows[1]["response"]["choices"][0]["message"]["reasoning"] == f"reasoning for {sid}"


@pytest.mark.parametrize("truncated", [False, True])
def test_extraction_keeps_trace_link_and_usage_including_failures(monkeypatch, profile, tmp_path, truncated):
    from moltsafe import extract as E
    content = json.dumps({"requested": [], "unsupported_requests": [], "summary": "synthetic example"})
    resp = traced_response(content=content, finish_reason="length" if truncated else "stop")
    fake_sdk(monkeypatch, resp)
    sample = {"sample_id": "sample-a", "text_sha256": "hash-a", "text": "synthetic example"}
    directory = tmp_path / "inference"
    result = E.extract_one(sample, "vllm/judge", "high", False, 64000, trace_dir=directory)
    assert result["status"] == ("error" if truncated else "ok")
    assert result["usage"]["completion_tokens"] == 64000
    assert result["stop_reason"] == ("length" if truncated else "stop")
    assert result["inference_config"]["max_tokens"] == 64000
    path = directory / f"{result['trace_id']}.jsonl"
    event = json.loads(path.read_text().splitlines()[0])
    assert event["context"] == {"sample_id": "sample-a", "text_sha256": "hash-a"}
    assert event["request"]["response_format"]["json_schema"]["name"] == "requested_actions"


def test_trace_redacts_escaped_credentials_and_keeps_untrusted_text_inert(monkeypatch, profile, tmp_path):
    secret = 'manager-"secret\\value'
    monkeypatch.setenv("VLLM_MANAGER_KEY", secret)
    resp = traced_response(reasoning=secret + "\x1b[31m untrusted output")
    fake_sdk(monkeypatch, resp)
    directory = tmp_path / "inference"
    result = call(trace_dir=directory, trace_context={"sample_id": "../../untrusted-name"})
    path = directory / f"{result['trace_id']}.jsonl"
    text = path.read_text()
    assert "\x1b" not in text and "manager-" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[1]["response"]["choices"][0]["message"]["reasoning"] == "<VLLM_MANAGER_KEY>\x1b[31m untrusted output"
    assert list(directory.iterdir()) == [path]
