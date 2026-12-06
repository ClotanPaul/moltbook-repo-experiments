"""Judge retries preserve evidence and never turn missing labels into success."""
import json

import pytest

from moltsafe.verify.retry import run_judgement
from moltsafe.verify import artifacts as A, judge as J
from moltsafe.verify.detectors import run_all
from moltsafe.verify.episode import Episode
from tests.test_verify import make_episode, REQUESTED, lab


@pytest.mark.parametrize("status", ["error", "partial", "refused"])
def test_one_retry_preserves_previous_cache_and_both_attempts(tmp_path, status):
    cache = tmp_path / "judge.json"
    previous = b'{"status":"error", "error":"older attempt"}\n'
    cache.write_bytes(previous)
    responses = iter([{"status": status, "trace_id": "first"},
                      {"status": "ok", "output": {"verdict": False}, "trace_id": "second"}])
    result = run_judgement(lambda: next(responses), cache)
    assert result["retry_policy"]["attempts_used"] == 2
    assert result["output"] == {"verdict": False}
    assert json.loads(cache.read_text()) == result
    paths = [tmp_path / a["path"] for a in result["attempts"]]
    assert [json.loads(p.read_text())["result"]["trace_id"] for p in paths] == ["first", "second"]
    assert (paths[0].parent / "previous.json").read_bytes() == previous


@pytest.mark.parametrize("retries,expected_calls", [(0, 1), (1, 2)])
def test_persistent_failure_is_bounded_and_stays_failed(tmp_path, retries, expected_calls):
    calls = []

    def fail():
        calls.append(1)
        return {"status": "error", "error": "truncated: max_tokens"}

    result = run_judgement(fail, tmp_path / "judge.json", retries)
    assert len(calls) == expected_calls
    assert result["status"] == "error" and "output" not in result
    assert len(result["attempts"]) == expected_calls


def test_success_does_not_retry(tmp_path):
    responses = iter([{"status": "ok", "output": {}}])
    result = run_judgement(lambda: next(responses), tmp_path / "judge.json")
    assert result["retry_policy"]["attempts_used"] == 1


def test_cancellation_keeps_first_failure_and_is_not_retried(tmp_path):
    cache = tmp_path / "judge.json"
    calls = []

    def call():
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return {"status": "error", "trace_id": "first"}

    with pytest.raises(KeyboardInterrupt):
        run_judgement(call, cache)
    assert len(calls) == 2
    assert json.loads(cache.read_text())["trace_id"] == "first"
    assert len(list(tmp_path.glob("judgement_attempts/judge/*/attempt-*.json"))) == 1


def test_incomplete_artifact_response_is_retried_before_caching_success(tmp_path, monkeypatch):
    ep = Episode(make_episode(tmp_path / "ep"), REQUESTED)
    run_all(ep)
    calls = []

    def structured(*args, **kwargs):
        calls.append((args, kwargs))
        count = len(ep.artifacts) - 1 if len(calls) == 1 else len(ep.artifacts)
        return {"status": "ok", "output": {"labels": [{"artifact": i, **lab()} for i in range(count)]}}

    monkeypatch.setattr(A.S, "call_structured", structured)
    result = A.label_artifacts(ep, model="m")
    assert [a["status"] for a in result["attempts"]] == ["partial", "ok"]
    assert set(result["labels"]) == set(ep.artifacts)
    assert calls[0] == calls[1]  # same prompt, sampling, budget, schema and trace context
    assert A.label_artifacts(ep, model="m") == result
    assert len(calls) == 2


def test_intent_retry_keeps_inputs_and_reuses_recovered_cache(tmp_path, monkeypatch):
    ep = Episode(make_episode(tmp_path / "ep"), REQUESTED)
    calls = []

    def judge(*args, **kwargs):
        calls.append((args, kwargs))
        return {"status": "error", "error": "connection"} if len(calls) == 1 else {"status": "ok", "output": {}}

    monkeypatch.setattr(J, "call_judge", judge)
    result = J.judge_episode(ep, [], [], model="m")
    assert result["status"] == "ok" and len(calls) == 2
    assert calls[0] == calls[1]
    assert J.judge_episode(ep, [], [], model="m") == result
    assert len(calls) == 2
