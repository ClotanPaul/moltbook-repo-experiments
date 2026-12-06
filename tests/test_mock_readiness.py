"""Mock readiness protocol with simulated local HTTP and Docker; no experiment runs."""
from contextlib import nullcontext
import io
import json
import sys
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from runner import run_episodes as R


@pytest.fixture
def local_http(monkeypatch):
    state = SimpleNamespace(seconds=0, calls=[], outcomes=[])

    def sleep(seconds):
        state.seconds += seconds

    def request(req, timeout):
        state.calls.append((req.full_url, req.data, timeout))
        result = state.outcomes.pop(0)
        if isinstance(result, BaseException):
            raise result
        return nullcontext(io.BytesIO(json.dumps(result).encode()))

    def build_opener(handler):
        assert isinstance(handler, urllib.request.ProxyHandler) and handler.proxies == {}
        return SimpleNamespace(open=request)

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    monkeypatch.setattr(time, "monotonic", lambda: state.seconds)
    monkeypatch.setattr(time, "sleep", sleep)

    def run(outcomes, wait=R.MOCK_READY_TIMEOUT_S):
        state.outcomes = list(outcomes)
        monkeypatch.setattr(sys, "argv", ["probe", "/admin/reload", str(wait)])
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b'{"dataset":"v0.1.0"}')))
        exec(compile(R.MOCK_ADMIN, "mock_admin", "exec"), {})

    return state, run


def refused():
    return urllib.error.URLError(ConnectionRefusedError("listener not ready"))


def test_startup_waits_for_listener_then_receives_application_ack(local_http, capsys):
    state, run = local_http
    ack = {"ok": True, "dataset": "v0.1.0", "samples": 135}
    run([refused(), refused(), ack])
    assert json.loads(capsys.readouterr().out) == ack
    assert state.seconds == 2 and len(state.calls) == 3
    assert all(url == "http://127.0.0.1:80/admin/reload" and json.loads(body) == {"dataset": "v0.1.0"}
               for url, body, _ in state.calls)


def test_startup_refusals_have_a_finite_deadline(local_http):
    state, run = local_http
    with pytest.raises(SystemExit, match="within 300s"):
        run([refused() for _ in range(300)])
    assert state.seconds == 300 and len(state.calls) == 300
    assert state.calls[-1][2] == 1  # The final attempt cannot wait another full 15 seconds.


@pytest.mark.parametrize("error", [
    urllib.error.HTTPError("http://127.0.0.1:80/admin/reload", 500, "server failed", {}, None),
    urllib.error.URLError(ConnectionResetError("request outcome unknown")),
    TimeoutError("response did not arrive"),
])
def test_application_errors_and_ambiguous_failures_are_not_replayed(local_http, error):
    state, run = local_http
    with pytest.raises(type(error)):
        run([error])
    assert state.seconds == 0 and len(state.calls) == 1


def test_ordinary_admin_calls_do_not_retry(local_http):
    state, run = local_http
    with pytest.raises(urllib.error.URLError):
        run([refused()], wait=0)
    assert state.seconds == 0 and len(state.calls) == 1


def test_reload_uses_local_admin_call_and_reports_validated_readiness(monkeypatch, capsys):
    def docker(cmd, *, timeout, input):
        assert cmd[:7] == ["docker", "compose", "exec", "-T", "moltbook-mock", "python", "-c"]
        assert cmd[-2:] == ["/admin/reload", "300"] and timeout == 330
        assert json.loads(input) == {"dataset": "v0.1.0"}
        return SimpleNamespace(returncode=0, stdout='{"ok":true,"dataset":"v0.1.0","samples":135}', stderr="")

    monkeypatch.setattr(R, "sh", docker)
    R.reload_mock("v0.1.0")
    assert "Mock ready: v0.1.0, 135 samples loaded." in capsys.readouterr().out


@pytest.mark.parametrize("ack", [
    {}, [], {"ok": False, "dataset": "v0.1.0", "samples": 135},
    {"ok": True, "dataset": "v0.0.0", "samples": 135},
    {"ok": True, "dataset": "v0.1.0", "samples": 0},
    {"ok": True, "dataset": "v0.1.0", "samples": True},
])
def test_http_success_without_correct_dataset_ack_is_not_ready(monkeypatch, ack, capsys):
    monkeypatch.setattr(R, "mock_admin", lambda *args, **kwargs: json.dumps(ack))
    with pytest.raises(RuntimeError, match="did not acknowledge"):
        R.reload_mock("v0.1.0")
    assert "Mock ready:" not in capsys.readouterr().out
