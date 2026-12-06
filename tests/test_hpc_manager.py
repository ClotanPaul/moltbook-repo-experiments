"""API contracts on every platform; real owned-process cleanup on Linux only."""

from pathlib import Path
import os
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from fastapi.testclient import TestClient
import httpx
import pytest

from hpc.profiles import profile_fingerprint, served_model_name
from hpc.server_manager import Manager, child_environment, create_app, group_is_running, validate_preflight_environment


AUTH = {"Authorization": "Bearer test-management-secret"}
LINUX = pytest.mark.skipif(sys.platform != "linux", reason="Requires actual Linux process groups and /proc")


@pytest.fixture
def manager(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    profiles = {
        name: {"model": f"test/{name}", "revision": "a" * 40,
               "engine": {"tensor_parallel_size": 1},
               "sampling": {"temperature": 0, "top_p": 1, "seed": 42},
               "chat_template_kwargs": {}}
        for name in ("stage1", "stage2", "failure")
    }
    behaviors = {"stage1": "good", "stage2": "good", "failure": "orphan"}

    def command(name, profile, host, port):
        return [sys.executable, str(Path(__file__).with_name("fake_vllm.py")),
                "--host", host, "--port", str(port), "--model", served_model_name(name, profile),
                "--behavior", behaviors[name], "--worker-pid-file", str(tmp_path / f"{name}.pid")]

    instance = Manager(profiles, "test-inference-secret", "127.0.0.1", port,
                       tmp_path / "logs", load_timeout=3, stop_timeout=0.15,
                       kill_timeout=1, command_builder=command)
    instance.test_behaviors = behaviors
    return instance


def wait_for(client, state, request_id=None):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        response = client.get("/admin/status", headers=AUTH,
                              params={"request_id": request_id} if request_id else {})
        status = response.json()
        if status["state"] == state:
            return status
        if status["state"] == "failed" and state != "failed":
            pytest.fail(str(status))
        time.sleep(0.03)
    pytest.fail(f"Timed out waiting for {state}: {status}")


def load(client, profile, request_id):
    return client.post("/admin/load", headers=AUTH, json={"profile": profile, "request_id": request_id})


def test_authentication_and_alive_are_separate_from_readiness(manager):
    with TestClient(create_app(manager, "test-management-secret")) as client:
        assert client.get("/health").json() == {"manager_alive": True}
        for path in ("/admin/status", "/admin/profiles"):
            assert client.get(path).status_code == 401
            assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/admin/load", json={"profile": "stage1", "request_id": "x"}).status_code == 401
        assert client.post("/admin/unload", json={"request_id": "x"}).status_code == 401
        assert client.get("/admin/status", headers=AUTH).json()["state"] == "idle"
        assert client.get("/admin/status", headers=AUTH, params={"request_id": "missing"}).status_code == 404


def test_unknown_profile_and_extra_arguments_do_not_change_active_model(manager):
    manager.state, manager.active_profile = "ready", "stage1"
    with TestClient(create_app(manager, "test-management-secret")) as client:
        assert load(client, "missing", "unknown").status_code == 404
        response = client.post("/admin/load", headers=AUTH,
                               json={"profile": "stage2", "request_id": "bad", "args": ["--help"]})
        assert response.status_code == 422
        assert manager.state == "ready"
        assert manager.active_profile == "stage1"
        assert manager.operation_id is None


def test_separate_keys_and_minimal_child_environment(manager, monkeypatch):
    with pytest.raises(ValueError, match="different"):
        create_app(manager, manager.inference_key)
    monkeypatch.setenv("MANAGER_API_KEY", "private")
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    environment = child_environment("inference")
    assert environment["VLLM_API_KEY"] == "inference"
    assert environment["CUDA_VISIBLE_DEVICES"] == "3"
    assert "MANAGER_API_KEY" not in environment
    assert "VLLM_SERVER_DEV_MODE" not in environment


def test_preflight_gpu_metadata_is_preserved_in_status():
    profiles = {"stage1": {"model": "test/stage1", "revision": "a" * 40}}
    baseline = Manager(profiles, "test-inference-secret", "127.0.0.1", 8882, "unused")
    record = {
        **baseline.environment,
        "validated_profiles": {"stage1": {
            "profile_fingerprint": profile_fingerprint(profiles["stage1"]),
            "served_model_name": served_model_name("stage1", profiles["stage1"]),
        }},
        "visible_cuda_devices": 1, "cuda_runtime": "12.8", "driver_versions": ["570.0"],
        "gpus": [{"name": "test GPU", "total_memory_bytes": 1024,
                  "compute_capability": [9, 0]}],
    }
    manager = Manager(profiles, "test-inference-secret", "127.0.0.1", 8882, "unused",
                      environment=record)
    assert manager.status()["environment"] == record


@pytest.mark.parametrize("field", ["vllm", "sif_sha256"])
def test_stale_preflight_cannot_overwrite_observed_runtime_metadata(field):
    runtime = {"vllm": "0.32.0", "sif_sha256": "a" * 64}
    record = {**runtime, "validated_profiles": {}}
    record[field] = "stale"
    with pytest.raises(ValueError, match=f"running {field}"):
        validate_preflight_environment({}, runtime, record)


def test_preflight_for_different_profiles_is_rejected():
    with pytest.raises(ValueError, match="model profiles"):
        validate_preflight_environment({"stage1": {"model": "test/stage1"}}, {},
                                       {"validated_profiles": {}})


def test_cleanup_failure_refuses_replacement_and_keeps_manager_alive(manager, monkeypatch):
    launches = []

    async def failed_cleanup():
        raise RuntimeError("Owned workers did not stop; replacement refused")

    monkeypatch.setattr(manager, "_launch", lambda name: launches.append(name))
    original_cleanup = manager._stop_owned
    with TestClient(create_app(manager, "test-management-secret")) as client:
        monkeypatch.setattr(manager, "_stop_owned", failed_cleanup)
        try:
            assert load(client, "stage2", "blocked").status_code == 202
            status = wait_for(client, "failed", "blocked")
            assert "replacement refused" in status["last_error"]
            assert launches == []
            assert client.get("/health").status_code == 200
        finally:
            monkeypatch.setattr(manager, "_stop_owned", original_cleanup)


@LINUX
def test_switch_unload_and_historical_retry_do_not_restart(manager):
    with TestClient(create_app(manager, "test-management-secret")) as client:
        assert load(client, "stage1", "one").status_code == 202
        wait_for(client, "ready", "one")
        old_group = manager.child.pgid
        assert load(client, "stage1", "same-ready").status_code == 202
        assert manager.child.pgid == old_group
        assert manager.operation_id == "same-ready"
        assert load(client, "stage2", "two").status_code == 202
        wait_for(client, "ready", "two")
        assert not group_is_running(old_group)
        new_group = manager.child.pgid
        replay = load(client, "stage1", "one").json()
        assert replay["operation_id"] == "two"
        assert replay["request_id"] == "one"
        assert replay["operation_state"] == "ready"
        assert replay["active_profile"] == "stage2"
        assert manager.child.pgid == new_group
        assert load(client, "stage2", "one").status_code == 409
        assert client.post("/admin/unload", headers=AUTH, json={"request_id": "unload"}).status_code == 202
        wait_for(client, "idle", "unload")
        assert manager.child is None
        assert not group_is_running(new_group)
        assert client.get("/health").status_code == 200


@LINUX
def test_concurrent_switch_rejected_and_duplicate_is_idempotent(manager):
    manager.test_behaviors["stage1"] = "slow"
    with TestClient(create_app(manager, "test-management-secret")) as client:
        assert load(client, "stage1", "one").status_code == 202
        assert load(client, "stage1", "one").status_code == 202
        assert load(client, "stage2", "two").status_code == 409
        assert load(client, "stage2", "one").status_code == 409
        assert client.post("/admin/unload", headers=AUTH, json={"request_id": "unload"}).status_code == 409
        assert client.get("/health").status_code == 200
        wait_for(client, "ready", "one")
        assert len(manager.operations) == 1


@LINUX
def test_parent_startup_exit_cleans_surviving_worker_and_can_retry(manager, tmp_path):
    with TestClient(create_app(manager, "test-management-secret")) as client:
        assert load(client, "failure", "failed").status_code == 202
        wait_for(client, "failed", "failed")
        worker = int((tmp_path / "failure.pid").read_text())
        worker_stat = Path(f"/proc/{worker}/stat")
        assert not worker_stat.exists() or worker_stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
        assert manager.child is None
        assert client.get("/health").status_code == 200
        assert load(client, "stage1", "retry").status_code == 202
        wait_for(client, "ready", "retry")


@LINUX
def test_wrong_model_never_becomes_ready(manager):
    manager.test_behaviors["stage1"] = "wrong-model"
    manager.load_timeout = 0.5
    with TestClient(create_app(manager, "test-management-secret")) as client:
        assert load(client, "stage1", "wrong").status_code == 202
        status = wait_for(client, "failed", "wrong")
        assert status["active_profile"] is None
        assert "timed out" in status["last_error"]
        assert manager.child is None


@LINUX
def test_unexpected_parent_exit_cleans_worker_and_updates_status(manager):
    with TestClient(create_app(manager, "test-management-secret")) as client:
        load(client, "stage1", "one")
        wait_for(client, "ready", "one")
        group = manager.child.pgid
        with urlopen(f"http://127.0.0.1:{manager.port}/crash", timeout=2):
            pass
        wait_for(client, "failed", "one")
        deadline = time.monotonic() + 3
        while group_is_running(group) and time.monotonic() < deadline:
            time.sleep(0.03)
        assert not group_is_running(group)


@LINUX
def test_manager_lifespan_shutdown_cleans_parent_and_worker(manager):
    with TestClient(create_app(manager, "test-management-secret")) as client:
        load(client, "stage1", "one")
        wait_for(client, "ready", "one")
        group = manager.child.pgid
    assert not group_is_running(group)
    assert manager.child is None


@LINUX
def test_occupied_inference_address_is_not_mistaken_for_owned_server(manager, tmp_path):
    with socket.socket() as unrelated:
        unrelated.bind((manager.host, manager.port))
        unrelated.listen()
        with TestClient(create_app(manager, "test-management-secret")) as client:
            assert load(client, "stage1", "occupied").status_code == 202
            status = wait_for(client, "failed", "occupied")
            assert "address is unavailable" in status["last_error"]
            assert manager.child is None
            assert not (tmp_path / "stage1.pid").exists()
            with socket.create_connection((manager.host, manager.port), timeout=1):
                pass
            assert client.get("/health").status_code == 200


@LINUX
def test_sigterm_to_uvicorn_manager_exits_and_cleans_term_resistant_worker(tmp_path):
    with socket.socket() as control, socket.socket() as inference:
        control.bind(("127.0.0.1", 0))
        inference.bind(("127.0.0.1", 0))
        control_port = control.getsockname()[1]
        inference_port = inference.getsockname()[1]
    worker_file = tmp_path / "signal-worker.pid"
    group = None
    with (tmp_path / "signal-manager.log").open("x") as log:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("fake_vllm.py")), "--manager",
             "--port", str(control_port), "--inference-port", str(inference_port),
             "--worker-pid-file", str(worker_file)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{control_port}", timeout=1, trust_env=False) as client:
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    assert process.poll() is None, "Uvicorn exited before becoming healthy"
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.03)
                else:
                    pytest.fail("Uvicorn did not become healthy")
                assert load(client, "stage1", "signal").status_code == 202
                wait_for(client, "ready", "signal")
                worker = int(worker_file.read_text())
                group = os.getpgid(worker)
                assert group_is_running(group)
                process.send_signal(signal.SIGTERM)
                # Uvicorn versions either exit normally or re-raise the captured
                # signal after lifespan cleanup; both honor the shutdown contract.
                assert process.wait(timeout=8) in (0, -signal.SIGTERM)
                assert not group_is_running(group)
        finally:
            # Keep a failing lifecycle assertion from leaking fixture processes.
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)
            if group is None and worker_file.exists():
                try:
                    group = os.getpgid(int(worker_file.read_text()))
                except ProcessLookupError:
                    pass
            if group is not None and group_is_running(group):
                os.killpg(group, signal.SIGKILL)
