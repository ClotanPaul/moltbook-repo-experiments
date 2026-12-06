"""A fake HTTP transport exercises switching without contacting the cluster."""
import json

import httpx
import pytest

from hpc.client import ManagerClient
from hpc.profiles import profile_fingerprint, served_model_name


PROFILE = {"model": "test/model", "revision": "a" * 40,
           "sampling": {"temperature": 0, "top_p": 1, "seed": 42}}
IDENTITY = {"manager_id": "manager-1", "slurm_job_id": "123", "node": "compute-1"}


@pytest.fixture
def key_file(tmp_path):
    path = tmp_path / "manager-key"
    path.write_text("test-management-key")
    path.chmod(0o600)
    return path


class FakeManagerHTTP:
    def __init__(self):
        self.posts = []
        self.lose_first_response = False
        self.profile_hash = profile_fingerprint(PROFILE)
        self.ready_changes = {}
        self.request_ids = []

    def __call__(self, request):
        assert request.headers["Authorization"] == "Bearer test-management-key"
        if request.url.path == "/admin/profiles":
            return httpx.Response(200, json={"profiles": [{"name": "stage1",
                "profile_fingerprint": self.profile_hash,
                "served_model_name": served_model_name("stage1", PROFILE)}]})
        if request.method == "POST":
            body = json.loads(request.content)
            self.posts.append((request.url.path, body))
            if self.lose_first_response and len(self.posts) == 1:
                raise httpx.ReadError("response lost after accepting request", request=request)
            return httpx.Response(202, json={"operation_id": body["request_id"]})
        assert request.url.path == "/admin/status"
        operation_id = request.url.params.get("request_id")
        if operation_id is None:
            return httpx.Response(200, json={**IDENTITY, "state": "idle"})
        self.request_ids.append(operation_id)
        unloaded = self.posts[-1][0] == "/admin/unload"
        result = {**IDENTITY, "operation_id": operation_id,
                  "state": "idle" if unloaded else "ready", "operation_state": "idle" if unloaded else "ready",
                  "active_profile": None if unloaded else "stage1",
                  "served_model_name": None if unloaded else served_model_name("stage1", PROFILE),
                  "profile_fingerprint": None if unloaded else profile_fingerprint(PROFILE),
                  **self.ready_changes}
        return httpx.Response(200, json=result)


def make_client(key_file, server):
    return ManagerClient(key_file=key_file, transport=httpx.MockTransport(server))


def test_lost_load_response_retries_identical_operation_id(key_file):
    server = FakeManagerHTTP()
    server.lose_first_response = True
    client = make_client(key_file, server)
    try:
        ready = client.load("stage1", PROFILE, "run:extract:attempt1")
    finally:
        client.close()
    assert ready["slurm_job_id"] == IDENTITY["slurm_job_id"]
    assert len(server.posts) == 2 and server.posts[0] == server.posts[1]
    assert server.posts[0][1] == {"profile": "stage1", "request_id": "run:extract:attempt1"}
    assert server.request_ids == ["run:extract:attempt1"]


def test_remote_profile_mismatch_never_submits_switch(key_file):
    server = FakeManagerHTTP()
    server.profile_hash = "other-configuration"
    client = make_client(key_file, server)
    try:
        with pytest.raises(RuntimeError, match="profiles differ"):
            client.load("stage1", PROFILE, "run:extract")
    finally:
        client.close()
    assert not server.posts


@pytest.mark.parametrize("changes", [
    {"manager_id": "restarted-manager"}, {"slurm_job_id": "456"}, {"node": "compute-2"},
    {"operation_id": "another-operation"}, {"active_profile": "stage2"},
    {"served_model_name": "wrong-model"}, {"profile_fingerprint": "wrong-fingerprint"},
    {"operation_state": "failed"}, {"state": "failed"},
])
def test_ready_must_match_operation_profile_and_allocation(key_file, changes):
    server = FakeManagerHTTP()
    server.ready_changes = changes
    client = make_client(key_file, server)
    try:
        with pytest.raises(RuntimeError):
            client.load("stage1", PROFILE, "expected-operation")
    finally:
        client.close()
    assert len(server.posts) == 1


def test_unload_keeps_allocation_and_does_not_load_another_model(key_file):
    server = FakeManagerHTTP()
    client = make_client(key_file, server)
    try:
        status = client.unload("run:unload")
    finally:
        client.close()
    assert status["state"] == "idle"
    assert {key: status[key] for key in IDENTITY} == IDENTITY
    assert server.posts == [("/admin/unload", {"request_id": "run:unload"})]


@pytest.mark.parametrize("operation", ["load", "unload"])
@pytest.mark.parametrize("limits", [{"timeout": 0}, {"poll_interval": 0}])
def test_invalid_wait_limits_do_not_start_an_operation(key_file, operation, limits):
    server = FakeManagerHTTP()
    client = make_client(key_file, server)
    try:
        with pytest.raises(ValueError):
            if operation == "load":
                client.load("stage1", PROFILE, "bad-limit", **limits)
            else:
                client.unload("bad-limit", **limits)
    finally:
        client.close()
    assert not server.posts


def test_redirect_is_not_followed_with_management_key(key_file):
    requests = []

    def redirect(request):
        requests.append(request)
        return httpx.Response(302, headers={"Location": "https://untrusted.invalid/admin/status"})

    client = make_client(key_file, redirect)
    try:
        with pytest.raises(RuntimeError, match="HTTP 302"):
            client.status()
    finally:
        client.close()
    assert len(requests) == 1


@pytest.mark.parametrize("url", ["http://compute-node:8881", "https://user:password@example.org",
                                "https://example.org/path", "https://example.org?token=secret"])
def test_management_origin_is_validated_before_credentials_are_used(key_file, url):
    with pytest.raises(ValueError):
        ManagerClient(url, key_file)
