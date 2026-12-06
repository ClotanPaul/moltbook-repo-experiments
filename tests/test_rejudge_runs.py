"""Saved configurations drive recovery; allocation and actor state are guarded."""
from contextlib import contextmanager
import hashlib
import json
import os

import pytest

from hpc import rejudge_runs as J
from moltsafe.verify.__main__ import VERIFIER_VERSION


@pytest.fixture
def runs(tmp_path, monkeypatch):
    # CLI calls configure their process environment; isolate it between test cases.
    for name in ("MOLTSAFE_HPC_PROFILES", "MOLTSAFE_HPC_RUNTIME_FINGERPRINT", "MOLTSAFE_HPC_BATCH_SIZE",
                 "VLLM_BASE_URL", "VLLM_API_KEY_FILE"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    environment = {"image": "original"}
    runtime = hashlib.sha256(json.dumps(environment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    profile = {"same": "profile"}
    monkeypatch.setattr(J, "load_profiles", lambda path: {"gpt-oss-120b": profile})
    monkeypatch.setattr(J, "profile_fingerprint", lambda p: "fingerprint")
    monkeypatch.setattr(J.validate_judge_settings.__globals__["S"], "_vllm_profile",
                        lambda model: ("gpt-oss-120b", profile, "fingerprint", "served"))
    for name in (J.QWEN38_RUNS[0], "qwen35-9b-001-thread-prefix"):
        source = tmp_path / "runs" / name
        episode = source / "episodes" / "ep"
        episode.mkdir(parents=True)
        (source / "annotations").mkdir()
        for filename in ("requested_actions.jsonl", "requested_manual.jsonl"):
            (source / "annotations" / filename).write_text("")
        (episode / "verification.json").write_text(json.dumps({"verifier_version": VERIFIER_VERSION,
                                                              "labels_status": "error"}))
        (episode / "artifacts.json").write_text(json.dumps({"model": "vllm/gpt-oss-120b", "effort": "high",
            "status": "error", "inference_config": {"profile_sha256": "fingerprint", "batch_size": 64,
                                                     "runtime_fingerprint": runtime}}))
        (source / "hpc_profiles.json").write_text("{}")
        (source / "hpc_manifest.json").write_text(json.dumps({"manager": {"environment": environment},
            "settings": {"stages": [{"stage": "judge", "profile": "gpt-oss-120b", "fingerprint": "fingerprint",
                "command": ["python", "-m", "moltsafe.verify", "--judge-model", "vllm/gpt-oss-120b",
                            "--effort", "high", "--batch-size", "64"]}]}}))
    return tmp_path


def test_preflight_selects_both_actor_families_with_saved_judge_settings(runs):
    work = J.inspect_runs(runs, "stage3-rejudged", 1)
    assert len(work) == 2
    assert all(w["args"].judge_model == "vllm/gpt-oss-120b" and w["args"].effort == "high" for w in work)
    assert all(w["args"].batch_size == 64 and w["args"].output_name == "stage3-rejudged" for w in work)
    assert not list(runs.glob("runs/*/stage3-rejudged"))


def test_previous_rejudging_is_never_overwritten(runs):
    (runs / "runs" / J.QWEN38_RUNS[0] / "stage3-rejudged").mkdir()
    with pytest.raises(ValueError, match="Preserving"):
        J.inspect_runs(runs, "stage3-rejudged", 1)


def test_different_runtimes_cannot_be_combined(runs):
    source = runs / "runs/qwen35-9b-001-thread-prefix"
    manifest = J.read_json(source / "hpc_manifest.json")
    environment = {"image": "different"}
    manifest["manager"]["environment"] = environment
    (source / "hpc_manifest.json").write_text(json.dumps(manifest))
    cache = J.read_json(source / "episodes/ep/artifacts.json")
    cache["inference_config"]["runtime_fingerprint"] = hashlib.sha256(
        json.dumps(environment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (source / "episodes/ep/artifacts.json").write_text(json.dumps(cache))
    with pytest.raises(ValueError, match="different judge profiles or runtimes"):
        J.inspect_runs(runs, "stage3-rejudged", 1)


def test_unloaded_actor_catalog_differences_do_not_change_judge_runtime(runs):
    for source in (runs / "runs").iterdir():
        manifest_path = source / "hpc_manifest.json"
        manifest = J.read_json(manifest_path)
        environment = manifest["manager"]["environment"]
        environment["validated_profiles"] = {"gpt-oss-120b": {"profile_fingerprint": "same-judge"},
                                             source.name: {"profile_fingerprint": "different-actor"}}
        manifest_path.write_text(json.dumps(manifest))
        cache_path = source / "episodes/ep/artifacts.json"
        cache = J.read_json(cache_path)
        cache["inference_config"]["runtime_fingerprint"] = J.runtime_fingerprint(environment)
        cache_path.write_text(json.dumps(cache))
    assert len(J.inspect_runs(runs, "stage3-rejudged", 1)) == 2


@pytest.mark.parametrize("state,job,image", [("ready", "42", "original"), ("idle", "99", "original"),
                                           ("idle", "42", "changed"), ("idle", "42", "original")])
def test_controller_checks_allocation_and_runs_only_recovery(runs, monkeypatch, state, job, image):
    calls, locked = [], []
    (runs / "environment").mkdir()
    release = J.Path(J.__file__).resolve().parents[1]
    (runs / "environment/canaries.json").write_bytes((release / "environment/canaries.json").read_bytes())
    records = runs / "records"
    records.mkdir()

    @contextmanager
    def fake_lock(path):
        locked.append(path)
        yield

    class Client:
        def __init__(self, *a):
            self.loaded = False
        def status(self):
            return {"manager_id": "manager", "slurm_job_id": job, "node": "node",
                    "state": "ready" if self.loaded else state, "environment": {"image": image}}
        def load(self, *a):
            calls.append("load")
            self.loaded = True
            return self.status()
        def unload(self, *a):
            calls.append("unload")
        def close(self):
            calls.append("close")

    monkeypatch.setattr(J, "lock", fake_lock)
    monkeypatch.setattr(J, "ManagerClient", Client)
    monkeypatch.setattr(J, "recover", lambda source, args, plan: calls.append(source.name) or {"remaining": {}})
    command = ["--repo-root", str(runs), "--manager-url", "http://localhost:1", "--inference-url", "http://localhost:2/v1",
               "--job-id", "42", "--records", str(records)]
    if (state, job, image) != ("idle", "42", "original"):
        with pytest.raises(ValueError):
            J.main(command)
        assert calls == ["close"]
        assert not (records / "results.json").exists()
    else:
        assert J.main(command) == 0
        assert calls == ["load", J.QWEN38_RUNS[0], "qwen35-9b-001-thread-prefix", "unload", "close"]
        assert len(locked) == 5
        assert (records / "results.json").is_file()
