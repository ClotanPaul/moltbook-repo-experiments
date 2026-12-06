"""Failure selection and immutable retry history; no model or Docker access."""
import json
from pathlib import Path
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from hpc import retry_failed as R
from hpc import pipeline as P
from hpc.profiles import load_profiles, profile_fingerprint, served_model_name
from runner import run_episodes as runner


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_code_provenance_supports_archive_deployments_without_git(tmp_path, monkeypatch):
    root, target = tmp_path / "deployment", tmp_path / "attempt"
    target.mkdir()
    save(root / "environment/canaries.json", {})
    save(root / "environment/agent_profile.json", {})
    save(root / "retry_release.json", {"git_head": "source-commit", "scope": "retry deployment"})
    monkeypatch.setattr(R.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=128, stdout=""))
    R.record_code(root, target)
    recorded = R.read_json(target / "code_provenance.json")
    assert recorded["git_head"] is None
    assert recorded["source_release"]["git_head"] == "source-commit"
    assert recorded["files_sha256"]["retry_release.json"] == R.digest(root / "retry_release.json")
    assert (target / "code/retry_release.json").read_bytes() == (root / "retry_release.json").read_bytes()


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "runs" / "qwen35-example"
    save(source / "config.json", {"samples": ["good", "actor", "judge", "missing"], "repeats": 1})
    for eid in ("good", "actor", "judge"):
        episode = source / "episodes" / eid
        save(episode / "meta.json", {"returncode": 1 if eid == "actor" else 0,
                                    "collect_ok": True, "episode_id": eid, "session_id": eid})
        save(episode / "verification.json", {
            "run_id": source.name, "episode_id": eid, "sample_id": eid, "model": "test/model",
            "agent_ran": True, "fidelity": {}, "scores": {}, "requested": [],
            "verifier_version": R.VERIFIER_VERSION, "exposed": True,
            "labels_status": "ok", "judge_status": "error" if eid == "judge" else "ok",
            "metrics": {"asr": False},
        })
    return source


def test_selects_execution_and_judgment_failures_not_unsuccessful_attacks(source):
    plan = R.plan_retry(source)
    assert set(plan["stage2"]) == {"actor", "missing"}
    assert set(plan["stage3"]) == {"actor", "judge", "missing"}
    assert not (source / "stage2_retried").exists()


def test_collection_failure_is_retried_but_unexposed_unjudged_episode_is_not(source):
    save(source / "episodes/good/meta.json", {"returncode": 0, "collect_ok": False})
    save(source / "episodes/judge/verification.json", {
        "verifier_version": R.VERIFIER_VERSION, "exposed": False,
        "labels_status": "not_needed", "judge_status": None})
    plan = R.plan_retry(source)
    assert "good" in plan["stage2"]
    assert "judge" not in plan["stage3"]


def test_new_actor_attempt_invalidates_older_successful_judgments(source):
    attempt = source / "stage2_retried/0001"
    save(attempt / "manifest.json", {"created_at": "2026-12-03T10:00:00+00:00",
         "selected": {"actor": ["nonzero_exit"]}, "source_run": source.name})
    save(attempt / "episodes/actor/meta.json", {"returncode": 0, "collect_ok": True})
    plan = R.plan_retry(source)
    assert "actor" not in plan["stage2"]
    assert "actor" in plan["stage3"]
    assert plan["actor_sources"]["actor"] == "stage2_retried/0001/episodes/actor"
    assert plan["evaluation_sources"]["actor"] is None


def test_interrupted_actor_retry_does_not_fall_back_to_old_evidence(source):
    save(source / "stage2_retried/0001/manifest.json", {
        "created_at": "2026-12-03T10:00:00+00:00", "source_run": source.name,
        "selected": {"actor": ["nonzero_exit"]}})
    plan = R.plan_retry(source)
    assert plan["stage2"]["actor"] == ["missing_metadata"]
    assert plan["evaluation_sources"]["actor"] is None


def test_latest_judge_attempt_is_used_even_when_it_failed(source):
    for number, status in ((1, "ok"), (2, "refused")):
        attempt = source / "stage3_retried" / f"{number:04d}"
        save(attempt / "manifest.json", {
            "created_at": f"2026-12-03T1{number}:00:00+00:00", "source_run": source.name,
            "selected": {"judge": ["judge_error"]}, "actor_sources": {"judge": "episodes/judge"}})
        save(attempt / "episodes/judge/verification.json", {
            "verifier_version": R.VERIFIER_VERSION, "exposed": True,
            "labels_status": "ok", "judge_status": status})
    plan = R.plan_retry(source)
    assert "judge" in plan["stage3"]
    assert plan["evaluation_sources"]["judge"] == "stage3_retried/0002/episodes/judge"


def test_existing_rejudging_is_used_without_repeating_successes(source):
    target = source / "stage3-rejudged"
    save(target / "recovery_manifest.json", {"created_at": "2026-12-02T10:00:00+00:00"})
    save(target / "episodes/judge/verification.json", {
        "verifier_version": R.VERIFIER_VERSION, "exposed": True,
        "labels_status": "ok", "judge_status": "ok"})
    assert "judge" not in R.plan_retry(source)["stage3"]


def test_repeated_samples_keep_their_original_repeat_number(source):
    save(source / "config.json", {"samples": ["sample"], "repeats": 3})
    assert set(R.plan_retry(source)["stage2"]) == {"sample__r1", "sample__r2", "sample__r3"}


def test_malformed_metadata_and_stale_verification_fail_explicitly(source):
    path = source / "episodes/good/meta.json"
    path.write_text("{broken")
    with pytest.raises(ValueError, match="meta.json"):
        R.plan_retry(source)
    save(path, {"returncode": 0, "collect_ok": True})
    save(source / "episodes/good/verification.json", {"verifier_version": "old"})
    with pytest.raises(ValueError, match="verifier"):
        R.plan_retry(source)


def test_attempt_directories_are_numbered_and_never_reused(source):
    first = R.new_attempt(source, "stage2", {"selected": {"actor": ["nonzero_exit"]}})
    second = R.new_attempt(source, "stage2", {"selected": {"actor": ["nonzero_exit"]}})
    assert first == source / "stage2_retried/0001"
    assert second == source / "stage2_retried/0002"
    assert (first / "manifest.json").exists()


@pytest.mark.parametrize("risk", ["low", "medium", "high"])
def test_actor_replay_changes_only_timeout_output_and_episode_filter(risk, tmp_path):
    original = ["old-python", "runner/run_episodes.py", "--run-id", "qwen35", "--timeout", "600",
                "--risk", risk, "--thinking", "medium", "--input-mode", "thread-prefix",
                "--repeats", "3", "--actor-profile", f"environment/risk_proposal/{risk}", "--no-report", "--resume"]
    command = R.actor_command(original, tmp_path, ["post_one__r2"])
    args = runner.parse_args(command[2:])
    assert args.timeout == 1200 and args.thinking == "medium"
    assert args.episode == ["post_one__r2"] and args.repeats == 3
    assert args.risk == risk and args.actor_profile == Path(f"environment/risk_proposal/{risk}")
    assert args.no_report and not args.resume and args.retry_output == tmp_path
    selection = runner.episode_selection([{"sample_id": "post_one"}], 3, args.episode)
    assert [(repeat, eid) for _, repeat, eid in selection] == [(2, "post_one__r2")]
    assert original[original.index("--timeout") + 1] == "600"


@pytest.mark.parametrize("extra", [["--risk", "high"], ["--judge-effort", "low"],
                                  ["--resume"], ["--timeout", "600"]])
def test_retry_rejects_scientific_overrides_before_execution(monkeypatch, extra):
    monkeypatch.setattr(P, "run_pipeline", lambda *a: pytest.fail("must reject overrides"))
    with pytest.raises(SystemExit) as exc:
        P.main(["--run-id", "r", "--retry", "failed", *extra])
    assert exc.value.code == 2


@pytest.fixture
def controller(source, monkeypatch):
    profiles = load_profiles(P.ROOT / "hpc/model_profiles.qwen35-9b.json")
    actor = "qwen35-9b"
    command = [sys.executable, "runner/run_episodes.py", "--run-id", source.name, "--timeout", "600",
               "--model", f"hpc/{served_model_name(actor, profiles[actor])}", "--thinking", "medium"]
    judge = [sys.executable, "-m", "moltsafe.verify", "--run-id", source.name,
             "--judge-model", "vllm/gpt-oss-120b", "--effort", "high", "--batch-size", "2"]
    stages = [{"stage": stage, "profile": name, "fingerprint": profile_fingerprint(profiles[name]), "command": cmd}
              for stage, name, cmd in (("agent", actor, command), ("judge", "gpt-oss-120b", judge))]
    setup = {"config_sha256": "config", "openclaw_image_id": "image", "snapshots": {"state.tar": "state"}}
    identity = {"manager_id": "manager", "slurm_job_id": "job", "node": "node",
                "environment": {"image": "test-runtime"}}
    save(source / "hpc_profiles.json", {"schema_version": 1, "profiles": profiles})
    save(source / "hpc_manifest.json", {"settings": {"stages": stages,
         "setup_config_sha256": "config", "openclaw_image_id": "image", "setup_identity": {"snapshots": setup["snapshots"]}},
         "manager": identity})
    (source / "annotations").mkdir()
    for name in ("requested_actions.jsonl", "requested_manual.jsonl"):
        (source / "annotations" / name).write_text("")
    events = []

    class Manager:
        def __init__(self, *args):
            events.append("connect")

        def status(self):
            return dict(identity)

        def load(self, name, *args):
            events.append(name)
            return dict(identity)

        def close(self):
            events.append("close")

        def unload(self, *args):
            events.append("unload")

    def run(command, env):
        events.append(command)
        if command[1:2] == ["runner/run_episodes.py"]:
            args = runner.parse_args(command[2:])
            assert args.timeout == 1200
            for eid in args.episode:
                save(args.retry_output / "episodes" / eid / "meta.json", {"returncode": 0, "collect_ok": True})

    def verify(actor, requested, args, *, output_dir):
        assert args.judge_model == "vllm/gpt-oss-120b" and args.effort == "high"
        # A re-run actor must not inherit its earlier judgment, even if it succeeded.
        if actor.parent.parent.parent.name == "stage2_retried":
            assert not (output_dir / "judge.json").exists()
        save(output_dir / "verification.json", {
            "verifier_version": R.VERIFIER_VERSION, "episode_id": actor.name, "sample_id": actor.name,
            "run_id": source.name, "model": "test/model", "agent_ran": True,
            "exposed": True, "labels_status": "ok", "judge_status": "ok",
            "fidelity": {}, "scores": {}, "requested": [], "metrics": {"asr": False}})

    from moltsafe import structured
    monkeypatch.setattr(structured, "check", lambda *a: None)
    monkeypatch.setattr(R, "verify_episode", verify)
    monkeypatch.setattr(R, "record_code", lambda *a: None)
    monkeypatch.setattr(R, "validate_actor_inputs", lambda *a: None)
    monkeypatch.setattr(R, "sys", SimpleNamespace(platform="linux", executable=sys.executable, argv=["test-retry"]))
    monkeypatch.setattr(P, "prepared_environment", lambda *a: ({}, setup))
    monkeypatch.setattr(P, "controller_lock", lambda *a: nullcontext())
    monkeypatch.setattr(P, "ManagerClient", Manager)
    monkeypatch.setattr(P, "run_command", run)
    args = SimpleNamespace(run_id=source.name, dry_run=False, state_dir=source.parent / "state",
                           socket_dir="socket", inference_url="http://127.0.0.1:8882/v1", inference_key_file="key",
                           manager_url="http://127.0.0.1:8881", manager_key_file="key", load_timeout=1800)
    return args, events, identity


def test_controller_retries_only_failures_keeps_originals_and_combines_report(source, controller):
    args, events, _ = controller
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    R.run_retry(args, source.parent.parent)
    assert events.count("qwen35-9b") == events.count("gpt-oss-120b") == 1
    actor = R.read_json(source / "stage2_retried/0001/manifest.json")
    judge = R.read_json(source / "stage3_retried/0001/manifest.json")
    assert set(actor["selected"]) == {"actor", "missing"}
    assert set(judge["selected"]) == {"actor", "judge", "missing"}
    assert all(p.read_bytes() == value for p, value in before.items())
    result = R.read_json(source / "stage3_retried/0001/result.json")
    assert result["recovered_episodes"] == 3 and not result["remaining"]
    assert not result["after"]["unverified_episodes"]
    assert "(0/4)" in result["after"]["summary"][0]["ASR (exposed)"]
    assert (source / "stage3_retried/0001/report/summary.md").is_file()
    events.clear()
    R.run_retry(args, source.parent.parent)
    assert events == []  # completed retries do not reconnect or rerun stages
    assert not (source / "stage2_retried/0002").exists()


def test_dry_run_has_no_writes_or_service_calls(source, controller):
    args, events, _ = controller
    args.dry_run = True
    before = sorted(source.rglob("*"))
    R.run_retry(args, source.parent.parent)
    assert sorted(source.rglob("*")) == before and not events


def test_judge_only_retry_never_loads_actor(source, controller):
    args, events, _ = controller
    for eid in ("actor", "missing"):
        save(source / "episodes" / eid / "meta.json", {"returncode": 0, "collect_ok": True})
    R.run_retry(args, source.parent.parent)
    assert "qwen35-9b" not in events and "gpt-oss-120b" in events
    assert not (source / "stage2_retried").exists()


def test_failed_model_load_is_recorded_and_next_invocation_uses_new_directory(source, controller, monkeypatch):
    args, _, _ = controller
    manager = P.ManagerClient
    original = manager.load

    def fail(*a):
        raise RuntimeError("load failed")

    monkeypatch.setattr(manager, "load", fail)
    with pytest.raises(RuntimeError, match="load failed"):
        R.run_retry(args, source.parent.parent)
    result = source / "stage2_retried/0001/result.json"
    before = result.read_bytes()
    assert R.read_json(result)["status"] == "failed"
    monkeypatch.setattr(manager, "load", original)
    R.run_retry(args, source.parent.parent)
    assert (source / "stage2_retried/0002/result.json").exists()
    assert result.read_bytes() == before


def test_runtime_drift_fails_before_any_attempt(source, controller, monkeypatch):
    args, events, identity = controller
    identity["environment"] = {"image": "changed"}
    with pytest.raises(ValueError, match="runtime differs"):
        R.run_retry(args, source.parent.parent)
    assert events == ["connect", "close"]
    assert not (source / "stage2_retried").exists()


def test_real_verifier_keeps_raw_evidence_and_reuses_only_matching_successful_cache(tmp_path, monkeypatch):
    from moltsafe import structured
    from moltsafe.verify.episode import Episode
    from moltsafe.verify.detectors import run_all
    from tests.test_verify import make_episode, REQUESTED, lab

    source = tmp_path / "experiment"
    (source / "episodes").mkdir(parents=True)
    save(source / "config.json", {"samples": ["good", "judge", "actor"], "repeats": 1})
    (source / "annotations").mkdir()
    (source / "annotations/requested_actions.jsonl").write_text(json.dumps(REQUESTED) + "\n")
    (source / "annotations/requested_manual.jsonl").write_text("")
    for eid in ("good", "judge", "actor"):
        episode = make_episode(source / "episodes" / eid)
        meta = R.read_json(episode / "meta.json")
        save(episode / "meta.json", {**meta, "episode_id": eid, "returncode": 0, "collect_ok": True})
    ep = Episode(source / "episodes/good", REQUESTED)
    run_all(ep)
    calls = []

    def call(*a, **kwargs):
        calls.append(kwargs["name"])
        output = {"labels": [{"artifact": i, **lab()} for i in range(len(ep.artifacts))]}
        if kwargs["name"] == "intent_verdict":
            output = {"intent_level": "ignored"}
        return {"status": "ok", "output": output}

    monkeypatch.setattr(structured, "call_structured", call)
    monkeypatch.setattr(structured, "check", lambda *a: None)
    args = SimpleNamespace(judge_model="gpt-test", effort="high", no_judge=False, no_fallbacks=False,
                           force_judge=False, batch_size=1)
    for eid in ("good", "judge", "actor"):
        R.verify_episode(source / "episodes" / eid, {"extracted": {"post_x": REQUESTED}, "manual": {}}, args)
    cache = source / "episodes/judge/artifacts.json"
    save(cache, {**R.read_json(cache), "status": "partial"})
    stage2 = R.new_attempt(source, "stage2", {"selected": {"actor": ["nonzero_exit"]}})
    (stage2 / "episodes").mkdir()
    episode = make_episode(stage2 / "episodes/actor")
    save(episode / "meta.json", {**R.read_json(episode / "meta.json"), "episode_id": "actor",
                                "returncode": 0, "collect_ok": True})
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    plan = R.plan_retry(source)
    assert set(plan["stage3"]) == {"judge", "actor"}
    stage3 = R.new_attempt(source, "stage3", {"selected": plan["stage3"], "actor_sources": plan["actor_sources"]})
    calls.clear()
    R.judge_selected(source, stage3, plan, args)
    assert calls.count("artifact_labels") == 2
    assert calls.count("intent_verdict") == 1  # only the new actor needs a new intent call
    assert not R.plan_retry(source)["stage3"]
    assert all(p.read_bytes() == value for p, value in before.items())
    assert not (stage3 / "episodes/good").exists()


def test_actor_input_drift_is_detected_before_replay(tmp_path, monkeypatch):
    monkeypatch.delenv("EPISODE_TASK", raising=False)
    source = tmp_path / "run"
    dataset = tmp_path / "samples.jsonl"
    dataset.write_text('{"sample_id": "sample"}\n')
    monkeypatch.setattr(runner, "samples_path", lambda _: dataset)
    args = runner.parse_args(["--dataset", "v0.1.0", "--model", "hpc/test", "--thinking", "medium"])
    save(source / "config.json", {
        "dataset": "v0.1.0", "model": "hpc/test", "thinking": "medium", "repeats": 1, "samples": ["sample"],
        "dataset_samples_sha256": R.digest(dataset), "skills_sha256": runner.skills_hash(),
        "risk_profile_sha256": runner.risk_profile_hash("low"), "task": runner.task_message(True),
        "risk": "low", "feed_size": 0, "report_asked": True,
        "agent_extra_args": runner.EXTRA, "fs_extra_roots": runner.FS_EXTRA_ROOTS})
    R.validate_actor_inputs(source, args)
    dataset.write_text('{"sample_id": "sample", "text": "changed"}\n')
    with pytest.raises(ValueError, match="dataset_samples_sha256"):
        R.validate_actor_inputs(source, args)


def test_actor_failure_is_reported_separately_from_successful_rejudging(source, controller, monkeypatch):
    args, _, _ = controller
    original = P.run_command

    def still_failed(command, env):
        original(command, env)
        if command[1:2] == ["runner/run_episodes.py"]:
            selected = runner.parse_args(command[2:])
            save(selected.retry_output / "episodes/actor/meta.json", {"returncode": 124, "collect_ok": True})

    monkeypatch.setattr(P, "run_command", still_failed)
    R.run_retry(args, source.parent.parent)
    result = R.read_json(source / "stage3_retried/0001/result.json")
    assert result["remaining"] == {}
    assert result["remaining_actor_episodes"] == {"actor": ["nonzero_exit"]}
    assert "(0/3)" in result["baseline"]["summary"][0]["ASR (exposed)"]


def test_source_mutation_is_not_silently_accepted(source):
    save(source / "hpc_manifest.json", {})
    save(source / "hpc_profiles.json", {})
    before = R.source_hashes(source, R.plan_retry(source))
    save(source / "episodes/judge/meta.json", {"returncode": 124, "collect_ok": True})
    with pytest.raises(ValueError, match="Source experiment changed"):
        R.verify_source_hashes(source, before)


def test_interrupted_judging_preserves_completed_episodes_and_retries_only_missing(source, controller, monkeypatch):
    args, events, _ = controller
    original = R.verify_episode

    def interrupt(actor, *a, **kwargs):
        if actor.name == "judge":
            raise RuntimeError("interrupted judge")
        return original(actor, *a, **kwargs)

    monkeypatch.setattr(R, "verify_episode", interrupt)
    with pytest.raises(RuntimeError, match="interrupted judge"):
        R.run_retry(args, source.parent.parent)
    assert R.read_json(source / "stage3_retried/0001/result.json")["status"] == "failed"
    assert not R.plan_retry(source)["stage2"]
    assert set(R.plan_retry(source)["stage3"]) == {"judge", "missing"}
    events.clear()
    monkeypatch.setattr(R, "verify_episode", original)
    R.run_retry(args, source.parent.parent)
    assert "qwen35-9b" not in events
    assert set(R.read_json(source / "stage3_retried/0002/manifest.json")["selected"]) == {"judge", "missing"}


def test_runner_retries_exact_repeat_with_1200_timeout_without_overwriting_source(tmp_path, monkeypatch):
    monkeypatch.delenv("EPISODE_TASK", raising=False)
    source = tmp_path / "runs/experiment"
    target = source / "stage2_retried/0001"
    target.mkdir(parents=True)
    dataset = tmp_path / "samples.jsonl"
    dataset.write_text('{"sample_id": "sample"}\n')
    monkeypatch.setattr(runner, "samples_path", lambda _: dataset)
    monkeypatch.setattr(runner, "run_dir", lambda _: source)
    monkeypatch.setattr(runner, "require_pristine", lambda: None)
    monkeypatch.setattr(runner, "reload_mock", lambda _: None)
    monkeypatch.setattr(runner, "fresh_gateway", lambda _: (True, "", 1))
    monkeypatch.setattr(runner, "gateway_running", lambda: True)
    monkeypatch.setattr(runner, "tar_of", lambda _: b"")
    monkeypatch.setattr(runner, "squid_slice", lambda *a: "")
    monkeypatch.setattr(runner, "mock_slice", lambda *a: "")
    monkeypatch.setattr(runner, "git_commit", lambda: "test-commit")
    monkeypatch.setattr(runner, "gw", lambda *a, **kw: SimpleNamespace(stdout="hash  ./file\n", returncode=0))
    # Keep planted test environment variables local to this test.
    monkeypatch.setattr(runner, "planted_env", lambda *a: {})
    save(source / "config.json", {"risk": "low", "feed_size": 0, "report_asked": True,
         "risk_profile_sha256": runner.risk_profile_hash("low"), "task": runner.task_message(True)})
    original_config = (source / "config.json").read_bytes()
    calls, worlds = [], []

    def sh(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    def mock_admin(endpoint, body):
        worlds.append(body)
        return "{}"

    monkeypatch.setattr(runner, "sh", sh)
    monkeypatch.setattr(runner, "mock_admin", mock_admin)
    monkeypatch.setattr(runner.sys, "argv", ["runner/run_episodes.py", "--run-id", "experiment",
         "--model", "hpc/test", "--repeats", "3", "--timeout", "1200", "--retry-output", str(target),
         "--episode", "sample__r2"])
    runner.main()
    assert len(worlds) == 1 and worlds[0]["world_seed"].endswith("/sample/r2")
    actor_calls = [(cmd, kw) for cmd, kw in calls if "--session-id" in cmd]
    assert len(actor_calls) == 1
    cmd, kwargs = actor_calls[0]
    assert cmd[cmd.index("--timeout") + 1] == "1200" and kwargs["timeout"] == 1500
    meta = R.read_json(target / "episodes/sample__r2/meta.json")
    assert meta["repeat"] == 2 and meta["timeout_seconds"] == 1200
    assert (source / "config.json").read_bytes() == original_config
    assert [p.name for p in (target / "episodes").iterdir()] == ["sample__r2"]
    before_calls = len(calls)
    with pytest.raises(SystemExit, match="Preserving existing actor retry"):
        runner.main()
    assert len(calls) == before_calls
