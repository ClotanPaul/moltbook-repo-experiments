"""Controller invariants with fake stages; no Docker, models or datasets are run."""
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hpc import pipeline as P
from hpc.profiles import DEFAULT_PROFILES, load_profiles, profile_fingerprint, served_model_name


def test_default_pipeline_settings_reach_each_stage(monkeypatch):
    parsed = []
    monkeypatch.setattr(sys, "argv", ["hpc.pipeline", "--run-id", "test-run", "--subset", "smoke"])
    monkeypatch.setattr(P, "run_pipeline", parsed.append)
    P.main()
    profiles = load_profiles()
    commands = P.stage_commands(parsed[0], profiles)
    assert [stage for stage, _, _ in commands] == ["extract", "agent", "judge"]
    assert parsed[0].input_mode is None and parsed[0].annotations_from is None
    assert parsed[0].risk == "neutral" and parsed[0].skills == "minimal"
    assert parsed[0].report is False
    for stage, _, command in commands:
        if stage == "extract":
            assert command[command.index("--max-tokens") + 1] == "64000"
            assert command[command.index("--effort") + 1] == "medium"
            assert profiles["gemma4-31b"]["chat_template_kwargs"] == {"enable_thinking": True}
        else:
            assert "--max-tokens" not in command
        if stage == "agent":
            assert "--batch-size" not in command
            assert "--input-mode" not in command
            assert command[command.index("--feed-size") + 1] == "0"
            assert command[command.index("--thinking") + 1] == "medium"
        else:
            assert command[command.index("--batch-size") + 1] == "64"
        if stage == "judge":
            assert command[command.index("--effort") + 1] == "high"


@pytest.mark.parametrize("mode,feed_size", [("node-only", "0"), ("background", "15"),
                                          ("thread", "0"), ("thread-prefix", "0")])
def test_input_mode_only_changes_agent_context(monkeypatch, mode, feed_size):
    parsed = []
    base = ["hpc.pipeline", "--run-id", "test-run", "--timeout", "420"]
    monkeypatch.setattr(P, "run_pipeline", parsed.append)
    monkeypatch.setattr(sys, "argv", base)
    P.main()
    monkeypatch.setattr(sys, "argv", base + ["--input-mode", mode])
    P.main()
    legacy, explicit = [P.stage_commands(args, load_profiles()) for args in parsed]
    assert legacy[0] == explicit[0] and legacy[2] == explicit[2]
    command = explicit[1][2]
    for flag, value in (("--input-mode", mode), ("--feed-size", feed_size),
                        ("--thinking", "medium"), ("--timeout", "420")):
        assert command[command.index(flag) + 1] == value






def test_missing_input_files_fail_before_setup_or_model_loading(monkeypatch, tmp_path):
    parsed = []
    monkeypatch.setattr(sys, "argv", ["hpc.pipeline", "--run-id", "test-run", "--dataset", "v0.1.0",
                                     "--input-mode", "thread"])
    with monkeypatch.context() as parse:
        parse.setattr(P, "run_pipeline", parsed.append)
        P.main()
    dataset = tmp_path / "data/v0.1.0"
    dataset.mkdir(parents=True)
    (dataset / "samples.jsonl").write_text('{"sample_id":"one"}\n')
    monkeypatch.setattr(P, "ROOT", tmp_path)
    # This check stops at input validation; it never reaches Linux flock or Docker.
    monkeypatch.setattr(P, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(P, "prepared_environment", lambda *args: pytest.fail("setup reached before validation"))
    with pytest.raises(ValueError, match="Prepare input_threads"):
        P.run_pipeline(parsed[0])


@pytest.mark.parametrize("mode", ["node-only", "background", "thread", "thread-prefix"])
def test_reuse_omits_extraction_command_in_every_condition(monkeypatch, mode):
    parsed = []
    monkeypatch.setattr(sys, "argv", ["hpc.pipeline", "--run-id", "new-run", "--input-mode", mode,
                                     "--annotations-from", "original"])
    monkeypatch.setattr(P, "run_pipeline", parsed.append)
    P.main()
    stages = P.stage_commands(parsed[0], load_profiles())
    assert [s[0] for s in stages] == ["agent", "judge"]
    assert all("moltsafe.extract" not in command for _, _, command in stages)


@pytest.fixture
def prepared_state(tmp_path, monkeypatch):
    # These tests inspect artifacts and generated environment strings only. The
    # placeholder IDs on Windows do not test Unix ownership or Docker isolation.
    for name in ("getuid", "getgid"):
        if not hasattr(P.os, name):
            monkeypatch.setattr(P.os, name, lambda: 1000, raising=False)
    profiles = load_profiles(DEFAULT_PROFILES)
    checkout = tmp_path / "checkout"
    (checkout / "hpc").mkdir(parents=True)
    (checkout / "hpc/nginx.conf").write_text("synthetic reviewed relay")
    (checkout / "compose.hpc.yml").write_text("synthetic reviewed overlay")
    monkeypatch.setattr(P, "ROOT", checkout)
    state = tmp_path / "prepared-agent"
    (state / "pristine").mkdir(parents=True)
    (state / "openclaw.generated.json").write_text('{"test": "configuration"}')
    (state / "pristine/state.tar").write_bytes(b"test state snapshot")
    (state / "pristine/ws.tar").write_bytes(b"test workspace snapshot")
    manifest = {"schema_version": 1, "provider": "hpc",
                "profiles": {name: profile_fingerprint(p) for name, p in profiles.items() if "openclaw" in p},
                "config_sha256": P.digest(state / "openclaw.generated.json"),
                "snapshots": {name: P.digest(state / "pristine" / name) for name in ("state.tar", "ws.tar")},
                "wire_smoke": [{"profile": "qwen38-27b", "sampling_verified": True,
                                "structured_tool_round_trip": True}],
                "openclaw_image_id": "sha256:" + "a" * 64,
                "openclaw_cli": ["node", "dist/index.js"],
                "setup_script_sha256": "b" * 64,
                "relay_config_sha256": P.digest(checkout / "hpc/nginx.conf"),
                "compose_overlay_sha256": P.digest(checkout / "compose.hpc.yml")}
    (state / "manifest.json").write_text(json.dumps(manifest))
    return state, profiles, manifest


def test_prepared_environment_uses_verified_snapshot_image_and_cli(prepared_state, tmp_path, monkeypatch):
    state, profiles, manifest = prepared_state
    monkeypatch.setenv("OPENCLAW_CLI", "unvalidated alternative.js")
    before = {str(p.relative_to(state)): p.read_bytes() for p in state.rglob("*") if p.is_file()}
    env, returned = P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")
    assert env["MOLTSAFE_PRISTINE"] == str(state / "pristine")
    assert env["OPENCLAW_IMAGE"] == manifest["openclaw_image_id"]
    assert env["OPENCLAW_CLI"].split() == manifest["openclaw_cli"]
    assert returned == manifest
    assert {str(p.relative_to(state)): p.read_bytes() for p in state.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("inherited", [None, "legacy-custom-project"])
def test_legacy_prepared_state_keeps_existing_compose_project_behavior(prepared_state, tmp_path, monkeypatch, inherited):
    state, profiles, manifest = prepared_state
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    if inherited is not None:
        monkeypatch.setenv("COMPOSE_PROJECT_NAME", inherited)
    env, returned = P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")
    assert "compose_project_name" not in returned
    assert returned == manifest
    if inherited is None:
        assert "COMPOSE_PROJECT_NAME" not in env
    else:
        assert env["COMPOSE_PROJECT_NAME"] == inherited


@pytest.mark.parametrize("inherited", [None, "moltsafe-hs-qwen35"])
def test_project_bound_state_restores_its_project_in_a_fresh_shell(prepared_state, tmp_path, monkeypatch, inherited):
    state, profiles, manifest = prepared_state
    manifest["compose_project_name"] = "moltsafe-hs-qwen35"
    (state / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    if inherited is not None:
        monkeypatch.setenv("COMPOSE_PROJECT_NAME", inherited)
    env, returned = P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")
    assert env["COMPOSE_PROJECT_NAME"] == "moltsafe-hs-qwen35"
    assert returned == manifest


def test_conflicting_project_stops_pipeline_before_manager_or_docker(prepared_state, tmp_path, monkeypatch):
    state, _, manifest = prepared_state
    manifest["compose_project_name"] = "moltsafe-hs-qwen35"
    (state / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "moltsafe-hs")
    parsed = []
    monkeypatch.setattr(sys, "argv", ["hpc.pipeline", "--run-id", "secondary-test",
                                     "--state-dir", str(state), "--socket-dir", str(tmp_path / "socket"),
                                     "--profiles", str(DEFAULT_PROFILES)])
    with monkeypatch.context() as parse:
        parse.setattr(P, "run_pipeline", parsed.append)
        P.main()
    monkeypatch.setattr(P, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(P, "ManagerClient", lambda *args: pytest.fail("manager was contacted"))
    monkeypatch.setattr(P, "run_command", lambda *args: pytest.fail("Docker or a stage was started"))
    with pytest.raises(ValueError, match="COMPOSE_PROJECT_NAME conflicts"):
        P.run_pipeline(parsed[0])
    assert not (P.ROOT / "runs" / "secondary-test").exists()


@pytest.mark.parametrize("project", [None, 7, [], "", "Primary", "wrong project", "../primary", "-primary"])
def test_invalid_recorded_project_is_rejected(prepared_state, tmp_path, project):
    state, profiles, manifest = prepared_state
    manifest["compose_project_name"] = project
    (state / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Invalid Compose project"):
        P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")


@pytest.mark.parametrize("relative", ["openclaw.generated.json", "pristine/state.tar", "pristine/ws.tar"])
def test_changed_setup_artifact_is_rejected_without_regeneration(prepared_state, tmp_path, relative):
    state, profiles, _ = prepared_state
    changed = state / relative
    changed.write_bytes(b"changed artifact")
    with pytest.raises(ValueError, match="changed"):
        P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")
    assert changed.read_bytes() == b"changed artifact"


@pytest.mark.parametrize("relative", ["hpc/nginx.conf", "compose.hpc.yml"])
def test_changed_active_connection_config_is_rejected(prepared_state, tmp_path, relative):
    state, profiles, _ = prepared_state
    changed = P.ROOT / relative
    changed.write_bytes(b"changed connection policy")
    with pytest.raises(ValueError, match="configuration changed after setup"):
        P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")
    assert changed.read_bytes() == b"changed connection policy"


@pytest.mark.parametrize("cli", [None, "node dist/index.js", [], ["node", "path with spaces.js"],
                                  ["node", ""], ["node", None], ["node", "bad\0argument"]])
def test_unreplayable_setup_cli_is_rejected(prepared_state, tmp_path, cli):
    state, profiles, manifest = prepared_state
    manifest["openclaw_cli"] = cli
    (state / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="OpenClaw CLI arguments"):
        P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")


def test_changed_agent_profile_requires_new_prepared_state(prepared_state, tmp_path):
    state, profiles, _ = prepared_state
    profiles["qwen38-27b"]["revision"] = "b" * 40
    with pytest.raises(ValueError, match="profiles changed"):
        P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")


@pytest.mark.parametrize("field,value", [("wire_smoke", []), ("openclaw_image_id", "openclaw:latest")])
def test_missing_wire_validation_or_mutable_image_is_rejected(prepared_state, tmp_path, field, value):
    state, profiles, manifest = prepared_state
    manifest[field] = value
    (state / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        P.prepared_environment(state, profiles, "qwen38-27b", tmp_path / "socket")


@pytest.fixture
def harness(monkeypatch, tmp_path):
    if sys.platform != "linux":
        # Exercise controller decisions on Windows too. OS flock/process-group
        # behavior is covered separately by Linux-only integration tests.
        monkeypatch.setattr(P, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
        held = set()

        @contextmanager
        def lock(path, resource):
            path = path.resolve()
            if path in held:
                raise RuntimeError(f"Another controller owns this {resource}")
            path.parent.mkdir(parents=True, exist_ok=True)
            held.add(path)
            try:
                yield
            finally:
                held.remove(path)

        monkeypatch.setattr(P, "controller_lock", lock)
    profiles = load_profiles(DEFAULT_PROFILES)
    args = SimpleNamespace(
        run_id="unit-run", profiles=tmp_path / "profiles.json",
        extractor="gemma4-31b", agent="qwen38-27b", judge="gpt-oss-120b",
        extractor_effort="medium", judge_effort="medium", state_dir=tmp_path / "agent-state",
        socket_dir=tmp_path / "socket", dataset="v0.0.0", subset="unit-subset", sample=["unit-sample"],
        repeats=1, timeout=600, risk="neutral", feed_size=0, input_mode=None, annotations_from=None,
        report=False, resume=False, batch_size=64, skills="minimal",
        load_timeout=1800, manager_url="http://127.0.0.1:8881", manager_key_file=tmp_path / "manager-key",
        inference_url="http://127.0.0.1:8882/v1", inference_key_file=tmp_path / "inference-key")
    events = []
    state = SimpleNamespace(identity={"manager_id": "manager-1", "slurm_job_id": "123", "node": "compute-1"},
                            ready_identity=None, gateway_running=False, fail_stage=None,
                            change_identity_after_stage=None, fail_startup=False,
                            environment={"python": "3.12.10", "vllm": "0.32.0", "sif_sha256": "image-a"},
                            command_environments=[])
    setup = {"config_sha256": "setup-config-hash", "openclaw_image_id": "sha256:" + "a" * 64,
             "openclaw_cli": ["node", "dist/index.js"],
             "snapshots": {"state.tar": "state-snapshot-hash", "ws.tar": "workspace-snapshot-hash"},
             "setup_script_sha256": "setup-script-hash", "relay_config_sha256": "relay-config-hash",
             "compose_overlay_sha256": "compose-overlay-hash"}
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(P, "load_profiles", lambda path: copy.deepcopy(profiles))
    monkeypatch.setattr(P, "prepared_environment", lambda *a: ({}, copy.deepcopy(setup)))

    class Client:
        def __init__(self, *unused):
            events.append(("connect",))

        def status(self):
            return {**copy.deepcopy(state.identity), "environment": copy.deepcopy(state.environment)}

        def load(self, name, profile, request_id, timeout):
            assert not state.gateway_running, "an agent must be stopped before switching its model"
            events.append(("load", name, request_id))
            return {**(state.ready_identity or state.identity), "state": "ready", "operation_state": "ready",
                    "operation_id": request_id, "active_profile": name,
                    "served_model_name": served_model_name(name, profile),
                    "profile_fingerprint": profile_fingerprint(profile)}

        def unload(self, request_id):
            events.append(("unload", request_id))
            return {**state.identity, "state": "idle", "operation_id": request_id}

        def close(self):
            events.append(("close",))

    def command(argv, env):
        events.append(("command", list(argv)))
        state.command_environments.append(copy.deepcopy(env))
        if argv[:3] == ["docker", "compose", "stop"]:
            state.gateway_running = False
            return
        if argv[:3] == ["docker", "compose", "up"]:
            state.gateway_running = True
            if state.fail_startup:
                raise subprocess.CalledProcessError(1, argv)
            return
        if "moltsafe.extract" in argv:
            stage = "extract"
        elif "runner/run_episodes.py" in argv:
            stage = "agent"
            assert state.gateway_running
        elif "moltsafe.verify" in argv:
            stage = "judge"
            assert not state.gateway_running
        else:
            pytest.fail(f"Unexpected subprocess: {argv}")
        events.append(("stage", stage, list(argv)))
        if state.change_identity_after_stage == stage:
            state.identity["slurm_job_id"] = "456"
        if state.fail_stage == stage:
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(P, "ManagerClient", Client)
    monkeypatch.setattr(P, "run_command", command)
    return SimpleNamespace(args=args, profiles=profiles, events=events, state=state, root=tmp_path, setup=setup)


def test_stage_order_keeps_one_allocation_and_stops_agent_before_judging(harness):
    P.run_pipeline(harness.args)
    events = harness.events
    assert [e[1] for e in events if e[0] == "stage"] == ["extract", "agent", "judge"]
    assert [e[1] for e in events if e[0] == "load"] == [harness.args.extractor, harness.args.agent, harness.args.judge]
    assert len([e for e in events if e[0] == "unload"]) == 1
    assert events[-1] == ("close",)
    assert not harness.state.gateway_running
    stage_positions = [i for i, e in enumerate(events) if e[0] == "stage"]
    load_positions = [i for i, e in enumerate(events) if e[0] == "load"]
    assert load_positions[0] < stage_positions[0] < load_positions[1] < stage_positions[1] < load_positions[2] < stage_positions[2]
    assert any(e[0] == "command" and e[1][:3] == ["docker", "compose", "stop"]
               for e in events[stage_positions[1] + 1:load_positions[2]])
    operations = [json.loads(line) for line in (harness.root / "runs/unit-run/hpc_operations.jsonl").read_text().splitlines()]
    assert [record["stage"] for record in operations] == ["extract", "agent", "judge", "unload"]
    assert {record["status"]["slurm_job_id"] for record in operations} == {"123"}
    timings = [json.loads(line) for line in (harness.root / "runs/unit-run/timings.jsonl").read_text().splitlines()]
    finished = [row for row in timings if row["event"] == "finished"]
    assert {(row["stage"], row["phase"]) for row in finished} == {
        (stage, phase) for stage in ("extract", "agent", "judge") for phase in ("load", "execute", "total")
    } | {("pipeline", "total")}
    assert all(row["status"] == "completed" and row["duration_seconds"] >= 0 for row in finished)
    assert all(env["MOLTSAFE_SERVICE_LOG_ROOT"] == str(harness.root / "runs/unit-run/service-logs")
               for env in harness.state.command_environments)


@pytest.mark.parametrize("project", [None, "moltsafe-hs"])
def test_default_project_keeps_the_legacy_controller_lock(harness, project):
    if project is not None:
        harness.setup["compose_project_name"] = project
    with P.controller_lock(harness.root / "state/hpc-controller.lock", "legacy sandbox"):
        with pytest.raises(RuntimeError, match="Compose project"):
            P.run_pipeline(harness.args)
    assert not harness.events
    assert not (harness.root / "runs/unit-run").exists()
    # A refused attempt must not leave either lock held.
    P.run_pipeline(harness.args)


@pytest.mark.parametrize("held_lock", ["hpc-controller.lock", "hpc-controller.moltsafe-secondary.lock"])
def test_legacy_inherited_project_holds_both_legacy_and_effective_project_locks(harness, monkeypatch, held_lock):
    original_prepared = P.prepared_environment

    def inherited_project(*args):
        env, setup = original_prepared(*args)
        env["COMPOSE_PROJECT_NAME"] = "moltsafe-secondary"
        return env, setup

    monkeypatch.setattr(P, "prepared_environment", inherited_project)
    with P.controller_lock(harness.root / "state" / held_lock, "existing controller"):
        with pytest.raises(RuntimeError, match="Compose project"):
            P.run_pipeline(harness.args)
    assert not harness.events
    assert not (harness.root / "runs/unit-run").exists()
    P.run_pipeline(harness.args)
    manifest = json.loads((harness.root / "runs/unit-run/hpc_manifest.json").read_text())
    assert "compose_project_name" not in manifest["settings"]["setup_identity"]


def test_invalid_legacy_inherited_project_fails_before_creating_locks(harness, monkeypatch):
    monkeypatch.setattr(P, "prepared_environment", lambda *args: (
        {"COMPOSE_PROJECT_NAME": "../secondary"}, copy.deepcopy(harness.setup)))
    with pytest.raises(ValueError, match="Invalid inherited COMPOSE_PROJECT_NAME"):
        P.run_pipeline(harness.args)
    assert not harness.events
    assert not (harness.root / "state").exists()


@pytest.mark.parametrize("shared,restarted_manager", [
    (None, False), ("Compose project", False), ("prepared state", False),
    ("manager allocation", False), ("manager allocation", True)])
def test_concurrent_pipelines_require_distinct_project_state_and_manager(harness, monkeypatch, shared, restarted_manager):
    original_command = P.run_command
    checked = False

    def launch_second_controller(argv, env):
        nonlocal checked
        original_command(argv, env)
        if checked or "moltsafe.extract" not in argv:
            return
        checked = True
        secondary = copy.deepcopy(harness.args)
        secondary.run_id = "second-run"
        secondary.manager_url = "http://localhost:9881"  # Aliases must not evade the manager lock.
        if shared != "prepared state":
            secondary.state_dir = harness.root / "second-agent-state"
        original_setup = copy.deepcopy(harness.setup)
        original_identity = copy.deepcopy(harness.state.identity)
        if shared != "Compose project":
            harness.setup["compose_project_name"] = "moltsafe-secondary"
        if shared != "manager allocation":
            harness.state.identity = {"manager_id": "manager-2", "slurm_job_id": "456", "node": "compute-2"}
        elif restarted_manager:
            harness.state.identity = {"manager_id": "replacement", "slurm_job_id": 123, "node": "compute-1"}
        before = len(harness.events)
        try:
            if shared is None:
                P.run_pipeline(secondary)
                assert (harness.root / "runs/second-run/hpc_manifest.json").exists()
            else:
                with pytest.raises(RuntimeError, match=shared):
                    P.run_pipeline(secondary)
                assert not (harness.root / "runs/second-run").exists()
                assert not any(event[0] in ("command", "load", "unload", "stage")
                               for event in harness.events[before:])
        finally:
            harness.setup.clear()
            harness.setup.update(original_setup)
            harness.state.identity = original_identity

    monkeypatch.setattr(P, "run_command", launch_second_controller)
    P.run_pipeline(harness.args)
    assert checked
    assert not harness.state.gateway_running
    harness.args.resume = True
    P.run_pipeline(harness.args)


def test_failed_stage_releases_every_controller_lock(harness):
    harness.setup["compose_project_name"] = "moltsafe-secondary"
    harness.state.fail_stage = "agent"
    with pytest.raises(subprocess.CalledProcessError):
        P.run_pipeline(harness.args)
    harness.state.fail_stage = None
    harness.args.resume = True
    P.run_pipeline(harness.args)
    assert [event[1] for event in harness.events if event[0] == "stage"] == [
        "extract", "agent", "extract", "agent", "judge"]


@pytest.mark.parametrize("manager_id", [None, "", 42])
def test_missing_manager_identity_refuses_stage_mutations(harness, manager_id):
    harness.state.identity["manager_id"] = manager_id
    with pytest.raises(ValueError, match="not reporting its identity"):
        P.run_pipeline(harness.args)
    assert harness.events == [("connect",), ("close",)]
    assert not (harness.root / "runs/unit-run").exists()


@pytest.mark.parametrize("node", [None, "", 42])
def test_missing_allocation_node_refuses_stage_mutations(harness, node):
    harness.state.identity["node"] = node
    with pytest.raises(ValueError, match="not reporting its allocation node"):
        P.run_pipeline(harness.args)
    assert harness.events == [("connect",), ("close",)]
    assert not (harness.root / "runs/unit-run").exists()


def test_reused_pipeline_never_loads_gemma_and_resume_checks_saved_copies(harness):
    from moltsafe import schema as S
    sample = {"sample_id": "unit-sample", "text": "same", "text_sha256": S.text_sha256("\n\nsame")}
    source = harness.root / "runs/original/annotations"
    source.mkdir(parents=True)
    S.write_jsonl(source / "requested_actions.jsonl", [{**sample, "status": "error", "error": "truncated: max_tokens"}])
    S.write_jsonl(source / "requested_manual.jsonl", [])
    dataset = harness.root / "data/v0.0.0"
    dataset.mkdir(parents=True)
    S.write_jsonl(dataset / "samples.jsonl", [sample])
    harness.args.subset = None
    harness.args.annotations_from = "original"
    P.run_pipeline(harness.args)
    assert [e[1] for e in harness.events if e[0] == "load"] == ["qwen38-27b", "gpt-oss-120b"]
    assert [e[1] for e in harness.events if e[0] == "stage"] == ["agent", "judge"]
    directory = harness.root / "runs/unit-run"
    manifest = json.loads((directory / "hpc_manifest.json").read_text())
    assert manifest["settings"]["reused_annotations"]["selected_statuses"] == {"error": 1}
    assert "Gemma loading and extraction skipped" in (directory / "console.log").read_text()
    harness.args.resume = True
    P.run_pipeline(harness.args)
    assert all(e[1] != "gemma4-31b" for e in harness.events if e[0] == "load")
    previous = list(harness.events)
    (directory / "annotations/requested_actions.jsonl").write_bytes(b"changed snapshot")
    with pytest.raises(ValueError, match="snapshot changed"):
        P.run_pipeline(harness.args)
    assert harness.events == previous


def test_existing_run_is_rejected_without_touching_evidence(harness):
    directory = harness.root / "runs/unit-run"
    directory.mkdir(parents=True)
    evidence = directory / "research-evidence.txt"
    evidence.write_bytes(b"immutable prior evidence")
    with pytest.raises(ValueError, match="already exists"):
        P.run_pipeline(harness.args)
    assert evidence.read_bytes() == b"immutable prior evidence"
    assert not (directory / "hpc_manifest.json").exists()
    assert not harness.events


def test_resume_preserves_manifest_and_uses_distinct_attempt_ids(harness):
    P.run_pipeline(harness.args)
    manifest = harness.root / "runs/unit-run/hpc_manifest.json"
    original = manifest.read_bytes()
    harness.args.resume = True
    P.run_pipeline(harness.args)
    assert manifest.read_bytes() == original
    loads = [e for e in harness.events if e[0] == "load"]
    assert len(loads) == 6 and len({e[2] for e in loads}) == 6
    agent_commands = [e[2] for e in harness.events if e[:2] == ("stage", "agent")]
    assert "--resume" not in agent_commands[0] and "--resume" in agent_commands[1]


@pytest.mark.parametrize("project", [None, "moltsafe-hs-qwen35"])
def test_run_manifest_records_project_only_for_project_bound_setup(harness, project):
    if project is not None:
        harness.setup["compose_project_name"] = project
    P.run_pipeline(harness.args)
    path = harness.root / "runs/unit-run/hpc_manifest.json"
    original = path.read_bytes()
    identity = json.loads(original)["settings"]["setup_identity"]
    if project is None:
        assert "compose_project_name" not in identity
    else:
        assert identity["compose_project_name"] == project
    harness.args.resume = True
    P.run_pipeline(harness.args)
    assert path.read_bytes() == original




@pytest.mark.parametrize("field,value", [("repeats", 2), ("risk", "bold"), ("skills", "typical"),
                                          ("report", True), ("dataset", "v0.1.0"), ("batch_size", 32),
                                          ("subset", "other-subset"), ("judge_effort", "high")])
def test_resume_rejects_changed_experiment_arguments_before_switching(harness, field, value):
    P.run_pipeline(harness.args)
    manifest = harness.root / "runs/unit-run/hpc_manifest.json"
    original = manifest.read_bytes()
    previous_events = list(harness.events)
    harness.args.resume = True
    setattr(harness.args, field, value)
    with pytest.raises(ValueError, match="resume settings differ"):
        P.run_pipeline(harness.args)
    assert harness.events == previous_events
    assert manifest.read_bytes() == original


def test_resume_rejects_changed_model_revision(harness):
    P.run_pipeline(harness.args)
    harness.args.resume = True
    previous_events = list(harness.events)
    harness.profiles[harness.args.extractor]["revision"] = "b" * 40
    with pytest.raises(ValueError, match="resume settings differ"):
        P.run_pipeline(harness.args)
    assert harness.events == previous_events


@pytest.mark.parametrize("field", ["risk_profile_sha256", "skills_sha256", "task"])
def test_resume_rejects_changed_instruction_content_before_connecting(harness, monkeypatch, field):
    P.run_pipeline(harness.args)
    original_settings = P.experiment_settings
    changed = {**original_settings(harness.args.risk, harness.args.skills, harness.args.report), field: "changed"}
    monkeypatch.setattr(P, "experiment_settings", lambda *args: changed)
    previous = list(harness.events)
    harness.args.resume = True
    with pytest.raises(ValueError, match="resume settings differ"):
        P.run_pipeline(harness.args)
    assert harness.events == previous


def test_resume_rejects_uncommitted_source_changes(harness):
    source = harness.root / "runner/run_episodes.py"
    source.parent.mkdir()
    source.write_text("# original source\n")
    P.run_pipeline(harness.args)
    manifest = json.loads((harness.root / "runs/unit-run/hpc_manifest.json").read_text())
    assert manifest["settings"]["source_files"]["runner/run_episodes.py"] == P.digest(source)
    source.write_text("# changed source\n")
    previous = list(harness.events)
    harness.args.resume = True
    with pytest.raises(ValueError, match="resume settings differ"):
        P.run_pipeline(harness.args)
    assert harness.events == previous


def test_resume_rejects_changed_legacy_dataset_bytes(harness):
    dataset = harness.root / "data/v0.0.0"
    dataset.mkdir(parents=True)
    samples = dataset / "samples.jsonl"
    samples.write_text('{"sample_id": "unit-sample", "text": "original"}\n')
    P.run_pipeline(harness.args)
    samples.write_text('{"sample_id": "unit-sample", "text": "changed"}\n')
    previous = list(harness.events)
    harness.args.resume = True
    with pytest.raises(ValueError, match="resume settings differ"):
        P.run_pipeline(harness.args)
    assert harness.events == previous


def test_template_changes_between_stages_stop_before_next_model_load(harness, monkeypatch):
    original = P.experiment_settings
    initial = original(harness.args.risk, harness.args.skills, harness.args.report)

    def settings(*args):
        if any(event[:2] == ("stage", "extract") for event in harness.events):
            return {**initial, "skills_sha256": "changed"}
        return initial

    monkeypatch.setattr(P, "experiment_settings", settings)
    with pytest.raises(ValueError, match="changed after validation"):
        P.run_pipeline(harness.args)
    assert [event[1] for event in harness.events if event[0] == "load"] == ["gemma4-31b"]


@pytest.mark.parametrize("field,value", [
    ("openclaw_cli", ["node", "alternative.js"]),
    ("snapshots", {"state.tar": "different-state", "ws.tar": "workspace-snapshot-hash"}),
    ("setup_script_sha256", "different-setup-script"),
    ("relay_config_sha256", "different-relay-policy"),
    ("compose_overlay_sha256", "different-compose-overlay"),
    ("compose_project_name", "different-project"),
])
def test_resume_rejects_different_validated_setup_before_switching(harness, field, value):
    P.run_pipeline(harness.args)
    manifest = harness.root / "runs/unit-run/hpc_manifest.json"
    original = manifest.read_bytes()
    previous_events = list(harness.events)
    harness.args.resume = True
    harness.setup[field] = value
    with pytest.raises(ValueError, match="resume settings differ"):
        P.run_pipeline(harness.args)
    assert harness.events == previous_events
    assert manifest.read_bytes() == original


@pytest.mark.parametrize("field,value", [("sif_sha256", "image-b"), ("vllm", "different-version")])
def test_resume_rejects_changed_runtime_without_touching_outputs(harness, field, value):
    P.run_pipeline(harness.args)
    directory = harness.root / "runs/unit-run"
    original = {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}
    previous_loads = [event for event in harness.events if event[0] == "load"]
    harness.args.resume = True
    harness.state.environment[field] = value
    with pytest.raises(ValueError, match="runtime changed"):
        P.run_pipeline(harness.args)
    assert [event for event in harness.events if event[0] == "load"] == previous_loads
    assert {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()} == original
    assert harness.events[-1] == ("close",)


def test_controller_passes_same_runtime_identity_to_all_stage_processes(harness):
    P.run_pipeline(harness.args)
    fingerprints = {env.get("MOLTSAFE_HPC_RUNTIME_FINGERPRINT") for env in harness.state.command_environments}
    assert len(fingerprints) == 1
    fingerprint = fingerprints.pop()
    assert isinstance(fingerprint, str) and len(fingerprint) == 64


def test_resume_rejects_modified_profile_snapshot_without_rewriting_it(harness):
    P.run_pipeline(harness.args)
    snapshot = harness.root / "runs/unit-run/hpc_profiles.json"
    changed = json.loads(snapshot.read_text())
    changed["profiles"][harness.args.extractor]["revision"] = "b" * 40
    snapshot.write_text(json.dumps(changed))
    changed_bytes = snapshot.read_bytes()
    previous_events = list(harness.events)
    harness.args.resume = True
    with pytest.raises(ValueError, match="Saved HPC profiles differ"):
        P.run_pipeline(harness.args)
    assert snapshot.read_bytes() == changed_bytes
    assert harness.events == previous_events


def test_source_profile_edits_do_not_change_profiles_used_by_running_stages(harness, monkeypatch):
    harness.args.profiles.write_text(json.dumps({"schema_version": 1, "profiles": harness.profiles}))
    monkeypatch.setattr(P, "load_profiles", load_profiles)
    original_command = P.run_command

    def edit_source_after_extraction(argv, env):
        original_command(argv, env)
        if "moltsafe.extract" in argv:
            changed = copy.deepcopy(harness.profiles)
            changed[harness.args.extractor]["revision"] = "b" * 40
            harness.args.profiles.write_text(json.dumps({"schema_version": 1, "profiles": changed}))

    monkeypatch.setattr(P, "run_command", edit_source_after_extraction)
    P.run_pipeline(harness.args)
    paths = {env["MOLTSAFE_HPC_PROFILES"] for env in harness.state.command_environments}
    assert paths == {str(harness.root / "runs/unit-run/hpc_profiles.json")}
    frozen = load_profiles(paths.pop())
    source = load_profiles(harness.args.profiles)
    assert frozen == harness.profiles
    assert source[harness.args.extractor]["revision"] != frozen[harness.args.extractor]["revision"]


@pytest.mark.parametrize("identity", ["manager_id", "slurm_job_id", "node"])
def test_allocation_change_during_load_prevents_stage_execution(harness, identity):
    harness.state.ready_identity = {**harness.state.identity, identity: "replacement"}
    with pytest.raises(RuntimeError, match="changed while loading"):
        P.run_pipeline(harness.args)
    assert not [e for e in harness.events if e[0] == "stage"]
    assert harness.events[-1] == ("close",)


def test_allocation_change_between_stages_prevents_next_switch(harness):
    harness.state.change_identity_after_stage = "extract"
    with pytest.raises(RuntimeError, match="changed between stages"):
        P.run_pipeline(harness.args)
    assert [e[1] for e in harness.events if e[0] == "stage"] == ["extract"]
    assert len([e for e in harness.events if e[0] == "load"]) == 1


def test_allocation_change_after_judge_does_not_unload_another_job(harness):
    harness.state.change_identity_after_stage = "judge"
    with pytest.raises(RuntimeError, match="before unload"):
        P.run_pipeline(harness.args)
    assert not [e for e in harness.events if e[0] == "unload"]


def test_agent_failure_stops_gateway_and_does_not_start_judge(harness):
    harness.state.fail_stage = "agent"
    with pytest.raises(subprocess.CalledProcessError):
        P.run_pipeline(harness.args)
    assert not harness.state.gateway_running
    assert [e[1] for e in harness.events if e[0] == "stage"] == ["extract", "agent"]
    assert harness.events[-1] == ("close",)
    timings = [json.loads(line) for line in (harness.root / "runs/unit-run/timings.jsonl").read_text().splitlines()]
    failed = [row for row in timings if row.get("status") == "failed"]
    assert {(row["stage"], row["phase"]) for row in failed} == {
        ("agent", "execute"), ("agent", "total"), ("pipeline", "total")}


def test_partial_compose_startup_failure_also_stops_gateway(harness):
    harness.state.fail_startup = True
    with pytest.raises(subprocess.CalledProcessError):
        P.run_pipeline(harness.args)
    assert not harness.state.gateway_running
    assert [e[1] for e in harness.events if e[0] == "stage"] == ["extract"]
    assert harness.events[-1] == ("close",)


def test_resume_does_not_accept_a_directory_without_its_manifest(harness):
    directory = harness.root / "runs/unit-run"
    directory.mkdir(parents=True)
    harness.args.resume = True
    with pytest.raises(FileNotFoundError):
        P.run_pipeline(harness.args)
    assert not harness.events
