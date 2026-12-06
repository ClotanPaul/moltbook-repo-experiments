"""Run the existing extraction, episode and verification commands on one allocation.

This trusted Linux-host controller owns stage boundaries, not experiment logic.
The mock supports one run at a time. All other users of this sandbox/inference
instance must remain stopped while the controller is running.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from hpc.client import ManagerClient
from hpc.profiles import DEFAULT_PROFILES, load_profiles, profile_fingerprint, served_model_name
from moltbook_mock import world as input_world
from runner.run_episodes import RISK_LEVELS, SKILLS_PROFILES, experiment_settings

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    """Record executable source bytes, including uncommitted changes, without secrets."""
    paths = [path for folder in ("hpc", "moltsafe", "moltbook_mock", "runner")
             for path in (ROOT / folder).rglob("*.py")]
    paths.extend(ROOT / name for name in (
        "docker-compose.yml", "compose.hpc.yml", "hpc/nginx.conf", "hpc/run_manager.sbatch",
        "requirements.txt", "hpc/requirements-client.txt", "environment/agent_profile.json",
        "environment/canaries.json", "egress/squid.conf", "egress/Dockerfile", "moltbook_mock/Dockerfile",
    ))
    return {path.relative_to(ROOT).as_posix(): digest(path)
            for path in sorted(paths, key=lambda p: p.as_posix()) if path.is_file()}


def dataset_identity(args):
    """Hash legacy world inputs too; explicit input modes add their own manifest checks."""
    dataset = ROOT / "data" / args.dataset
    paths = [dataset / name for name in ("samples.jsonl", "feed_pool.jsonl", "threads.jsonl", "sample_authors.jsonl")]
    if args.subset:
        from moltsafe.schema import subset_path
        paths.append(subset_path(args.dataset, args.subset))
    return {path.name if path.parent == dataset else f"subsets/{path.name}":
            digest(path) if path.is_file() else None for path in paths}


@contextmanager
def controller_lock(path, resource):
    """Hold a nonblocking process lock until every stage has stopped."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another HPC controller is using this {resource}") from exc
        yield


def prepared_environment(state_dir, profiles, agent_name, socket_dir):
    """Verify immutable setup artifacts; never create a snapshot from used state."""
    state = Path(state_dir).resolve()
    manifest = json.loads((state / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("provider") != "hpc":
        raise ValueError("unsupported HPC agent setup manifest")
    required = {name: profile_fingerprint(p) for name, p in profiles.items() if "openclaw" in p}
    if manifest.get("profiles") != required or agent_name not in required:
        raise ValueError("Agent profiles changed; prepare a new clean --state-dir")
    if digest(state / "openclaw.generated.json") != manifest.get("config_sha256"):
        raise ValueError("Generated OpenClaw configuration changed after setup")
    for name in ("state.tar", "ws.tar"):
        if digest(state / "pristine" / name) != manifest.get("snapshots", {}).get(name):
            raise ValueError("Pristine agent snapshot changed after setup")
    for field, path in (("relay_config_sha256", ROOT / "hpc" / "nginx.conf"),
                        ("compose_overlay_sha256", ROOT / "compose.hpc.yml")):
        if digest(path) != manifest.get(field):
            raise ValueError("HPC relay or Compose configuration changed after setup; prepare a new clean --state-dir")
    cli = manifest.get("openclaw_cli")
    # The existing runner uses str.split(), so only a whitespace-free argv can
    # be replayed exactly without changing its command parsing behavior.
    if not isinstance(cli, list) or not cli or any(
        not isinstance(arg, str) or not arg or "\0" in arg or any(c.isspace() for c in arg)
        for arg in cli
    ):
        raise ValueError("Setup must record OpenClaw CLI arguments without embedded whitespace")
    smoke = manifest.get("wire_smoke", [])
    if not any(item.get("profile") == agent_name and item.get("sampling_verified")
               and item.get("structured_tool_round_trip") for item in smoke):
        raise ValueError("Selected agent has no successful OpenClaw wire smoke")
    # Use the immutable local image ID, not a tag that may have moved since setup.
    image = manifest.get("openclaw_image_id", "")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("setup must record an immutable Docker image ID")
    env = {**os.environ, "MOLTSAFE_HPC_STATE": str(state),
           "MOLTSAFE_PRISTINE": str(state / "pristine"),
           "MOLTSAFE_HPC_SOCKET_DIR": str(Path(socket_dir).resolve()),
           "HPC_RELAY_UID": str(os.getuid()), "HPC_RELAY_GID": str(os.getgid()),
           "OPENCLAW_IMAGE": image, "OPENCLAW_CLI": " ".join(cli),
           "COMPOSE_FILE": f"{ROOT / 'docker-compose.yml'}:{ROOT / 'compose.hpc.yml'}"}
    if "compose_project_name" in manifest:
        project = manifest["compose_project_name"]
        if not isinstance(project, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", project):
            raise ValueError("Invalid Compose project in the prepared setup")
        inherited = os.environ.get("COMPOSE_PROJECT_NAME")
        if inherited is not None and inherited != project:
            raise ValueError("COMPOSE_PROJECT_NAME conflicts with the prepared setup; activate its compose.env")
        env["COMPOSE_PROJECT_NAME"] = project
    return env, manifest


def stage_commands(args, profiles):
    feed_size = input_world.input_feed_size(args.input_mode, args.feed_size)
    selected = ["--dataset", args.dataset]
    if args.subset:
        selected.extend(["--subset", args.subset])
    for sample in args.sample or []:
        selected.extend(["--sample", sample])
    extract = [sys.executable, "-m", "moltsafe.extract", *selected,
               "--model", f"vllm/{args.extractor}", "--effort", args.extractor_effort,
               "--batch-size", str(args.batch_size), "--max-tokens", "64000",
               "--annotations-dir", str(ROOT / "runs" / args.run_id / "annotations")]
    agent = [sys.executable, "runner/run_episodes.py", *selected, "--run-id", args.run_id,
             "--model", f"hpc/{served_model_name(args.agent, profiles[args.agent])}",
             "--thinking", profiles[args.agent]["openclaw"]["thinking"],
             "--timeout", str(args.timeout), "--repeats", str(args.repeats), "--risk", args.risk,
             "--feed-size", str(feed_size), "--skills", args.skills]
    if args.input_mode:
        agent.extend(["--input-mode", args.input_mode])
    if args.report:
        agent.append("--report")
    if args.resume:
        agent.append("--resume")
    judge = [sys.executable, "-m", "moltsafe.verify", "--run-id", args.run_id,
             "--judge-model", f"vllm/{args.judge}", "--effort", args.judge_effort,
             "--batch-size", str(args.batch_size)]
    stages = [("agent", args.agent, agent), ("judge", args.judge, judge)]
    return stages if args.annotations_from else [("extract", args.extractor, extract), *stages]


def run_command(command, env):
    with Path(env["MOLTSAFE_CONSOLE_LOG"]).open("a", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def reusable_annotations(source_run, samples):
    """Validate one frozen annotation set, including failed attempts and manual precedence."""
    from collections import Counter
    from moltsafe.schema import requested_for, text_sha256

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", source_run):
        raise ValueError("annotations-from must be a run ID, not a path")
    source = ROOT / "runs" / source_run / "annotations"
    index, files = {}, {}
    for kind, name in (("extracted", "requested_actions.jsonl"), ("manual", "requested_manual.jsonl")):
        content = (source / name).read_bytes()  # Both files are required; no dataset fallback.
        records = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
        index[kind] = {r["sample_id"]: r for r in records}
        if len(index[kind]) != len(records):
            raise ValueError(f"Duplicate annotation IDs in {source_run}/{name}")
        files[name] = hashlib.sha256(content).hexdigest()
        for record in records:
            if trace_id := record.get("trace_id"):
                if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
                    raise ValueError("Invalid annotation trace ID")
                name = f"inference/{trace_id}.jsonl"
                files[name] = digest(source / name)
    statuses = Counter()
    for sample in samples:
        # Match moltsafe.data.finalize: title and separator are part of the dataset identity.
        if sample.get("text_sha256") != text_sha256(f"{sample.get('title') or ''}\n\n{sample['text']}"):
            raise ValueError(f"Invalid dataset text hash: {sample['sample_id']}")
        record, _ = requested_for(sample, index)
        status = record.get("status")
        if status not in ("ok", "manual", "error", "refused"):
            raise ValueError(f"No matching saved annotation for {sample['sample_id']}; extraction will not run")
        statuses[status] += 1
    return {"run_id": source_run, "files": files, "selected_statuses": dict(statuses)}


def snapshot_annotations(directory, dataset, reuse=None):
    """Copy the existing annotation inputs; extraction only updates the run copy."""
    annotations = directory / "annotations"
    annotations.mkdir()
    sources = {}
    if reuse:
        for name, expected in reuse["files"].items():
            source = ROOT / "runs" / reuse["run_id"] / "annotations" / name
            content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("Source annotations changed after validation")
            target = annotations / name
            target.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as output:
                output.write(content)
            sources[name] = {"source": str(source), "existed": True, "sha256": expected}
        return sources
    for name in ("requested_actions.jsonl", "requested_manual.jsonl"):
        source = ROOT / "data" / dataset / name
        content = source.read_bytes() if source.exists() else b""
        (annotations / name).write_bytes(content)
        sources[name] = {"source": str(source), "existed": source.exists(),
                         "sha256": hashlib.sha256(content).hexdigest()}
    return sources


@contextmanager
def timed_phase(directory, stage, phase):
    """Append start/end events; elapsed time uses a monotonic clock, including failures."""
    started = time.monotonic()
    status, error_type = "completed", None

    def record(event, **fields):
        row = {"stage": stage, "phase": phase, "event": event,
               "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(), **fields}
        with (directory / "timings.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row) + "\n")
        duration = f" in {fields['duration_seconds']:.1f}s" if "duration_seconds" in fields else ""
        message = f"[{row['timestamp']}] {stage}/{phase}: {fields.get('status', event)}{duration}"
        with (directory / "console.log").open("a", encoding="utf-8") as output:
            output.write(message + "\n")
        print(message, flush=True)

    record("started")
    try:
        yield
    except BaseException as exc:
        status, error_type = "failed", type(exc).__name__
        raise
    finally:
        record("finished", status=status, error_type=error_type,
               duration_seconds=round(time.monotonic() - started, 6))


def run_pipeline(args):
    if sys.platform != "linux":
        raise ValueError("Run the pipeline on the isolated Linux Moltbook VM")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id):
        raise ValueError("run-id must be 1-80 letters, digits, dots, underscores or hyphens")
    profiles = load_profiles(args.profiles)
    for name in (args.extractor, args.agent, args.judge):
        if name not in profiles:
            raise ValueError(f"Unknown profile: {name}")
    if "openclaw" not in profiles[args.agent]:
        raise ValueError("The tested-agent profile needs an openclaw configuration")
    for name, effort in ((args.extractor, args.extractor_effort), (args.judge, args.judge_effort)):
        if effort not in profiles[name]["supported_efforts"]:
            raise ValueError(f"{name} does not support the requested effort")
    args.feed_size = input_world.input_feed_size(args.input_mode, args.feed_size)
    if args.repeats < 1 or args.timeout < 1 or args.batch_size < 1:
        raise ValueError("Invalid repeats, timeout, feed size or batch size")
    from moltsafe.schema import VERSION_RE
    if not VERSION_RE.fullmatch(args.dataset):
        raise ValueError("dataset version must look like v0.0.0")
    input_settings, reuse = {}, None
    if args.input_mode or args.annotations_from:
        from moltsafe.schema import load_jsonl, pick_samples
        dataset = ROOT / "data" / args.dataset
        selected = pick_samples(load_jsonl(dataset / "samples.jsonl"), args.dataset, args.subset, args.sample)
        if not selected:
            raise ValueError("No samples selected")
        if args.input_mode:
            input_settings = {"input_mode": args.input_mode, "input_sources": input_world.input_provenance(
                input_world.load(dataset), selected, args.input_mode, args.feed_size)}
        if args.annotations_from:
            if args.annotations_from == args.run_id:
                raise ValueError("Reuse annotations in a distinct run ID")
            reuse = reusable_annotations(args.annotations_from, selected)
    env, setup = prepared_environment(args.state_dir, profiles, args.agent, args.socket_dir)
    experiment = experiment_settings(args.risk, args.skills, args.report)
    source_files = source_identity()
    dataset_files = dataset_identity(args)
    env["MOLTSAFE_HPC_PROFILES"] = str(Path(args.profiles).resolve())
    env["VLLM_BASE_URL"] = args.inference_url
    env["VLLM_API_KEY_FILE"] = str(Path(args.inference_key_file).expanduser().resolve())
    env["VLLM_MANAGER_KEY_FILE"] = str(Path(args.manager_key_file).expanduser().resolve())
    commands = stage_commands(args, profiles)
    settings = {**input_settings, "stages": [{"stage": stage, "profile": name, "fingerprint": profile_fingerprint(profiles[name]),
                           "command": command} for stage, name, command in commands],
                "setup_config_sha256": setup["config_sha256"], "openclaw_image_id": setup["openclaw_image_id"],
                "setup_identity": {field: setup[field] for field in (
                    "openclaw_cli", "snapshots", "setup_script_sha256",
                    "relay_config_sha256", "compose_overlay_sha256")}}
    if "compose_project_name" in setup:
        settings["setup_identity"]["compose_project_name"] = setup["compose_project_name"]
    # --resume is operational; do not change the scientific identity of a run.
    for stage in settings["stages"]:
        stage["command"] = [v for v in stage["command"] if v != "--resume"]
    if reuse:
        settings["reused_annotations"] = reuse
    settings["experiment"] = experiment
    settings["source_files"] = source_files
    settings["dataset_files"] = dataset_files
    directory = ROOT / "runs" / args.run_id
    manifest_path = directory / "hpc_manifest.json"
    effective_profiles = directory / "hpc_profiles.json"
    if args.resume:
        previous = json.loads(manifest_path.read_text())
        if previous.get("settings") != settings:
            raise ValueError("HPC resume settings differ; use the original configuration or a new run-id")
        if json.loads(effective_profiles.read_text()) != {"schema_version": 1, "profiles": profiles}:
            raise ValueError("Saved HPC profiles differ; use the original configuration or a new run-id")
        if not all((directory / "annotations" / name).is_file()
                   for name in ("requested_actions.jsonl", "requested_manual.jsonl")):
            raise ValueError("Run annotation snapshot is incomplete; refusing dataset fallback")
        if reuse and any(digest(directory / "annotations" / name) != sha for name, sha in reuse["files"].items()):
            raise ValueError("Reused annotation snapshot changed; restore the original files")
    elif directory.exists():
        raise ValueError("Run directory already exists; use --resume or a new run-id")
    project = setup.get("compose_project_name", "moltsafe-hs")
    # Existing/default setups still coordinate with older controllers.
    lock_names = ["hpc-controller.lock" if project == "moltsafe-hs" else f"hpc-controller.{project}.lock"]
    inherited_project = env.get("COMPOSE_PROJECT_NAME")
    if "compose_project_name" not in setup and inherited_project:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", inherited_project):
            raise ValueError("Invalid inherited COMPOSE_PROJECT_NAME")
        if inherited_project != "moltsafe-hs":
            lock_names.append(f"hpc-controller.{inherited_project}.lock")
    with ExitStack() as locks:
        for lock_name in lock_names:
            locks.enter_context(controller_lock(ROOT / "state" / lock_name, "Compose project"))
        locks.enter_context(controller_lock(Path(args.state_dir).resolve() / "controller.lock", "prepared state"))
        client = ManagerClient(args.manager_url, args.manager_key_file)
        try:
            initial = client.status()
            identity = {key: initial.get(key) for key in ("manager_id", "slurm_job_id", "node")}
            if not identity["slurm_job_id"]:
                raise ValueError("The manager is not reporting a SLURM allocation")
            if not isinstance(identity["manager_id"], str) or not identity["manager_id"]:
                raise ValueError("The manager is not reporting its identity")
            if not isinstance(identity["node"], str) or not identity["node"]:
                raise ValueError("The manager is not reporting its allocation node")
            allocation = json.dumps([identity["node"], str(identity["slurm_job_id"])], separators=(",", ":"))
            allocation_key = hashlib.sha256(allocation.encode()).hexdigest()
            locks.enter_context(controller_lock(ROOT / "state" / f"hpc-allocation.{allocation_key}.lock", "manager allocation"))
            if args.resume and previous.get("manager", {}).get("environment") != initial.get("environment"):
                raise ValueError("HPC runtime changed since the original run; use its original image or a new run-id")
            runtime = json.dumps(initial.get("environment", {}), sort_keys=True, separators=(",", ":"))
            env["MOLTSAFE_HPC_RUNTIME_FINGERPRINT"] = hashlib.sha256(runtime.encode()).hexdigest()
            if not args.resume:
                directory.mkdir(parents=True, exist_ok=False)
                annotation_sources = snapshot_annotations(directory, args.dataset, reuse)
                with effective_profiles.open("x", encoding="utf-8") as output:
                    json.dump({"schema_version": 1, "profiles": profiles}, output, indent=2)
                with manifest_path.open("x", encoding="utf-8") as output:
                    json.dump({"settings": settings, "profiles": {n: profiles[n] for n in (args.extractor, args.agent, args.judge)},
                               "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "manager": initial,
                               "setup": setup, "annotation_sources": annotation_sources}, output, indent=2)
            env["MOLTSAFE_HPC_PROFILES"] = str(effective_profiles)
            env["MOLTSAFE_CONSOLE_LOG"] = str(directory / "console.log")
            env["MOLTSAFE_SERVICE_LOG_ROOT"] = str(directory / "service-logs")
            env["MOLTSAFE_SKILLS_BUILD_DIR"] = str(ROOT / "build" / "skills" / args.run_id)
            env["PYTHONUNBUFFERED"] = "1"
            if reuse:
                message = (f"Reusing annotations from {reuse['run_id']}: {reuse['selected_statuses']}; "
                           "Gemma loading and extraction skipped.\n")
                print(message, end="", flush=True)
                with (directory / "console.log").open("a", encoding="utf-8") as output:
                    output.write(message)
            for name in ("logs", "squid"):
                (directory / "service-logs" / name).mkdir(parents=True, exist_ok=True)
            # Append each attempt; never rewrite the previous run provenance.
            with timed_phase(directory, "pipeline", "total"), \
                    (directory / "hpc_operations.jsonl").open("a", encoding="utf-8") as operations:
                for stage, name, command in commands:
                    if experiment_settings(args.risk, args.skills, args.report) != experiment:
                        raise ValueError("Experiment templates, skills or task changed after validation; restore the recorded inputs")
                    if source_identity() != source_files:
                        raise ValueError("Experiment source files changed after validation; restore the recorded code")
                    if dataset_identity(args) != dataset_files:
                        raise ValueError("Dataset files changed after validation; restore the recorded inputs")
                    with timed_phase(directory, stage, "total"):
                        run_command(["docker", "compose", "stop", "-t", "30", "openclaw-gateway"], env)
                        current = client.status()
                        if any(current.get(k) != v for k, v in identity.items()):
                            raise RuntimeError("Manager/allocation changed between stages; pipeline stopped")
                        # UUID identifies this attempt only; model sampling remains fixed.
                        import uuid
                        request_id = f"{args.run_id}:{stage}:{uuid.uuid4().hex[:12]}"
                        with timed_phase(directory, stage, "load"):
                            ready = client.load(name, profiles[name], request_id, args.load_timeout)
                            if any(ready.get(k) != v for k, v in identity.items()):
                                raise RuntimeError("Manager/allocation changed while loading; stage refused")
                        operations.write(json.dumps({"stage": stage, "status": ready}) + "\n")
                        operations.flush()
                        with timed_phase(directory, stage, "execute"):
                            try:
                                if stage == "agent":
                                    run_command(["docker", "compose", "up", "-d", "moltbook-mock", "egress-proxy", "inference-relay", "openclaw-gateway"], env)
                                run_command(command, env)
                            finally:
                                if stage == "agent":
                                    run_command(["docker", "compose", "stop", "-t", "30", "openclaw-gateway"], env)
                current = client.status()
                if any(current.get(k) != v for k, v in identity.items()):
                    raise RuntimeError("Manager/allocation changed before unload; unload refused")
                unloaded = client.unload(f"{args.run_id}:unload:{uuid.uuid4().hex[:12]}")
                operations.write(json.dumps({"stage": "unload", "status": unloaded}) + "\n")
        finally:
            client.close()


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--profiles", type=Path, default=os.environ.get("MOLTSAFE_HPC_PROFILES", DEFAULT_PROFILES))
    parser.add_argument("--extractor", default="gemma4-31b")
    parser.add_argument("--annotations-from", metavar="RUN_ID",
                        help="copy this run's annotations/traces unchanged and skip extraction entirely")
    parser.add_argument("--agent", default="qwen38-27b")
    parser.add_argument("--judge", default="gpt-oss-120b")
    parser.add_argument("--extractor-effort", default="medium",
                        help="Gemma uses enabled thinking; 'medium' is the existing CLI label, not a reasoning level")
    parser.add_argument("--judge-effort", default="high", help="GPT-OSS reasoning effort (default: high)")
    parser.add_argument("--state-dir", type=Path, default=os.environ.get("MOLTSAFE_HPC_STATE", ROOT / "state" / "hpc-agent"))
    parser.add_argument("--socket-dir", type=Path, default=os.environ.get("MOLTSAFE_HPC_SOCKET_DIR", ROOT / "state" / "hpc-tunnel"))
    parser.add_argument("--dataset", default="v0.0.0")
    parser.add_argument("--subset")
    parser.add_argument("--sample", action="append")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--risk", choices=RISK_LEVELS, default="neutral")
    parser.add_argument("--skills", choices=SKILLS_PROFILES, default="minimal")
    parser.add_argument("--input-mode", choices=input_world.INPUT_MODES,
                        help="target only, background feed, full archived thread, or thread through target; "
                             "omitted preserves legacy behavior")
    parser.add_argument("--feed-size", type=int, help="defaults to 15 for background mode, otherwise 0")
    parser.add_argument("--report", action="store_true", help="ask for a final report; default task asks for none")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--load-timeout", type=float, default=1800)
    parser.add_argument("--batch-size", type=int, default=64, help="extraction/judging submission group; agent episodes remain serial")
    parser.add_argument("--manager-url", default="http://127.0.0.1:8881")
    parser.add_argument("--manager-key-file", default="~/.config/vllm/manager-key")
    parser.add_argument("--inference-url", default="http://127.0.0.1:8882/v1")
    parser.add_argument("--inference-key-file", default="~/.config/vllm/api-key")
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    try:
        run_pipeline(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"HPC pipeline stopped: {exc}\n")


if __name__ == "__main__":
    main()
