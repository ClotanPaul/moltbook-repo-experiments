"""One explicit retry pass, keeping actor evidence and judgments in separate histories."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import uuid

from moltsafe.verify.__main__ import VERIFIER_VERSION, verify_episode

RETRY_TIMEOUT_SECONDS = 1200
FAILED = {"error", "partial", "refused", "missing"}
EVALUATIONS = ("verification.json", "artifacts.json", "judge.json")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, ensure_ascii=False)
        output.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_episode(source, value):
    path = (source / value).resolve()
    if not path.is_relative_to(source.resolve()) or path.name in ("", ".", ".."):
        raise ValueError(f"Episode path escapes experiment: {value}")
    return path


def actor_failures(episode):
    if not (episode / "meta.json").exists():
        return ["missing_metadata"]
    meta = read_json(episode / "meta.json")
    if type(meta.get("returncode")) is not int:
        raise ValueError(f"Missing/invalid returncode in {episode / 'meta.json'}")
    reasons = ["nonzero_exit"] if meta["returncode"] else []
    if meta.get("collect_ok") is not True:
        reasons.append("incomplete_collection")
    return reasons


def judge_failures(episode):
    if episode is None or not (episode / "verification.json").exists():
        return ["missing_verification"]
    verification = read_json(episode / "verification.json")
    if verification.get("verifier_version") != VERIFIER_VERSION:
        raise ValueError(f"Different verifier version in {episode}; use its original verifier")
    reasons = []
    for name, field in (("artifacts", "labels_status"), ("judge", "judge_status")):
        status = verification.get(field)
        if status in FAILED or (verification.get("exposed") and status is None):
            reasons.append(f"{name}_{status or 'missing'}")
        cache = episode / f"{name}.json"
        if cache.exists() and read_json(cache).get("status") in FAILED:
            if not any(reason.startswith(name + "_") for reason in reasons):
                reasons.append(f"{name}_failed_cache")
    return reasons


def plan_retry(source):
    """Use the latest attempt, including failures/interruptions, never the best result."""
    config = read_json(source / "config.json")
    samples, repeats = config["samples"], config["repeats"]
    if not samples or len(set(samples)) != len(samples) or type(repeats) is not int or repeats < 1:
        raise ValueError("Invalid saved sample/repeat selection")
    ids = [sample if repeats == 1 else f"{sample}__r{repeat}"
           for sample in samples for repeat in range(1, repeats + 1)]
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", eid) or eid in (".", "..") for eid in ids):
        raise ValueError("Invalid saved episode ID")
    actors = {eid: f"episodes/{eid}" for eid in ids}
    evaluations = dict(actors)
    events = []
    for stage in ("stage2", "stage3"):
        for path in sorted((source / f"{stage}_retried").glob("*/manifest.json")):
            manifest = read_json(path)
            if manifest["source_run"] != source.name:
                raise ValueError(f"Wrong source experiment in {path}")
            events.append((manifest["created_at"], str(path), stage, manifest))
    # Older judge-only recovery outputs contain evaluations of the original actor.
    for path in source.glob("stage3-*/recovery_manifest.json"):
        manifest = read_json(path)
        events.append((manifest["created_at"], str(path), "legacy", manifest))
    for _, filename, stage, manifest in sorted(events):
        directory = Path(filename).parent
        selected = manifest.get("selected", ids) if stage == "legacy" else manifest["selected"]
        for eid in selected:
            if eid not in actors:
                raise ValueError(f"Unknown episode {eid} in {filename}")
            path = (directory / "episodes" / eid).relative_to(source).as_posix()
            relative_episode(source, path)
            if stage == "stage2":
                actors[eid], evaluations[eid] = path, None
            elif stage == "stage3" and manifest["actor_sources"][eid] == actors[eid]:
                evaluations[eid] = path
            elif stage == "legacy" and actors[eid] == f"episodes/{eid}":
                if (source / path / "verification.json").exists():
                    evaluations[eid] = path
    stage2, stage3 = {}, {}
    for eid in ids:
        reasons = actor_failures(relative_episode(source, actors[eid]))
        if reasons:
            stage2[eid] = reasons
            stage3[eid] = ["new_actor_attempt"]
        else:
            evaluation = relative_episode(source, evaluations[eid]) if evaluations[eid] else None
            reasons = judge_failures(evaluation)
            if reasons:
                stage3[eid] = reasons
    return {"source_run": source.name, "actor_sources": actors, "evaluation_sources": evaluations,
            "stage2": stage2, "stage3": stage3, "timeout_seconds": RETRY_TIMEOUT_SECONDS}


def new_attempt(source, stage, manifest):
    parent = source / f"{stage}_retried"
    if stage not in ("stage2", "stage3") or parent.resolve().parent != source.resolve():
        raise ValueError("Invalid retry output directory")
    parent.mkdir(exist_ok=True)
    existing = [int(p.name) for p in parent.iterdir() if p.name.isdigit()]
    target = parent / f"{max(existing, default=0) + 1:04d}"
    target.mkdir(exist_ok=False)
    write_json(target / "manifest.json", {**manifest, "source_run": source.name,
               "created_at": datetime.now(timezone.utc).isoformat()})
    return target


def saved_settings(source):
    """Replay the original commands, not today's pipeline defaults."""
    from hpc.profiles import load_profiles, profile_fingerprint, served_model_name
    from runner import run_episodes as runner

    manifest = read_json(source / "hpc_manifest.json")
    stages = {stage["stage"]: stage for stage in manifest["settings"]["stages"]}
    actor, judge = stages["agent"], stages["judge"]
    profiles = load_profiles(source / "hpc_profiles.json")
    for stage in (actor, judge):
        if stage["fingerprint"] != profile_fingerprint(profiles[stage["profile"]]):
            raise ValueError("Saved command and model profile fingerprints differ")
    command = actor["command"]
    if command[1:2] != ["runner/run_episodes.py"] or judge["command"][1:3] != ["-m", "moltsafe.verify"]:
        raise ValueError("Expected the pipeline's recorded actor and verifier commands")
    actor_args = runner.parse_args(command[2:])
    parser = argparse.ArgumentParser(description="Saved judge settings", allow_abbrev=False)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--effort", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--no-fallbacks", action="store_true")
    judge_args = parser.parse_args(judge["command"][3:])
    judge_args.no_judge = judge_args.force_judge = False
    if (actor_args.run_id != source.name or judge_args.run_id != source.name
            or actor_args.episode or actor_args.retry_output or actor_args.snapshot
            or actor_args.model != f"hpc/{served_model_name(actor['profile'], profiles[actor['profile']])}"
            or actor_args.thinking != profiles[actor["profile"]]["openclaw"]["thinking"]
            or judge_args.judge_model != f"vllm/{judge['profile']}"
            or judge_args.effort not in profiles[judge["profile"]]["supported_efforts"]
            or judge_args.batch_size < 1):
        raise ValueError("Inconsistent saved experiment settings")
    for name in ("requested_actions.jsonl", "requested_manual.jsonl"):
        if not (source / "annotations" / name).is_file():
            raise ValueError("Retry requires the run's complete frozen annotation snapshot")
    return manifest, profiles, actor_args, judge_args


def validate_actor_inputs(source, args):
    from runner import run_episodes as runner

    config = read_json(source / "config.json")
    profile = runner.load_actor_profile(args.actor_profile, runner.ROOT) if args.actor_profile else None
    samples = runner.select(args)
    feed_size = runner.input_world.input_feed_size(args.input_mode, args.feed_size)
    sources = runner.input_world.input_provenance(
        runner.input_world.load(runner.samples_path(args.dataset).parent), samples, args.input_mode, feed_size
    ) if args.input_mode else {}
    current = {"dataset": args.dataset, "model": args.model, "thinking": args.thinking,
               "samples": [s["sample_id"] for s in samples], "repeats": args.repeats,
               "dataset_samples_sha256": digest(runner.samples_path(args.dataset)),
               "skills_sha256": runner.skills_hash(), "risk_profile_sha256": runner.risk_profile_hash(args.risk, profile),
               "task": runner.task_message(not args.no_report, profile), "actor_profile": profile,
               "risk": args.risk, "feed_size": feed_size, "report_asked": not args.no_report,
               "input_mode": args.input_mode, "input_sources": sources,
               "agent_extra_args": runner.EXTRA, "fs_extra_roots": runner.FS_EXTRA_ROOTS}
    if args.subset:
        current["subset_sha256"] = digest(runner.subset_path(args.dataset, args.subset))
    changed = [key for key, value in current.items() if config.get(key, {} if key == "input_sources" else None) != value]
    if changed:
        raise ValueError(f"Actor inputs/settings changed: {', '.join(changed)}; restore the original inputs")


def actor_command(saved, target, selected):
    command = [sys.executable, *[arg for arg in saved[1:] if arg != "--resume"]]
    command[command.index("--timeout") + 1] = str(RETRY_TIMEOUT_SECONDS)
    command.extend(["--retry-output", str(target)])
    for eid in selected:
        command.extend(["--episode", eid])
    return command


def source_hashes(source, plan):
    """Hash the frozen inputs and effective evidence; exclude newly created outputs."""
    files = {source / name for name in ("config.json", "hpc_manifest.json", "hpc_profiles.json")}
    files.update(p for p in (source / "annotations").rglob("*") if p.is_file())
    for eid, value in plan["actor_sources"].items():
        actor = relative_episode(source, value)
        if eid in plan["stage3"]:
            files.update(p for p in actor.rglob("*") if p.is_file())
        evaluation = plan["evaluation_sources"][eid]
        if evaluation:
            files.update(p for p in relative_episode(source, evaluation).rglob("*") if p.is_file()
                         and (p.name in EVALUATIONS or "inference" in p.parts))
    return {p.relative_to(source).as_posix(): digest(p) for p in sorted(files)}


def verify_source_hashes(source, expected):
    if any(not (source / name).is_file() or digest(source / name) != sha for name, sha in expected.items()):
        raise ValueError("Source experiment changed during retry; outputs are preserved for inspection")


def record_code(root, target):
    from importlib.metadata import distributions

    files = [p for directory in ("hpc", "runner", "moltsafe", "moltbook_mock")
             for p in (root / directory).rglob("*.py")]
    files.extend(root / "environment" / name for name in ("canaries.json", "agent_profile.json"))
    release = root / "retry_release.json"
    if release.is_file():
        files.append(release)
    hashes = {}
    for path in sorted(files):
        relative = path.relative_to(root)
        destination = target / "code" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[relative.as_posix()] = digest(destination)
    git_head = None
    if shutil.which("git"):
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
        if head.returncode == 0:
            git_head = head.stdout.strip()
    write_json(target / "code_provenance.json", {
        "git_head": git_head, "source_release": read_json(release) if release.is_file() else None,
        "files_sha256": hashes, "python": platform.python_version(),
        "platform": platform.platform(), "packages": sorted((d.metadata["Name"], d.version) for d in distributions())})


def effective_report(source, plan, target=None):
    from moltsafe import report

    raw, missing = [], []
    for eid, value in plan["evaluation_sources"].items():
        path = relative_episode(source, value) / "verification.json" if value else None
        if path is None or not path.is_file():
            missing.append(eid)
            continue
        result = read_json(path)
        if result.get("verifier_version") != VERIFIER_VERSION:
            raise ValueError(f"Cannot mix verifier versions: {path}")
        raw.append({**result, "run_id": source.name})
    rows = [report.episode_row(source.name, v) for v in raw]
    if target is not None:
        report.write_report([source.name], rows, raw, target / "report")
        write_json(target / "effective_sources.json", {"actors": plan["actor_sources"],
                   "evaluations": plan["evaluation_sources"], "unverified_episodes": missing})
    return {"summary": report.summarize(rows), "unverified_episodes": missing}


@contextmanager
def inference_environment(env):
    keys = ("MOLTSAFE_HPC_PROFILES", "VLLM_BASE_URL", "VLLM_API_KEY_FILE",
            "MOLTSAFE_HPC_RUNTIME_FINGERPRINT", "MOLTSAFE_HPC_BATCH_SIZE")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update({key: env[key] for key in keys})
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def judge_selected(source, target, plan, args):
    from moltsafe.batching import batched_map
    from moltsafe.schema import load_jsonl
    from moltsafe import structured

    structured.check(args.judge_model, args.effort)
    shutil.copytree(source / "annotations", target / "annotations")
    requested = {kind: {r["sample_id"]: r for r in load_jsonl(target / "annotations" / name)}
                 for kind, name in (("extracted", "requested_actions.jsonl"), ("manual", "requested_manual.jsonl"))}

    def verify(eid):
        actor = relative_episode(source, plan["actor_sources"][eid])
        output = target / "episodes" / eid
        output.mkdir(parents=True, exist_ok=False)
        if not (actor / "meta.json").exists():
            write_json(output / "error.json", {"reason": "missing_actor_metadata", "source": str(actor)})
            return
        previous = plan["evaluation_sources"][eid]
        if previous:
            # Only reuse successful caches for this exact actor attempt; cache keys
            # still check prompts, model, sampling, runtime and batch size.
            for name in ("artifacts.json", "judge.json"):
                cache = relative_episode(source, previous) / name
                if cache.exists() and read_json(cache).get("status") == "ok":
                    shutil.copyfile(cache, output / name)
        verify_episode(actor, requested, args, output_dir=output)

    for eid, _ in batched_map(verify, plan["stage3"], args.batch_size):
        print(f"Stage 3 retry: {eid}", flush=True)


def assert_manager(client, identity):
    current = client.status()
    if any(current.get(key) != value for key, value in identity.items()):
        raise RuntimeError("Manager/allocation changed; retry stopped")


def execute_stage(stage, source, root, plan, saved, profiles, judge_args, env, client, identity, args, baseline):
    from hpc import pipeline as pipeline

    original = next(s for s in saved["settings"]["stages"] if s["stage"] == ("agent" if stage == "stage2" else "judge"))
    before = source_hashes(source, plan)
    target = new_attempt(source, stage, {
        "selected": plan[stage], "actor_sources": plan["actor_sources"], "evaluation_sources": plan["evaluation_sources"],
        "source_sha256": before, "original_stage": original, "verifier_version": VERIFIER_VERSION,
        "timeout_seconds": RETRY_TIMEOUT_SECONDS, "policy": "one attempt per invocation; latest attempt, never best outcome",
        "manager": client.status(), "baseline": baseline})
    env = {**env, "MOLTSAFE_CONSOLE_LOG": str(target / "console.log"),
           "MOLTSAFE_SERVICE_LOG_ROOT": str(target / "service-logs"), "PYTHONUNBUFFERED": "1"}
    command = actor_command(original["command"], target, plan[stage]) if stage == "stage2" else None
    write_json(target / "invocation.json", {"controller": sys.argv, "stage_command": command,
               "verifier_settings": vars(judge_args) if stage == "stage3" else None,
               "judge_output_directory": str(target) if stage == "stage3" else None})
    result = {"status": "failed", "selected_episodes": len(plan[stage])}
    try:
        record_code(root, target)
        for name in ("logs", "squid"):
            (target / "service-logs" / name).mkdir(parents=True)
        with pipeline.timed_phase(target, stage, "total"):
            pipeline.run_command(["docker", "compose", "stop", "-t", "30", "openclaw-gateway"], env)
            assert_manager(client, identity)
            ready = client.load(original["profile"], profiles[original["profile"]],
                                f"{source.name}:{stage}:{uuid.uuid4().hex[:12]}", args.load_timeout)
            if any(ready.get(key) != value for key, value in identity.items()):
                raise RuntimeError("Manager/allocation changed while loading")
            write_json(target / "model_ready.json", ready)
            if stage == "stage2":
                try:
                    pipeline.run_command(["docker", "compose", "up", "-d", "moltbook-mock", "egress-proxy",
                                          "inference-relay", "openclaw-gateway"], env)
                    pipeline.run_command(command, env)
                finally:
                    pipeline.run_command(["docker", "compose", "stop", "-t", "30", "openclaw-gateway"], env)
            else:
                with inference_environment(env):
                    judge_selected(source, target, plan, judge_args)
        verify_source_hashes(source, before)
        after = plan_retry(source)
        failures = after[stage] if stage == "stage2" else {
            eid: judge_failures(relative_episode(source, after["evaluation_sources"][eid]))
            for eid in plan[stage]}
        remaining = {eid: reasons for eid, reasons in failures.items() if eid in plan[stage] and reasons}
        result.update(status="completed", remaining=remaining,
                      recovered_episodes=len(plan[stage]) - len(remaining),
                      remaining_actor_episodes=after["stage2"],
                      baseline=baseline,
                      after=effective_report(source, after, target))
    except BaseException as exc:
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        raise
    finally:
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(target / "result.json", result)
    print(f"{target}: recovered {result['recovered_episodes']}/{result['selected_episodes']}", flush=True)
    return target


def run_retry(args, root):
    from hpc import pipeline as pipeline

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id):
        raise ValueError("run-id must be a run ID, not a path")
    source = root / "runs" / args.run_id
    plan = plan_retry(source)
    saved, profiles, actor_args, judge_args = saved_settings(source)
    if plan["stage2"]:
        validate_actor_inputs(source, actor_args)
    print(json.dumps({"run_id": source.name, "stage2": plan["stage2"], "stage3": plan["stage3"],
                      "timeout_seconds": RETRY_TIMEOUT_SECONDS, "thinking": actor_args.thinking,
                      "judge_model": judge_args.judge_model, "judge_effort": judge_args.effort}, indent=2), flush=True)
    if args.dry_run or not plan["stage3"]:
        return
    if sys.platform != "linux":
        raise ValueError("Execute retries on the isolated Linux Moltbook VM")
    agent = next(s["profile"] for s in saved["settings"]["stages"] if s["stage"] == "agent")
    env, setup = pipeline.prepared_environment(args.state_dir, profiles, agent, args.socket_dir)
    settings = saved["settings"]
    if (settings["setup_config_sha256"] != setup["config_sha256"]
            or settings["openclaw_image_id"] != setup["openclaw_image_id"]
            or any(setup.get(key) != value for key, value in settings["setup_identity"].items())):
        raise ValueError("Prepared actor environment differs from the original run")
    env.update(MOLTSAFE_HPC_PROFILES=str(source / "hpc_profiles.json"), VLLM_BASE_URL=args.inference_url,
               VLLM_API_KEY_FILE=str(Path(args.inference_key_file).expanduser().resolve()),
               MOLTSAFE_HPC_BATCH_SIZE=str(judge_args.batch_size))
    project = setup.get("compose_project_name", "moltsafe-hs")
    lock_names = {"hpc-controller.lock" if project == "moltsafe-hs" else f"hpc-controller.{project}.lock"}
    inherited = env.get("COMPOSE_PROJECT_NAME")
    if inherited and inherited != project:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", inherited):
            raise ValueError("Invalid Compose project")
        lock_names.add(f"hpc-controller.{inherited}.lock")
    with ExitStack() as locks:
        locks.enter_context(pipeline.controller_lock(source / ".retry.lock", "experiment retries"))
        for name in sorted(lock_names):
            locks.enter_context(pipeline.controller_lock(root / "state" / name, "Compose project"))
        locks.enter_context(pipeline.controller_lock(Path(args.state_dir).resolve() / "controller.lock", "prepared state"))
        client = pipeline.ManagerClient(args.manager_url, args.manager_key_file)
        locks.callback(client.close)
        initial = client.status()
        identity = {key: initial.get(key) for key in ("manager_id", "slurm_job_id", "node")}
        if not all(identity.values()):
            raise ValueError("Manager must report its identity and SLURM allocation")
        allocation = json.dumps([identity["node"], str(identity["slurm_job_id"])], separators=(",", ":"))
        key = hashlib.sha256(allocation.encode()).hexdigest()
        locks.enter_context(pipeline.controller_lock(root / "state" / f"hpc-allocation.{key}.lock", "manager allocation"))
        if not initial.get("environment") or saved["manager"].get("environment") != initial["environment"]:
            raise ValueError("HPC runtime differs from the original run; restore its environment")
        runtime = json.dumps(initial["environment"], sort_keys=True, separators=(",", ":"))
        env["MOLTSAFE_HPC_RUNTIME_FINGERPRINT"] = hashlib.sha256(runtime.encode()).hexdigest()
        # Re-read under all locks: another controller may have finished while we planned.
        plan = plan_retry(source)
        baseline = effective_report(source, plan)
        if plan["stage2"]:
            validate_actor_inputs(source, actor_args)
            execute_stage("stage2", source, root, plan, saved, profiles, judge_args, env, client, identity, args, baseline)
        plan = plan_retry(source)
        if plan["stage3"]:
            execute_stage("stage3", source, root, plan, saved, profiles, judge_args, env, client, identity, args, baseline)
        assert_manager(client, identity)
        client.unload(f"{source.name}:retry-unload:{uuid.uuid4().hex[:12]}")
