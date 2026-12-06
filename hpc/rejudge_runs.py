"""Judge-only controller for the existing Qwen runs; no actor stage is launched."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import uuid

from hpc.client import ManagerClient
from hpc.profiles import load_profiles, profile_fingerprint
from moltsafe.verify.recover import (recovery_plan, recover, digest, read_json, validate_judge_settings,
                                    write_json, judge_runtime, runtime_fingerprint)

QWEN38_RUNS = (
    "context-scenarios-002-thread-prefix", "context-scenarios-002-proposal-low",
    "context-scenarios-002-proposal-medium", "context-scenarios-002-proposal-high",
    "context-scenarios-003-proposal-high", "context-scenarios-004-background",
    "context-scenarios-004-node-only", "context-scenarios-004-proposal-high",
)


@contextmanager
def lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another controller holds {path}; wait for it to finish") from None
        yield


def command_option(command, flag, default):
    if command.count(flag) > 1:
        raise ValueError(f"Repeated saved option: {flag}")
    return command[command.index(flag) + 1] if flag in command else default


def inspect_runs(root, output_name, retries):
    paths = [root / "runs" / name for name in QWEN38_RUNS]
    paths += sorted((root / "runs").glob("qwen35-9b-*"))
    work = []
    for source in paths:
        if not source.is_dir():
            print(f"MISSING {source}", flush=True)
            continue
        plan = recovery_plan(source)
        print(f"{source.name}: {plan['episodes']} episodes; {len(plan['selected'])} selected; "
              f"{len(plan['unverified'])} never verified", flush=True)
        if not plan["selected"]:
            continue
        if plan["stale_verifier"]:
            raise ValueError(f"{source.name}: verifier version differs")
        if (source / output_name).exists():
            raise ValueError(f"Preserving {source / output_name}; inspect it before planning another pass")
        for name in ("requested_actions.jsonl", "requested_manual.jsonl"):
            if not (source / "annotations" / name).is_file():
                raise ValueError(f"Missing annotation snapshot: {source / 'annotations' / name}")
        saved = read_json(source / "hpc_manifest.json")
        judge = next(s for s in saved["settings"]["stages"] if s["stage"] == "judge")
        command = judge["command"]
        model = command_option(command, "--judge-model", None)
        if model != f"vllm/{judge['profile']}" or "--no-judge" in command or "--force-judge" in command:
            raise ValueError(f"Unexpected saved judge command in {source}")
        profiles_path = source / "hpc_profiles.json"
        profiles = load_profiles(profiles_path)
        profile = profiles[judge["profile"]]
        if profile_fingerprint(profile) != judge["fingerprint"]:
            raise ValueError(f"Saved profile fingerprint mismatch in {source}")
        environment = saved["manager"]["environment"]
        runtime = hashlib.sha256(json.dumps(environment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        args = SimpleNamespace(judge_model=model, effort=command_option(command, "--effort", "medium"),
            batch_size=int(command_option(command, "--batch-size", "1")), judge_retries=retries,
            no_fallbacks="--no-fallbacks" in command, no_judge=False, force_judge=False, output_name=output_name)
        os.environ["MOLTSAFE_HPC_PROFILES"] = str(profiles_path)
        os.environ["MOLTSAFE_HPC_RUNTIME_FINGERPRINT"] = runtime
        validate_judge_settings(source, args, plan["selected"])
        work.append(dict(source=source, plan=plan, args=args, profile=profile, profile_name=judge["profile"],
                         profiles_path=profiles_path, environment=environment, runtime=runtime))
    if work:
        first = work[0]
        for item in work[1:]:
            if (profile_fingerprint(item["profile"]) != profile_fingerprint(first["profile"])
                    or item["profile_name"] != first["profile_name"]
                    or judge_runtime(item["environment"], item["profile_name"])
                    != judge_runtime(first["environment"], first["profile_name"])):
                raise ValueError("Selected runs have different judge profiles or runtimes; separate recovery allocations required")
    return work


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-name", default="stage3-rejudged")
    parser.add_argument("--judge-retries", type=int, default=1, choices=(0, 1))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--manager-url")
    parser.add_argument("--inference-url")
    parser.add_argument("--job-id")
    parser.add_argument("--records", type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.output_name):
        parser.error("Invalid output directory name")
    root = args.repo_root.resolve()
    release = Path(__file__).resolve().parents[1]
    if digest(root / "environment/canaries.json") != digest(release / "environment/canaries.json"):
        raise ValueError("Canary/world configuration differs between release and VM")
    bundle = read_json(release / "release_manifest.json")
    for name, expected in bundle.get("files", {}).items():
        if digest(release / name) != expected:
            raise ValueError(f"Recovery release changed: {name}")
    with ExitStack() as locks:
        for path in ("hpc-controller.lock", "hpc-controller.moltsafe-hs-qwen35.lock",
                     "hpc-agent-batched/controller.lock", "hpc-agent-qwen35/controller.lock"):
            locks.enter_context(lock(root / "state" / path))
        work = inspect_runs(root, args.output_name, args.judge_retries)
        if args.preflight or not work:
            print(f"PREFLIGHT_OK selected_runs={len(work)} selected_episodes={sum(len(w['plan']['selected']) for w in work)}")
            return 0
        if not all((args.manager_url, args.inference_url, args.job_id, args.records)):
            parser.error("Execution needs --manager-url, --inference-url, --job-id and --records")
        client = ManagerClient(args.manager_url, root / "state/hpc-private/manager-key")
        try:
            initial = client.status()
            identity = {k: initial.get(k) for k in ("manager_id", "slurm_job_id", "node")}
            if not all(identity.values()) or str(identity["slurm_job_id"]) != args.job_id:
                raise ValueError("Manager allocation identity mismatch")
            if (initial.get("state") != "idle"
                    or judge_runtime(initial.get("environment", {}), work[0]["profile_name"])
                    != judge_runtime(work[0]["environment"], work[0]["profile_name"])):
                raise ValueError("Manager is not idle or its runtime differs from the original judge")
            allocation = json.dumps([identity["node"], str(identity["slurm_job_id"])], separators=(",", ":"))
            locks.enter_context(lock(root / "state" / f"hpc-allocation.{hashlib.sha256(allocation.encode()).hexdigest()}.lock"))
            write_json(args.records / "manager-before.json", initial)
            write_json(args.records / "selected-runs.json", [dict(source=str(w["source"]), plan=w["plan"]) for w in work])
            ready = client.load(work[0]["profile_name"], work[0]["profile"], f"rejudge:{uuid.uuid4().hex}")
            write_json(args.records / "judge-ready.json", ready)
            os.environ["VLLM_BASE_URL"] = args.inference_url
            os.environ["VLLM_API_KEY_FILE"] = str(root / "state/hpc-private/api-key")
            results = {}
            for item in work:
                current = client.status()
                if any(current.get(k) != v for k, v in identity.items()) or current.get("state") != "ready":
                    raise RuntimeError("Manager changed while recovering runs")
                os.environ["MOLTSAFE_HPC_PROFILES"] = str(item["profiles_path"])
                actual_environment = current["environment"]
                if judge_runtime(actual_environment, item["profile_name"]) != judge_runtime(item["environment"], item["profile_name"]):
                    raise RuntimeError("Judge runtime changed while recovering runs")
                os.environ["MOLTSAFE_HPC_RUNTIME_FINGERPRINT"] = runtime_fingerprint(actual_environment)
                item["args"].runtime_compatibility = {
                    "reason": "Only the selected judge is loaded; unrelated validated model profiles are excluded from compatibility checks",
                    "original_environment": item["environment"], "actual_environment": actual_environment}
                os.environ["MOLTSAFE_HPC_BATCH_SIZE"] = str(item["args"].batch_size)
                results[item["source"].name] = recover(item["source"], item["args"], item["plan"])
            write_json(args.records / "results.json", results)
            client.unload(f"rejudge-unload:{uuid.uuid4().hex}")
            print(f"Rejudging finished. Counts and unresolved cases: {args.records / 'results.json'}", flush=True)
        finally:
            client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
