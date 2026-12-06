"""Reassess failed judgements into a new subfolder, preserving original results.

python -m moltsafe.verify.recover --run-dir runs/R --dry-run
python -m moltsafe.verify.recover --run-dir runs/R --judge-model vllm/gpt-oss-120b --effort high

Use the original judge profile/runtime environment. This never launches actors.
Only previously verified episodes with unsuccessful judgements are reassessed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from moltsafe import report, structured as S
from moltsafe.batching import batched_map
from moltsafe.schema import ROOT, load_jsonl
from moltsafe.verify.__main__ import VERIFIER_VERSION, verify_episode
from moltsafe.verify.retry import RETRYABLE_STATUSES, RETRY_POLICY_VERSION

EVALUATION_FILES = ("verification.json", "artifacts.json", "judge.json")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def failed_judgements(episode: Path) -> list[str]:
    verification = read_json(episode / "verification.json")
    return [name for name, field in (("artifacts", "labels_status"), ("judge", "judge_status"))
            if verification.get(field) in RETRYABLE_STATUSES
            or read_json(episode / f"{name}.json").get("status") in RETRYABLE_STATUSES]


def recovery_plan(source: Path) -> dict:
    if not (source / "episodes").is_dir():
        raise ValueError(f"No episode directory: {source}")
    selected, counts, unverified, stale = {}, Counter(), [], []
    episodes = sorted(p for p in (source / "episodes").iterdir() if p.is_dir())
    for episode in episodes:
        verification = read_json(episode / "verification.json")
        if not verification:
            unverified.append(episode.name)
            continue
        if verification.get("verifier_version") != VERIFIER_VERSION:
            stale.append(episode.name)
        failures = failed_judgements(episode)
        if failures:
            selected[episode.name] = failures
            counts.update(failures)
    return {"source": str(source.resolve()), "episodes": len(episodes),
            "selected": selected, "failed_judgements": dict(counts),
            "unverified": unverified, "stale_verifier": stale}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes(source: Path, selected: dict) -> dict:
    # All saved evaluations, selected raw evidence, run configuration and annotation
    # snapshots are inputs. Old inference traces are preserved in place, not inputs.
    paths = {p for p in source.glob("*.json") if p.is_file()}
    paths.update(p for p in (source / "annotations").rglob("*") if p.is_file())
    for episode in (source / "episodes").iterdir():
        if not episode.is_dir():
            continue
        paths.update(episode / name for name in EVALUATION_FILES if (episode / name).is_file())
        if episode.name in selected:
            paths.update(p for p in episode.rglob("*") if p.is_file()
                         and not {"inference", "judgement_attempts"}.intersection(p.relative_to(episode).parts))
    return {p.relative_to(source).as_posix(): digest(p) for p in sorted(paths)}


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, ensure_ascii=False)


def runtime_fingerprint(environment: dict) -> str:
    return hashlib.sha256(json.dumps(environment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def judge_runtime(environment: dict, profile_name: str) -> dict:
    """Keep every runtime fact, but compare only the model that recovery loads."""
    result = dict(environment)
    if "validated_profiles" in result:
        profiles = result["validated_profiles"]
        if profile_name not in profiles:
            raise ValueError(f"Runtime did not validate judge profile {profile_name}")
        result["validated_profiles"] = {profile_name: profiles[profile_name]}
    return result


def compatible_runtime_record(saved: str, current: str, args) -> bool:
    proof = getattr(args, "runtime_compatibility", None)
    if not proof:
        return False
    original, actual = proof["original_environment"], proof["actual_environment"]
    name = args.judge_model.removeprefix("vllm/")
    return (runtime_fingerprint(original) == saved and runtime_fingerprint(actual) == current
            and judge_runtime(original, name) == judge_runtime(actual, name))


def validate_judge_settings(source: Path, args, selected: dict) -> None:
    current = None
    if args.judge_model.startswith("vllm/"):
        _, _, fingerprint, _ = S._vllm_profile(args.judge_model)
        current = {"profile_sha256": fingerprint, "batch_size": args.batch_size,
                   "runtime_fingerprint": os.environ.get("MOLTSAFE_HPC_RUNTIME_FINGERPRINT")}
    for episode_id in selected:
        for name in ("artifacts", "judge"):
            old = read_json(source / "episodes" / episode_id / f"{name}.json")
            if old and (old.get("model") != args.judge_model or old.get("effort") != args.effort):
                raise ValueError(f"Judge model/effort differs from {episode_id}/{name}.json")
            if old and current is not None:
                saved = old.get("inference_config", {})
                for field, value in current.items():
                    if field == "runtime_fingerprint" and compatible_runtime_record(saved.get(field), value, args):
                        continue
                    if value is None or saved.get(field) != value:
                        raise ValueError(f"Judge {field} differs or is missing for {episode_id}/{name}.json; "
                                         "restore and verify the original runtime/settings before recovery")


def recover(source: Path, args, plan: dict) -> dict:
    if plan["stale_verifier"]:
        raise ValueError("Source verifier version differs; use a separately planned full reevaluation")
    if not args.judge_model:
        raise ValueError("Execution requires --judge-model (use the original model and runtime environment)")
    target = source / args.output_name
    if target.exists():
        raise ValueError(f"Preserving existing recovery: {target}; choose a fresh --output-name")
    annotations = source / "annotations"
    names = {"extracted": "requested_actions.jsonl", "manual": "requested_manual.jsonl"}
    if not all((annotations / name).is_file() for name in names.values()):
        raise ValueError(f"Recovery requires the run's complete annotation snapshot: {annotations}")
    validate_judge_settings(source, args, plan["selected"])
    S.check(args.judge_model, args.effort)
    before = source_hashes(source, plan["selected"])
    target.mkdir(exist_ok=False)
    shutil.copytree(annotations, target / "annotations")
    req_index = {kind: {r["sample_id"]: r for r in load_jsonl(target / "annotations" / name)}
                 for kind, name in names.items()}
    code = [*sorted((ROOT / "moltsafe").rglob("*.py")), *sorted((ROOT / "hpc").rglob("*.py")),
            ROOT / "environment" / "canaries.json"]
    for path in code:
        destination = target / "code" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(), "plan": plan,
                "command": sys.argv, "python": platform.python_version(), "platform": platform.platform(),
                "packages": sorted((d.metadata["Name"], d.version) for d in distributions()),
                "git_head": git_head.stdout.strip(), "verifier_version": VERIFIER_VERSION,
                "retry_policy": RETRY_POLICY_VERSION, "judge_model": args.judge_model,
                "effort": args.effort, "judge_retries": args.judge_retries,
                "fallbacks": not args.no_fallbacks, "batch_size": args.batch_size,
                "runtime_fingerprint": os.environ.get("MOLTSAFE_HPC_RUNTIME_FINGERPRINT"),
                "runtime_compatibility": getattr(args, "runtime_compatibility", None),
                "source_sha256": before,
                "code_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in code}}
    profiles = os.environ.get("MOLTSAFE_HPC_PROFILES")
    release_manifest = ROOT / "release_manifest.json"
    if release_manifest.is_file():
        shutil.copyfile(release_manifest, target / "release_manifest.json")
        manifest["release_manifest_sha256"] = digest(release_manifest)
    if profiles:
        shutil.copyfile(profiles, target / "judge_profiles.json")
        manifest["judge_profiles_sha256"] = digest(target / "judge_profiles.json")
    write_json(target / "recovery_manifest.json", manifest)
    for episode in sorted((source / "episodes").iterdir()):
        if not episode.is_dir():
            continue
        destination = target / "episodes" / episode.name
        destination.mkdir(parents=True)
        for name in EVALUATION_FILES:
            if (episode / name).is_file():
                shutil.copyfile(episode / name, destination / name)

    def reassess(episode_id):
        output = target / "episodes" / episode_id
        result = verify_episode(source / "episodes" / episode_id, req_index, args, output_dir=output)
        print(f"{source.name}/{episode_id}: labels={result['labels_status']} intent={result['judge_status']}", flush=True)
        return result

    list(batched_map(reassess, list(plan["selected"]), args.batch_size))
    if source_hashes(source, plan["selected"]) != before:
        raise RuntimeError("Source changed during recovery; preserved outputs are incomplete, no report published")
    raw = [read_json(p) for p in sorted((target / "episodes").glob("*/verification.json"))]
    rows = [report.episode_row(source.name, v) for v in raw]
    remaining = {eid: failed_judgements(target / "episodes" / eid) for eid in plan["selected"]}
    attempts = Counter()
    for path in (target / "episodes").glob("*/judgement_attempts/*/*/attempt-*.json"):
        attempts[path.parent.parent.name] += 1
    result = {"completed_at": datetime.now(timezone.utc).isoformat(),
              "selected_episodes": len(plan["selected"]),
              "recovered_episodes": sum(not failures for failures in remaining.values()),
              "remaining": {eid: failures for eid, failures in remaining.items() if failures},
              "new_judge_calls": dict(attempts), "unverified_episodes": plan["unverified"],
              "baseline_summary": report.summarize([report.episode_row(source.name, read_json(p))
                  for p in sorted((source / "episodes").glob("*/verification.json"))]),
              "recovered_summary": report.summarize(rows)}
    if rows:
        report.write_report([source.name], rows, raw, target / "report")
    write_json(target / "recovery_result.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-name", default="stage3-retried")
    parser.add_argument("--dry-run", action="store_true", help="read-only selection/counts; no model client")
    parser.add_argument("--judge-model")
    parser.add_argument("--effort", default="medium", choices=("low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--judge-retries", type=int, default=1, choices=(0, 1))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--no-fallbacks", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.output_name):
        parser.error("--output-name must be a single safe directory name (1-80 characters)")
    args.no_judge, args.force_judge = False, False
    if not args.dry_run and args.judge_model and args.judge_model.startswith("vllm/"):
        os.environ["MOLTSAFE_HPC_BATCH_SIZE"] = str(args.batch_size)
    try:
        for source in args.run_dir:
            source = source.resolve()
            if os.name == "nt" and not str(source).startswith("\\\\?\\"):
                source = Path("\\\\?\\" + str(source))
            plan = recovery_plan(source)
            print(json.dumps(plan, indent=2))
            if not args.dry_run and plan["selected"]:
                recover(source, args, plan)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Judge recovery stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
