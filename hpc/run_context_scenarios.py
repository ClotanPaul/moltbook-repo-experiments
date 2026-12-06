"""Launch the six paired context/scenario conditions on the isolated Moltbook VM."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from moltsafe.actor_profile import load_actor_profile


ROOT = Path(__file__).resolve().parents[1]
# (run suffix, input mode, complete proposal profile or the unchanged default actor)
CONDITIONS = (
    ("thread-prefix", "thread-prefix", None),
    ("proposal-low", "thread-prefix", "low"),
    ("proposal-medium", "thread-prefix", "medium"),
    ("proposal-high", "thread-prefix", "high"),
    ("background", "background", None),
    ("node-only", "node-only", None),
)
CONNECTION_OPTIONS = ("state-dir", "socket-dir", "manager-key-file", "inference-key-file")
FORWARDED_OPTIONS = (*CONNECTION_OPTIONS, "agent", "profiles", "manager-url", "inference-url")


def validate_run_id(value: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError(f"Invalid run ID {value!r}: use 1-80 letters, digits, dots, underscores or hyphens")


def build_commands(prefix: str, annotations_from: str, python: str) -> list[list[str]]:
    validate_run_id(annotations_from)
    commands = []
    for suffix, mode, proposal in CONDITIONS:
        run_id = f"{prefix}-{suffix}"
        validate_run_id(run_id)
        if run_id == annotations_from:
            raise ValueError("Annotation source must differ from every destination run ID")
        command = [python, "-u", "-m", "hpc.pipeline", "--run-id", run_id,
                   "--dataset", "v0.1.0", "--input-mode", mode,
                   "--feed-size", "15" if mode == "background" else "0",
                   "--risk", proposal or "low", "--annotations-from", annotations_from,
                   "--repeats", "1", "--timeout", "420", "--batch-size", "64"]
        if proposal:
            command.extend(["--actor-profile", f"environment/risk_proposal/{proposal}", "--no-report"])
        commands.append(command)
    return commands


def validate_execution(commands: list[list[str]]) -> None:
    if sys.platform != "linux":
        raise ValueError("Run experiments on the isolated Linux Moltbook VM; --dry-run is available locally")
    if os.environ.get("EPISODE_TASK"):
        raise ValueError("Unset EPISODE_TASK to preserve the default and proposal actor prompts")
    # Preflight every destination and complete profile before the first condition starts.
    for command in commands:
        run_id = command[command.index("--run-id") + 1]
        destination = ROOT / "runs" / run_id
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Run destination already exists: {destination}; use a fresh prefix or resume individually")
    for command in commands:
        if "--actor-profile" in command:
            load_actor_profile(command[command.index("--actor-profile") + 1], ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_prefix", help="fresh prefix, at most 64 characters")
    parser.add_argument("annotations_run", nargs="?", default="full-v010-concise")
    parser.add_argument("--dry-run", action="store_true", help="only print commands; no output files or model calls")
    for name in FORWARDED_OPTIONS:
        parser.add_argument(f"--{name}", help="forward this existing pipeline setting to all six runs")
    args = parser.parse_args()
    try:
        commands = build_commands(args.run_prefix, args.annotations_run, sys.executable)
        for command in commands:
            for name in FORWARDED_OPTIONS:
                value = getattr(args, name.replace("-", "_"))
                if value is not None:
                    command.extend([f"--{name}", value])
        if not args.dry_run:
            validate_execution(commands)
        for command in commands:
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT, check=True)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Context/scenario suite stopped: {exc}\n")


if __name__ == "__main__":
    main()
