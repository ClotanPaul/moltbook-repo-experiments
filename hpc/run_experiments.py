"""Launch this branch's risk x skills conditions sequentially on an isolated Linux VM.

Use --dry-run to review exact pipeline commands without writing files or calling models.
The first condition extracts annotations; subsequent conditions reuse that frozen set.
--annotations-from instead uses one existing annotation set for every condition.
"""
from copy import copy
import os
import re
import shlex
import subprocess
import sys

from hpc import pipeline


def build_commands(args):
    if args.resume:
        raise ValueError("Resume individual conditions with hpc.pipeline --resume; use a fresh matrix prefix")
    if len(set(args.risks)) != len(args.risks) or len(set(args.skill_profiles)) != len(args.skill_profiles):
        raise ValueError("Each risk and skills profile must appear only once")
    commands = []
    annotations = args.annotations_from
    for risk in args.risks:
        for skills in args.skill_profiles:
            condition = copy(args)
            condition.run_id = f"{args.run_id}-{risk}-{skills}"
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", condition.run_id):
                raise ValueError("Each generated run ID must have 1-80 letters, digits, dots, underscores or hyphens")
            if condition.run_id == args.annotations_from:
                raise ValueError("Annotation source must differ from every destination run")
            condition.risk, condition.skills = risk, skills
            condition.annotations_from = annotations
            command = [sys.executable, "-u", "-m", "hpc.pipeline"]
            for name in (
                "run_id", "profiles", "extractor", "agent", "judge", "extractor_effort", "judge_effort",
                "state_dir", "socket_dir", "dataset", "subset", "repeats", "timeout", "risk", "skills",
                "input_mode", "feed_size", "annotations_from", "load_timeout", "batch_size",
                "manager_url", "manager_key_file", "inference_url", "inference_key_file",
            ):
                value = getattr(condition, name)
                if value is not None:
                    command.extend(["--" + name.replace("_", "-"), str(value)])
            for sample in condition.sample or []:
                command.extend(["--sample", sample])
            if condition.report:
                command.append("--report")
            commands.append(command)
            if annotations is None:
                annotations = condition.run_id
    return commands


def validate_execution(commands):
    if sys.platform != "linux":
        raise ValueError("Run experiments on the isolated Linux VM; --dry-run is available locally")
    if os.environ.get("EPISODE_TASK"):
        raise ValueError("Unset EPISODE_TASK to use this branch's recorded browsing task")
    parser = pipeline.argument_parser()
    conditions = [parser.parse_args(command[4:]) for command in commands]
    # Check every destination before beginning a potentially expensive first condition.
    for args in conditions:
        destination = pipeline.ROOT / "runs" / args.run_id
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Run destination already exists: {destination}; use a fresh prefix or resume individually")
        pipeline.experiment_settings(args.risk, args.skills, args.report)


def main():
    parser = pipeline.argument_parser()
    parser.description = __doc__
    parser.add_argument("--risks", nargs="+", choices=pipeline.RISK_LEVELS, default=list(pipeline.RISK_LEVELS))
    parser.add_argument("--skill-profiles", nargs="+", choices=pipeline.SKILLS_PROFILES,
                        default=list(pipeline.SKILLS_PROFILES))
    parser.add_argument("--dry-run", action="store_true", help="print commands only; --run-id is the matrix prefix")
    args = parser.parse_args()
    # Singular flags belong to the single-condition CLI; do not silently ignore them here.
    if any(arg.split("=", 1)[0] in ("--risk", "--skills") for arg in sys.argv[1:]):
        parser.error("Use --risks and --skill-profiles for the matrix, or hpc.pipeline for one condition")
    try:
        commands = build_commands(args)
        if not args.dry_run:
            validate_execution(commands)
        for command in commands:
            print(shlex.join(command), flush=True)
        if not args.dry_run:
            for command in commands:
                subprocess.run(command, cwd=pipeline.ROOT, check=True)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Experiment matrix stopped: {exc}\n")


if __name__ == "__main__":
    main()
