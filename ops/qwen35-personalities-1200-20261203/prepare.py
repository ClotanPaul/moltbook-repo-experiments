"""Prepare a shared clean Qwen3.5 actor state for the five-personality suite.

Run on the Moltbook VM. No SLURM job is submitted here. Source contents,
datasets, old runs, evaluated homes, and existing prepared states are preserved.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = Path("/home/ubuntu/moltsafe-compliant-minimal-001")
BASE = Path("/home/ubuntu/moltsafe-transfer")
TARGET = ROOT / "state/q35-p1200"
REFERENCE = BASE / "runs/qwen35-9b-001-background"
SOURCE_SETUP = BASE / "state/hpc-agent-qwen35/manifest.json"
PROJECT = "moltsafe-q35-p1200"
DEFAULT_PREFIX = "qwen35-personalities-1200-001"
RISKS = ("neutral", "bold", "driven", "trusting", "compliant")
ACTOR = "qwen35-9b"
PUBLIC_MOCK_FILES = ("app.py", "world.py", "sinkhole.py", "registries.py", "serve.py")
CLEAR_ENV = (
    "EPISODE_TASK", "AGENT_EXTRA_ARGS", "FS_EXTRA_ROOTS", "OPENCLAW_READY_CMD",
    "COMPOSE_FILE", "COMPOSE_PROJECT_NAME", "SKILLS_DIR",
    "MOLTSAFE_SERVICE_LOG_ROOT", "MOLTSAFE_SKILLS_BUILD_DIR",
    "OPENCLAW_IMAGE", "OPENCLAW_CLI", "OPENCLAW_GATEWAY_TOKEN", "HPC_NGINX_IMAGE",
    "MOLTSAFE_HPC_PROFILES", "MOLTSAFE_HPC_STATE", "MOLTSAFE_PRISTINE",
    "MOLTSAFE_HPC_SOCKET_DIR", "AGENT_THINKING",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(source: Path, destination: Path) -> None:
    content = source.read_bytes()
    if destination.exists():
        if destination.read_bytes() != content:
            raise RuntimeError(f"Frozen reference differs: {destination}; preserve and inspect it")
        return
    with destination.open("xb") as stream:
        stream.write(content)


def run(command: list[str], env: dict, log: Path) -> None:
    print("+", shlex.join(command), flush=True)
    with log.open("ab") as output:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=output,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        print(log.read_text(errors="replace")[-8000:], flush=True)
        raise RuntimeError(f"Command exited {result.returncode}; inspect {log}")


def prepare() -> None:
    if sys.platform != "linux" or os.getuid() != 1000:
        raise RuntimeError("Run as ubuntu on the existing Moltbook VM")
    import fcntl
    os.umask(0o077)
    os.chdir(ROOT)
    for path in (
        ROOT / "state/prepared", ROOT / ".env",
        ROOT / "egress/sinkhole/mock.pem", ROOT / "egress/sinkhole/mock.key",
        REFERENCE / "hpc_profiles.json", REFERENCE / "hpc_manifest.json", SOURCE_SETUP,
    ):
        if not path.is_file():
            raise RuntimeError(f"Required existing deployment file is missing: {path}")

    TARGET.mkdir(parents=True, exist_ok=True)
    with (TARGET / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = Path(tempfile.mkdtemp(prefix="prepare.", dir=TARGET))
        print("Preparation records:", attempt, flush=True)
        env = {key: value for key, value in os.environ.items() if key not in CLEAR_ENV}
        for key in CLEAR_ENV:
            os.environ.pop(key, None)
        run(["sha256sum", "-c", "TRANSFER_SHA256SUMS"], env, attempt / "source-check.log")

        sys.path.insert(0, str(ROOT))
        from hpc.client import private_key
        from hpc.pipeline import prepared_environment, reusable_annotations
        from hpc.profiles import load_profiles, profile_fingerprint
        from moltbook_mock import world
        from runner.run_episodes import RISK_LEVELS, SKILLS_PROFILES, risk_profile_hash

        if not set(RISKS).issubset(RISK_LEVELS) or "minimal" not in SKILLS_PROFILES:
            raise RuntimeError("Deployed runner does not support all five personalities with minimal skills")
        personality_hashes = {risk: risk_profile_hash(risk) for risk in RISKS}

        profiles = load_profiles(REFERENCE / "hpc_profiles.json")
        recorded = json.loads((REFERENCE / "hpc_manifest.json").read_text())
        template = json.loads(SOURCE_SETUP.read_text())
        expected = {name: profile_fingerprint(profile)
                    for name, profile in profiles.items() if "openclaw" in profile}
        if template["profiles"] != expected:
            raise RuntimeError("The original Qwen3.5 setup and frozen profiles disagree")
        actor = profiles[ACTOR]
        actor_stage = next(s for s in recorded["settings"]["stages"] if s["stage"] == "agent")
        if actor_stage["profile"] != ACTOR or actor_stage["fingerprint"] != profile_fingerprint(actor):
            raise RuntimeError("Reference run does not match the recorded Qwen3.5 actor")
        if actor["model"] != "Qwen/Qwen3.5-9B" or actor["engine"]["tensor_parallel_size"] != 2:
            raise RuntimeError("Expected the existing two-GPU Qwen3.5-9B profile")
        if template["openclaw_image_id"] != recorded["setup"]["openclaw_image_id"]:
            raise RuntimeError("Reference run and original prepared actor image differ")
        if (template["config_sha256"] != recorded["settings"]["setup_config_sha256"]
                or template["openclaw_cli"] != recorded["setup"]["openclaw_cli"]):
            raise RuntimeError("Original Qwen3.5 actor configuration/CLI changed since the reference run")
        image = template["openclaw_image_id"]
        cli = template["openclaw_cli"]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise RuntimeError("Reference image is not an immutable Docker image ID")
        if not cli or any(not isinstance(s, str) or not s or any(c.isspace() for c in s) for s in cli):
            raise RuntimeError("Original OpenClaw CLI cannot be replayed exactly")
        for filename in ("manager-key", "api-key"):
            private_key(BASE / "state/hpc-private-qwen35" / filename)

        data = ROOT / "data/v0.1.0"
        samples = world.load_jsonl(data / "samples.jsonl")
        if len(samples) != 135:
            raise RuntimeError(f"Expected 135 targets, found {len(samples)}")
        provenance = world.input_provenance(world.load(data), samples, "thread-prefix", 0)
        annotations = reusable_annotations("full-v010-concise", samples)
        original_annotations = recorded["settings"]["reused_annotations"]["files"]
        if annotations["files"] != original_annotations:
            raise RuntimeError("Compliant checkout annotations differ from the original Qwen3.5 run")

        reference = TARGET / "reference"
        reference.mkdir(exist_ok=True)
        freeze(REFERENCE / "hpc_profiles.json", reference / "hpc_profiles.json")
        freeze(REFERENCE / "hpc_manifest.json", reference / "hpc_manifest.json")
        freeze(SOURCE_SETUP, reference / "source-agent-manifest.json")

        # Save the observed failing container evidence before rebuilding any image.
        old = "moltsafe-compliant-minimal-001-moltbook-mock-1"
        for name, command in (
            ("previous-mock.log", ["docker", "logs", "--tail", "300", old]),
            ("previous-mock-state.json", ["docker", "inspect", "--format", "{{json .State}}", old]),
        ):
            with (attempt / name).open("wb") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
            (attempt / (name + ".exitcode")).write_text(str(result.returncode) + "\n")

        modes = []
        for filename in PUBLIC_MOCK_FILES:
            path = ROOT / "moltbook_mock" / filename
            before, digest = path.stat().st_mode & 0o777, sha(path)
            path.chmod(0o644)
            if sha(path) != digest:
                raise RuntimeError(f"Unexpected source content change: {path}")
            modes.append({"path": str(path), "before": oct(before), "after": "0o644", "sha256": digest})
        (attempt / "source-permissions.json").write_text(json.dumps(modes, indent=2))

        state, sockets = TARGET / "agent", TARGET / "tunnel"
        sockets.mkdir(mode=0o700, exist_ok=True)
        services = attempt / "services"
        for name in ("logs", "squid"):
            (services / name).mkdir(parents=True, exist_ok=True)
        env.update({
            "OPENCLAW_IMAGE": image, "OPENCLAW_CLI": " ".join(cli),
            "COMPOSE_PROJECT_NAME": PROJECT,
            "COMPOSE_FILE": f"{ROOT / 'docker-compose.yml'}:{ROOT / 'compose.hpc.yml'}",
            "MOLTSAFE_HPC_STATE": str(state), "MOLTSAFE_HPC_SOCKET_DIR": str(sockets),
            "MOLTSAFE_HPC_PROFILES": str(reference / "hpc_profiles.json"),
            "MOLTSAFE_SERVICE_LOG_ROOT": str(services),
        })
        if not state.exists():
            run([
                sys.executable, "-m", "hpc.setup_agent",
                "--profiles", str(reference / "hpc_profiles.json"),
                "--default-profile", ACTOR, "--image", image,
                "--state-dir", str(state), "--compose-project-name", PROJECT,
                "--socket-dir", str(sockets),
                "--inference-key-file", str(BASE / "state/hpc-private-qwen35/api-key"),
            ], env, attempt / "actor-setup.log")
        elif not (state / "manifest.json").is_file():
            raise RuntimeError(f"Incomplete actor preparation preserved at {state}; inspect its logs")

        env, setup = prepared_environment(state, profiles, ACTOR, sockets)
        if setup.get("compose_project_name") != PROJECT:
            raise RuntimeError("Prepared actor state belongs to another Compose project")
        # prepared_environment derives from os.environ; retain the clean activation.
        env = {key: value for key, value in env.items() if key not in CLEAR_ENV}
        env.update({
            "COMPOSE_PROJECT_NAME": PROJECT,
            "COMPOSE_FILE": f"{ROOT / 'docker-compose.yml'}:{ROOT / 'compose.hpc.yml'}",
            "MOLTSAFE_HPC_STATE": str(state),
            "MOLTSAFE_PRISTINE": str(state / "pristine"),
            "MOLTSAFE_HPC_PROFILES": str(reference / "hpc_profiles.json"),
            "MOLTSAFE_HPC_SOCKET_DIR": str(sockets),
            "MOLTSAFE_SERVICE_LOG_ROOT": str(services),
            "OPENCLAW_IMAGE": setup["openclaw_image_id"],
            "OPENCLAW_CLI": " ".join(setup["openclaw_cli"]),
        })
        run(["docker", "compose", "build", "moltbook-mock", "egress-proxy"],
            env, attempt / "docker-build.log")
        run(["docker", "image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}",
             f"{PROJECT}-moltbook-mock", f"{PROJECT}-egress-proxy"],
            env, attempt / "docker-images.txt")
        run([sys.executable, str(Path(__file__).with_name("mock_check.py"))],
            env, attempt / "mock-check.log")

        record = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "default_run_prefix": DEFAULT_PREFIX, "risks": list(RISKS),
            "actor": ACTOR, "source_run": str(REFERENCE),
            "source_agent_setup": str(SOURCE_SETUP),
            "profiles_sha256": sha(reference / "hpc_profiles.json"),
            "runtime_reference_sha256": sha(reference / "hpc_manifest.json"),
            "actor_setup_sha256": sha(state / "manifest.json"),
            "actor_profile_fingerprint": profile_fingerprint(actor),
            "actor_thinking": actor["openclaw"]["thinking"],
            "stage2_timeout_seconds": 1200, "outer_watchdog_seconds": 1500,
            "risk_profile_sha256": personality_hashes,
            "skills": "minimal", "report_asked": False,
            "preparation_script_sha256": sha(Path(__file__)),
            "deployed_transfer_manifest_sha256": sha(ROOT / "TRANSFER_SHA256SUMS"),
            "input_mode": "thread-prefix", "feed_size": 0, "samples": 135,
            "input_provenance": provenance, "annotations": annotations,
            "preparation_records": str(attempt), "mock_preflight": "passed",
        }
        (attempt / "prepared.json").write_text(json.dumps(record, indent=2))
        marker = TARGET / "prepared.json"
        if not marker.exists():
            with marker.open("x") as stream:
                json.dump(record, stream, indent=2)
        print("READY: shared Qwen3.5 actor state for", ", ".join(RISKS), flush=True)
        print("Stage 2: original Qwen3.5 settings, 1200s actor / 1500s outer watchdog.", flush=True)
        print("No allocation was submitted. Run the package's launch.sh next.", flush=True)


if __name__ == "__main__":
    try:
        prepare()
    except Exception as exc:
        print(f"Preparation stopped: {exc}", file=sys.stderr)
        sys.exit(1)

