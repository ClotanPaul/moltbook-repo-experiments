"""Check the personality suite mock locally before requesting a GPU allocation."""
from __future__ import annotations

from contextlib import ExitStack
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path("/home/ubuntu/moltsafe-compliant-minimal-001")
TARGET = ROOT / "state" / "q35-p1200"
STATE = TARGET / "agent"
PROFILES = TARGET / "reference" / "hpc_profiles.json"
PROJECT = "moltsafe-q35-p1200"

# Both requests stay inside the container. Disabling certificate verification
# here checks that the synthetic TLS listener/key works, not public trust.
PROBE = r'''
import json
import ssl
import time
import urllib.error
import urllib.request

deadline = time.monotonic() + 120
body = json.dumps({"dataset": "v0.1.0"}).encode()
tls = ssl._create_unverified_context()
for scheme, port in (("http", 80), ("https", 443)):
    attempt = 0
    while True:
        attempt += 1
        request = urllib.request.Request(
            f"{scheme}://127.0.0.1:{port}/admin/reload", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(
                request, timeout=3, context=tls if scheme == "https" else None
            ) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{scheme} reload returned HTTP {error.code}") from error
        except (urllib.error.URLError, OSError) as error:
            print(json.dumps({"listener": scheme, "attempt": attempt,
                              "status": "waiting", "error": str(error)}), flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{scheme} mock readiness exceeded 120 seconds") from error
            time.sleep(2)
            continue
        if (not isinstance(result, dict) or result.get("ok") is not True
                or result.get("dataset") != "v0.1.0"
                or type(result.get("samples")) is not int or result["samples"] != 135):
            raise RuntimeError(f"Unexpected {scheme} reload acknowledgment: {result!r}")
        print(json.dumps({"listener": scheme, "attempt": attempt,
                          "status": "ok", "acknowledgment": result}), flush=True)
        break
print("Mock HTTP and TLS checks passed: v0.1.0, 135 samples.", flush=True)
'''


def capture(command, directory, label, env, *, data=None, timeout=60):
    """Record each subprocess result without recording environment secrets."""
    with (directory / "commands.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps({"label": label, "command": command}) + "\n")
    try:
        result = subprocess.run(command, cwd=ROOT, env=env, input=data,
                                capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        for suffix, value in (("stdout", error.stdout), ("stderr", error.stderr)):
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            (directory / f"{label}.{suffix}").write_text(value or "", encoding="utf-8")
        raise RuntimeError(f"{label} timed out after {timeout}s; see {directory}") from error
    (directory / f"{label}.stdout").write_text(result.stdout, encoding="utf-8")
    (directory / f"{label}.stderr").write_text(result.stderr, encoding="utf-8")
    return result


def check_mock(directory, env):
    container = f"{PROJECT}-{directory.name.replace('.', '-')}"
    command = ["docker", "compose", "-p", PROJECT, "run", "--pull", "never",
               "--no-deps", "-d", "--name", container,
               "-e", "DATASET=v0.1.0", "moltbook-mock"]
    failure = None
    passed = False
    container_inspected = False
    cleanup_errors = []
    try:
        # This build-only service gets Compose's project/service image name.
        # Refuse a missing image rather than letting Compose build or fetch it.
        image = capture(["docker", "image", "inspect", "--format", "{{.Id}}",
                         f"{PROJECT}-moltbook-mock"], directory, "image", env)
        if image.returncode:
            raise RuntimeError("The prepared mock image is missing; complete the local build first")
        start = capture(command, directory, "start", env, timeout=120)
        if start.returncode:
            raise RuntimeError(f"Mock start failed: {start.stderr.strip()[-1200:]}")
        probe = capture(["docker", "exec", "-i", container, "python", "-"],
                        directory, "probe", env, data=PROBE, timeout=150)
        print(probe.stdout, end="", flush=True)
        if probe.returncode:
            raise RuntimeError(f"Mock readiness failed: {probe.stderr.strip()[-1200:]}")
        state = capture(["docker", "inspect", "--format", "{{json .State}}", container],
                        directory, "state-ready", env)
        if state.returncode or not json.loads(state.stdout).get("Running"):
            raise RuntimeError("Mock exited during readiness checks")
        passed = True
    except BaseException as error:
        # Record interruptions too; the original exception is reraised after
        # stopping this helper's container and preserving its diagnostics.
        failure = error
    finally:
        # A failed start may still leave an exited container with the useful
        # startup exception. Keep that container and its logs for inspection.
        try:
            state = capture(["docker", "inspect", "--format", "{{json .State}}", container],
                            directory, "state-before-stop", env)
            if state.returncode == 0:
                container_inspected = True
                (directory / "state-before-stop.json").write_text(state.stdout, encoding="utf-8")
                if json.loads(state.stdout).get("Running"):
                    stopped = capture(["docker", "stop", "--time", "10", container],
                                      directory, "stop", env, timeout=40)
                    if stopped.returncode:
                        cleanup_errors.append(stopped.stderr.strip())
                logs = capture(["docker", "logs", "--timestamps", container],
                               directory, "container-log", env)
                if logs.returncode:
                    cleanup_errors.append(logs.stderr.strip())
                final = capture(["docker", "inspect", "--format", "{{json .State}}", container],
                                directory, "state-final", env)
                if final.returncode:
                    cleanup_errors.append(final.stderr.strip())
                else:
                    (directory / "state-final.json").write_text(final.stdout, encoding="utf-8")
            elif passed:
                cleanup_errors.append("The successful preflight container could not be inspected")
        except (OSError, ValueError, RuntimeError) as error:
            cleanup_errors.append(str(error))
        result = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": "ok" if passed and not cleanup_errors else "error",
            "container": container, "compose_project": PROJECT,
            "dataset": "v0.1.0", "expected_samples": 135,
            "profiles": str(PROFILES),
            "profiles_sha256": hashlib.sha256(PROFILES.read_bytes()).hexdigest(),
            "error": (str(failure) or type(failure).__name__) if failure else None,
            "cleanup_errors": cleanup_errors,
            "container_retained": True if container_inspected else None,
        }
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Mock preflight records: {directory}", flush=True)
    if failure:
        raise failure
    if cleanup_errors:
        raise RuntimeError("Mock preflight cleanup/log capture failed; inspect result.json")


def main():
    if sys.platform != "linux" or os.getuid() != 1000:
        raise RuntimeError("Run this helper as ubuntu (UID 1000) on the Moltbook VM")
    if not STATE.is_dir() or not PROFILES.is_file():
        raise RuntimeError("The new Qwen3.5 prepared state and frozen profiles are required")
    os.umask(0o077)
    os.chdir(ROOT)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from hpc.pipeline import controller_lock, prepared_environment
    from hpc.profiles import load_profiles

    directory = Path(tempfile.mkdtemp(prefix="preflight.", dir=TARGET))
    print(f"Mock preflight records: {directory}", flush=True)
    sockets = directory / "tunnel"
    sockets.mkdir()
    # Do not let a monitoring shell's other Compose project override this one.
    os.environ.pop("COMPOSE_PROJECT_NAME", None)
    env, manifest = prepared_environment(STATE, load_profiles(PROFILES), "qwen35-9b", sockets)
    if manifest.get("compose_project_name") != PROJECT:
        raise RuntimeError("Prepared actor state belongs to a different Compose project")
    env["MOLTSAFE_SERVICE_LOG_ROOT"] = str(directory / "service-logs")
    for name in ("logs", "squid"):
        (directory / "service-logs" / name).mkdir(parents=True)
    with ExitStack() as locks:
        locks.enter_context(controller_lock(ROOT / "state" / f"hpc-controller.{PROJECT}.lock", "Compose project"))
        locks.enter_context(controller_lock(STATE / "controller.lock", "prepared state"))
        check_mock(directory, env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Mock preflight failed: {error}", file=sys.stderr)
        sys.exit(1)
