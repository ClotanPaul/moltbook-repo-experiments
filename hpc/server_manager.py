"""One trusted controller, one Linux vLLM process group, one SLURM allocation.

Run with ``python3 -m hpc.server_manager --help``. The HTTP API only accepts
profile names: model paths and subprocess arguments come from trusted profiles.
"""

import argparse
import asyncio
from contextlib import asynccontextmanager, redirect_stdout
from dataclasses import dataclass
import hmac
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import signal
import socket
import stat
import subprocess
import sys
import time
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from hpc.profiles import load_profiles, profile_fingerprint, served_model_name, vllm_args


class LoadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: str = Field(min_length=1, max_length=100)
    request_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")


class UnloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_key(path: Path) -> str:
    """Never include credential contents in errors or command arguments."""
    details = path.stat()
    if not stat.S_ISREG(details.st_mode):
        raise ValueError("Credential must be a regular file")
    if os.name == "posix" and (
        details.st_uid != os.getuid() or stat.S_IMODE(details.st_mode) & 0o077
    ):
        raise ValueError("Credential files must belong to this user and have mode 0600")
    key = path.read_text(encoding="utf-8").strip()
    if not key or any(character.isspace() for character in key) or not key.isascii():
        raise ValueError("Credential must be a nonempty ASCII token without whitespace")
    return key


def child_environment(inference_key: str) -> dict[str, str]:
    """Do not inherit management credentials or arbitrary vLLM feature switches."""
    allowed = {
        "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR",
        "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
        "HF_HOME", "HF_TOKEN_PATH", "HF_HUB_CACHE", "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE", "MODELSCOPE_CACHE", "TORCH_HOME", "XDG_CACHE_HOME",
        "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    }
    environment = {name: value for name, value in os.environ.items() if name in allowed}
    environment.update(VLLM_API_KEY=inference_key, VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    return environment


def group_is_running(pgid: int) -> bool:
    """Check the owned Linux group, including workers whose parent has exited.

    Zombies have already exited and released their GPU memory. They may remain
    in /proc until the container's init reaps them, so killpg(..., 0) alone is
    insufficient. No process outside this group is signalled.
    """
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError as error:
        raise RuntimeError("Cannot inspect owned process group; replacement refused") from error
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if os.getpgid(int(entry.name)) != pgid:
                continue
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if fields[0] != "Z":
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (PermissionError, IndexError):
            return True  # Cannot establish cleanup: never launch a replacement.
    return False


@dataclass
class OwnedProcess:
    process: subprocess.Popen
    pgid: int


def validate_preflight_environment(profiles, runtime, record):
    """Do not let an old preflight record relabel the actual serving environment."""
    expected = {
        name: {"profile_fingerprint": profile_fingerprint(profile),
               "served_model_name": served_model_name(name, profile)}
        for name, profile in profiles.items()
    }
    if not isinstance(record, dict) or record.get("validated_profiles") != expected:
        raise ValueError("Startup environment record does not match these model profiles")
    for name, observed in runtime.items():
        if name not in record or record[name] != observed:
            raise ValueError(f"Startup environment record does not match running {name}")


class Manager:
    def __init__(
        self, profiles, inference_key, host, port, log_dir,
        load_timeout=1800.0, stop_timeout=30.0, kill_timeout=5.0,
        command_builder=vllm_args, environment=None,
    ):
        if min(load_timeout, stop_timeout, kill_timeout) <= 0:
            raise ValueError("Timeouts must be positive")
        self.profiles = profiles
        self.inference_key = inference_key
        self.host, self.port = host, port
        self.log_dir = Path(log_dir)
        self.load_timeout, self.stop_timeout, self.kill_timeout = load_timeout, stop_timeout, kill_timeout
        self.command_builder = command_builder
        self.manager_id = uuid.uuid4().hex
        self.environment = {"python": platform.python_version(), "sif_sha256": os.environ.get("MOLTSAFE_SIF_SHA256")}
        for package in ("vllm", "torch", "transformers", "fastapi", "uvicorn"):
            try:
                self.environment[package] = version(package)
            except PackageNotFoundError:
                self.environment[package] = None  # GPU-free API tests need no vLLM installation.
        if environment is not None:
            validate_preflight_environment(profiles, self.environment, environment)
            self.environment.update(environment)
        self.state = "idle"
        self.active_profile = None
        self.target_profile = None
        self.operation_id = None
        self.last_error = None
        self.operations = {}
        self.child = None
        self.task = None
        self.monitor = None
        self.busy = False
        self.closing = False
        self.lock = asyncio.Lock()

    def status(self, request_id=None):
        record = self.operations.get(request_id or self.operation_id)
        profile = self.profiles.get(self.active_profile)
        return {
            "manager_id": self.manager_id,
            "state": self.state, "active_profile": self.active_profile,
            "target_profile": self.target_profile, "operation_id": self.operation_id,
            "served_model_name": served_model_name(self.active_profile, profile) if profile else None,
            "profile_fingerprint": profile_fingerprint(profile) if profile else None,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(),
            "inference_port": self.port, "last_error": self.last_error,
            "environment": self.environment,
            "request_id": request_id or self.operation_id,
            "operation_state": record["state"] if record else None,
            "operation_action": record["action"] if record else None,
            "operation_profile": record["profile"] if record else None,
            "operation_error": record["error"] if record else None,
        }

    async def request(self, action: Literal["load", "unload"], request_id, profile=None):
        async with self.lock:
            if self.closing:
                raise HTTPException(503, "Manager is shutting down")
            previous = self.operations.get(request_id)
            if previous:
                if (previous["action"], previous["profile"]) != (action, profile):
                    raise HTTPException(409, "Request ID was already used for a different operation")
                return self.status(request_id)
            if action == "load" and profile not in self.profiles:
                raise HTTPException(404, "Unknown profile")
            if self.busy:
                raise HTTPException(409, "A model transition is already running")
            if len(self.operations) >= 10000:
                raise HTTPException(503, "Operation history is full; start a new manager explicitly")
            self.operation_id = request_id
            self.last_error = None
            self.target_profile = profile
            record = {"action": action, "profile": profile, "state": "stopping", "error": None}
            self.operations[request_id] = record
            if action == "load" and self.state == "ready" and self.active_profile == profile:
                if self.child is not None and self.child.process.poll() is None:
                    record["state"] = "ready"
                    return self.status(request_id)
            self.busy = True
            self.state = "stopping" if self.child else ("loading" if action == "load" else "idle")
            record["state"] = self.state
            self.task = asyncio.create_task(self._transition(action, profile, record))
            return self.status(request_id)

    async def _stop_owned(self):
        if self.child is None:
            return
        child = self.child
        for sig, timeout in ((signal.SIGTERM, self.stop_timeout), (signal.SIGKILL, self.kill_timeout)):
            if group_is_running(child.pgid):
                try:
                    os.killpg(child.pgid, sig)
                except ProcessLookupError:
                    pass
                except PermissionError as error:
                    raise RuntimeError("Cannot signal owned process group; replacement refused") from error
            deadline = time.monotonic() + timeout
            while group_is_running(child.pgid):
                child.process.poll()  # Reap the original parent independently of its workers.
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(0.05)
            child.process.poll()
            if not group_is_running(child.pgid):
                self.child = None
                return
        raise RuntimeError("Owned workers did not stop after TERM/KILL; replacement refused")

    def _launch(self, name):
        if sys.platform != "linux":
            raise RuntimeError("The serving lifecycle requires Linux process groups and /proc")
        # Do not mistake an unrelated listener for this child's readiness, and
        # never stop a process merely because it occupies the configured port.
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as available:
                available.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                available.bind((self.host, self.port))
        except OSError as error:
            raise RuntimeError("Inference address is unavailable; no unrelated process was stopped") from error
        profile = self.profiles[name]
        arguments = self.command_builder(name, profile, self.host, self.port)
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Unique, non-overwriting output; API callers cannot choose a file path.
        path = self.log_dir / f"vllm-{self.manager_id}-{len(self.operations):05d}.log"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as log:
            process = subprocess.Popen(
                arguments, shell=False, start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=child_environment(self.inference_key),
            )
        self.child = OwnedProcess(process, process.pid)

    def _http(self, method, path, payload=None, timeout=2):
        body = json.dumps(payload).encode() if payload is not None else None
        request = Request(
            f"http://{self.host}:{self.port}{path}", data=body, method=method,
            headers={"Authorization": f"Bearer {self.inference_key}", "Content-Type": "application/json"},
        )
        with build_opener(ProxyHandler({}), NoRedirects).open(request, timeout=timeout) as response:
            data = response.read(1024 * 1024)
            return json.loads(data) if data else {}

    async def _wait_ready(self, name):
        expected = served_model_name(name, self.profiles[name])
        deadline = time.monotonic() + self.load_timeout
        while time.monotonic() < deadline:
            if self.closing:
                raise RuntimeError("Manager is shutting down")
            if self.child.process.poll() is not None:
                raise RuntimeError("vLLM exited during startup; inspect its private log")
            try:
                await asyncio.to_thread(self._http, "GET", "/health")
                models = await asyncio.to_thread(self._http, "GET", "/v1/models")
                if {item.get("id") for item in models.get("data", [])} != {expected}:
                    raise ValueError("Expected model ID is not advertised")
                probe = {
                    "model": expected,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 1, **self.profiles[name]["sampling"],
                    "chat_template_kwargs": self.profiles[name].get("chat_template_kwargs", {}),
                }
                # First generation may compile/warm kernels after health is up.
                # A two-second health timeout is too short for this check.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                answer = await asyncio.to_thread(self._http, "POST", "/v1/chat/completions", probe,
                                                 min(30, remaining))
                if not answer.get("choices") or answer.get("model") != expected:
                    raise ValueError("Inference probe did not return the expected model")
                if self.child.process.poll() is None:
                    return
            except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError, TypeError):
                pass
            await asyncio.sleep(0.2)
        raise RuntimeError("Model readiness timed out; inspect its private log")

    async def _transition(self, action, name, record):
        try:
            self.active_profile = None
            await self._stop_owned()
            if self.closing:
                raise RuntimeError("Manager is shutting down")
            if action == "unload":
                self.state = record["state"] = "idle"
                self.target_profile = None
                return
            self.state = record["state"] = "loading"
            self._launch(name)
            await self._wait_ready(name)
            self.active_profile = name
            self.state = record["state"] = "ready"
        except Exception as error:
            # Exception text from Popen/HTTP can contain launch parameters. Only
            # our explicit lifecycle errors are safe to expose to the controller.
            self.last_error = str(error) if isinstance(error, RuntimeError) else f"Model transition failed ({type(error).__name__}); inspect its private log"
            try:
                await self._stop_owned()
            except RuntimeError as cleanup_error:
                self.last_error += f"; {cleanup_error}"
            self.active_profile = None
            self.state = record["state"] = "failed"
            record["error"] = self.last_error
        finally:
            self.busy = False

    async def watch_child(self):
        while not self.closing:
            await asyncio.sleep(0.2)
            async with self.lock:
                if self.busy or self.child is None or self.child.process.poll() is None:
                    continue
                self.busy = True
                self.state = "failed"
                self.active_profile = None
                self.last_error = "vLLM exited unexpectedly; inspect its private log"
            try:
                await self._stop_owned()
            except RuntimeError as error:
                self.last_error += f"; {error}"
            if self.operation_id:
                self.operations[self.operation_id].update(state="failed", error=self.last_error)
            self.busy = False

    async def shutdown(self):
        self.closing = True
        if self.task and not self.task.done():
            await self.task
        if self.monitor:
            await self.monitor
        await self._stop_owned()


def create_app(manager, manager_key):
    if hmac.compare_digest(manager_key.encode(), manager.inference_key.encode()):
        raise ValueError("Management and inference credentials must be different")

    @asynccontextmanager
    async def lifespan(app):
        manager.monitor = asyncio.create_task(manager.watch_child())
        try:
            yield
        finally:
            await manager.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def authenticate(authorization: str = Header(default="")):
        expected = f"Bearer {manager_key}".encode()
        if not hmac.compare_digest(authorization.encode(), expected):
            raise HTTPException(401, "Invalid management credential", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/health")
    async def health():
        return {"manager_alive": True}

    @app.get("/admin/profiles", dependencies=[Depends(authenticate)])
    async def profiles():
        return {"profiles": [
            {"name": name, "served_model_name": served_model_name(name, profile),
             "profile_fingerprint": profile_fingerprint(profile)}
            for name, profile in manager.profiles.items()
        ]}

    @app.get("/admin/status", dependencies=[Depends(authenticate)])
    async def status(request_id: str | None = None):
        if request_id and request_id not in manager.operations:
            raise HTTPException(404, "Unknown request ID")
        return manager.status(request_id)

    @app.post("/admin/load", status_code=202, dependencies=[Depends(authenticate)])
    async def load(request: LoadRequest):
        return await manager.request("load", request.request_id, request.profile)

    @app.post("/admin/unload", status_code=202, dependencies=[Depends(authenticate)])
    async def unload(request: UnloadRequest):
        return await manager.request("unload", request.request_id)

    return app


def check_environment(profiles, check_gpus=False):
    """Validate the installed CLI/parsers without downloading or loading weights.

    This intentionally does not construct ModelConfig or a tokenizer: gated
    checkpoint access, tokenizer compatibility and GPU capacity need a real load.
    """
    versions = {name: version(name) for name in ("vllm", "torch", "transformers", "fastapi", "uvicorn")}
    versions.update(python=platform.python_version(), sif_sha256=os.environ.get("MOLTSAFE_SIF_SHA256"))
    if versions["vllm"] != "0.32.0":
        raise RuntimeError("Expected reviewed vLLM 0.32.0; inspect the image before changing this check")
    from packaging.version import Version
    if any(profile["model"] == "Qwen/Qwen3.8-27B" for profile in profiles.values()):
        if Version(versions["transformers"]) < Version("5.8.0"):
            raise RuntimeError("The Qwen3.8 profile requires Transformers >= 5.8.0; no packages were changed")
    # Registration imports must not fetch files while checking installed code.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    with redirect_stdout(sys.stderr):
        from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
        from vllm.reasoning import ReasoningParserManager
        from vllm.tool_parsers import ToolParserManager
        from vllm.utils.argparse_utils import FlexibleArgumentParser
        parser = make_arg_parser(FlexibleArgumentParser())
        for name, profile in profiles.items():
            args = parser.parse_args(vllm_args(name, profile, "127.0.0.1", 8882)[3:])
            validate_parsed_serve_args(args)
            for field, lookup in (
                ("reasoning_parser", ReasoningParserManager.get_reasoning_parser),
                ("tool_call_parser", ToolParserManager.get_tool_parser),
            ):
                if profile["engine"].get(field):
                    lookup(profile["engine"][field])
            if args.tool_server is not None or args.trust_remote_code or args.enable_lora:
                raise RuntimeError("Unexpected tool execution, remote code or LoRA configuration")
        if check_gpus:
            import torch
            visible = torch.cuda.device_count()
            required = max(profile["engine"]["tensor_parallel_size"] for profile in profiles.values())
            if visible < required:
                raise RuntimeError(f"SLURM-visible CUDA devices ({visible}) are fewer than profile tensor parallelism ({required})")
            versions["visible_cuda_devices"] = visible
            versions["cuda_runtime"] = torch.version.cuda
            driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=10, check=True)
            versions["driver_versions"] = sorted(set(driver.stdout.split()))
            versions["gpus"] = [{"name": torch.cuda.get_device_properties(i).name,
                                 "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory,
                                 "compute_capability": list(torch.cuda.get_device_capability(i))}
                                for i in range(visible)]
    versions["validated_profiles"] = {
        name: {"profile_fingerprint": profile_fingerprint(profile),
               "served_model_name": served_model_name(name, profile)}
        for name, profile in profiles.items()
    }
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--host", help="Allocated node's reachable interface IPv4 address")
    parser.add_argument("--port", type=int, default=8881)
    parser.add_argument("--inference-port", type=int, default=8882)
    parser.add_argument("--manager-key-file", type=Path)
    parser.add_argument("--inference-key-file", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--check-environment", action="store_true", help="Check installed CLI and parsers, then exit; no model weights are loaded")
    parser.add_argument("--check-gpus", action="store_true", help="Also check visible GPU count during environment validation")
    parser.add_argument("--environment-file", type=Path,
                        help="Private startup preflight JSON, included in status/run provenance (not a control channel)")
    parser.add_argument("--load-timeout", type=float, default=1800)
    parser.add_argument("--stop-timeout", type=float, default=30)
    args = parser.parse_args()
    profiles = load_profiles(args.profiles)
    if args.check_environment:
        print(json.dumps(check_environment(profiles, args.check_gpus), sort_keys=True, indent=2))
        return
    if args.check_gpus:
        parser.error("--check-gpus is only valid with --check-environment")
    if not all((args.host, args.manager_key_file, args.inference_key_file, args.log_dir)):
        parser.error("Serving requires --host, --manager-key-file, --inference-key-file and --log-dir")
    if sys.platform != "linux":
        parser.error("Run the manager on Linux; Windows may run the trusted client only")
    if args.port == args.inference_port or not all(1 <= port <= 65535 for port in (args.port, args.inference_port)):
        parser.error("Manager and inference ports must be distinct valid TCP ports")
    os.umask(0o077)
    environment = None
    if args.environment_file:
        environment = json.loads(args.environment_file.read_text(encoding="utf-8"))
    elif os.environ.get("SLURM_JOB_ID"):
        parser.error("SLURM serving requires --environment-file from the startup preflight")
    try:
        manager = Manager(
            profiles, read_key(args.inference_key_file), args.host,
            args.inference_port, args.log_dir, args.load_timeout, args.stop_timeout,
            environment=environment,
        )
    except ValueError as error:
        parser.error(str(error))
    app = create_app(manager, read_key(args.manager_key_file))
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
