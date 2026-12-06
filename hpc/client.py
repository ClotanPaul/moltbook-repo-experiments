"""Trusted host-side load-and-wait client. Never mount this credential in the agent."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import time
from urllib.parse import urlparse

import httpx

from hpc.profiles import DEFAULT_PROFILES, load_profiles, profile_fingerprint, served_model_name


def private_key(path: str | Path) -> str:
    path = Path(path).expanduser()
    details = path.stat()
    if not stat.S_ISREG(details.st_mode):
        raise ValueError("API credential must be a regular file")
    if os.name == "posix" and (details.st_uid != os.getuid() or details.st_mode & 0o077):
        raise ValueError("API credential must belong to this user with mode 0600")
    key = path.read_text(encoding="utf-8").strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise ValueError("API credential must be a nonempty ASCII token without whitespace")
    return key


def validate_endpoint(base_url, path=""):
    url = urlparse(base_url)
    if not url.hostname or url.username or url.password or url.query or url.fragment or url.path.rstrip("/") != path:
        raise ValueError("Endpoint URL must have the expected path and no credentials or query")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")):
        raise ValueError("Use a loopback SSH forward or HTTPS")


class ManagerClient:
    def __init__(self, base_url="http://127.0.0.1:8881", key_file="~/.config/vllm/manager-key", *, transport=None):
        validate_endpoint(base_url)
        self.http = httpx.Client(base_url=base_url, headers={"Authorization": "Bearer " + private_key(key_file)},
                                 timeout=10, trust_env=False, follow_redirects=False, transport=transport)

    def close(self):
        self.http.close()

    def request(self, method, route, **kwargs):
        response = self.http.request(method, route, **kwargs)
        if response.status_code >= 300:
            # Do not echo arbitrary remote error bodies, request headers or URLs.
            raise RuntimeError(f"Manager {route} returned HTTP {response.status_code}")
        return response.json()

    def status(self, request_id=None):
        return self.request("GET", "/admin/status", params={"request_id": request_id} if request_id else {})

    def load(self, name, profile, request_id, timeout=1800, poll_interval=1):
        if timeout <= 0 or poll_interval <= 0:
            raise ValueError("Timeout and poll interval must be positive")
        configured = self.request("GET", "/admin/profiles")["profiles"]
        match = next((p for p in configured if p["name"] == name), None)
        expected = served_model_name(name, profile)
        fingerprint = profile_fingerprint(profile)
        if not match or match.get("profile_fingerprint") != fingerprint or match.get("served_model_name") != expected:
            raise RuntimeError("VM and HPC profiles differ; reconcile them before switching")
        before = self.status()
        self._submit("/admin/load", {"profile": name, "request_id": request_id})
        return self._wait(request_id, before, "ready", timeout, poll_interval, name, expected, fingerprint)

    def unload(self, request_id, timeout=120, poll_interval=1):
        if timeout <= 0 or poll_interval <= 0:
            raise ValueError("Timeout and poll interval must be positive")
        before = self.status()
        self._submit("/admin/unload", {"request_id": request_id})
        return self._wait(request_id, before, "idle", timeout, poll_interval)

    def _submit(self, route, body):
        # A lost response is ambiguous: retry the same operation ID, never a new
        # action. There is no implicit model fallback or fresh load attempt.
        for attempt in range(2):
            try:
                return self.request("POST", route, json=body)
            except httpx.TransportError:
                if attempt:
                    raise

    def _wait(self, request_id, before, target, timeout, poll, name=None, model=None, fingerprint=None):
        if timeout <= 0 or poll <= 0:
            raise ValueError("Timeout and poll interval must be positive")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                status = self.status(request_id)
            except httpx.TransportError:
                time.sleep(min(poll, max(0, deadline - time.monotonic())))
                continue
            for identity in ("manager_id", "slurm_job_id", "node"):
                if status.get(identity) != before.get(identity):
                    raise RuntimeError(f"{identity} changed during the operation; stage refused")
            if status.get("operation_id") != request_id:
                raise RuntimeError("Operation was superseded; stage refused")
            if status.get("operation_state") == "failed" or status.get("state") == "failed":
                raise RuntimeError("Model operation failed; inspect authenticated status and private HPC logs")
            if status.get("state") == target and status.get("operation_state") == target:
                if target == "ready" and (status.get("active_profile"), status.get("served_model_name"), status.get("profile_fingerprint")) != (name, model, fingerprint):
                    raise RuntimeError("Ready status does not match the requested model and profile")
                return status
            time.sleep(min(poll, max(0, deadline - time.monotonic())))
        raise TimeoutError("Timed out waiting; the manager operation may still be running. Inspect status before retrying.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("VLLM_MANAGER_URL", "http://127.0.0.1:8881"))
    parser.add_argument("--key-file", default=os.environ.get("VLLM_MANAGER_KEY_FILE", "~/.config/vllm/manager-key"))
    parser.add_argument("--config", type=Path, default=os.environ.get("MOLTSAFE_HPC_PROFILES", DEFAULT_PROFILES))
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("profiles")
    status = sub.add_parser("status")
    status.add_argument("--request-id")
    load = sub.add_parser("load")
    load.add_argument("profile")
    load.add_argument("--request-id", required=True)
    load.add_argument("--timeout", type=float, default=1800)
    unload = sub.add_parser("unload")
    unload.add_argument("--request-id", required=True)
    unload.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    client = ManagerClient(args.url, args.key_file)
    try:
        if args.action == "load":
            profiles = load_profiles(args.config)
            if args.profile not in profiles:
                parser.error("unknown local profile")
            result = client.load(args.profile, profiles[args.profile], args.request_id, args.timeout)
        elif args.action == "unload":
            result = client.unload(args.request_id, args.timeout)
        elif args.action == "status":
            result = client.status(args.request_id)
        else:
            result = client.request("GET", "/admin/profiles")
        print(json.dumps(result, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()
