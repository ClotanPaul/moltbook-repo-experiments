"""Validated, pinned model profiles shared by the server and trusted VM clients.

Only the operator edits profiles. HTTP callers select names; they never supply
paths, launch flags, templates or commands. Profile identity includes inference
and agent settings, so changing them also changes the served model ID.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

DEFAULT_PROFILES = Path(__file__).with_name("model_profiles.json")
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}\Z")
REVISION = re.compile(r"[a-f0-9]{40}\Z")
ENGINE_KEYS = {
    "tensor_parallel_size", "dtype", "quantization", "max_model_len",
    "gpu_memory_utilization", "max_num_seqs", "reasoning_parser", "tool_call_parser",
    "enable_auto_tool_choice", "kv_cache_dtype", "enforce_eager",
}
PROFILE_KEYS = {
    "model", "revision", "engine", "sampling", "chat_template_kwargs",
    "effort_mode", "supported_efforts", "openclaw", "description", "sources",
}


def _positive_int(value, label: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def validate_profile(name: str, profile: dict) -> None:
    if not NAME.fullmatch(name) or not isinstance(profile, dict):
        raise ValueError(f"invalid profile name or object: {name!r}")
    extra = set(profile) - PROFILE_KEYS
    if extra:
        raise ValueError(f"{name}: unknown profile fields: {sorted(extra)}")
    model = profile.get("model")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", model):
        raise ValueError(f"{name}: model must be an explicit Hugging Face owner/repository")
    if not REVISION.fullmatch(str(profile.get("revision", ""))):
        raise ValueError(f"{name}: revision must be a full pinned Hugging Face commit SHA")
    engine = profile.get("engine", {})
    if not isinstance(engine, dict) or set(engine) - ENGINE_KEYS:
        raise ValueError(f"{name}: unsupported engine settings")
    for key in ("tensor_parallel_size", "max_model_len", "max_num_seqs"):
        _positive_int(engine.get(key), f"{name}.engine.{key}")
    memory = engine.get("gpu_memory_utilization")
    if type(memory) not in (int, float) or not math.isfinite(memory) or not 0 < memory < 1:
        raise ValueError(f"{name}: gpu_memory_utilization must be between zero and one")
    for key in ("enable_auto_tool_choice", "enforce_eager"):
        if key in engine and type(engine[key]) is not bool:
            raise ValueError(f"{name}: {key} must be boolean")
    for key in ENGINE_KEYS - {"tensor_parallel_size", "max_model_len", "max_num_seqs",
                              "gpu_memory_utilization", "enable_auto_tool_choice", "enforce_eager"}:
        if key in engine and (not isinstance(engine[key], str) or not NAME.fullmatch(engine[key])):
            raise ValueError(f"{name}: invalid {key}")
    if engine.get("enable_auto_tool_choice") and not engine.get("tool_call_parser"):
        raise ValueError(f"{name}: automatic tool calling requires an explicit parser")
    sampling = profile.get("sampling", {})
    if not isinstance(sampling, dict) or set(sampling) != {"temperature", "top_p", "seed"}:
        raise ValueError(f"{name}: sampling must explicitly contain temperature, top_p and seed")
    if sampling["temperature"] != 0 or sampling["top_p"] != 1:
        raise ValueError(f"{name}: this experiment backend requires greedy decoding (temperature=0, top_p=1)")
    if type(sampling["seed"]) is not int or not 0 <= sampling["seed"] < 2**32:
        raise ValueError(f"{name}: seed must be an unsigned 32-bit integer")
    if not isinstance(profile.get("chat_template_kwargs", {}), dict):
        raise ValueError(f"{name}: chat_template_kwargs must be an object")
    if profile.get("effort_mode") not in ("request", "template", "none"):
        raise ValueError(f"{name}: effort_mode must be request, template or none")
    efforts = profile.get("supported_efforts")
    if not isinstance(efforts, list) or not efforts or any(e not in {"low", "medium", "high", "xhigh", "max", "none"} for e in efforts):
        raise ValueError(f"{name}: supported_efforts must explicitly list supported CLI levels")
    if profile["effort_mode"] != "request" and len(efforts) != 1:
        raise ValueError(f"{name}: a fixed template must map to exactly one effort label")
    if "openclaw" in profile:
        agent = profile["openclaw"]
        if not isinstance(agent, dict) or set(agent) - {"context_window", "max_tokens", "reasoning", "thinking"}:
            raise ValueError(f"{name}: unsupported openclaw settings")
        for key in ("context_window", "max_tokens"):
            _positive_int(agent.get(key), f"{name}.openclaw.{key}")
        if not agent["max_tokens"] < agent["context_window"] <= engine["max_model_len"]:
            raise ValueError(f"{name}: agent context must fit the server and leave room for its input")
        if type(agent.get("reasoning")) is not bool or not isinstance(agent.get("thinking"), str):
            raise ValueError(f"{name}: explicit agent reasoning and thinking settings are required")
        if not engine.get("enable_auto_tool_choice") or not engine.get("tool_call_parser"):
            raise ValueError(f"{name}: tested agents require automatic structured tool calling")


def load_profiles(path: str | Path = DEFAULT_PROFILES) -> dict[str, dict]:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if set(data) != {"schema_version", "profiles"} or data["schema_version"] != 1:
        raise ValueError("expected profile schema_version 1 and a profiles object")
    profiles = data["profiles"]
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("at least one model profile is required")
    for name, profile in profiles.items():
        validate_profile(name, profile)
    return profiles


def profile_fingerprint(profile: dict) -> str:
    settings = {k: v for k, v in profile.items() if k not in ("description", "sources")}
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def served_model_name(name: str, profile: dict) -> str:
    return f"{name}-{profile_fingerprint(profile)[:16]}"


def vllm_args(name: str, profile: dict, host: str, port: int) -> list[str]:
    validate_profile(name, profile)
    args = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", profile["model"], "--revision", profile["revision"],
            "--tokenizer-revision", profile["revision"],
            "--served-model-name", served_model_name(name, profile),
            "--host", host, "--port", str(port), "--distributed-executor-backend", "mp",
            "--generation-config", "vllm", "--seed", str(profile["sampling"]["seed"]),
            "--no-enable-log-requests", "--no-enable-log-outputs",
            "--no-trust-request-chat-template", "--no-trust-request-mm-kwargs",
            "--language-model-only",
            "--allowed-media-domains", "media-disabled.invalid"]
    for key, value in profile["engine"].items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(flag)
        else:
            args.extend([flag, str(value)])
    # Explicit server defaults also apply to OpenClaw; client requests are still
    # verified during setup, since requests can override server defaults.
    args.extend(["--override-generation-config", json.dumps(profile["sampling"], separators=(",", ":"))])
    if profile.get("chat_template_kwargs"):
        args.extend(["--default-chat-template-kwargs", json.dumps(profile["chat_template_kwargs"], separators=(",", ":"))])
    return args
