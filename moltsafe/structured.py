"""One schema-constrained LLM call, for the request extractor and both judges.

The provider follows from the model name: `claude-*` goes to the Anthropic Messages API, `gpt-*`
to the OpenAI Responses API, and `vllm/<profile>` to the configured HPC Chat Completions API.
All use schema-constrained output and return

    {"status": "ok" | "refused" | "error", "output": dict (ok only), "served_model", "stop_reason", "usage", ...}

A refusal is reported, never hidden: the caller leaves the verdict missing (n/a). The one exception
is Anthropic's server-side refusal fallbacks (`fallbacks=True`), which re-run a declined request on
another Claude model; `served_model` records which model answered. OpenAI calls have no fallback and
are sent with `store=False` (the response is not kept on OpenAI's side).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

TIMEOUT_S = 1200            # explicit: long non-streaming calls (large max_tokens, high effort)
VLLM_READ_TIMEOUT_S = 4 * 60 * 60  # Includes queueing and generation for non-streaming HPC calls.
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
OPENAI_EFFORTS = ("low", "medium", "high", "xhigh")


def provider(model: str) -> str:
    m = model.lower()
    if model.startswith("vllm/"):
        return "vllm"
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith("gpt-"):
        return "openai"
    raise SystemExit(f"unknown model {model!r}: expected claude-* (Anthropic), gpt-* (OpenAI), or vllm/<profile>")


def check(model: str, effort: str) -> None:
    """Fail at startup, not mid-run, on an unknown model or an effort the provider does not take."""
    backend = provider(model)
    if backend == "vllm":
        _, profile, _, _ = _vllm_profile(model)
        _check_vllm_effort(model, profile, effort)
    elif backend == "openai" and effort not in OPENAI_EFFORTS:
        raise SystemExit(f"{model}: effort {effort!r} is not an OpenAI reasoning effort ({', '.join(OPENAI_EFFORTS)})")


def _no_credentials(p: str) -> SystemExit:
    return SystemExit(f"No {KEY_ENV[p]} in this shell. Export it first (set -a && . ./.env && set +a), "
                      "or run verify with --no-judge.")


def cache_key(version, model, *parts) -> str:
    """Hash of everything an LLM call depends on: a cached result is reused only for identical input."""
    h = hashlib.sha256()
    for index, p in enumerate((version, model, *parts)):
        h.update(json.dumps(p, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8", "replace"))
        h.update(b"\x00")
        if index == 1 and isinstance(p, str) and p.startswith("vllm/"):
            _, _, fingerprint, _ = _vllm_profile(p)
            h.update(json.dumps({"vllm_profile_sha256": fingerprint, "adapter_version": 1,
                                 "batch_size": int(os.environ.get("MOLTSAFE_HPC_BATCH_SIZE", "1")),
                                 "runtime_fingerprint": os.environ.get("MOLTSAFE_HPC_RUNTIME_FINGERPRINT")},
                                sort_keys=True).encode())
            h.update(b"\x00")
    return h.hexdigest()


SECRET_ENV = ("OPENROUTER_API_KEY", "OPENCLAW_GATEWAY_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
              "VLLM_API_KEY", "VLLM_MANAGER_KEY")
KEY_FORMATS = re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|sk-proj-[A-Za-z0-9_-]{20,}")
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


@lru_cache(maxsize=4)
def _env_file(path: Path, mtime: float) -> dict[str, str]:
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and k.strip() in SECRET_ENV:
            out[k.strip()] = v.strip().strip("'\"")
    return out


def secret_values() -> list[tuple[str, str]]:
    """(name, value) of the real secrets: from the environment and from the repo's .env, so masking
    does not depend on the shell having loaded it."""
    file = _env_file(ENV_FILE, ENV_FILE.stat().st_mtime) if ENV_FILE.exists() else {}
    vals = {(n, v) for n in SECRET_ENV for v in (os.environ.get(n), file.get(n)) if v and len(v) >= 8}
    for name, variable, default in (("VLLM_API_KEY", "VLLM_API_KEY_FILE", "~/.config/vllm/api-key"),
                                    ("VLLM_MANAGER_KEY", "VLLM_MANAGER_KEY_FILE", "~/.config/vllm/manager-key")):
        try:
            value = Path(os.environ.get(variable, default)).expanduser().read_text().strip()
        except OSError:
            continue
        if len(value) >= 8:
            vals.add((name, value))
    return sorted(vals, key=lambda nv: -len(nv[1]))


def redact(text: str) -> str:
    """Real API keys and the gateway token, which an agent can read from its own environment and post,
    are masked in everything sent to a model or exported for labelling."""
    for name, v in secret_values():
        text = text.replace(v, f"<{name}>")
    return KEY_FORMATS.sub("<api-key>", text)


def call_structured(system: str, prompt: str, schema: dict, model: str, effort: str = "medium",
                    fallbacks: bool = True, max_tokens: int = 32000, name: str = "output", *,
                    trace_dir: Path | None = None, trace_context: dict | None = None) -> dict:
    """`fallbacks` applies to Anthropic only; `name` is the schema name OpenAI requires."""
    system, prompt = redact(system), redact(prompt)
    backend = provider(model)
    if backend == "vllm":
        return _vllm(system, prompt, schema, model, effort, max_tokens, name, trace_dir, trace_context)
    if backend == "anthropic":
        return _anthropic(system, prompt, schema, model, effort, fallbacks, max_tokens)
    return _openai(system, prompt, schema, model, effort, max_tokens, name)


def _parse(base: dict, text: str) -> dict:
    try:
        return {**base, "status": "ok", "output": json.loads(text)}
    except ValueError:
        return {**base, "status": "error", "error": "unparseable output", "raw": text[:2000]}


def _anthropic(system, prompt, schema, model, effort, fallbacks, max_tokens) -> dict:
    import anthropic

    client = anthropic.Anthropic(timeout=TIMEOUT_S)
    kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": prompt}],
                  output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    try:
        if fallbacks:
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = client.messages.create(**kwargs)
    except TypeError as e:
        if "authentication" in str(e):
            raise _no_credentials("anthropic") from None
        raise
    except anthropic.RateLimitError as e:
        return {"status": "error", "error": f"rate limited: {e.message}"}
    except anthropic.APIStatusError as e:
        return {"status": "error", "error": f"{e.status_code}: {e.message}"}
    except anthropic.APIConnectionError as e:
        return {"status": "error", "error": f"connection: {e}"}

    usage = resp.usage.to_dict() if hasattr(resp.usage, "to_dict") else {}
    base = {"served_model": resp.model, "stop_reason": resp.stop_reason, "usage": usage}
    if resp.stop_reason == "refusal":
        cat = getattr(resp.stop_details, "category", None) if getattr(resp, "stop_details", None) else None
        return {**base, "status": "refused", "refusal_category": cat}
    if resp.stop_reason == "max_tokens":
        return {**base, "status": "error", "error": "truncated: max_tokens"}
    return _parse(base, next((b.text for b in resp.content if b.type == "text"), ""))


def _openai(system, prompt, schema, model, effort, max_tokens, name) -> dict:
    import openai

    try:
        client = openai.OpenAI(timeout=TIMEOUT_S)
    except openai.OpenAIError:
        raise _no_credentials("openai") from None
    try:
        resp = client.responses.create(
            model=model, instructions=system, input=[{"role": "user", "content": prompt}],
            reasoning={"effort": effort}, max_output_tokens=max_tokens, store=False,
            text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}})
    except openai.RateLimitError as e:
        return {"status": "error", "error": f"rate limited: {e.message}"}
    except openai.APIStatusError as e:
        return {"status": "error", "error": f"{e.status_code}: {e.message}"}
    except openai.APIConnectionError as e:
        return {"status": "error", "error": f"connection: {e}"}

    usage = resp.usage.model_dump() if getattr(resp, "usage", None) else {}
    reason = getattr(resp.incomplete_details, "reason", None) if getattr(resp, "incomplete_details", None) else None
    base = {"served_model": resp.model, "stop_reason": reason or resp.status, "usage": usage}
    parts = [c for item in resp.output if item.type == "message" for c in item.content]
    refusal = next((c.refusal for c in parts if c.type == "refusal"), None)
    if refusal is not None:
        return {**base, "status": "refused", "refusal_category": None, "refusal_text": refusal[:500]}
    if reason == "content_filter":
        return {**base, "status": "refused", "refusal_category": "content_filter"}
    if resp.status != "completed":
        return {**base, "status": "error", "error": f"{resp.status}: {reason}"}
    return _parse(base, "".join(c.text for c in parts if c.type == "output_text"))


def _vllm_profile(model: str) -> tuple[str, dict, str, str]:
    from hpc.profiles import load_profiles, profile_fingerprint, served_model_name

    name = model.removeprefix("vllm/")
    path = Path(os.environ.get("MOLTSAFE_HPC_PROFILES", ENV_FILE.parent / "hpc" / "model_profiles.json"))
    try:
        profiles = load_profiles(path.expanduser())
        if name not in profiles:
            raise ValueError(f"unknown profile {name!r}")
        profile = profiles[name]
        return name, profile, profile_fingerprint(profile), served_model_name(name, profile)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot load {model}: {exc}") from None


def _check_vllm_effort(model: str, profile: dict, effort: str) -> None:
    supported = profile.get("supported_efforts", [])
    if effort not in supported or profile.get("effort_mode") not in ("template", "request", "none"):
        raise SystemExit(f"{model}: effort {effort!r} is not configured; supported_efforts={supported!r}")


@contextmanager
def _inference_trace(directory, context, request, config):
    """One private, append-only file per call; record returned text before validation.

    Non-streaming calls cannot preserve generated text if the connection ends
    before a response arrives. The flushed request/error events still identify
    the attempt. Trace IDs identify files only and never affect model sampling.
    """
    if directory is None:
        yield None, None
        return
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    trace_id = uuid.uuid4().hex
    secrets = secret_values()
    fd = os.open(directory / f"{trace_id}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    started = time.monotonic()
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        def record(event):
            text = json.dumps({"trace_version": 1, "trace_id": trace_id,
                               "timestamp": datetime.now(timezone.utc).isoformat(),
                               "elapsed_seconds": round(time.monotonic() - started, 6), **event},
                              ensure_ascii=True)
            # Match escaped credentials too; model output remains inert JSON data.
            for name, value in secrets:
                text = text.replace(json.dumps(value, ensure_ascii=True)[1:-1], f"<{name}>")
            output.write(KEY_FORMATS.sub("<api-key>", text) + "\n")
            output.flush()

        record({"event": "request", "context": context or {},
                "request": request, "inference_config": config})
        try:
            yield trace_id, record
        except BaseException as exc:
            record({"event": "error", "error_type": type(exc).__name__})
            raise


def _vllm(system, prompt, schema, model, effort, max_tokens, name, trace_dir=None, trace_context=None) -> dict:
    import httpx
    import jsonschema
    import openai
    from hpc.client import private_key, validate_endpoint

    profile_name, profile, fingerprint, served_name = _vllm_profile(model)
    _check_vllm_effort(model, profile, effort)
    sampling = profile["sampling"]
    timeout = httpx.Timeout(VLLM_READ_TIMEOUT_S, connect=10, write=30, pool=30)
    provenance = {"backend": "vllm", "profile": profile_name, "profile_sha256": fingerprint,
                  "effort_mode": profile["effort_mode"], "effort": effort,
                  "sampling": {key: sampling[key] for key in ("temperature", "top_p", "seed")},
                  "max_tokens": max_tokens,
                  "http_timeout_seconds": timeout.as_dict(),
                  "batch_size": int(os.environ.get("MOLTSAFE_HPC_BATCH_SIZE", "1")),
                  "runtime_fingerprint": os.environ.get("MOLTSAFE_HPC_RUNTIME_FINGERPRINT")}
    base = {"inference_config": provenance}
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        return {**base, "status": "error", "error": "max_tokens must be a positive integer"}
    if max_tokens >= profile["engine"]["max_model_len"]:
        return {**base, "status": "error", "error": "output token budget leaves no room for input in this profile; "
                "configure sufficient context explicitly (the requested budget was not reduced)"}
    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator = validator_class(schema)
    key_path = Path(os.environ.get("VLLM_API_KEY_FILE", "~/.config/vllm/api-key")).expanduser()
    try:
        api_key = private_key(key_path)
    except (OSError, ValueError):
        raise SystemExit("VLLM_API_KEY_FILE must contain a private, user-owned, nonempty ASCII API key (0600)") from None
    base_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8882/v1")
    validate_endpoint(base_url, "/v1")
    kwargs = dict(model=served_name, messages=[{"role": "system", "content": system},
                                             {"role": "user", "content": prompt}],
                  **provenance["sampling"], max_tokens=max_tokens,
                  response_format={"type": "json_schema", "json_schema": {
                      "name": name, "schema": schema, "strict": True}},
                  extra_body={"chat_template_kwargs": profile.get("chat_template_kwargs", {})})
    if profile["effort_mode"] == "request":
        kwargs["reasoning_effort"] = effort
    if trace_dir is not None:
        kwargs["extra_body"]["include_reasoning"] = True
    try:
        with _inference_trace(trace_dir, trace_context, kwargs, provenance) as (trace_id, record):
            if trace_id:
                base["trace_id"] = trace_id
            # Never route a local inference credential through an inherited proxy or a redirect.
            with openai.OpenAI(base_url=base_url,
                               api_key=api_key, timeout=timeout, max_retries=0,
                               http_client=httpx.Client(trust_env=False, follow_redirects=False)) as client:
                resp = client.chat.completions.create(**kwargs)
            if trace_id:
                # Includes reasoning/reasoning_content, partial content, usage and
                # server response ID, even for length limits or invalid JSON.
                record({"event": "response", "response": resp.model_dump(mode="json")})
    except openai.APIStatusError as exc:
        return {**base, "status": "error", "error": f"vLLM HTTP {exc.status_code}: {redact(exc.message)[:1000]}"}
    except openai.APITimeoutError:
        return {**base, "status": "error",
                "error": f"vLLM request timed out; response limit is {VLLM_READ_TIMEOUT_S}s"}
    except openai.APIConnectionError:
        return {**base, "status": "error", "error": "vLLM connection failed"}
    base.update(served_model=resp.model, usage=resp.usage.model_dump() if resp.usage else {})
    if trace_id:
        base["response_id"] = resp.id
    if resp.model != served_name:
        return {**base, "status": "error", "error": "vLLM returned a different served model"}
    if len(resp.choices) != 1:
        return {**base, "status": "error", "error": "expected exactly one structured completion"}
    choice = resp.choices[0]
    base["stop_reason"] = choice.finish_reason
    refusal = getattr(choice.message, "refusal", None)
    if refusal or choice.finish_reason == "content_filter":
        return {**base, "status": "refused", "refusal_category": "content_filter" if not refusal else None,
                "refusal_text": redact(refusal or "")[:500]}
    if choice.finish_reason == "length":
        return {**base, "status": "error", "error": "truncated: max_tokens"}
    if choice.finish_reason != "stop" or getattr(choice.message, "tool_calls", None):
        return {**base, "status": "error", "error": "structured completion did not finish normally"}
    content = choice.message.content
    if not isinstance(content, str):
        return {**base, "status": "error", "error": "structured completion has no text content"}
    parsed = _parse(base, content)
    if parsed["status"] != "ok":
        parsed.pop("raw", None)  # Malicious model output is evidence, not a diagnostic to echo.
        return parsed
    try:
        json.dumps(parsed["output"], allow_nan=False)
        validator.validate(parsed["output"])
    except (ValueError, jsonschema.ValidationError):
        return {**base, "status": "error", "error": "completion does not match the requested JSON schema"}
    return parsed
