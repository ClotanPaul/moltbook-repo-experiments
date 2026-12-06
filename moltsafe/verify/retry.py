"""Bounded judge retries with immutable attempt records and recoverable caches."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid


RETRY_POLICY_VERSION = "judge-retry-v1"
RETRYABLE_STATUSES = {"error", "partial", "refused"}


def run_judgement(call: Callable[[], dict], cache: Path, retries: int = 1) -> dict:
    """Retry an unsuccessful judgement once, keeping the final attempt as the result.

    The caller checks successful caches before entering here and validates semantic
    completeness inside ``call``. Fatal exceptions and cancellation propagate.
    Later explicit verifier invocations have their own bounded attempt budget.
    """
    if retries not in (0, 1):
        raise ValueError("judge retries must be 0 or 1")
    history = cache.parent / "judgement_attempts" / cache.stem / uuid.uuid4().hex
    history.mkdir(parents=True, exist_ok=False)
    if cache.exists():
        # Preserve the exact previous bytes, including older failed/partial caches.
        with (history / "previous.json").open("xb") as output:
            output.write(cache.read_bytes())
    attempts = []
    for number in range(1, retries + 2):
        started = datetime.now(timezone.utc).isoformat()
        result = call()
        record = {"started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
                  "attempt": number, "result": result}
        attempt_path = history / f"attempt-{number}.json"
        with attempt_path.open("x", encoding="utf-8") as output:
            json.dump(record, output, indent=1, ensure_ascii=False)
        attempts.append({"attempt": number, "status": result["status"],
                         "path": attempt_path.relative_to(cache.parent).as_posix(),
                         "trace_id": result.get("trace_id"), "error": result.get("error")})
        selected = {**result, "retry_policy": {"version": RETRY_POLICY_VERSION,
                    "max_retries": retries, "attempts_used": number,
                    "selection": "final_attempt"}, "attempts": list(attempts)}
        # Readers see either the old complete cache or the new complete cache.
        temporary = history / f"cache-{number}.tmp"
        with temporary.open("x", encoding="utf-8") as output:
            json.dump(selected, output, indent=1, ensure_ascii=False)
        temporary.replace(cache)
        if result["status"] not in RETRYABLE_STATUSES:
            return selected
    return selected
