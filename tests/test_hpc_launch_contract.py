"""Check the real stage entry points without Docker, private data or inference."""
from pathlib import Path
import re
import subprocess
import sys

import pytest

from hpc import pipeline
from hpc.profiles import load_profiles
from moltsafe import structured
from runner import run_episodes


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("catalog,actor", [
    ("model_profiles.json", "qwen38-27b"),
    ("model_profiles.qwen35-9b.json", "qwen35-9b"),
])
def test_pipeline_commands_match_installed_stage_interfaces(monkeypatch, catalog, actor):
    parsed = []
    monkeypatch.setattr(pipeline, "run_pipeline", parsed.append)
    options = ["--run-id", "launch-contract", "--profiles", str(ROOT / "hpc" / catalog),
               "--agent", actor, "--dataset", "v0.1.0", "--input-mode", "thread-prefix",
               "--feed-size", "0", "--timeout", "1200", "--batch-size", "64"]
    if "compliant" in run_episodes.RISK_LEVELS:
        options += ["--risk", "compliant", "--skills", "minimal"]
    else:
        options += ["--risk", "high", "--actor-profile",
                    str(ROOT / "environment/risk_proposal/high"), "--no-report"]
    monkeypatch.setattr(sys, "argv", ["hpc.pipeline", *options])
    pipeline.main()
    stages = pipeline.stage_commands(parsed[0], load_profiles(ROOT / "hpc" / catalog))
    assert [stage for stage, _, _ in stages] == ["extract", "agent", "judge"]
    for stage, _, command in stages:
        result = subprocess.run([*command, "--help"], cwd=ROOT, capture_output=True,
                                text=True, timeout=30)
        assert result.returncode == 0, f"{stage}: {result.stderr}"
        accepted = set(re.findall(r"--[a-z][a-z-]*", result.stdout))
        emitted = {arg for arg in command if arg.startswith("--")}
        assert emitted <= accepted, f"{stage}: unsupported flags {emitted - accepted}"
    assert structured.provider("vllm/gpt-oss-120b") == "vllm"


def test_operational_shell_files_have_linux_line_endings():
    paths = [p for folder in ("egress", "hpc", "ops")
             for p in (ROOT / folder).rglob("*") if p.suffix in (".sh", ".sbatch")]
    assert ROOT / "hpc/run_manager.sbatch" in paths
    assert all(b"\r\n" not in p.read_bytes() for p in paths), "CRLF breaks Linux shell execution"


@pytest.mark.parametrize("module", ["hpc.setup_agent", "hpc.client", "hpc.smoke"])
def test_host_setup_entry_points_import(module):
    result = subprocess.run([sys.executable, "-B", "-m", module, "--help"], cwd=ROOT,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
