"""Inspect the three proposed conditions without running Docker or inference."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SHELL = shutil.which("sh")
pytestmark = pytest.mark.skipif(SHELL is None, reason="A POSIX shell is required for launcher checks")


@pytest.fixture
def launcher_root(tmp_path):
    (tmp_path / "hpc").mkdir()
    (tmp_path / "hpc/pipeline.py").write_text("# Synthetic; never executed.\n")
    (tmp_path / "environment/risk_proposal").mkdir(parents=True)
    script = tmp_path / "hpc/run_risk_proposal.sh"
    script.write_bytes((ROOT / "hpc/run_risk_proposal.sh").read_bytes())
    return tmp_path


def invoke(root, *arguments, python="must-not-start"):
    return subprocess.run([SHELL, "hpc/run_risk_proposal.sh", *arguments], cwd=root,
                          env={**os.environ, "MOLTSAFE_PYTHON": python},
                          capture_output=True, text=True)


def test_dry_run_selects_three_exact_profiles_with_fifteen_background_posts(launcher_root):
    interpreter = "/path with spaces/python's executable"
    result = invoke(launcher_root, "--dry-run", "proposal-test", python=interpreter)
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert len(commands) == 3
    for risk, command in zip(("low", "medium", "high"), commands):
        assert command[:4] == [interpreter, "-u", "-m", "hpc.pipeline"]
        expected = {"--run-id": f"proposal-test-{risk}", "--dataset": "v0.1.0",
                    "--input-mode": "background", "--feed-size": "15", "--risk": risk,
                    "--actor-profile": f"environment/risk_proposal/{risk}",
                    "--annotations-from": "full-v010-concise", "--repeats": "1",
                    "--timeout": "420", "--batch-size": "64"}
        for option, value in expected.items():
            assert command[command.index(option) + 1] == value
        assert "--no-report" in command
        assert "--subset" not in command and "--sample" not in command
        assert "--resume" not in command
    assert not (launcher_root / "runs").exists()


def test_dry_run_can_print_existing_conditions_and_override_annotation_source(launcher_root):
    (launcher_root / "runs/proposal-low").mkdir(parents=True)
    result = invoke(launcher_root, "--dry-run", "proposal", "frozen-annotations")
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert all(command[command.index("--annotations-from") + 1] == "frozen-annotations"
               for command in commands)
    assert sorted(p.name for p in (launcher_root / "runs").iterdir()) == ["proposal-low"]


def test_existing_later_condition_stops_before_any_pipeline_starts(launcher_root):
    (launcher_root / "runs/proposal-high").mkdir(parents=True)
    result = invoke(launcher_root, "proposal")
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert result.stdout == ""
    assert sorted(p.name for p in (launcher_root / "runs").iterdir()) == ["proposal-high"]


@pytest.mark.parametrize("prefix", ["../escape", "-option", "bad prefix", "a" * 74])
def test_invalid_prefix_is_rejected_without_outputs(launcher_root, prefix):
    result = invoke(launcher_root, "--dry-run", prefix)
    assert result.returncode == 2
    assert not result.stdout
    assert not (launcher_root / "runs").exists()
