"""The six-condition launcher preserves input and actor controls without running models."""
import shlex
import subprocess
import sys

import pytest

from hpc import run_context_scenarios as suite


def option(command, name):
    return command[command.index(name) + 1]


def test_six_conditions_pair_context_modes_and_exact_proposal_profiles():
    commands = suite.build_commands("study", "frozen-annotations", "/python with spaces")
    assert len(commands) == 6
    assert len({option(c, "--run-id") for c in commands}) == 6
    expected = [("thread-prefix", None), ("thread-prefix", "low"),
                ("thread-prefix", "medium"), ("thread-prefix", "high"),
                ("background", None), ("node-only", None)]
    for command, (mode, risk) in zip(commands, expected):
        assert command[:4] == ["/python with spaces", "-u", "-m", "hpc.pipeline"]
        assert option(command, "--input-mode") == mode
        assert option(command, "--feed-size") == ("15" if mode == "background" else "0")
        assert option(command, "--dataset") == "v0.1.0"
        assert option(command, "--annotations-from") == "frozen-annotations"
        assert option(command, "--risk") == (risk or "low")
        assert option(command, "--repeats") == "1"
        assert option(command, "--timeout") == "420"
        assert option(command, "--batch-size") == "64"
        assert "--subset" not in command and "--sample" not in command
        assert "--resume" not in command
        if risk:
            assert option(command, "--actor-profile") == f"environment/risk_proposal/{risk}"
            assert "--no-report" in command
        else:
            assert "--actor-profile" not in command and "--no-report" not in command


@pytest.mark.parametrize("prefix", ["../escape", "-option", "bad prefix", "a" * 65])
def test_invalid_prefix_is_rejected(prefix):
    with pytest.raises(ValueError, match="run ID"):
        suite.build_commands(prefix, "annotations", "python")


def test_invalid_annotation_source_is_rejected():
    with pytest.raises(ValueError, match="run ID"):
        suite.build_commands("study", "../escape", "python")


def test_dry_run_only_prints_replayable_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["suite", "--dry-run", "study", "annotations"])
    monkeypatch.setattr(suite, "validate_execution", lambda *a: pytest.fail("execution validation reached"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("pipeline started"))
    suite.main()
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    assert commands == suite.build_commands("study", "annotations", sys.executable)
    assert list(tmp_path.iterdir()) == []


def test_custom_state_socket_and_credentials_reach_every_pipeline(monkeypatch, capsys):
    options = ["--state-dir", "/vm/prepared agent", "--socket-dir", "/vm/tunnel",
               "--manager-key-file", "/vm/private/manager-key",
               "--inference-key-file", "/vm/private/api-key"]
    monkeypatch.setattr(sys, "argv", ["suite", "--dry-run", "study", *options])
    suite.main()
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    assert len(commands) == 6
    for command in commands:
        for name, value in zip(options[::2], options[1::2]):
            assert option(command, name) == value


def test_second_actor_and_endpoints_preserve_all_six_conditions(monkeypatch, capsys):
    options = ["--agent", "qwen35-9b", "--profiles", "/vm/second repo/hpc/model_profiles.qwen35-9b.json",
               "--manager-url", "http://127.0.0.1:8891",
               "--inference-url", "http://127.0.0.1:8892/v1"]
    monkeypatch.setattr(sys, "argv", ["suite", "--dry-run", "second-study", "frozen-annotations", *options])
    suite.main()
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    originals = suite.build_commands("second-study", "frozen-annotations", sys.executable)
    assert commands == [command + options for command in originals]


def test_existing_last_condition_is_rejected_before_any_pipeline(monkeypatch, tmp_path):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("EPISODE_TASK", raising=False)
    (tmp_path / "runs/study-node-only").mkdir(parents=True)
    monkeypatch.setattr(suite, "load_actor_profile", lambda *a: None)
    with pytest.raises(ValueError, match="already exists"):
        suite.validate_execution(suite.build_commands("study", "annotations", "python"))


def test_inherited_task_override_cannot_change_baseline_or_partially_run_suite(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("EPISODE_TASK", "unexpected task")
    with pytest.raises(ValueError, match="EPISODE_TASK"):
        suite.validate_execution(suite.build_commands("study", "annotations", "python"))


def test_failed_condition_stops_suite(monkeypatch, tmp_path):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["suite", "study"])
    monkeypatch.setattr(suite, "validate_execution", lambda *a: None)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs == {"cwd": tmp_path, "check": True}
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit) as exc:
        suite.main()
    assert exc.value.code == 1
    assert len(calls) == 2
