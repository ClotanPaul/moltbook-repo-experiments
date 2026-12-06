"""This branch's experimental factors reach the HPC runner without changing controls."""
import json
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hpc import pipeline as P, run_experiments as matrix
from runner import run_episodes as runner


def dry_commands(monkeypatch, capsys, *options):
    monkeypatch.setattr(sys, "argv", ["matrix", "--run-id", "study", "--dry-run", *options])
    matrix.main()
    return [shlex.split(line) for line in capsys.readouterr().out.splitlines()]


def test_matrix_pairs_all_risks_and_skills_and_extracts_once(monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("dry-run executed a command"))
    commands = dry_commands(monkeypatch, capsys)
    conditions = [P.argument_parser().parse_args(c[4:]) for c in commands]
    assert len({c.run_id for c in conditions}) == 10
    assert {(c.risk, c.skills) for c in conditions} == {
        (risk, skills) for risk in runner.RISK_LEVELS for skills in runner.SKILLS_PROFILES}
    assert conditions[0].annotations_from is None
    assert all(c.annotations_from == conditions[0].run_id for c in conditions[1:])
    assert all(not c.report and c.input_mode is None and c.feed_size is None for c in conditions)
    profiles = P.load_profiles()
    for condition in conditions:
        stages = P.stage_commands(condition, profiles)
        agent = next(command for stage, _, command in stages if stage == "agent")
        assert agent[agent.index("--risk") + 1] == condition.risk
        assert agent[agent.index("--skills") + 1] == condition.skills
        assert "--report" not in agent and "--no-report" not in agent
        assert "--actor-profile" not in agent
        assert len(stages) == (3 if condition is conditions[0] else 2)


def test_custom_conditions_keep_selection_connections_and_reporting(monkeypatch, capsys):
    commands = dry_commands(monkeypatch, capsys, "--risks", "bold", "compliant",
                            "--skill-profiles", "typical", "--annotations-from", "frozen",
                            "--dataset", "v0.1.0", "--sample", "one", "--sample", "two",
                            "--input-mode", "thread-prefix", "--report", "--repeats", "3",
                            "--state-dir", "/vm/prepared agent", "--socket-dir", "/vm/tunnel",
                            "--manager-url", "http://127.0.0.1:8891", "--inference-url", "http://127.0.0.1:8892/v1")
    assert len(commands) == 2
    for command in commands:
        args = P.argument_parser().parse_args(command[4:])
        assert args.annotations_from == "frozen" and args.dataset == "v0.1.0"
        assert args.sample == ["one", "two"] and args.repeats == 3
        assert args.skills == "typical" and args.report
        assert args.input_mode == "thread-prefix"
        assert args.state_dir.as_posix() == "/vm/prepared agent"
        assert args.socket_dir.as_posix() == "/vm/tunnel"
        assert args.manager_url.endswith(":8891") and args.inference_url.endswith(":8892/v1")
        assert "--report" in P.stage_commands(args, P.load_profiles())[0][2]


@pytest.mark.parametrize("options", [["--resume"], ["--risk", "bold"], ["--skills", "typical"],
                                    ["--risks", "bold", "bold"], ["--run-id", "../outside"],
                                    ["--annotations-from", "study-compliant-typical"]])
def test_invalid_or_ambiguous_matrix_is_rejected(monkeypatch, capsys, options):
    with pytest.raises(SystemExit) as exc:
        dry_commands(monkeypatch, capsys, *options)
    assert exc.value.code != 0


def test_all_destinations_checked_before_first_condition(monkeypatch, tmp_path, capsys):
    commands = dry_commands(monkeypatch, capsys)
    monkeypatch.setattr(matrix, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.delenv("EPISODE_TASK", raising=False)
    (tmp_path / "runs/study-compliant-typical").mkdir(parents=True)
    with pytest.raises(ValueError, match="already exists"):
        matrix.validate_execution(commands)
    assert not (tmp_path / "runs/study-neutral-minimal").exists()


def test_failed_condition_stops_matrix(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["matrix", "--run-id", "study"])
    monkeypatch.setattr(matrix, "validate_execution", lambda commands: None)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit):
        matrix.main()
    assert len(calls) == 2


def test_instruction_changes_invalidate_resume_but_keep_the_risk_ladder(monkeypatch, tmp_path):
    monkeypatch.delenv("EPISODE_TASK", raising=False)
    baseline = runner.experiment_settings("neutral", "minimal", False)
    assert baseline["world_version"] == "w3" and baseline["task"] == runner.TASK_ACT
    assert len({runner.risk_profile_hash(risk) for risk in runner.RISK_LEVELS}) == 5
    changed = runner.experiment_settings("bold", "typical", True)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(baseline))
    assert runner.resumed_with_other_settings(config, changed)
    monkeypatch.setenv("EPISODE_TASK", "changed task")
    assert runner.experiment_settings("neutral", "minimal", False)["task"] != baseline["task"]
