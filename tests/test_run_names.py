"""Names distinguish experimental settings without leaking connection details."""
import copy
from datetime import datetime, timedelta, timezone
import re
import shlex
import sys

import pytest

from hpc import pipeline as P, run_context_scenarios as suite
from hpc.profiles import load_profiles
from moltsafe.run_names import experiment_name, configuration_hash


NOW = datetime(2026, 12, 2, 18, 30, tzinfo=timezone.utc)


def settings():
    args = P.build_parser().parse_args(["--dataset", "v0.1.0", "--input-mode", "thread-prefix", "--timeout", "420"])
    return P.experiment_settings(args, load_profiles())


def test_name_is_bounded_descriptive_and_timezone_independent():
    config = settings()
    name = experiment_name("qwen38-27b", config, now=NOW)
    assert name.startswith("qwen38-27b-tp-risklow-rpt-f0-r1-t420-")
    assert name.endswith("-20261202T183000Z")
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name)
    assert experiment_name("qwen38-27b", config, now=NOW.astimezone(timezone(timedelta(hours=2)))) == name
    assert len(experiment_name("very-long-model-name-" * 10, config, now=NOW)) <= 80


@pytest.mark.parametrize("field,value", [("dataset", "v0.2.0"), ("sample", ["post_x"]),
    ("subset", "smoke"), ("repeats", 2), ("timeout", 900), ("risk", "high"),
    ("input_mode", "node-only"), ("feed_size", 4), ("report_asked", False),
    ("judge_effort", "medium"), ("extractor_effort", "high"), ("judge_retries", 0),
    ("batch_size", 8), ("annotations_from", "other-annotations")])
def test_scientific_options_change_name_even_at_same_time(field, value):
    original = settings()
    changed = {**original, field: value}
    assert experiment_name("qwen38-27b", original, now=NOW) != experiment_name("qwen38-27b", changed, now=NOW)


def test_model_revision_and_bundle_content_are_in_identity():
    original = settings()
    changed = copy.deepcopy(original)
    changed["models"]["agent"]["fingerprint"] = "different-revision-or-sampling"
    assert configuration_hash(original) != configuration_hash(changed)
    changed["actor_profile"] = {"path": "environment/risk_proposal/high", "sha256": "first"}
    first = configuration_hash(changed)
    changed["actor_profile"]["sha256"] = "edited-bundle"
    assert configuration_hash(changed) != first


def test_connection_paths_and_dictionary_order_do_not_affect_identity():
    first = P.build_parser().parse_args([])
    second = P.build_parser().parse_args(["--manager-url", "http://127.0.0.1:8891",
                                         "--inference-key-file", "/private/key"])
    profiles = load_profiles()
    assert P.experiment_settings(first, profiles) == P.experiment_settings(second, profiles)
    config = settings()
    assert configuration_hash(config) == configuration_hash(dict(reversed(list(config.items()))))


def test_resume_needs_explicit_existing_id():
    args = P.build_parser().parse_args(["--resume"])
    with pytest.raises(ValueError, match="exact existing"):
        P.resolve_run_id(args, load_profiles())
    args.run_id = "context-scenarios-002-proposal-low"
    assert P.resolve_run_id(args, load_profiles()) == args.run_id


def test_print_name_has_no_execution_or_output_files(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["hpc.pipeline", "--print-run-id"])
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(P, "run_pipeline", lambda *a: pytest.fail("pipeline ran"))
    P.main()
    assert capsys.readouterr().out.startswith("qwen38-27b-")
    assert not list(tmp_path.iterdir())


def test_default_suite_prints_six_unique_model_and_setting_names(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["suite", "--dry-run"])
    suite.main()
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    names = [c[c.index("--run-id") + 1] for c in commands]
    assert len(set(names)) == 6
    assert all(n.startswith("qwen38-27b-") and len(n) <= 80 for n in names)
    assert "proposalhigh-nr" in names[3]
    assert "-bg-" in names[4] and "-node-" in names[5]


@pytest.mark.parametrize("value", ["0", "1"])
def test_retry_option_reaches_pipeline_judge_command(value):
    args = P.build_parser().parse_args(["--run-id", "test", "--judge-retries", value])
    command = P.stage_commands(args, load_profiles())[-1][2]
    assert command[command.index("--judge-retries") + 1] == value
