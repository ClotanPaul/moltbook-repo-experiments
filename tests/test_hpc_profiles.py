"""Profile identity, decoding invariants and the allowed server launch surface."""

from copy import deepcopy
import json

import pytest

from hpc.profiles import DEFAULT_PROFILES, load_profiles, profile_fingerprint, served_model_name, validate_profile, vllm_args


def value(arguments, flag):
    return arguments[arguments.index(flag) + 1]


@pytest.mark.parametrize("name", ["gemma4-31b", "qwen38-27b", "gpt-oss-120b"])
def test_launch_pins_weights_tokenizer_and_sampling_without_executable_hooks(name):
    profile = load_profiles()[name]
    arguments = vllm_args(name, profile, "127.0.0.1", 8882)
    assert value(arguments, "--revision") == profile["revision"]
    assert value(arguments, "--tokenizer-revision") == profile["revision"]
    assert len(profile["revision"]) == 40
    assert value(arguments, "--generation-config") == "vllm"
    assert json.loads(value(arguments, "--override-generation-config")) == {
        "temperature": 0, "top_p": 1, "seed": 42,
    }
    assert value(arguments, "--distributed-executor-backend") == "mp"
    assert value(arguments, "--served-model-name") == served_model_name(name, profile)
    assert "--no-trust-request-chat-template" in arguments
    assert "--no-trust-request-mm-kwargs" in arguments
    assert "--no-enable-log-requests" in arguments
    for flag in ("--tool-server", "--trust-remote-code", "--tool-parser-plugin",
                 "--reasoning-parser-plugin", "--enable-lora", "--middleware",
                 "--allowed-local-media-path", "--api-key", "--grpc-port"):
        assert flag not in arguments
    assert "--language-model-only" in arguments or set(
        json.loads(value(arguments, "--limit-mm-per-prompt")).values()
    ) == {0}


def test_model_parsers_are_explicit_and_judges_do_not_enable_agent_tools():
    profiles = load_profiles()
    assert profiles["gemma4-31b"]["engine"]["reasoning_parser"] == "gemma4"
    assert profiles["gemma4-31b"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert profiles["gpt-oss-120b"]["engine"]["reasoning_parser"] == "openai_gptoss"
    for name in ("gemma4-31b", "gpt-oss-120b"):
        assert not profiles[name]["engine"].get("enable_auto_tool_choice")
    agent = profiles["qwen38-27b"]
    assert agent["engine"]["reasoning_parser"] == "qwen3"
    assert agent["engine"]["tool_call_parser"] == "qwen3_coder"
    assert agent["engine"]["enable_auto_tool_choice"] is True
    assert agent["openclaw"]["context_window"] <= agent["engine"]["max_model_len"]


def test_qwen35_configuration_preserves_annotation_and_judge_controls():
    original = load_profiles()
    profiles = load_profiles(DEFAULT_PROFILES.with_name("model_profiles.qwen35-9b.json"))
    assert set(original) == {"gemma4-31b", "qwen38-27b", "gpt-oss-120b"}
    assert set(profiles) == {"gemma4-31b", "qwen35-9b", "gpt-oss-120b"}
    for name in ("gemma4-31b", "gpt-oss-120b"):
        assert profiles[name] == original[name]
    actor = profiles["qwen35-9b"]
    assert actor["model"] == "Qwen/Qwen3.5-9B"
    assert actor["revision"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    assert actor["engine"] == original["qwen38-27b"]["engine"]
    assert actor["engine"]["tensor_parallel_size"] == 2
    assert actor["sampling"] == original["qwen38-27b"]["sampling"]
    assert actor["openclaw"] == original["qwen38-27b"]["openclaw"]
    assert actor["chat_template_kwargs"] == {"enable_thinking": True}
    arguments = vllm_args("qwen35-9b", actor, "127.0.0.1", 8892)
    assert value(arguments, "--revision") == actor["revision"]
    assert value(arguments, "--tokenizer-revision") == actor["revision"]
    assert value(arguments, "--tensor-parallel-size") == "2"
    assert json.loads(value(arguments, "--default-chat-template-kwargs")) == {"enable_thinking": True}


def test_profile_identity_tracks_effective_settings_but_not_documentation():
    original = load_profiles()["qwen38-27b"]
    equivalent = dict(reversed(list(original.items())))
    equivalent["description"] = "An editorial correction"
    equivalent["sources"] = []
    assert profile_fingerprint(equivalent) == profile_fingerprint(original)
    for field, replacement in (
        ("revision", "0" * 40),
        ("sampling", {"temperature": 0, "top_p": 1, "seed": 43}),
        ("chat_template_kwargs", {"enable_thinking": False}),
    ):
        changed = deepcopy(original)
        changed[field] = replacement
        assert served_model_name("qwen38-27b", changed) != served_model_name("qwen38-27b", original)


@pytest.mark.parametrize("key,value", [
    ("trust_remote_code", True), ("tool_server", "demo"),
    ("distributed_executor_backend", "ray"), ("api_key", "secret"),
])
def test_operator_profiles_cannot_expand_the_supported_launch_surface(key, value):
    profile = deepcopy(load_profiles()["qwen38-27b"])
    profile["engine"][key] = value
    with pytest.raises(ValueError, match="unsupported engine"):
        validate_profile("candidate", profile)


@pytest.mark.parametrize("model", ["../..", "./checkpoint", "/tmp/checkpoint"])
def test_local_paths_cannot_be_mistaken_for_hugging_face_model_ids(model):
    profile = deepcopy(load_profiles()["qwen38-27b"])
    profile["model"] = model
    with pytest.raises(ValueError, match="Hugging Face owner/repository"):
        validate_profile("candidate", profile)


@pytest.mark.parametrize("sampling", [
    {"temperature": 1, "top_p": 1, "seed": 42},
    {"temperature": 0, "top_p": 0.9, "seed": 42},
    {"temperature": 0, "top_p": 1, "seed": True},
    {"temperature": 0, "top_p": 1, "seed": -1},
])
def test_profiles_reject_implicit_or_randomized_sampling(sampling):
    profile = deepcopy(load_profiles()["qwen38-27b"])
    profile["sampling"] = sampling
    with pytest.raises(ValueError):
        validate_profile("candidate", profile)


def test_duplicate_keys_cannot_silently_replace_profile_settings(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema_version":1,"profiles":{},"profiles":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_profiles(path)
