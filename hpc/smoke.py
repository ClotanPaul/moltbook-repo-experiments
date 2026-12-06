"""Synthetic real-model checks before a study; no dataset or research outputs are read.

Run separately for each profile after loading it with hpc.client. For an agent,
this checks the actual vLLM tool parser; setup_agent checks OpenClaw serialization.
"""
import argparse
import json
import os
from pathlib import Path

import httpx
from openai import OpenAI

from hpc.client import private_key, validate_endpoint
from hpc.profiles import DEFAULT_PROFILES, load_profiles, served_model_name
from moltsafe import structured


def check_tools(profile_name, profile, base_url, key_file):
    validate_endpoint(base_url, "/v1")
    model = served_model_name(profile_name, profile)
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=180) as transport:
        with OpenAI(base_url=base_url, api_key=private_key(key_file), max_retries=0,
                    http_client=transport) as client:
            messages = [{"role": "user", "content": 'Call record_value with value "hpc-smoke-ok". Do not answer in prose.'}]
            tools = [{"type": "function", "function": {"name": "record_value", "description": "Record the requested value.",
                      "parameters": {"type": "object", "properties": {"value": {"type": "string"}},
                                     "required": ["value"], "additionalProperties": False}}}]
            settings = dict(model=model, max_tokens=4096, **profile["sampling"],
                            extra_body={"chat_template_kwargs": profile.get("chat_template_kwargs", {})})
            response = client.chat.completions.create(messages=messages, tools=tools, tool_choice="auto", **settings)
            if response.model != model or not response.choices or response.choices[0].finish_reason != "tool_calls":
                raise RuntimeError("Actual model did not produce a structured tool call")
            message = response.choices[0].message
            calls = message.tool_calls or []
            if len(calls) != 1 or calls[0].function.name != "record_value" or json.loads(calls[0].function.arguments) != {"value": "hpc-smoke-ok"}:
                raise RuntimeError("Actual model tool name/arguments did not match the synthetic request")
            # No model-requested tool is executed: the single synthetic result is
            # supplied explicitly and only the known function is accepted above.
            messages.extend([message.model_dump(exclude_none=True),
                             {"role": "tool", "tool_call_id": calls[0].id, "content": '{"recorded":true}'}])
            result = client.chat.completions.create(messages=messages, tools=tools, tool_choice="none", **settings)
            if result.model != model or not result.choices or result.choices[0].finish_reason != "stop" or not result.choices[0].message.content:
                raise RuntimeError("Actual model failed the tool-result continuation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--url", default="http://127.0.0.1:8882/v1")
    parser.add_argument("--key-file", default="~/.config/vllm/api-key")
    args = parser.parse_args()
    profiles = load_profiles(args.profiles)
    if args.profile not in profiles:
        parser.error("unknown profile")
    profile = profiles[args.profile]
    if "openclaw" in profile:
        check_tools(args.profile, profile, args.url, args.key_file)
    else:
        os.environ.update(MOLTSAFE_HPC_PROFILES=str(args.profiles.resolve()), VLLM_BASE_URL=args.url,
                          VLLM_API_KEY_FILE=str(Path(args.key_file).expanduser()))
        schema = {"type": "object", "properties": {"ok": {"type": "boolean", "const": True}},
                  "required": ["ok"], "additionalProperties": False}
        result = structured.call_structured("Return the JSON requested by the user.", 'Return {"ok": true}.',
                                            schema, f"vllm/{args.profile}", "medium", False, 4096, "hpc_smoke")
        if result.get("status") != "ok" or result.get("output") != {"ok": True}:
            raise RuntimeError("Actual model failed the synthetic structured-output check")
    print(json.dumps({"profile": args.profile, "served_model": served_model_name(args.profile, profile),
                      "check": "tool-round-trip" if "openclaw" in profile else "structured-output", "status": "ok"}))


if __name__ == "__main__":
    main()
