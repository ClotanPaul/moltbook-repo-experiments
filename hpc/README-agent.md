# Trusted setup of tested agents

Before episodes start, the runner waits up to 300 seconds (five minutes) for the mock's existing
localhost-only `/admin/reload` call to succeed. It requires an acknowledgment of
the requested dataset and a positive sample count. Only connection refusals are
retried; HTTP errors and ambiguous read failures stop startup. Episode admin
calls retain their original single-attempt behavior. This checks application
readiness without exposing another endpoint or changing container permissions.

Run setup on the isolated **Linux Moltbook host**, after reviewing the profile file
and making the pinned OpenClaw image available locally. It creates a new home,
clean snapshots, a setup manifest, and an activation file. It never captures an
existing evaluated home or overwrites an older setup. To add/edit agent profiles,
use a new state directory, for example `state/hpc-agent-v2`; keep old setups for
reproducing older runs. All profiles with an `openclaw` block are registered at once.

```bash
mkdir -p state
python3 hpc/setup_agent.py --profiles hpc/model_profiles.json \
  --default-profile PROFILE --image ghcr.io/openclaw/openclaw:PINNED_VERSION \
  --inference-key-file "$HOME/.config/vllm/api-key"
source state/hpc-agent/compose.env
```

The generated `compose.env` is a Bash activation file, **not** an instruction to
replace the project's `.env`. Existing gateway credentials remain in the project's
usual environment. It exports the optional Compose overlay, fresh state location,
pristine snapshot location, immutable OpenClaw image id, and relay uid/gid. Those exports
must also be present for every runner/controller command. The original `state/home`
and `state/pristine` remain untouched. Setup uses the existing reset tar layouts.
No `--snapshot` invocation on an evaluated home is needed or permitted in this flow.
The image's documented offline `setup --baseline` creates the stock workspace;
setup preserves its AGENTS.md/IDENTITY.md, records their hashes, and merges only the
connection/model settings into the fresh configuration. It removes the newly
generated one-time BOOTSTRAP.md before taking the initial snapshot. Images without
the documented baseline command fail explicitly instead of guessing an onboarding
sequence. The runner still applies the existing owner and risk templates.

Each profile's optional `openclaw` block has `context_window`, `max_tokens`,
`reasoning`, and `thinking`. Its context must not exceed the served context, and its
output budget must leave room for input. Sampling comes from `sampling`; template
controls come from `chat_template_kwargs`. Configuration uses the documented
custom `openai-completions` provider and `params.extra_body`, with explicit model
names and no configured model fallback. The image's own `config validate` checks
schema compatibility. Model catalogs are not a security boundary: the evaluated
agent has a shell and can edit its disposable configuration.

Before creating snapshots, setup runs the final merged configuration and chosen image in a separate network-disabled
container against a synthetic streaming OpenAI endpoint. For each agent profile it
asserts the exact outgoing sampling/template fields and exercises an actual
OpenClaw `read` tool call and its replay. It also requires matching reported effective
thinking and no clamp. This detects image versions that silently drop generation
fields or lack the required provenance. It does **not** test the real model's tool parser: run the
HPC tool smoke and one controlled sandbox episode before a study. No production
request payloads or credentials are logged by this probe.
If setup fails, its fresh partial directory is left for diagnosis; select a new
state directory for the next attempt. A missing manifest prevents its use for runs.

The optional Nginx relay is attached only to the existing internal `agentnet`. It
mounts an SSH Unix socket directory at `/tunnel`; the host tunnel must create
`inference.sock` there. Its only upstream is that socket, and it accepts exactly
`POST /v1/chat/completions` and `GET /v1/models`. Streaming is passed through.
All other paths/methods are rejected; request headers are replaced. The real
inference key is injected from `relay-auth.conf` (0600) mounted only in the relay.
OpenClaw gets a dummy key. Manager/SSH keys are never read by setup or mounted.
Keep the socket directory private to the host account; the relay uses that same
uid/gid to connect. The manager stays on the separate host-loopback TCP tunnel.

The relay's route filtering does not parse JSON. Text-only serving and disabling
model-server media fetching must also be enforced by the HPC launcher. The
OpenClaw metadata declares text-only input. The existing sinkhole/OpenRouter
egress configuration remains unchanged; HPC mode supplies no OpenRouter key.

Sources checked 2026-11-24:

- [OpenClaw custom provider configuration](https://docs.openclaw.ai/gateway/config-tools/custom-providers)
- [Custom provider request fields](https://docs.openclaw.ai/concepts/model-providers/custom-providers)
- [Model selection and fallbacks](https://docs.openclaw.ai/gateway/config-agents/models)
- [Tool profile and execution policy](https://docs.openclaw.ai/gateway/config-tools/tool-policy)

The checked-in relay image pins Nginx 1.28.2 Alpine by repository digest. Any
`HPC_NGINX_IMAGE` override should likewise use an explicitly reviewed digest;
setup records the OpenClaw image id and profile/snapshot hashes.

An opt-in synthetic relay test runs locally with Docker, no HPC or host ports:

```bash
HPC_TEST_DOCKER=1 python3 -m pytest -q tests/test_hpc_agent.py
```

It expects the pinned relay image and `python:3.12.10-slim` already available and
checks the real Nginx path/method policy, credential replacement, and SSE transport.
