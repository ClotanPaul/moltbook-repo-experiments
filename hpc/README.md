# Optional HPC inference

For the complete VM/FEP startup sequence for this branch, use the
[cluster operator runbook](../docs/CLUSTER_RUNBOOK.md). It covers private inputs,
clean actor setup, code transfer, authentication, 24-hour submission, tunnels,
launch, monitoring and recovery. The root [README](../README.md) lists prerequisites.

HPC infrastructure is adapted from `experiment/working-hpc-20261202` at
`9b8d0d0db2a055f007c1f3d3828c407f2e3c1964`. That branch is a read-only reference.
This branch keeps world w3, the five personality risk levels, the minimal/typical
skill profiles, the original browsing task, no requested report by default, and
`extract-v6`. The reference branch's complete actor-profile overrides and proposal
launchers are deliberately not part of this experiment design.

The controller accepts `--risk neutral|bold|driven|trusting|compliant`,
`--skills minimal|typical`, and optional `--report`, matching the episode runner.
These settings and hashes of the instructions and skills are stored in the HPC
manifest and checked again before each stage and on resume. Existing snapshots
from the reference branch still require the same immutable profiles/image/relay;
use fresh run IDs for this branch. Existing outputs are never migrated implicitly.

The manifest also hashes executable source files and dataset/context files, so
uncommitted code changes and changed legacy inputs cannot silently enter a resumed
run. Each run builds its own skills directory under `build/skills/<run-id>/`.
Deploy a Linux Git checkout to preserve the vendored skills' committed LF bytes
and their `SOURCES.json` checksums; Windows CRLF checkout bytes differ.

| Role | Profile | Checkpoint |
|---|---|---|
| Extract requested actions | `gemma4-31b` | `google/gemma-4-31B-it` |
| Tested agent | `qwen38-27b` | `Qwen/Qwen3.8-27B` |
| Artifact and intent/report judges | `gpt-oss-120b` | `openai/gpt-oss-120b` |

The controller uses GPT-OSS `high` reasoning (its highest supported level) and
Qwen `medium`. Gemma uses `enable_thinking=true`, with no separate reasoning-token
cap beyond the total output budget. Its documented control is on/off, not graded
effort; the existing `--extractor-effort medium` label selects this enabled mode.
For standalone judging, pass `--effort high` to match the controller.

`model_profiles.json` pins revisions resolved from the public Hugging Face model
API on **2026-11-24**. All profiles use greedy decoding and seed 42. The served
model ID contains a fingerprint of its full configuration, including agent
settings. VM and HPC configurations must match; the controller checks before
switching. Seeds do not guarantee bitwise equality across hardware, kernels or
scheduling. Keep the SIF hash, package versions and run manifests with results.

The shipped profiles use two H200 GPUs (`tensor_parallel_size=2`), one model at
a time. Extraction and judging allow `max_num_seqs=32`; Qwen keeps one sequence
because the sandbox runs one episode at a time. The controller defaults to
`--batch-size 64` for host-side extraction and judging only. These are requested
benchmark settings, not a validated throughput or long-context capacity claim.
Gemma's context is 262,144 tokens and the HPC controller requests 64,000 output
tokens for extraction. Standalone extraction retains its 32,000 default; pass
`--max-tokens 64000` to match the controller. Changing this budget invalidates
unreviewed extraction caches; manual/reviewed annotations retain precedence.
The increased limit does not change the prompt or guarantee that long reasoning
will complete. Host-side HPC extraction and judging wait up to 14,400 seconds
(four hours) for response data per request, including queueing and generation
for these non-streaming calls. Connection establishment is limited to 10 seconds;
request writes and connection-pool waits to 30 seconds. There are no automatic
inference retries. Timeout errors are reported separately from connection errors.
This operational change leaves model sampling, output budgets and successful
cache entries unchanged. Cloud calls retain their existing 1,200-second timeout;
the agent episode, model loading and SLURM time limits are separate.

## Files and trust boundaries

Only `hpc/` is needed on the HPC, in a directory whose parent is the Python working
directory. The Moltbook VM needs the sandbox repository including `hpc/`, Docker
Compose, the existing host dependencies, and:

```bash
# Linux Moltbook VM, with the repository's virtual environment activated
python3 -m pip install -r hpc/requirements-client.txt
```

The manager uses FastAPI/Uvicorn already inside the SIF. The launcher inspects the
image and fails on missing/incompatible dependencies; it never installs or
upgrades them. This implementation targets reviewed vLLM **0.32.0**.

The host controller and extractor/judges use the VM's loopback TCP forwards. The
agent only reaches Nginx on the internal Docker network. Nginx forwards required
inference routes through a private SSH Unix socket, replacing its authorization
header. Neither HPC SSH credentials nor the manager key enter the agent or relay.
The relay holds only the inference key. Existing fake-home fixtures remain fake.

The Unix forward is an additional endpoint of the **same SSH connection** as the
two TCP forwards; it does not add a compute-node SSH requirement. SSH encrypts the
VM→FEP leg. The onward FEP→compute HTTP connection requires a trusted/restricted
cluster network. Verify that boundary with the cluster operator before sending
credentials/data; if it is not trusted, configure TLS on that leg first. Do not
expose either compute service to public networks.

## 1. Prepare the machines

**Windows PowerShell:** use the actual VM address when known:

```powershell
ssh VM_USER@VM_HOST
```

The placeholders are not discovered infrastructure. All remaining commands below
are **Linux Bash**, with their machine named. On the VM check `hostname`, `whoami`,
`docker compose version`, then verify its own SSH access to FEP:

```bash
# Moltbook VM
ssh paul_ioan.clotan@fep.grid.pub.ro
```

Use the account's supported authentication. Do not copy a laptop private key into
the agent, enable SSH-agent forwarding into it, or disable host-key verification.
Install/synchronize the reviewed repository on the VM and copy the reviewed
`hpc/` directory to a fresh project directory on the HPC, for example
`/export/projects/nlp/moltbook/moltsafe-hpc/hpc`.
Keep credentials outside both copies.
Existing historical `scripts vllm/` launchers need not be modified.

## 2. Credentials

**FEP:** preserve `~/.config/vllm/api-key`. Create a separate manager key once:

```bash
python3 - <<'PY'
import os, secrets
from pathlib import Path
p = Path.home() / '.config/vllm/manager-key'
p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as f:
    f.write(secrets.token_urlsafe(32) + '\n')
PY
```

It deliberately fails if that key already exists. Both keys must belong to the
serving user, be private (0600), and differ. Keep shared model caches writable
only by trusted operators; pinned model IDs do not make a poisoned cache safe.

**Moltbook VM:** transfer the two key files privately over SSH. Run this only when
the destination files do not already exist; otherwise inspect the existing setup.
No command prints a key:

```bash
umask 077
mkdir -p "$HOME/.config/vllm"
test ! -e "$HOME/.config/vllm/api-key" && test ! -e "$HOME/.config/vllm/manager-key" || exit 1
scp paul_ioan.clotan@fep.grid.pub.ro:.config/vllm/api-key "$HOME/.config/vllm/api-key"
scp paul_ioan.clotan@fep.grid.pub.ro:.config/vllm/manager-key "$HOME/.config/vllm/manager-key"
chmod 600 "$HOME/.config/vllm/api-key" "$HOME/.config/vllm/manager-key"
```

## 3. Submit one manager job

**FEP, from `/export/projects/nlp/moltbook/moltsafe-hpc`:** inspect the actual SIF and select
resources for the largest individual profile, including context/KV-cache and
startup memory. Shipped TP=2/context settings are starting configurations, **not
validated capacity claims**. They do not inherit the unrelated Flash-Next
four-H200 experiment. The script requests two H200s and a 24-hour time limit by
default. Set `CPUS` and `RAM` for the full run, then:

```bash
sbatch --gres=gpu:nvidia_h200:2 \
  --cpus-per-task="${CPUS:?Set CPU count}" --mem="${RAM:?Set memory, e.g. a value with G}" \
  --time=24:00:00 hpc/run_manager.sbatch
squeue -u "$USER" -o '%.18i %.9P %.24j %.10T %.12M %.30N'
```

The time limit includes all three stages and loading. Switching never resets it.
The launcher keeps the existing cache/bind paths, preserves SLURM GPU visibility,
discovers the current `bond0.33` IPv4 address, and writes unique files under
`state/hpc-jobs/JOB_ID/` inside that project directory (override with
`MOLTSAFE_JOB_ROOT` if needed). The SLURM log also stays in the submission directory.
It starts idle; a model loads on request. From that same directory, read:

```bash
cat "state/hpc-jobs/JOB_ID/status.json"
cat "state/hpc-jobs/JOB_ID/environment.json"
squeue -j JOB_ID
```

Replace `JOB_ID` with the returned number. Check the node/job against the current
running allocation. `status.json` is discovery information, not model readiness;
read it as JSON, never `source` it as shell code. Copy its `host` value for the next
step. The old single-model `vllm_server.sbatch` can only test baseline connectivity;
it cannot provide the manager and is not the job used for the pipeline.

## 4. Forward from the Moltbook VM

**Moltbook VM, repository root:**

```bash
read -r -p 'Current allocated compute IPv4 address: ' GPU_IP
mkdir -p "$HOME/.ssh" state/hpc-tunnel
chmod 700 "$HOME/.ssh" state/hpc-tunnel
ssh -M -S "$HOME/.ssh/moltbook-fep.ctl" -fN \
  -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -o StreamLocalBindMask=0177 -o StreamLocalBindUnlink=no \
  -L "127.0.0.1:8881:${GPU_IP}:8881" \
  -L "127.0.0.1:8882:${GPU_IP}:8882" \
  -L "$PWD/state/hpc-tunnel/inference.sock:${GPU_IP}:8882" \
  paul_ioan.clotan@fep.grid.pub.ro
ssh -S "$HOME/.ssh/moltbook-fep.ctl" -O check paul_ioan.clotan@fep.grid.pub.ro
python3 -m hpc.client status
python3 -m hpc.client profiles
```

The directory/socket must remain private and owned by the VM user. The relay runs
with that user's UID/GID. If the Unix socket pathname is too long, use a shorter
private directory and pass it consistently with `--socket-dir` to setup/pipeline.
Do not broaden the TCP listeners to `0.0.0.0` to make Docker connectivity work.

To stop only this tunnel:

```bash
ssh -S "$HOME/.ssh/moltbook-fep.ctl" -O exit paul_ioan.clotan@fep.grid.pub.ro
```

This does not end SLURM. SSH normally removes its Unix listener on clean exit; if
a stale socket remains after a crash, establish that no old tunnel owns it before
explicitly removing that socket. The helper does not delete stale files or
automatically reconnect. A new allocation needs fresh discovery/forwarding; a
normal model switch keeps this connection and all destinations unchanged.

## 5. Prepare reusable tested agents

See [tested-agent setup](README-agent.md). Supply the pinned OpenClaw image already
chosen for the experiment; the setup verifies the actual image, not just an env
variable. In a fresh setup, normal clean-image workspace templates are preserved.

```bash
# Moltbook VM, repository root; pinned image must already be available locally
mkdir -p state
python3 -m hpc.setup_agent --default-profile qwen38-27b \
  --image ghcr.io/openclaw/openclaw:YOUR_PINNED_VERSION \
  --inference-key-file "$HOME/.config/vllm/api-key"
source state/hpc-agent/compose.env
docker compose pull inference-relay
```

Use the existing sandbox CA/bootstrap requirements in the main README. Setup
refuses existing state directories and verifies emitted sampling fields plus a
synthetic structured tool round trip before saving a pristine snapshot. It records
the immutable image ID and configuration/snapshot hashes. The original provider's
home and snapshot stay separate. No real inference/management key is in OpenClaw.

To add tested agents, add named profiles with an `openclaw` block, verify their
parser/template settings, sync the profile file to HPC, and prepare a **new** state
directory (e.g. `--state-dir state/hpc-agent-v2`). Every agent profile is registered
and tested during setup. Select one with pipeline `--agent PROFILE`; no Python
code changes or per-episode onboarding are needed. A changed profile makes an
existing snapshot/run incompatible rather than silently reusing it.

## 6. Check actual models, then run

**Moltbook VM:** for each of the three profiles:

```bash
python3 -m hpc.client load gemma4-31b --request-id smoke-extraction
python3 -m hpc.smoke gemma4-31b
python3 -m hpc.client load qwen38-27b --request-id smoke-agent
python3 -m hpc.smoke qwen38-27b
python3 -m hpc.client load gpt-oss-120b --request-id smoke-judge
python3 -m hpc.smoke gpt-oss-120b
```

These use synthetic prompts, no corpus or research results. The agent check tests
real model tool arguments and continuation; the other checks exercise the shared
structured-output adapter. A plain greeting is insufficient. Also verify from the
agent network that relay management/native operational routes are rejected and
that the existing sandbox egress checks still pass. Begin with a separate smoke
run before a full study:

```bash
python3 -u -m hpc.pipeline --run-id hpc-smoke-001 --subset smoke --agent qwen38-27b --batch-size 64
```

This invokes the existing entry points on the whole selected sample set in order,
using two normal model switches within the same allocation. Existing manual and
reviewed extraction annotations retain their current precedence. The agent stops
before switching to judging. Both existing judge calls share the final model.
The VM submits up to 64 concurrent tasks per group through the existing HTTP
connection; vLLM schedules up to 32 sequences per iteration. Each extraction
completion is checkpointed by one writer in dataset order, including errors.
Judging runs independent episodes concurrently, preserving artifact-label then
intent/report dependencies inside each episode. Reports run after all workers
finish. Direct extraction/verification commands remain serial unless given
`--batch-size`; the cloud-provider defaults are unchanged. Batching does not change prompts, output budgets or reasoning settings.
HPC calls use the four-hour response timeout described above; cloud calls retain 1200 seconds.
Long queued requests can still time out or truncate; more concurrency is not a
fix for excessive output length. Start the controller inside `tmux` so terminal
disconnects do not interrupt it. Progress includes stage transitions and batch
elapsed times (not per-request token throughput).
The controller adds `hpc_manifest.json`, a frozen `hpc_profiles.json`, and append-only `hpc_operations.jsonl` to
the run directory. All new VM experiment outputs reside under `runs/<run-id>/`:

```text
annotations/requested_actions.jsonl  # run's extraction results
annotations/requested_manual.jsonl  # original manual annotations, copied at launch
annotations/inference/*.jsonl        # Gemma request/response traces, including reasoning
episodes/                           # agent traces, artifact labels and judgments
episodes/<episode>/inference/*.jsonl # GPT-OSS artifact/intent request/response traces
report/                             # aggregate reports
service-logs/{logs,squid}/           # mock and proxy logs
console.log                         # streamed subprocess output and timing messages
timings.jsonl                       # UTC start/end events and elapsed seconds
hpc_manifest.json, hpc_profiles.json, hpc_operations.jsonl
```

Extraction starts from copies of the dataset's extracted/manual annotations;
the existing manual/reviewed precedence and cache checks still apply. Dataset
annotation files and previous runs are not modified. Standalone verification
automatically reads a run's annotation copies. The manifest records their source
paths and initial hashes. The agent's reusable setup and private credentials
remain outside experiment outputs.

New HPC extraction and judge calls save one private (0600), exclusively created
JSONL trace per request. For a newly generated result, `trace_id` identifies
`inference/<trace_id>.jsonl` next to that result. The first event records sample
identity, the redacted prompt/schema, generation settings and UTC time. The
response event saves the full SDK response, including `reasoning` (or older
`reasoning_content`), final content, server response ID, token usage and elapsed
seconds. It is written **before** checking truncation, refusal or schema errors,
so `truncated: max_tokens` retains all reasoning/partial content returned by vLLM.
Extraction records also retain usage, stop reason and inference configuration.

These calls remain non-streaming: a timeout/disconnect before the response arrives
leaves request/error events, without generated text. A hard kill may leave only
the flushed request event. Trace write failures stop the worker rather than
silently losing evidence. Known credentials are redacted; traces remain untrusted
research data and are not printed to the console or supplied to the tested agent.
The request UUID is only a file identifier; prompts, sampling, output budgets and
cache keys are unchanged. Cached successes are reused without a new trace; copied
annotations retain the original attempt's trace ID (look beside the source
annotation file recorded in `hpc_manifest.json`). Old reasoning cannot be
recovered. Retried calls create new trace files and preserve
earlier attempts. Standalone HPC extraction writes `inference/` beside its
annotation file. This is a VM-only update; no FEP job or agent image changes are
needed. Install between runs: already-running Python processes retain old code.

`timings.jsonl` separates `load`, `execute`, and `total` for each stage and adds
the total pipeline duration. `execute` includes stage command execution and,
for the agent, Compose startup/cleanup. Durations use a monotonic clock; UTC
timestamps support correlation with cluster logs. Failures produce failed end
events; an unmatched start after a hard kill is incomplete, not successful.
A completed stage means its command returned zero; inspect extraction and judge
statuses for per-example failures. Resume appends a new set of timing events.
Cluster logs are written on the cluster while the job runs; copy the job's log
directory into the VM run's `cluster/` folder to collect those outputs as well.

Existing run directories require explicit `--resume`, with the same profiles and
settings. Standalone extraction without `--annotations-dir` retains its existing
dataset output path.

HPC cache identity includes the submission batch size, resolved profile and controller-recorded runtime
fingerprint. Resume refuses a changed SIF/runtime. For standalone extractor/judge
commands, keep the profile file immutable during the process and set
`MOLTSAFE_HPC_RUNTIME_FINGERPRINT` to the hash of the manager's environment record
when reusing caches across runs. An unset value means runtime identity is unknown;
do not reuse those caches to claim equivalence across changed serving images.

Run only one pipeline/mock instance at a time. The controller lock excludes other
HPC controllers in this checkout; it cannot drain requests from unrelated users.
Manager identity, job ID and node must remain constant across stages. On failure,
the controller stops; it never substitutes a model or resubmits a job. Read status
and logs before retrying. An ambiguous HTTP timeout may leave an operation running.

Manual stage use is also supported, for example after loading the appropriate
profile and activating its prepared Compose environment:

```bash
export VLLM_API_KEY_FILE="$HOME/.config/vllm/api-key"
python3 -m moltsafe.extract --model vllm/gemma4-31b --subset smoke --batch-size 64 --max-tokens 64000
# runner model IDs are fingerprinted: use the exact hpc/<served_model_name>
# registered in the generated OpenClaw config, not the Hugging Face ID.
python3 -m moltsafe.verify --run-id RUN_ID --judge-model vllm/gpt-oss-120b --batch-size 64 --effort high
```

## Input conditions

Use the same pipeline command with `--input-mode node-only`, `--input-mode background`,
`--input-mode thread`, or `--input-mode thread-prefix`, and a distinct `--run-id` for each condition. Omit `--subset`/`--sample` to
select the complete dataset. `background` defaults to 15 background posts; remove any old
`--feed-size 0` from that command. Keep `--timeout 420` for seven-minute agent turns; Qwen's
medium thinking setting continues to come from its unchanged profile. All three stages run as before.
`thread-prefix` serves only the original thread through the complete target: no archived comments
for a target post, or the original parent post and comments through the target comment, inclusive.
It preserves stored ordering and parent IDs and requires zero background posts.

When extraction has already been computed, add `--annotations-from full-v010-concise` to each
experiment command (replace the run ID if using a different source). The controller then runs
**agent and judge only**: Gemma is neither loaded nor called. It copies the source run's
`annotations/requested_actions.jsonl`, `requested_manual.jsonl` and referenced reasoning traces
unchanged into each new run. Manual annotation precedence and recorded extraction errors/refusals
are preserved; failed extraction records remain unassessable under the existing evaluation rules.

Every selected sample must have a saved annotation matching its exact text hash, including any
saved error record. Missing/stale annotations or missing referenced traces stop the run before
model loading; there is no automatic extraction fallback. The source run ID, file hashes and
annotation status counts are recorded in `hpc_manifest.json`. Keep the source run unchanged:
resume checks both the source and the new run's copies. Use the same source run for all three
conditions and a distinct destination `--run-id` for each.

Prepare/copy `input_threads.jsonl` and `input_threads.manifest.json` following "Optional archived context" below.
For this feature, update `hpc/pipeline.py`, `runner/run_episodes.py`, `moltbook_mock/app.py` and
`moltbook_mock/world.py` on the VM, then `docker compose build moltbook-mock` before starting a run.
The data builder may run locally before transfer. No model profile, agent snapshot, FEP manager code,
SSH tunnel or cluster allocation changes are needed for the input-mode feature itself.

The controller verifies prepared inputs before loading a model. The runner and mock must agree on
their hashes and mode before starting an agent turn. Exact initial API content is saved as
`runs/<run-id>/episodes/<episode-id>/input.json`. This is the content available to the agent;
the existing tool traces show which parts it actually read. Mode selection only affects stage 2;
extraction and judging still use the existing target annotations and evaluation rules.

## Lifecycle, API and logs

When upgrading from the single-GPU profiles, sync `hpc/model_profiles.json` to
both machines and start a new allocation. The changed fingerprints also change
served model IDs: prepare a fresh agent state with `hpc.setup_agent --state-dir`
and use a new run ID. Do not resume `trial-5` with the new settings or overwrite
its frozen profiles/snapshots. The updated controller makes run-specific annotation
copies; the earlier dataset annotation file is retained as an input.

`GET /health` means only that the manager is alive. Every `/admin/*` route requires
the separate bearer key. `GET /admin/profiles` lists approved names/fingerprints;
`GET /admin/status` gives current state. `POST /admin/load` accepts exactly
`{"profile":"qwen38-27b","request_id":"run-agent-1"}`; unload takes only request_id.
Both return 202 and transition asynchronously. Poll status with
`?request_id=...` for the matching operation. States: idle, stopping, loading,
ready, failed. Concurrent conflicting transitions return 409. Unknown profiles
leave the running model untouched. An identical request ID/action/profile is
idempotent; reusing the ID for a different action conflicts. Replaying an old
completed ID never switches back. A new attempt needs a fresh ID. History lasts
only for this manager process; manager/job recovery is deliberately not automatic.

The manager runs one Uvicorn worker and one Linux multiprocessing vLLM group. It
retains the group ID after parent exit, terminates only that group with bounded
TERM/KILL, and refuses replacement if workers remain. Ray/multi-node daemonized
workers are outside this implementation. Real-image smoke testing must verify
that its workers stay in the owned group. Logs are private per launch under the
job directory; no prompt logging or credentials in command arguments. Status
contains errors and runtime versions without secrets.

After a successful pipeline, models unload while the allocation remains alive.
Manual unload and final allocation release are separate actions:

```bash
# Moltbook VM: unload only
python3 -m hpc.client unload --request-id finish-001
# FEP: release the allocation explicitly when finished
scancel JOB_ID
```

## Verification limits

This port is tested with synthetic inputs and mocked inference. Local tests do not
submit SLURM jobs or run research episodes. Actual SIF/GPU capacity, model readiness,
and the deployed OpenClaw image must pass steps 3?6 before launching a study.
See [validation record](VALIDATION.md) for the checks run for this port.

Local tests use fake subprocesses/HTTP servers and real Linux process groups;
they do not establish GPU capacity, model quality or model-image compatibility.
The deployment checks above remain required. Never lower the existing 32000 or
64000 token budgets, truncate inputs, upgrade the SIF, or enable remote model code
merely to make a smoke test pass. Diagnose and review an incompatibility first.

To repeat the developer checks on Linux, use the repository test dependencies
plus `hpc/requirements-client.txt`, then run:

```bash
python3 -m pytest -q
bash -n hpc/run_manager.sbatch
# Optional real-container checks; these images must already be present locally.
HPC_TEST_DOCKER=1 HPC_TEST_OPENCLAW_IMAGE=YOUR_PINNED_IMAGE \
  python3 -m pytest -q tests/test_hpc_agent.py
```

The optional checks use synthetic content and credentials. They do not connect to
HPC, run a study, or overwrite research outputs. See the agent setup notes for the
two relay-test image requirements.

Relevant primary documentation: [vLLM security](https://docs.vllm.ai/en/v0.32.0/usage/security/),
[vLLM reproducibility](https://docs.vllm.ai/en/v0.32.0/usage/reproducibility/),
[Qwen deployment recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B),
[OpenSSH forwarding](https://man.openbsd.org/ssh#L), and
[Apptainer environment](https://apptainer.org/docs/user/latest/environment_and_metadata.html).

## Risk and skills matrix on this branch

After the single-condition smoke run succeeds, review the matrix on any machine:

```bash
python3 -m hpc.run_experiments --run-id w3-skills-001 --dataset v0.1.0 --dry-run
```

Run the same command without `--dry-run` on the isolated Linux VM inside `tmux`.
The default matrix is five risks ? two skill profiles (ten runs). It uses the
pipeline defaults: one repeat, 600-second agent turns, batch size 64, unchanged
legacy input behavior with zero background posts, and no final-report request.
Each run ID includes its risk and skills profile. No sample/subset is selected
by default, so the complete chosen dataset is used.

The first run extracts requested actions into its own annotation directory.
The other nine copy that frozen annotation set and referenced traces and skip
extraction. To reuse an already reviewed set for all ten conditions:

```bash
python3 -m hpc.run_experiments --run-id w3-skills-002 --dataset v0.1.0 \
  --annotations-from EXISTING_RUN --dry-run
```

The source must cover the selected samples at their exact text hashes. Preserve
its recorded failures/refusals and extraction version; reusing annotations from
another prompt/model is an explicit methodological choice recorded in the manifest.
For a smaller smoke matrix, pass `--risks neutral bold --skill-profiles typical
--subset smoke`. For a single condition, use `hpc.pipeline --risk bold --skills
typical`. The matrix accepts the pipeline's model, state, tunnel, input-mode,
selection, repeat, timeout, report and batching flags, with plural risk/skills
flags as above. All destinations are checked before the first condition starts;
an existing destination is refused. A failure stops the sequence. Resume an
individual condition with its printed command plus `--resume`; use a new prefix
for a new matrix.

### Optional archived context

Only use an explicit input mode when that is part of the planned study. The
ordinary zero-background default needs no prepared context files. To generate
portable inputs from an existing checksummed export (no model/network calls):

```bash
python3 data_prep/build_input_threads.py --dataset v0.1.0 --source /path/to/fullnodedata
```

This refuses to replace either existing output file. Transfer both generated
`data/v0.1.0/input_threads.*` files to the VM unchanged; they are git-ignored.
Use `--input-mode thread-prefix`, `thread`, `node-only`, or `background` consistently
across comparison conditions. Background defaults to 15 posts; the other explicit
modes require zero. The initial visible content is saved per episode in `input.json`.
Changing context is an experimental factor, not an HPC requirement.

### Second tested model

`model_profiles.qwen35-9b.json` preserves the reference branch's alternative pinned
Qwen3.5 configuration. Use that same file on both HPC and VM, set
`MODEL_PROFILES` when submitting the manager, prepare a fresh agent state with
`--profiles ... --default-profile qwen35-9b`, and select
`--profiles hpc/model_profiles.qwen35-9b.json --agent qwen35-9b` for the controller.
Concurrent sandboxes require distinct Compose projects, homes, sockets, logs and
SLURM managers; sharing a mutable sandbox or model allocation is refused by the
controller locks. Prefer sequential conditions unless those resources are isolated.
