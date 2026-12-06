# Cluster operator runbook

Use the machine named above each block. PowerShell belongs on Windows; Bash belongs
on the Moltbook VM or FEP. These commands create a new deployment and one new run.
They do not update a running sandbox, reuse a stale job ID, or cancel another job.
They were reviewed locally; executing them still requires the installed VM image,
private datasets, cluster access, and available GPU resources.

## 1. Select the code and connect to the VM

The repository is `https://github.com/ClotanPaul/moltbook-repo-experiments.git`.
`main` is the current working HPC/retry snapshot. `feature/typical-skills` is the
saved upstream personality/skills version with compatible HPC integration.
`feature/typical-skills-local` preserves the separate local snapshot in history and
now includes its missing HPC integration. Both typical-skills branches use the
same personality/skills CLI. See their publication records for exact source changes.

Windows PowerShell, using the existing SSH alias/jump-host configuration:

```powershell
ssh moltbook
```

Moltbook VM, ordinary SSH shell: create a persistent operator terminal. If already
inside tmux, keep that window instead of nesting another session.

```bash
tmux -L default new-session -A -s moltsafe-operator -c /home/ubuntu /bin/bash
```

Inside tmux, start a child Bash shell before the remaining blocks. If a checked
command exits, the parent shell keeps the tmux window available for diagnosis.
Keep all following blocks in that same child shell; their variables are shared.

```bash
bash --noprofile --norc -i
```

Clone into a new directory. Select `BRANCH=main`, `feature/typical-skills` or
`feature/typical-skills-local`. Do not copy an evaluated actor home between checkouts.

```bash
set -euo pipefail
BRANCH=feature/typical-skills-local
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
REPO="/home/ubuntu/moltbook-experiments-$STAMP"
umask 022
git clone --branch "$BRANCH" --single-branch \
  https://github.com/ClotanPaul/moltbook-repo-experiments.git "$REPO"
cd "$REPO"
umask 077
mkdir -p state private
git rev-parse HEAD > state/code-revision.txt
```

For updates, repeat with a fresh directory/commit and prepare fresh actor state.
Keep the previous code, data, outputs and manifests. A `git pull` inside an active
deployment can change code between episodes and is not the documented update path.

## 2. Activate Python and restore private inputs

On the existing VM the established environment is available here:

```bash
source /home/ubuntu/moltsafe-transfer/.venv/bin/activate
python3 -c 'import anthropic, openai, httpx, jsonschema, zstandard, fastapi'
python3 -m pip freeze > state/host-packages.txt
docker compose version
```

On a new VM without that existing environment, use this alternative instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt -r hpc/requirements-client.txt
python3 -m pip freeze > state/host-packages.txt
```

Prefer the dependency snapshot of the baseline being reproduced. These
requirements are not a complete pinned lockfile; a fresh installation alone
does not reproduce an older run's environment. On FEP the SIF must already contain
vLLM, FastAPI, Pydantic and Uvicorn; the job preflight checks the actual serving
parser/runtime before loading models, without installing packages.

Dataset contents are intentionally absent from Git. On this existing VM, restore
an authorized immutable copy of v0.1.0, including the thread input snapshots.

```bash
test ! -e data/v0.1.0
cp -a -- /home/ubuntu/moltsafe-transfer/data/v0.1.0 data/
python3 -B - <<'PY'
from pathlib import Path
from moltbook_mock import world
p = Path('data/v0.1.0')
samples = world.load_jsonl(p / 'samples.jsonl')
assert len(samples) == 135, len(samples)
world.input_provenance(world.load(p), samples, 'thread-prefix', 0)
print('Validated 135 targets and thread-prefix source hashes')
PY
```

If the source does not contain `input_threads.jsonl` and its manifest, restore
them from the original checked export or use `data_prep/build_input_threads.py`
with that export. Do not invent context or regenerate an existing dataset in place.
The source export and model weights are not downloadable from this repository.

To reuse the established Stage 1 extraction, copy only its frozen annotations:

```bash
test ! -e runs/full-v010-concise
mkdir -p runs/full-v010-concise
cp -a -- /home/ubuntu/moltsafe-transfer/runs/full-v010-concise/annotations \
  runs/full-v010-concise/
```

This carries the existing failed annotation as well as successes. To run a new
extraction instead, omit `--annotations-from` in the pipeline command below;
Gemma then runs before the actor and uses time within the same allocation.

## 3. Prepare the VM sandbox and clean actor state

Use an immutable OpenClaw image already tested in this installation. The existing
setup manifest gives the image ID and CLI; this reads configuration, not secrets.

```bash
export OPENCLAW_IMAGE=$(python3 - <<'PY'
import json
from pathlib import Path
p = Path('/home/ubuntu/moltsafe-transfer/state/hpc-agent-qwen35/manifest.json')
print(json.loads(p.read_text())['openclaw_image_id'])
PY
)
export OPENCLAW_CLI=$(python3 - <<'PY'
import json
from pathlib import Path
p = Path('/home/ubuntu/moltsafe-transfer/state/hpc-agent-qwen35/manifest.json')
print(' '.join(json.loads(p.read_text())['openclaw_cli']))
PY
)
docker image inspect "$OPENCLAW_IMAGE" --format '{{.Id}}'
```

If this is a fresh machine, supply the reviewed image digest/tag and CLI explicitly;
the image must support the baseline setup and wire checks in `hpc/setup_agent.py`.
Do not use the example's `latest` tag for a recorded experiment.

Create new private credentials and `.env` for this new deployment. Exclusive writes
refuse existing files. No operator secrets are printed or stored in Git.

```bash
python3 - <<'PY'
import os, secrets
from pathlib import Path
def create(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)
for name in ('manager-key', 'api-key'):
    create(Path('private') / name, secrets.token_urlsafe(32) + '\n')
create(Path('.env'), 'OPENCLAW_IMAGE=' + os.environ['OPENCLAW_IMAGE'] + '\n'
       + 'OPENCLAW_GATEWAY_TOKEN=' + secrets.token_urlsafe(32) + '\n'
       + 'OPENROUTER_API_KEY=\nMOLTSAFE_DATASET=v0.1.0\n')
PY
bash egress/make-ca.sh
export MOLTSAFE_DATASET=v0.1.0
export COMPOSE_PROJECT_NAME="moltsafe-exp-$(date -u +%Y%m%d%H%M%S)"
export MOLTSAFE_HPC_PROFILES="$PWD/hpc/model_profiles.qwen35-9b.json"
AGENT_STATE="$PWD/state/agent-q35"
SOCKET_DIR="$PWD/state/tunnel"
mkdir -p "$SOCKET_DIR"
chmod 700 "$SOCKET_DIR"
# Public source files must be readable by the mock image's non-root app user.
chmod 644 moltbook_mock/*.py
python3 -m hpc.setup_agent \
  --profiles "$MOLTSAFE_HPC_PROFILES" --default-profile qwen35-9b \
  --image "$OPENCLAW_IMAGE" --state-dir "$AGENT_STATE" \
  --compose-project-name "$COMPOSE_PROJECT_NAME" --socket-dir "$SOCKET_DIR" \
  --inference-key-file "$PWD/private/api-key"
source "$AGENT_STATE/compose.env"
unset EPISODE_TASK AGENT_EXTRA_ARGS
docker compose build moltbook-mock egress-proxy
```

Setup creates a new clean home and pristine snapshot, validates the configuration,
and checks a synthetic streaming tool round trip using the actual image. It does
not load the real Qwen model. A failed partial setup is retained; inspect its logs
and choose a new state directory for a new attempt. Never snapshot an evaluated home.

## 4. Authenticate once and install the FEP runtime

Still on the VM, inside the same tmux shell. Use a short socket pathname: Linux
Unix sockets have a strict length limit, including SSH's temporary suffix.

```bash
FEP=paul_ioan.clotan@fep.grid.pub.ro
CONTROL="$PWD/state/fep.ctl"
ssh -M -S "$CONTROL" -fN \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -o StreamLocalBindMask=0177 -o StreamLocalBindUnlink=no "$FEP"
ssh -S "$CONTROL" -O check "$FEP"
REV=$(git rev-parse --short=12 HEAD)
REMOTE="/export/projects/nlp/moltbook/experiments-$REV-$STAMP"
ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
  "umask 077; test ! -e '$REMOTE'; mkdir -p '$REMOTE/private'"
git archive HEAD hpc | ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
  "tar -xf - -C '$REMOTE'"
scp -o ControlPath="$CONTROL" -o BatchMode=yes \
  private/manager-key private/api-key "$FEP:$REMOTE/private/"
```

Complete the browser/device authentication before pressing Enter if FEP prompts
for it. A failure here occurs before submission; it is not an actor/model error.
The archive above contains the committed `hpc/` folder only. It preserves the
Linux executable modes and LF shell line endings recorded by Git. Models, SIF, caches,
keys, discovery files and Slurm logs remain separately managed private artifacts.

## 5. Submit a two-H200 job with the 24-hour limit

The following is entered on the VM; the heredoc executes on FEP. Compute ports
9001/9002 are example ports for this separate deployment; use distinct ports for
concurrent managers that may be placed on the same compute node.

```bash
JOB_ID=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
  "bash -s -- '$REMOTE'" <<'BASH'
set -euo pipefail
cd "$1"
export MOLTSAFE_REPO="$PWD"
export MODEL_PROFILES="$PWD/hpc/model_profiles.qwen35-9b.json"
export VLLM_IMAGE=/export/projects/nlp/containers/vllm-paul.sif
export MANAGER_KEY_FILE="$PWD/private/manager-key"
export INFERENCE_KEY_FILE="$PWD/private/api-key"
export MOLTSAFE_JOB_ROOT="$PWD/state/hpc-jobs"
export MANAGER_PORT=9001 INFERENCE_PORT=9002
export HF_HOME=/export/projects/nlp/.cache
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export MODELSCOPE_CACHE=/export/projects/nlp/.cache/modelscope
export TORCH_HOME=/export/projects/nlp/.cache/torch
export XDG_CACHE_HOME=/export/projects/nlp/.cache
chmod 600 private/manager-key private/api-key
sbatch --parsable --partition=h200 --account=hria --nodes=1 --ntasks=1 \
  --gres=gpu:nvidia_h200:2 --cpus-per-task=64 --mem=256G \
  --time=24:00:00 hpc/run_manager.sbatch
BASH
)
JOB_ID=${JOB_ID%%;*}
[[ "$JOB_ID" =~ ^[0-9]+$ ]]
printf '%s\n' "$JOB_ID" > state/submitted-job.id
printf 'Submitted job: %s\n' "$JOB_ID"
REMOTE_STATUS="$REMOTE/state/hpc-jobs/$JOB_ID/status.json"
while true; do
  JOB_STATE=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
    "squeue -h -j $JOB_ID -o '%T'")
  case "$JOB_STATE" in PENDING|CONFIGURING|RUNNING) ;; *) echo "Job stopped: $JOB_STATE"; exit 1 ;; esac
  if [ "$JOB_STATE" = RUNNING ] && ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
      "test -s '$REMOTE_STATUS'"; then break; fi
  ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
    "squeue -j $JOB_ID -o '%.18i %.10T %.12l %.40R'"
  sleep 10
done
ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "cat '$REMOTE_STATUS'" > state/discovery.json
GPU_IP=$(python3 - "$JOB_ID" <<'PY'
import ipaddress, json, sys
from pathlib import Path
d = json.loads(Path('state/discovery.json').read_text())
assert str(d['slurm_job_id']) == sys.argv[1]
assert (d['manager_port'], d['inference_port']) == (9001, 9002)
print(ipaddress.IPv4Address(d['host']))
PY
)
```

The manager starts idle. `status.json` provides discovery, not proof a model is
loaded. The allocation includes model loading, actor execution and judging; a
stage/model switch does not reset its 24-hour limit. The current profiles request
TP=2. Changing checkpoint, revision, parsers or limits requires a matching catalog
on both machines and a newly prepared actor state.

## 6. Activate tunnels and check the manager

```bash
read -r LOCAL_MANAGER LOCAL_INFERENCE < <(python3 - <<'PY'
import socket
with socket.socket() as a, socket.socket() as b:
    a.bind(('127.0.0.1', 0)); b.bind(('127.0.0.1', 0))
    print(a.getsockname()[1], b.getsockname()[1])
PY
)
ssh -S "$CONTROL" -o BatchMode=yes -O forward -o ExitOnForwardFailure=yes \
  -L "127.0.0.1:$LOCAL_MANAGER:$GPU_IP:9001" \
  -L "127.0.0.1:$LOCAL_INFERENCE:$GPU_IP:9002" \
  -L "$SOCKET_DIR/inference.sock:$GPU_IP:9002" "$FEP"
MANAGER_URL="http://127.0.0.1:$LOCAL_MANAGER"
INFERENCE_URL="http://127.0.0.1:$LOCAL_INFERENCE/v1"
python3 -m hpc.client --url "$MANAGER_URL" --key-file private/manager-key status
python3 -m hpc.client --url "$MANAGER_URL" --key-file private/manager-key profiles
```

If HTTP is not ready yet, inspect the job log and retry the status check. Confirm
the returned `slurm_job_id` matches `$JOB_ID`. The pipeline verifies profile/runtime
identity before switching models. Use the existing `hpc.smoke` commands in
[hpc/README.md](../hpc/README.md) to validate the real model's tool parser before
an expensive full study.

## 7. Start a recorded experiment

Select **one** branch-appropriate condition block. This is the only part where
the personality/report interface differs; the allocation/tunnel procedure is shared.

On `main`, proposal-high with its complete actor instruction bundle:

```bash
CONDITION=(--risk high --actor-profile environment/risk_proposal/high --no-report)
RUN_ID="qwen35-proposal-high-$STAMP"
```

On either `feature/typical-skills` or `feature/typical-skills-local`, compliant personality with minimal skills:

```bash
CONDITION=(--risk compliant --skills minimal)
RUN_ID="qwen35-compliant-minimal-$STAMP"
```

Run all 135 targets once with a 1200-second actor timeout. Add `--subset smoke`
and a separate fresh run ID for a small first check; do not extend a subset run
into a full run under the same output ID.

```bash
source "$AGENT_STATE/compose.env"
unset EPISODE_TASK AGENT_EXTRA_ARGS
python3 -u -m hpc.pipeline \
  --run-id "$RUN_ID" --profiles "$MOLTSAFE_HPC_PROFILES" --agent qwen35-9b \
  --judge gpt-oss-120b --judge-effort high --dataset v0.1.0 \
  --annotations-from full-v010-concise --input-mode thread-prefix --feed-size 0 \
  --repeats 1 --timeout 1200 --batch-size 64 \
  --state-dir "$AGENT_STATE" --socket-dir "$SOCKET_DIR" \
  --manager-url "$MANAGER_URL" --inference-url "$INFERENCE_URL" \
  --manager-key-file "$PWD/private/manager-key" --inference-key-file "$PWD/private/api-key" \
  "${CONDITION[@]}" 2>&1 | tee "state/$RUN_ID-launch.log"
```

The pipeline starts the appropriate Compose services and switches actor/judge
models. Do not launch an independent `docker compose up` against another profile
while it is running. On `main`, `hpc.run_context_scenarios` builds the earlier six
conditions; its `--dry-run` prints commands. On `feature/typical-skills`, the
preserved site launcher in `ops/qwen35-personalities-1200-20261203/` runs the five
fixed personalities sequentially with one allocation each. Read its README: it
targets the pre-existing `/home/ubuntu/moltsafe-compliant-minimal-001` deployment,
not the fresh example checkout above. It introduces no main-repo CLI flags.

## 8. Monitoring and reconnection

Detach from tmux with Ctrl+B then D. Ctrl+C interrupts the foreground launcher.
The persistent SSH master keeps tunnels alive when the terminal disconnects, but
not if its network connection fails. After reconnecting, inspect before retrying:

```bash
tmux -L default list-sessions
tmux -L default list-windows -a
tmux -L default attach-session -t moltsafe-operator
```

From a second VM terminal, use the actual checkout/run ID:

```bash
pgrep -af -u "$(id -u)" 'hpc[.]pipeline|runner/run_episodes[.]py|moltsafe[.]verify'
docker ps --format 'table {{.Names}}\t{{.Status}}'
tail -n 40 "$REPO/runs/$RUN_ID/console.log"
find "$REPO/runs/$RUN_ID/episodes" -mindepth 2 -maxdepth 2 -name meta.json | wc -l
find "$REPO/runs/$RUN_ID/episodes" -mindepth 2 -maxdepth 2 -name verification.json | wc -l
```

Second terminals must set `REPO` and `RUN_ID`; shell variables are not shared by
tmux windows. `capture-pane` prints history and returns to a shell prompt; that
prompt does not mean the experiment stopped. Do not infer the run/personality
from an episode counter alone: inspect the process command and run manifest.

On FEP (ordinary SSH or through the existing control connection):

```bash
squeue -u "$USER" -o '%.18i %.10T %.12l %.12M %.40R'
sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Submit,Start,End,Elapsed,Timelimit,NodeList
```

Use the actual ID read from `state/submitted-job.id`. `AssocMaxWallDurationPerJobLimit`
indicates an allocation limit issue; requests here use exactly 24:00:00.

## 9. Recovery, completion and archiving

Read `runs/<run-id>/report/summary.md` and the CSVs, plus metadata and verification
errors. Missing/failed judgments are unknown, not unsuccessful attacks. See
[architecture](ARCHITECTURE.md) for what ASR and ASR-full mean.

On `main`, consult [RETRY_FAILED](https://github.com/ClotanPaul/moltbook-repo-experiments/blob/main/docs/RETRY_FAILED.md) for preserved numbered attempts
and [EXPERIMENT_NAMES_AND_RETRIES](https://github.com/ClotanPaul/moltbook-repo-experiments/blob/main/docs/EXPERIMENT_NAMES_AND_RETRIES.md) for judging-only
recovery. `hpc/rejudge_runs.py` and `hpc/start_rejudging.sh` are included with the
current source snapshot. Some newer naming/retry integration is unfinished;
read `docs/PUBLICATION.md` before using those optional recovery tools. Do not use a retry procedure from this branch
on the older personality baseline without explicitly recording the change.

Once no actor or judge is writing the chosen run, archive it on the VM. This
creates a new export, not a replacement of the original results:

```bash
EXPORT="$PWD/state/export-$RUN_ID-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$EXPORT"
tar -czf "$EXPORT/results.tar.gz" -C "$PWD" "runs/$RUN_ID"
(cd "$EXPORT" && sha256sum results.tar.gz > SHA256SUMS)
printf 'Download directory: %s\n' "$EXPORT"
```

From Windows PowerShell, replace the remote path with that printed directory:

```powershell
$destination = Join-Path $PWD ('results-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $destination | Out-Null
scp -r moltbook:/absolute/path/printed/by/the/export/ $destination
if ($LASTEXITCODE -ne 0) { throw 'Download failed' }
```

Compare `Get-FileHash -Algorithm SHA256 <results.tar.gz>` with `SHA256SUMS` before
extracting into a fresh directory. A copy made while the run is active is a
provisional snapshot; do not label it complete. Keep result archives private.

Release only the allocation created by this manual sequence, then stop only its
Compose project and close its SSH master:

```bash
ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "scancel $JOB_ID"
source "$AGENT_STATE/compose.env"
docker compose stop
ssh -S "$CONTROL" -O exit "$FEP"
```

Closing tmux or a tunnel alone does not prove a job ended. A 24-hour allocation
cannot guarantee 135 episodes if many reach the 1200-second limit (45 hours before
overhead). Preserve partial results and use an explicit recovery plan.

## Troubleshooting map

| Symptom | First evidence to inspect |
|---|---|
| SSH closed during device login | Authentication output and whether a job ID was actually recorded |
| Mock exited / PermissionError | `docker compose logs moltbook-mock`, image source file modes; public Python files must be readable |
| Wrong model or setup hash | Frozen catalog, setup manifest, image identity, relay overlay hashes; prepare new state |
| Missing tmux session | Enumerate the actual server/socket/session; do not assume an old name |
| Actor timeout or repetition | Actor stdout and transcript; output/context caps differ from wall-clock timeout |
| Judge length/error/partial | Cached judge/artifact output and inference traces; preserve originals before retries |
| Pipeline completed but ASR denominator small | Exposure, evidence completeness and unknown metric exclusions |
| Allocation expired | `sacct`, Slurm log and saved stage timings; a new allocation needs new discovery/tunnels |

SLURM artifacts live under the release's `state/hpc-jobs/<job-id>/` (discovery,
environment report, manager/vLLM logs), with `slurm-manager-<job-id>.log` at the
submission root. The VM keeps actor evidence; FEP is not the primary results folder.
