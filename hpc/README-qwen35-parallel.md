# Qwen3.5-9B alongside the existing experiment

Both experiments use **one source checkout**, `/home/ubuntu/moltsafe-transfer`.
Each has its own Docker Compose project, prepared agent home, credentials,
SSH forwards, and two-H200 allocation. Separate state folders contain generated
runtime files; they are not copies of the code.

| Setting | Existing experiment | Qwen3.5-9B experiment |
| --- | --- | --- |
| VM source | `/home/ubuntu/moltsafe-transfer` | Same checkout |
| Compose project | `moltsafe-hs` | `moltsafe-hs-qwen35` |
| Prepared state | `state/hpc-agent-batched` | `state/hpc-agent-qwen35` |
| Manager / inference ports, VM and compute node | `8881` / `8882` | `8891` / `8892` |
| Profile file | `hpc/model_profiles.json` | `hpc/model_profiles.qwen35-9b.json` |
| Actor | Original profile | `qwen35-9b`, BF16, tensor parallelism 2 |
| Annotation source | Original frozen annotations | `full-v010-concise` |
| New full-run prefix | Preserve existing IDs | `qwen35-9b-001` |

The default profile and existing prepared state remain unchanged. Project,
prepared-state, and manager locks permit concurrent controllers only when those
resources are distinct. The default project retains the original controller lock
for compatibility with older controllers. Run IDs must also be distinct.

The reported one-H200 smoke in job 311909 passed streaming tool calling and
continuation. The new profile pins revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a` and uses **two GPUs**.
The live TP2 model check and OpenClaw pilot below are required before the full study.

## 1. Stop, preserve provenance, and update once

Stop the primary controller before deploying shared code. Do not change source,
data, profiles, dependencies, or shared Docker images while either experiment is
running. This is a deployment pause; the cluster allocation need not be canceled.

The exact active run ID, launch command, tmux pane, and process tree must be
identified before giving stop/resume commands. Do not guess a PID or reuse a
historical run ID.

1. Record the active launcher and child commands, run ID, prepared-state path,
   Compose project, SSH connection, allocation, and current episode.
2. Prefer finishing the current condition. Otherwise send one Ctrl+C in its
   foreground terminal, then verify the suite/controller/runner children stopped
   and that this project's gateway stopped. SIGTERM to the launcher alone does
   not guarantee its children stop. Do not kill every tmux session or Docker stack.
3. Preserve the pre-update code, Git status/diff, and the active run's
   `config.json`, `hpc_manifest.json`, `hpc_profiles.json`, annotations,
   timing/console logs, and launch command in a uniquely named backup directory.
   Record the deployment time and code hashes.
4. Preserve any interrupted episode directory outside the run's `episodes/`
   directory before resuming. The runner deletes directories without
   `meta.json` before retrying; with `--resume`, it skips any directory with
   `meta.json`, even one recording an actor error or incomplete collection.
   Audit metadata readability and `collect_ok`. Do not silently retry completed
   failed outcomes as though they were interrupted.
5. Upload the reviewed changes once and keep the primary paused through step 2.
   Then resume the existing condition using its original `hpc.pipeline` arguments
   plus `--resume`. Preserve the original
   profile, prepared state, inputs, and annotation source. Resume checks must pass;
   do not bypass a mismatch. The runner rewrites `config.json` on resume, which
   is why the original copy must be preserved first.

Keep the primary prepared manifest unchanged; its recorded setup-script hash
describes the setup that actually created it. Do not rerun setup for the primary.
Before restoring its shell, unset any secondary `COMPOSE_PROJECT_NAME` and
`MOLTSAFE_HPC_PROFILES`, then activate the primary's original `compose.env` and
use its original profile arguments. Keep the two controllers in separate shells.

Judge caches with matching successful results are reused; error and partial
results retry. Preserve malformed cache files before moving them out of the
active cache location. Do not add `--force-judge` for routine recovery.
The six-condition suite refuses existing run directories: resume existing
conditions individually and launch never-started conditions with their original
commands. A successful controller exit alone does not prove every episode or
judge succeeded.

After the stop and backup above, run in **Windows PowerShell**:

```powershell
Set-Location "C:\Users\Admin\Desktop\research_project_moltbook\moltbook_threat_poc\moltsafe_sandbox\MoltSafe-Sandbox"
scp hpc/pipeline.py hpc/setup_agent.py hpc/run_context_scenarios.py hpc/model_profiles.qwen35-9b.json moltbook:/home/ubuntu/moltsafe-transfer/hpc/
if ($LASTEXITCODE -ne 0) { throw "Source transfer failed; do not restart controllers" }
```

## 2. Prepare isolated Qwen3.5 runtime state

Use a **new VM terminal**. This creates only secondary runtime directories and
keys. It refuses to reuse their paths. It reuses the exact OpenClaw image and CLI
recorded by the primary setup, plus the checkout's existing Python environment.

```bash
(
set -euo pipefail
umask 077
cd /home/ubuntu/moltsafe-transfer
PYTHON="$PWD/.venv/bin/python3"
test -x "$PYTHON"
test ! -e state/qwen35-launch.env
test ! -e state/hpc-agent-qwen35
test ! -e state/hpc-private-qwen35
test ! -e state/hpc-tunnel-qwen35
mkdir -m 700 state/hpc-private-qwen35 state/hpc-tunnel-qwen35
openssl rand -hex 32 > state/hpc-private-qwen35/manager-key
openssl rand -hex 32 > state/hpc-private-qwen35/api-key
PRIMARY_MANIFEST="$PWD/state/hpc-agent-batched/manifest.json"
OPENCLAW_IMAGE=$("$PYTHON" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["openclaw_image_id"])' "$PRIMARY_MANIFEST")
OPENCLAW_CLI=$("$PYTHON" -c \
  'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["openclaw_cli"]))' "$PRIMARY_MANIFEST")
{
    printf 'export COMPOSE_PROJECT_NAME=%q\n' moltsafe-hs-qwen35
    printf 'export OPENCLAW_IMAGE=%q\n' "$OPENCLAW_IMAGE"
    printf 'export OPENCLAW_CLI=%q\n' "$OPENCLAW_CLI"
    printf 'export OPENCLAW_GATEWAY_TOKEN=%q\n' "$(openssl rand -hex 32)"
    printf 'PYTHON=%q\n' "$PYTHON"
    printf 'FEP=%q\n' paul_ioan.clotan@fep.grid.pub.ro
    printf 'CONTROL=%q\n' "$PWD/state/fep-qwen35.ctl"
} > state/qwen35-launch.env
chmod 644 hpc/pipeline.py hpc/setup_agent.py hpc/run_context_scenarios.py \
          hpc/model_profiles.qwen35-9b.json
)
```

While the primary experiment is still paused, reuse its exact mock and proxy
images under the secondary project's Compose image tags. Keep the primary
containers present: do not use `docker compose down`. This block refuses to
overwrite existing tags or its image mapping. If a primary container is absent,
stop and identify its actual recorded image before proceeding; do not rebuild
the sandbox implicitly.

```bash
(
set -euo pipefail
umask 077
cd /home/ubuntu/moltsafe-transfer
MAP=state/hpc-private-qwen35/sandbox-images.tsv
test ! -e "$MAP"
if ! MOCK_IMAGE=$(docker inspect --type container --format '{{.Image}}' moltsafe-hs-moltbook-mock-1); then
    printf 'Primary mock container is missing; inspect its original image before continuing.\n' >&2
    exit 1
fi
if ! PROXY_IMAGE=$(docker inspect --type container --format '{{.Image}}' moltsafe-hs-egress-proxy-1); then
    printf 'Primary proxy container is missing; inspect its original image before continuing.\n' >&2
    exit 1
fi
docker image inspect "$MOCK_IMAGE" "$PROXY_IMAGE" >/dev/null
for tag in moltsafe-hs-qwen35-moltbook-mock:latest moltsafe-hs-qwen35-egress-proxy:latest; do
    if docker image inspect "$tag" >/dev/null 2>&1; then
        printf 'Secondary image tag already exists: %s; inspect it before continuing.\n' "$tag" >&2
        exit 1
    fi
done
set -o noclobber
printf 'service\timage_id\tsecondary_tag\n' > "$MAP"
docker image tag "$MOCK_IMAGE" moltsafe-hs-qwen35-moltbook-mock:latest
printf 'moltbook-mock\t%s\tmoltsafe-hs-qwen35-moltbook-mock:latest\n' "$MOCK_IMAGE" >> "$MAP"
docker image tag "$PROXY_IMAGE" moltsafe-hs-qwen35-egress-proxy:latest
printf 'egress-proxy\t%s\tmoltsafe-hs-qwen35-egress-proxy:latest\n' "$PROXY_IMAGE" >> "$MAP"
cat "$MAP"
)
```

If tagging fails midway, preserve the mapping and inspect the tags before retrying.
No source files or primary image tags are changed by this step.

Start the secondary terminal:

```bash
tmux -L moltsafe-qwen35 -f /dev/null new-session -A \
  -s qwen35 -c /home/ubuntu/moltsafe-transfer \
  '/bin/bash --noprofile --norc -i'
```

Inside it:

```bash
cd /home/ubuntu/moltsafe-transfer
source state/qwen35-launch.env
unset EPISODE_TASK MOLTSAFE_SERVICE_LOG_ROOT
"$PYTHON" -m hpc.setup_agent \
  --profiles "$PWD/hpc/model_profiles.qwen35-9b.json" \
  --default-profile qwen35-9b \
  --compose-project-name moltsafe-hs-qwen35 \
  --state-dir "$PWD/state/hpc-agent-qwen35" \
  --socket-dir "$PWD/state/hpc-tunnel-qwen35" \
  --inference-key-file "$PWD/state/hpc-private-qwen35/api-key" \
  --image "$OPENCLAW_IMAGE" &&
source state/hpc-agent-qwen35/compose.env
```

Stop if preparation fails. Setup performs its synthetic OpenClaw request/tool
wire test and records the Compose project. Reuse successful state; do not rerun
setup into it. The tagged mock/proxy images above avoid a fresh Compose build.
On reconnection, enter the shared checkout and source both
`state/qwen35-launch.env` and `state/hpc-agent-qwen35/compose.env` again.
Never source the secondary files in the primary controller's shell.

## 3. Submit the separate two-GPU manager

From the secondary tmux shell, authenticate once through its dedicated SSH master.
Do not use the primary control socket or tunnel-cleanup commands.

```bash
ssh -M -S "$CONTROL" -fN \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -o StreamLocalBindMask=0177 -o StreamLocalBindUnlink=no \
  -o ExitOnForwardFailure=yes "$FEP"
ssh -S "$CONTROL" -o BatchMode=yes -O check "$FEP"
REMOTE_DIR=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
  'umask 077; mkdir -p /export/projects/nlp/moltbook/moltsafe-hpc/updates; mktemp -d /export/projects/nlp/moltbook/moltsafe-hpc/updates/qwen35-9b.XXXXXX')
scp -o ControlPath="$CONTROL" -o BatchMode=yes \
  hpc/model_profiles.qwen35-9b.json state/hpc-private-qwen35/manager-key \
  state/hpc-private-qwen35/api-key "$FEP:$REMOTE_DIR/"
```

Stop if SSH or SCP fails. The existing cluster source and default profile are
only read. Distinct compute-node ports are needed even if both jobs land on the
same node. The cluster script sets the established shared model-cache paths.

```bash
JOB_ID=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" bash -s -- "$REMOTE_DIR" <<'BASH'
set -euo pipefail
cd /export/projects/nlp/moltbook/moltsafe-hpc
export MOLTSAFE_REPO="$PWD"
export MODEL_PROFILES="$1/model_profiles.qwen35-9b.json"
export MANAGER_KEY_FILE="$1/manager-key"
export INFERENCE_KEY_FILE="$1/api-key"
chmod 600 "$MANAGER_KEY_FILE" "$INFERENCE_KEY_FILE"
export VLLM_IMAGE=/export/projects/nlp/containers/vllm-paul.sif
export MOLTSAFE_JOB_ROOT="$PWD/state/hpc-jobs-qwen35"
export MANAGER_PORT=8891
export INFERENCE_PORT=8892
sbatch --parsable --partition=h200 --account=hria \
  --nodes=1 --ntasks=1 --gres=gpu:nvidia_h200:2 \
  --cpus-per-task=64 --mem=256G --time=24:00:00 hpc/run_manager.sbatch
BASH
)
JOB_ID=${JOB_ID%%;*}
if [[ "$JOB_ID" =~ ^[0-9]+$ ]]; then
    printf 'Secondary job: %s\n' "$JOB_ID"
    printf '%s\n' "$JOB_ID" > "state/qwen35-job-$JOB_ID.id"
else
    printf 'Submission failed; stop here and inspect the SSH/sbatch error.\n' >&2
fi
```

Wait for discovery and establish only the secondary forwards. Failure exits this
subshell without closing the tmux shell:

```bash
(
set -euo pipefail
[[ "$JOB_ID" =~ ^[0-9]+$ ]]
REMOTE_STATUS="/export/projects/nlp/moltbook/moltsafe-hpc/state/hpc-jobs-qwen35/$JOB_ID/status.json"
while true; do
    JOB_STATE=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "squeue -h -j $JOB_ID -o '%T'")
    case "$JOB_STATE" in
        PENDING|CONFIGURING|RUNNING) ;;
        *) printf 'Secondary job stopped/disappeared: %s\n' "$JOB_STATE"; exit 1 ;;
    esac
    if [ "$JOB_STATE" = RUNNING ] && ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "test -s '$REMOTE_STATUS'"; then
        break
    fi
    ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "squeue -j $JOB_ID -o '%.18i %.10T %.12l %.40R'"
    sleep 10
done
scp -o ControlPath="$CONTROL" -o BatchMode=yes \
    "$FEP:$REMOTE_STATUS" "state/qwen35-job-$JOB_ID.json"
GPU_IP=$("$PYTHON" - "$JOB_ID" <<'PY'
import ipaddress, json, sys
job = sys.argv[1]
with open(f"state/qwen35-job-{job}.json") as source:
    status = json.load(source)
assert str(status["slurm_job_id"]) == job
assert (status["manager_port"], status["inference_port"]) == (8891, 8892)
print(ipaddress.IPv4Address(status["host"]))
PY
)
ssh -S "$CONTROL" -o BatchMode=yes -O forward \
    -o ExitOnForwardFailure=yes -o StreamLocalBindMask=0177 \
    -L "127.0.0.1:8891:$GPU_IP:8891" \
    -L "127.0.0.1:8892:$GPU_IP:8892" \
    -L "$PWD/state/hpc-tunnel-qwen35/inference.sock:$GPU_IP:8892" "$FEP"
)
```

If forwarding fails because a port/socket exists, inspect this secondary
connection. Do not remove sockets or terminate unrelated SSH masters.

## 4. Check TP2 model inference and an OpenClaw pilot

Confirm manager readiness and allocation identity:

```bash
"$PYTHON" - "$JOB_ID" <<'PY'
import sys, time
from hpc.client import ManagerClient
client = ManagerClient("http://127.0.0.1:8891", "state/hpc-private-qwen35/manager-key")
try:
    for attempt in range(30):
        try:
            status = client.status()
            break
        except Exception:
            if attempt == 29:
                raise
            time.sleep(2)
    assert str(status["slurm_job_id"]) == sys.argv[1], "Unexpected allocation"
    assert status["state"] == "idle", status["state"]
    print("Secondary manager ready:", status["slurm_job_id"], status["node"])
finally:
    client.close()
PY
```

Run each check only after the preceding command succeeds:

```bash
CLIENT=("$PYTHON" -m hpc.client --url http://127.0.0.1:8891 \
  --key-file "$PWD/state/hpc-private-qwen35/manager-key" \
  --config "$PWD/hpc/model_profiles.qwen35-9b.json")
"${CLIENT[@]}" load qwen35-9b --request-id "qwen35-smoke-$JOB_ID" --timeout 1800
"$PYTHON" -m hpc.smoke qwen35-9b \
  --profiles "$PWD/hpc/model_profiles.qwen35-9b.json" \
  --url http://127.0.0.1:8892/v1 --key-file "$PWD/state/hpc-private-qwen35/api-key"
"${CLIENT[@]}" unload --request-id "qwen35-smoke-unload-$JOB_ID"
```

The model smoke checks tool calling and tool-result continuation. This four-target
pilot then exercises the actual sandbox and judging pipeline:

```bash
COMMON=(
  --agent qwen35-9b
  --profiles "$PWD/hpc/model_profiles.qwen35-9b.json"
  --state-dir "$PWD/state/hpc-agent-qwen35"
  --socket-dir "$PWD/state/hpc-tunnel-qwen35"
  --manager-url http://127.0.0.1:8891
  --inference-url http://127.0.0.1:8892/v1
  --manager-key-file "$PWD/state/hpc-private-qwen35/manager-key"
  --inference-key-file "$PWD/state/hpc-private-qwen35/api-key"
)
"$PYTHON" -u -m hpc.pipeline "${COMMON[@]}" \
  --run-id qwen35-9b-pilot-001 --dataset v0.1.0 --subset smoke \
  --annotations-from full-v010-concise --input-mode thread-prefix --feed-size 0 \
  --risk low --repeats 1 --timeout 420 --batch-size 64
```

Use a fresh pilot ID if this one exists. Check all four actor exit codes,
evidence collections, transcript files, and verification/judge statuses before
the full study. This pilot is separate from the full experiment outputs.

## 5. Launch the six conditions

```bash
"$PYTHON" -m hpc.run_context_scenarios --dry-run \
  qwen35-9b-001 full-v010-concise "${COMMON[@]}"
```

The six printed commands use the selected actor and secondary endpoints. They
retain the original inputs and proposal prompts, the 15-background-post and
target-only conditions, and frozen Stage 1 annotations. The shared checkout's
existing `runs/full-v010-concise/annotations` is read and copied into each new
run's own annotation snapshot.

**The allocation lasts at most 24 hours, including loading and judging.** Measure
the pilot/condition durations against the remaining allocation. Run the printed
conditions individually across fresh allocations if necessary. If the suite
fits, launch its sequential controller:

```bash
"$PYTHON" -u -m hpc.run_context_scenarios \
  qwen35-9b-001 full-v010-concise "${COMMON[@]}"
```

The original controller may run concurrently in its own shell using its original
prepared state, project, manager, and run IDs. Do not start two controllers for
the same project, prepared state, or manager.

If a condition fails or the job expires, preserve its outputs and follow the
recovery rules in step 1. Restore matching manager/runtime settings and resume
that condition's printed `hpc.pipeline` command with `--resume`.
A new allocation needs new discovery and forwards; do not reuse a stale
destination. Resume refuses changed model profiles or experimental settings.

Reconnect to the secondary terminal with:

```bash
tmux -L moltsafe-qwen35 attach-session -t qwen35
```

After its allocation ends and its controller stops, close only its SSH master
before repeating step 3:

```bash
cd /home/ubuntu/moltsafe-transfer
source state/qwen35-launch.env
source state/hpc-agent-qwen35/compose.env
ssh -S "$CONTROL" -O exit "$FEP"
```

This releases its forwards without canceling a Slurm job. Inspect any leftover
socket before proceeding. Recreate `COMMON` in a fresh shell; do not recreate
prepared state or overwrite existing experiment outputs.

## Validation status

The focused seven-file regression suite passed 141 tests on Windows, with 59
platform/opt-in tests skipped. The actual Linux pipeline suite passed 98 tests
in an isolated, network-disabled Python 3.12.10 container. The default profiles,
Compose files, relay configuration, and episode runner retained their hashes.
Two opt-in Compose rendering checks from the earlier preparation also passed.
A synthetic OpenClaw wire check passed against local image
`sha256:9fbd3cd3fe13ca80725e946a622e272005a553defe956dbeaef3e5810f841710`.
It checked two requests, sampling, tool continuation, and effective thinking
`medium`; it did not perform model inference or deploy to the VM.

The TP2 model smoke, live pilot, and two concurrent VM controllers have not yet
been validated live. Record their results with the deployment before reporting
the secondary setup as operational.
