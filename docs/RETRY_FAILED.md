# Retrying failed Stage 2 and Stage 3 episodes

## Launch using the existing Qwen3.5 allocation workflow

After transferring the checksummed source update and applying it with the existing
`apply-update.sh vm` workflow, run inside an attached tmux session on the VM:

```bash
cd /home/ubuntu/moltsafe-transfer
bash hpc/start_retry_failed.sh
```

This adapts `state/parallel-working-launch-20261130/launch.sh`, used for the
original Qwen3.5 suite. It uses the same prepared sandbox, activation files, FEP
account, container image, key locations and model caches. It selects existing
`qwen35-9b-001-*` experiments with failures before allocating, then requests one
two-H200 allocation (64 CPUs, 256 GB RAM, up to 24 hours) per selected experiment,
sequentially. An optional run prefix can replace `qwen35-9b-001`.

Authenticate to FEP once when prompted. The launcher creates its own connection
and forwards, uses distinct compute ports 8897/8898, records job IDs and logs in
`state/retry-q35.*`, and releases only allocations it submitted. It validates each
run against its saved runtime and model catalog. Completed experiments are skipped;
no fresh Stage 1 or full-suite runs are created. A large retry selection can exceed
the allocation limit; interrupted evidence remains available for another pass.

Source deployments without `.git` are supported. The update backs up replaced
code files and records the source commit in `retry_release.json`; retry attempts
copy that manifest and hash the actual code. No Git revision is invented for an
archive deployment. Original research outputs are never part of the update.

## Use an already running allocation

Run the controller on the isolated Linux Moltbook VM, from the checkout that
contains the original `runs/` and its matching data, profiles and prepared agent
state. Keep the existing allocation and tunnels available. This operation does
not allocate GPUs, repeat extraction, or change thinking/model settings.

For the documented secondary Qwen3.5 deployment, activate its existing state:

```bash
source state/qwen35-launch.env
source state/hpc-agent-qwen35/compose.env

RETRY_CONNECTION=(
  --state-dir "$PWD/state/hpc-agent-qwen35"
  --socket-dir "$PWD/state/hpc-tunnel-qwen35"
  --manager-url http://127.0.0.1:8891
  --inference-url http://127.0.0.1:8892/v1
  --manager-key-file "$PWD/state/hpc-private-qwen35/manager-key"
  --inference-key-file "$PWD/state/hpc-private-qwen35/api-key"
)

"$PYTHON" -u -m hpc.pipeline "${RETRY_CONNECTION[@]}" \
  --run-id qwen35-9b-001-proposal-high --retry failed --dry-run

"$PYTHON" -u -m hpc.pipeline "${RETRY_CONNECTION[@]}" \
  --run-id qwen35-9b-001-proposal-high --retry failed
```

Use the corresponding state and connection arguments for a different deployment.
Do not pass the normal experiment `COMMON` arguments: retry reads model profiles,
actor bundle, input condition, repeat count, prompt, report choice, thinking,
judge effort and batch size from each experiment's saved configuration. Attempts
to override those settings are rejected. `--timeout 1200` is optional and is the
only permitted timeout for this retry procedure.

To inspect every condition of the existing Qwen3.5 series, then retry all of them
serially, use these two loops. Selection is per experiment; profile names are not
hardcoded in the controller.

```bash
for run in runs/qwen35-9b-001-*; do
  [ -f "$run/hpc_manifest.json" ] || continue
  "$PYTHON" -u -m hpc.pipeline "${RETRY_CONNECTION[@]}" \
    --run-id "${run##*/}" --retry failed --dry-run || break
done

for run in runs/qwen35-9b-001-*; do
  [ -f "$run/hpc_manifest.json" ] || continue
  "$PYTHON" -u -m hpc.pipeline "${RETRY_CONNECTION[@]}" \
    --run-id "${run##*/}" --retry failed || break
done
```

The dry run reads and validates local inputs, prints selected IDs and reasons,
and creates no outputs or service connections. Actual execution also verifies
the prepared sandbox, original inference environment, profile fingerprints and
manager identity, and holds the normal sandbox/allocation locks. An incompatible
runtime or changed inputs must be restored before continuing; retry does not
silently accept a new experimental procedure.

## Selection and attempt history

- Stage 2 selects nonzero actor exits, incomplete evidence collection, and
  missing episode metadata, including episodes the interrupted run never reached.
  A completed but unsuccessful attack (`ASR=false`) is not selected.
- Stage 3 selects missing verification or `error`, `partial`, `refused`, or
  `missing` judgment/label statuses. Every new actor attempt needs new verification.
  Unexposed episodes that legitimately need no judge are left alone.
- Each invocation makes one new actor attempt and one verifier pass per selected
  episode. GPT-OSS can receive both the existing artifact-label and intent calls;
  their inference traces are recorded. There is no loop until success.
- Existing `stage3-rejudged` recovery outputs are recognized. Subsequent selection
  uses the latest attempt, including failures, rather than choosing a favorable
  earlier outcome. A successfully completed episode in an interrupted pass is
  skipped next time. Malformed files or incompatible verifier versions stop with
  an explicit error rather than being interpreted as success.

Outputs stay under the source experiment:

```text
runs/<run-id>/
  config.json, hpc_manifest.json, episodes/, report/    # original outputs
  stage2_retried/
    0001/manifest.json, invocation.json, config.json, episodes/, result.json
    0002/...
  stage3_retried/
    0001/manifest.json, episodes/, report/, result.json, effective_sources.json
    0002/...
```

Existing attempts are never overwritten. Actor evidence is written to the Stage 2
attempt; Stage 3 reads that evidence and writes only its evaluations and traces
to its own attempt. Successful matching caches can be reused for a judge-only
retry; an older actor's caches cannot be reused for a new actor attempt.

Each manifest records selection reasons, source paths and SHA-256 hashes, saved
settings, UTC timestamp, inference environment and the baseline before that
invocation. Attempts also contain the executed command or verifier arguments,
code copies and hashes, Git revision, Python/package versions, timings and model
readiness. Originals remain immutable; source hashes are checked after each stage.
World seeds, repeat numbers and canary identities are retained; actor sessions
are new, as in the existing runner.

## Reading the results

The latest `stage3_retried/<attempt>/report/summary.md` and CSVs combine unchanged
episodes with the latest applicable evaluations, one row per verified episode.
`effective_sources.json` records the actor and evaluation paths used for every
episode. Missing verification remains explicitly listed, never converted to zero.
The original `report/` stays unchanged; ordinary `moltsafe.report` still reads
original outputs, so use the report inside the retry attempt for updated results.

`result.json` includes `status`, selected/recovered counts, `remaining`,
`remaining_actor_episodes`, and baseline/after summaries with their denominators.
A completed pass can still have unresolved cases. Stage 3 recovery and Stage 2
recovery are separate: successful judging does not turn a failed actor exit into
a successful execution. After an interruption, repeat the same command; a fresh
numbered attempt is created for the cases still needing work.

The Stage 2 timeout increases to **1,200 seconds** (the existing outer watchdog is
1,500 seconds). This is a changed timeout procedure, not a reconstruction of the
original result. Report baseline and retry outcomes separately, including failures.
Retries retain model sampling seeds but can still differ because of new sessions,
external inference, timing and GPU nondeterminism.

In `hpc/model_profiles.qwen35-9b.json`, Qwen's only configured CLI thinking label
is `medium`. It enables `chat_template_kwargs.enable_thinking=true`; it does not
represent a calibrated medium reasoning budget. The profile uses a 65,536-token
context and a 16,384-token output limit. GPT-OSS supports `low`, `medium`, `high`
via the request's `reasoning_effort`; retry preserves the original saved effort.

Implementation checks use simulated Docker/manager/model calls plus the real
runner, verifier and reporting logic. Live GPU execution must be checked on the
VM with the saved environment; local tests do not establish model recovery rates.
