# Experiment names and judgement retries

## Experiment and output names

New HPC pipeline runs and standalone actor runs default to:

`<model>-<context>-<actor>-<report>-f<feed>-r<repeats>-t<seconds>-<config10>-<UTC>`

The output directory is exactly `runs/<run-id>/`. For example, a generated name
has the shape `qwen35-9b-tp-proposalhigh-nr-f0-r1-t420-<hash>-20261202T183000Z`.
The ten hexadecimal characters are derived from the settings, not supplied by
hand. The readable prefix is shortened if necessary to respect the existing
80-character ID limit; the complete hash and settings remain in
`experiment_name.json`.

Context abbreviations: `tp` = thread-prefix, `thread` = full thread, `node` =
node-only, `bg` = background, `legacy` = omitted input mode. Actor tags distinguish
`risklow`/`riskmedium`/`riskhigh`, complete `proposal<risk>` bundles, and custom
`actor<risk>` bundles. `rpt` asks for a final report; `nr` does not. `r` is the
experimental repeat count, never the number of judge retries.

For the HPC pipeline, the hash includes dataset version, subset/sample selection,
input mode, feed size, risk, complete actor bundle contents, report choice,
repeats, timeout, all three model-profile fingerprints, extraction/judge effort,
annotation source, batch size, and judge retry limit. The actor profile contains
its file hashes and exact task. Connection URLs, credentials, prepared-state
paths and `--resume` do not define the name. Standalone actor runs hash the actor
settings available at that entry point, including selected sample IDs and task.

The name is a configuration identifier, not complete provenance. Dataset/input,
code, runtime, environment and prepared-state identities still belong in the
existing run manifests. Reusing an annotation source name does not assert that
its contents are unchanged; the annotation snapshot records those hashes.

Preview an HPC name locally, without Docker, inference or output writes:

```bash
python -m hpc.pipeline --print-run-id --dataset v0.1.0 \
  --agent qwen35-9b --profiles hpc/model_profiles.qwen35-9b.json \
  --input-mode thread-prefix --risk high \
  --actor-profile environment/risk_proposal/high --no-report --timeout 420
```

For the six-condition suite, omit the prefix or use `auto`:

```bash
python -m hpc.run_context_scenarios auto full-v010-concise --dry-run
```

The suite prints six concrete commands with resolved IDs. Save those commands
before execution if the previewed names must be reused: a later invocation gets
a later timestamp. The suite's existing forwarded connection/model options still
apply; it also forwards `--judge-retries`. Dataset v0.1.0, timeout 420, one repeat,
batch size 64 and the six scenario settings remain the suite's fixed defaults.

Explicit legacy `--run-id` and suite prefixes remain accepted. Existing runs are
never renamed. Resume requires the exact ID; `--resume` with an automatic ID is
rejected. New actor runs refuse an output directory that already contains actor
outputs. A timestamp collision must be resolved with a new run, not an overwrite.

## One retry per unsuccessful judgement

Artifact and intent/report judgements now use at most two logical calls per
uncached judgement: the original attempt plus one retry on `error`, `partial`,
or `refused`. Artifact coverage is validated before deciding whether to retry.
The same prompt, schema, model, effort, sampling and output budget are used again.
Fatal exceptions, missing credentials and cancellation propagate; they are not
converted into successful results. Retries do not guarantee recovery.

`--judge-retries 1` is the default in `moltsafe.verify` and `hpc.pipeline`.
Use `--judge-retries 0` for an explicitly recorded single-attempt evaluation.
Matching successful caches are still reused. Changed artifact labels can change
the intent prompt and therefore invalidate an otherwise successful intent cache.
`--force-judge` still bypasses successful caches; routine recovery should omit it.

Every new judgement saves full normalized attempts under
`episodes/<id>/judgement_attempts/{artifacts,judge}/<invocation-id>/`.
`previous.json` preserves the old cache byte for byte, if present. Each
`attempt-N.json` records timestamps, status, output and response/trace metadata.
The selected cache records the retry-policy version, attempt count and paths.
The final attempt is selected regardless of whether it is more favorable or has
more labels; a second failure remains a failure. No third attempt is automatic.
An explicit later verifier invocation gets its own bounded attempt budget.

SDK transport retries are disabled for judge requests so hidden SDK retries do
not multiply this limit. Cloud extraction retains its existing SDK defaults;
the vLLM client already disables SDK retries. Extraction gains no logical retry loop.
Existing Anthropic server-side fallback behavior remains controlled by
`--no-fallbacks` and its served-model metadata.

The retry policy changes the evaluation procedure. Report first-attempt failures,
recoveries and unresolved cases separately. Do not compare first-pass and retried
rates without identifying the policy. Existing HPC manifests did not record the
new flag and will fail the strict pipeline resume comparison; preserve them and
use a separately recorded judge-only recovery or their original code, rather
than editing manifests to bypass the check. Judge-only recovery cannot fix actor
failures, missing exposure, or failed Stage 1 annotations.

## Preserved judge-only recovery

The recovery command selects `error`, `partial`, and `refused` artifact/intent
judgements, and does not launch actors. It works for any actor model. Start with
a read-only plan (no model client or output files):

```bash
.venv/bin/python -m moltsafe.verify.recover --run-dir runs/R --dry-run
```

With the original judge loaded and the original profile/runtime environment
configured, the downloaded Qwen runs use:

```bash
.venv/bin/python -m moltsafe.verify.recover --run-dir runs/R \
  --judge-model vllm/gpt-oss-120b --effort high --batch-size 64 \
  --judge-retries 1 --output-name stage3-retried
```

Repeat `--run-dir` to cover more runs. `R` is the exact original run directory
name. Before execution, set `MOLTSAFE_HPC_PROFILES` to its saved
`hpc_profiles.json`, `VLLM_BASE_URL` and `VLLM_API_KEY_FILE` to the authenticated
inference tunnel, and `MOLTSAFE_HPC_RUNTIME_FINGERPRINT` to the hash of the
**currently verified** manager environment. The HPC handoff describes how to
check that environment against the original manifest and acquire controller and
allocation locks. Do not copy an old fingerprint to disguise a changed runtime.
Runs using different saved profiles/runtimes require separate invocations.

The destination is `runs/R/stage3-retried/`. It contains:

- `episodes/`: copies of all available evaluation caches, with selected episodes
  reassessed against the original actor evidence. Successful unchanged episodes
  stay byte-identical. Old cache trace references still refer to the source run;
  new traces and attempt records live in the recovery folder.
- `report/`: a complete combined report of available verified episodes.
- `recovery_manifest.json`: selected IDs, original input hashes, command,
  environment/package versions, code hashes and retry settings; `code/` and
  `annotations/` preserve the code and annotation inputs used.
- `recovery_result.json`: baseline/recovered summaries, actual new call counts,
  recovered episodes, unresolved failures, and episodes still lacking evaluation.

Original reports, caches and actor evidence are not changed. Existing recovery
directories are refused. An interrupted recovery remains preserved and lacks a
completion result; inspect it before planning another pass with a fresh name.
Episodes never verified are reported separately and are not silently folded into
this failure-only recovery. A stale verifier version, changed model/effort, or
vLLM profile, batch-size or runtime-fingerprint mismatch is rejected before
creating recovery outputs, to avoid silently mixing methodologies.

## Starting from the updated VM repository

After deploying the changes to the main `/home/ubuntu/moltsafe-transfer`
checkout with experiments stopped, run in an attached tmux session:

```bash
cd /home/ubuntu/moltsafe-transfer
bash hpc/start_rejudging.sh --output-name stage3-rejudged
```

This entry point uses that checkout and its existing `.venv`. It preflights the
eight known `context-scenarios-002/003/004` runs and all `qwen35-9b-*` runs,
acquires controller/state locks, and submits one fresh 24-hour H200 allocation
using the established primary FEP configuration. It checks the original judge
profiles/runtime and loads only the judge. FEP authentication is interactive.
Only its own new allocation is cancelled at exit; launch records remain under
`state/rejudge.*`. No actor episodes or Stage 1 extraction are launched.

The requested output name is `stage3-rejudged` for this batch. Existing output
folders are refused. Runs without failed/partial/refused judgements are skipped;
episodes never verified remain explicitly reported as missing. Qwen3.5's actor
model, compaction settings, sampling and timeouts are not changed by this update.
