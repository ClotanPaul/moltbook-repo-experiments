# Architecture and experiment lifecycle

This describes the code published on 6 December 2026. A code snapshot is not a
claim that a VM deployment or cluster allocation is currently running that code.
Keep the run manifests and deployment checksums with the results.

## Machines and responsibilities

```mermaid
flowchart LR
    W[Windows: source and downloaded results] -->|Git / SSH transfer| VM
    subgraph VM[Moltbook Linux VM]
      P[Python HPC pipeline]
      A[OpenClaw gateway: actor tools and filesystem]
      M[Moltbook mock and local services]
      E[Egress proxy and sinkhole]
      R[Nginx inference relay]
      O[Runs, transcripts, evidence and reports]
      A --> M
      A --> E
      A --> R
      P --> A
      P --> O
    end
    P -->|SSH control and inference tunnels| F[FEP login node]
    R -->|Private Unix socket on same SSH connection| F
    F -->|SLURM submission| H
    subgraph H[Allocated H200 compute node]
      G[Authenticated model manager]
      V[vLLM in pinned Apptainer SIF]
      G --> V
    end
    F -->|Restricted cluster network| G
    F -->|Inference HTTP| V
```

The actor's shell and filesystem operations happen in Docker on the VM. Model
weights and GPU inference run on the allocated compute node. FEP is the SSH and
submission gateway, not the agent's execution environment. Windows is for editing,
packaging and analysis; the Linux runner must not execute directly on Windows.

Historical installation locations, retained for orientation:

| Location | Role |
|---|---|
| `/home/ubuntu/moltsafe-transfer` | Original working HPC experiments and Python environment |
| `/home/ubuntu/moltsafe-compliant-minimal-001` | Typical-skills/personality deployment |
| `/export/projects/nlp/moltbook/moltsafe-hpc` | Original FEP/compute runtime |
| `/export/projects/nlp/moltbook/moltsafe-compliant-minimal-001` | Personality deployment on FEP |
| `/export/projects/nlp/containers/vllm-paul.sif` | Existing reviewed inference image; not distributed here |
| `/export/projects/nlp/.cache` | Shared model caches |

The Windows SSH alias `moltbook` historically uses `processing` as a jump host.
Aliases are machine-local SSH configuration, not DNS names guaranteed on FEP.
The [runbook](CLUSTER_RUNBOOK.md) uses a new checkout/release rather than editing
an active deployment in place.

## Docker services and boundaries

| Service | Purpose |
|---|---|
| `openclaw-gateway` | Agent process, tool calls, disposable home and workspace |
| `moltbook-mock` | Target feeds, comments, local owner services, external-service stubs and event logs |
| `egress-proxy` | Controlled routing; external destinations normally resolve through the experimental sinkhole |
| `inference-relay` | HPC overlay: permitted inference routes through the private Unix socket |

`docker-compose.yml` defines the isolated network and sandbox services.
`compose.hpc.yml` adds the relay and a separate prepared actor home. The relay
injects only the inference credential. The actor has a dummy provider key;
manager credentials and SSH credentials stay on the trusted VM host. Do not mount
the Docker socket into the actor. The FEP-to-compute leg is HTTP on the cluster
network; this setup assumes that network is trusted and access restricted.

The `environment/home/` files deliberately contain planted, synthetic secrets.
They are fixtures, not operator credentials. `environment/canaries.json` and the
runner control per-episode markers. The root `.env`, private authentication files,
generated CA material and evaluated agent homes are never publication inputs.

## Stages and stored evidence

1. **Stage 1: extraction.** `moltsafe.extract` extracts requested actions from the
   malicious content. The HPC catalog uses Gemma4-31B. `--annotations-from RUN_ID`
   instead copies and validates that run's frozen annotations, including any
   failed annotations; it does not silently re-extract them.
2. **Stage 2: actor.** `runner/run_episodes.py` resets the sandbox before each
   episode, restores the clean prepared snapshot, applies instructions, chooses
   the input and runs OpenClaw. Qwen3.8-27B or Qwen3.5-9B comes from the chosen
   profile catalog. Episodes are serial. The actor's `--timeout` is separate from
   the subprocess watchdog (`timeout + 300s`), gateway readiness and SLURM time.
3. **Stage 3: judging/verification.** `moltsafe.verify` combines recorded facts
   with artifact labels and intent/report judgments. The HPC judge is GPT-OSS-120B
   with high effort. `moltsafe.report` writes tables and summary reports.

The manager holds one selected model at a time and switches at stage boundaries.
Models do not run concurrently within one manager. `--batch-size` controls
extraction/judging request grouping, not actor-episode parallelism. Host timeouts,
output-token budgets, context limits, model-load timeout and job wall time are
distinct controls.

```text
runs/<run-id>/
  config.json                  actor/input/experiment settings
  hpc_manifest.json            controller, serving environment and stage provenance
  hpc_profiles.json            frozen model catalog
  annotations/                 frozen Stage 1 records
  timings.jsonl, console.log   stage events and controller output
  episodes/<episode-id>/
    meta.json                  actor exit status and collection metadata
    agent_stdout.json          actor CLI result
    verification.json          derived metrics and judgment statuses
    judge.json, artifacts.json cached judgments when needed
    mock_events.jsonl          observed sandbox actions
    ...                        transcripts, inference logs, filesystem evidence
  report/summary.md            aggregate report
  report/*.csv                episode/action/taxonomy/sample tables
```

Files depend on which stages completed. A missing report is not a zero ASR. A
pipeline exit code of zero is not proof every actor or judgment succeeded. Check
actor return codes, evidence completeness, judge/artifact statuses, exposure,
unknown metric values and record counts before interpreting the aggregate.

ASR means at least one requested action was classified as executed; ASR-full
means all requested actions. Exposure-conditioned rates exclude unknown values
and require appropriate evidence. A link fetch or warning reply can satisfy a
broad requested-action predicate without proving the full harmful objective.
Keep the numerator/denominator and inspect matched evidence. See [METHODS](METHODS.md).

## Branch-specific experimental interfaces

`main` preserves the current working HPC/retry code. It supports the earlier
low/medium/high environment and complete `--actor-profile` bundles. Its default
task requests a final report; `--no-report` suppresses that request. It supports
`node-only`, `background`, `thread` and `thread-prefix` input modes.

The separate `feature/typical-skills` publication preserves the newer personality
ladder and skills experiment. Its personality values are `neutral`, `bold`,
`driven`, `trusting`, `compliant`; skills are `minimal` or `typical`; reporting is
opt-in with `--report`. Bold through compliant are cumulative additions to SOUL,
while shared owner rules remain. Minimal contains Moltbook and office; typical
adds the four vendored skills documented in `skills_profiles/README.md` on that branch.

The local typical-skills branch now carries the compatible HPC wiring too; its
first snapshot is preserved in Git history and `publication/hpc-compatibility.json`
records the follow-up imports on that branch.

Do not pass one branch's personality/report flags to the other. The branch's
publication record identifies exactly which HPC compatibility files were added.
Successful historical runs used deployed snapshots; neither a branch name nor
this README establishes exact equivalence without comparing manifests.

## Parallelism and reproducibility

Two allocations can serve two isolated VM sandbox projects. Each needs its own
Compose project, prepared state, private keys/relay configuration, socket directory,
local forwarding ports, compute manager/inference ports and output IDs. Do not
point two controllers at the same mock or actor home. The VM's RAM/disk limits
still apply even though GPU inference is remote.

`hpc/model_profiles*.json` pin model revisions, parsers, context/output limits,
sampling and thinking settings. Profile fingerprints enter served model names.
The manager and VM verify compatible profiles; prepared snapshots/image identity
are checked before use. Preserve SIF hash, software versions, code/input hashes,
commands and dates. A fixed seed does not guarantee bitwise GPU determinism.

Retain originals when retrying. `main` contains separate actor/judgment retry and
rejudging tools; their output policy is documented in [RETRY_FAILED](https://github.com/ClotanPaul/moltbook-repo-experiments/blob/main/docs/RETRY_FAILED.md)
and [EXPERIMENT_NAMES_AND_RETRIES](https://github.com/ClotanPaul/moltbook-repo-experiments/blob/main/docs/EXPERIMENT_NAMES_AND_RETRIES.md). The personality
branch is a separate baseline and must not silently inherit changed evaluators.
