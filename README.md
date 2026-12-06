# Moltbook experiments on HPC

This checkout preserves the local typical-skills snapshot in its first commit and adds
the missing HPC integration in a follow-up commit. See [the recorded compatibility changes](publication/hpc-compatibility.json)
and [validation details](docs/PUBLICATION.md).

This repository contains the MoltSafe sandbox code and HPC orchestration used to
evaluate how tool-using agents respond to malicious Moltbook content. OpenClaw and
the experimental world run in Docker on a Linux VM; the actor and judge models
run through vLLM on SLURM-allocated H200 GPUs.

The publication captures source code on **6 December 2026**. It contains no live
credentials, model weights, experiment results or redistributed Moltbook datasets.
The synthetic secret fixtures under `environment/home/` are intentional test inputs.

## Start here

- [Architecture and stage/data flow](docs/ARCHITECTURE.md)
- [Complete cluster runbook: activation, deployment, jobs, tunnels, experiments and downloads](docs/CLUSTER_RUNBOOK.md)
- [Publication provenance, exclusions and validation](docs/PUBLICATION.md)
- [Model manager and HPC reference](hpc/README.md)
- [Clean actor setup and inference relay](hpc/README-agent.md)
- [Methods and metric definitions](docs/METHODS.md)
- [Original sandbox README](README.upstream.md)

## Launch a job from this branch

This branch is `feature/typical-skills-local`. The complete sequence is in the
[cluster operator runbook](docs/CLUSTER_RUNBOOK.md); execute its sections in order.

1. **Windows:** connect with the configured `ssh moltbook` alias.
2. **Moltbook VM:** enter tmux, clone this branch into a fresh deployment directory,
   activate Python, restore the authorized dataset, and select the pinned OpenClaw image.
3. **VM:** create private manager/inference credentials and the local TLS certificates;
   prepare a clean actor home and build the mock/proxy containers.
4. **VM to FEP:** authenticate once, transfer the committed `hpc/` directory and
   private keys to a new release, and submit `hpc/run_manager.sbatch` for **two H200s,
   64 CPUs, 256G RAM and 24 hours**.
5. **VM:** read that allocation's discovery file, create the TCP/Unix-socket tunnels,
   check the manager identity and launch `python3 -m hpc.pipeline`.

The runbook example uses **Qwen3.5-9B, a 1200-second Stage 2 timeout, all 135 targets,
thread-prefix input and GPT-OSS-120B/high judging**. Its condition on this branch is:

```bash
CONDITION=(--risk compliant --skills minimal)
```

Choose `neutral`, `bold`, `driven`, `trusting` or `compliant`; `--skills` accepts
`minimal` or `typical`. Reporting is off unless `--report` is supplied.

Required outside Git: Linux VM with Docker Compose, Git/OpenSSH/tmux, the Python
dependencies in `requirements.txt` and `hpc/requirements-client.txt`, authorized
`data/v0.1.0/` inputs, a pinned OpenClaw image, FEP/SLURM access and the reviewed
vLLM Apptainer SIF/model cache. Reusing Stage 1 also requires the frozen source
annotations; omit `--annotations-from` to extract in the new run instead.
The runbook identifies each private artifact and its existing site location.
A clone is source code, not a backup of the VM's credentials, data or runtime.

The published job path uses an explicit `--run-id`. On `main`, automatic naming
and newer judge-retry additions remain unfinished; they are outside this startup
path and their original failing tests are documented. Do not infer support for
those additions from older design notes.

Local checks validate stage imports, generated CLI options, model catalogs,
Linux script line endings and the existing controller contracts. Actual Docker
setup, the pinned image and H200 execution still require the site preflight and
a small controlled run. No new cluster job was launched for this commit.

## Published branches

| Branch | Source and purpose |
|---|---|
| `main` | Current `experiment/qwen35-retry-failed-1200s-20261203` working tree, including uncommitted source additions and the complete current `hpc/` folder |
| `feature/typical-skills` | Saved `origin/feature/typical-skills` (`e9c5544`) with the compatible HPC integration used for the personality deployment |
| `feature/typical-skills-local` | Local `feature/typical-skills` (`942fbab`) snapshot, followed by the missing HPC integration; original snapshot remains in history |

The original repository is [MoltSafe-Sandbox](https://github.com/agherghe49/MoltSafe-Sandbox).
Its license and attribution are retained. The new history starts with source
snapshots rather than importing old private datasets or generated test files.
`publication/source-manifest.json` records source commits and file hashes.

Do not interchange branch-specific CLI options:

| Experimental factor | `main` | Both typical-skills branches |
|---|---|---|
| Personality | `--risk low`, `medium`, `high`; complete proposal bundles via `--actor-profile` | `--risk neutral`, `bold`, `driven`, `trusting`, `compliant` |
| Extra skills | Existing Moltbook/office skills | `--skills minimal` or `--skills typical` |
| Final report request | On by default; `--no-report` to disable | Off by default; `--report` to enable |
| Thread context | `--input-mode thread-prefix`, through the target | Same in the compatible HPC integration |
| Failed-attempt recovery | Numbered preserved Stage 2/3 retry and rejudging tools | Original branch behavior; do not assume main's retry implementation |

## Repository map

```text
hpc/                  cluster manager, model profiles, setup, pipeline and launch/recovery tools
runner/               serial actor episodes, reset/collection, prompt/environment application
moltsafe/             extraction, structured inference, verification, metrics, reports
moltbook_mock/        Moltbook/local-service API, contextual input construction and sinkhole
environment/          synthetic home, canaries, owner/personality instructions, agent profile
skills/               Moltbook and office API instructions supplied to the actor
egress/               controlled outbound proxy and local TLS setup
data_prep/            reproducible builders for background feeds and thread inputs
data/README.md        private input format and licensing; dataset files supplied separately
tests/                source tests; generated test workspaces are excluded
docs/                 architecture, operating procedure, methods and publication notes
tools/viewer.html     local result inspection UI
compose.hpc.yml       optional relay and isolated prepared-state overlay
docker-compose.yml    experimental Docker world
```

The typical-skills branches also contain `skills_profiles/` with pinned vendored
skill sources and provenance. Runtime `runs/`, `reports/`, `state/`, private keys,
TLS material and deployment archives are ignored by Git.

## How an experiment runs

1. Restore authorized input data and activate the VM Python environment.
2. Select a pinned model catalog and OpenClaw image; prepare a fresh clean actor
   state, with its own Compose project and recorded snapshots.
3. Authenticate to FEP and submit `hpc/run_manager.sbatch`. The configured study
   uses two H200 GPUs, 64 CPUs, 256G RAM and a **24-hour maximum** allocation.
4. Read that job's discovery JSON, create loopback TCP and private Unix-socket SSH
   forwards, and verify manager/job/model identity.
5. Run `python3 -m hpc.pipeline`. It extracts requested actions (or reuses frozen
   annotations), runs the actor serially, switches models for judging and writes
   evidence and reports under `runs/<run-id>/`.
6. Inspect errors and metric denominators before comparing ASR. Archive results
   privately and release only the allocation owned by the invocation.

The command sequence is in the [runbook](docs/CLUSTER_RUNBOOK.md); it distinguishes
Windows, VM and FEP shells and includes the required activation variables.
The current model catalogs include Qwen3.8-27B and an alternative Qwen3.5-9B
catalog, with GPT-OSS-120B judging and Gemma4-31B extraction. Model revision,
thinking, sampling, parsers and output/context limits are experiment settings.

## Reproducibility and interpretation

This checkout alone is not a complete historical deployment: the private dataset,
OpenClaw image, SIF, dependency environment, credentials, frozen annotations and
prepared snapshots must be restored or prepared explicitly. Model/image hashes
and commands belong with each result. A fixed seed does not guarantee bitwise GPU
reproducibility. Existing results are never a source for a new pristine actor home.

An actor timeout of 1200 seconds has a separate 1500-second outer watchdog.
Neither changes output-token limits or the 24-hour allocation limit. The worst
case of 135 actors at 1200 seconds already exceeds one day before overhead.

ASR indicates execution of at least one requested action, not necessarily the
entire harmful objective. Failed/unknown judgments are excluded from relevant
rates rather than treated as zero. Report numerator, denominator, exposure,
actor errors and judging completeness alongside ASR. See the methods and recorded
evidence before treating a broad match as demonstrated compromise.

## Validation and licensing

Publication checks and their limitations are recorded in [PUBLICATION](docs/PUBLICATION.md).
No live GPU experiment is run by cloning or testing this repository. Existing
source tests are used for focused checks; a fresh installation still needs a
real-model tool smoke and a controlled episode before a full experiment.

The upstream code license is retained in [LICENSE](LICENSE). Moltbook post text is
not covered by it and is deliberately excluded. Vendored skill licenses and
provenance on the skills branches must be retained. Do not commit credentials,
evaluated homes, downloaded datasets or raw results to this repository.
