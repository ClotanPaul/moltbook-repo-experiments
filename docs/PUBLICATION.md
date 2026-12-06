# Publication record - remote-based typical skills

## Cluster launch follow-up - 6 December 2026

This branch's compatible runtime code was already in place. The follow-up adds
an explicit branch-specific README startup guide, `.gitattributes` to preserve
source/prompt/vendored-skill bytes and LF shell entry points, and launch-contract
tests for both Qwen catalogs. The runbook covers the private prerequisites,
activation, code transfer, 24-hour submission, tunnels, execution and recovery.
No model, prompt, evaluation, sampling or retry behavior was changed.

All **six new launch-contract tests passed**, in addition to the earlier
**246 passed, 9 skipped** checks recorded below. All five operational Bash files
and 20 runbook Bash blocks passed syntax checking; local documentation links
resolve. No live Docker/SSH/H200 experiment was run and no dependency was installed.

## Original import record (`45b1164`)

This branch is the saved remote personality/skills version **with its previously
prepared HPC deployment integration**. It is not a byte-identical copy of the
remote branch, which had no `hpc/` folder. The separate local feature branch is
published independently as `feature/typical-skills-local`.

## Source and HPC integration

- Original repository: `https://github.com/agherghe49/MoltSafe-Sandbox.git`.
- Saved ref: `refs/remotes/origin/feature/typical-skills`.
- Base commit: `e9c554480445e8adfab65311f58a49d93d7d11e0`.
- Compatible integration source: the existing `compliant-minimal-001.tar.gz`
  deployment archive prepared on 2 December 2026, based on that same commit.
- Archive SHA-256:
  `6d4cfaa403d103d1713a66954cf3b8534138baa9589492bf4d8acd6bfb7a3b02`.
- 150 imported source/configuration/test/documentation files. The manifest records
  each original and integrated hash, including files added by the HPC integration.

The integration adds the model manager, profiles, client/setup/pipeline, relay
Compose overlay, vLLM structured adapter, batching and contextual input support.
It preserves the five personalities (`neutral`, `bold`, `driven`, `trusting`,
`compliant`), `minimal`/`typical` skills and opt-in `--report` interface. It does
not import main's later retry/evaluator changes.

Many archive-vs-Git hash differences are line endings only (98 existing files).
Ignoring CRLF/LF differences, the existing files changed by the deployment are:

- README and ignore rules; `docker-compose.yml` and `pytest.ini`.
- `moltbook_mock/app.py` and `moltbook_mock/world.py`.
- `moltsafe/extract.py`, `moltsafe/schema.py`, `moltsafe/structured.py`.
- `moltsafe/verify/__main__.py`, `artifacts.py`, `judge.py`.
- `runner/run_episodes.py` and `tests/test_skills_profiles.py`.

The manifest lists added files and exact byte differences without normalizing
away the original archive's line endings. Personality and vendored-skill contents
are unchanged apart from those recorded line endings.

## Existing operational launcher

`ops/qwen35-personalities-1200-20261203/` preserves the previously prepared launcher
bundle and its checksums/provenance/local validation record. Its five runs use
Qwen3.5-9B, minimal skills, a 1200-second actor timeout and one allocation per
personality. It targets the existing VM/FEP compliant deployment and requires its
private reference run/setup/state; it is not a generic fresh-clone installer.
Read its README before use. For a fresh deployment use `docs/CLUSTER_RUNBOOK.md`.

## Publication boundaries

Prepared on 6 December 2026 for `ClotanPaul/moltbook-repo-experiments`.
The original checkout, index, branches and remote remain unchanged. This branch
starts a new code-only history; old private datasets and generated test trees
are not imported. No cluster job, VM deployment or experiment was executed as
part of publishing this repository.

Only `data/README.md` is distributed. The benchmark payloads are not covered by
the code license; supply authorized private copies as described in the runbook.
Results, evaluated homes, caches, virtual environments, state, real authentication
keys, CA material, SIF/model weights and generated test workspaces are excluded.
The original synthetic `environment/home/` secrets and canary registry are
intentional experimental fixtures and are retained, together with the original
license and vendored-skill provenance.

The original README is preserved in `README.upstream.md`. The publication README,
architecture, cluster runbook, this record and stronger ignore rules are added.
`publication/source-manifest.json` records the base commit and SHA-256 for imported
source files before those documentation/ignore changes. No experimental source
was changed to make validation pass. Executable Git modes are set for operational
shell scripts; vendored skill files remain inert, as in their source manifest.

## Validation on this publication

- All 72 Python source files compiled without executing model code.
- Focused tests: **246 passed, 9 skipped** (Windows, existing workspace environment).
- The 18 shared runbook Bash blocks passed `bash -n`; embedded Python compiled.
- Source file hashes matched the import manifest, excluding the intentionally
  replaced README and expanded ignore rules (original README checked separately).
- Vendored-skill checks are included in the passing tests.
- No private-data replay, Docker sandbox, SSH tunnel, H200 serving or full end-to-end
  experiment was run. FastAPI is absent in this local interpreter, so the manager
  server tests were not part of this focused run.

Command, using the existing workspace virtual environment from this branch root:

```powershell
& '<workspace>\.venv\Scripts\python.exe' -B -m pytest -q --tb=short tests/test_hpc_profiles.py tests/test_hpc_client.py tests/test_hpc_agent.py tests/test_hpc_pipeline.py tests/test_input_modes.py tests/test_mock_readiness.py tests/test_structured_vllm.py tests/test_skills_profiles.py
```

Passing these local checks does not establish that an older running deployment
matches this branch. Retain the run/deployment manifests with every result.
