# HPC port validation — 2026-12-02

Implemented on `feature/typical-skills`, based on `e9c554480445e8adfab65311f58a49d93d7d11e0`.
The reference `experiment/working-hpc-20261202` remained at
`9b8d0d0db2a055f007c1f3d3828c407f2e3c1964`. No branch checkout, commit, job submission,
remote model call, or research-output regeneration was performed.

## Scope and scientific controls

Imported the reference branch's SLURM manager, pinned model profiles, private
inference relay, fresh OpenClaw setup, vLLM structured adapter, bounded batching,
input-context support, annotation snapshots and inference traces. Adapted the
controller to this branch's five risk levels and minimal/typical skills. Added a
ten-condition launcher that extracts once or uses an explicitly selected frozen
annotation source. Complete actor overrides and the reference branch's proposal
launchers were not imported.

AST comparisons against the starting HEAD confirmed unchanged `RISK_LEVELS`,
`SKILLS_PROFILES`, `TASK_ACT`, `TASK_REPORT`, `RESET`, extraction prompt/schema/version
(`extract-v6`), and both judge prompts/schemas. The world remains w3; no environment,
vendored-skill content, benchmark dataset, or existing research output was edited.
HPC generation budgets and pinned model settings are recorded separately and
match the reference infrastructure; they are not claims of equivalence to cloud
providers. Skills hashing now sorts POSIX relative paths explicitly on every OS.

Run manifests freeze model profiles, setup/runtime identity, task/risk/skills,
source-file hashes and dataset-file hashes. Changes are rejected on resume and
between stages. Run-local annotation copies preserve manual/reviewed precedence
and failed/refused extraction records. Each run has separate service logs and
a separate generated skills directory.

## Local checks

Environment: Windows, Python 3.12, existing parent-repository virtual environment;
pytest 9.0.3, openai 2.44.0, httpx 0.28.1 and jsonschema 4.26.0. Missing test-only
packages were installed into ignored `tests/_runtime/hpc-port-deps-20261202`, with
no changes to the existing environment:

```powershell
& ..\..\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --no-deps `
  --target tests/_runtime/hpc-port-deps-20261202 `
  fastapi==0.115.14 starlette==0.46.2 uvicorn==0.32.1
```

Final focused command, run from the sandbox repository root:

```powershell
$env:PYTHONPATH = "$PWD\tests\_runtime\hpc-port-deps-20261202"
$env:PYTHONUTF8 = '1'
& ..\..\.venv\Scripts\python.exe -m pytest -q `
  tests/test_hpc_agent.py tests/test_hpc_annotations.py tests/test_hpc_client.py `
  tests/test_hpc_experiments.py tests/test_hpc_manager.py tests/test_hpc_outputs.py `
  tests/test_hpc_pipeline.py tests/test_hpc_profiles.py tests/test_hpc_smoke.py `
  tests/test_input_modes.py tests/test_mock_readiness.py tests/test_batching.py `
  tests/test_structured_vllm.py --basetemp=tests/_runtime/hpc-port-focused-20261202
```

Result: **297 passed, 13 skipped**. Coverage includes matrix forwarding, frozen
annotations, immutable snapshots, stage ordering, manager identity changes,
changed source/data/instruction rejection, structured output validation, trace
preservation/redaction, readiness and batching. On Windows, controller tests use
a synthetic lock for controller decisions; they do not establish Linux flock
semantics. The 13 skips require Linux process groups/flock or opt-in containers.

Additional checks:

```text
python -m compileall -q hpc moltsafe runner moltbook_mock data_prep tests/test_hpc_experiments.py
bash -n hpc/run_manager.sbatch
git diff --check
```

These passed. The shell check used Git for Windows Bash. Docker Desktop's Linux
engine was unavailable, so real container and Compose integration checks were
not run. Model/SIF compatibility and GPU capacity remain deployment checks.

The broad Windows run (before the final six provenance tests were added) used
UTF-8 mode, Git's `usr/bin` on PATH, and:

```text
python -m pytest -q --basetemp=tests/_runtime/hpc-port-tests-20261202-c
```

Result: **489 passed, 14 skipped, 8 failed**. Every failure reproduced in an isolated
copy of the starting HEAD under the same Windows/fixture conditions:

- Windows path separators in dataset paths, exported tar member names and the two
  sinkhole marker tests;
- Git/Bash integration with Windows paths and the synthetic registry listener;
- vendored-skill byte hashes after Windows CRLF conversion;
- the pre-existing untracked `environment/risk_proposal.zip` being read as text by
  the planted-file test.

The baseline had **197 passed, 1 skipped, 9 failed**; its extra failure was the
historical minimal-skills hash test's Windows path separator, now expressed using
the original Linux POSIX path convention. All four vendored-skill hashes were
independently checked against committed Git blobs and match `SOURCES.json`.
The untracked ZIP and prepared context files were left untouched.

Logs and disposable baseline files remain under ignored `tests/_runtime/`.
Pytest now excludes that directory from collection.

## Deployment checks still required

Use the [launch guide](README.md) on the isolated Linux VM and HPC: validate the
actual SIF and allocated GPUs, establish private SSH forwards, prepare a fresh
OpenClaw state, pass its image-specific tool/sampling check, run the real-model
smokes, and run a small sandbox condition before the full matrix. No local test
establishes model quality, long-context capacity, cluster reachability or actual
OpenClaw-image compatibility. Keep seeds, revisions, runtime and manifests with
results; GPU execution and batching may still be nondeterministic.
