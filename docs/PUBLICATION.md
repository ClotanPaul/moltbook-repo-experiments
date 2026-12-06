# Publication record - local typical-skills snapshot

## Cluster launch follow-up - 6 December 2026

The current branch now has the missing connections required by its existing HPC
controller. `publication/hpc-compatibility.json` records every file imported from
compatible commit `45b1164` and its before/after hashes. The change includes:

- Runner experiment identity, prepared-state paths, per-run service logs and mock readiness.
- Archived input modes and acknowledgment hashes, including thread-prefix.
- vLLM structured calls, model/runtime-aware caches, batched extraction/judging,
  trace capture and frozen per-run annotation lookup.
- Corresponding existing test integration and portable path ordering.

Personality prompts, default reporting behavior, model catalogs, judge prompts,
action-matching predicates and metric definitions are unchanged. Stage 1 retains
this branch's existing extractor prompt; main's later retry/evaluator changes
are not imported. This repairs a non-launchable snapshot; it does not retroactively
change any old run or claim that old outputs used this exact code.

The original local vendored skills had CRLF bytes inconsistent with their reviewed
`SOURCES.json` checksums. The follow-up restores the compatible source's LF bytes
only: skill words/versions and the recorded upstream checksums are unchanged.
Those files remain non-executable. Linux shell entry points also use LF, and
`.gitattributes` preserves file bytes across platforms. The original source
manifest continues to describe the first snapshot; the compatibility manifest and
Git diff record the follow-up.

Validation: **302 passed, 9 skipped, 2 deselected**. The two deselected checks need
a Linux shell (`test_reset_applies_the_risk_level_of_the_run`) and the omitted
private pilot dataset (`test_the_pilot_world_is_complete_and_benign`). Vendored
checksums, both Qwen catalogs, real stage CLI interfaces, input modes, annotation
contracts, batching and synthetic structured inference are covered. All four
operational shell files and 20 runbook Bash blocks passed syntax checking;
local documentation links resolve.

No dependencies were installed, data/results regenerated, or live cluster jobs
started. The README documents the external data, image, credentials and runtime
requirements and directs a site preflight before an experiment.

Focused command, from this branch using the existing workspace interpreter:

```powershell
& '<workspace>\.venv\Scripts\python.exe' -B -m pytest -q --tb=short tests/test_hpc_launch_contract.py tests/test_hpc_profiles.py tests/test_hpc_client.py tests/test_hpc_agent.py tests/test_hpc_pipeline.py tests/test_hpc_experiments.py tests/test_input_modes.py tests/test_mock_readiness.py tests/test_structured_vllm.py tests/test_skills_profiles.py tests/test_batching.py tests/test_structured.py tests/test_runner.py tests/test_world.py -k 'not test_reset_applies_the_risk_level_of_the_run and not test_the_pilot_world_is_complete_and_benign'
```

## Original import record (`e8adf61`)

The first commit was an archival snapshot with incomplete HPC integration.
It remains available at `e8adf61`. The current branch adds the integration
described above and can use the personality launch sequence in the runbook.

## Source

- Original repository: `https://github.com/agherghe49/MoltSafe-Sandbox.git`.
- Local ref: `refs/heads/feature/typical-skills`.
- Commit: `942fbab7d4abacaf4f304fb771e62a30c6ee75fd`.
- 150 source/configuration/test/documentation files, including its 18 `hpc/` files.
- Experimental source is preserved byte-for-byte from that commit. Private data
  and the thousands of accidentally tracked generated test-runtime files are
  excluded. `publication/source-manifest.json` records the retained file hashes.
- No compatible runner/world/structured code from another branch is substituted.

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

## Validation and known limitations

All 68 Python source files compiled, and imported source hashes matched. Compilation
checks syntax, not the integration between modules. An actual CLI import check:

```powershell
& '<workspace>\.venv\Scripts\python.exe' -B -m hpc.pipeline --help
```

failed at the original snapshot, before a job could start:

```text
ImportError: cannot import name 'experiment_settings' from 'runner.run_episodes'
```

`hpc/pipeline.py` imported that function, but the original snapshot's runner did not define
it. Static inspection also found missing thread-input helpers/CLI wiring and
vLLM structured-backend integration expected by its HPC additions. Fixing only the
first import would not establish a working HPC pipeline. These limitations existed
in the source branch. They are preserved in the first commit and resolved by the
explicit compatibility follow-up, with per-file provenance.

The shared runbook's 18 Bash blocks passed syntax checking, but its runnable
examples target `main` and compatible `feature/typical-skills`, not this snapshot.
No cluster submission or full experiment was attempted on this branch.
