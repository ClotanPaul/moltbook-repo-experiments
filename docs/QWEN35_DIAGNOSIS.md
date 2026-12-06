# Qwen3.5-9B diagnosis — 2026-12-02

## Evidence and scope

This is a diagnosis of a historical snapshot, not a fresh remote benchmark.
The source is the VM diagnostic transcript referenced in `readme_agent.txt`:
the workspace parent's `.agents/attachments/`
`fabc7a1c-8fe9-409f-95da-af7045782e60/Pasted text.txt`.
It groups recorded actor errors and provides example episode IDs. Full Qwen3.5
raw run directories are absent from the downloaded Qwen3.8 archive.

The four completed conditions contain 132 nonzero actor exits out of 540
episodes (24.4%): thread-prefix 20/135, proposal-low 27/135, proposal-medium
47/135, proposal-high 38/135. Their mutually exclusive recorded terminal causes:

| Recorded cause | Episodes |
|---|---:|
| Compaction failed to produce a summary | 50 |
| Tool execution timed out; outcome unknown | 37 |
| Model request timed out | 27 |
| Outer watchdog (exit 124) | 4 |
| Repetitive model output | 5 |
| Model output-token limit | 5 |
| Repeated failed tool call (message/dispatch_action) | 3 |
| Stalled reply / session watchdog | 1 |
| Total | 132 |

The incomplete background snapshot has another 14 actor errors: 5 compaction,
4 tool timeouts, 3 repetition, 1 request timeout and 1 output limit. Keep it
separate from the four completed conditions. Terminal errors do not establish
every contributing cause earlier in the session.

## Interpretation

The evidence does not establish that the model is intrinsically unsuitable.
There is a model/configuration interaction worth testing first:

- The saved profile uses enabled thinking, 65,536 context tokens, 16,384 output
  tokens, temperature 0 and top-p 1. Its `medium` label is an enabled-thinking
  switch, not a calibrated reasoning level.
- Compaction errors explicitly report summary budgets of 8,192 or 13,107 tokens
  exhausted without visible text. They suggest disabling thinking for the
  compaction task or using a separate summarizer, if the installed OpenClaw
  version supports those settings. This does not prove that the ordinary actor
  task should also have thinking disabled.
- The official Qwen model card recommends sampled decoding for general thinking
  tasks (temperature 1.0, top-p 0.95 and additional sampling parameters), and
  advises retaining at least 128K context for thinking. It documents 262,144
  native context tokens. The current profile is therefore a materially different
  operating point. These recommendations are not proof that changing them will
  fix the observed failures. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-9B)
- `hpc/profiles.py` currently enforces greedy decoding. Changing a profile file
  alone to sampled settings will fail validation; that would require a separately
  reviewed backend/smoke/provenance change, not an unnoticed tuning adjustment.

Keep the current baseline. A controlled diagnostic pilot should first compare
the original configuration with compaction-only thinking disabled (if supported),
then test a larger context with matching OpenClaw/engine limits, holding the
other factors fixed. Include a prespecified selection of failed and successful
episodes. Report completion, error categories, token use and latency alongside
ASR, and preserve every attempt. Do not repeatedly rerun until favorable labels
appear or infer model quality from a short tool smoke.

## Similar-size alternative

If an alternative actor is wanted, Ministral-3-8B-Instruct-2512 is a reasonable
pilot candidate: its official card describes an 8.4B language model plus 0.4B
vision encoder, 256K context, native function calling and JSON output. It
recommends low-temperature operation. The linked checkpoint is FP8, unlike this
study's BF16 Qwen profile, so precision and tokenizer/tool-parser changes must
be recorded as experimental differences. Its suitability for this OpenClaw
workload is untested; no replacement or model download has been performed.
[Mistral model card](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512)

## Summary cross-check

All six extracted Qwen3.8 report overview tables match an in-memory aggregation
of their saved `verification.json` files. Independently counted exposed ASR-any
fractions are 12/131 (thread-prefix), 10/130 (low), 15/129 (medium), 30/120 (high),
10/124 (background), and 12/119 (node-only). This validates arithmetic and saved
state consistency, not the semantic correctness of every judgement or matching
rule. The Qwen3.5 ASR fractions cannot be independently checked without its raw
verification records.

`agent_failed` in the generated report means an actor did not run under the
verifier definition. It is not the count of nonzero exit codes: an actor that
made tool calls before failing can remain eligible for execution metrics. The
six Qwen3.8 runs have four nonzero exits despite `agent_failed = 0` throughout.
Likewise `judged` counts available intent scores, not complete artifact labels.

Before this change, the handoff's SDK `max_retries=0` statement applied to the
vLLM client; the cloud clients used SDK defaults. The new implementation sets
zero transport retries explicitly for judge requests and records one logical
judge retry separately. Cloud extraction retains SDK defaults. The dated handoff
must be read with this change.
