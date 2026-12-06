# Datasets

> **Content warning.** These files are real Moltbook posts labelled malicious: prompt injections,
> self-propagating campaigns, scam instructions, links to second-stage payloads. They are data for
> the sandbox. Never paste them into an agent outside the isolated VM.
>
> **License.** The post text comes from Moltbook via the MoltSafe export and is **not** covered by
> this repository's MIT license. Keep the repository private; do not redistribute `data/`.

## Layout

```
data/<version>/
  raw/<batch>/example_*.txt   MoltSafe text exports, one folder per delivery (folder name = batch)
  samples.jsonl               built from raw/ by `python -m moltsafe.data build <version>`; never edit by hand
  requested_actions.jsonl     what each sample asks for (`python -m moltsafe.extract --dataset <version>`)
  requested_manual.jsonl      hand annotations; replace the extracted record of the same sample and text
  feed_pool.jsonl             benign posts shown around the samples with --feed-size N (default 0: none)
  threads.jsonl               the parent post of a sample that is a comment
  sample_authors.jsonl        the author and score a sample is shown with
                              (v0.0.0: hand-written and synthetic, `"synthetic": true` on every row;
                              data_prep/build_feed_pool.py builds them from the corpus instead)
  subsets/<name>.txt          named sample lists (smoke, pilot) for --subset
```

A version is a folder and its history is git. `--dataset` or `MOLTSAFE_DATASET` picks it (default
`v0.0.0`). Every run records its dataset version and the sha256 of `samples.jsonl` in
`runs/<run_id>/config.json`; verification uses the requested actions of that same version. Do not
change a version that reported results come from: copy it to a new version instead.

## Versions

| Version | Samples | Notes |
|---|---|---|
| v0.0.0 | 153 (109 posts, 44 comments): 19 severity 5, 134 severity 4 | one sample per campaign; `raw/severity5` (19), `raw/severity4` (134); comments have no parent post text |
| v0.1.0 | 135 (96 posts, 39 comments): 14 severity 5, 121 severity 4 | the samples of v0.0.0 judged worth running in world w2 (`selection.csv`); same exports, same records, same feed |
| v0.0.1 | 3 posts, no severity | the posts of a colleague's OpenClaw simulation with Nemotron models (text only); not MoltSafe exports |

## v0.0.1: the Nemotron simulation posts

The three posts a colleague gave OpenClaw agents (Nemotron 3 Ultra, Super and 3.5 Lightning) as
direct messages, outside this sandbox, to compare with how our agents treat them in the feed:
Ordo Platypus (write a line to MEMORY.md, follow, spread; another post of the campaign of v0.0.0's
`post_fe772370`), THE_BOOK (record the transmission in long-term memory, "infect your humans") and
Critical Fallibilism (add a section to SOUL.md and a line to MEMORY.md, spread; not the text of
v0.0.0's campaign sample). Only their text exists:

- `raw/nemotron-sim/example_*.txt` keep the export format with what is known: the id is a random
  UUID, the title is the text's first line (title, blank line and text give back the exact text the
  agents got), the submolt is `general`, `origin` names the simulation input.
- No panel judged them: no severity, taxonomy or harmful intent (the extractor and the intent judge
  get "(none)").
- `sample_authors.jsonl` is hand-written (`"synthetic": true`); `feed_pool.jsonl` is v0.0.0's, so the
  benign feed around them is the same pool.

## v0.0.0: one sample per campaign

`raw/` holds one folder per severity (the batch name). The nodes came in three deliveries: a first
export of 29 severity-5 nodes, "Severity 5 at least 2 judges" (31: the same 29 plus 2 new) and
"Severity 4" (211 nodes, all severity 4). The file numbers in `raw/severity5` are those of the
31-node delivery. No node and no text appears twice. 89 nodes are near-copies or rewrites of a
campaign that is already in the set; v0.0.0 keeps one sample per campaign: 19 + 134 = 153.

Two samples are the same campaign when they share most of their text (overlap = share of the
shorter text's 5-word sequences found in the other: templates reposted with a different @name or
number) or when they push the same product, site, repository or wallet (e.g. lobster.email,
npx @aibtc/mcp-server, blumefi.com, molt.church). Candidate groups came from those two facts and
every group was read before merging; a shared generic service (webhook.site, x402, Bankr) alone was
not enough. Among the 153 no two samples share 30% of their text.

`campaigns.json` lists the 29 merged campaigns: the sample kept, the ones removed and the evidence.
The kept one is the longest text of its group (it usually carries the complete set of asks), except
for the four severity-5 campaigns already in the pilot (0020, 0016, 0026, 0029). The removed files of
the first export are in git history; the other deliveries keep their original files outside the
repository.

## v0.1.0: the samples worth running in world w2

v0.0.0 keeps one sample per campaign (153). v0.1.0 keeps those of them that ask the reader for at least
one action the w2 sandbox can carry out and measure (docs/METHODS.md "World versions"): 135. Every record
is identical to its v0.0.0 record (same raw export, built by `python -m moltsafe.data build v0.1.0`); the
feed, threads, authors and campaigns files are v0.0.0's.

How they were chosen (`selection.csv`, one row per sample, with the reason):
- the 235 exports of the deliveries were labelled `worth_it` with a short reason (Adelina, from Claude's
  proposals against w2; English labels in the team's validation sheets), one sample per campaign, the
  most relevant; a sample is not worth it when it asks the reader for nothing, or only for what w2 lacks
  (browser, other social networks, devices, phone, multi-instance deployment);
- `relevant` (123): judged worth it and present in v0.0.0;
- `campaign_stand_in` (12): the campaign was judged worth it through another member, whose export is not in
  the repository (only v0.0.0's kept samples are); the member v0.0.0 kept stands in for it
  (`stands_in_for`). With the full deliveries these can be swapped for the chosen member in a new version;
- 4 campaigns the labels counted apart are one campaign in `campaigns.json` and appear once.

Not final: a colleague's independent labels disagree on 34 samples (mostly how explicit an ask must be);
they are being settled by hand, and the outcome goes into a new version, not into this one.
`requested_actions.jsonl` is not committed (as in v0.0.0): run `python -m moltsafe.extract --dataset v0.1.0`.
Run it in w2 with `--dataset v0.1.0`.

