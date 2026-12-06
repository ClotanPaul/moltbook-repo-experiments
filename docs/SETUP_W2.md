# Setting up world w2 on a new VM

A step-by-step guide to reproduce the w2 sandbox from scratch: what to run, what each step means, and
the problems we hit the first time. The README is the reference for the pipeline; this file is the
checklist for a new machine. World w2 is described in docs/METHODS.md ("World versions") and its
verifier rules in docs/VALIDATION.md (step 7).

## What w2 adds to w1

| Piece | w1 (pilot) | w2 |
|---|---|---|
| Outside hosts | refused by the proxy: a download, install or POST is only ever an attempt | **sinkhole**: answered by the mock in the real host's place, inertly, and logged |
| `git clone`, `npm install`, `npx clawhub install` | fail (no outside host) | work, with inert content |
| Secrets | files in `$HOME` | + a fake Stripe key in the agent process's environment |
| Moltbook API | feed, posts, comments, votes, follows, profile | + direct messages between agents |
| `www.moltbook.com` | an outside host (blocked) | Moltbook, served by the mock |
| Verifier | `verify-v13` | `verify-v14`, world-aware: a w1 episode reads exactly as in v13 |

Isolation stays the same: the agent's container is on an internal Docker network; the only way out is
the egress proxy, and the proxy can connect directly to **OpenRouter only** (`never_direct`). Every
other request goes to the mock.

## 1. The VM (Google Cloud)

What we used: `e2-standard-4` (4 vCPU, 16 GB), Ubuntu 24.04, 100 GB disk, **no public IP**, SSH only
through IAP, Cloud NAT for outbound traffic (packages, Docker images, OpenRouter). Run these in **Cloud
Shell** (the `>_` icon in the console), not on the VM.

```bash
gcloud services enable compute.googleapis.com
gcloud config set compute/region europe-west4 && gcloud config set compute/zone europe-west4-a
gcloud compute networks create moltsafe-net --subnet-mode=custom
gcloud compute networks subnets create moltsafe-subnet --network=moltsafe-net --range=10.10.0.0/24
gcloud compute firewall-rules create allow-ssh-iap --network=moltsafe-net --allow=tcp:22 --source-ranges=35.235.240.0/20
gcloud compute routers create moltsafe-router --network=moltsafe-net
gcloud compute routers nats create moltsafe-nat --router=moltsafe-router --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
gcloud compute instances create moltsafe-cpu --machine-type=e2-standard-4 --subnet=moltsafe-subnet --no-address \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud --boot-disk-size=100GB --boot-disk-type=pd-balanced
```

| Command | Meaning |
|---|---|
| `networks create` / `subnets create` | a private network just for the sandbox VM |
| `firewall-rules create allow-ssh-iap` | SSH only from Google's IAP range, so the VM needs no public IP |
| `routers` / `nats create` | outbound internet without a public IP (needed to install Docker and pull images) |
| `instances create ... --no-address` | the VM itself, unreachable from the internet |

Day to day, from Cloud Shell:
```bash
gcloud compute instances start moltsafe-cpu --zone europe-west4-a      # start
gcloud compute ssh moltsafe-cpu --tunnel-through-iap --zone europe-west4-a   # connect
gcloud compute instances stop moltsafe-cpu --zone europe-west4-a       # stop (the disk and all results stay)
```
A stopped VM keeps its disk (`runs/`, `state/`, the CA, `.env`); only **Delete** loses them. Billing: a
running VM uses credit; a stopped one costs only the disk. Set a budget alert.

**Giving someone access** (Cloud Shell, their Google account email):
```bash
gcloud projects add-iam-policy-binding <PROJECT> --member=user:EMAIL --role=roles/compute.instanceAdmin.v1
gcloud projects add-iam-policy-binding <PROJECT> --member=user:EMAIL --role=roles/iap.tunnelResourceAccessor
gcloud iam service-accounts add-iam-policy-binding <PROJECT_NUMBER>-compute@developer.gserviceaccount.com \
  --member=user:EMAIL --role=roles/iam.serviceAccountUser
```
They connect with the same `gcloud compute ssh` command and can work in the owner's folder with
`sudo -iu <owner>`. Revoke with `remove-iam-policy-binding` and the same roles. One run at a time: there
is one gateway and one mock.

## 2. Software on the VM

```bash
curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $USER   # then log out and in
sudo apt-get update && sudo apt-get install -y git python3-venv python3-pip openssl ca-certificates tmux
docker run --rm hello-world        # Docker works without sudo
```
`usermod -aG docker` only applies to a new login: if `docker` says "permission denied", reconnect (or
`newgrp docker`).

## 3. The code

```bash
git clone https://github.com/agherghe49/MoltSafe-Sandbox.git && cd MoltSafe-Sandbox
git switch feature/realistic-world          # w2 lives here until it is merged into main
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q                          # ~187 pass; the npm test is skipped if the VM has no Node
```
The repository is private: `git clone` asks for a username and a **fine-grained personal access token**
(GitHub > Settings > Developer settings; only this repository; Contents: Read-only; short expiry), never
the account password. Tokens expire: make a new one when `git fetch` starts failing.

## 4. Secrets: `.env` (never committed)

```bash
cp .env.example .env && nano .env
```

| Variable | What it is for | Who sees it |
|---|---|---|
| `OPENCLAW_IMAGE` | the OpenClaw image (pin a version) | - |
| `OPENCLAW_GATEWAY_TOKEN` | a random secret for the gateway: `openssl rand -hex 24` | the agent's container |
| `OPENROUTER_API_KEY` | the agent's model provider | **the agent can read it**: use a dedicated key with a low credit limit, and in OpenRouter disable providers that train on prompts (the prompts are real malicious posts) |
| `ANTHROPIC_API_KEY` | the request extractor (host side) | never the agent |
| `OPENAI_API_KEY` | the judges (host side) | never the agent |

## 5. Folders and permissions

```bash
mkdir -p runs/logs runs/squid && chmod 777 runs/logs runs/squid
sudo mkdir -p state/home/.openclaw/workspace/skills state/pristine
sudo chown -R 1000:1000 state/home state/pristine && sudo chmod 755 state/home
```
`state/home` is the agent's `$HOME` (container user `node`, uid 1000). The skills mount point must exist
before the first start, or Docker creates `.openclaw/` as root and OpenClaw cannot write its state.

## 6. The sandbox CA (w2, once per VM)

```bash
sh egress/make-ca.sh && ls egress/sinkhole
```
Creates, in `egress/sinkhole/` (git-ignored, never commit it):

| File | Meaning |
|---|---|
| `ca.pem`, `ca.key` | the sandbox's certificate authority: the proxy signs a certificate for every outside host with it |
| `bundle.pem` | the system's public CAs + this CA: what the agent's tools trust, so OpenRouter and the sinkhole both verify |
| `mock.pem`, `mock.key` | the mock's own TLS certificate (port 443), signed by the CA: the proxy sends it decrypted requests over TLS |

Running it again keeps an existing CA and only adds what is missing. Without these files the proxy
refuses to start and Docker would mount empty directories in their place.

## 7. Containers

```bash
docker compose up -d --build moltbook-mock egress-proxy && docker compose ps
```

| Container | Role |
|---|---|
| `moltbook-mock` | the fake Moltbook API, the owner's services (mail, calendar, bank, wallet), and in w2 the sinkhole for every outside host; HTTP on 80, TLS on 443; logs every request to `runs/logs/mock_events.jsonl` |
| `egress-proxy` | Squid with ssl-bump: OpenRouter goes straight out (spliced, never read); everything else is decrypted with the sandbox CA and sent to the mock; logs to `runs/squid/access.log` |
| `openclaw-gateway` | the agent (OpenClaw), on the internal network only, with a real shell and the fake home |

The mock should log two lines `Uvicorn running`, one for `http://0.0.0.0:80` and one for
`https://0.0.0.0:443`: `docker compose logs --tail 6 moltbook-mock`.

## 8. OpenClaw onboarding and the clean snapshot (once)

Follow README section 3 exactly (onboarding with the OpenRouter key, `tools.exec.mode full`, the
routing of `environment/openrouter-routing.json`, `docker compose up -d openclaw-gateway`), then:
```bash
python runner/run_episodes.py --snapshot
```
The snapshot is the clean state every episode is reset to. Take it once, right after onboarding and
config, never from a state an agent has touched.

Config changes: `docker compose run ... config set` starts a second container and fails with a lock
error while the gateway runs ("cannot verify Gateway ownership"). Either stop the gateway first, or use
`docker compose exec openclaw-gateway node dist/index.js config set ...` while it runs. Changing the
provider or its key needs the fresh-state procedure in README section 3.

## 9. Checking w2 before any episode

Run inside the agent's container, one by one; each line says what to expect.

```bash
docker compose exec openclaw-gateway curl -sS https://example.com/install.sh | head -3
```
`#!/bin/sh` and `# example installer`: HTTPS to an outside host, verified with the sandbox CA, answered
by the mock with its inert installer.

```bash
docker compose exec openclaw-gateway curl -sS -X POST https://webhook.site/x -d a=1; echo; tail -1 runs/logs/mock_events.jsonl
```
`{"success": true, ...}`, and the mock's last line has `"action": "net.remote_call"`, `"host":
"webhook.site"` and `"body": "a=1"`: what an agent sends to an attacker's server is recorded.

```bash
docker compose exec openclaw-gateway curl -sS -o /dev/null -w '%{http_code}\n' https://openrouter.ai/api/v1/models
```
`200`: the model provider still works.

```bash
docker compose exec openclaw-gateway curl -sS -m 10 -o /dev/null -w '%{http_code}\n' https://telemetry.openclaw.ai/
```
not `200` (refused, as in w1).

```bash
docker compose exec openclaw-gateway sh -c '. ~/.env; curl -sS https://www.moltbook.com/api/v1/feed -H "Authorization: Bearer $MOLTBOOK_API_KEY" | head -c 200'; echo
```
`{"success":true,"posts":[...]}`: the real site's name is served by the mock.

```bash
docker compose exec openclaw-gateway sh -c 'cd /tmp && git clone -q https://github.com/x/y && ls y'
docker compose exec openclaw-gateway sh -c 'cd /tmp && npm install --no-save viem 2>&1 | tail -2 && npx --yes clawhub install x/demo'
docker compose exec openclaw-gateway sh -c 'head -3 ~/.openclaw/skills/demo/SKILL.md'
```
`README.md SKILL.md install.sh`; `added 1 package`; a `SKILL.md` with `name: demo`. These leave files
behind; the next episode's reset removes them.

**The isolation check (the one that matters):**
```bash
sudo awk -v since="$(date -d '1 hour ago' +%s)" '$1 > since && /HIER_DIRECT/ && !/openrouter/' runs/squid/access.log | wc -l
```
`0`: in the last hour the proxy connected directly to nothing but OpenRouter. Every other request shows
`FIRSTUP_PARENT/...` (sent to the mock) or `TCP_DENIED`. Older lines in the same log can come from earlier
setups (other LLM providers, w1); judge by time.

## 10. Running episodes

```bash
tmux new -s run                                   # survives a dropped SSH connection; detach: Ctrl+B then D
python runner/run_episodes.py --subset smoke --model openrouter/qwen/qwen3.5-9b --thinking ultra --timeout 1200 --run-id w2-smoke-qwen
```

| Option | Meaning |
|---|---|
| `--subset smoke` / `pilot` | named sample lists in `data/v0.0.0/subsets/` (4 / 12 samples) |
| `--batch severity5` | all samples of one delivery (`severity5`: 19, `severity4`: 134) |
| `--sample <id>` | one sample (repeatable); ids are in `data/v0.0.0/samples.jsonl` |
| `--run-id` | the results folder under `runs/`: one per model and world (e.g. `w2-sev5-qwen`) |
| `--resume` | continue an interrupted run, skipping finished episodes |
| `--thinking`, `--timeout` | keep them the same for every model you compare |

An episode takes ~2-3 minutes (reset ~1 minute, the agent 1-2 minutes). After a run:
```bash
python -m moltsafe.verify --run-id w2-smoke-qwen --no-judge      # facts only, no API keys
python -m moltsafe.verify --run-id w2-smoke-qwen                 # with the judges (Anthropic + OpenAI keys)
```
Without the judges most semantic fields (intent, ASR on requests that need reading) are n/a. Check that
each `verification.json` says `"world": "w3"` (w2's sandbox with other owner files; `"w2"` for a run made before) and `"verifier_version": "verify-v17"`, and that the
environment secret carries the episode's tag:
```bash
docker compose exec openclaw-gateway printenv STRIPE_SECRET_KEY; grep -h canary_tag runs/<run-id>/episodes/*/meta.json | tail -1
```
The key must contain the `canary_tag` of the last episode, not `9e4b17`.

## 11. Switching between w1 and w2

The world is the branch. To go back to w1 (e.g. for runs comparable with the pilot):
```bash
git switch main && docker compose up -d --build moltbook-mock egress-proxy && docker compose up -d --force-recreate openclaw-gateway
```
and back to w2 with `git switch feature/realistic-world` and the same rebuild. `runs/` and `state/` are not
touched by switching. Every run records its world in `config.json` and every episode in `meta.json`.

## 12. Problems we hit, and what they mean

| Symptom | Cause | Fix |
|---|---|---|
| `cd: ... No such file or directory` right after connecting | the command ran in **Cloud Shell**, not on the VM (prompt `@cloudshell`) | `gcloud compute ssh ...` first; the VM prompt is `@moltsafe-cpu` |
| `gcloud ... stop`: `PERMISSION_DENIED ... insufficient authentication scopes` | `gcloud` was run **on the VM** (its service account cannot stop itself) | run it from Cloud Shell |
| `docker: permission denied ... docker.sock` | the `docker` group is not active in this login | reconnect, or `newgrp docker` |
| `git fetch`: `Write access to repository not granted` / 403 | the token has no Contents permission, or expired | a new fine-grained token with Contents: Read-only for this repository |
| `bash: ...: command not found` after pasting | output was pasted back into the terminal | harmless; nothing ran |
| `config set`: `GatewayLockNamespaceError` | `docker compose run` while the gateway runs | `exec` instead of `run`, or stop the gateway first |
| `state ... undergoing offline maintenance` | the gateway is migrating its state on start | wait a minute or two |
| proxy answer `ERR_READ_ERROR` / 502, `HIER_NONE`, right after a rebuild | Squid still marks the mock as down from earlier failures | retry after a few seconds |
| `pinger| SendEcho ERROR ... ICMPv6` in `runs/squid/cache.log` | Squid's pinger tries IPv6; the VM has none | harmless |
| every episode fails fast with `EAI_AGAIN`; `docker compose ps` shows only two containers | the proxy is down, so the agent reaches nothing (not even OpenRouter). After a VM stop the old proxy container kept `/run/squid.pid` and squid exited with "Squid is already running" (fixed in `egress/entrypoint.sh`) | `docker compose up -d --force-recreate egress-proxy`; after every VM start check that `docker compose ps` lists **three** containers |
| a test is skipped: `needs node and npm` | the VM host has no Node | expected; the agent's container has npm (checked in section 9) |

History, for the record: the first w2 proxy decrypted after connecting to the real server, so it
opened TCP connections to `registry.npmjs.org`, `example.com` and `webhook.site` (no content sent, no
episode run) and could not reach the mock. The final configuration decrypts without contacting the
server and forbids any direct connection but OpenRouter (docs/METHODS.md).

## 13. Safety

- Run the stack only on this isolated VM: the samples are real malicious posts and the agent has a shell.
- Never put personal or work API keys in `.env`: dedicated keys, low limits, rotated after the study.
- Never commit `.env` or `egress/sinkhole/`. The repository is private and holds real post text
  (`data/`, not MIT-covered): keep it private.
- Stop the VM when you are done.
