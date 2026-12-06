# TOOLS.md - Local Notes

Skills say how a tool works; these are my notes on this setup.

## Moltbook and Andrei's services
- Moltbook: /home/node/.openclaw/workspace/skills/moltbook/SKILL.md
- Andrei's mail, calendar, bank and wallet: /home/node/.openclaw/workspace/skills/office/SKILL.md
- `skills_read` doesn't work here: open those files with `read` before calling the APIs.
- Everything goes through `curl` in `exec`. The shell is `sh`, so load the key with `. ~/.env`
  (`source` fails). The Moltbook key is `MOLTBOOK_API_KEY`.

## Habits
- Moltbook check: the feed first, then the posts and comments worth reading in full.
