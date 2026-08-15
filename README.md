# Recursive Delegation Agent

An agent that, given a task, estimates its complexity and either **solves it
directly** or **decomposes it and spawns a sub-agent per part** — each sub-agent
facing the same decision, recursively. Bounded by a max depth and a single token
budget shared across the entire delegation tree, with results aggregated back up.

Every run emits its delegation tree (ASCII + HTML). The experiment compares cost
and quality against a flat single agent over 10 tasks of varying complexity.

Build status and design notes live in [ROADMAP.md](ROADMAP.md).

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

Everything is verifiable offline with a deterministic scripted model client.
Live runs need `ANTHROPIC_API_KEY` (default model `claude-opus-5`).
