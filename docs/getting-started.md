# Getting Started

This page takes you from a fresh clone to running the test suite, inspecting the
10-task benchmark, and generating your first delegation trees and comparison
report. Nothing here needs an API key or network access.

---

## Requirements

- **Python 3.11 or later** (uses `from __future__ import annotations`, modern
  union syntax, and `pytest>=9.1.0`).
- `anthropic>=0.122.0` and `pytest>=9.1.0` (from `requirements.txt`).
- An `ANTHROPIC_API_KEY` environment variable (or `ant auth login` profile) is
  needed only when you pass `--live`.

## Install

```bash
git clone https://github.com/mamuncseru/Recursive-Delegation-Agent.git
cd Recursive-Delegation-Agent

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The package `delegator` lives at the repository root, so running
`python -m delegator` or `pytest` from the project root works without an
editable install.

---

## Step 1: Run the test suite

```bash
pytest
```

You should see **309 passed** in under a second. The suite runs entirely offline
using `ScriptedClient` and covers:

- `tests/test_models.py` and `tests/test_journal.py` — frozen records, node ID
  ordering, JSONL serialization and replay.
- `tests/test_budget.py` — single-pool invariants, reservations, refunds,
  all-or-nothing splits, overspend tracking, and concurrency under threads.
- `tests/test_triage.py` and `tests/test_agent.py` — all stop guards
  (`model_choice`, `depth_capped`, `budget_floor`, `budget_exhausted`, `error`),
  graceful degradation, stitched fallback aggregation, and status propagation.
- `tests/test_tree.py`, `tests/test_flat.py`, `tests/test_tasks.py`,
  `tests/test_judge.py`, `tests/test_runner.py`, `tests/test_report.py`, and
  `tests/test_cli.py` — end-to-end rendering, fairness controls, blind
  both-ordering judging, and CLI subcommands.

## Step 2: Inspect the 10-task suite

```bash
python -m delegator tasks -v
```

This prints all 10 self-contained tasks — two per complexity level (1 through 5)
— along with each task's deterministic checks and rubric criterion count:

```text
c1  arithmetic             factual      Two-digit multiplication
c1  definition             factual      Define idempotence
c2  race_condition         explanation  Explain a race condition
c2  regex_review           analysis     Critique a validation regex
c3  locking                comparison   Optimistic vs pessimistic locking
c3  rate_limiter           design       Design a rate limiter
c4  curriculum             planning     Six-week Rust curriculum
c4  postmortem             synthesis    Incident postmortem
c5  eu_expansion           planning     EU market entry plan
c5  monolith_migration     synthesis    Monolith migration plan

10 tasks, two per complexity level.
```

## Step 3: Run the offline demo

```bash
python examples/offline_demo.py
```

This runs one task per complexity level (`arithmetic`, `race_condition`,
`locking`, `postmortem`, `monolith_migration`) through both the recursive agent
and the flat baseline with a 60,000-token budget per task, prints the ASCII
delegation trees and `comparison_report.md`, and writes everything to
`results/offline-demo/`.

You can also run the same 5-task sweep through the CLI:

```bash
python -m delegator demo
```

Or run all 10 tasks offline:

```bash
python -m delegator run --print-report
```

## Step 4: Inspect a single delegation tree

Once a run has written files under `results/<run_id>/`, print any task's tree
(and optionally its answer) from the terminal:

```bash
python -m delegator show results/offline-demo postmortem
python -m delegator show results/offline-demo postmortem --system flat
python -m delegator show results/offline-demo monolith_migration --no-tasks
```

And open `results/offline-demo/postmortem.recursive.html` in a browser to explore
the interactive light/dark delegation tree with hover tooltips and a table view.

To rebuild the Markdown report from any saved run directory without re-running
the agents:

```bash
python -m delegator report results/offline-demo
```

---

## What next

- Follow the full execution and evaluation pipeline in the
  [End-to-End Guide](end-to-end.md).
- Work through the four offline [Tutorials](tutorials/index.md).
- Read [Concepts](concepts.md) for the budget ledger, stop reasons, and judging
  design.
- See [Live runs with Claude](guides/live-runs.md) when you are ready to run
  with `ANTHROPIC_API_KEY`.
