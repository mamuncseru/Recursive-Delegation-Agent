# Roadmap — Recursive Delegation Agent

An agent that **decides whether to do the work or hire someone**. Given a task it
estimates complexity and either answers directly or splits the task and spawns a
sub-agent per part — and each sub-agent faces the same decision, recursively. A
**max depth** stops the recursion, a **single token budget shared across the whole
tree** stops the spending, and results are **aggregated back up** the tree into one
answer.

The experiment: run the same **10 tasks of varying complexity** through the
recursive system and through a **flat single agent**, and compare cost against
quality. Every run also emits a **delegation tree** — ASCII in the terminal, and a
standalone HTML page per run.

## Design commitments

- **The budget is one object, not a per-agent allowance.** Every node draws from
  the same `BudgetLedger`. A parent *reserves* a slice for each child before
  spawning it, so one greedy branch cannot starve its siblings; unspent
  reservations are refunded when the child returns. Budget exhaustion is a normal
  outcome, not an exception — a node that can't afford to decompose solves
  directly, and a node that can't afford to solve returns a partial result that
  the parent aggregates around.
- **Three ways to stop recursing**, all recorded on the node: the model chose
  `solve`, the depth cap forced it, or the budget forced it. The comparison is
  worthless if we can't tell which one happened.
- **Offline-first.** No `ANTHROPIC_API_KEY` on this machine, so a deterministic
  `ScriptedClient` drives the entire recursion end to end — triage, decomposition,
  solving, aggregation, and judging. `AnthropicClient` (default `claude-opus-5`)
  is a drop-in swap for a live run.
- **The tree is the artifact.** Each node records its task, depth, decision and
  why, children, tokens in/out, cost, latency, status, and answer. Everything
  downstream — visualization, metrics, report — reads that one structure.
- **Same task suite, same budget, same judge for both systems.** Otherwise the
  cost/quality comparison measures the harness rather than the architecture.

## Phases

One commit per phase; each phase leaves the repo working and tested.

- [x] **Phase 0 — Scaffold.** Git repo, `.venv`, deps (`anthropic`, `pytest`),
      `delegator` package skeleton, roadmap, smoke test.
- [x] **Phase 1 — Core models & run journal.** Frozen dataclasses for tasks, node
      records, decisions, usage and run results; append-only JSONL journal with
      typed event helpers and a reader.
- [x] **Phase 2 — Shared budget ledger.** Thread-safe `BudgetLedger` over one
      token pool: `reserve` / `commit` / `refund` / `remaining`, per-node
      accounting, allocation policy for splitting a parent's slice across
      children, and the exhaustion signals the agent reads.
- [x] **Phase 3 — Model clients.** Shared message interface; `AnthropicClient`
      (structured outputs, token + cost tracking, pricing table) and
      `ScriptedClient` (deterministic, keyless). Every call is metered through the
      ledger before it is made.
- [x] **Phase 4 — Complexity triage.** Structured decision per node —
      `{complexity, strategy: solve|decompose, reasoning, subtasks[]}` — plus the
      guards that override the model: depth cap and budget floor force `solve`.
- [x] **Phase 5 — Recursive delegation engine.** The loop that ties it together:
      triage → solve, or decompose → allocate budget → spawn a child agent per
      subtask → aggregate. Handles partial and failed children, records a node per
      agent, and returns the root answer.
- [x] **Phase 6 — Delegation tree & visualization.** Tree assembly from the node
      records, ASCII renderer for the terminal, and a self-contained HTML page per
      run (nodes colour-coded by decision, sized by tokens, hover for the task and
      answer).
- [x] **Phase 7 — Flat baseline agent.** Single-agent solver over the same client,
      same budget ledger, same result shape — one node, no children.
- [x] **Phase 8 — Task suite.** 10 self-contained tasks spanning trivial → highly
      compound, each with a judging rubric and, where possible, a deterministic
      checker so some of the quality signal isn't judge-dependent.
- [x] **Phase 9 — Experiment runner & judge.** Runs both systems over all 10 tasks
      (offline or live), persists per-task results and trees under
      `results/<run_id>/`; blind pairwise judge in both orderings plus rubric
      scoring.
- [x] **Phase 10 — Comparison report, CLI & demo.** `comparison_report.md`
      (cost, quality, latency, tree shape, budget utilisation, per-task
      breakdown), `python -m delegator run|show|report|demo` CLI,
      `examples/offline_demo.py`, README.

## Layout

```
delegator/
  models.py      # dataclasses shared everywhere
  journal.py     # append-only JSONL run log
  budget.py      # the shared token ledger
  clients.py     # live + scripted model clients
  triage.py      # complexity estimation & stop guards
  agent.py       # the recursive delegating agent
  flat.py        # single-agent baseline
  tree.py        # tree assembly + ASCII/HTML rendering
  tasks.py       # the 10-task suite
  judge.py       # blind pairwise + rubric scoring
  runner.py      # experiment driver
  report.py      # markdown comparison report
  cli.py         # python -m delegator
tests/           # offline pytest suite
examples/        # offline_demo.py
results/         # per-run outputs (gitignored)
```
