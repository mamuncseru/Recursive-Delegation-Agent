# End-to-End Guide

Every experiment runs the same pipeline: for each task in the suite, both
systems run under identical constraints, write their event journals and
delegation trees to disk as they go, get scored by deterministic checks and the
blind judge, and roll up into one `comparison_report.md`.

```mermaid
flowchart LR
  T["Task suite<br/>10 tasks (c1–c5)"] --> R["RecursiveDelegatingAgent<br/>shared BudgetLedger"]
  T --> F["FlatAgent<br/>same budget & cap"]
  R --> P["Per-task artifacts<br/>JSON · HTML · answers · JSONL"]
  F --> P
  P --> C["Deterministic checks<br/>tasks.Check"]
  P --> J["Blind Judge<br/>separate BudgetLedger"]
  C --> M["comparison_report.md<br/>report.build_report"]
  J --> M
```

Inside each node of `RecursiveDelegatingAgent`, the same loop repeats
recursively until a node decides to solve or a guard forces it to stop:

```mermaid
flowchart TD
  N["Node receives task + Allowance"] --> G0{"allowance.can_solve()?"}
  G0 -- "No" --> EX["stop_reason = budget_exhausted<br/>attempt solve or return partial"]
  G0 -- "Yes" --> TR["Structured triage call<br/>complexity · strategy · subtasks"]
  TR --> G1{"strategy == decompose<br/>&ge; 2 subtasks · depth &lt; max_depth<br/>all children fundable?"}
  G1 -- "No" --> SL["Solve directly<br/>record stop_reason"]
  G1 -- "Yes" --> RS["Reserve child slices up front<br/>keeping aggregation_reserve"]
  RS --> SP["Spawn child agents<br/>sequential or ThreadPoolExecutor"]
  SP --> RF["Release children<br/>refund unspent tokens"]
  RF --> AG["Aggregate answers<br/>or stitch on exhaustion"]
```

| Stage | Module / Command | Output | Needs |
| --- | --- | --- | --- |
| Task catalogue | `delegator/tasks.py`, `python -m delegator tasks` | 10 tasks (c1–c5), checks & rubrics | CPU |
| Fast 5-task offline sweep | `examples/offline_demo.py` or `python -m delegator demo` | `results/offline-demo/` or `results/demo/` | CPU, < 1s |
| Full 10-task offline sweep | `python -m delegator run --print-report` | `results/<run_id>/` | CPU, < 1s |
| Live 10-task experiment | `python -m delegator run --live` | `results/<run_id>/` | `ANTHROPIC_API_KEY` |
| Inspect one tree | `python -m delegator show results/<id> <task>` | Terminal summary + ASCII tree | Saved run |
| Rebuild report | `python -m delegator report results/<id>` | Markdown report to stdout or `--out` | Saved run |

---

## 1. Run an experiment

Offline (zero cost, deterministic, exercises all guards and tree shapes):

```bash
python -m delegator run --run-id offline-full --print-report
```

Live with Claude (defaults to `claude-opus-5`, effort `medium`, 200,000-token
budget per task, max depth 3, sequential children):

```bash
export ANTHROPIC_API_KEY="your-key"
python -m delegator run --live --run-id live-opus5
```

You can restrict a run to a subset of tasks or adjust any budget/depth knob:

```bash
python -m delegator run \
  --tasks locking,postmortem,monolith_migration \
  --budget 100000 \
  --depth 3 \
  --max-output 4000 \
  --min-child 6000 \
  --solve-floor 2000 \
  --aggregation-reserve 0.15
```

Pass `--parallel` to execute sibling sub-agents concurrently via a
`ThreadPoolExecutor`. Token cost does not change; only wall-clock latency does
(sequential is the default so runs are reproducible and latency is an honest
worst case).

## 2. What gets persisted

`runner.run_experiment` writes artifacts after **each task** rather than waiting
until the end of the sweep, so a run interrupted on task 7 still leaves six
complete tasks on disk:

```text
results/<run_id>/
  experiment.json            full Experiment record (config, model, all outcomes)
  comparison_report.md       cost, quality, complexity-band & per-task tables
  <task>.json                per-task TaskOutcome (both RunResults, checks, judge)
  <task>.answers.md          task prompt + recursive and flat answers side by side
  <task>.recursive.html      standalone interactive HTML delegation tree
  <task>.flat.html           standalone HTML page for the single-node baseline
  <task>.recursive.jsonl     append-only event journal for the recursive run
  <task>.flat.jsonl          append-only event journal for the flat run
```

## 3. Inspect a tree from the terminal

```bash
python -m delegator show results/offline-full postmortem
```

Flags:

- `--system recursive|flat` — pick which arm to inspect (default `recursive`).
- `--width 100` — line wrap width for task snippets.
- `--no-tasks` — omit per-node task text for a compact tree.
- `--answer` — print the root answer below the tree.

## 4. Regenerate the comparison report

If you edit `delegator/report.py` or want to re-print a saved run's Markdown
report without calling any model:

```bash
python -m delegator report results/offline-full
python -m delegator report results/offline-full --out report.md
```

## 5. Reading the report honestly

Every report ends with a **Reading this fairly** section documenting the exact
constraints of the run:

- Both systems received the same per-task budget and the same per-call
  `max_output_tokens` cap.
- Judge calls were billed to a separate `BudgetLedger` (default 400,000 tokens).
- Pairwise judging ran in both answer orderings; disagreements are reported as
  **splits** rather than resolved in favour of either system.
- Offline runs carry an explicit banner at the top, in the headline, and beside
  every quality table, and omit wall-clock timing.
