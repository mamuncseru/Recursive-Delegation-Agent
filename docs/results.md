# Results

No live `ANTHROPIC_API_KEY` run is committed in this repository. All numbers
below come directly from running the deterministic offline harness
(`ScriptedClient`), which measures **token overhead, tree shape, budget
utilisation, and stop-reason mechanics** faithfully while keeping quality
verdicts deliberately neutral.

<div class="ag-verdict" markdown>

**What these numbers do and do not say.** Token counts, cost ratios, node
counts, depths, and stop reasons are real measurements of the delegation
harness. Quality scores and pairwise verdicts in offline mode are **simulated**
by a neutral hash-based judge and carry no information about which architecture
writes better answers. Run `python -m delegator run --live` with
`ANTHROPIC_API_KEY` to measure real quality on Claude.

</div>

---

## Full 10-task offline sweep

Command:

```bash
python -m delegator run --run-id offline-full --print-report
```

Configuration: `budget_per_task = 200,000`, `max_depth = 3`,
`max_output_tokens = 4,000`, `min_child_allowance = 6,000`,
`solve_floor = 2,000`, `aggregation_reserve = 0.15`, sequential children.

### Cost and scale

| Measure | Recursive | Flat | Ratio |
| --- | --- | --- | --- |
| Tokens spent | 54,093 | 2,592 | **20.87×** |
| Cost (USD) | \$0.0000 | \$0.0000 | n/a |
| Agents run | 64 | 10 | **6.40×** |
| Wall clock (s) | n/a | n/a | n/a |
| Runs that failed | 0 | 0 | — |

Wall clock is omitted in offline reports because scripted calls return
immediately and timing them measures Python overhead rather than architecture.

### Scaling by complexity band

| Complexity | Tasks | Recursive tokens | Flat tokens | Cost ratio | Mean agents |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | 1,038 | 368 | 2.82× | 1.0 |
| 2 | 2 | 1,167 | 434 | 2.69× | 1.0 |
| 3 | 2 | 4,652 | 462 | 10.07× | 3.0 |
| 4 | 2 | 14,082 | 609 | 23.12× | 10.0 |
| 5 | 2 | 33,154 | 719 | 46.11× | 17.0 |

Even at complexity 1–2, where the recursive agent never delegates (1.0 agent per
task), it still spends **2.7–2.8×** the flat agent's tokens because it pays for
the structured triage call before solving. At complexity 3–5, token cost climbs
sharply with tree size — which is the cost hurdle a live model must clear in
quality for delegation to pay off.

### Tree shape and stop reasons

| Measure | Value |
| --- | --- |
| Deepest tree | 2 |
| Mean depth | 1.0 |
| Mean branching factor | 2.5 |
| Mean budget used | 2.7% |

| Stop reason | Nodes |
| --- | --- |
| `model_choice` | 40 |
| `budget_floor` | 24 |

Notice why the c5 tasks (`monolith_migration` and `eu_expansion`) hit
`budget_floor` at depth 2 even though mean budget utilisation across the whole
tree was only 2.7%: at 200,000 tokens, depth 0 splits into 4 children (~42k
each), each of which splits into 3 grandchildren (~11.6k each). At depth 2,
each grandchild wants to split into 2 children requiring `2 × 6,000 = 12,000`
tokens after the 15% aggregation reserve (~9.9k spendable), so the
all-or-nothing funding guard stops all 12 grandchildren per c5 task (24 nodes
total) cleanly at `budget_floor`.

### Per-task breakdown

| Task | Cx | Agents | Rec. tok | Flat tok | Ratio |
| --- | --- | --- | --- | --- | --- |
| `arithmetic` | 1 | 1 | 491 | 166 | 3.0× |
| `definition` | 1 | 1 | 547 | 202 | 2.7× |
| `race_condition` | 2 | 1 | 593 | 225 | 2.6× |
| `regex_review` | 2 | 1 | 574 | 209 | 2.7× |
| `locking` | 3 | 3 | 2,306 | 229 | 10.1× |
| `rate_limiter` | 3 | 3 | 2,346 | 233 | 10.1× |
| `postmortem` | 4 | 10 | 6,566 | 322 | 20.4× |
| `curriculum` | 4 | 10 | 7,516 | 287 | 26.2× |
| `monolith_migration` | 5 | 17 | 17,301 | 361 | 47.9× |
| `eu_expansion` | 5 | 17 | 15,853 | 358 | 44.3× |

---

## 5-task offline demo (`examples/offline_demo.py`)

With a tighter budget (`budget_per_task = 60,000`, `min_child_allowance = 4,000`,
`solve_floor = 1,500`) across one task per complexity level:

| Task | Cx | Agents | Depth | Rec. tok | Stop reasons |
| --- | --- | --- | --- | --- | --- |
| `arithmetic` | 1 | 1 | 0 | 491 | `model_choice`×1 |
| `race_condition` | 2 | 1 | 0 | 593 | `model_choice`×1 |
| `locking` | 3 | 3 | 1 | 2,305 | `model_choice`×3 |
| `postmortem` | 4 | 10 | 2 | 6,560 | `model_choice`×10 |
| `monolith_migration` | 5 | 5 | 1 | 5,454 | `model_choice`×1, `budget_floor`×4 |

Total: **15,403 recursive tokens vs 1,303 flat tokens (11.82×)**, 20 agents vs
5. Tightening the budget from 200k to 60k pushes `monolith_migration`'s
`budget_floor` up from depth 2 to depth 1, shrinking it from 17 agents to 5 —
demonstrating how the funding guard throttles recursion before spending runs
away.

---

## Known limitations and next measurements

- **No live run committed yet.** Live quality comparisons require
  `ANTHROPIC_API_KEY` and `python -m delegator run --live`.
- **Single-model pricing table.** `PRICING` in `delegator/clients.py` includes
  `claude-opus-5`, `claude-opus-4-8`, `claude-sonnet-5`, and `claude-haiku-4-5`
  (unknown model names fall back to `claude-opus-5` pricing).
- **Self-contained tasks only.** The 10-task suite deliberately excludes web
  search, code execution, and external files so architecture is the only
  variable.
- **Sequential default.** Sibling sub-agents run sequentially by default for
  reproducibility; pass `--parallel` to measure concurrent wall-clock latency.
