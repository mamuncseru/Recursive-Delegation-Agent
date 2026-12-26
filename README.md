# Recursive Delegation Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-d97706)](https://mamuncseru.github.io/Recursive-Delegation-Agent/)
![Status](https://img.shields.io/badge/status-complete-22c55e)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)

An agent that, given a task, estimates its complexity and either **answers it
directly** or **splits it and spawns a sub-agent per part** — each sub-agent
facing the same decision, recursively. A max depth stops the recursion, a single
token budget shared across the whole tree stops the spending, and results are
aggregated back up into one answer.

📖 **Documentation:** <https://mamuncseru.github.io/Recursive-Delegation-Agent/>

## The question

> When an agent can recursively decompose a task and spawn sub-agents under one
> shared token budget, where on the complexity curve does delegation buy enough
> quality to justify its extra token cost over a flat single agent?

Every run emits its delegation tree (ASCII in the terminal and a standalone HTML
page per run). The experiment compares cost against quality versus a flat single
agent on 10 self-contained tasks spanning complexity levels 1 through 5.

```text
n0 [decompose/model_choice]      own 1,085 tok · subtree 6,560 · budget 60,000
├── n1 [decompose/model_choice]  own 745 · subtree 1,825 · budget 16,834
│   ├── n4 [solve/model_choice]  own 540 · subtree 540 · budget 6,976
│   └── n5 [solve/model_choice]  own 540 · subtree 540 · budget 6,975
├── n2 [decompose/model_choice]  own 745 · subtree 1,825 · budget 16,834
└── n3 [decompose/model_choice]  own 745 · subtree 1,825 · budget 16,833
```

## Headline result (offline harness)

No live API run is committed in this repository — the project is offline-first
so every mechanism is reproducible without credentials. On the full 10-task
offline sweep (`python -m delegator run`, 200,000-token budget per task, max
depth 3, `ScriptedClient`):

| Complexity | Tasks | Recursive tokens | Flat tokens | Cost ratio | Mean agents |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | 1,038 | 368 | 2.82× | 1.0 |
| 2 | 2 | 1,167 | 434 | 2.69× | 1.0 |
| 3 | 2 | 4,652 | 462 | 10.07× | 3.0 |
| 4 | 2 | 14,082 | 609 | 23.12× | 10.0 |
| 5 | 2 | 33,154 | 719 | 46.11× | 17.0 |
| **Total** | **10** | **54,093** | **2,592** | **20.87×** | **64 vs 10** |

Offline runs use a deliberately **neutral** scripted judge. Making it prefer the
longer answer would hand the recursive system a confident, entirely manufactured
win. The report states at the top, in the summary, and beside every quality table
that offline quality figures are simulated; wall-clock is suppressed entirely,
since timing scripted calls measures Python rather than the architecture. Set
`ANTHROPIC_API_KEY` and run `python -m delegator run --live` (default
`claude-opus-5`) for a live quality comparison. See
[Results](https://mamuncseru.github.io/Recursive-Delegation-Agent/results/) for
full tables.

## Quick start

```bash
git clone https://github.com/mamuncseru/Recursive-Delegation-Agent.git
cd Recursive-Delegation-Agent

python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest                      # 309 offline tests
.venv/bin/python examples/offline_demo.py
```

No API key needed: a deterministic scripted client drives the entire recursion —
triage, decomposition, solving, aggregation, and judging. A live run needs
`ANTHROPIC_API_KEY` and uses `claude-opus-5` by default.

```bash
python -m delegator tasks                 # the 10-task suite
python -m delegator demo                  # offline, one task per complexity level
python -m delegator run --live            # the real experiment
python -m delegator show results/<id> postmortem
python -m delegator report results/<id>
```

## How it works

Each node in the tree runs the same loop:

1. **Triage** — a structured-output call returns
   `{complexity, strategy: solve|decompose, reasoning, subtasks[]}`.
2. **Guards** — the model proposes, the guards dispose. A node decomposes only
   if the model asked for it, there is depth left, it proposed at least two
   subtasks, *and* every subtask can be funded. Whichever condition fails is
   recorded as the node's `stop_reason`.
3. **Solve**, or **allocate → spawn → aggregate**.

Three design decisions carry most of the weight:

- **The budget is one object, not a per-agent allowance.** Every node draws from
  one `BudgetLedger`. A parent *reserves* each child's slice before spawning it,
  so the tokens leave the parent's pool immediately and one greedy branch cannot
  starve its siblings. Unspent reservations are refunded when the child returns.
- **Allocation is all-or-nothing.** If a parent cannot fund *every* subtask it
  proposed (plus its `aggregation_reserve`), it refuses to decompose and answers
  directly instead. Funding three of five would silently drop two pieces of the
  task and still report success.
- **A chosen `solve` and a forced one are different facts.** `model_choice`,
  `depth_capped`, `budget_floor`, `budget_exhausted`, and `error` are recorded
  separately on every node. Without that distinction the cost/quality comparison
  cannot be interpreted — a tree full of `budget_floor` says the limits shaped
  the result, not the model.

Degradation is explicit throughout: a node that cannot afford to delegate solves;
one that cannot afford to solve returns `partial`; a parent that cannot afford to
aggregate stitches its children's answers rather than losing them. A failed
*child* degrades its parent to `partial`, never to `failed` — `failed` means the
node itself produced nothing.

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **Matched harness:** both systems get the same client, budget, policy, and per-call `max_output_tokens` | `runner.run_experiment` + `FlatAgent` |
| **Separate judge budget:** evaluation cost never lands on the system being evaluated | `Judge` owns its own `BudgetLedger` |
| **Two quality signals:** deterministic checks per task + LLM judge (blind pairwise + per-rubric) | `tasks.Check` + `judge.Judge` |
| **Position-bias visibility:** pairwise runs in both orderings; flipped verdicts are reported as *splits* | `PairwiseResult.consistent` / `outcome` |
| **Offline honesty:** neutral scripted judge, explicit warnings, wall-clock suppressed | `ScriptedClient` + `report.build_report` |

`results/<run_id>/` gets `comparison_report.md`, `experiment.json`, per-task
JSON, both answers side by side (`<task>.answers.md`), a standalone HTML
delegation tree per run, and the JSONL event tape.

## Visualization

`render_ascii` for the terminal; `render_html` for a self-contained page with
light/dark themes, hover detail, and a table view. Hue encodes one thing only —
what the node decided (delegated / answered by choice / answered under duress /
error). Node status rides a dashed ring plus a written label, never colour alone.
The three-hue categorical palette was checked with the data-viz palette validator
(all-pairs separation, both modes) rather than picked by eye.

## Status

| Phase | State |
| --- | --- |
| 0–2: scaffold, core models & JSONL journal, shared `BudgetLedger` | ✅ Done |
| 3–5: `AnthropicClient` / `ScriptedClient`, triage guards, recursive engine | ✅ Done |
| 6–7: delegation tree (ASCII + HTML), flat single-agent baseline | ✅ Done |
| 8–10: 10-task suite, runner & blind judge, comparison report, CLI & demo | ✅ Done |

All 11 phases are complete and covered by 309 offline tests. The full plan and
design commitments are in [ROADMAP.md](ROADMAP.md).

## Layout

```text
delegator/
  models.py      frozen dataclasses shared everywhere
  journal.py     append-only JSONL run log and reader
  budget.py      shared token pool, hierarchical Allowance, AllocationPolicy
  clients.py     AnthropicClient, ScriptedClient, BudgetedCaller
  triage.py      complexity estimation & stop guards
  agent.py       recursive self-delegating engine
  flat.py        single-agent baseline
  tree.py        tree assembly, subtree metrics, ASCII + HTML renderers
  tasks.py       the 10-task suite with checks and rubrics
  judge.py       blind pairwise (both orderings) + per-rubric scoring
  runner.py      paired experiment driver and per-task persistence
  report.py      markdown comparison report
  cli.py         python -m delegator
tests/           309 offline pytest tests
examples/        offline_demo.py
docs/            this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
