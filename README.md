# Recursive Delegation Agent

An agent that, given a task, estimates its complexity and either **answers it
directly** or **splits it and spawns a sub-agent per part** — each sub-agent
facing the same decision, recursively. A max depth stops the recursion, a single
token budget shared across the whole tree stops the spending, and results are
aggregated back up into one answer.

Every run emits its delegation tree. The experiment compares cost against
quality versus a flat single agent on 10 tasks of varying complexity.

```
n0 [decompose/model_choice]      own 837 tok · subtree 6,582 · budget 60,000
├── n1 [decompose/model_choice]  own 799 · subtree 1,915 · budget 16,873
│   ├── n4 [solve/model_choice]  own 558 · budget 6,985
│   └── n5 [solve/model_choice]  own 558 · budget 6,984
├── n2 [decompose/model_choice]  …
└── n3 [solve/budget_floor]      own 616 · budget 8,378
```

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest                      # 309 offline tests
.venv/bin/python examples/offline_demo.py
```

No API key needed: a deterministic scripted client drives the entire recursion —
triage, decomposition, solving, aggregation and judging. A live run needs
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

**The budget is one object, not a per-agent allowance.** Every node draws from
one `BudgetLedger`. A parent *reserves* each child's slice before spawning it, so
the tokens leave the parent's pool immediately and one greedy branch cannot
starve its siblings. Unspent reservations are refunded when the child returns.

**Allocation is all-or-nothing.** If a parent cannot fund *every* subtask it
proposed, it refuses to decompose and answers directly instead. Funding three of
five would silently drop two pieces of the task and still report success.

**A chosen `solve` and a forced one are different facts.** `model_choice`,
`depth_capped`, `budget_floor`, `budget_exhausted` and `error` are recorded
separately on every node. Without that distinction the cost/quality comparison
cannot be interpreted — a tree full of `budget_floor` says the limits shaped the
result, not the model.

Degradation is explicit throughout: a node that cannot afford to delegate solves;
one that cannot afford to solve returns `partial`; a parent that cannot afford to
aggregate stitches its children's answers rather than losing them. A failed
*child* degrades its parent to `partial`, never to `failed` — `failed` means the
node itself produced nothing.

## The comparison

Both systems get the same client, the same budget, the same policy, and the same
per-call output cap. The judge bills a **separate** budget, so evaluation cost
never lands on the thing being evaluated.

Quality is measured two ways, because neither is sufficient alone:

- **Deterministic checks** per task — objective and immune to judge drift, but
  shallow.
- **An LLM judge** — blind pairwise in **both orderings** plus per-rubric
  scoring. A win requires both orderings to agree; a verdict that flips when the
  answers swap places is reported as a *split* rather than counted for whoever
  went second.

`results/<run_id>/` gets `comparison_report.md`, per-task JSON, both answers side
by side, a standalone HTML delegation tree per run, and the JSONL event tape.

## Visualization

`render_ascii` for the terminal; `render_html` for a self-contained page with
light/dark themes, hover detail, and a table view. Hue encodes one thing only —
what the node decided (delegated / answered by choice / answered under duress /
error). Node status rides a dashed ring plus a written label, never colour alone.
The three-hue categorical palette was checked with the data-viz palette validator
(all-pairs separation, both modes) rather than picked by eye.

## Offline honesty

Offline runs use a deliberately **neutral** scripted judge. Making it prefer the
longer answer would hand the recursive system a confident, entirely manufactured
win. The report states at the top, in the summary, and beside every quality table
that offline quality figures are simulated; wall-clock is suppressed entirely,
since timing scripted calls measures Python rather than the architecture.

Build status and phase-by-phase notes: [ROADMAP.md](ROADMAP.md).
