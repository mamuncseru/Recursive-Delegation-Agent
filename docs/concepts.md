# Concepts

This page explains the architecture of `delegator` and the design decisions that
keep the recursive-vs-flat comparison interpretable.

---

## The recursive loop

Every node in the delegation tree runs the same three-stage loop in
`delegator/agent.py`:

1. **Triage** (`delegator/triage.py`) — a structured-output call against
   `TRIAGE_SCHEMA` returns `{complexity, strategy, reasoning, subtasks[]}`. The
   prompt tells the node its current depth, `max_depth`, remaining token budget,
   and `min_child_allowance`.
2. **Guards** — the model proposes; the guards dispose. A node decomposes only
   if **all four** conditions hold:
   - The model chose `strategy == "decompose"`.
   - It produced at least `MIN_SUBTASKS = 2` usable subtasks.
   - `depth < max_depth`.
   - `allowance.split_for(len(subtasks))` can fund every child above
     `min_child_allowance` while keeping `aggregation_reserve`.
3. **Execute** — either `_solve` (one call to `SOLVE_SYSTEM`) or `_decompose`
   (reserve child allowances up front → spawn children sequentially or in
   parallel → release children and refund unspent tokens → aggregate with
   `AGGREGATE_SYSTEM`).

---

## One shared budget pool

A common mistake in multi-agent systems is giving each agent a fixed per-call
cap and calling that a budget. Under that design, a tree of 15 agents spends
15× more silently and one runaway branch can starve the rest.

Here, the entire tree draws from one thread-safe `BudgetLedger`
(`delegator/budget.py`). Each node holds an `Allowance` carved out of its
parent's slice:

$$\text{remaining} = \text{limit} - \text{spent\_self} - \text{committed} - \text{reserved}$$

- **`reserve(node_id, amount)`** removes `amount` from the parent's free pool
  *before* the child starts. Siblings cannot spend tokens promised to one
  another, even when `--parallel` is enabled.
- **`charge(usage)`** records actual billable tokens (`input + output +
  cache_read + cache_write`). Charges are always recorded even if a call
  overshoots the estimate; `remaining` can go negative and `overspend` reports
  by how much so nothing is hidden.
- **`release(child)`** closes the child's allowance, moves its actual subtree
  spend into `committed`, and refunds `child.limit - used` back to the parent so
  the parent can spend it on aggregation.

### All-or-nothing allocation

`AllocationPolicy.split(remaining, n_children)` first sets aside
`aggregation_reserve` (default `0.15`, i.e., 15% of `remaining`):

$$\text{spendable} = \lfloor \text{remaining} \times (1 - \text{aggregation\_reserve}) \rfloor$$

If $\text{spendable} < \text{min\_child\_allowance} \times n_{\text{children}}$,
`split` returns `[]` and the parent falls back to solving directly. Funding 3 of
5 subtasks would silently drop two pieces of the task while still reporting
success.

### Metering every call

No agent calls a `ModelClient` directly. Every call passes through
`BudgetedCaller` (`delegator/clients.py`), which computes:

```python
affordable = self.allowance.remaining - (estimate_tokens(system) + estimate_tokens(prompt))
max_tokens = min(self.max_output_tokens, affordable)
```

A node deep in a tight budget writes a shorter response instead of blowing
through the pool; if `max_tokens < 1`, `BudgetedCaller` raises
`BudgetExhaustedForCall`, which the agent handles as a normal outcome.

---

## Stop reasons: chosen vs. forced

Every `NodeRecord` records both `strategy` (`solve` or `decompose`) and
`stop_reason` (`delegator/models.py`):

| `stop_reason` | `was_forced` | Meaning |
| --- | --- | --- |
| `model_choice` | `False` | The model chose to solve (or to decompose, for internal nodes) |
| `depth_capped` | `True` | Model wanted to decompose, but `depth >= max_depth` |
| `budget_floor` | `True` | Model wanted to decompose, but could not fund all subtasks |
| `budget_exhausted` | `True` | Below `solve_floor` or could not afford the triage call |
| `error` | `False` | Client raised or returned malformed / empty structured output |
| `single_agent` | `False` | Flat baseline — no delegation decision was ever offered |

Distinguishing `model_choice` from `depth_capped` and `budget_floor` is what
makes the comparison interpretable: a tree dominated by `budget_floor` tells you
the budget limits shaped the tree, not the model's judgement.

---

## Explicit degradation and status propagation

Budget exhaustion is never an unhandled exception. Every step degrades
explicitly:

- Cannot afford to decompose → falls back to `_solve` (`budget_floor`).
- Cannot afford to solve → returns an empty answer with `status="partial"`.
- Model output truncated (`stop_reason == "max_tokens"`) → `status="partial"`.
- Cannot afford aggregation (or aggregation fails / returns empty) → stitches
  non-empty child answers together with `status="partial"` rather than throwing
  away every child's work.
- All children returned empty → `status="failed"`.

Status propagation (`_combine` in `delegator/agent.py`) preserves an important
distinction: **only a node's own step can mark it `failed`**. A failed *child*
degrades its parent to `partial`, never `failed`, because the parent still
produced an answer with a hole in it.

---

## Keeping the flat comparison fair

`FlatAgent` (`delegator/flat.py`) is the control arm:

- Uses the same `ModelClient`, the same `BudgetLedger` total and
  `AllocationPolicy`, the same `Journal`, and the same `RunResult` shape (one
  node, `depth=0`, `stop_reason="single_agent"`).
- Uses the **same per-call `max_output_tokens`** (default `4_000`) as any single
  node in the recursive tree. Handicapping the flat baseline would manufacture a
  recursive win; giving it the same single-call cap means it typically leaves
  most of the shared budget unspent, which is a property of the architecture.

---

## Two-signal quality evaluation

Quality is measured in two independent ways (`delegator/tasks.py`,
`delegator/judge.py`):

1. **Deterministic checks (`Check`)** — regex, word-count bounds, section counts,
   and word-boundary prefix mentions (`mentions_all`, `mentions_any`). Cheap and
   immune to judge drift, but shallow: they catch omissions, not subtle errors.
2. **LLM judge (`Judge`)** — owns its **own** `BudgetLedger` (default 400,000
   tokens) so evaluation cost never appears in either system's budget:
   - **Blind pairwise in both orderings:** `(recursive as A, flat as B)` and
     `(flat as A, recursive as B)`. A win requires both orderings to agree
     (`PairwiseResult.consistent == True`). If the verdict flips when the
     answers swap places, it is reported as a **split** and counts for neither
     system.
   - **Independent rubric scoring:** each answer is scored 1–5 against the
     task's criteria with per-criterion `met` booleans and one-line evidence.

---

## Offline honesty

`ScriptedClient` drives the entire recursion deterministically without an API
key:

- Complexity is read from an explicit `[cN]` marker (provided by
  `Task.offline_prompt`) or a prose heuristic.
- Each decomposition produces strictly simpler subtasks (`complexity - 1`), so
  recursion always terminates even without a depth cap.
- Its pairwise and rubric judge methods hash the prompt to produce **deliberately
  neutral noise**, rather than rewarding longer answers (which would hand the
  recursive system a fake win). `report.build_report` flags offline quality as
  simulated in three places and omits wall-clock latency.
