# 02 · Triage & stop guards

In `delegator/triage.py`, the model proposes a strategy (`solve` or `decompose`)
via a strict JSON schema (`TRIAGE_SCHEMA`), and four guards decide whether that
proposal is allowed to execute. Every `TriageDecision` records both `strategy`
and `stop_reason` so you can always tell a chosen `solve` apart from a forced
one.

## Trigger every stop reason

`ScriptedClient` reads `[cN]` complexity markers and proposes decomposition
whenever `complexity >= 3` (`decompose_at = 3`). Varying `depth` and `budget`
exercises every guard in one short script:

```python
from delegator.budget import AllocationPolicy, BudgetLedger
from delegator.clients import BudgetedCaller, ScriptedClient
from delegator.triage import triage

def run_triage(task, depth=0, max_depth=3, budget=60_000):
    policy = AllocationPolicy(min_child_allowance=4_000, solve_floor=1_500)
    ledger = BudgetLedger(total=budget, policy=policy)
    allowance = ledger.root_allowance("n0")
    caller = BudgetedCaller(ScriptedClient(), allowance, "n0")
    return triage(caller, task, depth=depth, max_depth=max_depth, allowance=allowance)

for label, kwargs in [
    ("c2 trivial", dict(task="[c2] Explain a race condition")),
    ("c4 normal", dict(task="[c4] Write an incident postmortem")),
    ("c4 depth_capped", dict(task="[c4] Write an incident postmortem", depth=3, max_depth=3)),
    ("c4 budget_floor", dict(task="[c4] Write an incident postmortem", budget=10_000)),
    ("c4 budget_exhausted", dict(task="[c4] Write an incident postmortem", budget=1_000)),
]:
    d = run_triage(**kwargs)
    print(
        f"{label:20} -> strategy={d.strategy:9} "
        f"stop_reason={d.stop_reason:16} forced={str(d.was_forced):5} "
        f"subtasks={len(d.subtasks)}"
    )
```

Output:

```text
c2 trivial           -> strategy=solve     stop_reason=model_choice     forced=False subtasks=0
c4 normal            -> strategy=decompose stop_reason=model_choice     forced=False subtasks=3
c4 depth_capped      -> strategy=solve     stop_reason=depth_capped     forced=True  subtasks=0
c4 budget_floor      -> strategy=solve     stop_reason=budget_floor     forced=True  subtasks=0
c4 budget_exhausted  -> strategy=solve     stop_reason=budget_exhausted forced=True  subtasks=0
```

## Guard order

`triage()` evaluates guards in a fixed order:

1. **Guard 0 (`budget_exhausted`):** checked *before* calling the model. If
   `not allowance.can_solve()` (remaining tokens below `solve_floor`), triage
   skips the model call completely so it does not burn the last tokens asking
   whether to delegate.
2. **Structured call & parsing (`error`):** if the response is truncated or not
   valid JSON, triage falls back to `solve` with `stop_reason="error"`.
3. **Model choice (`model_choice`):** if the model returned `"solve"`, accept
   it.
4. **Guard 1 (`MIN_SUBTASKS = 2`):** decomposing into 0 or 1 subtask is pure
   overhead; falls back to `solve`.
5. **Guard 2 (`depth_capped`):** if `depth >= max_depth`, override to `solve`.
6. **Guard 3 (`budget_floor`):** if `allowance.split_for(len(subtasks))` returns
   `[]`, override to `solve`.

Notice that `d.was_forced` is `True` precisely for `depth_capped`,
`budget_floor`, and `budget_exhausted`.

Next: [03 · Running & inspecting a tree](delegation-tree.md).
