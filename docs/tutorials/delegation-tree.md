# 03 · Running & inspecting a tree

Both `RecursiveDelegatingAgent` and `FlatAgent` return the exact same
`RunResult` dataclass, and `DelegationTree` builds a navigable view over its
nodes with derived subtree totals and two renderers (`render_ascii` and
`render_html`).

## Run both agents on `postmortem`

```python
from delegator.agent import AgentConfig, RecursiveDelegatingAgent
from delegator.budget import AllocationPolicy
from delegator.clients import ScriptedClient
from delegator.flat import FlatAgent
from delegator.tasks import get_task
from delegator.tree import DelegationTree, render_ascii, render_summary

task = get_task("postmortem")
policy = AllocationPolicy(min_child_allowance=4_000, solve_floor=1_500)

rec_agent = RecursiveDelegatingAgent(ScriptedClient(), AgentConfig(max_depth=3))
rec_res = rec_agent.run(
    task.offline_prompt, task_id=task.id, budget=60_000, policy=policy
)

flat_agent = FlatAgent(ScriptedClient())
flat_res = flat_agent.run(
    task.offline_prompt, task_id=task.id, budget=60_000, policy=policy
)

tree = DelegationTree.from_result(rec_res)
print(render_summary(rec_res, tree))
print()
print(render_ascii(tree, width=76, show_task=False))
print()
print(render_summary(flat_res))
```

Output:

```text
recursive · task postmortem · ok
10 node(s), max depth 2, 6 leaf/leaves, branching 2.2
6,560/60,000 tokens (10.9%) · $0.0000 · 0.00s
stop reasons: model_choice×10

n0 [decompose/model_choice]
    own 1,085 tok · subtree 6,560 · budget 60,000
    ├── n1 [decompose/model_choice]
    │   own 745 tok · subtree 1,825 · budget 16,834
    │   ├── n4 [solve/model_choice]
    │   │   own 540 tok · subtree 540 · budget 6,976
    │   └── n5 [solve/model_choice]
    │       own 540 tok · subtree 540 · budget 6,975
    ├── n2 [decompose/model_choice]
    │   own 745 tok · subtree 1,825 · budget 16,834
    │   ├── n6 [solve/model_choice]
    │   │   own 540 tok · subtree 540 · budget 6,976
    │   └── n7 [solve/model_choice]
    │       own 540 tok · subtree 540 · budget 6,975
    └── n3 [decompose/model_choice]
        own 745 tok · subtree 1,825 · budget 16,833
        ├── n8 [solve/model_choice]
        │   own 540 tok · subtree 540 · budget 6,976
        └── n9 [solve/model_choice]
            own 540 tok · subtree 540 · budget 6,975

flat · task postmortem · ok
1 node(s), max depth 0, 1 leaf/leaves, branching 0.0
322/60,000 tokens (0.5%) · $0.0000 · 0.00s
stop reasons: single_agent×1
```

## Reading own vs. subtree spend

Every `NodeRecord.usage` stores only that node's **own** spend (its triage call
plus either its solve call or its aggregation call). `DelegationTree` computes
subtree totals on demand:

- `n0` spent `1,085` tokens itself (triage + aggregation), while its whole
  subtree spent `6,560` tokens across 10 agents.
- `n1`, `n2`, and `n3` each received a reserved allowance of `16,834` / `16,833`
  tokens (with the 1-token rounding remainder handed to the first children),
  spent `745` themselves, and split into two leaves each.
- `FlatAgent` ran one node (`n0`, `stop_reason="single_agent"`) and spent `322`
  tokens out of the same `60,000` budget.

## Writing the standalone HTML tree

To save a self-contained HTML page with light/dark theme toggle, hover tooltips,
and a table view:

```python
from pathlib import Path
from delegator.tree import render_html

html_doc = render_html(rec_res, tree, title="Incident postmortem — recursive")
Path("postmortem.html").write_text(html_doc, encoding="utf-8")
```

Next: [04 · Offline sweep & comparison report](experiment-report.md).
