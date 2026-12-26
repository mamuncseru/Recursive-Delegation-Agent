# 04 · Offline sweep & comparison report

`delegator/judge.py`, `delegator/runner.py`, and `delegator/report.py` tie both
agents together into a repeatable experiment. This tutorial runs a small paired
sweep from Python and shows how position-bias splits and the CLI work.

## 1. Pairwise judging and a 3-task sweep

```python
from delegator.agent import AgentConfig, RecursiveDelegatingAgent
from delegator.budget import AllocationPolicy
from delegator.clients import ScriptedClient
from delegator.flat import FlatAgent
from delegator.judge import Judge
from delegator.runner import ExperimentConfig, run_experiment
from delegator.tasks import get_task

task = get_task("postmortem")
policy = AllocationPolicy(min_child_allowance=4_000, solve_floor=1_500)

rec_res = RecursiveDelegatingAgent(ScriptedClient(), AgentConfig(max_depth=3)).run(
    task.offline_prompt, task_id=task.id, budget=60_000, policy=policy
)
flat_res = FlatAgent(ScriptedClient()).run(
    task.offline_prompt, task_id=task.id, budget=60_000, policy=policy
)

# Judge owns its own separate budget ledger
judge = Judge(ScriptedClient(), budget=400_000)
pw = judge.compare(task, rec_res.answer, flat_res.answer)
print("pairwise winners:", pw.winners, "consistent:", pw.consistent, "outcome:", pw.outcome)
print("judge tokens billed separately:", judge.spent)

# Run a 3-task paired experiment
exp = run_experiment(
    ScriptedClient,
    tasks=[get_task("arithmetic"), get_task("locking"), get_task("postmortem")],
    config=ExperimentConfig(
        budget_per_task=60_000,
        max_depth=3,
        policy=policy,
    ),
)
print("experiment tasks:", len(exp.outcomes), "offline:", exp.offline, "judge_tokens:", exp.judge_tokens)
for o in exp.outcomes:
    print(
        f"  {o.task_id:12} c{o.complexity} agents={o.recursive.node_count:2} "
        f"rec={o.recursive.budget_spent:5,} flat={o.flat.budget_spent:3,} "
        f"ratio={o.cost_ratio:4.1f}x"
    )
```

Output:

```text
pairwise winners: ('flat', 'recursive') consistent: False outcome: tie
judge tokens billed separately: 1084
experiment tasks: 3 offline: True judge_tokens: 5398
  arithmetic   c1 agents= 1 rec=  491 flat=166 ratio= 3.0x
  locking      c3 agents= 3 rec=2,305 flat=229 ratio=10.1x
  postmortem   c4 agents=10 rec=6,560 flat=322 ratio=20.4x
```

Look closely at the first line of output:

- On presentation 1 (`recursive` as A, `flat` as B), the judge picked `flat`.
- On presentation 2 (`flat` as A, `recursive` as B), the judge picked
  `recursive`.
- Because the verdict flipped when the answers swapped places,
  `pw.consistent` is `False` and `pw.outcome` resolves to `"tie"` — and in
  `comparison_report.md` it is counted in the dedicated **"Judge contradicted
  itself"** row rather than handed to either system.
- The `1,084` judge tokens are accounted on `judge.spent`, never on either
  agent's `RunResult.budget_spent`.

## 2. Run the full suite from the CLI

To persist all artifacts (`experiment.json`, `comparison_report.md`,
`<task>.json`, `<task>.answers.md`, `<task>.*.html`, and `<task>.*.jsonl`) under
`results/`:

```bash
python -m delegator run --run-id my-offline-run --print-report
python -m delegator show results/my-offline-run monolith_migration --no-tasks
python -m delegator report results/my-offline-run
```

To run the same pipeline on Claude instead of `ScriptedClient`, see
[Live runs with Claude](../guides/live-runs.md).
