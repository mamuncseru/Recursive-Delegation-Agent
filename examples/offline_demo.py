"""End-to-end offline demo — no API key, no network, a few seconds.

Runs one task per complexity level through both systems, judges the answers,
prints the delegation trees and the comparison report, and writes the HTML tree
pages next to them.

    python examples/offline_demo.py [output_dir]

Everything is driven by the deterministic scripted client, so the *quality*
numbers are simulated and say nothing about which architecture is better. What
this demonstrates is the machinery: budget sharing, the depth and funding
guards, aggregation back up the tree, and the shape of the report you get from a
live run.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from delegator.budget import AllocationPolicy          # noqa: E402
from delegator.clients import ScriptedClient           # noqa: E402
from delegator.report import build_report              # noqa: E402
from delegator.runner import ExperimentConfig, run_experiment  # noqa: E402
from delegator.tasks import TASKS                      # noqa: E402
from delegator.tree import DelegationTree, render_ascii  # noqa: E402

RULE = "=" * 78


def main(out_dir: str = "results") -> int:
    # One task per complexity level, 1 through 5.
    tasks = [next(t for t in TASKS if t.complexity == c) for c in range(1, 6)]

    config = ExperimentConfig(
        budget_per_task=60_000,
        max_depth=3,
        # Floors scaled down to match the scripted client's small token counts;
        # a live run wants the defaults.
        policy=AllocationPolicy(min_child_allowance=4_000, solve_floor=1_500),
    )

    print(RULE)
    print("Recursive delegation vs. a flat agent — offline demo")
    print(RULE)
    for task in tasks:
        print(f"  c{task.complexity}  {task.id:22} {task.title}")
    print()

    experiment = run_experiment(
        ScriptedClient, tasks=tasks, config=config, results_dir=out_dir,
        run_id="offline-demo", progress=lambda msg: print(msg, flush=True),
    )

    print()
    print(RULE)
    print("Delegation trees")
    print(RULE)
    for outcome in experiment.outcomes:
        tree = DelegationTree.from_result(outcome.recursive)
        stats = tree.stats()
        print(f"\n--- {outcome.task_id} (complexity {outcome.complexity}) — "
              f"{stats.node_count} agent(s), depth {stats.max_depth}, "
              f"{outcome.recursive.budget_spent:,} tokens")
        print(render_ascii(tree, width=76, show_task=False))

    report = build_report(experiment)
    run_dir = Path(out_dir) / experiment.run_id
    (run_dir / "comparison_report.md").write_text(report, encoding="utf-8")

    print()
    print(RULE)
    print(report)
    print(RULE)
    print(f"Wrote results to {run_dir}/")
    print("  comparison_report.md   the report above")
    print("  <task>.recursive.html  the delegation tree, in a browser")
    print("  <task>.answers.md      both systems' answers side by side")
    print("  <task>.*.jsonl         the event tape for each run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "results"))
