"""`python -m delegator` — run the experiment, read the results, see the trees."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .budget import AllocationPolicy
from .clients import DEFAULT_MODEL, AnthropicClient, ScriptedClient
from .models import RunResult
from .report import build_report
from .runner import (
    Experiment,
    ExperimentConfig,
    load_experiment,
    run_experiment,
)
from .tasks import TASKS, TASKS_BY_ID, get_task
from .tree import DelegationTree, render_ascii, render_summary

DEFAULT_RESULTS = "results"


def _client_factory(args: argparse.Namespace):
    if not args.live:
        return ScriptedClient
    import os

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "warning: --live was given but ANTHROPIC_API_KEY is not set; the "
            "Anthropic SDK will look for an `ant auth login` profile instead.",
            file=sys.stderr,
        )
    return lambda: AnthropicClient(model=args.model, effort=args.effort)


def _config(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        budget_per_task=args.budget,
        max_depth=args.depth,
        max_output_tokens=args.max_output,
        parallel_children=args.parallel,
        policy=AllocationPolicy(
            aggregation_reserve=args.aggregation_reserve,
            min_child_allowance=args.min_child,
            solve_floor=args.solve_floor,
        ),
        judge=not args.no_judge,
        write_html=not args.no_html,
    )


def _selected_tasks(spec: str | None):
    if not spec:
        return TASKS
    ids = [t.strip() for t in spec.split(",") if t.strip()]
    return [get_task(i) for i in ids]


# -- commands --------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    tasks = _selected_tasks(args.tasks)
    config = _config(args)
    experiment = run_experiment(
        _client_factory(args),
        tasks=tasks,
        config=config,
        results_dir=args.out,
        run_id=args.run_id,
        progress=(lambda msg: print(msg, flush=True)) if not args.quiet else None,
    )

    report = build_report(experiment)
    run_dir = Path(args.out) / experiment.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "comparison_report.md").write_text(report, encoding="utf-8")

    print()
    print(report if args.print_report else
          f"Wrote {run_dir / 'comparison_report.md'}")
    print(f"\nResults: {run_dir}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    path = Path(args.run_dir)
    if path.is_dir():
        path = path / "experiment.json"
    if not path.exists():
        print(f"no experiment.json at {path}", file=sys.stderr)
        return 2

    experiment = Experiment.from_dict(load_experiment(path))
    report = build_report(experiment)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(report)
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    path = Path(args.run_dir) / f"{args.task}.json"
    if not path.exists():
        print(f"no results for task {args.task!r} in {args.run_dir}",
              file=sys.stderr)
        return 2

    data = json.loads(path.read_text(encoding="utf-8"))
    result = RunResult.from_dict(data[args.system])
    tree = DelegationTree.from_result(result)

    print(render_summary(result, tree))
    print()
    print(render_ascii(tree, width=args.width, show_task=not args.no_tasks))
    if args.answer:
        print("\n--- ANSWER ---\n")
        print(result.answer or "(empty)")
    return 0


def cmd_tasks(args: argparse.Namespace) -> int:
    for task in sorted(TASKS, key=lambda t: (t.complexity, t.id)):
        print(f"c{task.complexity}  {task.id:22} {task.category:12} {task.title}")
        if args.verbose:
            print(f"      checks: {', '.join(c.name for c in task.checks)}")
            print(f"      rubric: {len(task.rubric)} criteria")
    print(f"\n{len(TASKS_BY_ID)} tasks, two per complexity level.")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """A fast offline sweep over one task per complexity level."""
    picked = [next(t for t in TASKS if t.complexity == c) for c in range(1, 6)]
    config = ExperimentConfig(
        budget_per_task=60_000,
        max_depth=3,
        policy=AllocationPolicy(min_child_allowance=4_000, solve_floor=1_500),
        write_html=not args.no_html,
    )
    experiment = run_experiment(
        ScriptedClient, tasks=picked, config=config, results_dir=args.out,
        run_id=args.run_id, progress=lambda msg: print(msg, flush=True),
    )
    report = build_report(experiment)
    run_dir = Path(args.out) / experiment.run_id
    (run_dir / "comparison_report.md").write_text(report, encoding="utf-8")
    print()
    print(report)
    return 0


# -- parser ----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m delegator",
        description="Recursive self-delegating agent vs. a flat single agent.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_run_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--budget", type=int, default=200_000,
                       help="token budget per task, shared across the whole tree")
        p.add_argument("--depth", type=int, default=3, help="max delegation depth")
        p.add_argument("--max-output", type=int, default=4_000,
                       help="per-call output cap, identical for both systems")
        p.add_argument("--min-child", type=int, default=6_000,
                       help="smallest worthwhile sub-agent allowance")
        p.add_argument("--solve-floor", type=int, default=2_000,
                       help="below this a node cannot answer at all")
        p.add_argument("--aggregation-reserve", type=float, default=0.15,
                       help="fraction a parent keeps back to combine answers")
        p.add_argument("--parallel", action="store_true",
                       help="run sibling agents concurrently")
        p.add_argument("--live", action="store_true",
                       help="use the Anthropic API instead of the scripted client")
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--effort", default="medium",
                       choices=["low", "medium", "high", "xhigh", "max"])
        p.add_argument("--no-judge", action="store_true")
        p.add_argument("--no-html", action="store_true")
        p.add_argument("--out", default=DEFAULT_RESULTS)
        p.add_argument("--run-id", default=None)

    run = sub.add_parser("run", help="run the full experiment")
    add_run_options(run)
    run.add_argument("--tasks", default=None,
                     help="comma-separated task ids (default: all ten)")
    run.add_argument("--quiet", action="store_true")
    run.add_argument("--print-report", action="store_true",
                     help="print the report instead of just its path")
    run.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="rebuild the report from saved results")
    report.add_argument("run_dir")
    report.add_argument("--out", default=None)
    report.set_defaults(func=cmd_report)

    show = sub.add_parser("show", help="print one run's delegation tree")
    show.add_argument("run_dir")
    show.add_argument("task")
    show.add_argument("--system", default="recursive",
                      choices=["recursive", "flat"])
    show.add_argument("--width", type=int, default=100)
    show.add_argument("--no-tasks", action="store_true",
                      help="omit each node's task text")
    show.add_argument("--answer", action="store_true", help="also print the answer")
    show.set_defaults(func=cmd_show)

    tasks = sub.add_parser("tasks", help="list the task suite")
    tasks.add_argument("-v", "--verbose", action="store_true")
    tasks.set_defaults(func=cmd_tasks)

    demo = sub.add_parser("demo", help="fast offline sweep, one task per level")
    demo.add_argument("--out", default=DEFAULT_RESULTS)
    demo.add_argument("--run-id", default="demo")
    demo.add_argument("--no-html", action="store_true")
    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyError as exc:
        print(f"error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


__all__ = ["build_parser", "main"]
