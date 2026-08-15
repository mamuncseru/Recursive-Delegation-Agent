"""Drives the experiment: both systems, all ten tasks, then the judging.

Fairness is enforced structurally rather than by convention. For each task the
two systems get a fresh ledger with the *same* total, the same policy, the same
client, and the same per-call output cap — and the judge bills a separate budget
entirely. The only thing that varies is the architecture.

Everything is written to `results/<run_id>/` as it happens: per-run JSON, the
delegation-tree page, and the journal tape. A sweep that dies on task 7 leaves
six complete tasks behind, not an empty directory.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from .agent import AgentConfig, RecursiveDelegatingAgent
from .budget import AllocationPolicy
from .clients import ModelClient, ScriptedClient
from .flat import FlatAgent
from .journal import Journal
from .judge import Judge, PairwiseResult, RubricScore
from .models import RunResult
from .tasks import TASKS, Task
from .tree import DelegationTree, render_html, render_summary

ClientFactory = Callable[[], ModelClient]


@dataclass(frozen=True)
class ExperimentConfig:
    budget_per_task: int = 200_000
    max_depth: int = 3
    max_output_tokens: int = 4_000
    parallel_children: bool = False
    policy: AllocationPolicy = field(default_factory=AllocationPolicy)
    judge_budget: int = 400_000
    judge: bool = True
    write_html: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentConfig":
        policy = d.get("policy", {})
        return cls(
            budget_per_task=d.get("budget_per_task", 200_000),
            max_depth=d.get("max_depth", 3),
            max_output_tokens=d.get("max_output_tokens", 4_000),
            parallel_children=d.get("parallel_children", False),
            policy=AllocationPolicy(**policy) if policy else AllocationPolicy(),
            judge_budget=d.get("judge_budget", 400_000),
            judge=d.get("judge", True),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_per_task": self.budget_per_task,
            "max_depth": self.max_depth,
            "max_output_tokens": self.max_output_tokens,
            "parallel_children": self.parallel_children,
            "judge_budget": self.judge_budget,
            "judge": self.judge,
            "policy": {
                "aggregation_reserve": self.policy.aggregation_reserve,
                "min_child_allowance": self.policy.min_child_allowance,
                "solve_floor": self.policy.solve_floor,
            },
        }


@dataclass(frozen=True)
class TaskOutcome:
    """Everything measured for one task."""

    task_id: str
    complexity: int
    recursive: RunResult
    flat: RunResult
    recursive_checks: dict[str, bool]
    flat_checks: dict[str, bool]
    pairwise: PairwiseResult | None = None
    recursive_rubric: RubricScore | None = None
    flat_rubric: RubricScore | None = None

    def check_score(self, system: str) -> float:
        checks = self.recursive_checks if system == "recursive" else self.flat_checks
        return (sum(checks.values()) / len(checks)) if checks else 0.0

    def result(self, system: str) -> RunResult:
        return self.recursive if system == "recursive" else self.flat

    def rubric(self, system: str) -> RubricScore | None:
        return self.recursive_rubric if system == "recursive" else self.flat_rubric

    @property
    def cost_ratio(self) -> float:
        """How many times more the recursive system spent. inf if flat spent 0."""
        if not self.flat.budget_spent:
            return float("inf")
        return self.recursive.budget_spent / self.flat.budget_spent

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskOutcome":
        pairwise = d.get("pairwise")
        rec_rubric = d.get("recursive_rubric")
        flat_rubric = d.get("flat_rubric")
        return cls(
            task_id=d["task_id"],
            complexity=d["complexity"],
            recursive=RunResult.from_dict(d["recursive"]),
            flat=RunResult.from_dict(d["flat"]),
            recursive_checks=d.get("recursive_checks", {}),
            flat_checks=d.get("flat_checks", {}),
            pairwise=PairwiseResult.from_dict(pairwise) if pairwise else None,
            recursive_rubric=RubricScore.from_dict(rec_rubric) if rec_rubric else None,
            flat_rubric=RubricScore.from_dict(flat_rubric) if flat_rubric else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "complexity": self.complexity,
            "recursive": self.recursive.to_dict(),
            "flat": self.flat.to_dict(),
            "recursive_checks": self.recursive_checks,
            "flat_checks": self.flat_checks,
            "check_score": {
                "recursive": self.check_score("recursive"),
                "flat": self.check_score("flat"),
            },
            "cost_ratio": self.cost_ratio,
            "pairwise": self.pairwise.to_dict() if self.pairwise else None,
            "recursive_rubric": (
                self.recursive_rubric.to_dict() if self.recursive_rubric else None),
            "flat_rubric": self.flat_rubric.to_dict() if self.flat_rubric else None,
        }


@dataclass(frozen=True)
class Experiment:
    run_id: str
    created_at: float
    model: str
    offline: bool
    config: ExperimentConfig
    outcomes: tuple[TaskOutcome, ...]
    judge_tokens: int = 0
    judge_cost_usd: float = 0.0

    @property
    def systems(self) -> tuple[str, str]:
        return ("recursive", "flat")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Experiment":
        return cls(
            run_id=d["run_id"],
            created_at=d.get("created_at", 0.0),
            model=d.get("model", "unknown"),
            offline=d.get("offline", False),
            config=ExperimentConfig.from_dict(d.get("config", {})),
            outcomes=tuple(TaskOutcome.from_dict(o) for o in d.get("outcomes", [])),
            judge_tokens=d.get("judge_tokens", 0),
            judge_cost_usd=d.get("judge_cost_usd", 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "model": self.model,
            "offline": self.offline,
            "config": self.config.to_dict(),
            "judge_tokens": self.judge_tokens,
            "judge_cost_usd": self.judge_cost_usd,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def run_experiment(client_factory: ClientFactory, *,
                   tasks: Iterable[Task] = TASKS,
                   config: ExperimentConfig | None = None,
                   results_dir: str | Path | None = None,
                   run_id: str | None = None,
                   offline: bool | None = None,
                   progress: Callable[[str], None] | None = None) -> Experiment:
    """Run both systems over `tasks`, judge the answers, persist everything."""
    config = config or ExperimentConfig()
    run_id = run_id or uuid.uuid4().hex[:12]
    tasks = list(tasks)

    probe = client_factory()
    model = getattr(probe, "model", "unknown")
    if offline is None:
        offline = isinstance(probe, ScriptedClient)

    out_dir = Path(results_dir) / run_id if results_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    say = progress or (lambda _msg: None)
    judge = Judge(client_factory(), budget=config.judge_budget) if config.judge \
        else None

    outcomes: list[TaskOutcome] = []
    for index, task in enumerate(tasks, start=1):
        say(f"[{index}/{len(tasks)}] {task.id} (complexity {task.complexity})")
        # Offline runs are told the task's complexity; live runs must infer it.
        prompt = task.offline_prompt if offline else task.prompt

        results: dict[str, RunResult] = {}
        for system in ("recursive", "flat"):
            journal = Journal(
                f"{run_id}:{task.id}:{system}",
                out_dir / f"{task.id}.{system}.jsonl" if out_dir else None,
            )
            with journal:
                if system == "recursive":
                    agent = RecursiveDelegatingAgent(
                        client_factory(),
                        AgentConfig(
                            max_depth=config.max_depth,
                            parallel_children=config.parallel_children,
                            max_output_tokens=config.max_output_tokens,
                        ),
                    )
                else:
                    agent = FlatAgent(client_factory(),
                                      max_output_tokens=config.max_output_tokens)
                results[system] = agent.run(
                    prompt, task_id=task.id, budget=config.budget_per_task,
                    run_id=f"{run_id}:{task.id}:{system}", policy=config.policy,
                    journal=journal,
                )
            say(f"    {system}: {render_summary(results[system]).splitlines()[1]}")

        outcome = TaskOutcome(
            task_id=task.id,
            complexity=task.complexity,
            recursive=results["recursive"],
            flat=results["flat"],
            recursive_checks=task.run_checks(results["recursive"].answer),
            flat_checks=task.run_checks(results["flat"].answer),
        )

        if judge is not None:
            outcome = replace(
                outcome,
                pairwise=judge.compare(task, results["recursive"].answer,
                                       results["flat"].answer),
                recursive_rubric=judge.score(task, "recursive",
                                             results["recursive"].answer),
                flat_rubric=judge.score(task, "flat", results["flat"].answer),
            )
            say(f"    judge: {outcome.pairwise.outcome} "
                f"(consistent={outcome.pairwise.consistent})")

        outcomes.append(outcome)
        if out_dir is not None:
            _persist_task(out_dir, task, outcome, config)

    experiment = Experiment(
        run_id=run_id,
        created_at=time.time(),
        model=model,
        offline=offline,
        config=config,
        outcomes=tuple(outcomes),
        judge_tokens=judge.spent if judge else 0,
        judge_cost_usd=sum(
            (o.pairwise.cost_usd if o.pairwise else 0.0)
            + (o.recursive_rubric.cost_usd if o.recursive_rubric else 0.0)
            + (o.flat_rubric.cost_usd if o.flat_rubric else 0.0)
            for o in outcomes
        ),
    )
    if out_dir is not None:
        (out_dir / "experiment.json").write_text(
            json.dumps(experiment.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )
    return experiment


def _persist_task(out_dir: Path, task: Task, outcome: TaskOutcome,
                  config: ExperimentConfig) -> None:
    (out_dir / f"{task.id}.json").write_text(
        json.dumps(outcome.to_dict(), indent=2, default=str), encoding="utf-8")
    (out_dir / f"{task.id}.answers.md").write_text(
        f"# {task.title}\n\n## Task\n\n{task.prompt}\n\n"
        f"## Recursive answer\n\n{outcome.recursive.answer or '(empty)'}\n\n"
        f"## Flat answer\n\n{outcome.flat.answer or '(empty)'}\n",
        encoding="utf-8")
    if config.write_html:
        for system in ("recursive", "flat"):
            result = outcome.result(system)
            (out_dir / f"{task.id}.{system}.html").write_text(
                render_html(result, DelegationTree.from_result(result),
                            title=f"{task.title} — {system}"),
                encoding="utf-8")


def load_experiment(path: str | Path) -> dict[str, Any]:
    """Read a persisted `experiment.json` back as plain data (for the report)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "ClientFactory",
    "Experiment",
    "ExperimentConfig",
    "TaskOutcome",
    "load_experiment",
    "run_experiment",
]
