"""Turns an `Experiment` into the comparison report.

The report has one job: answer whether recursive delegation bought enough extra
quality to justify what it cost, and be honest when the data cannot say. Two
rules follow from that:

* An offline run's quality numbers are simulated, and the report says so at the
  top, in the summary, and beside every quality table. A reader who skims must
  not come away with a conclusion the data does not support.
* Pairwise wins require both orderings to agree. Splits are reported as their
  own column rather than folded into ties, because a judge that contradicts
  itself is a finding about the judge.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from .runner import Experiment, TaskOutcome
from .tasks import TASKS_BY_ID
from .tree import DelegationTree

SYSTEMS = ("recursive", "flat")
LABEL = {"recursive": "Recursive", "flat": "Flat"}

OFFLINE_WARNING = (
    "> **This is an offline run.** Both systems were driven by the deterministic "
    "scripted client and judged by a deliberately neutral scripted judge, so "
    "**every quality number below is simulated and means nothing**. Token, cost, "
    "and tree-shape figures are real — they measure the harness faithfully. Set "
    "`ANTHROPIC_API_KEY` and re-run with `--live` for a comparison that carries "
    "information about quality."
)


@dataclass(frozen=True)
class SystemTotals:
    system: str
    tokens: int
    cost_usd: float
    latency_s: float
    nodes: int
    quality: float | None       # mean rubric overall, 1-5
    checks: float               # mean deterministic check pass rate
    wins: int
    losses: int
    ties: int
    splits: int
    failures: int

    @property
    def tokens_per_quality_point(self) -> float | None:
        if not self.quality:
            return None
        return self.tokens / self.quality


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _rubric_scores(outcomes: Sequence[TaskOutcome], system: str) -> list[float]:
    return [
        o.rubric(system).overall
        for o in outcomes
        if o.rubric(system) and o.rubric(system).overall  # 0 means "judge failed"
    ]


def totals_for(outcomes: Sequence[TaskOutcome], system: str) -> SystemTotals:
    runs = [o.result(system) for o in outcomes]
    judged = [o for o in outcomes if o.pairwise and o.pairwise.verdicts]
    scores = _rubric_scores(outcomes, system)

    wins = sum(1 for o in judged if o.pairwise.outcome == system)
    splits = sum(1 for o in judged if not o.pairwise.consistent)
    ties = sum(1 for o in judged
               if o.pairwise.consistent and o.pairwise.outcome == "tie")
    losses = len(judged) - wins - splits - ties

    return SystemTotals(
        system=system,
        tokens=sum(r.budget_spent for r in runs),
        cost_usd=sum(r.cost_usd for r in runs),
        latency_s=sum(r.latency_s for r in runs),
        nodes=sum(r.node_count for r in runs),
        quality=_mean(scores) if scores else None,
        checks=_mean([o.check_score(system) for o in outcomes]),
        wins=wins, losses=losses, ties=ties, splits=splits,
        failures=sum(1 for r in runs if r.status == "failed"),
    )


def _fmt_quality(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def _fmt_ratio(a: float, b: float) -> str:
    if not b:
        return "n/a"
    return f"{a / b:.2f}×"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def build_report(experiment: Experiment) -> str:
    outcomes = list(experiment.outcomes)
    if not outcomes:
        return "# Comparison report\n\nNo tasks were run.\n"

    rec = totals_for(outcomes, "recursive")
    flat = totals_for(outcomes, "flat")
    when = datetime.fromtimestamp(experiment.created_at, timezone.utc)

    out: list[str] = [
        "# Recursive delegation vs. a flat agent",
        "",
        f"Run `{experiment.run_id}` · model `{experiment.model}` · "
        f"{len(outcomes)} tasks · {when:%Y-%m-%d %H:%M} UTC",
        "",
    ]
    if experiment.offline:
        out += [OFFLINE_WARNING, ""]

    out += [_headline(experiment, rec, flat), ""]
    out += ["## Cost", "", _cost_section(rec, flat, experiment.offline), ""]
    out += ["## Quality", "", _quality_section(experiment, rec, flat), ""]
    out += ["## Does delegation pay off as tasks get harder?", "",
            _by_complexity(outcomes, experiment), ""]
    out += ["## What the trees looked like", "", _tree_section(outcomes), ""]
    out += ["## Per-task detail", "", _per_task(outcomes, experiment), ""]
    out += ["## Reading this fairly", "", _caveats(experiment), ""]
    return "\n".join(out)


def _headline(experiment: Experiment, rec: SystemTotals,
              flat: SystemTotals) -> str:
    cost = _fmt_ratio(rec.tokens, flat.tokens)
    lines = [
        "## Headline",
        "",
        f"The recursive system spent **{cost} the tokens** of the flat agent "
        f"({rec.tokens:,} vs {flat.tokens:,}) across {len(experiment.outcomes)} "
        f"tasks, using {rec.nodes} agent(s) against {flat.nodes}.",
    ]

    if experiment.offline:
        lines += [
            "",
            "Whether that bought anything cannot be answered by this run — the "
            "quality figures below are simulated. What the run does establish is "
            "that the machinery works end to end and what the delegation "
            "overhead costs.",
        ]
        return "\n".join(lines)

    if rec.quality is None or flat.quality is None:
        lines += ["", "The judge produced no usable scores, so quality is unknown."]
        return "\n".join(lines)

    delta = rec.quality - flat.quality
    if rec.wins > flat.wins and delta > 0:
        verdict = (
            f"It won {rec.wins} of {rec.wins + flat.wins + rec.ties + rec.splits} "
            f"judged comparisons and scored {delta:+.2f} higher on the rubric "
            f"({rec.quality:.2f} vs {flat.quality:.2f})."
        )
    elif abs(delta) < 0.25 and rec.wins == flat.wins:
        verdict = (
            f"Quality came out effectively level ({rec.quality:.2f} vs "
            f"{flat.quality:.2f}), which makes the extra spend hard to justify "
            "on these tasks."
        )
    else:
        verdict = (
            f"It scored {delta:+.2f} against the flat agent on the rubric "
            f"({rec.quality:.2f} vs {flat.quality:.2f}), winning {rec.wins} "
            f"comparisons to {flat.wins}."
        )
    lines += ["", verdict]

    if rec.tokens_per_quality_point and flat.tokens_per_quality_point:
        lines += [
            "",
            f"Per point of rubric score that is "
            f"{rec.tokens_per_quality_point:,.0f} tokens for the recursive "
            f"system against {flat.tokens_per_quality_point:,.0f} for the flat "
            f"one — "
            + ("delegation is the more expensive way to buy quality here."
               if rec.tokens_per_quality_point > flat.tokens_per_quality_point
               else "delegation buys quality more cheaply here."),
        ]
    return "\n".join(lines)


def _cost_section(rec: SystemTotals, flat: SystemTotals, offline: bool) -> str:
    rows = [
        ["Tokens spent", f"{rec.tokens:,}", f"{flat.tokens:,}",
         _fmt_ratio(rec.tokens, flat.tokens)],
        ["Cost (USD)", f"${rec.cost_usd:.4f}", f"${flat.cost_usd:.4f}",
         _fmt_ratio(rec.cost_usd, flat.cost_usd)],
        ["Agents run", f"{rec.nodes}", f"{flat.nodes}",
         _fmt_ratio(rec.nodes, flat.nodes)],
        # Offline, a "call" is a dictionary lookup — the ratio is real
        # arithmetic over meaningless inputs, which is worse than no number.
        ["Wall clock (s)",
         "n/a" if offline else f"{rec.latency_s:.1f}",
         "n/a" if offline else f"{flat.latency_s:.1f}",
         "n/a" if offline else _fmt_ratio(rec.latency_s, flat.latency_s)],
        ["Runs that failed", f"{rec.failures}", f"{flat.failures}", "—"],
    ]
    text = _table(["Measure", "Recursive", "Flat", "Ratio"], rows)
    if offline:
        text += ("\n\nWall clock is omitted: scripted calls return instantly, so "
                 "timing an offline run measures Python, not the architecture.")
    return text


def _quality_section(experiment: Experiment, rec: SystemTotals,
                     flat: SystemTotals) -> str:
    judged = rec.wins + flat.wins + rec.ties + rec.splits
    rows = [
        ["Rubric score (mean, 1-5)", _fmt_quality(rec.quality),
         _fmt_quality(flat.quality)],
        ["Deterministic checks passed", f"{rec.checks:.0%}", f"{flat.checks:.0%}"],
        ["Pairwise wins (both orderings agreed)", f"{rec.wins}", f"{flat.wins}"],
        ["Pairwise ties", f"{rec.ties}", f"{flat.ties}"],
        ["Judge contradicted itself", f"{rec.splits}", f"{flat.splits}"],
    ]
    text = _table(["Measure", "Recursive", "Flat"], rows)

    notes = [
        "",
        f"A win requires the judge to reach the same verdict with the answers "
        f"presented in both orders. Of {judged} judged comparisons, "
        f"{rec.splits} flipped when the order was swapped and are counted for "
        f"neither system.",
    ]
    if experiment.offline:
        notes += ["", "*(Simulated — see the warning at the top.)*"]
    return "\n".join([text, *notes])


def _by_complexity(outcomes: Sequence[TaskOutcome],
                   experiment: Experiment) -> str:
    bands: dict[int, list[TaskOutcome]] = {}
    for outcome in outcomes:
        bands.setdefault(outcome.complexity, []).append(outcome)

    rows = []
    for complexity in sorted(bands):
        group = bands[complexity]
        rec = totals_for(group, "recursive")
        flat = totals_for(group, "flat")
        quality_delta = (
            f"{rec.quality - flat.quality:+.2f}"
            if rec.quality is not None and flat.quality is not None else "n/a"
        )
        rows.append([
            str(complexity),
            str(len(group)),
            f"{rec.tokens:,}",
            f"{flat.tokens:,}",
            _fmt_ratio(rec.tokens, flat.tokens),
            f"{_mean([o.result('recursive').node_count for o in group]):.1f}",
            quality_delta,
        ])

    text = _table(
        ["Complexity", "Tasks", "Recursive tokens", "Flat tokens", "Cost ratio",
         "Mean agents", "Quality delta"],
        rows,
    )
    note = (
        "\n\nThis is the table the experiment exists for: if delegation earns "
        "its keep anywhere, the quality delta should climb with complexity while "
        "the cost ratio stays flat."
    )
    if experiment.offline:
        note += " *(The quality column is simulated here.)*"
    return text + note


def _tree_section(outcomes: Sequence[TaskOutcome]) -> str:
    stop_reasons: dict[str, int] = {}
    depths, branching, utilisation = [], [], []

    for outcome in outcomes:
        tree = DelegationTree.from_result(outcome.recursive)
        stats = tree.stats()
        depths.append(stats.max_depth)
        if stats.branching_factor:
            branching.append(stats.branching_factor)
        utilisation.append(outcome.recursive.budget_utilisation)
        for reason, count in stats.by_stop_reason.items():
            stop_reasons[reason] = stop_reasons.get(reason, 0) + count

    rows = [
        ["Deepest tree", f"{max(depths)}" if depths else "0"],
        ["Mean depth", f"{_mean(depths):.1f}"],
        ["Mean branching factor", f"{_mean(branching):.1f}"
         if branching else "n/a (nothing delegated)"],
        ["Mean budget used", f"{_mean(utilisation):.1%}"],
    ]
    text = _table(["Measure", "Value"], rows)

    reason_rows = [[reason, str(count)] for reason, count
                   in sorted(stop_reasons.items(), key=lambda kv: -kv[1])]
    return (
        text
        + "\n\n**Why each agent stopped recursing**\n\n"
        + _table(["Stop reason", "Nodes"], reason_rows)
        + "\n\n`model_choice` means the agent judged the task small enough to "
          "answer. `depth_capped` and `budget_floor` mean it wanted to delegate "
          "and was not allowed to — a high count there means the limits, not the "
          "model, shaped these trees."
    )


def _per_task(outcomes: Sequence[TaskOutcome], experiment: Experiment) -> str:
    rows = []
    for outcome in outcomes:
        task = TASKS_BY_ID.get(outcome.task_id)
        pairwise = outcome.pairwise
        if pairwise is None:
            verdict = "not judged"
        elif not pairwise.verdicts:
            verdict = "judge failed"
        elif not pairwise.consistent:
            verdict = "split"
        else:
            verdict = {"recursive": "recursive", "flat": "flat",
                       "tie": "tie"}[pairwise.outcome]

        rows.append([
            f"`{outcome.task_id}`",
            str(outcome.complexity),
            str(outcome.recursive.node_count),
            f"{outcome.recursive.budget_spent:,}",
            f"{outcome.flat.budget_spent:,}",
            f"{outcome.cost_ratio:.1f}×" if outcome.cost_ratio != float("inf")
            else "n/a",
            f"{outcome.check_score('recursive'):.0%}",
            f"{outcome.check_score('flat'):.0%}",
            verdict,
        ])

    text = _table(
        ["Task", "Cx", "Agents", "Rec. tokens", "Flat tokens", "Ratio",
         "Rec. checks", "Flat checks", "Pairwise"],
        rows,
    )
    if experiment.offline:
        text += ("\n\n*The pairwise column is simulated. The check columns are "
                 "real, but scripted answers are not trying to pass them.*")
    return text


def _caveats(experiment: Experiment) -> str:
    config = experiment.config
    points = [
        f"Both systems got the same **{config.budget_per_task:,}-token** budget "
        f"per task and the same **{config.max_output_tokens:,}-token** cap per "
        "call. The flat agent cannot spend a tree-sized budget through one call, "
        "so it leaves most of it unused — that is the architecture, not a "
        "handicap.",
        f"The recursive system was capped at **depth {config.max_depth}**. A "
        "different cap would produce different trees and different costs.",
        "Judging cost was billed to a **separate budget**, so it never appears "
        "in either system's numbers.",
        "Pairwise verdicts were taken in **both orderings**; disagreements are "
        "reported as splits rather than being resolved in someone's favour.",
    ]
    if not config.parallel_children:
        points.append(
            "Children ran **sequentially**, so the wall-clock figures are a "
            "worst case for the recursive system. Running siblings in parallel "
            "changes latency but not token cost."
        )
    if experiment.offline:
        points.append(
            "**Offline run**: quality figures are simulated and carry no "
            "information. Only cost, tree shape, and the harness's behaviour "
            "are real."
        )
    return "\n".join(f"- {p}" for p in points)


__all__ = ["OFFLINE_WARNING", "SystemTotals", "build_report", "totals_for"]
