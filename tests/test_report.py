import pytest

from delegator.budget import AllocationPolicy
from delegator.clients import ScriptedClient
from delegator.judge import PairwiseResult, RubricScore, Verdict
from delegator.models import Usage
from delegator.report import OFFLINE_WARNING, build_report, totals_for
from delegator.runner import ExperimentConfig, run_experiment
from delegator.tasks import TASKS

CONFIG = ExperimentConfig(
    budget_per_task=60_000, max_depth=3,
    policy=AllocationPolicy(min_child_allowance=4_000, solve_floor=1_500),
)


def sweep(tasks=TASKS[:4], config=CONFIG, **kw):
    kw.setdefault("run_id", "r1")
    return run_experiment(ScriptedClient, tasks=tasks, config=config, **kw)


def rubric(system, overall, n=3):
    return RubricScore("t", system, tuple(("c", True, "") for _ in range(n)),
                       overall, "", Usage.zero(), 0.0)


def pairwise(*winning_systems):
    verdicts = tuple(
        Verdict("A" if w == a else "B", "clear", "", a_was=a)
        for w, a in zip(winning_systems, ("recursive", "flat"))
    )
    return PairwiseResult("t", verdicts, Usage.zero(), 0.0)


# -- totals ----------------------------------------------------------------


def test_totals_aggregate_both_systems():
    exp = sweep(tasks=TASKS)   # needs compound tasks for the tree to have depth
    rec = totals_for(exp.outcomes, "recursive")
    flat = totals_for(exp.outcomes, "flat")

    assert rec.tokens == sum(o.recursive.budget_spent for o in exp.outcomes)
    assert flat.tokens == sum(o.flat.budget_spent for o in exp.outcomes)
    assert rec.nodes > flat.nodes
    # The flat agent is exactly one agent per task, always.
    assert flat.nodes == len(exp.outcomes)


def test_simple_tasks_produce_no_delegation_advantage_in_node_count():
    """On c1/c2 tasks the recursive system is also a single agent."""
    exp = sweep(tasks=TASKS[:4])
    rec = totals_for(exp.outcomes, "recursive")
    flat = totals_for(exp.outcomes, "flat")

    assert rec.nodes == flat.nodes == 4
    # It still pays for the triage call it did not need.
    assert rec.tokens > flat.tokens


def test_wins_require_both_orderings_to_agree():
    from dataclasses import replace

    exp = sweep(tasks=TASKS[:2])
    outcomes = (
        replace(exp.outcomes[0], pairwise=pairwise("recursive", "recursive")),
        replace(exp.outcomes[1], pairwise=pairwise("recursive", "flat")),
    )
    rec = totals_for(outcomes, "recursive")

    assert rec.wins == 1        # only the consistent one counts
    assert rec.splits == 1
    assert rec.ties == 0


def test_quality_is_none_when_the_judge_produced_nothing():
    exp = sweep(config=ExperimentConfig(budget_per_task=60_000, judge=False,
                                        policy=CONFIG.policy))
    assert totals_for(exp.outcomes, "recursive").quality is None


def test_zero_quality_scores_are_excluded_not_averaged_in():
    from dataclasses import replace

    exp = sweep(tasks=TASKS[:2])
    outcomes = (
        replace(exp.outcomes[0], recursive_rubric=rubric("recursive", 4)),
        # overall=0 means the judge failed, not that the answer scored zero.
        replace(exp.outcomes[1], recursive_rubric=rubric("recursive", 0)),
    )
    assert totals_for(outcomes, "recursive").quality == pytest.approx(4.0)


def test_tokens_per_quality_point():
    from dataclasses import replace

    exp = sweep(tasks=TASKS[:1])
    outcomes = (replace(exp.outcomes[0], recursive_rubric=rubric("recursive", 4)),)
    totals = totals_for(outcomes, "recursive")
    assert totals.tokens_per_quality_point == pytest.approx(totals.tokens / 4)


def test_tokens_per_quality_point_is_none_without_quality():
    exp = sweep(config=ExperimentConfig(budget_per_task=60_000, judge=False,
                                        policy=CONFIG.policy))
    assert totals_for(exp.outcomes, "recursive").tokens_per_quality_point is None


# -- report structure ------------------------------------------------------


def test_report_has_every_section():
    report = build_report(sweep())
    for heading in ("# Recursive delegation vs. a flat agent", "## Headline",
                    "## Cost", "## Quality",
                    "## Does delegation pay off as tasks get harder?",
                    "## What the trees looked like", "## Per-task detail",
                    "## Reading this fairly"):
        assert heading in report, heading


def test_report_names_every_task():
    exp = sweep()
    report = build_report(exp)
    for outcome in exp.outcomes:
        assert f"`{outcome.task_id}`" in report


def test_report_of_an_empty_experiment_does_not_crash():
    exp = sweep(tasks=[])
    assert "No tasks were run" in build_report(exp)


def test_markdown_tables_are_well_formed():
    report = build_report(sweep())
    for line in report.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            assert line.endswith("|"), line
    # A table header must be followed by its separator row.
    lines = report.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.startswith("| Measure") or line.startswith("| Task"):
            assert lines[i + 1].startswith("|---")


def test_prose_after_a_table_is_separated_by_a_blank_line():
    """Otherwise the paragraph is swallowed into the table when rendered."""
    lines = build_report(sweep()).splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.startswith("|") and not lines[i + 1].startswith("|"):
            assert lines[i + 1].strip() == "", f"line {i + 1}: {lines[i + 1]!r}"


# -- honesty about offline runs --------------------------------------------


def test_offline_report_warns_prominently_and_early():
    report = build_report(sweep())
    assert OFFLINE_WARNING in report
    # Before any number a skimmer might quote.
    assert report.index(OFFLINE_WARNING) < report.index("## Cost")
    assert "simulated" in report.lower()


def test_offline_report_refuses_to_declare_a_quality_winner():
    report = build_report(sweep())
    headline = report.split("## Headline")[1].split("## Cost")[0]
    assert "cannot be answered by this run" in headline


def test_offline_report_suppresses_meaningless_wall_clock():
    report = build_report(sweep())
    cost = report.split("## Cost")[1].split("## Quality")[0]
    assert "Wall clock (s) | n/a | n/a | n/a" in cost
    assert "measures Python, not the architecture" in cost


def test_offline_report_marks_the_quality_and_pairwise_tables():
    report = build_report(sweep())
    assert "*(Simulated — see the warning at the top.)*" in report
    assert "The pairwise column is simulated" in report


def test_live_report_omits_the_offline_warning():
    exp = sweep(offline=False)
    report = build_report(exp)
    assert OFFLINE_WARNING not in report
    assert "Wall clock (s) | n/a" not in report


def test_live_report_states_a_verdict():
    from dataclasses import replace

    exp = sweep(tasks=TASKS[:2], offline=False)
    outcomes = tuple(
        replace(o, pairwise=pairwise("recursive", "recursive"),
                recursive_rubric=rubric("recursive", 4),
                flat_rubric=rubric("flat", 3))
        for o in exp.outcomes
    )
    report = build_report(replace(exp, outcomes=outcomes))

    assert "won 2 of 2 judged comparisons" in report
    assert "+1.00 higher on the rubric" in report
    assert "tokens for the recursive system" in report


def test_live_report_calls_out_a_level_result():
    from dataclasses import replace

    exp = sweep(tasks=TASKS[:2], offline=False)
    outcomes = tuple(
        replace(o, pairwise=pairwise("tie", "tie"),
                recursive_rubric=rubric("recursive", 3),
                flat_rubric=rubric("flat", 3))
        for o in exp.outcomes
    )
    report = build_report(replace(exp, outcomes=outcomes))
    assert "effectively level" in report
    assert "hard to justify" in report


# -- caveats ---------------------------------------------------------------


def test_caveats_explain_the_fairness_choices():
    caveats = build_report(sweep()).split("## Reading this fairly")[1]
    assert "60,000-token" in caveats
    assert "separate budget" in caveats
    assert "both orderings" in caveats
    assert "not a handicap" in caveats


def test_caveats_mention_sequential_children_only_when_sequential():
    assert "sequentially" in build_report(sweep())

    config = ExperimentConfig(budget_per_task=60_000, parallel_children=True,
                              policy=CONFIG.policy)
    parallel = run_experiment(ScriptedClient, tasks=TASKS[:2], config=config,
                              run_id="r2")
    assert "sequentially" not in build_report(parallel)


# -- the complexity table --------------------------------------------------


def test_complexity_table_has_a_row_per_band():
    report = build_report(sweep(tasks=TASKS))
    section = report.split("## Does delegation pay off")[1].split("##")[0]
    rows = [line for line in section.splitlines()
            if line.startswith("| ") and not line.startswith("|---")]
    assert len(rows) == 6  # header plus five complexity bands


def test_stop_reason_table_explains_forced_stops():
    report = build_report(sweep(tasks=TASKS))
    assert "Why each agent stopped recursing" in report
    assert "model_choice" in report
    assert "the limits, not the model, shaped these trees" in report
