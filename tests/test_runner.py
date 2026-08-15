import json

import pytest

from delegator.budget import AllocationPolicy
from delegator.clients import ScriptedClient
from delegator.runner import (
    Experiment,
    ExperimentConfig,
    TaskOutcome,
    load_experiment,
    run_experiment,
)
from delegator.tasks import TASKS, get_task

CONFIG = ExperimentConfig(
    budget_per_task=60_000,
    max_depth=3,
    policy=AllocationPolicy(min_child_allowance=4_000, solve_floor=1_500),
)


def sweep(tasks=TASKS[:2], config=CONFIG, **kw):
    return run_experiment(ScriptedClient, tasks=tasks, config=config,
                          run_id="r1", **kw)


# -- shape -----------------------------------------------------------------


def test_experiment_covers_every_task():
    exp = sweep(tasks=TASKS[:4])
    assert len(exp.outcomes) == 4
    assert [o.task_id for o in exp.outcomes] == [t.id for t in TASKS[:4]]
    assert exp.systems == ("recursive", "flat")


def test_experiment_detects_offline_mode_from_the_client():
    exp = sweep()
    assert exp.offline is True
    assert exp.model == "scripted"


def test_offline_mode_can_be_overridden():
    assert sweep(offline=False).offline is False


def test_both_systems_run_on_every_task():
    for outcome in sweep(tasks=TASKS[:3]).outcomes:
        assert outcome.recursive.system == "recursive"
        assert outcome.flat.system == "flat"
        assert outcome.recursive.task_id == outcome.flat.task_id == outcome.task_id


def test_full_ten_task_sweep_completes():
    exp = sweep(tasks=TASKS)
    assert len(exp.outcomes) == 10
    assert {o.complexity for o in exp.outcomes} == {1, 2, 3, 4, 5}


# -- fairness --------------------------------------------------------------


def test_both_systems_get_the_same_budget():
    for outcome in sweep(tasks=TASKS[:3]).outcomes:
        assert outcome.recursive.budget_total == outcome.flat.budget_total
        assert outcome.recursive.budget_total == CONFIG.budget_per_task


def test_each_run_gets_a_fresh_ledger():
    """Task 2 must not inherit task 1's spend."""
    exp = sweep(tasks=TASKS[:3])
    for outcome in exp.outcomes:
        assert outcome.recursive.budget_spent < outcome.recursive.budget_total
        assert outcome.flat.budget_spent < outcome.flat.budget_total


def test_judge_cost_is_kept_out_of_the_systems_budgets():
    exp = sweep(tasks=TASKS[:3])
    assert exp.judge_tokens > 0
    for outcome in exp.outcomes:
        run_total = outcome.recursive.budget_spent + outcome.flat.budget_spent
        assert run_total < exp.config.budget_per_task * 2
        # No node in either tree was billed for judging.
        purposes = {n.node_id for n in outcome.recursive.nodes}
        assert not any(p.startswith("judge") for p in purposes)


def test_offline_runs_use_the_labelled_prompt():
    exp = sweep(tasks=[get_task("monolith_migration")])
    assert exp.outcomes[0].recursive.nodes[0].task.startswith("[c5]")


def test_live_runs_use_the_bare_prompt():
    exp = sweep(tasks=[get_task("monolith_migration")], offline=False)
    assert not exp.outcomes[0].recursive.nodes[0].task.startswith("[c5]")


# -- measurement -----------------------------------------------------------


def test_compound_tasks_build_trees_and_simple_ones_do_not():
    exp = sweep(tasks=TASKS)
    by_id = {o.task_id: o for o in exp.outcomes}

    assert by_id["arithmetic"].recursive.node_count == 1
    assert by_id["monolith_migration"].recursive.node_count > 1
    # The flat system is a single node no matter what.
    assert all(o.flat.node_count == 1 for o in exp.outcomes)


def test_recursive_costs_more_on_compound_tasks():
    exp = sweep(tasks=[get_task("monolith_migration")])
    outcome = exp.outcomes[0]
    assert outcome.recursive.budget_spent > outcome.flat.budget_spent
    assert outcome.cost_ratio > 1


def test_cost_ratio_handles_a_flat_run_that_spent_nothing():
    exp = sweep(tasks=TASKS[:1])
    outcome = exp.outcomes[0]
    zeroed = TaskOutcome(
        task_id=outcome.task_id, complexity=outcome.complexity,
        recursive=outcome.recursive,
        flat=type(outcome.flat).from_dict({**outcome.flat.to_dict(),
                                           "budget_spent": 0}),
        recursive_checks={}, flat_checks={},
    )
    assert zeroed.cost_ratio == float("inf")


def test_checks_are_evaluated_for_both_systems():
    exp = sweep(tasks=[get_task("arithmetic")])
    outcome = exp.outcomes[0]
    assert set(outcome.recursive_checks) == set(outcome.flat_checks)
    assert 0.0 <= outcome.check_score("recursive") <= 1.0
    assert 0.0 <= outcome.check_score("flat") <= 1.0


def test_check_score_of_a_task_with_no_checks_is_zero():
    exp = sweep(tasks=TASKS[:1])
    outcome = TaskOutcome(
        task_id="x", complexity=1, recursive=exp.outcomes[0].recursive,
        flat=exp.outcomes[0].flat, recursive_checks={}, flat_checks={},
    )
    assert outcome.check_score("recursive") == 0.0


def test_judging_produces_a_verdict_and_two_rubric_scores_per_task():
    for outcome in sweep(tasks=TASKS[:3]).outcomes:
        assert outcome.pairwise is not None
        assert len(outcome.pairwise.verdicts) == 2
        assert outcome.recursive_rubric is not None
        assert outcome.flat_rubric is not None
        assert outcome.rubric("recursive") is outcome.recursive_rubric


def test_judging_can_be_switched_off():
    exp = sweep(config=ExperimentConfig(budget_per_task=60_000, judge=False,
                                        policy=CONFIG.policy))
    assert exp.judge_tokens == 0
    assert all(o.pairwise is None for o in exp.outcomes)


# -- persistence -----------------------------------------------------------


def test_results_are_written_per_task_as_the_sweep_runs(tmp_path):
    sweep(tasks=TASKS[:2], results_dir=tmp_path)
    run_dir = tmp_path / "r1"

    for task in TASKS[:2]:
        assert (run_dir / f"{task.id}.json").exists()
        assert (run_dir / f"{task.id}.answers.md").exists()
        assert (run_dir / f"{task.id}.recursive.html").exists()
        assert (run_dir / f"{task.id}.flat.html").exists()
        assert (run_dir / f"{task.id}.recursive.jsonl").exists()
        assert (run_dir / f"{task.id}.flat.jsonl").exists()
    assert (run_dir / "experiment.json").exists()


def test_experiment_json_round_trips(tmp_path):
    exp = sweep(tasks=TASKS[:2], results_dir=tmp_path)
    data = load_experiment(tmp_path / "r1" / "experiment.json")

    assert data["run_id"] == exp.run_id
    assert data["offline"] is True
    assert len(data["outcomes"]) == 2
    assert data["config"]["budget_per_task"] == 60_000
    assert data["outcomes"][0]["pairwise"]["outcome"] in ("recursive", "flat", "tie")


def test_html_writing_can_be_switched_off(tmp_path):
    config = ExperimentConfig(budget_per_task=60_000, write_html=False,
                              policy=CONFIG.policy)
    sweep(tasks=TASKS[:1], config=config, results_dir=tmp_path)
    assert not list((tmp_path / "r1").glob("*.html"))
    assert (tmp_path / "r1" / "arithmetic.json").exists()


def test_journal_tape_is_replayable(tmp_path):
    from delegator.journal import read_events

    sweep(tasks=TASKS[:1], results_dir=tmp_path)
    events = list(read_events(tmp_path / "r1" / "arithmetic.recursive.jsonl"))
    assert events[0]["event"] == "run_started"
    assert events[-1]["event"] == "run_completed"


def test_progress_callback_reports_each_task():
    lines = []
    sweep(tasks=TASKS[:2], progress=lines.append)
    joined = "\n".join(lines)
    assert "arithmetic" in joined and "definition" in joined
    assert "recursive:" in joined and "flat:" in joined
    assert "judge:" in joined


def test_outcome_serialises_completely():
    data = sweep(tasks=TASKS[:1]).outcomes[0].to_dict()
    for key in ("task_id", "complexity", "recursive", "flat", "check_score",
                "cost_ratio", "pairwise", "recursive_rubric", "flat_rubric"):
        assert key in data
    assert json.dumps(data, default=str)


def test_experiment_is_reproducible_offline():
    first = sweep(tasks=TASKS[:3])
    second = sweep(tasks=TASKS[:3])

    for a, b in zip(first.outcomes, second.outcomes):
        assert a.recursive.answer == b.recursive.answer
        assert a.recursive.budget_spent == b.recursive.budget_spent
        assert a.flat.budget_spent == b.flat.budget_spent
        assert a.pairwise.outcome == b.pairwise.outcome
