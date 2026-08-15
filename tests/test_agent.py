import pytest

from delegator.agent import AgentConfig, RecursiveDelegatingAgent
from delegator.budget import AllocationPolicy, BudgetLedger
from delegator.clients import ScriptedClient
from delegator.journal import Journal
from delegator.models import Usage

POLICY = AllocationPolicy(
    aggregation_reserve=0.15, min_child_allowance=500, solve_floor=200,
)


def run(task, *, budget=200_000, max_depth=3, client=None, policy=POLICY,
        journal=None, **config_kw):
    agent = RecursiveDelegatingAgent(
        client or ScriptedClient(), AgentConfig(max_depth=max_depth, **config_kw)
    )
    return agent.run(task, task_id="t1", budget=budget, run_id="r1",
                     policy=policy, journal=journal)


def by_id(result):
    return {n.node_id: n for n in result.nodes}


# -- shape -----------------------------------------------------------------


def test_simple_task_produces_a_single_node():
    result = run("[c1] what is 2+2?")

    assert result.node_count == 1
    assert result.max_depth_reached == 0
    root = result.nodes[0]
    assert root.node_id == result.root_node_id == "n0"
    assert root.parent_id is None
    assert root.strategy == "solve"
    assert root.children == ()
    assert result.answer == root.answer
    assert result.status == "ok"


def test_complex_task_builds_a_tree():
    result = run("[c4] a big compound task")

    root = by_id(result)[result.root_node_id]
    assert root.strategy == "decompose"
    assert len(root.children) == 3
    assert result.node_count > 1
    assert result.max_depth_reached >= 1

    # Every child points back at the root, and the root lists them in order.
    children = [by_id(result)[c] for c in root.children]
    assert all(c.parent_id == root.node_id and c.depth == 1 for c in children)


def test_recursion_goes_more_than_one_level_deep():
    result = run("[c5] a very big task", max_depth=4)

    depths = {n.depth for n in result.nodes}
    assert depths == {0, 1, 2, 3}
    # c5 -> c4 -> c3 -> c2(solve): the leaves are the only solvers.
    leaves = [n for n in result.nodes if not n.children]
    assert all(n.strategy == "solve" for n in leaves)


def test_node_ids_are_assigned_before_children_run():
    result = run("[c4] task")
    ids = [n.node_id for n in result.nodes]
    assert ids[0] == "n0"
    assert len(set(ids)) == len(ids)


def test_every_child_id_resolves_to_a_recorded_node():
    result = run("[c5] task", max_depth=4)
    known = by_id(result)
    for node in result.nodes:
        for child_id in node.children:
            assert child_id in known
            assert known[child_id].parent_id == node.node_id


# -- answers ---------------------------------------------------------------


def test_root_answer_is_an_aggregation_not_a_leaf_answer():
    result = run("[c4] task")
    root = by_id(result)[result.root_node_id]
    assert root.answer.startswith("Combined answer")
    assert result.answer == root.answer


def test_leaves_answer_their_own_brief():
    result = run("[c3] task")
    leaves = [n for n in result.nodes if not n.children]
    assert leaves
    for leaf in leaves:
        assert leaf.answer.startswith("Answer [")
        assert leaf.status == "ok"


def test_subtask_context_reaches_the_child():
    client = ScriptedClient()
    run("[c3] task", client=client)
    solve_prompts = [c["prompt"] for c in client.calls if c["purpose"] == "solve"]
    assert any("HOW THIS FITS INTO THE LARGER TASK" in p for p in solve_prompts)


# -- accounting ------------------------------------------------------------


def test_node_usage_is_own_spend_and_sums_to_the_ledger():
    ledger = BudgetLedger(total=200_000, policy=POLICY)
    agent = RecursiveDelegatingAgent(ScriptedClient(), AgentConfig(max_depth=3))
    result = agent.run("[c4] task", ledger=ledger)

    own_total = sum(n.usage.billable_tokens for n in result.nodes)
    assert own_total == ledger.spent == result.budget_spent
    assert result.usage.billable_tokens == own_total


def test_run_result_totals_are_consistent():
    result = run("[c4] task")
    assert result.cost_usd == pytest.approx(sum(n.cost_usd for n in result.nodes))
    assert result.budget_total == 200_000
    assert 0 < result.budget_spent < result.budget_total
    assert 0 < result.budget_utilisation < 1
    assert result.latency_s >= 0


def test_scripted_run_costs_nothing_in_dollars():
    assert run("[c4] task").cost_usd == 0.0


def test_parent_records_the_slice_it_was_given():
    result = run("[c4] task")
    root = by_id(result)[result.root_node_id]
    assert root.budget_reserved == 200_000
    for child_id in root.children:
        child = by_id(result)[child_id]
        assert 0 < child.budget_reserved < root.budget_reserved


def test_children_reservations_do_not_exceed_the_parent_slice():
    result = run("[c5] task", max_depth=4)
    nodes = by_id(result)
    for node in result.nodes:
        if node.children:
            reserved = sum(nodes[c].budget_reserved for c in node.children)
            assert reserved <= node.budget_reserved


# -- guards in the tree ----------------------------------------------------


def test_depth_cap_forces_leaves_to_solve():
    result = run("[c5] task", max_depth=1)

    assert result.max_depth_reached == 1
    capped = [n for n in result.nodes if n.stop_reason == "depth_capped"]
    assert capped, "expected the depth cap to fire"
    assert all(n.strategy == "solve" and n.depth == 1 for n in capped)


def test_a_tight_budget_forces_solving_instead_of_delegating():
    result = run("[c5] task", budget=3_000, max_depth=4)

    reasons = {n.stop_reason for n in result.nodes}
    assert reasons & {"budget_floor", "budget_exhausted"}
    assert result.budget_spent <= result.budget_total


def test_a_budget_too_small_for_anything_still_returns_a_result():
    result = run("[c5] task", budget=300, max_depth=3)

    assert result.node_count == 1
    assert result.status in ("partial", "failed")
    root = result.nodes[0]
    # It stopped recursing because it could not fund children, then could not
    # afford to answer either — both facts are recorded, in the right fields.
    assert root.stop_reason in ("budget_floor", "budget_exhausted", "error")
    assert "cannot afford a solve call" in root.error


def test_stop_reasons_distinguish_chosen_from_forced():
    result = run("[c4] task", max_depth=1)
    chosen = [n for n in result.nodes if n.stop_reason == "model_choice"]
    forced = [n for n in result.nodes if n.stop_reason == "depth_capped"]
    assert chosen and forced
    assert all(n.strategy == "decompose" for n in chosen if n.children)


# -- degradation -----------------------------------------------------------


class BrokenOnSolve(ScriptedClient):
    """Raises on every solve call, but triages normally."""

    def complete(self, *, system, prompt, max_tokens, purpose):
        if purpose == "solve":
            raise RuntimeError("model exploded")
        return super().complete(system=system, prompt=prompt,
                                max_tokens=max_tokens, purpose=purpose)


def test_one_failing_leaf_does_not_kill_the_tree():
    result = run("[c3] task", client=BrokenOnSolve())

    assert result.node_count > 1

    # The leaves carry the client's error verbatim.
    leaves = [n for n in result.nodes if not n.children]
    assert leaves
    assert all(n.status == "failed" and "model exploded" in n.error for n in leaves)

    # The root reports its own problem — that it had nothing to aggregate —
    # rather than parroting a child's error.
    root = by_id(result)[result.root_node_id]
    assert root.status == "failed"
    assert root.error == "every sub-agent returned an empty answer"
    assert result.status == "failed"


def test_a_failing_root_solve_is_recorded_not_raised():
    result = run("[c1] simple", client=BrokenOnSolve())
    assert result.status == "failed"
    assert "model exploded" in result.nodes[0].error


def test_empty_leaf_answers_make_the_parent_fail_rather_than_lie():
    client = ScriptedClient(overrides={"solve": ""})
    result = run("[c3] task", client=client)

    root = by_id(result)[result.root_node_id]
    assert root.status == "failed"
    assert root.error == "every sub-agent returned an empty answer"
    assert root.answer == ""


class BrokenOnAggregate(ScriptedClient):
    def complete(self, *, system, prompt, max_tokens, purpose):
        if purpose == "aggregate":
            raise RuntimeError("aggregation exploded")
        return super().complete(system=system, prompt=prompt,
                                max_tokens=max_tokens, purpose=purpose)


def test_failed_aggregation_stitches_the_pieces_instead_of_losing_them():
    result = run("[c3] task", client=BrokenOnAggregate())

    root = by_id(result)[result.root_node_id]
    assert root.status == "partial"
    assert "aggregation failed" in root.error
    # Every child's answer survived into the root.
    children = [by_id(result)[c] for c in root.children]
    for child in children:
        assert child.answer in root.answer


class BrokenOnOnePiece(ScriptedClient):
    """Fails exactly one leaf, so the parent keeps a usable partial answer."""

    def complete(self, *, system, prompt, max_tokens, purpose):
        if purpose == "solve" and "Part 2 of" in prompt:
            raise RuntimeError("upstream source unreachable")
        return super().complete(system=system, prompt=prompt,
                                max_tokens=max_tokens, purpose=purpose)


def test_one_failed_child_makes_the_parent_partial_not_failed():
    result = run("[c3] task", client=BrokenOnOnePiece(), max_depth=1)
    root = by_id(result)[result.root_node_id]

    failed_kids = [by_id(result)[c] for c in root.children
                   if by_id(result)[c].status == "failed"]
    ok_kids = [by_id(result)[c] for c in root.children
               if by_id(result)[c].status == "ok"]
    assert failed_kids and ok_kids, "test needs a mix of failed and ok children"

    # The root still answered, using the pieces that came back.
    assert root.status == "partial"
    assert root.answer
    assert result.status == "partial"


def test_a_node_only_fails_when_it_produces_nothing_itself():
    all_broken = run("[c3] task", client=BrokenOnSolve())
    one_broken = run("[c3] task", client=BrokenOnOnePiece(), max_depth=1)

    assert by_id(all_broken)[all_broken.root_node_id].status == "failed"
    assert by_id(one_broken)[one_broken.root_node_id].status == "partial"


def test_status_propagates_upward():
    result = run("[c4] task", client=BrokenOnSolve())
    root = by_id(result)[result.root_node_id]
    assert root.status in ("partial", "failed")
    assert result.status == root.status


# -- parallelism -----------------------------------------------------------


def test_parallel_children_produce_the_same_tree_as_sequential():
    sequential = run("[c4] task", parallel_children=False)
    parallel = run("[c4] task", parallel_children=True)

    assert sequential.answer == parallel.answer
    assert sequential.node_count == parallel.node_count
    assert [n.node_id for n in sequential.nodes] == [n.node_id for n in parallel.nodes]
    assert sequential.budget_spent == parallel.budget_spent


def test_parallel_children_stay_within_the_budget():
    result = run("[c5] task", max_depth=4, parallel_children=True, max_workers=4)
    assert result.budget_spent <= result.budget_total


# -- journal ---------------------------------------------------------------


def test_the_journal_records_the_whole_run():
    journal = Journal("r1")
    result = run("[c4] task", journal=journal)

    events = [e["event"] for e in journal.events]
    assert events[0] == "run_started"
    assert events[-1] == "run_completed"
    for expected in ("node_started", "node_decided", "subtask_spawned",
                     "model_call", "budget_reserved", "budget_released",
                     "node_completed"):
        assert expected in events, expected

    assert len(journal.of_type("node_started")) == result.node_count
    assert len(journal.of_type("node_completed")) == result.node_count


def test_reserved_and_released_events_are_balanced():
    journal = Journal("r1")
    run("[c5] task", max_depth=4, journal=journal)
    assert len(journal.of_type("budget_reserved")) == \
        len(journal.of_type("budget_released"))


def test_run_is_reproducible():
    first = run("[c4] a repeatable task")
    second = run("[c4] a repeatable task")

    assert first.answer == second.answer
    assert first.budget_spent == second.budget_spent
    assert [n.node_id for n in first.nodes] == [n.node_id for n in second.nodes]
    assert [n.stop_reason for n in first.nodes] == [n.stop_reason for n in second.nodes]


def test_usage_is_never_negative_or_missing():
    result = run("[c4] task")
    for node in result.nodes:
        assert node.usage.billable_tokens > 0
        assert isinstance(node.usage, Usage)
        assert node.latency_s >= 0
