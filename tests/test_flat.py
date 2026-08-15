import pytest

from delegator.agent import AgentConfig, RecursiveDelegatingAgent
from delegator.budget import AllocationPolicy, BudgetLedger
from delegator.clients import ScriptedClient
from delegator.flat import FLAT_SYSTEM, FlatAgent
from delegator.journal import Journal
from delegator.tree import DelegationTree, category_of, render_ascii, render_html

POLICY = AllocationPolicy(
    aggregation_reserve=0.15, min_child_allowance=500, solve_floor=200,
)


def run_flat(task="[c4] a compound task", *, budget=200_000, client=None,
             journal=None, **kw):
    return FlatAgent(client or ScriptedClient(), **kw).run(
        task, task_id="t1", budget=budget, run_id="r1", policy=POLICY,
        journal=journal,
    )


# -- shape -----------------------------------------------------------------


def test_flat_run_is_always_one_node():
    result = run_flat()

    assert result.system == "flat"
    assert result.node_count == 1
    assert result.max_depth_reached == 0
    node = result.nodes[0]
    assert node.node_id == result.root_node_id
    assert node.parent_id is None
    assert node.children == ()


def test_flat_never_decomposes_however_complex_the_task():
    for marker in ("[c1]", "[c3]", "[c5]"):
        result = run_flat(f"{marker} a task")
        assert result.node_count == 1
        assert result.nodes[0].strategy == "solve"


def test_flat_node_says_no_decision_was_offered():
    node = run_flat().nodes[0]
    assert node.stop_reason == "single_agent"
    assert node.complexity == 0
    assert "no decomposition" in node.reasoning


def test_flat_makes_exactly_one_model_call():
    client = ScriptedClient()
    run_flat(client=client)
    assert [c["purpose"] for c in client.calls] == ["solve"]


def test_flat_never_triages():
    client = ScriptedClient()
    run_flat("[c5] very compound", client=client)
    assert not any(c["purpose"] == "triage" for c in client.calls)


def test_flat_system_prompt_is_not_the_delegation_one():
    assert "delegation tree" not in FLAT_SYSTEM
    assert "on your own" in FLAT_SYSTEM


# -- accounting ------------------------------------------------------------


def test_flat_accounting_is_consistent():
    result = run_flat()
    node = result.nodes[0]

    assert result.usage == node.usage
    assert result.cost_usd == node.cost_usd
    assert result.budget_spent == node.usage.billable_tokens
    assert result.budget_total == 200_000
    assert result.latency_s >= 0


def test_flat_leaves_most_of_a_large_budget_unspent():
    """Documented behaviour: one call cannot consume a tree-sized budget."""
    result = run_flat(budget=200_000)
    assert result.budget_utilisation < 0.1


def test_flat_shares_a_ledger_when_given_one():
    ledger = BudgetLedger(total=50_000, policy=POLICY)
    result = FlatAgent(ScriptedClient()).run("[c3] task", ledger=ledger)
    assert ledger.spent == result.budget_spent
    assert result.budget_total == 50_000


def test_flat_respects_its_output_cap():
    client = ScriptedClient()
    run_flat(client=client, max_output_tokens=123)
    assert client.calls[0]["max_tokens"] == 123


def test_flat_and_recursive_share_the_same_per_call_cap_by_default():
    """The fairness crux — see the module docstring in flat.py."""
    assert FlatAgent(ScriptedClient()).max_output_tokens == \
        AgentConfig().max_output_tokens


# -- degradation -----------------------------------------------------------


class Broken(ScriptedClient):
    def complete(self, *, system, prompt, max_tokens, purpose):
        raise RuntimeError("model exploded")


def test_flat_records_a_client_failure_instead_of_raising():
    result = run_flat(client=Broken())

    assert result.status == "failed"
    assert "model exploded" in result.error
    assert result.answer == ""


def test_flat_reports_an_empty_answer_as_failed():
    result = run_flat(client=ScriptedClient(overrides={"solve": "   "}))
    assert result.status == "failed"
    assert result.error == "model returned an empty answer"


def test_flat_reports_truncation_as_partial():
    result = run_flat(max_output_tokens=2)
    assert result.status == "partial"
    assert result.answer


def test_flat_survives_a_budget_too_small_to_answer():
    result = run_flat(budget=50)
    assert result.status == "partial"
    assert "cannot afford" in result.error
    assert result.node_count == 1


# -- interoperability ------------------------------------------------------


def test_flat_result_renders_through_the_same_tree_tools():
    result = run_flat()
    tree = DelegationTree.from_result(result)

    assert tree.stats().node_count == 1
    assert tree.stats().leaf_count == 1
    assert "single_agent" in render_ascii(tree)

    page = render_html(result)
    assert page.startswith("<!doctype html>")
    assert page.count('class="link"') == 0


def test_flat_node_is_categorised_as_an_answer_not_a_forced_one():
    assert category_of(run_flat().nodes[0]) == "answered"


def test_flat_journals_the_same_event_vocabulary():
    journal = Journal("r1")
    run_flat(journal=journal)

    events = [e["event"] for e in journal.events]
    assert events[0] == "run_started"
    assert events[-1] == "run_completed"
    assert "node_started" in events and "node_completed" in events
    assert "model_call" in events
    # No delegation happened, so no reservations were ever made.
    assert "subtask_spawned" not in events
    assert "budget_reserved" not in events
    assert journal.of_type("run_started")[0]["system"] == "flat"
    assert journal.of_type("run_started")[0]["max_depth"] == 0


def test_flat_result_serialises_like_a_recursive_one():
    from delegator.models import RunResult

    result = run_flat()
    assert RunResult.from_dict(result.to_dict()) == result


# -- the comparison the experiment rests on --------------------------------


def test_recursive_spends_more_than_flat_on_the_same_task():
    task = "[c4] a compound task"
    flat = run_flat(task)
    recursive = RecursiveDelegatingAgent(
        ScriptedClient(), AgentConfig(max_depth=3)
    ).run(task, task_id="t1", budget=200_000, run_id="r1", policy=POLICY)

    assert recursive.node_count > flat.node_count
    assert recursive.budget_spent > flat.budget_spent
    # Same task, same budget, same client — only the architecture differs.
    assert recursive.budget_total == flat.budget_total
    assert recursive.task_id == flat.task_id


def test_both_systems_answer_a_trivial_task_at_similar_cost():
    task = "[c1] what is 2+2?"
    flat = run_flat(task)
    recursive = RecursiveDelegatingAgent(
        ScriptedClient(), AgentConfig(max_depth=3)
    ).run(task, task_id="t1", budget=200_000, run_id="r1", policy=POLICY)

    assert recursive.node_count == flat.node_count == 1
    # The recursive system still pays for the triage call it did not need.
    assert recursive.budget_spent > flat.budget_spent
    overhead = recursive.budget_spent / flat.budget_spent
    assert 1 < overhead < 4
