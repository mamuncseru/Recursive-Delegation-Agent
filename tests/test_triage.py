import pytest

from delegator.budget import AllocationPolicy, BudgetLedger
from delegator.clients import BudgetedCaller, ScriptedClient
from delegator.triage import (
    MIN_SUBTASKS,
    TRIAGE_SCHEMA,
    build_triage_prompt,
    triage,
)


def make(total=100_000, min_child=200, solve_floor=100, overrides=None,
         max_output_tokens=4_000):
    policy = AllocationPolicy(
        aggregation_reserve=0.15,
        min_child_allowance=min_child,
        solve_floor=solve_floor,
    )
    ledger = BudgetLedger(total=total, policy=policy)
    allowance = ledger.root_allowance("n0")
    client = ScriptedClient(overrides=overrides or {})
    caller = BudgetedCaller(client, allowance, "n0",
                            max_output_tokens=max_output_tokens)
    return caller, allowance


def decomposing(n=3, complexity=4):
    return {
        "complexity": complexity,
        "strategy": "decompose",
        "reasoning": "splits into independent parts",
        "subtasks": [
            {"prompt": f"part {i}", "context": f"piece {i} of {n}"}
            for i in range(n)
        ],
    }


# -- schema ---------------------------------------------------------------


def test_schema_is_strict_and_complete():
    assert TRIAGE_SCHEMA["additionalProperties"] is False
    assert set(TRIAGE_SCHEMA["required"]) == {
        "complexity", "strategy", "reasoning", "subtasks"}
    item = TRIAGE_SCHEMA["properties"]["subtasks"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == {"prompt", "context"}


def test_schema_uses_enums_not_numeric_bounds():
    """Structured outputs reject minimum/maximum, so complexity is an enum."""
    complexity = TRIAGE_SCHEMA["properties"]["complexity"]
    assert complexity["enum"] == [1, 2, 3, 4, 5]
    assert "minimum" not in complexity and "maximum" not in complexity


# -- prompt ---------------------------------------------------------------


def test_prompt_states_depth_budget_and_task():
    _, allowance = make(total=50_000, min_child=6_000)
    prompt = build_triage_prompt("summarise the report", depth=1, max_depth=3,
                                 allowance=allowance)
    assert "summarise the report" in prompt
    assert "level 1 of a maximum 3" in prompt
    assert "50,000" in prompt
    assert "6,000" in prompt
    assert "2 level(s) below you" in prompt


def test_prompt_says_so_at_the_depth_limit():
    _, allowance = make()
    prompt = build_triage_prompt("t", depth=3, max_depth=3, allowance=allowance)
    assert "AT the depth limit" in prompt


def test_prompt_includes_parent_context_when_given():
    _, allowance = make()
    with_ctx = build_triage_prompt("t", 0, 3, allowance, context="part of a bigger job")
    without = build_triage_prompt("t", 0, 3, allowance)
    assert "part of a bigger job" in with_ctx
    assert "HOW THIS FITS" not in without


# -- the happy paths ------------------------------------------------------


def test_model_choosing_solve_is_recorded_as_such():
    caller, allowance = make()
    decision = triage(caller, "[c1] simple", 0, 3, allowance)

    assert decision.strategy == "solve"
    assert decision.stop_reason == "model_choice"
    assert not decision.was_forced
    assert decision.subtasks == ()


def test_model_choosing_decompose_returns_parsed_subtasks():
    caller, allowance = make(overrides={"triage": decomposing(3)})
    decision = triage(caller, "big task", 0, 3, allowance)

    assert decision.strategy == "decompose"
    assert decision.stop_reason == "model_choice"
    assert len(decision.subtasks) == 3
    assert decision.subtasks[0].prompt == "part 0"
    assert decision.subtasks[0].context == "piece 0 of 3"


# -- guards ---------------------------------------------------------------


def test_depth_cap_forces_solve():
    caller, allowance = make(overrides={"triage": decomposing(3)})
    decision = triage(caller, "big task", depth=3, max_depth=3, allowance=allowance)

    assert decision.strategy == "solve"
    assert decision.stop_reason == "depth_capped"
    assert decision.was_forced
    assert "depth limit 3" in decision.reasoning
    # The model's own reasoning survives alongside the override.
    assert "independent parts" in decision.reasoning


def test_unaffordable_children_force_solve():
    caller, allowance = make(total=10_000, min_child=4_000,
                             overrides={"triage": decomposing(4)})
    decision = triage(caller, "big task", 0, 3, allowance)

    assert decision.strategy == "solve"
    assert decision.stop_reason == "budget_floor"
    assert "cannot fund 4 sub-agents" in decision.reasoning


def test_affordable_children_still_decompose():
    caller, allowance = make(total=100_000, min_child=4_000,
                             overrides={"triage": decomposing(4)})
    assert triage(caller, "big task", 0, 3, allowance).strategy == "decompose"


def test_depth_cap_is_checked_before_funding():
    """At the depth limit the reason is the depth, even if funding also fails."""
    caller, allowance = make(total=10_000, min_child=4_000,
                             overrides={"triage": decomposing(4)})
    decision = triage(caller, "big task", depth=3, max_depth=3, allowance=allowance)
    assert decision.stop_reason == "depth_capped"


def test_a_single_subtask_is_not_worth_delegating():
    caller, allowance = make(overrides={"triage": decomposing(1)})
    decision = triage(caller, "task", 0, 3, allowance)

    assert decision.strategy == "solve"
    assert decision.stop_reason == "model_choice"
    assert "1 usable subtask" in decision.reasoning
    assert MIN_SUBTASKS == 2


def test_decompose_with_no_usable_subtasks_is_an_error_fallback():
    caller, allowance = make(overrides={"triage": decomposing(0)})
    decision = triage(caller, "task", 0, 3, allowance)

    assert decision.strategy == "solve"
    assert decision.stop_reason == "error"


def test_blank_and_malformed_subtasks_are_dropped():
    payload = decomposing(2)
    payload["subtasks"] = [
        {"prompt": "  ", "context": "blank"},
        "not a dict",
        {"prompt": "real one", "context": "keep"},
        {"context": "no prompt key"},
    ]
    caller, allowance = make(overrides={"triage": payload})
    decision = triage(caller, "task", 0, 3, allowance)

    # Only one usable subtask survived, so delegating is not worth it.
    assert decision.strategy == "solve"
    assert "1 usable subtask" in decision.reasoning


def test_exhausted_budget_skips_the_triage_call_entirely():
    caller, allowance = make(total=1_000, solve_floor=500)
    allowance.charge(800)

    decision = triage(caller, "task", 0, 3, allowance)

    assert decision.stop_reason == "budget_exhausted"
    assert decision.was_forced
    assert caller.client.calls == [], "should not pay for a call it cannot afford"


def test_unaffordable_triage_call_falls_back_to_solve():
    caller, allowance = make(total=2_000, solve_floor=1, max_output_tokens=4_000)
    allowance.charge(1_999)

    decision = triage(caller, "a task with a long prompt " * 20, 0, 3, allowance)
    assert decision.stop_reason == "budget_exhausted"
    assert "could not afford triage" in decision.reasoning


# -- malformed model output ------------------------------------------------


def test_unparseable_triage_falls_back_to_solving():
    caller, allowance = make(overrides={"triage": lambda p: "not a dict at all"})
    decision = triage(caller, "task", 0, 3, allowance)

    assert decision.strategy == "solve"
    assert decision.stop_reason == "error"
    assert "not valid JSON" in decision.reasoning


def test_out_of_range_complexity_is_clamped():
    payload = decomposing(2, complexity=99)
    caller, allowance = make(overrides={"triage": payload})
    assert triage(caller, "task", 0, 3, allowance).complexity == 5

    payload = decomposing(2, complexity=-4)
    caller, allowance = make(overrides={"triage": payload})
    assert triage(caller, "task", 0, 3, allowance).complexity == 1


def test_non_numeric_complexity_defaults_to_the_middle():
    payload = decomposing(2)
    payload["complexity"] = "very hard"
    caller, allowance = make(overrides={"triage": payload})
    assert triage(caller, "task", 0, 3, allowance).complexity == 3


def test_missing_reasoning_is_reported_not_blank():
    payload = {"complexity": 2, "strategy": "solve", "reasoning": "  ", "subtasks": []}
    caller, allowance = make(overrides={"triage": payload})
    assert triage(caller, "task", 0, 3, allowance).reasoning == "(no reasoning given)"


def test_unknown_strategy_is_treated_as_solve():
    payload = decomposing(3)
    payload["strategy"] = "delegate_everything"
    caller, allowance = make(overrides={"triage": payload})

    decision = triage(caller, "task", 0, 3, allowance)
    assert decision.strategy == "solve"
    assert decision.stop_reason == "model_choice"


def test_triage_charges_the_allowance():
    caller, allowance = make()
    triage(caller, "[c1] simple", 0, 3, allowance)
    assert allowance.spent_self > 0


@pytest.mark.parametrize("depth,max_depth,expected", [
    (0, 0, "depth_capped"),
    (0, 1, "model_choice"),
    (2, 2, "depth_capped"),
    (1, 2, "model_choice"),
])
def test_depth_cap_boundaries(depth, max_depth, expected):
    caller, allowance = make(overrides={"triage": decomposing(2)})
    decision = triage(caller, "task", depth, max_depth, allowance)
    assert decision.stop_reason == expected
