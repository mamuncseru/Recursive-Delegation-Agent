import pytest

from delegator.clients import ScriptedClient
from delegator.judge import (
    PAIRWISE_SCHEMA,
    PAIRWISE_SYSTEM,
    RUBRIC_SCHEMA,
    Judge,
    PairwiseResult,
    RubricScore,
    Verdict,
)
from delegator.models import Usage
from delegator.tasks import get_task

TASK = get_task("locking")


def fixed(winner, margin="clear"):
    return {"winner": winner, "margin": margin, "reasoning": "because"}


# -- schemas ---------------------------------------------------------------


def test_schemas_are_strict():
    for schema in (PAIRWISE_SCHEMA, RUBRIC_SCHEMA):
        assert schema["additionalProperties"] is False
        assert schema["required"]
    item = RUBRIC_SCHEMA["properties"]["criteria"]["items"]
    assert item["additionalProperties"] is False


def test_schemas_avoid_unsupported_numeric_constraints():
    overall = RUBRIC_SCHEMA["properties"]["overall"]
    assert overall["enum"] == [1, 2, 3, 4, 5]
    assert "minimum" not in overall


def test_pairwise_system_prompt_guards_against_length_bias():
    assert "Length is not quality" in PAIRWISE_SYSTEM
    assert "do not know who wrote" in PAIRWISE_SYSTEM


# -- verdict bookkeeping ---------------------------------------------------


def test_verdict_maps_presented_label_back_to_the_system():
    assert Verdict("A", "clear", "", a_was="recursive").winning_system == "recursive"
    assert Verdict("B", "clear", "", a_was="recursive").winning_system == "flat"
    assert Verdict("A", "clear", "", a_was="flat").winning_system == "flat"
    assert Verdict("tie", "none", "", a_was="flat").winning_system == "tie"


def _pair(*winning_systems):
    verdicts = tuple(
        Verdict("A" if w == a else "B", "clear", "", a_was=a)
        for w, a in zip(winning_systems, ("recursive", "flat"))
    )
    return PairwiseResult("t", verdicts, Usage.zero(), 0.0)


def test_agreeing_orderings_produce_a_consistent_win():
    result = _pair("recursive", "recursive")
    assert result.consistent
    assert result.outcome == "recursive"
    assert result.score_for("recursive") == 1.0
    assert result.score_for("flat") == 0.0


def test_disagreeing_orderings_are_recorded_as_position_bias_not_a_win():
    result = _pair("recursive", "flat")
    assert not result.consistent
    assert result.outcome == "tie"
    assert result.score_for("recursive") == 0.5
    assert result.score_for("flat") == 0.5


def test_a_genuine_tie_scores_half_for_both():
    verdicts = (Verdict("tie", "none", "", "recursive"),
                Verdict("tie", "none", "", "flat"))
    result = PairwiseResult("t", verdicts, Usage.zero(), 0.0)
    assert result.outcome == "tie"
    assert result.consistent
    assert result.score_for("recursive") == result.score_for("flat") == 0.5


def test_no_verdicts_at_all_is_a_tie_not_a_crash():
    result = PairwiseResult("t", (), Usage.zero(), 0.0, error="judge died")
    assert result.outcome == "tie"
    assert not result.consistent
    assert result.score_for("recursive") == 0.5


def test_pairwise_serialises_with_both_orderings():
    data = _pair("recursive", "recursive").to_dict()
    assert len(data["verdicts"]) == 2
    assert {v["a_was"] for v in data["verdicts"]} == {"recursive", "flat"}
    assert data["outcome"] == "recursive"
    assert data["consistent"] is True


# -- the judge -------------------------------------------------------------


def test_judge_runs_both_orderings_and_shows_each_system_first_once():
    client = ScriptedClient()
    result = Judge(client).compare(TASK, "recursive answer", "flat answer")

    assert len(result.verdicts) == 2
    assert {v.a_was for v in result.verdicts} == {"recursive", "flat"}
    assert len([c for c in client.calls if c["purpose"] == "judge_pairwise"]) == 2


def test_judge_prompt_is_blind():
    client = ScriptedClient()
    Judge(client).compare(TASK, "the recursive text", "the flat text")

    for call in client.calls:
        prompt = call["prompt"]
        assert "ANSWER A" in prompt and "ANSWER B" in prompt
        assert "recursive" not in prompt.lower().replace("the recursive text", "")
        assert "delegat" not in prompt.lower()


def test_judge_includes_the_task_rubric_in_the_prompt():
    client = ScriptedClient()
    Judge(client).compare(TASK, "a", "b")
    assert TASK.rubric[0] in client.calls[0]["prompt"]


def test_judge_handles_a_unanimous_verdict():
    judge = Judge(ScriptedClient(overrides={"judge_pairwise": fixed("A")}))
    result = judge.compare(TASK, "r", "f")
    # "A" wins both times, but A is a different system each time — a split.
    assert result.winners == ("recursive", "flat")
    assert not result.consistent
    assert result.outcome == "tie"


def test_judge_detects_a_genuinely_consistent_preference():
    seen = []

    def verdict(prompt):
        # Prefer whichever answer text is "good", wherever it is presented.
        a_block = prompt.split("ANSWER A\n")[1].split("\n\nANSWER B")[0]
        seen.append(a_block)
        return fixed("A" if "good" in a_block else "B")

    judge = Judge(ScriptedClient(overrides={"judge_pairwise": verdict}))
    result = judge.compare(TASK, "a good answer", "a poor answer")

    assert result.winners == ("recursive", "recursive")
    assert result.consistent
    assert result.outcome == "recursive"
    assert len(seen) == 2


def test_judge_reports_an_unusable_verdict_instead_of_guessing():
    judge = Judge(ScriptedClient(overrides={"judge_pairwise": {"nonsense": 1}}))
    result = judge.compare(TASK, "r", "f")
    assert result.verdicts == ()
    assert result.error == "judge returned an unusable verdict"
    assert result.outcome == "tie"


class Exploding(ScriptedClient):
    def complete_structured(self, **kw):
        raise RuntimeError("judge exploded")


def test_judge_survives_a_client_failure():
    result = Judge(Exploding()).compare(TASK, "r", "f")
    assert "judge exploded" in result.error
    assert result.outcome == "tie"

    score = Judge(Exploding()).score(TASK, "recursive", "answer")
    assert "judge exploded" in score.error
    assert score.overall == 0


def test_judge_survives_running_out_of_its_own_budget():
    result = Judge(ScriptedClient(), budget=10).compare(TASK, "r", "f")
    assert "out of budget" in result.error
    assert result.outcome == "tie"


# -- rubric scoring --------------------------------------------------------


def test_rubric_score_lists_every_criterion():
    score = Judge(ScriptedClient()).score(TASK, "recursive", "an answer")

    assert isinstance(score, RubricScore)
    assert score.system == "recursive"
    assert len(score.criteria) == len(TASK.rubric)
    assert 1 <= score.overall <= 5
    assert 0.0 <= score.met_fraction <= 1.0


def test_rubric_met_fraction_counts_only_met_criteria():
    score = RubricScore("t", "flat", (("a", True, ""), ("b", False, ""),
                                      ("c", True, "")), 4, "", Usage.zero(), 0.0)
    assert score.met_fraction == pytest.approx(2 / 3)


def test_rubric_with_no_criteria_does_not_divide_by_zero():
    assert RubricScore("t", "flat", (), 0, "", Usage.zero(), 0.0).met_fraction == 0.0


def test_out_of_range_overall_is_rejected():
    judge = Judge(ScriptedClient(overrides={
        "judge_rubric": {"criteria": [], "overall": 11, "reasoning": ""}}))
    assert judge.score(TASK, "flat", "a").overall == 0


def test_rubric_serialises():
    data = Judge(ScriptedClient()).score(TASK, "flat", "a").to_dict()
    assert data["system"] == "flat"
    assert isinstance(data["criteria"], list)
    assert "met_fraction" in data


# -- budget isolation ------------------------------------------------------


def test_judging_bills_its_own_budget_not_the_runs():
    """The whole comparison is void if evaluation cost lands on the systems."""
    judge = Judge(ScriptedClient(), budget=500_000)
    assert judge.spent == 0

    judge.compare(TASK, "r", "f")
    after_compare = judge.spent
    assert after_compare > 0

    judge.score(TASK, "recursive", "r")
    assert judge.spent > after_compare
