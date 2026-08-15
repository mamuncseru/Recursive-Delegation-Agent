import pytest

from delegator.clients import scripted_complexity
from delegator.tasks import (
    TASKS,
    TASKS_BY_ID,
    Check,
    get_task,
    tasks_by_complexity,
)


# -- checks ----------------------------------------------------------------


def test_mentions_all_requires_every_term():
    check = Check("c", "mentions_all", ["alpha", "beta"])
    assert check.evaluate("Alpha and BETA are here")
    assert not check.evaluate("only alpha")


def test_mentions_any_requires_one_term():
    check = Check("c", "mentions_any", ["alpha", "beta"])
    assert check.evaluate("beta only")
    assert not check.evaluate("gamma only")


def test_mentions_is_a_prefix_match_on_a_word_boundary():
    check = Check("c", "mentions_all", ["borrow"])
    assert check.evaluate("the borrow checker")
    assert check.evaluate("borrowing rules")      # inflections are the point
    assert not check.evaluate("we will disborrow")  # must start the word


def test_prefix_matching_accepts_its_false_positives():
    """Documented trade: generous beats strict, because a judge runs alongside."""
    assert Check("c", "mentions_all", ["cost"]).evaluate("we shopped at Costco")


def test_word_count_checks():
    assert Check("c", "min_words", 3).evaluate("one two three")
    assert not Check("c", "min_words", 4).evaluate("one two three")
    assert Check("c", "max_words", 3).evaluate("one two three")
    assert not Check("c", "max_words", 2).evaluate("one two three")


def test_regex_check_is_case_and_newline_insensitive():
    check = Check("c", "regex", r"\b391\b")
    assert check.evaluate("the answer is 391.")
    assert not check.evaluate("the answer is 3910")


def test_min_sections_counts_headings_when_present():
    answer = "# One\ntext\n# Two\ntext\n# Three\ntext"
    assert Check("c", "min_sections", 3).evaluate(answer)
    assert not Check("c", "min_sections", 4).evaluate(answer)


def test_min_sections_counts_numbered_items():
    answer = "1. first\n2. second\n3. third\n"
    assert Check("c", "min_sections", 3).evaluate(answer)


def test_min_sections_falls_back_to_paragraphs():
    answer = "para one\n\npara two\n\npara three"
    assert Check("c", "min_sections", 3).evaluate(answer)
    assert not Check("c", "min_sections", 4).evaluate(answer)


def test_unknown_check_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown check kind"):
        Check("c", "telepathy", None).evaluate("anything")  # type: ignore[arg-type]


def test_check_serialises():
    assert Check("n", "min_words", 5).to_dict() == {
        "name": "n", "kind": "min_words", "value": 5}


# -- the suite -------------------------------------------------------------


def test_suite_has_exactly_ten_tasks():
    assert len(TASKS) == 10
    assert len(TASKS_BY_ID) == 10


def test_task_ids_are_unique():
    assert len({t.id for t in TASKS}) == 10


def test_complexity_spans_the_full_range_evenly():
    buckets = tasks_by_complexity()
    assert sorted(buckets) == [1, 2, 3, 4, 5]
    # Two per level, so no complexity band dominates the averages.
    assert all(len(v) == 2 for v in buckets.values())


def test_every_task_is_fully_specified():
    for task in TASKS:
        assert task.title and task.category, task.id
        assert len(task.prompt) > 40, task.id
        assert task.rubric, task.id
        assert all(isinstance(c, str) and c.strip() for c in task.rubric), task.id
        assert task.checks, task.id
        assert 1 <= task.complexity <= 5, task.id


def test_harder_tasks_carry_more_rubric_criteria():
    simple = [t for t in TASKS if t.complexity <= 2]
    hard = [t for t in TASKS if t.complexity >= 4]
    avg = lambda ts: sum(len(t.rubric) for t in ts) / len(ts)  # noqa: E731
    assert avg(hard) > avg(simple)


def test_tasks_are_self_contained():
    """No task may require the web, a tool, or a file."""
    banned = ("http://", "https://", "attached", "the file", "search for",
              "look up online")
    for task in TASKS:
        lowered = task.prompt.lower()
        for term in banned:
            assert term not in lowered, f"{task.id} references {term!r}"


def test_get_task_and_its_error_message():
    assert get_task("arithmetic").complexity == 1
    with pytest.raises(KeyError, match="unknown task"):
        get_task("nope")


def test_task_serialises():
    data = get_task("arithmetic").to_dict()
    assert data["id"] == "arithmetic"
    assert isinstance(data["rubric"], list)
    assert data["checks"][0]["kind"] == "regex"


# -- checks against plausible answers --------------------------------------


def test_checks_pass_on_a_correct_terse_answer():
    task = get_task("arithmetic")
    assert task.check_score("391") == 1.0


def test_checks_fail_on_a_wrong_answer():
    task = get_task("arithmetic")
    results = task.run_checks("The answer is 380.")
    assert results["correct_value"] is False
    assert results["stays_terse"] is True


def test_checks_catch_a_one_line_answer_to_a_seven_part_question():
    task = get_task("monolith_migration")
    assert task.check_score("Just split it into microservices.") < 0.3


def test_checks_reward_a_thorough_answer():
    task = get_task("monolith_migration")
    answer = "\n\n".join([
        "# Assessment\nWe start by finding the seam and mapping each module.",
        "# Target\nIncremental strangler extraction; we deliberately stop at four "
        "services.",
        "# Sequencing\nThe first 90 days cover extraction of billing.",
        "# Data\nDual write with CDC, resolving the shared table and each foreign "
        "key that crosses a join.",
        "# Ownership\nEach team takes on-call ownership of its service.",
        "# Risk\nThe main risk is a stalled migration; we mitigate with a deadline.",
        "# Success\nWe measure deploy frequency as the primary metric.",
    ] + ["Filler paragraph. " * 60])
    assert task.check_score(answer) >= 0.85


def test_every_task_has_a_reachable_perfect_score():
    """A check nobody can pass is a broken check, not a hard task."""
    for task in TASKS:
        assert 0.0 <= task.check_score("") <= 0.5, task.id


# -- complexity signal -----------------------------------------------------


def test_offline_prompt_carries_the_suites_own_complexity_label():
    task = get_task("definition")
    assert task.offline_prompt.startswith("[c1] ")
    assert task.prompt in task.offline_prompt
    # Read back through the scripted client, the label wins over the heuristic —
    # which rates this one-sentence question a 3 and would wrongly split it.
    assert scripted_complexity(task.offline_prompt) == 1
    assert scripted_complexity(task.prompt) > 1


def test_offline_prompts_reproduce_the_intended_complexity_exactly():
    for task in TASKS:
        assert scripted_complexity(task.offline_prompt) == task.complexity, task.id


def test_the_prose_heuristic_is_a_sane_fallback():
    """Not exact — but it must at least rank compound tasks above simple ones."""
    heuristic = {t.id: scripted_complexity(t.prompt) for t in TASKS}
    simple = [heuristic[t.id] for t in TASKS if t.complexity <= 2]
    compound = [heuristic[t.id] for t in TASKS if t.complexity >= 4]

    assert sum(compound) / len(compound) > sum(simple) / len(simple)
    assert max(compound) == 5
    assert len(set(heuristic.values())) > 2
