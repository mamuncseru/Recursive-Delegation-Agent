import json

import pytest

from delegator.budget import AllocationPolicy, BudgetLedger
from delegator.clients import (
    AnthropicClient,
    BudgetedCaller,
    BudgetExhaustedForCall,
    DEFAULT_MODEL,
    PRICING,
    Pricing,
    ScriptedClient,
    estimate_tokens,
    pricing_for,
    scripted_complexity,
    strip_marker,
)
from delegator.journal import Journal
from delegator.models import Usage

TRIAGE_SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


# -- pricing ---------------------------------------------------------------


def test_pricing_computes_cost_per_million_tokens():
    pricing = Pricing(5.00, 25.00, 0.50, 6.25)
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert pricing.cost(usage) == pytest.approx(30.0)


def test_pricing_counts_cache_tiers_separately():
    pricing = Pricing(5.00, 25.00, 0.50, 6.25)
    usage = Usage(cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    assert pricing.cost(usage) == pytest.approx(6.75)


def test_opus_5_is_the_default_model_and_priced():
    assert DEFAULT_MODEL == "claude-opus-5"
    assert PRICING[DEFAULT_MODEL].input == 5.00
    assert PRICING[DEFAULT_MODEL].output == 25.00


def test_unknown_model_falls_back_to_default_pricing():
    assert pricing_for("some-future-model") == PRICING[DEFAULT_MODEL]


def test_scripted_model_is_free():
    assert pricing_for("scripted").cost(Usage(input_tokens=10_000)) == 0.0


def test_estimate_tokens_is_never_zero():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 100


# -- scripted complexity ---------------------------------------------------


def test_explicit_marker_beats_the_heuristic():
    assert scripted_complexity("[c4] short") == 4
    assert scripted_complexity("[c1] a and b and c and d?") == 1


def test_heuristic_counts_conjunctions_and_bullets():
    assert scripted_complexity("What is 2+2?") == 1
    assert scripted_complexity("Explain X and compare it to Y") >= 3
    assert scripted_complexity("Do this:\n- one\n- two\n- three") >= 4


def test_heuristic_is_clamped_to_the_1_to_5_range():
    busy = "and ".join(f"task {i} " for i in range(40)) + "?" * 20
    assert scripted_complexity(busy) == 5


def test_strip_marker_removes_only_the_marker():
    assert strip_marker("[c3] Do the thing") == "Do the thing"
    assert strip_marker("Do the thing") == "Do the thing"


# -- scripted client -------------------------------------------------------


def _triage(client, prompt):
    return client.complete_structured(
        system="sys", prompt=prompt, schema=TRIAGE_SCHEMA,
        max_tokens=1_000, purpose="triage",
    ).data


def test_simple_task_is_solved_not_decomposed():
    data = _triage(ScriptedClient(), "[c2] simple thing")
    assert data["strategy"] == "solve"
    assert data["complexity"] == 2
    assert data["subtasks"] == []


def test_complex_task_decomposes_into_simpler_children():
    data = _triage(ScriptedClient(), "[c5] big thing")
    assert data["strategy"] == "decompose"
    assert len(data["subtasks"]) == 4
    for sub in data["subtasks"]:
        assert sub["prompt"].startswith("[c4]")
        assert "big thing" in sub["prompt"]


def test_subtask_count_is_capped():
    client = ScriptedClient(max_subtasks=2)
    assert len(_triage(client, "[c5] big thing")["subtasks"]) == 2


def test_decomposition_terminates():
    """Walk the scripted tree to exhaustion — it must bottom out on its own."""
    client = ScriptedClient()
    frontier = [("[c5] the root task", 0)]
    depths = []
    nodes = 0

    while frontier:
        prompt, depth = frontier.pop()
        nodes += 1
        assert nodes < 500, "scripted decomposition failed to terminate"
        data = _triage(client, prompt)
        if data["strategy"] == "solve":
            depths.append(depth)
            continue
        frontier.extend((s["prompt"], depth + 1) for s in data["subtasks"])

    # c5 -> c4 -> c3 -> c2(solve): every leaf sits at the same depth.
    assert set(depths) == {3}


def test_decompose_threshold_is_configurable():
    assert _triage(ScriptedClient(decompose_at=2), "[c2] x")["strategy"] == "decompose"
    assert _triage(ScriptedClient(decompose_at=5), "[c4] x")["strategy"] == "solve"


def test_solve_and_aggregate_answers_are_deterministic_and_distinct():
    client = ScriptedClient()
    kwargs = dict(system="sys", max_tokens=1_000)
    solve = client.complete(prompt="[c1] do it", purpose="solve", **kwargs)
    again = client.complete(prompt="[c1] do it", purpose="solve", **kwargs)
    other = client.complete(prompt="[c1] do something else", purpose="solve", **kwargs)
    combined = client.complete(prompt="[c1] do it", purpose="aggregate", **kwargs)

    assert solve.text == again.text
    assert solve.text != other.text
    assert combined.text.startswith("Combined answer")
    assert "do it" in solve.text


def test_scripted_usage_scales_with_prompt_length():
    client = ScriptedClient()
    short = client.complete(system="s", prompt="hi", max_tokens=1_000, purpose="solve")
    long = client.complete(system="s", prompt="x" * 4_000, max_tokens=1_000,
                           purpose="solve")
    assert long.usage.input_tokens > short.usage.input_tokens
    assert short.cost_usd == 0.0


def test_scripted_response_reports_truncation_at_max_tokens():
    client = ScriptedClient()
    response = client.complete(system="s", prompt="a long task " * 50,
                               max_tokens=2, purpose="solve")
    assert response.truncated
    assert response.stop_reason == "max_tokens"
    assert response.usage.output_tokens == 2


def test_scripted_client_records_its_calls():
    client = ScriptedClient()
    client.complete(system="s", prompt="p", max_tokens=100, purpose="solve")
    _triage(client, "[c1] p")
    assert [c["purpose"] for c in client.calls] == ["solve", "triage"]


def test_overrides_replace_scripted_behaviour():
    fixed = {"complexity": 1, "strategy": "solve", "reasoning": "forced",
             "subtasks": []}
    client = ScriptedClient(overrides={"triage": fixed, "solve": "canned answer"})
    assert _triage(client, "[c5] big") == fixed
    assert client.complete(system="s", prompt="p", max_tokens=10,
                           purpose="solve").text == "canned answer"


def test_callable_override_sees_the_prompt():
    client = ScriptedClient(overrides={"solve": lambda p: f"saw:{p}"})
    got = client.complete(system="s", prompt="hello", max_tokens=10, purpose="solve")
    assert got.text == "saw:hello"


def _judge(purpose, prompt="A vs B"):
    return ScriptedClient().complete_structured(
        system="s", prompt=prompt, schema=TRIAGE_SCHEMA, max_tokens=500,
        purpose=purpose).data


def test_scripted_pairwise_verdict_matches_the_judge_schema():
    data = _judge("judge_pairwise")
    assert data["winner"] in ("A", "B", "tie")
    assert data["margin"] in ("decisive", "clear", "slight", "none")
    assert "simulation" in data["reasoning"]


def test_scripted_pairwise_verdict_is_neutral_not_length_biased():
    """Offline judging must not manufacture a win for the wordier system."""
    short, long = "brief.", "words " * 400
    a_first = _judge("judge_pairwise", f"ANSWER A\n{long}\n\nANSWER B\n{short}")
    b_first = _judge("judge_pairwise", f"ANSWER A\n{short}\n\nANSWER B\n{long}")
    # A length-biased judge would say "A" then "B"; a neutral one has no reason to.
    assert not (a_first["winner"] == "A" and b_first["winner"] == "B")


def test_scripted_rubric_parses_the_numbered_criteria():
    prompt = ("TASK\nx\n\nCRITERIA\n1. covers the first thing\n"
              "2. covers the second thing\n3. covers the third\n\nANSWER\nhi")
    data = _judge("judge_rubric", prompt)

    assert [c["criterion"] for c in data["criteria"]] == [
        "covers the first thing", "covers the second thing", "covers the third"]
    assert 1 <= data["overall"] <= 5
    assert all(isinstance(c["met"], bool) for c in data["criteria"])


def test_scripted_rubric_survives_criteria_it_cannot_parse():
    data = _judge("judge_rubric", "no criteria here")
    assert len(data["criteria"]) == 1
    assert 1 <= data["overall"] <= 5


def test_scripted_judging_is_deterministic():
    assert _judge("judge_pairwise") == _judge("judge_pairwise")
    assert _judge("judge_rubric") == _judge("judge_rubric")


# -- live client against a fake SDK ---------------------------------------


class _Usage:
    def __init__(self, i=0, o=0, cr=0, cw=0):
        self.input_tokens = i
        self.output_tokens = o
        self.cache_read_input_tokens = cr
        self.cache_creation_input_tokens = cw


class _Block:
    def __init__(self, text, type="text"):
        self.text = text
        self.type = type


class _Message:
    def __init__(self, text, usage, stop_reason="end_turn"):
        self.content = [_Block(text)]
        self.usage = usage
        self.stop_reason = stop_reason


class _Stream:
    def __init__(self, message):
        self._message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._message


class FakeMessages:
    def __init__(self, message):
        self.message = message
        self.create_calls: list[dict] = []
        self.stream_calls: list[dict] = []

    def create(self, **params):
        self.create_calls.append(params)
        return self.message

    def stream(self, **params):
        self.stream_calls.append(params)
        return _Stream(self.message)


class FakeAnthropic:
    def __init__(self, message):
        self.messages = FakeMessages(message)


def test_live_client_sends_model_effort_and_prompt():
    fake = FakeAnthropic(_Message("hello", _Usage(i=100, o=20)))
    client = AnthropicClient(effort="high", client=fake)

    response = client.complete(system="sys", prompt="do it", max_tokens=500,
                               purpose="solve")

    params = fake.messages.create_calls[0]
    assert params["model"] == "claude-opus-5"
    assert params["max_tokens"] == 500
    assert params["system"] == "sys"
    assert params["messages"] == [{"role": "user", "content": "do it"}]
    assert params["output_config"] == {"effort": "high"}
    assert response.text == "hello"
    assert response.purpose == "solve"
    assert not response.truncated


def test_live_client_tracks_usage_and_cost():
    fake = FakeAnthropic(_Message("hi", _Usage(i=1_000_000, o=1_000_000, cr=10, cw=20)))
    response = AnthropicClient(client=fake).complete(
        system="s", prompt="p", max_tokens=100, purpose="solve")

    assert response.usage.input_tokens == 1_000_000
    assert response.usage.cache_read_tokens == 10
    assert response.usage.cache_write_tokens == 20
    assert response.cost_usd == pytest.approx(30.0 + (10 * 0.5 + 20 * 6.25) / 1e6)
    assert response.latency_s >= 0


def test_live_client_attaches_the_json_schema_and_parses_the_result():
    payload = {"strategy": "solve", "complexity": 2}
    fake = FakeAnthropic(_Message(json.dumps(payload), _Usage(i=10, o=5)))
    client = AnthropicClient(client=fake)

    response = client.complete_structured(
        system="s", prompt="p", schema=TRIAGE_SCHEMA, max_tokens=100,
        purpose="triage")

    output_config = fake.messages.create_calls[0]["output_config"]
    assert output_config["format"] == {"type": "json_schema", "schema": TRIAGE_SCHEMA}
    assert output_config["effort"] == "medium"
    assert response.data == payload


def test_truncated_structured_response_yields_no_data_rather_than_raising():
    fake = FakeAnthropic(_Message('{"strategy": "sol', _Usage(i=10, o=5),
                                  stop_reason="max_tokens"))
    response = AnthropicClient(client=fake).complete_structured(
        system="s", prompt="p", schema=TRIAGE_SCHEMA, max_tokens=4, purpose="triage")

    assert response.data is None
    assert response.truncated


def test_large_max_tokens_uses_the_streaming_path():
    fake = FakeAnthropic(_Message("long", _Usage(i=10, o=5)))
    client = AnthropicClient(client=fake)

    client.complete(system="s", prompt="p", max_tokens=64_000, purpose="solve")
    assert len(fake.messages.stream_calls) == 1
    assert fake.messages.create_calls == []

    client.complete(system="s", prompt="p", max_tokens=1_000, purpose="solve")
    assert len(fake.messages.create_calls) == 1


def test_non_text_blocks_are_ignored():
    fake = FakeAnthropic(_Message("visible", _Usage(i=1, o=1)))
    fake.messages.message.content.insert(0, _Block("hidden", type="thinking"))
    response = AnthropicClient(client=fake).complete(
        system="s", prompt="p", max_tokens=10, purpose="solve")
    assert response.text == "visible"


# -- budgeted caller -------------------------------------------------------


def _caller(total=100_000, journal=None, **kw):
    policy = AllocationPolicy(solve_floor=100, min_child_allowance=200)
    ledger = BudgetLedger(total=total, policy=policy, journal=journal)
    allowance = ledger.root_allowance("n0")
    client = ScriptedClient()
    return BudgetedCaller(client, allowance, "n0", journal=journal, **kw), allowance


def test_caller_charges_the_allowance():
    caller, allowance = _caller()
    response = caller.call(system="sys", prompt="do it", purpose="solve")
    assert allowance.spent_self == response.usage.billable_tokens
    assert allowance.remaining == 100_000 - response.usage.billable_tokens


def test_caller_sizes_max_tokens_from_what_is_left():
    caller, allowance = _caller(total=100_000, max_output_tokens=4_000)
    assert caller.budget_for("s", "p") == 4_000

    allowance.charge(97_000)
    # 3000 left, minus the prompt it still has to pay for.
    assert 0 < caller.budget_for("s", "p") < 3_000


def test_caller_passes_the_sized_budget_to_the_client():
    caller, allowance = _caller(max_output_tokens=250)
    caller.call(system="sys", prompt="do it", purpose="solve")
    assert caller.client.calls[0]["max_tokens"] == 250


def test_caller_forwards_an_explicit_max_tokens():
    caller, _ = _caller()
    caller.call(system="s", prompt="p", purpose="solve", max_tokens=17)
    assert caller.client.calls[0]["max_tokens"] == 17


def test_caller_refuses_when_the_node_cannot_afford_a_call():
    caller, allowance = _caller(total=1_000)
    allowance.charge(1_000)
    with pytest.raises(BudgetExhaustedForCall, match="n0"):
        caller.call(system="s", prompt="p", purpose="solve")


def test_caller_passes_the_schema_through_for_structured_calls():
    caller, _ = _caller()
    response = caller.call(system="s", prompt="[c1] p", purpose="triage",
                           schema=TRIAGE_SCHEMA)
    assert response.data["strategy"] == "solve"


def test_caller_journals_every_call():
    journal = Journal("r1")
    caller, _ = _caller(journal=journal)
    caller.call(system="s", prompt="p", purpose="solve")

    calls = journal.of_type("model_call")
    assert len(calls) == 1
    assert calls[0]["node_id"] == "n0"
    assert calls[0]["purpose"] == "solve"
    assert calls[0]["usage"]["output_tokens"] > 0
    # The charge is journalled too, so spend is reconstructible from the tape.
    assert len(journal.of_type("budget_charged")) == 1
