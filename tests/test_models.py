import pytest

from delegator.models import (
    NodeIdGenerator,
    NodeRecord,
    RunResult,
    SubTask,
    TriageDecision,
    Usage,
)


def test_usage_adds_and_totals():
    a = Usage(input_tokens=10, output_tokens=5, cache_read_tokens=2)
    b = Usage(input_tokens=1, output_tokens=1, cache_write_tokens=3)
    total = a + b
    assert total.input_tokens == 11
    assert total.output_tokens == 6
    assert total.cache_read_tokens == 2
    assert total.cache_write_tokens == 3
    assert total.total_tokens == 22
    assert total.billable_tokens == total.total_tokens


def test_usage_zero_is_additive_identity():
    u = Usage(input_tokens=7, output_tokens=3)
    assert u + Usage.zero() == u


def test_usage_sum_over_iterable():
    parts = [Usage(input_tokens=i, output_tokens=1) for i in range(4)]
    assert sum(parts, Usage.zero()).input_tokens == 6


def test_triage_decision_forced_flag():
    chosen = TriageDecision(
        strategy="solve", complexity=1, reasoning="trivial",
        stop_reason="model_choice",
    )
    forced = TriageDecision(
        strategy="solve", complexity=5, reasoning="wanted to split",
        stop_reason="depth_capped",
    )
    assert not chosen.was_forced
    assert forced.was_forced


def test_triage_decision_serialises_subtasks():
    d = TriageDecision(
        strategy="decompose", complexity=4, reasoning="three parts",
        stop_reason="model_choice",
        subtasks=(SubTask(prompt="a", context="ctx"), SubTask(prompt="b")),
    )
    out = d.to_dict()
    assert out["subtasks"] == [
        {"prompt": "a", "context": "ctx"},
        {"prompt": "b", "context": ""},
    ]


def _node(node_id="n0", parent_id=None, depth=0, **kw):
    defaults = dict(
        task="t", strategy="solve", complexity=1, reasoning="r",
        stop_reason="model_choice", status="ok", answer="a",
    )
    defaults.update(kw)
    return NodeRecord(node_id=node_id, parent_id=parent_id, depth=depth, **defaults)


def test_node_record_roundtrips():
    node = _node(children=("n1", "n2"), usage=Usage(input_tokens=4, output_tokens=2),
                 cost_usd=0.5, latency_s=1.25, budget_reserved=100)
    back = NodeRecord.from_dict(node.to_dict())
    assert back == node
    assert isinstance(back.children, tuple)
    assert isinstance(back.usage, Usage)


def _run(nodes, budget_total=1000, budget_spent=250):
    return RunResult(
        run_id="r1", system="recursive", task_id="t1", answer="final",
        root_node_id="n0", nodes=tuple(nodes),
        usage=Usage(input_tokens=100, output_tokens=50),
        cost_usd=1.0, latency_s=2.0,
        budget_total=budget_total, budget_spent=budget_spent, status="ok",
    )


def test_run_result_derived_properties():
    result = _run([_node("n0"), _node("n1", "n0", 1), _node("n2", "n1", 2)])
    assert result.node_count == 3
    assert result.max_depth_reached == 2
    assert result.budget_utilisation == pytest.approx(0.25)
    assert result.node("n1").parent_id == "n0"
    with pytest.raises(KeyError):
        result.node("nope")


def test_run_result_budget_utilisation_handles_zero_budget():
    assert _run([_node()], budget_total=0, budget_spent=0).budget_utilisation == 0.0


def test_run_result_roundtrips():
    result = _run([_node("n0", children=("n1",)), _node("n1", "n0", 1)])
    back = RunResult.from_dict(result.to_dict())
    assert back == result


def test_node_id_generator_is_sequential():
    gen = NodeIdGenerator()
    assert [gen.next() for _ in range(3)] == ["n0", "n1", "n2"]


def test_node_id_generator_is_thread_safe():
    import threading

    gen = NodeIdGenerator()
    seen: list[str] = []
    lock = threading.Lock()

    def grab():
        for _ in range(50):
            got = gen.next()
            with lock:
                seen.append(got)

    threads = [threading.Thread(target=grab) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(seen) == 400
    assert len(set(seen)) == 400
