import json

from delegator.journal import Journal, read_events
from delegator.models import NodeRecord, RunResult, SubTask, TriageDecision, Usage


def _node(node_id="n0", **kw):
    defaults = dict(
        parent_id=None, depth=0, task="t", strategy="solve", complexity=1,
        reasoning="r", stop_reason="model_choice", status="ok", answer="a",
    )
    defaults.update(kw)
    return NodeRecord(node_id=node_id, **defaults)


def test_in_memory_journal_writes_no_file(tmp_path):
    j = Journal("r1")
    j.emit("hello", x=1)
    assert j.events[0]["event"] == "hello"
    assert j.events[0]["x"] == 1
    assert j.events[0]["run_id"] == "r1"
    assert "ts" in j.events[0]
    assert list(tmp_path.iterdir()) == []


def test_file_journal_appends_jsonl(tmp_path):
    path = tmp_path / "nested" / "run.jsonl"
    with Journal("r1", path) as j:
        j.emit("a", i=1)
        j.emit("b", i=2)

    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    assert [json.loads(line)["event"] for line in lines] == ["a", "b"]


def test_file_journal_is_append_only_across_sessions(tmp_path):
    path = tmp_path / "run.jsonl"
    with Journal("r1", path) as j:
        j.emit("first")
    with Journal("r1", path) as j:
        j.emit("second")

    assert [e["event"] for e in read_events(path)] == ["first", "second"]


def test_read_events_skips_blank_and_malformed_lines(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(
        '{"event": "ok"}\n\nnot json at all\n{"event": "also_ok"}\n',
        encoding="utf-8",
    )
    assert [e["event"] for e in read_events(path)] == ["ok", "also_ok"]


def test_typed_helpers_record_the_run_shape(tmp_path):
    path = tmp_path / "run.jsonl"
    decision = TriageDecision(
        strategy="decompose", complexity=4, reasoning="splits cleanly",
        stop_reason="model_choice", subtasks=(SubTask(prompt="part one"),),
    )
    node = _node(usage=Usage(input_tokens=10, output_tokens=4), cost_usd=0.02)
    result = RunResult(
        run_id="r1", system="recursive", task_id="t1", answer="done",
        root_node_id="n0", nodes=(node,), usage=Usage(input_tokens=10, output_tokens=4),
        cost_usd=0.02, latency_s=1.0, budget_total=1000, budget_spent=14, status="ok",
    )

    with Journal("r1", path) as j:
        j.run_started("recursive", "t1", "the task", 1000, 3)
        j.node_started("n0", None, 0, "the task", 1000)
        j.node_decided("n0", decision)
        j.subtask_spawned("n0", "n1", decision.subtasks[0], 400)
        j.model_call("n0", "triage", Usage(input_tokens=10, output_tokens=4), 0.02, 0.1)
        j.budget_event("budget_reserved", "n1", 400, 600)
        j.node_completed(node)
        j.run_completed(result)

    events = list(read_events(path))
    assert [e["event"] for e in events] == [
        "run_started", "node_started", "node_decided", "subtask_spawned",
        "model_call", "budget_reserved", "node_completed", "run_completed",
    ]

    decided = events[2]
    assert decided["strategy"] == "decompose"
    assert decided["was_forced"] is False
    assert decided["subtasks"] == [{"prompt": "part one", "context": ""}]

    assert events[3]["allocation"] == 400
    assert events[5]["remaining"] == 600
    assert events[6]["node_id"] == "n0"
    assert events[7]["budget_spent"] == 14


def test_of_type_filters_in_memory_events():
    j = Journal("r1")
    j.emit("node_started", node_id="n0")
    j.emit("model_call", node_id="n0")
    j.emit("node_started", node_id="n1")

    assert [e["node_id"] for e in j.of_type("node_started")] == ["n0", "n1"]
    assert len(j.of_type("model_call")) == 1
    assert j.of_type("nothing_here") == []


def test_emit_is_thread_safe(tmp_path):
    import threading

    path = tmp_path / "run.jsonl"
    with Journal("r1", path) as j:
        def spam(worker):
            for i in range(40):
                j.emit("tick", worker=worker, i=i)

        threads = [threading.Thread(target=spam, args=(w,)) for w in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    events = list(read_events(path))
    assert len(events) == 240
    assert len(j.events) == 240
