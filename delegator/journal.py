"""Append-only JSONL event log for one run.

The journal is written as the run happens, so a run that dies mid-tree still
leaves a reconstructible trace. `RunResult` is the summary; this is the tape.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from .models import NodeRecord, RunResult, SubTask, TriageDecision, Usage


class Journal:
    """Writes newline-delimited JSON events, and keeps them in memory.

    `path=None` gives an in-memory-only journal, which is what the offline tests
    and the recursive agent's child nodes use when nobody asked for a file.
    """

    def __init__(self, run_id: str, path: str | Path | None = None) -> None:
        self.run_id = run_id
        self.path = Path(path) if path is not None else None
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")

    # -- core ------------------------------------------------------------

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        record = {"ts": time.time(), "run_id": self.run_id, "event": event, **fields}
        with self._lock:
            self.events.append(record)
            if self._fh is not None:
                self._fh.write(json.dumps(record, default=str) + "\n")
                self._fh.flush()
        return record

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def __enter__(self) -> "Journal":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- typed helpers ---------------------------------------------------

    def run_started(self, system: str, task_id: str, task: str, budget_total: int,
                    max_depth: int) -> None:
        self.emit(
            "run_started",
            system=system,
            task_id=task_id,
            task=task,
            budget_total=budget_total,
            max_depth=max_depth,
        )

    def node_started(self, node_id: str, parent_id: str | None, depth: int,
                     task: str, budget_reserved: int) -> None:
        self.emit(
            "node_started",
            node_id=node_id,
            parent_id=parent_id,
            depth=depth,
            task=task,
            budget_reserved=budget_reserved,
        )

    def node_decided(self, node_id: str, decision: TriageDecision) -> None:
        self.emit(
            "node_decided",
            node_id=node_id,
            strategy=decision.strategy,
            complexity=decision.complexity,
            stop_reason=decision.stop_reason,
            was_forced=decision.was_forced,
            reasoning=decision.reasoning,
            subtasks=[s.to_dict() for s in decision.subtasks],
        )

    def subtask_spawned(self, parent_id: str, child_id: str, subtask: SubTask,
                        allocation: int) -> None:
        self.emit(
            "subtask_spawned",
            parent_id=parent_id,
            child_id=child_id,
            subtask=subtask.to_dict(),
            allocation=allocation,
        )

    def model_call(self, node_id: str, purpose: str, usage: Usage,
                   cost_usd: float, latency_s: float) -> None:
        self.emit(
            "model_call",
            node_id=node_id,
            purpose=purpose,
            usage=usage.to_dict(),
            cost_usd=cost_usd,
            latency_s=latency_s,
        )

    def budget_event(self, event: str, node_id: str | None, amount: int,
                     remaining: int, **extra: Any) -> None:
        self.emit(
            event,
            node_id=node_id,
            amount=amount,
            remaining=remaining,
            **extra,
        )

    def node_completed(self, node: NodeRecord) -> None:
        self.emit("node_completed", **node.to_dict())

    def run_completed(self, result: RunResult) -> None:
        self.emit(
            "run_completed",
            system=result.system,
            task_id=result.task_id,
            status=result.status,
            node_count=result.node_count,
            max_depth_reached=result.max_depth_reached,
            usage=result.usage.to_dict(),
            cost_usd=result.cost_usd,
            latency_s=result.latency_s,
            budget_total=result.budget_total,
            budget_spent=result.budget_spent,
            error=result.error,
        )

    # -- reading ---------------------------------------------------------

    def of_type(self, event: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["event"] == event]


def read_events(path: str | Path) -> Iterator[dict[str, Any]]:
    """Replay a journal file. Blank and malformed trailing lines are skipped."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


__all__ = ["Journal", "read_events"]
