"""Data shapes shared across the whole system.

Every record here is frozen: a node is constructed once, when the agent that owns
it has finished, so there is never a half-built node in the tree.
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field, asdict, replace
from typing import Any, Literal

# What a node decided to do with its task.
Strategy = Literal["solve", "decompose"]

# Why the node stopped where it did. The comparison against the flat agent is
# meaningless unless we can tell a chosen `solve` apart from a forced one.
StopReason = Literal[
    "model_choice",     # the model looked at the task and chose to solve it
    "depth_capped",     # would have decomposed, but hit max_depth
    "budget_floor",     # would have decomposed, but couldn't afford the children
    "budget_exhausted",  # couldn't afford to solve either; answer is partial/empty
    "error",            # the client raised, or returned something unusable
    "single_agent",     # the flat baseline: no decision was ever offered
]

NodeStatus = Literal["ok", "partial", "failed"]

SystemName = Literal["recursive", "flat"]


@dataclass(frozen=True)
class Usage:
    """Token counts for one call, one node, or a whole subtree."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    @property
    def billable_tokens(self) -> int:
        """What the budget ledger counts. Cache reads are cheap but not free."""
        return self.total_tokens

    def __add__(self, other: "Usage") -> "Usage":
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )

    @classmethod
    def zero(cls) -> "Usage":
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SubTask:
    """One piece of a decomposed task, as handed to a child agent."""

    prompt: str
    # Free-text note from the parent about how this piece fits the whole. The
    # child never sees the parent's conversation, only its own brief.
    context: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TriageDecision:
    """The solve-or-decompose call for one node, after the guards have run."""

    strategy: Strategy
    complexity: int          # 1 (trivial) .. 5 (highly compound)
    reasoning: str
    stop_reason: StopReason
    subtasks: tuple[SubTask, ...] = ()

    @property
    def was_forced(self) -> bool:
        """True when a guard overrode what the model asked for."""
        return self.stop_reason in ("depth_capped", "budget_floor", "budget_exhausted")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["subtasks"] = [s.to_dict() for s in self.subtasks]
        return d


@dataclass(frozen=True)
class NodeRecord:
    """One agent in the delegation tree, recorded on completion.

    `usage` / `cost_usd` are this node's *own* spend — the calls it made itself,
    not its children's. Subtree totals are derived in `tree.py` so the two can
    always be told apart.
    """

    node_id: str
    parent_id: str | None
    depth: int
    task: str
    strategy: Strategy
    complexity: int
    reasoning: str
    stop_reason: StopReason
    status: NodeStatus
    answer: str
    children: tuple[str, ...] = ()
    usage: Usage = field(default_factory=Usage.zero)
    cost_usd: float = 0.0
    latency_s: float = 0.0
    budget_reserved: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["children"] = list(self.children)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NodeRecord":
        d = dict(d)
        d["children"] = tuple(d.get("children", ()))
        d["usage"] = Usage(**d.get("usage", {}))
        return cls(**d)


@dataclass(frozen=True)
class RunResult:
    """The outcome of running one task through one system."""

    run_id: str
    system: SystemName
    task_id: str
    answer: str
    root_node_id: str
    nodes: tuple[NodeRecord, ...]
    usage: Usage
    cost_usd: float
    latency_s: float
    budget_total: int
    budget_spent: int
    status: NodeStatus
    error: str | None = None

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def max_depth_reached(self) -> int:
        return max((n.depth for n in self.nodes), default=0)

    @property
    def budget_utilisation(self) -> float:
        return self.budget_spent / self.budget_total if self.budget_total else 0.0

    def node(self, node_id: str) -> NodeRecord:
        for n in self.nodes:
            if n.node_id == node_id:
                return n
        raise KeyError(node_id)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["nodes"] = [n.to_dict() for n in self.nodes]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunResult":
        d = dict(d)
        d["nodes"] = tuple(NodeRecord.from_dict(n) for n in d.get("nodes", ()))
        d["usage"] = Usage(**d.get("usage", {}))
        return cls(**d)


class NodeIdGenerator:
    """Hands out `n0`, `n1`, ... in creation order.

    Readable in a rendered tree and stable across runs, which keeps the offline
    tests from depending on uuid churn. Locked because siblings may be spawned
    from several threads.
    """

    def __init__(self, prefix: str = "n") -> None:
        self._prefix = prefix
        self._counter = itertools.count()
        self._lock = threading.Lock()

    def next(self) -> str:
        with self._lock:
            return f"{self._prefix}{next(self._counter)}"


__all__ = [
    "NodeIdGenerator",
    "NodeRecord",
    "NodeStatus",
    "RunResult",
    "Strategy",
    "StopReason",
    "SubTask",
    "SystemName",
    "TriageDecision",
    "Usage",
    "replace",
]
