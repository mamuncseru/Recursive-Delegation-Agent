"""One token pool, shared by every node in the delegation tree.

The tree spends against a single `BudgetLedger`. Each node holds an `Allowance`
— a slice carved out of its parent's — and a parent must *reserve* a child's
slice before spawning it. That reservation is why one greedy branch cannot
starve its siblings: the tokens leave the parent's free pool the moment the
child is created, and whatever the child doesn't use is refunded when it returns.

Invariant: for any allowance, `spent_self + committed + reserved <= limit`,
except when a model call overshoots what we predicted — the ledger records the
overshoot rather than pretending it didn't happen, so `remaining` can go
negative and `overspend` reports by how much.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .models import Usage

if TYPE_CHECKING:  # pragma: no cover
    from .journal import Journal


class BudgetError(RuntimeError):
    """Raised for misuse of the ledger, not for ordinary exhaustion.

    Running out of budget is a normal outcome the agent handles by solving
    directly or returning a partial answer — it is never an exception.
    """


@dataclass(frozen=True)
class AllocationPolicy:
    """How a parent splits what it has left across its children.

    `aggregation_reserve` is the slice the parent keeps back to synthesise the
    children's answers — without it a parent can fund its children and then be
    unable to afford the call that combines them.
    """

    # Sized for a live run on `claude-opus-5` with adaptive thinking on, where
    # thinking and answer share one `max_tokens`. Offline tests pass their own.
    aggregation_reserve: float = 0.15
    min_child_allowance: int = 6_000
    solve_floor: int = 2_000

    def __post_init__(self) -> None:
        if not 0.0 <= self.aggregation_reserve < 1.0:
            raise ValueError("aggregation_reserve must be in [0, 1)")
        if self.min_child_allowance < 0 or self.solve_floor < 0:
            raise ValueError("allowance floors must be non-negative")

    def split(self, remaining: int, n_children: int) -> list[int]:
        """Per-child allocations, or `[]` if all of them can't be funded.

        All-or-nothing on purpose: funding 3 of 5 subtasks would silently drop
        two pieces of the task and still report success. When the split fails
        the caller falls back to solving directly, which is at least honest.
        """
        if n_children <= 0:
            return []
        spendable = int(remaining * (1.0 - self.aggregation_reserve))
        if spendable < self.min_child_allowance * n_children:
            return []

        share, leftover = divmod(spendable, n_children)
        # Hand the rounding remainder to the first children rather than losing it.
        return [share + (1 if i < leftover else 0) for i in range(n_children)]


class Allowance:
    """One node's slice of the shared pool.

    Not constructed directly — use `BudgetLedger.root_allowance()` or
    `Allowance.reserve()`.
    """

    def __init__(self, ledger: "BudgetLedger", node_id: str, limit: int,
                 parent: "Allowance | None") -> None:
        self.ledger = ledger
        self.node_id = node_id
        self.limit = limit
        self.parent = parent
        self._spent_self = 0
        self._committed = 0   # subtree spend of children that have been released
        self._reserved = 0    # outstanding reservations held by live children
        self._children: list["Allowance"] = []
        self._closed = False

    # -- state -----------------------------------------------------------

    @property
    def spent_self(self) -> int:
        with self.ledger._lock:
            return self._spent_self

    @property
    def subtree_spent(self) -> int:
        """This node's own spend plus everything its children consumed."""
        with self.ledger._lock:
            return self._subtree_spent_locked()

    def _subtree_spent_locked(self) -> int:
        live = sum(c._subtree_spent_locked() for c in self._children if not c._closed)
        return self._spent_self + self._committed + live

    @property
    def reserved(self) -> int:
        with self.ledger._lock:
            return self._reserved

    @property
    def remaining(self) -> int:
        """Free tokens this node may still spend or lend. May go negative."""
        with self.ledger._lock:
            return self._remaining_locked()

    def _remaining_locked(self) -> int:
        return self.limit - self._spent_self - self._committed - self._reserved

    @property
    def overspend(self) -> int:
        return max(0, -self.remaining)

    @property
    def closed(self) -> bool:
        return self._closed

    def can_afford(self, tokens: int) -> bool:
        return self.remaining >= tokens

    def can_solve(self) -> bool:
        """Is there enough left for this node to answer at all?"""
        return self.remaining >= self.ledger.policy.solve_floor

    # -- spending --------------------------------------------------------

    def charge(self, usage: Usage | int) -> int:
        """Record actual token spend. Returns this node's new `remaining`.

        Charges are recorded even when they exceed the allowance — the guards
        are supposed to prevent that, and hiding it would make the overshoot
        invisible in the report.
        """
        tokens = usage if isinstance(usage, int) else usage.billable_tokens
        if tokens < 0:
            raise BudgetError("cannot charge a negative amount")
        if self._closed:
            raise BudgetError(f"allowance for {self.node_id} is already released")

        with self.ledger._lock:
            self._spent_self += tokens
            self.ledger._spent += tokens
            remaining = self._remaining_locked()
            ledger_remaining = self.ledger._remaining_locked()

        if self.ledger.journal is not None:
            self.ledger.journal.budget_event(
                "budget_charged", self.node_id, tokens, ledger_remaining,
                node_remaining=remaining,
            )
        return remaining

    # -- reservations ----------------------------------------------------

    def reserve(self, node_id: str, amount: int) -> "Allowance":
        """Carve `amount` out of this allowance for a child node."""
        if amount < 0:
            raise BudgetError("cannot reserve a negative amount")
        if self._closed:
            raise BudgetError(f"allowance for {self.node_id} is already released")

        with self.ledger._lock:
            if self._remaining_locked() < amount:
                raise BudgetError(
                    f"{self.node_id} cannot reserve {amount}; "
                    f"only {self._remaining_locked()} remaining"
                )
            child = Allowance(self.ledger, node_id, amount, parent=self)
            self._reserved += amount
            self._children.append(child)
            ledger_remaining = self.ledger._remaining_locked()

        if self.ledger.journal is not None:
            self.ledger.journal.budget_event(
                "budget_reserved", node_id, amount, ledger_remaining,
                parent_id=self.node_id,
            )
        return child

    def release(self, child: "Allowance") -> int:
        """Close a child and refund whatever it didn't spend. Returns the refund."""
        if child.parent is not self:
            raise BudgetError(f"{child.node_id} is not a child of {self.node_id}")
        if child._closed:
            return 0

        with self.ledger._lock:
            used = child._subtree_spent_locked()
            child._closed = True
            self._reserved -= child.limit
            self._committed += used
            refund = child.limit - used
            ledger_remaining = self.ledger._remaining_locked()

        if self.ledger.journal is not None:
            self.ledger.journal.budget_event(
                "budget_released", child.node_id, refund, ledger_remaining,
                parent_id=self.node_id, used=used,
            )
        return refund

    def split_for(self, n_children: int) -> list[int]:
        """Ask the policy how to divide what's left across `n_children`."""
        return self.ledger.policy.split(self.remaining, n_children)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Allowance({self.node_id}, limit={self.limit}, "
            f"spent_self={self._spent_self}, reserved={self._reserved}, "
            f"remaining={self.remaining})"
        )


class BudgetLedger:
    """The single pool the whole delegation tree draws from."""

    def __init__(self, total: int, policy: AllocationPolicy | None = None,
                 journal: "Journal | None" = None) -> None:
        if total < 0:
            raise ValueError("total budget must be non-negative")
        self.total = total
        self.policy = policy or AllocationPolicy()
        self.journal = journal
        self._spent = 0
        self._lock = threading.RLock()
        self._root: Allowance | None = None

    @property
    def spent(self) -> int:
        with self._lock:
            return self._spent

    @property
    def remaining(self) -> int:
        with self._lock:
            return self._remaining_locked()

    def _remaining_locked(self) -> int:
        return self.total - self._spent

    @property
    def utilisation(self) -> float:
        return self._spent / self.total if self.total else 0.0

    @property
    def exhausted(self) -> bool:
        return self.remaining < self.policy.solve_floor

    def root_allowance(self, node_id: str) -> Allowance:
        """The root node's allowance — the entire pool. One per ledger."""
        with self._lock:
            if self._root is not None:
                raise BudgetError("root allowance already issued for this ledger")
            self._root = Allowance(self, node_id, self.total, parent=None)
            return self._root

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"BudgetLedger(total={self.total}, spent={self.spent})"


__all__ = ["AllocationPolicy", "Allowance", "BudgetError", "BudgetLedger"]
