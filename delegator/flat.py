"""The flat single-agent baseline.

One agent, one call, the whole task. This is the control the recursive system is
measured against, so it shares everything that isn't the architecture itself: the
same client, the same budget ledger and policy, the same journal, the same
`RunResult` shape, and the same per-call output cap.

That last one is the fairness crux. The flat agent gets the *same* `max_output_tokens`
as any single node in the tree — not the tree's total. Capping both at one call's
worth is the honest comparison: the recursive system's advantage is that it makes
many calls, and handicapping the baseline's single call would manufacture the
result we are trying to measure. It also means the flat agent typically leaves
most of the shared budget unspent, which is itself a finding rather than a bug.
"""

from __future__ import annotations

import time
import uuid

from .budget import AllocationPolicy, BudgetLedger
from .clients import BudgetedCaller, BudgetExhaustedForCall, ModelClient
from .journal import Journal
from .models import NodeIdGenerator, NodeRecord, NodeStatus, RunResult

FLAT_SYSTEM = """\
You are answering a task on your own, in a single response.

Cover everything the task asks for. If it has several parts, address each of \
them; if it asks you to compare things, actually compare them rather than \
describing each in turn. Work through it in whatever order serves the answer.

Write the answer itself. No preamble, no restatement of the task, no commentary \
on your process or your limitations. If the task is ambiguous, choose the most \
reasonable reading, answer it, and say in one line which reading you took."""


class FlatAgent:
    """Single-agent solver with the same interface as the recursive agent."""

    system = FLAT_SYSTEM

    def __init__(self, client: ModelClient, max_output_tokens: int = 4_000) -> None:
        self.client = client
        self.max_output_tokens = max_output_tokens

    def run(self, task: str, *, task_id: str = "task", budget: int = 200_000,
            run_id: str | None = None, policy: AllocationPolicy | None = None,
            journal: Journal | None = None,
            ledger: BudgetLedger | None = None) -> RunResult:
        run_id = run_id or uuid.uuid4().hex[:12]
        journal = journal if journal is not None else Journal(run_id)
        if ledger is None:
            ledger = BudgetLedger(total=budget, policy=policy, journal=journal)
        else:
            ledger.journal = ledger.journal or journal

        node_id = NodeIdGenerator().next()
        allowance = ledger.root_allowance(node_id)

        # max_depth is 0: this system cannot delegate at all.
        journal.run_started("flat", task_id, task, ledger.total, 0)
        journal.node_started(node_id, None, 0, task, allowance.limit)

        caller = BudgetedCaller(self.client, allowance, node_id, journal=journal,
                                max_output_tokens=self.max_output_tokens)

        started = time.perf_counter()
        answer: str = ""
        status: NodeStatus = "ok"
        error: str | None = None
        try:
            response = caller.call(system=self.system, prompt=f"TASK\n{task}",
                                   purpose="solve")
            answer = response.text.strip()
            if response.truncated:
                status = "partial"
            elif not answer:
                status, error = "failed", "model returned an empty answer"
        except BudgetExhaustedForCall as exc:
            status, error = "partial", str(exc)
        except Exception as exc:  # noqa: BLE001 - report it, don't crash the sweep
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started

        node = NodeRecord(
            node_id=node_id,
            parent_id=None,
            depth=0,
            task=task,
            strategy="solve",
            # The flat agent never estimates complexity or faces a choice, so
            # these say exactly that rather than mimicking a decision.
            complexity=0,
            reasoning="single agent; no decomposition was considered",
            stop_reason="single_agent",
            status=status,
            answer=answer,
            children=(),
            usage=caller.usage,
            cost_usd=caller.cost_usd,
            latency_s=caller.latency_s,
            budget_reserved=allowance.limit,
            error=error,
        )
        journal.node_completed(node)

        result = RunResult(
            run_id=run_id,
            system="flat",
            task_id=task_id,
            answer=answer,
            root_node_id=node_id,
            nodes=(node,),
            usage=caller.usage,
            cost_usd=caller.cost_usd,
            latency_s=elapsed,
            budget_total=ledger.total,
            budget_spent=ledger.spent,
            status=status,
            error=error,
        )
        journal.run_completed(result)
        return result



__all__ = ["FLAT_SYSTEM", "FlatAgent"]
