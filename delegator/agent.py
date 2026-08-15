"""The recursive self-delegating agent.

One function, applied to itself: a node triages its task, then either answers it
or splits it, reserves a slice of the shared budget per piece, runs a child agent
on each, and combines what comes back. Every child faces the same decision.

Degradation is explicit at every step. A node that cannot afford to delegate
solves instead; one that cannot afford to solve returns an empty answer marked
`partial`; a parent that cannot afford to aggregate falls back to stitching its
children's answers together rather than losing them. Nothing is silently dropped.
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .budget import AllocationPolicy, Allowance, BudgetLedger
from .clients import BudgetedCaller, BudgetExhaustedForCall, ModelClient
from .journal import Journal
from .models import (
    NodeIdGenerator,
    NodeRecord,
    NodeStatus,
    RunResult,
    SubTask,
    TriageDecision,
    Usage,
)
from .triage import triage

SOLVE_SYSTEM = """\
You are one agent in a delegation tree, working on one task.

You see only your own brief. You have no access to the original request that \
produced it, to your sibling agents' work, or to any earlier conversation — so \
answer the task in front of you completely and on its own terms.

Write the answer itself. No preamble, no restatement of the task, no commentary \
on your process or your limitations. If the brief is ambiguous, choose the most \
reasonable reading, answer it, and say in one line which reading you took."""

AGGREGATE_SYSTEM = """\
You split a task among several agents and their answers have come back. Produce \
the single answer to the original task.

Combine the material: resolve overlaps, reconcile contradictions, put things in \
a sensible order, and fill obvious gaps between the pieces. The result must read \
as one coherent answer written by one author.

Never mention the delegation. No "Agent 1 found", no "the first section says", \
no notes about how the work was divided. The reader asked a question and wants \
an answer, not an account of how it was produced. If a piece is missing or \
empty, write around it and note the gap in one line at the end."""


@dataclass(frozen=True)
class AgentConfig:
    """Knobs for one recursive run."""

    max_depth: int = 3
    # Sequential by default so a run is reproducible and the latency figure is
    # an honest worst case. Parallel children are faster but interleave spend.
    parallel_children: bool = False
    max_workers: int = 4
    max_output_tokens: int = 4_000


@dataclass
class _Outcome:
    """What one node hands back to its parent."""

    node: NodeRecord
    descendants: list[NodeRecord] = field(default_factory=list)

    @property
    def all_nodes(self) -> list[NodeRecord]:
        return [self.node, *self.descendants]


def _combine(own: NodeStatus, children: list[NodeStatus]) -> NodeStatus:
    """A node's status, given its own outcome and its children's.

    Only the node's *own* step can fail it — `failed` means "produced nothing
    usable". A failed child degrades the parent to `partial`: the parent still
    answered, just with a hole in it. Collapsing those two cases would make a
    tree that lost one leaf indistinguishable from one that lost everything.
    """
    if own == "failed":
        return "failed"
    if own == "partial" or any(status != "ok" for status in children):
        return "partial"
    return "ok"


class RecursiveDelegatingAgent:
    """Runs a task through the delegation tree and returns the root answer."""

    def __init__(self, client: ModelClient, config: AgentConfig | None = None) -> None:
        self.client = client
        self.config = config or AgentConfig()

    # -- entry point -------------------------------------------------------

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

        ids = NodeIdGenerator()
        root_id = ids.next()
        root_allowance = ledger.root_allowance(root_id)

        journal.run_started("recursive", task_id, task, ledger.total,
                            self.config.max_depth)
        started = time.perf_counter()
        outcome = self._run_node(
            task=task, depth=0, allowance=root_allowance, node_id=root_id,
            parent_id=None, context="", ids=ids, journal=journal,
        )
        elapsed = time.perf_counter() - started

        nodes = tuple(outcome.all_nodes)
        result = RunResult(
            run_id=run_id,
            system="recursive",
            task_id=task_id,
            answer=outcome.node.answer,
            root_node_id=root_id,
            nodes=nodes,
            usage=sum((n.usage for n in nodes), Usage.zero()),
            cost_usd=sum(n.cost_usd for n in nodes),
            latency_s=elapsed,
            budget_total=ledger.total,
            budget_spent=ledger.spent,
            status=outcome.node.status,
            error=outcome.node.error,
        )
        journal.run_completed(result)
        return result

    # -- one node ----------------------------------------------------------

    def _run_node(self, *, task: str, depth: int, allowance: Allowance,
                  node_id: str, parent_id: str | None, context: str,
                  ids: NodeIdGenerator, journal: Journal) -> _Outcome:
        journal.node_started(node_id, parent_id, depth, task, allowance.limit)
        caller = BudgetedCaller(
            self.client, allowance, node_id, journal=journal,
            max_output_tokens=self.config.max_output_tokens,
        )

        decision = triage(caller, task, depth, self.config.max_depth, allowance,
                          context)
        journal.node_decided(node_id, decision)

        if decision.strategy == "solve":
            outcome = self._solve(
                task=task, context=context, decision=decision, caller=caller,
                node_id=node_id, parent_id=parent_id, depth=depth,
                allowance=allowance,
            )
        else:
            outcome = self._decompose(
                task=task, context=context, decision=decision, caller=caller,
                node_id=node_id, parent_id=parent_id, depth=depth,
                allowance=allowance, ids=ids, journal=journal,
            )

        journal.node_completed(outcome.node)
        return outcome

    # -- leaf --------------------------------------------------------------

    def _solve(self, *, task: str, context: str, decision: TriageDecision,
               caller: BudgetedCaller, node_id: str, parent_id: str | None,
               depth: int, allowance: Allowance) -> _Outcome:
        prompt = f"TASK\n{task}"
        if context:
            prompt += f"\n\nHOW THIS FITS INTO THE LARGER TASK\n{context}"

        answer, status, error = "", "ok", None
        try:
            response = caller.call(system=SOLVE_SYSTEM, prompt=prompt, purpose="solve")
            answer = response.text.strip()
            if response.truncated:
                status = "partial"
            elif not answer:
                status, error = "failed", "model returned an empty answer"
        except BudgetExhaustedForCall as exc:
            status, error = "partial", str(exc)
        except Exception as exc:  # noqa: BLE001 - one bad node must not kill the tree
            status, error = "failed", f"{type(exc).__name__}: {exc}"

        return _Outcome(self._record(
            node_id=node_id, parent_id=parent_id, depth=depth, task=task,
            decision=decision, status=status, answer=answer, caller=caller,
            allowance=allowance, error=error,
        ))

    # -- internal node -----------------------------------------------------

    def _decompose(self, *, task: str, context: str, decision: TriageDecision,
                   caller: BudgetedCaller, node_id: str, parent_id: str | None,
                   depth: int, allowance: Allowance, ids: NodeIdGenerator,
                   journal: Journal) -> _Outcome:
        subtasks = decision.subtasks
        allocations = allowance.split_for(len(subtasks))
        if not allocations:
            # Triage cleared the funding check, but a concurrent sibling may
            # have moved the numbers since. Fall back rather than underfund.
            return self._solve(
                task=task, context=context,
                decision=TriageDecision(
                    strategy="solve", complexity=decision.complexity,
                    reasoning=f"{decision.reasoning} (funding lapsed before spawn)",
                    stop_reason="budget_floor",
                ),
                caller=caller, node_id=node_id, parent_id=parent_id, depth=depth,
                allowance=allowance,
            )

        # Reserve every child up front: the slices leave the parent's pool now,
        # so no child can spend what a sibling was promised.
        reserved: list[tuple[str, SubTask, Allowance]] = []
        for subtask, amount in zip(subtasks, allocations):
            child_id = ids.next()
            child_allowance = allowance.reserve(child_id, amount)
            journal.subtask_spawned(node_id, child_id, subtask, amount)
            reserved.append((child_id, subtask, child_allowance))

        def run_child(item: tuple[str, SubTask, Allowance]) -> _Outcome:
            child_id, subtask, child_allowance = item
            return self._run_node(
                task=subtask.prompt, depth=depth + 1, allowance=child_allowance,
                node_id=child_id, parent_id=node_id, context=subtask.context,
                ids=ids, journal=journal,
            )

        if self.config.parallel_children and len(reserved) > 1:
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
                child_outcomes = list(pool.map(run_child, reserved))
        else:
            child_outcomes = [run_child(item) for item in reserved]

        # Refund whatever the children did not spend, so the aggregation call
        # below can use it.
        for _, _, child_allowance in reserved:
            allowance.release(child_allowance)

        answer, status, error = self._aggregate(
            task=task, context=context, subtasks=subtasks,
            child_outcomes=child_outcomes, caller=caller,
        )
        status = _combine(status, [o.node.status for o in child_outcomes])

        descendants: list[NodeRecord] = []
        for outcome in child_outcomes:
            descendants.extend(outcome.all_nodes)

        node = self._record(
            node_id=node_id, parent_id=parent_id, depth=depth, task=task,
            decision=decision, status=status, answer=answer, caller=caller,
            allowance=allowance, error=error,
            children=tuple(o.node.node_id for o in child_outcomes),
        )
        return _Outcome(node, descendants)

    def _aggregate(self, *, task: str, context: str, subtasks: tuple[SubTask, ...],
                   child_outcomes: list[_Outcome], caller: BudgetedCaller,
                   ) -> tuple[str, NodeStatus, str | None]:
        parts = []
        for i, (subtask, outcome) in enumerate(zip(subtasks, child_outcomes), start=1):
            body = outcome.node.answer.strip() or "(this piece produced no answer)"
            parts.append(f"--- PIECE {i}: {subtask.prompt}\n{body}")
        gathered = "\n\n".join(parts)

        if all(not o.node.answer.strip() for o in child_outcomes):
            return "", "failed", "every sub-agent returned an empty answer"

        prompt = f"ORIGINAL TASK\n{task}\n\n"
        if context:
            prompt += f"HOW THIS FITS INTO THE LARGER TASK\n{context}\n\n"
        prompt += f"ANSWERS FROM THE PIECES\n{gathered}\n\nWrite the single answer."

        try:
            response = caller.call(system=AGGREGATE_SYSTEM, prompt=prompt,
                                   purpose="aggregate")
            answer = response.text.strip()
            if not answer:
                return self._stitch(child_outcomes), "partial", \
                    "aggregation returned nothing; pieces stitched instead"
            return answer, ("partial" if response.truncated else "ok"), None
        except BudgetExhaustedForCall as exc:
            # Losing every child's work because the parent went a few hundred
            # tokens short would be the worst possible failure mode.
            return self._stitch(child_outcomes), "partial", \
                f"could not afford aggregation, pieces stitched instead: {exc}"
        except Exception as exc:  # noqa: BLE001
            return self._stitch(child_outcomes), "partial", \
                f"aggregation failed ({type(exc).__name__}: {exc}); pieces stitched"

    @staticmethod
    def _stitch(child_outcomes: list[_Outcome]) -> str:
        return "\n\n".join(
            o.node.answer.strip() for o in child_outcomes if o.node.answer.strip()
        )

    # -- record ------------------------------------------------------------

    @staticmethod
    def _record(*, node_id: str, parent_id: str | None, depth: int, task: str,
                decision: TriageDecision, status: NodeStatus, answer: str,
                caller: BudgetedCaller, allowance: Allowance,
                error: str | None = None,
                children: tuple[str, ...] = ()) -> NodeRecord:
        return NodeRecord(
            node_id=node_id,
            parent_id=parent_id,
            depth=depth,
            task=task,
            strategy=decision.strategy,
            complexity=decision.complexity,
            reasoning=decision.reasoning,
            stop_reason=decision.stop_reason,
            status=status,
            answer=answer,
            children=children,
            usage=caller.usage,
            cost_usd=caller.cost_usd,
            latency_s=caller.latency_s,
            budget_reserved=allowance.limit,
            error=error,
        )


__all__ = [
    "AGGREGATE_SYSTEM",
    "AgentConfig",
    "RecursiveDelegatingAgent",
    "SOLVE_SYSTEM",
]
