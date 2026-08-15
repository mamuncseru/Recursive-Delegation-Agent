"""The solve-or-decompose decision for a single node.

The model proposes; the guards dispose. A node decomposes only if *all* of these
hold: the model asked for it, there is depth left, it proposed at least two
subtasks, and every one of those subtasks can be funded. Whichever condition
fails is recorded as the node's `stop_reason`, because a chosen `solve` and a
forced one mean very different things when reading the final comparison.
"""

from __future__ import annotations

from typing import Any

from .budget import Allowance
from .clients import BudgetedCaller, BudgetExhaustedForCall
from .models import StopReason, SubTask, TriageDecision

MIN_SUBTASKS = 2

TRIAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "complexity": {
            "type": "integer",
            "enum": [1, 2, 3, 4, 5],
            "description": (
                "1 = one fact or one step; 3 = a few related steps; "
                "5 = several independent workstreams that must be combined."
            ),
        },
        "strategy": {
            "type": "string",
            "enum": ["solve", "decompose"],
            "description": "Answer it yourself, or split it and delegate.",
        },
        "reasoning": {
            "type": "string",
            "description": "One or two sentences on why this strategy fits.",
        },
        "subtasks": {
            "type": "array",
            "description": (
                "Empty when solving. When decomposing, 2-5 self-contained "
                "pieces that together fully cover the task."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": (
                            "The piece, written as a standalone instruction. The "
                            "agent receiving it sees nothing else."
                        ),
                    },
                    "context": {
                        "type": "string",
                        "description": "How this piece fits into the whole.",
                    },
                },
                "required": ["prompt", "context"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["complexity", "strategy", "reasoning", "subtasks"],
    "additionalProperties": False,
}

TRIAGE_SYSTEM = """\
You are triaging one task in a delegation tree. Decide whether to answer it \
yourself or split it into pieces and hand each piece to another agent.

Delegating is not free. Each sub-agent re-establishes context from its brief \
alone, and you pay to combine their answers afterwards. Split only when the \
task genuinely contains independent pieces that would each take substantial \
work — not to be thorough, and not for a task you could simply answer.

When you do split, each subtask must be self-contained: the agent receiving it \
sees only that text and never your reasoning, the original task, or its \
siblings' work. The pieces together must cover the whole task, and they must \
not overlap.

Prefer solving directly when you are near the depth limit or the remaining \
budget is tight — a complete answer written now beats a tree of sub-agents \
that runs out of tokens halfway."""


def build_triage_prompt(task: str, depth: int, max_depth: int,
                        allowance: Allowance, context: str = "") -> str:
    """The user turn for a triage call, including the limits the node faces."""
    policy = allowance.ledger.policy
    remaining = allowance.remaining
    depth_left = max_depth - depth

    lines = [f"TASK\n{task}", ""]
    if context:
        lines += [f"HOW THIS FITS INTO THE LARGER TASK\n{context}", ""]

    lines += [
        "YOUR LIMITS",
        f"- Depth: you are at level {depth} of a maximum {max_depth}.",
        (
            f"- You may still delegate {depth_left} level(s) below you."
            if depth_left > 0
            else "- You are AT the depth limit: you must answer this yourself."
        ),
        f"- Token budget for you and everything you delegate: {remaining:,}.",
        f"- Any sub-agent you create needs at least "
        f"{policy.min_child_allowance:,} tokens to be worth spawning.",
        "",
        "Decide: solve, or decompose.",
    ]
    return "\n".join(lines)


def _clamp_complexity(value: Any) -> int:
    try:
        return max(1, min(5, int(value)))
    except (TypeError, ValueError):
        return 3


def _parse_subtasks(raw: Any) -> tuple[SubTask, ...]:
    if not isinstance(raw, list):
        return ()
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt", "")).strip()
        if not prompt:
            continue
        out.append(SubTask(prompt=prompt, context=str(item.get("context", "")).strip()))
    return tuple(out)


def _solve(complexity: int, reasoning: str, stop_reason: StopReason) -> TriageDecision:
    return TriageDecision(
        strategy="solve",
        complexity=complexity,
        reasoning=reasoning,
        stop_reason=stop_reason,
    )


def triage(caller: BudgetedCaller, task: str, depth: int, max_depth: int,
           allowance: Allowance, context: str = "") -> TriageDecision:
    """Decide what this node does with `task`, after applying every guard."""

    # Guard 0: too poor to even ask. Skip the call and let the node try to
    # answer with whatever is left — asking would only make things worse.
    if not allowance.can_solve():
        return _solve(
            3,
            f"only {allowance.remaining:,} tokens left, below the "
            f"{allowance.ledger.policy.solve_floor:,}-token floor",
            "budget_exhausted",
        )

    system = TRIAGE_SYSTEM
    prompt = build_triage_prompt(task, depth, max_depth, allowance, context)

    try:
        response = caller.call(system=system, prompt=prompt, purpose="triage",
                               schema=TRIAGE_SCHEMA)
    except BudgetExhaustedForCall as exc:
        return _solve(3, f"could not afford triage: {exc}", "budget_exhausted")

    data = response.data
    if not isinstance(data, dict):
        detail = "triage response was truncated" if response.truncated \
            else "triage response was not valid JSON"
        return _solve(3, f"{detail}; answering directly", "error")

    complexity = _clamp_complexity(data.get("complexity"))
    reasoning = str(data.get("reasoning", "")).strip() or "(no reasoning given)"

    if data.get("strategy") != "decompose":
        return _solve(complexity, reasoning, "model_choice")

    subtasks = _parse_subtasks(data.get("subtasks"))

    # Guard 1: a decomposition into fewer than two pieces is pure overhead.
    if len(subtasks) < MIN_SUBTASKS:
        return _solve(
            complexity,
            f"{reasoning} (asked to decompose but produced "
            f"{len(subtasks)} usable subtask(s), so answering directly)",
            "error" if not subtasks else "model_choice",
        )

    # Guard 2: depth cap.
    if depth >= max_depth:
        return _solve(
            complexity,
            f"{reasoning} (at depth limit {max_depth}, answering directly)",
            "depth_capped",
        )

    # Guard 3: can every child be funded? All or nothing — funding a subset
    # would drop part of the task and still report success.
    if not allowance.split_for(len(subtasks)):
        return _solve(
            complexity,
            f"{reasoning} (cannot fund {len(subtasks)} sub-agents from "
            f"{allowance.remaining:,} tokens, answering directly)",
            "budget_floor",
        )

    return TriageDecision(
        strategy="decompose",
        complexity=complexity,
        reasoning=reasoning,
        stop_reason="model_choice",
        subtasks=subtasks,
    )


__all__ = [
    "MIN_SUBTASKS",
    "TRIAGE_SCHEMA",
    "TRIAGE_SYSTEM",
    "build_triage_prompt",
    "triage",
]
