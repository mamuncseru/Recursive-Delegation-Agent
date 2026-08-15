"""Quality scoring: blind pairwise comparison and per-rubric scoring.

Two independent judgements per task:

* **Pairwise** — the judge sees two anonymous answers and picks one. Run twice
  with the order swapped, because LLM judges have a position bias; a verdict
  that flips when the answers swap places is recorded as inconsistent rather
  than quietly counted for whoever happened to go second.
* **Rubric** — each answer scored against the task's own criteria, independently
  of the other. This catches the case where both answers are poor and pairwise
  only tells you which was less bad.

The judge draws on its **own** budget ledger, never the one the systems under
test share. Evaluation cost is not the cost of the thing being evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .budget import AllocationPolicy, BudgetLedger
from .clients import BudgetedCaller, BudgetExhaustedForCall, ModelClient
from .models import Usage
from .tasks import Task

Winner = Literal["A", "B", "tie"]
SystemLabel = Literal["recursive", "flat", "tie"]

PAIRWISE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "winner": {
            "type": "string",
            "enum": ["A", "B", "tie"],
            "description": "Which answer better fulfils the task. 'tie' only if "
                           "they are genuinely equivalent in quality.",
        },
        "margin": {
            "type": "string",
            "enum": ["decisive", "clear", "slight", "none"],
            "description": "How large the quality gap is.",
        },
        "reasoning": {
            "type": "string",
            "description": "Two or three sentences citing specifics from the "
                           "answers, not general praise.",
        },
    },
    "required": ["winner", "margin", "reasoning"],
    "additionalProperties": False,
}

RUBRIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "criteria": {
            "type": "array",
            "description": "One entry per rubric criterion, in the order given.",
            "items": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string"},
                    "met": {"type": "boolean"},
                    "note": {
                        "type": "string",
                        "description": "One line of evidence for the verdict.",
                    },
                },
                "required": ["criterion", "met", "note"],
                "additionalProperties": False,
            },
        },
        "overall": {
            "type": "integer",
            "enum": [1, 2, 3, 4, 5],
            "description": "1 = does not answer the task; 3 = adequate; "
                           "5 = could not reasonably be improved.",
        },
        "reasoning": {"type": "string"},
    },
    "required": ["criteria", "overall", "reasoning"],
    "additionalProperties": False,
}

PAIRWISE_SYSTEM = """\
You are judging which of two answers better fulfils a task.

You do not know who wrote either answer, and you must not speculate. Judge only \
what is on the page: does it do what the task asked, is it correct, is it \
usable by the person who asked?

Length is not quality. A longer answer that pads, repeats, or restates the task \
is worse than a shorter one that answers it. Structure is not quality either — \
headings around thin content do not make it substantial. Equally, do not \
penalise an answer for being thorough when the task asked for many things.

Call a tie only when the two are genuinely equivalent, not to avoid deciding."""

RUBRIC_SYSTEM = """\
You are scoring one answer against a task's criteria.

Judge each criterion independently and strictly: met or not met, with one line \
of evidence from the answer. A criterion is met only if the answer actually \
does the thing — not if it mentions it, gestures at it, or promises it.

Then give an overall score from 1 to 5 for how well the answer serves the person \
who asked. The overall score is a judgement, not an average of the criteria."""


@dataclass(frozen=True)
class Verdict:
    """One pairwise judgement, in terms of the labels as presented."""

    winner: Winner
    margin: str
    reasoning: str
    # Which system was shown as "A" in this presentation.
    a_was: str

    @property
    def winning_system(self) -> SystemLabel:
        if self.winner == "tie":
            return "tie"
        return self.a_was if self.winner == "A" else _other(self.a_was)  # type: ignore[return-value]


def _other(system: str) -> str:
    return "flat" if system == "recursive" else "recursive"


@dataclass(frozen=True)
class PairwiseResult:
    """Both orderings of one comparison, with position bias made visible."""

    task_id: str
    verdicts: tuple[Verdict, ...]
    usage: Usage
    cost_usd: float
    error: str | None = None

    @property
    def winners(self) -> tuple[SystemLabel, ...]:
        return tuple(v.winning_system for v in self.verdicts)

    @property
    def consistent(self) -> bool:
        """Did the judge reach the same verdict with the order swapped?"""
        return len(set(self.winners)) == 1 and len(self.verdicts) > 1

    @property
    def outcome(self) -> SystemLabel:
        """The task-level result: a win needs both orderings to agree."""
        winners = self.winners
        if not winners:
            return "tie"
        if len(set(winners)) == 1:
            return winners[0]
        return "tie"  # the judge contradicted itself; not a win for anyone

    def score_for(self, system: str) -> float:
        """1.0 for a consistent win, 0.5 for a tie or a split, 0.0 for a loss."""
        outcome = self.outcome
        if outcome == "tie":
            return 0.5
        return 1.0 if outcome == system else 0.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PairwiseResult":
        return cls(
            task_id=d["task_id"],
            verdicts=tuple(
                Verdict(v["winner"], v.get("margin", ""), v.get("reasoning", ""),
                        v["a_was"])
                for v in d.get("verdicts", [])
            ),
            usage=Usage(**d.get("usage", {})),
            cost_usd=d.get("cost_usd", 0.0),
            error=d.get("error"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "verdicts": [
                {"winner": v.winner, "margin": v.margin, "reasoning": v.reasoning,
                 "a_was": v.a_was, "winning_system": v.winning_system}
                for v in self.verdicts
            ],
            "winners": list(self.winners),
            "consistent": self.consistent,
            "outcome": self.outcome,
            "usage": self.usage.to_dict(),
            "cost_usd": self.cost_usd,
            "error": self.error,
        }


@dataclass(frozen=True)
class RubricScore:
    task_id: str
    system: str
    criteria: tuple[tuple[str, bool, str], ...]
    overall: int
    reasoning: str
    usage: Usage
    cost_usd: float
    error: str | None = None

    @property
    def met_fraction(self) -> float:
        if not self.criteria:
            return 0.0
        return sum(1 for _, met, _ in self.criteria if met) / len(self.criteria)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RubricScore":
        return cls(
            task_id=d["task_id"],
            system=d["system"],
            criteria=tuple(
                (c.get("criterion", ""), bool(c.get("met")), c.get("note", ""))
                for c in d.get("criteria", [])
            ),
            overall=d.get("overall", 0),
            reasoning=d.get("reasoning", ""),
            usage=Usage(**d.get("usage", {})),
            cost_usd=d.get("cost_usd", 0.0),
            error=d.get("error"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "system": self.system,
            "criteria": [
                {"criterion": c, "met": m, "note": n} for c, m, n in self.criteria
            ],
            "overall": self.overall,
            "met_fraction": self.met_fraction,
            "reasoning": self.reasoning,
            "usage": self.usage.to_dict(),
            "cost_usd": self.cost_usd,
            "error": self.error,
        }


class Judge:
    """Scores answers. Owns its own budget so evaluation never bills the run."""

    def __init__(self, client: ModelClient, budget: int = 400_000,
                 max_output_tokens: int = 2_000) -> None:
        self.client = client
        self.max_output_tokens = max_output_tokens
        policy = AllocationPolicy(solve_floor=200, min_child_allowance=200)
        self._ledger = BudgetLedger(total=budget, policy=policy)
        self._allowance = self._ledger.root_allowance("judge")

    @property
    def spent(self) -> int:
        return self._ledger.spent

    def _caller(self, node_id: str) -> BudgetedCaller:
        return BudgetedCaller(self.client, self._allowance, node_id,
                              max_output_tokens=self.max_output_tokens)

    # -- pairwise ----------------------------------------------------------

    def compare(self, task: Task, recursive_answer: str,
                flat_answer: str) -> PairwiseResult:
        """Judge both orderings and report whether they agreed."""
        verdicts: list[Verdict] = []
        usage = Usage.zero()
        cost = 0.0
        error = None

        # Present each system first exactly once.
        for a_system, a_text, b_text in (
            ("recursive", recursive_answer, flat_answer),
            ("flat", flat_answer, recursive_answer),
        ):
            caller = self._caller(f"judge:{task.id}:{a_system}-first")
            prompt = _pairwise_prompt(task, a_text, b_text)
            try:
                response = caller.call(system=PAIRWISE_SYSTEM, prompt=prompt,
                                       purpose="judge_pairwise",
                                       schema=PAIRWISE_SCHEMA)
            except BudgetExhaustedForCall as exc:
                error = f"judge out of budget: {exc}"
                break
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                break

            usage = usage + response.usage
            cost += response.cost_usd
            data = response.data
            if not isinstance(data, dict) or data.get("winner") not in ("A", "B", "tie"):
                error = "judge returned an unusable verdict"
                continue
            verdicts.append(Verdict(
                winner=data["winner"],
                margin=str(data.get("margin", "")),
                reasoning=str(data.get("reasoning", "")),
                a_was=a_system,
            ))

        return PairwiseResult(task.id, tuple(verdicts), usage, cost, error)

    # -- rubric ------------------------------------------------------------

    def score(self, task: Task, system: str, answer: str) -> RubricScore:
        caller = self._caller(f"judge:{task.id}:{system}")
        prompt = _rubric_prompt(task, answer)
        try:
            response = caller.call(system=RUBRIC_SYSTEM, prompt=prompt,
                                   purpose="judge_rubric", schema=RUBRIC_SCHEMA)
        except BudgetExhaustedForCall as exc:
            return RubricScore(task.id, system, (), 0, "", Usage.zero(), 0.0,
                               f"judge out of budget: {exc}")
        except Exception as exc:  # noqa: BLE001
            return RubricScore(task.id, system, (), 0, "", Usage.zero(), 0.0,
                               f"{type(exc).__name__}: {exc}")

        data = response.data
        if not isinstance(data, dict):
            return RubricScore(task.id, system, (), 0, "", response.usage,
                               response.cost_usd, "judge returned unusable JSON")

        criteria = tuple(
            (str(item.get("criterion", "")), bool(item.get("met")),
             str(item.get("note", "")))
            for item in data.get("criteria", [])
            if isinstance(item, dict)
        )
        overall = data.get("overall")
        overall = overall if isinstance(overall, int) and 1 <= overall <= 5 else 0
        return RubricScore(
            task_id=task.id, system=system, criteria=criteria, overall=overall,
            reasoning=str(data.get("reasoning", "")), usage=response.usage,
            cost_usd=response.cost_usd,
        )


def _pairwise_prompt(task: Task, a_text: str, b_text: str) -> str:
    criteria = "\n".join(f"- {c}" for c in task.rubric)
    return (
        f"TASK GIVEN TO BOTH\n{task.prompt}\n\n"
        f"WHAT A GOOD ANSWER DOES\n{criteria}\n\n"
        f"ANSWER A\n{a_text or '(empty)'}\n\n"
        f"ANSWER B\n{b_text or '(empty)'}\n\n"
        "Which answer better fulfils the task?"
    )


def _rubric_prompt(task: Task, answer: str) -> str:
    criteria = "\n".join(f"{i}. {c}" for i, c in enumerate(task.rubric, 1))
    return (
        f"TASK\n{task.prompt}\n\n"
        f"CRITERIA\n{criteria}\n\n"
        f"ANSWER\n{answer or '(empty)'}\n\n"
        "Score the answer against each criterion, then overall."
    )


__all__ = [
    "Judge",
    "PAIRWISE_SCHEMA",
    "PAIRWISE_SYSTEM",
    "PairwiseResult",
    "RUBRIC_SCHEMA",
    "RUBRIC_SYSTEM",
    "RubricScore",
    "Verdict",
]
