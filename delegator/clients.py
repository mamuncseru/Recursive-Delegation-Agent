"""Model clients and the metering layer between them and the budget.

Two clients behind one interface:

* `AnthropicClient` — the real thing, default `claude-opus-5`, structured
  outputs for every decision step, token and cost tracking per call.
* `ScriptedClient` — deterministic and keyless, drives the entire recursion
  offline. It derives a task's complexity from the prompt (either an explicit
  `[cN]` marker or a heuristic) and decomposes into strictly simpler subtasks,
  so the recursion always terminates.

`BudgetedCaller` sits between an agent node and its client: it sizes `max_tokens`
from what the node can still afford, makes the call, charges the allowance, and
journals the result. Nothing else in the system calls a client directly.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .budget import Allowance
from .journal import Journal
from .models import Usage

DEFAULT_MODEL = "claude-opus-5"

# Purposes a call can serve. ScriptedClient dispatches on these; AnthropicClient
# only records them.
PURPOSES = ("triage", "solve", "aggregate", "judge_pairwise", "judge_rubric")


# -- pricing --------------------------------------------------------------


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + usage.cache_read_tokens * self.cache_read
            + usage.cache_write_tokens * self.cache_write
        ) / 1_000_000


PRICING: dict[str, Pricing] = {
    "claude-opus-5": Pricing(5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": Pricing(5.00, 25.00, 0.50, 6.25),
    "claude-sonnet-5": Pricing(3.00, 15.00, 0.30, 3.75),
    "claude-haiku-4-5": Pricing(1.00, 5.00, 0.10, 1.25),
    # The scripted client spends no money, but still spends budget tokens.
    "scripted": Pricing(0.0, 0.0, 0.0, 0.0),
}


def pricing_for(model: str) -> Pricing:
    """Pricing for `model`, falling back to the default model's rates."""
    return PRICING.get(model, PRICING[DEFAULT_MODEL])


def estimate_tokens(text: str) -> int:
    """Rough token count for budget sizing. Never used for billing."""
    return max(1, len(text) // 4)


# -- responses ------------------------------------------------------------


@dataclass(frozen=True)
class ModelResponse:
    text: str
    usage: Usage
    cost_usd: float
    latency_s: float
    model: str
    purpose: str
    stop_reason: str | None = None
    data: dict[str, Any] | None = None
    truncated: bool = False


class ModelClient(Protocol):  # pragma: no cover - structural type
    model: str

    def complete(self, *, system: str, prompt: str, max_tokens: int,
                 purpose: str) -> ModelResponse: ...

    def complete_structured(self, *, system: str, prompt: str,
                            schema: dict[str, Any], max_tokens: int,
                            purpose: str) -> ModelResponse: ...


# -- live client ----------------------------------------------------------


class AnthropicClient:
    """Raw Anthropic SDK, structured outputs, per-call cost tracking."""

    # Above this, non-streaming requests risk an SDK HTTP timeout.
    STREAM_THRESHOLD = 16_000

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium",
                 client: Any | None = None) -> None:
        self.model = model
        self.effort = effort
        self.pricing = pricing_for(model)
        if client is not None:
            self._client = client
        else:  # pragma: no cover - requires a live SDK/credentials
            import anthropic

            self._client = anthropic.Anthropic()

    def complete(self, *, system: str, prompt: str, max_tokens: int,
                 purpose: str) -> ModelResponse:
        return self._call(system=system, prompt=prompt, max_tokens=max_tokens,
                          purpose=purpose, schema=None)

    def complete_structured(self, *, system: str, prompt: str,
                            schema: dict[str, Any], max_tokens: int,
                            purpose: str) -> ModelResponse:
        return self._call(system=system, prompt=prompt, max_tokens=max_tokens,
                          purpose=purpose, schema=schema)

    def _call(self, *, system: str, prompt: str, max_tokens: int, purpose: str,
              schema: dict[str, Any] | None) -> ModelResponse:
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}

        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": output_config,
        }

        started = time.perf_counter()
        if max_tokens > self.STREAM_THRESHOLD:
            with self._client.messages.stream(**params) as stream:
                message = stream.get_final_message()
        else:
            message = self._client.messages.create(**params)
        latency = time.perf_counter() - started

        text = "".join(
            block.text for block in message.content
            if getattr(block, "type", None) == "text"
        )
        usage = Usage(
            input_tokens=getattr(message.usage, "input_tokens", 0) or 0,
            output_tokens=getattr(message.usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(message.usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(
                message.usage, "cache_creation_input_tokens", 0) or 0,
        )
        stop_reason = getattr(message, "stop_reason", None)

        data = None
        if schema is not None and text.strip():
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                # A truncated structured response is a budget symptom, not a
                # crash — the caller decides what to do with `data is None`.
                data = None

        return ModelResponse(
            text=text,
            usage=usage,
            cost_usd=self.pricing.cost(usage),
            latency_s=latency,
            model=self.model,
            purpose=purpose,
            stop_reason=stop_reason,
            data=data,
            truncated=stop_reason == "max_tokens",
        )


# -- scripted client ------------------------------------------------------

_COMPLEXITY_MARKER = re.compile(r"\[c([1-5])\]")

# Words that signal a task has several independent parts.
_SPLIT_SIGNALS = (
    " and ", " then ", "compare", "contrast", "as well as", "also",
    "in addition", "plus", "along with",
)


def scripted_complexity(prompt: str) -> int:
    """Complexity 1-5 for a prompt, without a model.

    An explicit `[cN]` marker wins — tests use it to force an exact tree shape.
    Otherwise it is a crude count of how many distinct things the prompt asks
    for, which is enough to make the offline suite exercise every branch.
    """
    marker = _COMPLEXITY_MARKER.search(prompt)
    if marker:
        return int(marker.group(1))

    lowered = prompt.lower()
    signals = sum(lowered.count(s) for s in _SPLIT_SIGNALS)
    numbered = len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*])\s+", prompt))
    questions = prompt.count("?")
    score = 1 + signals + numbered + max(0, questions - 1)
    if len(prompt) > 400:
        score += 1
    return max(1, min(5, score))


def strip_marker(prompt: str) -> str:
    return _COMPLEXITY_MARKER.sub("", prompt).strip()


def _digest(text: str, length: int = 8) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _task_from_prompt(text: str) -> str:
    """Pull the task out of an agent prompt.

    Agent prompts are `TASK\\n<the task>\\n\\n<OTHER SECTION>…`. Without this the
    scripted client would treat the whole prompt as the task and every level of
    recursion would nest the previous level's headers inside the next subtask.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() in ("TASK", "ORIGINAL TASK"):
            body = []
            for follow in lines[i + 1:]:
                if not follow.strip():
                    break
                body.append(follow.strip())
            if body:
                return " ".join(body)
    return _first_content_line(text, limit=200)


def _first_content_line(text: str, limit: int = 120) -> str:
    """First real line of a prompt, skipping the ALL-CAPS section headers.

    Agent prompts are laid out as `ORIGINAL TASK\\n<the task>`, so naively taking
    line one would make every scripted answer read "covering: ORIGINAL TASK".
    """
    for line in text.splitlines():
        line = line.strip()
        if not line or (line.isupper() and len(line.split()) <= 8):
            continue
        return line[:limit]
    return "(empty)"


@dataclass
class ScriptedClient:
    """Deterministic, keyless client that drives the whole recursion offline.

    Decomposition always yields subtasks marked one complexity level lower than
    their parent, so recursion terminates at `[c2]` regardless of depth caps.
    """

    model: str = "scripted"
    decompose_at: int = 3          # complexity >= this decomposes
    max_subtasks: int = 4
    calls: list[dict[str, Any]] = field(default_factory=list)
    # Optional overrides keyed by purpose, for tests that need an exact answer.
    overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pricing = pricing_for(self.model)

    # -- interface ---------------------------------------------------------

    def complete(self, *, system: str, prompt: str, max_tokens: int,
                 purpose: str) -> ModelResponse:
        text = self._text_for(purpose, prompt)
        return self._respond(system, prompt, text, purpose, max_tokens, data=None)

    def complete_structured(self, *, system: str, prompt: str,
                            schema: dict[str, Any], max_tokens: int,
                            purpose: str) -> ModelResponse:
        data = self._data_for(purpose, prompt)
        return self._respond(system, prompt, json.dumps(data), purpose, max_tokens,
                             data=data)

    # -- behaviour ---------------------------------------------------------

    def _data_for(self, purpose: str, prompt: str) -> dict[str, Any]:
        override = self.overrides.get(purpose)
        if callable(override):
            return override(prompt)
        if isinstance(override, dict):
            return override

        if purpose == "triage":
            return self._triage(prompt)
        if purpose == "judge_pairwise":
            return self._judge_pairwise(prompt)
        if purpose == "judge_rubric":
            return self._judge_rubric(prompt)
        return {"text": self._text_for(purpose, prompt)}

    def _triage(self, prompt: str) -> dict[str, Any]:
        complexity = scripted_complexity(prompt)
        if complexity < self.decompose_at:
            return {
                "complexity": complexity,
                "strategy": "solve",
                "reasoning": f"complexity {complexity} is a single step",
                "subtasks": [],
            }

        n = min(self.max_subtasks, max(2, complexity - 1))
        base = strip_marker(_task_from_prompt(prompt))
        child_level = complexity - 1
        subtasks = [
            {
                "prompt": f"[c{child_level}] Part {i + 1} of {n}: {base}",
                "context": f"one of {n} parts of a complexity-{complexity} task",
            }
            for i in range(n)
        ]
        return {
            "complexity": complexity,
            "strategy": "decompose",
            "reasoning": f"complexity {complexity} splits into {n} parts",
            "subtasks": subtasks,
        }

    def _judge_pairwise(self, prompt: str) -> dict[str, Any]:
        """A deliberately *neutral* scripted verdict.

        It would be easy to make the offline judge prefer whichever answer is
        longer — which is always the recursive one — and the offline report
        would then show a confident, entirely manufactured win. Keying off a
        content hash instead means offline verdicts are noise, which is the
        honest thing for a simulation to produce: it exercises the tie and
        position-bias machinery without inventing a finding.
        """
        roll = int(_digest(prompt, 4), 16) % 5
        winner = ("A", "B", "tie", "A", "B")[roll]
        return {
            "winner": winner,
            "margin": ("slight", "clear", "none", "decisive", "slight")[roll],
            "reasoning": (
                f"scripted verdict {_digest(prompt)} — offline judging is a "
                "simulation and carries no information about quality"
            ),
        }

    def _judge_rubric(self, prompt: str) -> dict[str, Any]:
        """Scripted per-criterion scoring, neutral for the same reason."""
        criteria = [
            line.strip()[3:].strip()
            for line in prompt.splitlines()
            if re.match(r"^\s*\d+\.\s+\S", line)
        ] or ["(no criteria parsed)"]

        entries = []
        for i, criterion in enumerate(criteria):
            met = int(_digest(f"{prompt}:{i}", 3), 16) % 2 == 0
            entries.append({
                "criterion": criterion,
                "met": met,
                "note": f"scripted check {_digest(criterion, 4)}",
            })
        met_count = sum(1 for e in entries if e["met"])
        overall = 1 + round(4 * met_count / len(entries))
        return {
            "criteria": entries,
            "overall": max(1, min(5, overall)),
            "reasoning": "scripted rubric scoring; not a quality measurement",
        }

    def _text_for(self, purpose: str, prompt: str) -> str:
        override = self.overrides.get(purpose)
        if callable(override):
            return str(override(prompt))
        if isinstance(override, str):
            return override

        head = _first_content_line(strip_marker(_task_from_prompt(prompt)))
        if purpose == "aggregate":
            return f"Combined answer [{_digest(prompt)}] covering: {head}"
        return f"Answer [{_digest(prompt)}] to: {head}"

    def _respond(self, system: str, prompt: str, text: str, purpose: str,
                 max_tokens: int, data: dict[str, Any] | None) -> ModelResponse:
        started = time.perf_counter()
        input_tokens = estimate_tokens(system) + estimate_tokens(prompt)
        output_tokens = min(estimate_tokens(text), max_tokens)
        truncated = estimate_tokens(text) > max_tokens
        usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)

        self.calls.append(
            {"purpose": purpose, "prompt": prompt, "max_tokens": max_tokens}
        )
        return ModelResponse(
            text=text,
            usage=usage,
            cost_usd=self.pricing.cost(usage),
            latency_s=time.perf_counter() - started,
            model=self.model,
            purpose=purpose,
            stop_reason="max_tokens" if truncated else "end_turn",
            data=data,
            truncated=truncated,
        )


# -- metering -------------------------------------------------------------


class BudgetExhaustedForCall(RuntimeError):
    """The node cannot afford even a floor-sized call."""


class BudgetedCaller:
    """Makes every model call on behalf of one node, against its allowance.

    `max_tokens` is sized from what the node can still afford rather than from a
    fixed constant, so a node deep in a spent tree writes a shorter answer
    instead of blowing through the pool.
    """

    def __init__(self, client: ModelClient, allowance: Allowance, node_id: str,
                 journal: Journal | None = None,
                 max_output_tokens: int = 4_000) -> None:
        self.client = client
        self.allowance = allowance
        self.node_id = node_id
        self.journal = journal
        self.max_output_tokens = max_output_tokens
        # This node's own spend, so a NodeRecord can report what it cost
        # separately from what its children cost.
        self.usage = Usage.zero()
        self.cost_usd = 0.0
        self.latency_s = 0.0
        self.call_count = 0

    def budget_for(self, system: str, prompt: str) -> int:
        """How many output tokens this node can afford for one call.

        The prompt has to be paid for too, so it comes off the top.
        """
        prompt_cost = estimate_tokens(system) + estimate_tokens(prompt)
        affordable = self.allowance.remaining - prompt_cost
        return min(self.max_output_tokens, affordable)

    def call(self, *, system: str, prompt: str, purpose: str,
             schema: dict[str, Any] | None = None,
             max_tokens: int | None = None) -> ModelResponse:
        if max_tokens is None:
            max_tokens = self.budget_for(system, prompt)
        floor = self.allowance.ledger.policy.solve_floor
        if max_tokens < 1:
            raise BudgetExhaustedForCall(
                f"{self.node_id} cannot afford a {purpose} call "
                f"(remaining {self.allowance.remaining}, floor {floor})"
            )

        if schema is None:
            response = self.client.complete(
                system=system, prompt=prompt, max_tokens=max_tokens, purpose=purpose)
        else:
            response = self.client.complete_structured(
                system=system, prompt=prompt, schema=schema,
                max_tokens=max_tokens, purpose=purpose)

        self.allowance.charge(response.usage)
        self.usage = self.usage + response.usage
        self.cost_usd += response.cost_usd
        self.latency_s += response.latency_s
        self.call_count += 1
        if self.journal is not None:
            self.journal.model_call(
                self.node_id, purpose, response.usage, response.cost_usd,
                response.latency_s,
            )
        return response


__all__ = [
    "AnthropicClient",
    "BudgetedCaller",
    "BudgetExhaustedForCall",
    "DEFAULT_MODEL",
    "ModelClient",
    "ModelResponse",
    "PRICING",
    "Pricing",
    "PURPOSES",
    "ScriptedClient",
    "estimate_tokens",
    "pricing_for",
    "scripted_complexity",
    "strip_marker",
]
