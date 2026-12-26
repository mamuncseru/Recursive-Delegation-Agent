# Extending tasks & clients

Both the model layer and the benchmark suite are designed to be extended without
touching the recursive engine or the report generator.

---

## Implementing a custom `ModelClient`

`ModelClient` (`delegator/clients.py`) is a structural `typing.Protocol`. Any
object with a `model: str` attribute and two methods works with
`RecursiveDelegatingAgent`, `FlatAgent`, `Judge`, and `run_experiment`:

```python
from typing import Any
from delegator.clients import ModelResponse
from delegator.models import Usage

class MyClient:
    model = "my-model"

    def complete(
        self, *, system: str, prompt: str, max_tokens: int, purpose: str
    ) -> ModelResponse:
        ...

    def complete_structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int,
        purpose: str,
    ) -> ModelResponse:
        ...
```

Key contract details:

- `complete_structured` should parse the JSON into `ModelResponse.data` (or set
  `data=None` if the response was truncated or unparseable — `triage` and
  `Judge` handle `data=None` gracefully).
- Set `truncated=True` when the provider stops at `max_tokens`, so
  `RecursiveDelegatingAgent` and `FlatAgent` mark the node `status="partial"`.
- Return real `Usage` counts; `BudgetedCaller` bills `usage.billable_tokens`
  directly to the node's `Allowance`.

---

## Using `ScriptedClient(overrides=...)` for targeted tests

`ScriptedClient` accepts an `overrides` dictionary keyed by call `purpose`
(`"triage"`, `"solve"`, `"aggregate"`, `"judge_pairwise"`, `"judge_rubric"`).
Values can be a static `dict`/`str` or a callable taking `prompt`:

```python
from delegator.clients import ScriptedClient

client = ScriptedClient(
    overrides={
        "triage": {
            "complexity": 4,
            "strategy": "decompose",
            "reasoning": "forced split for testing",
            "subtasks": [
                {"prompt": "[c1] First piece", "context": "part 1"},
                {"prompt": "[c1] Second piece", "context": "part 2"},
            ],
        },
        "solve": lambda prompt: f"Custom leaf answer for {len(prompt)} chars",
    }
)
```

---

## Adding tasks to the benchmark

A `Task` (`delegator/tasks.py`) pairs a prompt with deterministic `Check`
predicates and a rubric for the LLM judge:

```python
from delegator.tasks import Check, Task

my_task = Task(
    id="cache_design",
    title="Design a distributed cache",
    category="design",
    complexity=3,
    prompt="Design a distributed read-through cache ...",
    rubric=(
        "Specifies an eviction policy and justifies it.",
        "Addresses cache invalidation and stampede protection.",
    ),
    checks=(
        Check("names_eviction", "mentions_any", ["lru", "lfu", "ttl"]),
        Check("handles_stampede", "mentions_any", ["stampede", "singleflight", "lock"]),
        Check("has_substance", "min_words", 250),
    ),
)
```

Supported `Check.kind` values:

| `kind` | `value` type | Passes when |
| --- | --- | --- |
| `mentions_all` | `list[str]` | Every term matches on a word-boundary prefix (`\b<term>`) |
| `mentions_any` | `list[str]` | At least one term matches on a word-boundary prefix |
| `min_words` | `int` | `len(answer.split()) >= value` |
| `max_words` | `int` | `len(answer.split()) <= value` |
| `regex` | `str` | `re.search(value, answer, re.I | re.S)` matches |
| `min_sections` | `int` | At least `value` Markdown headings, numbered items, or paragraphs |

Pass any custom list of `Task` objects directly to
`run_experiment(client_factory, tasks=[my_task, ...])`.
