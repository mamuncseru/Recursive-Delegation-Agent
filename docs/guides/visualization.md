# Visualization & event journal

Every run produces two complementary artifacts: a **delegation tree** for
inspecting structure and spend, and an **append-only JSONL journal** for
replaying the exact sequence of events.

---

## Delegation trees (`delegator/tree.py`)

`DelegationTree.from_result(result)` wraps a `RunResult` and provides:

- Traversal: `walk()`, `children(node_id)`, `leaves()`.
- Derived metrics: `subtree_usage()`, `subtree_cost()`, `subtree_size()`, and
  `stats()` (`TreeStats`: `node_count`, `leaf_count`, `max_depth`,
  `branching_factor`, `tokens`, `cost_usd`, `by_category`, `by_stop_reason`).

### Terminal rendering (`render_ascii` & `render_summary`)

`python -m delegator show results/<run_id> <task>` prints `render_summary`
followed by `render_ascii`:

- Each node displays its ID (`n0`, `n1`, …), `[strategy/stop_reason]`, and a
  status suffix when not `ok` (`~partial` or `!failed`).
- Beneath each node are its **own** tokens, **subtree** tokens, and **reserved
  budget**, plus a wrapped preview of its task (omitted with `--no-tasks`).

### Standalone HTML (`render_html`)

`render_html(result, tree, title=...)` produces a single self-contained HTML
file with zero external dependencies:

- **Layout:** left-to-right tidy tree where column = depth, row = leaf order,
  and node circle area is proportional to `own` billable tokens (floored at an
  8 px radius).
- **Validated categorical palette:** hue encodes one variable only — what the
  node decided — using three hues checked for all-pairs separation in both light
  and dark modes, plus a reserved error colour:

| Category | Meaning | Light hex | Dark hex |
| --- | --- | --- | --- |
| `delegated` | Split the task and spawned sub-agents | `#2a78d6` | `#3987e5` |
| `answered` | Judged the task small enough to answer itself | `#1baf7a` | `#199e70` |
| `forced` | Wanted to delegate; depth cap or budget said no | `#eb6834` | `#d95926` |
| `error` | Node failed (`status == "failed"`) | `#d03b3b` | `#d03b3b` |

- **Non-colour status encoding:** `partial` and `failed` nodes carry a dashed
  ring and written label so status is never conveyed by colour alone.
- **Interactive features:** light/dark theme toggle, hover/click inspection
  showing the node's task, reasoning, spend, and answer, plus a sortable table
  view of every node.

---

## Append-only JSONL journal (`delegator/journal.py`)

`Journal` writes newline-delimited JSON events as the run executes (flushing on
every write) so an interrupted run still leaves a reconstructible trace.

Events emitted during a run:

| Event | Key fields |
| --- | --- |
| `run_started` | `system`, `task_id`, `task`, `budget_total`, `max_depth` |
| `node_started` | `node_id`, `parent_id`, `depth`, `task`, `budget_reserved` |
| `node_decided` | `node_id`, `strategy`, `complexity`, `stop_reason`, `was_forced`, `subtasks` |
| `subtask_spawned` | `parent_id`, `child_id`, `subtask`, `allocation` |
| `model_call` | `node_id`, `purpose`, `usage`, `cost_usd`, `latency_s` |
| `budget_reserved` / `budget_charged` / `budget_released` | `node_id`, `amount`, `remaining` |
| `node_completed` | Full serialized `NodeRecord` |
| `run_completed` | `status`, `node_count`, `max_depth_reached`, `usage`, `cost_usd`, `budget_spent` |

Replay any saved `.jsonl` file with `read_events` (which safely skips blank or
truncated trailing lines):

```python
from delegator.journal import read_events

for event in read_events("results/offline-demo/postmortem.recursive.jsonl"):
    if event["event"] == "node_decided":
        print(event["node_id"], event["strategy"], event["stop_reason"])
```
