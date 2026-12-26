# Live runs with Claude

`AnthropicClient` (`delegator/clients.py`) is a drop-in replacement for
`ScriptedClient`. Every CLI command accepts `--live`, `--model`, and `--effort`.

---

## Authentication

Export `ANTHROPIC_API_KEY` before running:

```bash
export ANTHROPIC_API_KEY="your-key"
python -m delegator run --live --run-id live-opus5
```

If `ANTHROPIC_API_KEY` is not set when `--live` is passed, the CLI prints a
warning and lets the Anthropic SDK check for an `ant auth login` profile.

---

## Models, effort, and pricing

`delegator` defaults to `claude-opus-5` with `--effort medium`. Supported
`--effort` values are `low`, `medium`, `high`, `xhigh`, and `max`, passed via
`output_config={"effort": self.effort}`. Structured calls (`triage`,
`judge_pairwise`, `judge_rubric`) attach `output_config["format"] = {"type":
"json_schema", "schema": schema}`.

Built-in pricing table (`PRICING` in `delegator/clients.py`, USD per million
tokens):

| Model | Input | Output | Cache read | Cache write |
| --- | --- | --- | --- | --- |
| `claude-opus-5` *(default)* | \$5.00 | \$25.00 | \$0.50 | \$6.25 |
| `claude-opus-4-8` | \$5.00 | \$25.00 | \$0.50 | \$6.25 |
| `claude-sonnet-5` | \$3.00 | \$15.00 | \$0.30 | \$3.75 |
| `claude-haiku-4-5` | \$1.00 | \$5.00 | \$0.10 | \$1.25 |

Unknown model strings fall back to `claude-opus-5` rates.

### Streaming threshold

When a call requests `max_tokens > 16_000` (`AnthropicClient.STREAM_THRESHOLD`),
the client automatically switches from `messages.create(...)` to
`messages.stream(...).get_final_message()` to avoid SDK HTTP timeouts on long
generations.

---

## Recommended CLI options for live sweeps

Default `AllocationPolicy` floors (`min_child_allowance=6_000`,
`solve_floor=2_000`, `aggregation_reserve=0.15`) are already sized for a live
run with adaptive thinking enabled, where thinking and answer tokens share
`max_tokens`.

```bash
# Single-task smoke test on a cheaper model first
python -m delegator run --live \
  --model claude-sonnet-5 \
  --tasks postmortem \
  --run-id smoke-sonnet \
  --print-report

# Full 10-task sweep with parallel sibling sub-agents
python -m delegator run --live \
  --model claude-opus-5 \
  --effort medium \
  --budget 200000 \
  --depth 3 \
  --parallel \
  --run-id live-opus5-par
```

### Live vs. offline prompts

In offline mode, `runner.run_experiment` passes `task.offline_prompt` (which
prepends `[cN]` so `ScriptedClient` exercises all five complexity bands). In
live mode (`offline=False`), `runner.run_experiment` passes the raw
`task.prompt` with **no complexity hint** — the model must earn its triage
decision from the task alone.

### Partial failure safety

Each task is persisted to `results/<run_id>/` immediately after it completes. If
a live sweep is interrupted or hits a rate limit on task 8, tasks 1 through 7
are already saved as `<task>.json`, `<task>.answers.md`, `<task>.*.html`, and
`<task>.*.jsonl`.
