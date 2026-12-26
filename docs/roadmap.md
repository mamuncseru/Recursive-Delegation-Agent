# Roadmap

All 11 phases from [ROADMAP.md](https://github.com/mamuncseru/Recursive-Delegation-Agent/blob/main/ROADMAP.md)
are implemented and covered by 309 offline tests.

## Phase status

| Phase | Scope | State |
| --- | --- | --- |
| **0 — Scaffold** | Git repo, `.venv`, deps (`anthropic`, `pytest`), `delegator` package skeleton, smoke test | ✅ Done |
| **1 — Core models & run journal** | Frozen dataclasses (`Usage`, `SubTask`, `TriageDecision`, `NodeRecord`, `RunResult`), `NodeIdGenerator`, append-only JSONL `Journal` + `read_events` | ✅ Done |
| **2 — Shared budget ledger** | Thread-safe `BudgetLedger` over one pool, hierarchical `Allowance` (`reserve`/`charge`/`release`), all-or-nothing `AllocationPolicy` with aggregation reserve | ✅ Done |
| **3 — Model clients** | `ModelClient` protocol, `AnthropicClient` (structured outputs, streaming threshold, pricing), deterministic `ScriptedClient`, `BudgetedCaller` | ✅ Done |
| **4 — Complexity triage** | `TRIAGE_SCHEMA`, budget-aware prompt, stop guards (`depth_capped`, `budget_floor`, `budget_exhausted`, `error`) | ✅ Done |
| **5 — Recursive delegation engine** | Triage → solve or decompose → reserve → spawn (sequential/parallel) → refund → aggregate, stitched fallback, status propagation | ✅ Done |
| **6 — Delegation tree & visualization** | `DelegationTree` with subtree metrics, `render_ascii`, `render_summary`, standalone light/dark `render_html` with validated categorical palette | ✅ Done |
| **7 — Flat baseline agent** | `FlatAgent` sharing client, ledger, journal, `RunResult` shape, and per-call `max_output_tokens` cap | ✅ Done |
| **8 — Task suite** | 10 self-contained tasks (two per complexity level 1–5) with deterministic `Check` predicates and judge rubrics | ✅ Done |
| **9 — Experiment runner & judge** | Paired `run_experiment`, per-task persistence, blind pairwise judge in both orderings with split tracking, per-rubric scoring, separate judge budget | ✅ Done |
| **10 — Comparison report, CLI & demo** | `build_report` with offline honesty guards, `python -m delegator run|report|show|tasks|demo`, `examples/offline_demo.py` | ✅ Done |

## Design commitments

- **The budget is one object, not a per-agent allowance.** Every node draws from
  one `BudgetLedger`. Up-front reservations prevent sibling starvation; unspent
  tokens refund on return; exhaustion is handled as a normal outcome.
- **Explicit stop reasons on every node.** Chosen solves (`model_choice`) are
  recorded separately from forced ones (`depth_capped`, `budget_floor`,
  `budget_exhausted`).
- **Offline-first.** `ScriptedClient` exercises the entire recursion and
  reporting pipeline without an API key; `AnthropicClient` is a drop-in swap for
  live runs.
- **The tree is the artifact.** Visualization, metrics, and comparison reports
  all read the same `NodeRecord` / `RunResult` structure.
- **Fairness by construction.** Both systems share the same task suite, budget,
  policy, and per-call output cap; the judge bills its own separate budget.
