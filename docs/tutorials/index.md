# Tutorials

Four short walkthroughs, in the order the system itself is layered. Every
tutorial runs offline on CPU in seconds — no API key required.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Shared budget & reservations](budget-ledger.md) | `BudgetLedger`, hierarchical `Allowance`, up-front reservations, all-or-nothing splits, and refunds | 10 min |
| 02 | [Triage & stop guards](triage-guards.md) | `ScriptedClient`, `BudgetedCaller`, structured triage, and every `stop_reason` | 10 min |
| 03 | [Running & inspecting a tree](delegation-tree.md) | `RecursiveDelegatingAgent` vs `FlatAgent`, `DelegationTree`, ASCII and HTML rendering | 15 min |
| 04 | [Offline sweep & comparison report](experiment-report.md) | `Judge` (both orderings and splits), `run_experiment`, `build_report`, and the CLI | 15 min |

All snippets assume you are at the repository root with the virtual environment
active (`.venv/bin/python`).
