"""The 10-task suite both systems are measured on.

Every task is self-contained — no web access, no tools, no files — so the only
thing that differs between a recursive run and a flat run is the architecture.

Each task carries two independent quality signals:

* **checks** — deterministic predicates over the answer text. Cheap, objective,
  and immune to judge drift, but shallow: they catch a missing section or a
  one-line answer to a seven-part question, not a wrong one.
* **rubric** — criteria for the LLM judge, which is the only thing that can
  assess whether the answer is actually *good*.

Neither is sufficient alone, which is why the report shows both. `complexity` is
the suite's own view of how compound a task is; comparing it against what triage
decided is one of the more interesting numbers the experiment produces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

CheckKind = Literal[
    "mentions_all", "mentions_any", "min_words", "max_words", "regex",
    "min_sections",
]


@dataclass(frozen=True)
class Check:
    """One deterministic assertion about an answer."""

    name: str
    kind: CheckKind
    value: Any

    def evaluate(self, answer: str) -> bool:
        text = answer.lower()
        if self.kind == "mentions_all":
            return all(self._mentions(text, term) for term in self.value)
        if self.kind == "mentions_any":
            return any(self._mentions(text, term) for term in self.value)
        if self.kind == "min_words":
            return len(answer.split()) >= self.value
        if self.kind == "max_words":
            return len(answer.split()) <= self.value
        if self.kind == "regex":
            return re.search(self.value, answer, re.I | re.S) is not None
        if self.kind == "min_sections":
            return self._section_count(answer) >= self.value
        raise ValueError(f"unknown check kind: {self.kind}")

    @staticmethod
    def _mentions(haystack_lower: str, term: str) -> bool:
        """Prefix match on a word boundary.

        Deliberately a *prefix*, not a whole word: the checks lean on it to
        catch inflections from one term ("borrow" → borrowing, "synchron" →
        synchronised, "assess" → assessment) without listing every ending. The
        cost is occasional false positives on longer words that happen to start
        the same way ("cost" matches "Costco"), which is the right trade here —
        a check that misses a correct answer is worse than one that is
        generous, because these run alongside a judge that is not.
        """
        return re.search(rf"\b{re.escape(term.lower())}", haystack_lower) is not None

    @staticmethod
    def _section_count(answer: str) -> int:
        """Headings, bullet groups, or blank-line-separated paragraphs."""
        headings = re.findall(r"(?m)^\s*(?:#{1,6}\s+\S|\*\*[^*]+\*\*\s*$|\d+[.)]\s+\S)",
                              answer)
        if headings:
            return len(headings)
        return len([p for p in re.split(r"\n\s*\n", answer.strip()) if p.strip()])

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "value": self.value}


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    category: str
    complexity: int          # 1 (trivial) .. 5 (highly compound)
    prompt: str
    rubric: tuple[str, ...]
    checks: tuple[Check, ...] = ()

    @property
    def offline_prompt(self) -> str:
        """The prompt with an explicit complexity marker for `ScriptedClient`.

        Offline tree shape is driven by the suite's own label rather than by a
        regex guessing at prose. The scripted client's heuristic is a reasonable
        fallback, but tuning it until it happened to agree with these ten
        prompts would be fitting the benchmark to itself. A simulation is
        allowed to be told what it is simulating; the live run gets no such hint
        and must earn its triage decision.
        """
        return f"[c{self.complexity}] {self.prompt}"

    def run_checks(self, answer: str) -> dict[str, bool]:
        return {c.name: c.evaluate(answer) for c in self.checks}

    def check_score(self, answer: str) -> float:
        """Fraction of deterministic checks the answer passes, 0.0-1.0."""
        results = self.run_checks(answer)
        return (sum(results.values()) / len(results)) if results else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "category": self.category,
            "complexity": self.complexity, "prompt": self.prompt,
            "rubric": list(self.rubric),
            "checks": [c.to_dict() for c in self.checks],
        }


# -- the suite -------------------------------------------------------------

TASKS: tuple[Task, ...] = (
    # ---- complexity 1: one step, one answer -----------------------------
    Task(
        id="arithmetic",
        title="Two-digit multiplication",
        category="factual",
        complexity=1,
        prompt="What is 17 × 23? Reply with the number and nothing else.",
        rubric=(
            "The answer is 391.",
            "It contains the number and essentially nothing else.",
        ),
        checks=(
            Check("correct_value", "regex", r"\b391\b"),
            Check("stays_terse", "max_words", 12),
        ),
    ),
    Task(
        id="definition",
        title="Define idempotence",
        category="factual",
        complexity=1,
        prompt=(
            "In one or two sentences, explain what it means for an HTTP method "
            "to be idempotent, and name one HTTP method that is and one that "
            "is not."
        ),
        rubric=(
            "Defines idempotence as repeated identical requests having the same "
            "effect as a single one.",
            "Names a genuinely idempotent method (GET, PUT, DELETE, HEAD).",
            "Names a genuinely non-idempotent method (POST or PATCH).",
            "Stays to roughly the requested length.",
        ),
        checks=(
            Check("uses_the_term", "mentions_all", ["idempotent"]),
            Check("names_an_idempotent_method", "mentions_any",
                  ["get", "put", "delete", "head"]),
            Check("names_a_non_idempotent_method", "mentions_any",
                  ["post", "patch"]),
            Check("is_brief", "max_words", 90),
        ),
    ),

    # ---- complexity 2: one topic, a little structure ---------------------
    Task(
        id="race_condition",
        title="Explain a race condition",
        category="explanation",
        complexity=2,
        prompt=(
            "Explain what a race condition is to a competent programmer who has "
            "never hit one. Include one concrete example with enough detail that "
            "the reader can see exactly which interleaving causes the bug, and "
            "say how it would be fixed."
        ),
        rubric=(
            "Defines a race condition in terms of unsynchronised concurrent access "
            "and order-dependent outcomes.",
            "The example is concrete and the harmful interleaving is spelled out, "
            "not merely asserted.",
            "Proposes a fix that actually addresses the interleaving described.",
            "Pitched for a programmer, without condescension or padding.",
        ),
        checks=(
            Check("names_the_concept", "mentions_all", ["race condition"]),
            Check("shows_an_example", "mentions_any",
                  ["example", "for instance", "suppose", "imagine"]),
            Check("offers_a_fix", "mentions_any",
                  ["lock", "mutex", "atomic", "synchron", "transaction",
                   "compare-and-swap"]),
            Check("has_substance", "min_words", 120),
        ),
    ),
    Task(
        id="regex_review",
        title="Critique a validation regex",
        category="analysis",
        complexity=2,
        prompt=(
            "A colleague validates email addresses with this regular expression:\n\n"
            "    ^[a-zA-Z0-9]+@[a-zA-Z0-9]+\\.(com|net|org)$\n\n"
            "Identify the ways it rejects addresses it should accept, and say "
            "what you would do instead and why."
        ),
        rubric=(
            "Identifies rejected-but-valid cases: dots/plus/hyphens in the local "
            "part, subdomains, longer or non-listed TLDs, and non-ASCII.",
            "Explains why an exhaustive email regex is the wrong tool.",
            "Recommends a defensible alternative (a permissive check plus a "
            "confirmation email, or a maintained library).",
            "Does not invent faults the expression does not have.",
        ),
        checks=(
            Check("mentions_a_rejected_form", "mentions_any",
                  ["subdomain", "plus", "+", "hyphen", "dot", "co.uk", "tld"]),
            Check("proposes_an_alternative", "mentions_any",
                  ["confirmation", "verify", "library", "send", "rfc"]),
            Check("has_substance", "min_words", 120),
        ),
    ),

    # ---- complexity 3: several related parts -----------------------------
    Task(
        id="locking",
        title="Optimistic vs pessimistic locking",
        category="comparison",
        complexity=3,
        prompt=(
            "Compare optimistic and pessimistic locking. Cover how each works, "
            "the workload each one suits, one concrete failure mode of each, and "
            "what you would actually pick for a booking system where two users "
            "occasionally try to reserve the same seat."
        ),
        rubric=(
            "Explains the mechanism of both, not just the names.",
            "Ties each to the contention profile that suits it.",
            "Gives a real failure mode for each (lost-update retries storms; "
            "deadlock or throughput collapse under held locks).",
            "Commits to a recommendation for the booking case and justifies it.",
            "Genuinely compares rather than describing each in isolation.",
        ),
        checks=(
            Check("covers_both", "mentions_all", ["optimistic", "pessimistic"]),
            Check("addresses_the_scenario", "mentions_any",
                  ["booking", "seat", "reserve"]),
            Check("commits_to_a_choice", "mentions_any",
                  ["recommend", "i would", "choose", "pick", "prefer"]),
            Check("has_substance", "min_words", 250),
        ),
    ),
    Task(
        id="rate_limiter",
        title="Design a rate limiter",
        category="design",
        complexity=3,
        prompt=(
            "Design a rate limiter for a public HTTP API. Choose an algorithm and "
            "justify the choice, explain how it behaves under bursts, describe how "
            "it works across several servers rather than one, and say what the API "
            "should return to a client that exceeds the limit."
        ),
        rubric=(
            "Names a specific algorithm (token bucket, leaky bucket, sliding "
            "window) and justifies it against alternatives.",
            "Burst behaviour follows from the algorithm chosen, not generic prose.",
            "Addresses distributed state honestly, including the cost of "
            "coordination.",
            "Specifies the client-facing response (429 plus Retry-After).",
        ),
        checks=(
            Check("names_an_algorithm", "mentions_any",
                  ["token bucket", "leaky bucket", "sliding window",
                   "fixed window"]),
            Check("handles_distribution", "mentions_any",
                  ["redis", "distributed", "shared", "central", "replica"]),
            Check("specifies_the_response", "mentions_any",
                  ["429", "retry-after", "too many requests"]),
            Check("has_substance", "min_words", 250),
        ),
    ),

    # ---- complexity 4: distinct workstreams ------------------------------
    Task(
        id="postmortem",
        title="Incident postmortem",
        category="synthesis",
        complexity=4,
        prompt=(
            "Write a blameless postmortem for this incident.\n\n"
            "A payments API returned HTTP 500 for 43 minutes on a Friday evening. "
            "The trigger was a config change that halved the database connection "
            "pool. Alerting fired after 11 minutes because the dashboard averaged "
            "error rate over 15-minute windows. The on-call engineer could not "
            "find the runbook and paged a colleague who was asleep. Rollback took "
            "9 minutes once identified. Roughly 8,000 transactions failed.\n\n"
            "Cover: a timeline, the root cause, the contributing factors that "
            "turned a small mistake into a long outage, customer impact, the "
            "remediation actions with owners, and what you would change so the "
            "next incident of this shape is shorter."
        ),
        rubric=(
            "Timeline is reconstructed from the facts given, with no invented times.",
            "Distinguishes the trigger (the config change) from the root cause and "
            "the contributing factors (alerting lag, missing runbook, escalation).",
            "Quantifies customer impact using the numbers provided.",
            "Remediation items are specific and each has an owner or role.",
            "Blameless in tone: addresses systems, not the on-call engineer.",
            "Covers every requested section.",
        ),
        checks=(
            Check("has_a_timeline", "mentions_all", ["timeline"]),
            Check("separates_cause_layers", "mentions_all",
                  ["root cause", "contributing"]),
            Check("quantifies_impact", "regex", r"8[,.]?000|43\s*min|11\s*min"),
            Check("assigns_remediation", "mentions_any",
                  ["owner", "action item", "remediation", "follow-up"]),
            Check("is_structured", "min_sections", 5),
            Check("has_substance", "min_words", 450),
        ),
    ),
    Task(
        id="curriculum",
        title="Six-week Rust curriculum",
        category="planning",
        complexity=4,
        prompt=(
            "Design a six-week, part-time curriculum that takes a competent Python "
            "developer to the point of being productive in Rust on a small team.\n\n"
            "Cover: the week-by-week topics and why they are in that order, the "
            "specific Python habits that will actively mislead them and when to "
            "confront each, one hands-on project that grows across the six weeks, "
            "and how you would assess readiness at week 3 and week 6 — including "
            "what a failing week-3 assessment should change about weeks 4 to 6."
        ),
        rubric=(
            "All six weeks are covered, and the ordering is justified rather than "
            "arbitrary.",
            "Names concrete Rust topics (ownership, borrowing, lifetimes, traits, "
            "Result/Option, cargo) at plausible points.",
            "Identifies real Python-to-Rust transfer errors, not generic advice.",
            "The project is one continuous artefact that grows, not six unrelated "
            "exercises.",
            "The week-3 assessment has an actual remediation branch.",
        ),
        checks=(
            Check("covers_six_weeks", "regex", r"week\s*6|week\s*six"),
            Check("names_core_rust_concepts", "mentions_any",
                  ["ownership", "borrow", "lifetime", "trait"]),
            Check("addresses_python_habits", "mentions_all", ["python"]),
            Check("has_assessments", "mentions_any",
                  ["assess", "evaluation", "checkpoint"]),
            Check("is_structured", "min_sections", 5),
            Check("has_substance", "min_words", 450),
        ),
    ),

    # ---- complexity 5: several independent workstreams -------------------
    Task(
        id="monolith_migration",
        title="Monolith migration plan",
        category="synthesis",
        complexity=5,
        prompt=(
            "A 12-year-old Django monolith serves a B2B product with 40 engineers, "
            "roughly 400k lines of Python, one PostgreSQL database, and a deploy "
            "process that takes 90 minutes and is run twice a week. Leadership "
            "wants faster independent deploys. Nobody wants a two-year rewrite.\n\n"
            "Produce a migration plan covering all of the following:\n"
            "1. How to assess the current state and decide what to extract first.\n"
            "2. The target architecture, and where you deliberately stop.\n"
            "3. Sequencing: what happens in the first 90 days versus later.\n"
            "4. Data: how to split a shared database without a big-bang cutover.\n"
            "5. Team and ownership changes, including who owns what afterwards.\n"
            "6. The main risks, with an honest mitigation for each.\n"
            "7. How you would know, six months in, whether this is working."
        ),
        rubric=(
            "Addresses all seven numbered areas substantively.",
            "Proposes an incremental strategy (strangler-fig or equivalent) rather "
            "than a rewrite, consistent with the stated constraint.",
            "The data-splitting section engages with the genuinely hard part: "
            "shared tables, joins across the seam, and dual writes or CDC.",
            "Sequencing is concrete about the first 90 days.",
            "Team changes connect ownership to the service boundaries chosen.",
            "Success measures are measurable and tied to the stated goal of faster "
            "independent deploys.",
            "Risks are real and mitigations are not hand-waving.",
        ),
        checks=(
            Check("proposes_incremental_extraction", "mentions_any",
                  ["strangler", "incremental", "extract", "seam"]),
            Check("engages_with_data_split", "mentions_any",
                  ["dual write", "cdc", "shared table", "foreign key", "join"]),
            Check("covers_sequencing", "regex", r"90\s*days|first\s+quarter|phase"),
            Check("covers_ownership", "mentions_any",
                  ["ownership", "team", "on-call"]),
            Check("covers_risk", "mentions_all", ["risk"]),
            Check("defines_success", "mentions_any",
                  ["metric", "measure", "success", "kpi"]),
            Check("is_structured", "min_sections", 7),
            Check("has_substance", "min_words", 700),
        ),
    ),
    Task(
        id="eu_expansion",
        title="EU market entry plan",
        category="planning",
        complexity=5,
        prompt=(
            "A 60-person US B2B SaaS company with $12M ARR sells project-management "
            "software to mid-market customers. It has inbound interest from Germany "
            "and the Netherlands and wants to enter the EU market next year.\n\n"
            "Produce a plan covering all of the following:\n"
            "1. Data protection and regulatory obligations, and what actually has "
            "to change in the product.\n"
            "2. Localisation: what to translate, what not to, and in what order.\n"
            "3. Pricing and billing, including currency, VAT, and whether EU "
            "pricing should differ from US pricing.\n"
            "4. Go-to-market: which country first, and the case for that choice.\n"
            "5. Hiring and legal entity: what has to exist before the first sale.\n"
            "6. A 12-month milestone schedule.\n"
            "7. The success metrics, and the conditions under which you would stop."
        ),
        rubric=(
            "Addresses all seven numbered areas substantively.",
            "GDPR treatment is specific about product consequences (data residency, "
            "DPAs, subprocessors, deletion) rather than naming the regulation.",
            "Picks one country to lead with and argues for it.",
            "Pricing engages with VAT and currency mechanics, not just a number.",
            "Recognises that a legal entity and employment arrangements gate hiring.",
            "The 12-month schedule is sequenced and plausible for a 60-person "
            "company.",
            "Includes genuine stop conditions, not only success metrics.",
        ),
        checks=(
            Check("covers_data_protection", "mentions_all", ["gdpr"]),
            Check("covers_product_consequences", "mentions_any",
                  ["data residency", "dpa", "subprocessor", "deletion",
                   "right to be forgotten"]),
            Check("picks_a_country", "mentions_any", ["germany", "netherlands"]),
            Check("covers_tax_and_currency", "mentions_any",
                  ["vat", "euro", "eur", "currency"]),
            Check("covers_entity", "mentions_any",
                  ["entity", "subsidiary", "employer of record", "gmbh", "b.v."]),
            Check("has_a_schedule", "regex", r"month|q[1-4]|quarter"),
            Check("has_stop_conditions", "mentions_any",
                  ["stop", "abandon", "exit", "kill", "pull back"]),
            Check("is_structured", "min_sections", 7),
            Check("has_substance", "min_words", 700),
        ),
    ),
)

TASKS_BY_ID: dict[str, Task] = {t.id: t for t in TASKS}


def get_task(task_id: str) -> Task:
    try:
        return TASKS_BY_ID[task_id]
    except KeyError:
        raise KeyError(
            f"unknown task {task_id!r}; known: {', '.join(TASKS_BY_ID)}"
        ) from None


def tasks_by_complexity() -> dict[int, list[Task]]:
    out: dict[int, list[Task]] = {}
    for task in TASKS:
        out.setdefault(task.complexity, []).append(task)
    return dict(sorted(out.items()))


__all__ = [
    "Check",
    "Task",
    "TASKS",
    "TASKS_BY_ID",
    "get_task",
    "tasks_by_complexity",
]
