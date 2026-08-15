"""Delegation tree: assembly, derived metrics, and the two renderers.

`NodeRecord.usage` is a node's *own* spend. Everything that needs subtree totals
derives them here, so "what this node cost" and "what this branch cost" can never
be confused for one another.

Colour encoding (validated with the data-viz palette validator, all-pairs, both
modes): hue carries the node's decision — delegated / answered by choice /
answered under duress — and nothing else. Node *status* rides a ring plus a
written label, and errors use the reserved critical status colour with a label,
so meaning is never carried by colour alone.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import Iterator

from .models import NodeRecord, RunResult, Usage

# -- decision categories ---------------------------------------------------

# Slots 1-3 of the reference categorical palette, in fixed order. These three
# are the set certified for all-pairs separation in both light and dark.
CATEGORIES: dict[str, dict[str, str]] = {
    "delegated": {
        "label": "Delegated",
        "note": "split the task and spawned sub-agents",
        "light": "#2a78d6",
        "dark": "#3987e5",
    },
    "answered": {
        "label": "Answered by choice",
        "note": "judged the task small enough to do itself",
        "light": "#1baf7a",
        "dark": "#199e70",
    },
    "forced": {
        "label": "Answered under duress",
        "note": "wanted to delegate; the depth cap or the budget said no",
        "light": "#eb6834",
        "dark": "#d95926",
    },
    "error": {
        "label": "Error",
        "note": "the node could not complete",
        "light": "#d03b3b",
        "dark": "#d03b3b",
    },
}

FORCED_REASONS = ("depth_capped", "budget_floor", "budget_exhausted")


def category_of(node: NodeRecord) -> str:
    """Which of the four visual categories a node belongs to."""
    if node.status == "failed":
        return "error"
    if node.strategy == "decompose":
        return "delegated"
    return "forced" if node.stop_reason in FORCED_REASONS else "answered"


# -- tree ------------------------------------------------------------------


@dataclass(frozen=True)
class TreeStats:
    node_count: int
    leaf_count: int
    max_depth: int
    branching_factor: float
    tokens: int
    cost_usd: float
    by_category: dict[str, int]
    by_stop_reason: dict[str, int]


class DelegationTree:
    """Navigable view over one run's nodes."""

    def __init__(self, nodes: tuple[NodeRecord, ...] | list[NodeRecord],
                 root_id: str) -> None:
        self._by_id = {n.node_id: n for n in nodes}
        if root_id not in self._by_id:
            raise KeyError(f"root {root_id!r} is not among the nodes")
        self.root_id = root_id

    @classmethod
    def from_result(cls, result: RunResult) -> "DelegationTree":
        return cls(result.nodes, result.root_node_id)

    # -- navigation --------------------------------------------------------

    @property
    def root(self) -> NodeRecord:
        return self._by_id[self.root_id]

    def node(self, node_id: str) -> NodeRecord:
        return self._by_id[node_id]

    def children(self, node_id: str) -> list[NodeRecord]:
        # Skip dangling ids rather than raising: a truncated journal should
        # still render something useful.
        return [self._by_id[c] for c in self._by_id[node_id].children
                if c in self._by_id]

    def walk(self, node_id: str | None = None) -> Iterator[NodeRecord]:
        """Depth-first, parents before children, siblings in spawn order."""
        node = self._by_id[node_id or self.root_id]
        yield node
        for child in self.children(node.node_id):
            yield from self.walk(child.node_id)

    @property
    def nodes(self) -> list[NodeRecord]:
        return list(self.walk())

    def leaves(self, node_id: str | None = None) -> list[NodeRecord]:
        return [n for n in self.walk(node_id) if not self.children(n.node_id)]

    # -- derived totals ----------------------------------------------------

    def subtree_usage(self, node_id: str | None = None) -> Usage:
        return sum((n.usage for n in self.walk(node_id)), Usage.zero())

    def subtree_cost(self, node_id: str | None = None) -> float:
        return sum(n.cost_usd for n in self.walk(node_id))

    def subtree_size(self, node_id: str | None = None) -> int:
        return sum(1 for _ in self.walk(node_id))

    def stats(self) -> TreeStats:
        nodes = self.nodes
        parents = [n for n in nodes if self.children(n.node_id)]
        child_count = sum(len(self.children(n.node_id)) for n in parents)

        by_category: dict[str, int] = {}
        by_stop_reason: dict[str, int] = {}
        for node in nodes:
            key = category_of(node)
            by_category[key] = by_category.get(key, 0) + 1
            by_stop_reason[node.stop_reason] = \
                by_stop_reason.get(node.stop_reason, 0) + 1

        return TreeStats(
            node_count=len(nodes),
            leaf_count=len(self.leaves()),
            max_depth=max(n.depth for n in nodes),
            branching_factor=(child_count / len(parents)) if parents else 0.0,
            tokens=self.subtree_usage().billable_tokens,
            cost_usd=self.subtree_cost(),
            by_category=by_category,
            by_stop_reason=by_stop_reason,
        )


# -- ASCII renderer --------------------------------------------------------

_STATUS_MARK = {"ok": "", "partial": " ~partial", "failed": " !failed"}


def render_ascii(tree: DelegationTree, *, width: int = 100,
                 show_task: bool = True) -> str:
    """Box-drawing tree for the terminal."""
    lines: list[str] = []

    def emit(node: NodeRecord, prefix: str, connector: str) -> None:
        own = node.usage.billable_tokens
        subtree = sum(n.usage.billable_tokens for n in tree.walk(node.node_id))
        head = (
            f"{connector}{node.node_id} "
            f"[{node.strategy}/{node.stop_reason}]"
            f"{_STATUS_MARK.get(node.status, '')}"
        )
        numbers = f"own {own:,} tok · subtree {subtree:,} · budget {node.budget_reserved:,}"
        lines.append(f"{prefix}{head}")

        child_prefix = prefix + ("    " if connector.startswith("└") or not connector
                                 else "│   ")
        lines.append(f"{child_prefix}{numbers}")
        if show_task:
            task = node.task.replace("\n", " ").strip()
            room = max(20, width - len(child_prefix) - 2)
            if len(task) > room:
                task = task[: room - 1] + "…"
            lines.append(f"{child_prefix}\"{task}\"")

        children = tree.children(node.node_id)
        for i, child in enumerate(children):
            last = i == len(children) - 1
            emit(child, child_prefix, "└── " if last else "├── ")

    emit(tree.root, "", "")
    return "\n".join(lines)


def render_summary(result: RunResult, tree: DelegationTree | None = None) -> str:
    """One-paragraph text summary of a run."""
    tree = tree or DelegationTree.from_result(result)
    s = tree.stats()
    parts = [
        f"{result.system} · task {result.task_id} · {result.status}",
        f"{s.node_count} node(s), max depth {s.max_depth}, "
        f"{s.leaf_count} leaf/leaves, branching {s.branching_factor:.1f}",
        f"{result.budget_spent:,}/{result.budget_total:,} tokens "
        f"({result.budget_utilisation:.1%}) · ${result.cost_usd:.4f} · "
        f"{result.latency_s:.2f}s",
    ]
    reasons = ", ".join(f"{k}×{v}" for k, v in sorted(s.by_stop_reason.items()))
    parts.append(f"stop reasons: {reasons}")
    return "\n".join(parts)


# -- HTML renderer ---------------------------------------------------------

_ROW_H = 54
_COL_W = 320
_PAD_X = 40
_PAD_Y = 36
_LABEL_CHARS = 34


@dataclass
class _Placed:
    node: NodeRecord
    x: float
    y: float
    r: float


def _layout(tree: DelegationTree) -> tuple[list[_Placed], dict[str, _Placed], float, float]:
    """Left-to-right tidy layout: depth sets the column, leaf order the row."""
    placed: dict[str, _Placed] = {}
    order: list[_Placed] = []
    row = [0]  # next free leaf row, boxed so the closure can bump it

    tokens = [n.usage.billable_tokens for n in tree.walk()]
    peak = max(tokens) if tokens else 1

    def radius(node: NodeRecord) -> float:
        # Area proportional to tokens, floored at the 8px minimum marker size.
        share = node.usage.billable_tokens / peak if peak else 0
        return 8.0 + 12.0 * math.sqrt(max(0.0, share))

    def place(node: NodeRecord) -> _Placed:
        children = tree.children(node.node_id)
        if children:
            kids = [place(c) for c in children]
            y = (kids[0].y + kids[-1].y) / 2
        else:
            y = _PAD_Y + row[0] * _ROW_H
            row[0] += 1
        item = _Placed(node, _PAD_X + node.depth * _COL_W, y, radius(node))
        placed[node.node_id] = item
        order.append(item)
        return item

    place(tree.root)
    width = _PAD_X * 2 + (tree.stats().max_depth + 1) * _COL_W
    height = _PAD_Y * 2 + max(1, row[0]) * _ROW_H
    return order, placed, width, height


def _truncate(text: str, limit: int = _LABEL_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _esc(text: str) -> str:
    return html.escape(text or "", quote=True)


def _status_note(result: RunResult, tree: DelegationTree) -> str:
    """Sub-line for the status tile — say *why* it isn't `ok`."""
    if result.error:
        return result.error
    degraded = [n for n in tree.walk() if n.status != "ok"]
    if not degraded:
        return "every node completed"
    failed = sum(1 for n in degraded if n.status == "failed")
    bits = []
    if failed:
        bits.append(f"{failed} node(s) failed")
    partial = len(degraded) - failed
    if partial:
        bits.append(f"{partial} partial")
    return ", ".join(bits)


def render_html(result: RunResult, tree: DelegationTree | None = None, *,
                title: str | None = None) -> str:
    """A self-contained HTML page showing one run's delegation tree."""
    tree = tree or DelegationTree.from_result(result)
    stats = tree.stats()
    order, placed, width, height = _layout(tree)
    title = title or f"Delegation tree — {result.task_id}"

    # -- links and nodes ---------------------------------------------------
    links: list[str] = []
    for item in order:
        for child in tree.children(item.node.node_id):
            kid = placed[child.node_id]
            mid = (item.x + kid.x) / 2
            links.append(
                f'<path class="link" d="M{item.x + item.r:.1f},{item.y:.1f} '
                f'C{mid:.1f},{item.y:.1f} {mid:.1f},{kid.y:.1f} '
                f'{kid.x - kid.r:.1f},{kid.y:.1f}" />'
            )

    marks: list[str] = []
    for item in order:
        n = item.node
        cat = category_of(n)
        subtree = sum(x.usage.billable_tokens for x in tree.walk(n.node_id))
        status_ring = "" if n.status == "ok" else f' data-status="{n.status}"'
        badge = "" if n.status == "ok" else (
            f'<text class="badge" x="{item.x + item.r + 10:.1f}" '
            f'y="{item.y + 26:.1f}">{_esc(n.status)}</text>'
        )
        marks.append(
            f'<g class="node cat-{cat}"{status_ring} tabindex="0"'
            f' data-id="{_esc(n.node_id)}"'
            f' data-task="{_esc(n.task)}"'
            f' data-answer="{_esc(_truncate(n.answer, 400))}"'
            f' data-reasoning="{_esc(n.reasoning)}"'
            f' data-strategy="{_esc(n.strategy)}"'
            f' data-stop="{_esc(n.stop_reason)}"'
            f' data-status="{_esc(n.status)}"'
            f' data-own="{n.usage.billable_tokens}"'
            f' data-subtree="{subtree}"'
            f' data-budget="{n.budget_reserved}"'
            f' data-complexity="{n.complexity}"'
            f' data-error="{_esc(n.error or "")}">'
            f'<circle cx="{item.x:.1f}" cy="{item.y:.1f}" r="{item.r:.1f}" />'
            f'<text class="id" x="{item.x + item.r + 10:.1f}" y="{item.y - 2:.1f}">'
            f'{_esc(n.node_id)} · {_esc(n.stop_reason)}</text>'
            f'<text class="task" x="{item.x + item.r + 10:.1f}" y="{item.y + 13:.1f}">'
            f'{_esc(_truncate(n.task))}</text>'
            f'{badge}</g>'
        )

    # -- legend ------------------------------------------------------------
    present = [k for k in CATEGORIES if k in stats.by_category]
    legend = "".join(
        f'<li class="cat-{k}"><span class="dot"></span>'
        f'<b>{_esc(CATEGORIES[k]["label"])}</b> ({stats.by_category[k]})'
        f'<i>{_esc(CATEGORIES[k]["note"])}</i></li>'
        for k in present
    )

    # -- stat tiles --------------------------------------------------------
    tiles = [
        ("Nodes", f"{stats.node_count}", f"{stats.leaf_count} leaf"),
        ("Max depth", f"{stats.max_depth}", f"branching {stats.branching_factor:.1f}"),
        ("Tokens", f"{result.budget_spent:,}",
         f"of {result.budget_total:,} ({result.budget_utilisation:.1%})"),
        ("Cost", f"${result.cost_usd:.4f}", f"{result.latency_s:.2f}s wall clock"),
        ("Status", result.status, _truncate(_status_note(result, tree), 44)),
    ]
    tile_html = "".join(
        f'<div class="tile"><span class="k">{_esc(k)}</span>'
        f'<span class="v">{_esc(v)}</span><span class="s">{_esc(s)}</span></div>'
        for k, v, s in tiles
    )

    # -- table view (the relief for sub-3:1 marks, and the a11y fallback) --
    rows = "".join(
        f'<tr class="cat-{category_of(n)}"><td><span class="dot"></span>'
        f'{_esc(n.node_id)}</td><td>{n.depth}</td><td>{_esc(n.strategy)}</td>'
        f'<td>{_esc(n.stop_reason)}</td><td>{_esc(n.status)}</td>'
        f'<td class="num">{n.usage.billable_tokens:,}</td>'
        f'<td class="num">{n.budget_reserved:,}</td>'
        f'<td>{_esc(_truncate(n.task, 60))}</td></tr>'
        for n in tree.walk()
    )

    css_light = "".join(
        f"  --cat-{k}: {v['light']};\n" for k, v in CATEGORIES.items())
    css_dark = "".join(
        f"    --cat-{k}: {v['dark']};\n" for k, v in CATEGORIES.items())

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
:root {{
  color-scheme: light;
  --surface-1: #fcfcfb;
  --plane: #f9f9f7;
  --text-primary: #0b0b0b;
  --text-secondary: #52514e;
  --muted: #898781;
  --grid: #e1e0d9;
  --axis: #c3c2b7;
  --border: rgba(11,11,11,0.10);
{css_light}}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    color-scheme: dark;
    --surface-1: #1a1a19;
    --plane: #0d0d0d;
    --text-primary: #ffffff;
    --text-secondary: #c3c2b7;
    --muted: #898781;
    --grid: #2c2c2a;
    --axis: #383835;
    --border: rgba(255,255,255,0.10);
{css_dark}  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --surface-1: #1a1a19;
  --plane: #0d0d0d;
  --text-primary: #ffffff;
  --text-secondary: #c3c2b7;
  --muted: #898781;
  --grid: #2c2c2a;
  --axis: #383835;
  --border: rgba(255,255,255,0.10);
{css_dark}}}

* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 24px;
  background: var(--plane); color: var(--text-primary);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}}
h1 {{ font-size: 20px; margin: 0 0 4px; }}
.sub {{ color: var(--text-secondary); margin: 0 0 20px; }}
.panel {{
  background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 10px; padding: 18px; margin-bottom: 18px;
}}
.tiles {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 18px; }}
.tile {{
  flex: 1 1 150px; background: var(--surface-1);
  border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  display: flex; flex-direction: column; gap: 2px;
}}
.tile .k {{ color: var(--muted); font-size: 12px; text-transform: uppercase;
            letter-spacing: .04em; }}
.tile .v {{ font-size: 22px; font-weight: 600; }}
.tile .s {{ color: var(--text-secondary); font-size: 12px; }}

ul.legend {{ list-style: none; display: flex; flex-wrap: wrap; gap: 8px 22px;
             margin: 0 0 16px; padding: 0; }}
ul.legend li {{ display: flex; align-items: baseline; gap: 7px;
                color: var(--text-secondary); }}
ul.legend b {{ color: var(--text-primary); font-weight: 600; }}
ul.legend i {{ font-style: normal; color: var(--muted); font-size: 12px; }}
.dot {{ width: 10px; height: 10px; border-radius: 50%; flex: none;
        background: var(--mark, var(--muted)); }}

.cat-delegated {{ --mark: var(--cat-delegated); }}
.cat-answered  {{ --mark: var(--cat-answered); }}
.cat-forced    {{ --mark: var(--cat-forced); }}
.cat-error     {{ --mark: var(--cat-error); }}

.scroll {{ overflow-x: auto; }}
svg {{ display: block; }}
.link {{ fill: none; stroke: var(--axis); stroke-width: 2; }}
.node circle {{
  fill: var(--mark); stroke: var(--surface-1); stroke-width: 2;
  transition: r .12s ease;
}}
.node[data-status="partial"] circle,
.node[data-status="failed"] circle {{
  stroke: var(--text-primary); stroke-dasharray: 3 2;
}}
.node text {{ fill: var(--text-primary); }}
.node .id {{ font-size: 12px; font-weight: 600; }}
.node .task {{ fill: var(--text-secondary); font-size: 12px; }}
.node .badge {{ fill: var(--muted); font-size: 11px; }}
.node:hover circle, .node:focus circle {{ r: attr(r); filter: brightness(1.08); }}
.node:focus {{ outline: none; }}
.node:focus circle {{ stroke: var(--text-primary); stroke-width: 3; }}

table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ text-align: left; padding: 6px 10px;
          border-bottom: 1px solid var(--grid); }}
th {{ color: var(--muted); font-weight: 600; font-size: 12px;
      text-transform: uppercase; letter-spacing: .04em; }}
td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
td .dot {{ display: inline-block; margin-right: 6px; vertical-align: middle; }}

#tip {{
  position: fixed; pointer-events: none; opacity: 0; transition: opacity .1s;
  max-width: 360px; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
  box-shadow: 0 6px 24px rgba(0,0,0,.18); font-size: 12px; z-index: 10;
}}
#tip h3 {{ margin: 0 0 6px; font-size: 13px; }}
#tip dl {{ margin: 0; display: grid; grid-template-columns: auto 1fr;
           gap: 2px 10px; }}
#tip dt {{ color: var(--muted); }}
#tip dd {{ margin: 0; font-variant-numeric: tabular-nums; }}
#tip .quote {{ margin-top: 8px; color: var(--text-secondary);
               border-left: 2px solid var(--mark, var(--axis));
               padding-left: 8px; }}
</style>
</head>
<body>
<h1>{_esc(title)}</h1>
<p class="sub">{_esc(result.system)} run · task <code>{_esc(result.task_id)}</code>
 · run <code>{_esc(result.run_id)}</code></p>

<div class="tiles">{tile_html}</div>

<div class="panel">
  <ul class="legend">{legend}</ul>
  <div class="scroll">
    <svg width="{width:.0f}" height="{height:.0f}"
         viewBox="0 0 {width:.0f} {height:.0f}" role="img"
         aria-label="Delegation tree with {stats.node_count} nodes">
      <g class="links">{"".join(links)}</g>
      <g class="nodes">{"".join(marks)}</g>
    </svg>
  </div>
</div>

<div class="panel">
  <table>
    <caption class="sub" style="text-align:left;margin-bottom:8px">
      Every node in the tree — the same data as the diagram.
    </caption>
    <thead><tr>
      <th>Node</th><th>Depth</th><th>Strategy</th><th>Stop reason</th>
      <th>Status</th><th class="num">Own tokens</th>
      <th class="num">Budget</th><th>Task</th>
    </tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>

<div id="tip" role="tooltip"></div>
<script>
(function () {{
  var tip = document.getElementById("tip");
  var fmt = function (n) {{ return Number(n).toLocaleString(); }};

  function show(el, x, y) {{
    var d = el.dataset;
    var rows = [
      ["Strategy", d.strategy], ["Stop reason", d.stop], ["Status", d.status],
      ["Complexity", d.complexity], ["Own tokens", fmt(d.own)],
      ["Subtree tokens", fmt(d.subtree)], ["Budget slice", fmt(d.budget)]
    ];
    var dl = rows.map(function (r) {{
      return "<dt>" + r[0] + "</dt><dd>" + r[1] + "</dd>";
    }}).join("");
    var extra = "";
    if (d.reasoning) extra += '<div class="quote">' + d.reasoning + "</div>";
    if (d.answer) extra += '<div class="quote">' + d.answer + "</div>";
    if (d.error) extra += '<div class="quote">! ' + d.error + "</div>";
    tip.innerHTML = "<h3>" + d.id + " — " + d.task + "</h3><dl>" + dl + "</dl>" + extra;
    tip.style.opacity = 1;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(x + 14, window.innerWidth - w - 8) + "px";
    tip.style.top = Math.max(8, Math.min(y + 14, window.innerHeight - h - 8)) + "px";
  }}

  function hide() {{ tip.style.opacity = 0; }}

  document.querySelectorAll(".node").forEach(function (el) {{
    el.addEventListener("mousemove", function (e) {{ show(el, e.clientX, e.clientY); }});
    el.addEventListener("mouseleave", hide);
    el.addEventListener("focus", function () {{
      var b = el.getBoundingClientRect();
      show(el, b.right, b.top);
    }});
    el.addEventListener("blur", hide);
  }});
}})();
</script>
</body>
</html>
"""


__all__ = [
    "CATEGORIES",
    "DelegationTree",
    "TreeStats",
    "category_of",
    "render_ascii",
    "render_html",
    "render_summary",
]
