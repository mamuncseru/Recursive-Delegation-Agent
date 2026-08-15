import re

import pytest

from delegator.agent import AgentConfig, RecursiveDelegatingAgent
from delegator.budget import AllocationPolicy
from delegator.clients import ScriptedClient
from delegator.models import NodeRecord, RunResult, Usage
from delegator.tree import (
    CATEGORIES,
    DelegationTree,
    category_of,
    render_ascii,
    render_html,
    render_summary,
)

POLICY = AllocationPolicy(
    aggregation_reserve=0.15, min_child_allowance=500, solve_floor=200,
)


def run(task, **kw):
    agent = RecursiveDelegatingAgent(
        kw.pop("client", None) or ScriptedClient(),
        AgentConfig(max_depth=kw.pop("max_depth", 3)),
    )
    return agent.run(task, task_id="t1", budget=kw.pop("budget", 200_000),
                     run_id="r1", policy=POLICY)


def node(node_id="n0", parent_id=None, depth=0, children=(), **kw):
    defaults = dict(
        task="task", strategy="solve", complexity=1, reasoning="r",
        stop_reason="model_choice", status="ok", answer="a",
        usage=Usage(input_tokens=10, output_tokens=5),
    )
    defaults.update(kw)
    return NodeRecord(node_id=node_id, parent_id=parent_id, depth=depth,
                      children=tuple(children), **defaults)


def result_of(nodes, root="n0"):
    return RunResult(
        run_id="r1", system="recursive", task_id="t1", answer="final",
        root_node_id=root, nodes=tuple(nodes), usage=Usage(),
        cost_usd=0.0, latency_s=1.0, budget_total=1000, budget_spent=100,
        status="ok",
    )


# -- categories ------------------------------------------------------------


def test_category_encodes_the_decision_not_the_status():
    assert category_of(node(strategy="decompose")) == "delegated"
    assert category_of(node(stop_reason="model_choice")) == "answered"
    assert category_of(node(stop_reason="depth_capped")) == "forced"
    assert category_of(node(stop_reason="budget_floor")) == "forced"
    assert category_of(node(stop_reason="budget_exhausted")) == "forced"


def test_failed_nodes_take_the_error_category_whatever_they_decided():
    assert category_of(node(strategy="decompose", status="failed")) == "error"
    assert category_of(node(status="failed")) == "error"


def test_partial_nodes_keep_their_decision_colour():
    assert category_of(node(status="partial", strategy="decompose")) == "delegated"


def test_palette_uses_the_validated_slots():
    """These three passed the all-pairs validator in both modes; see tree.py."""
    assert CATEGORIES["delegated"]["light"] == "#2a78d6"
    assert CATEGORIES["answered"]["light"] == "#1baf7a"
    assert CATEGORIES["forced"]["light"] == "#eb6834"
    # Error is the reserved critical status colour, identical in both modes.
    assert CATEGORIES["error"]["light"] == CATEGORIES["error"]["dark"] == "#d03b3b"


def test_every_category_defines_both_modes():
    for key, spec in CATEGORIES.items():
        assert spec["light"].startswith("#") and spec["dark"].startswith("#"), key
        assert spec["label"] and spec["note"], key


# -- tree navigation -------------------------------------------------------


def test_tree_walks_parents_before_children_in_spawn_order():
    nodes = [
        node("n0", children=("n1", "n2"), strategy="decompose"),
        node("n1", "n0", 1, children=("n3",), strategy="decompose"),
        node("n3", "n1", 2),
        node("n2", "n0", 1),
    ]
    tree = DelegationTree(nodes, "n0")
    assert [n.node_id for n in tree.walk()] == ["n0", "n1", "n3", "n2"]


def test_unknown_root_is_rejected():
    with pytest.raises(KeyError):
        DelegationTree([node("n0")], "nope")


def test_dangling_child_ids_are_skipped_not_fatal():
    tree = DelegationTree([node("n0", children=("n1", "gone"))], "n0")
    assert [n.node_id for n in tree.children("n0")] == []
    assert tree.subtree_size() == 1


def test_leaves_are_the_childless_nodes():
    result = run("[c4] task")
    tree = DelegationTree.from_result(result)
    assert all(not n.children for n in tree.leaves())
    assert len(tree.leaves()) < tree.stats().node_count


# -- derived totals --------------------------------------------------------


def test_subtree_usage_sums_the_branch_not_just_the_node():
    nodes = [
        node("n0", children=("n1",), strategy="decompose",
             usage=Usage(input_tokens=100)),
        node("n1", "n0", 1, usage=Usage(input_tokens=30)),
    ]
    tree = DelegationTree(nodes, "n0")
    assert tree.node("n0").usage.billable_tokens == 100
    assert tree.subtree_usage("n0").billable_tokens == 130
    assert tree.subtree_usage("n1").billable_tokens == 30


def test_subtree_totals_match_the_run_totals():
    result = run("[c4] task")
    tree = DelegationTree.from_result(result)
    assert tree.subtree_usage().billable_tokens == result.budget_spent
    assert tree.subtree_cost() == pytest.approx(result.cost_usd)
    assert tree.subtree_size() == result.node_count


def test_stats_describe_the_shape():
    result = run("[c4] task")
    stats = DelegationTree.from_result(result).stats()

    assert stats.node_count == result.node_count
    assert stats.max_depth == result.max_depth_reached
    assert stats.leaf_count >= 2
    assert stats.branching_factor > 1
    assert sum(stats.by_category.values()) == stats.node_count
    assert sum(stats.by_stop_reason.values()) == stats.node_count


def test_stats_of_a_single_node_tree():
    stats = DelegationTree([node("n0")], "n0").stats()
    assert stats.node_count == stats.leaf_count == 1
    assert stats.max_depth == 0
    assert stats.branching_factor == 0.0


# -- ASCII -----------------------------------------------------------------


def test_ascii_shows_every_node_with_its_decision():
    result = run("[c4] task")
    tree = DelegationTree.from_result(result)
    text = render_ascii(tree)

    for n in tree.walk():
        assert n.node_id in text
        assert n.stop_reason in text
    assert "├──" in text or "└──" in text


def test_ascii_marks_degraded_nodes():
    nodes = [node("n0", children=("n1",), strategy="decompose", status="partial"),
             node("n1", "n0", 1, status="failed")]
    text = render_ascii(DelegationTree(nodes, "n0"))
    assert "~partial" in text
    assert "!failed" in text


def test_ascii_truncates_long_tasks():
    long_task = "x" * 500
    text = render_ascii(DelegationTree([node("n0", task=long_task)], "n0"), width=80)
    assert "…" in text
    assert all(len(line) < 120 for line in text.splitlines())


def test_ascii_can_omit_tasks():
    tree = DelegationTree([node("n0", task="the secret task")], "n0")
    assert "the secret task" not in render_ascii(tree, show_task=False)


def test_summary_reports_the_headline_numbers():
    result = run("[c4] task")
    text = render_summary(result)
    assert "recursive" in text and "t1" in text
    assert f"{result.budget_total:,}" in text
    assert "stop reasons:" in text


# -- HTML ------------------------------------------------------------------


def test_html_is_self_contained():
    result = run("[c4] task")
    page = render_html(result)

    assert page.startswith("<!doctype html>")
    assert page.rstrip().endswith("</html>")
    # No external anything: no network requests of any kind.
    assert "http://" not in page and "https://" not in page
    assert "<script src" not in page and "<link " not in page


def test_html_defines_both_themes_in_all_three_scopes():
    page = render_html(run("[c4] task"))
    assert "prefers-color-scheme: dark" in page
    assert ':root:not([data-theme="light"])' in page
    assert ':root[data-theme="dark"]' in page
    # Body gets an explicit background, so it never borrows the host's theme.
    assert "background: var(--plane)" in page


def test_html_declares_every_category_colour_for_both_modes():
    page = render_html(run("[c4] task"))
    for key, spec in CATEGORIES.items():
        assert f"--cat-{key}: {spec['light']}" in page
        assert f"--cat-{key}: {spec['dark']}" in page


def test_html_carries_a_legend_and_a_table_view():
    result = run("[c4] task")
    page = render_html(result)

    assert 'class="legend"' in page
    assert "<table>" in page
    # The table is the relief for sub-3:1 marks — every node must appear in it.
    body = page.split("<tbody>")[1].split("</tbody>")[0]
    for n in result.nodes:
        assert f">{n.node_id}</td>" in body


def test_html_marks_carry_hover_data():
    page = render_html(run("[c4] task"))
    assert 'id="tip"' in page
    assert "data-subtree=" in page and "data-own=" in page
    assert "mousemove" in page and "focus" in page


def test_html_nodes_are_keyboard_reachable():
    page = render_html(run("[c4] task"))
    assert page.count('tabindex="0"') == run("[c4] task").node_count


def test_html_escapes_hostile_content():
    nasty = '<script>alert("x")</script> & "quotes"'
    result = result_of([node("n0", task=nasty, answer=nasty, reasoning=nasty)])
    page = render_html(result)

    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page


def test_html_sizes_nodes_by_token_spend():
    nodes = [
        node("n0", children=("n1", "n2"), strategy="decompose",
             usage=Usage(input_tokens=1000)),
        node("n1", "n0", 1, usage=Usage(input_tokens=1000)),
        node("n2", "n0", 1, usage=Usage(input_tokens=1)),
    ]
    page = render_html(result_of(nodes))
    radii = [float(r) for r in re.findall(r'<circle[^>]*r="([\d.]+)"', page)]

    assert len(radii) == 3
    assert max(radii) > min(radii), "token spend should change the mark size"
    assert min(radii) >= 8.0, "markers must not drop below the 8px floor"


def test_html_draws_one_link_per_parent_child_edge():
    result = run("[c4] task")
    page = render_html(result)
    edges = sum(len(n.children) for n in result.nodes)
    assert page.count('class="link"') == edges


def test_html_renders_a_single_node_run():
    page = render_html(run("[c1] trivial"))
    assert page.count('class="link"') == 0
    assert page.count('tabindex="0"') == 1


def test_html_reports_the_run_headline():
    result = run("[c4] task")
    page = render_html(result)
    assert f"{result.budget_total:,}" in page
    assert f"{result.budget_spent:,}" in page
    assert result.status in page


def test_status_tile_explains_a_degraded_run():
    nodes = [
        node("n0", children=("n1", "n2"), strategy="decompose", status="partial"),
        node("n1", "n0", 1, status="failed", answer=""),
        node("n2", "n0", 1),
    ]
    page = render_html(result_of(nodes))
    assert "1 node(s) failed" in page
    assert "1 partial" in page


def test_status_tile_is_quiet_on_a_clean_run():
    assert "every node completed" in render_html(run("[c4] task"))


def test_status_tile_prefers_an_explicit_run_error():
    result = result_of([node("n0", status="failed")])
    result = RunResult(**{**result.to_dict(), "nodes": result.nodes,
                          "usage": result.usage, "error": "budget vanished"})
    assert "budget vanished" in render_html(result)
