import json

import pytest

from delegator.cli import build_parser, main


def run(argv, capsys):
    code = main(argv)
    return code, capsys.readouterr()


# -- parser ----------------------------------------------------------------


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_run_defaults_match_the_documented_policy():
    args = build_parser().parse_args(["run"])
    assert args.budget == 200_000
    assert args.depth == 3
    assert args.max_output == 4_000
    assert args.min_child == 6_000
    assert args.solve_floor == 2_000
    assert args.live is False
    assert args.model == "claude-opus-5"


# -- tasks -----------------------------------------------------------------


def test_tasks_lists_the_whole_suite(capsys):
    code, out = run(["tasks"], capsys)
    assert code == 0
    assert "arithmetic" in out.out
    assert "monolith_migration" in out.out
    assert "10 tasks" in out.out


def test_tasks_verbose_shows_checks(capsys):
    _, out = run(["tasks", "-v"], capsys)
    assert "checks:" in out.out and "rubric:" in out.out


# -- run -------------------------------------------------------------------


def test_run_writes_a_report_and_results(tmp_path, capsys):
    code, out = run(
        ["run", "--tasks", "arithmetic,locking", "--budget", "60000",
         "--min-child", "4000", "--solve-floor", "1500",
         "--out", str(tmp_path), "--run-id", "r1", "--quiet"],
        capsys,
    )
    assert code == 0
    run_dir = tmp_path / "r1"
    assert (run_dir / "comparison_report.md").exists()
    assert (run_dir / "experiment.json").exists()
    assert (run_dir / "arithmetic.json").exists()
    assert (run_dir / "locking.recursive.html").exists()
    assert str(run_dir) in out.out


def test_run_can_print_the_report(tmp_path, capsys):
    _, out = run(
        ["run", "--tasks", "arithmetic", "--budget", "60000",
         "--min-child", "4000", "--solve-floor", "1500", "--out", str(tmp_path),
         "--run-id", "r1", "--quiet", "--print-report"],
        capsys,
    )
    assert "# Recursive delegation vs. a flat agent" in out.out


def test_run_reports_progress_unless_quiet(tmp_path, capsys):
    _, loud = run(["run", "--tasks", "arithmetic", "--budget", "60000",
                   "--min-child", "4000", "--solve-floor", "1500",
                   "--out", str(tmp_path), "--run-id", "a"], capsys)
    assert "[1/1] arithmetic" in loud.out

    _, quiet = run(["run", "--tasks", "arithmetic", "--budget", "60000",
                    "--min-child", "4000", "--solve-floor", "1500",
                    "--out", str(tmp_path), "--run-id", "b", "--quiet"], capsys)
    assert "[1/1] arithmetic" not in quiet.out


def test_run_rejects_an_unknown_task(tmp_path, capsys):
    code, out = run(["run", "--tasks", "not_a_task", "--out", str(tmp_path)],
                    capsys)
    assert code == 2
    assert "unknown task" in out.err


def test_no_judge_and_no_html_flags(tmp_path, capsys):
    run(["run", "--tasks", "arithmetic", "--budget", "60000",
         "--min-child", "4000", "--solve-floor", "1500", "--out", str(tmp_path),
         "--run-id", "r1", "--quiet", "--no-judge", "--no-html"], capsys)

    data = json.loads((tmp_path / "r1" / "experiment.json").read_text())
    assert data["judge_tokens"] == 0
    assert data["outcomes"][0]["pairwise"] is None
    assert not list((tmp_path / "r1").glob("*.html"))


# -- report ----------------------------------------------------------------


def test_report_rebuilds_from_saved_results(tmp_path, capsys):
    run(["run", "--tasks", "arithmetic,locking", "--budget", "60000",
         "--min-child", "4000", "--solve-floor", "1500", "--out", str(tmp_path),
         "--run-id", "r1", "--quiet"], capsys)

    code, out = run(["report", str(tmp_path / "r1")], capsys)
    assert code == 0
    assert "# Recursive delegation vs. a flat agent" in out.out
    assert "`locking`" in out.out


def test_report_round_trip_preserves_the_numbers(tmp_path, capsys):
    run(["run", "--tasks", "monolith_migration", "--budget", "60000",
         "--min-child", "4000", "--solve-floor", "1500", "--out", str(tmp_path),
         "--run-id", "r1", "--quiet"], capsys)

    original = (tmp_path / "r1" / "comparison_report.md").read_text()
    _, out = run(["report", str(tmp_path / "r1")], capsys)
    # Same data in, same report out.
    assert out.out.strip().startswith(original.strip()[:200])


def test_report_can_write_to_a_file(tmp_path, capsys):
    run(["run", "--tasks", "arithmetic", "--budget", "60000",
         "--min-child", "4000", "--solve-floor", "1500", "--out", str(tmp_path),
         "--run-id", "r1", "--quiet"], capsys)

    target = tmp_path / "out.md"
    code, out = run(["report", str(tmp_path / "r1"), "--out", str(target)], capsys)
    assert code == 0
    assert target.exists()
    assert "Wrote" in out.out


def test_report_of_a_missing_run_fails_cleanly(tmp_path, capsys):
    code, out = run(["report", str(tmp_path / "nope")], capsys)
    assert code == 2
    assert "no experiment.json" in out.err


# -- show ------------------------------------------------------------------


def test_show_prints_the_tree(tmp_path, capsys):
    run(["run", "--tasks", "monolith_migration", "--budget", "60000",
         "--min-child", "4000", "--solve-floor", "1500", "--out", str(tmp_path),
         "--run-id", "r1", "--quiet"], capsys)

    code, out = run(["show", str(tmp_path / "r1"), "monolith_migration"], capsys)
    assert code == 0
    assert "recursive" in out.out
    assert "n0" in out.out
    assert "└──" in out.out or "├──" in out.out


def test_show_can_print_the_flat_run_and_the_answer(tmp_path, capsys):
    run(["run", "--tasks", "arithmetic", "--budget", "60000",
         "--min-child", "4000", "--solve-floor", "1500", "--out", str(tmp_path),
         "--run-id", "r1", "--quiet"], capsys)

    code, out = run(["show", str(tmp_path / "r1"), "arithmetic",
                     "--system", "flat", "--answer"], capsys)
    assert code == 0
    assert "single_agent" in out.out
    assert "--- ANSWER ---" in out.out


def test_show_of_a_missing_task_fails_cleanly(tmp_path, capsys):
    code, out = run(["show", str(tmp_path), "nope"], capsys)
    assert code == 2
    assert "no results for task" in out.err


# -- demo ------------------------------------------------------------------


def test_demo_runs_one_task_per_complexity_level(tmp_path, capsys):
    code, out = run(["demo", "--out", str(tmp_path), "--no-html"], capsys)
    assert code == 0

    data = json.loads((tmp_path / "demo" / "experiment.json").read_text())
    assert [o["complexity"] for o in data["outcomes"]] == [1, 2, 3, 4, 5]
    assert "# Recursive delegation vs. a flat agent" in out.out
    assert (tmp_path / "demo" / "comparison_report.md").exists()
