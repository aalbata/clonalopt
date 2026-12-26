# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Tables of the paper against the result files. The cells are computed here again, without the
program that writes the tables."""

import csv
import re
from pathlib import Path

import pytest

import rwcop

from clonalopt.references import reference_value, relative_gap

ROOT = Path(__file__).resolve().parents[2]
RESULTS, TABLES = ROOT / "clonalopt" / "evaluation" / "results", ROOT / "paper" / "tables"
METHODS = ("clonalopt", "es", "de", "isres", "cmaes", "slsqp", "random")
"""Order of the columns."""


def read(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cells(name):
    """Cells of a table by problem, without the first column."""
    lines = (TABLES / f"{name}.tex").read_text(encoding="utf-8").splitlines()
    table = [line.removesuffix(r" \\").split(" & ") for line in lines if re.match(r"RC\d\d", line)]
    return {first[:4]: rest for first, *rest in table}


def comparison(budget):
    """Rows of the comparison by method and problem. Each row also holds the median run of clonalopt."""
    rows = {(r["method"], r["problem"]): r for r in read("comparison.csv") if int(r["budget"]) == budget}
    return {**rows, **{("clonalopt", problem): r for (method, problem), r in rows.items() if method == "es"}}


@pytest.mark.parametrize("budget, name", ((10_000, "comparison_gap_10k"), (100_000, "comparison_gap_100k")))
def test_the_tables_of_the_gaps_show_the_median_run_of_every_method(budget, name):
    rows, table = comparison(budget), cells(name)
    assert len(table) == 57
    for p in rwcop.all_problems():
        values = []
        for method, text in zip(METHODS, table[p.id], strict=True):
            row, side = rows[method, p.id], "clonalopt" if method == "clonalopt" else "method"
            where = f"{p.id}, {method}: {text}"
            number = re.search(r"(-?\d\.\d)\\times10\^\{(-?\d+)\}", text)
            if float(row[f"{side}_median_v"]) > 0.0:
                assert "none" in text, where
                values.append(None)
            else:
                gap = relative_gap(float(row[f"{side}_median_f"]), reference_value(p))
                if number:
                    values.append(float(f"{number[1]}e{number[2]}"))
                    assert abs(gap) >= 1e-8 and values[-1] == float(f"{gap:.1e}"), where
                else:
                    assert abs(gap) < 1e-8 and "<10^{-8}" in text, where
                    values.append(0.0)
            sign = re.search(r"\\,\$([+-])\$$", text)
            better = {"method better": "+", "clonalopt better": "-"}.get(row["result"]) if side == "method" else None
            assert (sign and sign[1]) == better, where
        smallest = min((v for v in values if v is not None), default=None)
        assert ["mathbf" in text for text in table[p.id]] == [v is not None and v == smallest for v in values], p.id


def test_the_table_of_the_feasible_runs_shows_every_method():
    rows, table = {budget: comparison(budget) for budget in (10_000, 100_000)}, cells("comparison_feasible")
    assert len(table) == 57
    for problem, shown in table.items():
        assert [int(n) for n in shown] == [
            int(rows[budget][method, problem]["clonalopt_feasible_runs" if method == "clonalopt" else "method_feasible_runs"])
            for budget in rows for method in METHODS]


def test_the_table_of_the_repairs_counts_the_runs_made_feasible():
    summary = {(r["search"], r["problem"]): r for r in read("local_search_summary.csv")}
    searches = ("repair", "repair-scaled", "repair-keep", "repair-bounds", "repair-limits")
    table = cells("repairs")
    assert set(table) == {problem for search, problem in summary if search == "repair"}
    for problem, (dimension, equalities, infeasible, *repaired) in table.items():
        p = rwcop.get_problem(problem)
        assert (int(dimension), int(equalities)) == (p.dimension, p.n_eq)
        own = [summary[search, problem] for search in searches]
        assert {int(r["infeasible_before"]) for r in own} == {int(infeasible)}
        assert [int(n) for n in repaired] == [int(r["infeasible_before"]) - int(r["infeasible_after"]) for r in own]
