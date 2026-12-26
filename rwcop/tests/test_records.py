# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The stored records of the checks against the official code cover all problems and show no difference."""

import csv
from pathlib import Path

import pytest

import rwcop

OUTPUT = Path(__file__).resolve().parents[1] / "tools" / "output"


@pytest.mark.parametrize("name, designs, other", [("random_check.csv", "points", "pattern_mismatch"),
                                                  ("octave_check.csv", "designs", "other_kind")])
def test_no_value_of_the_official_code_differs(name, designs, other):
    with open(OUTPUT / name, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["problem"] for r in rows] == [p.id for p in rwcop.all_problems()]
    for r, p in zip(rows, rwcop.all_problems()):
        assert int(r["values"]) == int(r[designs]) * (1 + p.n_ineq + p.n_eq), r["problem"]
        assert int(r["outside_tolerance"]) == int(r[other]) == 0, r["problem"]


@pytest.mark.parametrize("program", ["matlab", "octave"])
def test_the_official_code_confirms_the_designs_below_the_listed_values(program):
    with open(OUTPUT / f"lower_values_{program}.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for r in rows:
        assert r["designs"] == r["feasible_in_study"] == r["feasible_in_official_code"] == "1", r["problem"]
        assert float(r["largest_excess"]) == 0.0, r["problem"]
        assert max(float(r["largest_objective_difference"]), float(r["largest_violation_difference"])) < 1e-12, r["problem"]


@pytest.mark.parametrize("program", ["matlab", "octave"])
def test_the_official_code_confirms_the_best_designs_of_the_study(program):
    with open(OUTPUT / f"study_designs_{program}.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["problem"] for r in rows] == [p.id for p in rwcop.all_problems()]
    for r, p in zip(rows, rwcop.all_problems()):
        assert int(r["designs"]) == (25 if p.max_evaluations == 100_000 else 50), r["problem"]
        assert r["feasible_in_study"] == r["feasible_in_official_code"], r["problem"]
        assert float(r["largest_excess"]) == 0.0, r["problem"]
        assert max(float(r["largest_objective_difference"]), float(r["largest_violation_difference"])) < 1e-12, r["problem"]
