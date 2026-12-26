# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The check of the best designs reports every kind of difference from the official code. The values
of the official code are replaced by those of rwcop here."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import rwcop

TOOL = Path(__file__).resolve().parents[1] / "tools" / "official_checks" / "check_study_designs.py"
PROBLEMS = ("RC05", "RC19")


@pytest.fixture
def check():
    spec = importlib.util.spec_from_file_location("check_study_designs", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stored_runs(path, change=lambda row: None):
    """A file of runs with random designs, among them a feasible one of RC19, and their values. The runs of
    RC05 end after 100,000 evaluations, those of RC19 later."""
    rows = []
    for name in PROBLEMS:
        p = rwcop.get_problem(name)
        u = np.random.default_rng(3).random((3, p.dimension))
        x = p.lower + u * (p.upper - p.lower)
        if name == "RC19":
            x[0] = [0.3, 5.0, 9.0, 0.3]
        e = p.evaluate(x)
        for run, (design, f, v) in enumerate(zip(x, e.f, p.violation(x))):
            row = {"problem": p.number, "run": run, "used": 100_000 if name == "RC05" else 200_000}
            for record in ("100000", "end"):
                row.update({f"f_{record}": repr(float(f)), f"v_{record}": repr(float(v)),
                            f"design_{record}": " ".join(repr(float(t)) for t in design)})
            rows.append(row)
    change(rows)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def official_values(points, values):
    """Files as evaluate_points writes them."""
    values.mkdir()
    (values / "program.txt").write_text("rwcop\n", encoding="utf-8")
    lines = ["problem,designs,inequality_values,equality_values,largest_imaginary_part,seconds"]
    for file in sorted(points.glob("RC*.csv")):
        p = rwcop.get_problem(file.stem)
        e = p.evaluate(np.loadtxt(file, delimiter=",", ndmin=2))
        table = np.column_stack([e.f, e.g, e.h])
        np.savetxt(values / file.name, table, fmt="%.17g", delimiter=",")
        lines.append(f"{p.id},{len(table)},{p.n_ineq},{p.n_eq},0,0")
    (values / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def result(check, folder, change=lambda rows: None):
    stored_runs(folder / "stored.csv")
    check.write(folder / "stored.csv", folder / "points")
    official_values(folder / "points", folder / "values")
    stored_runs(folder / "runs.csv", change)
    check.compare(folder / "runs.csv", folder / "points", folder / "values", folder / "out.csv")
    with open(folder / "out.csv", newline="", encoding="utf-8") as fh:
        return {r["problem"]: r for r in csv.DictReader(fh)}


def test_equal_values_give_no_difference(check, tmp_path):
    rows = result(check, tmp_path)
    assert list(rows) == ["RC05", "RC19"]
    assert int(rows["RC19"]["feasible_in_study"]) >= 2
    assert [r["designs"] for r in rows.values()] == ["3", "6"]
    for r in rows.values():
        assert r["feasible_in_study"] == r["feasible_in_official_code"]
        for name in ("largest_excess", "largest_objective_difference", "largest_violation_difference"):
            assert float(r[name]) < 1e-15


def test_a_wrong_objective_is_reported(check, tmp_path):
    def change(rows):
        rows[-1]["f_end"] = repr(float(rows[-1]["f_end"]) * (1 + 1e-6))
    r = result(check, tmp_path, change)["RC19"]
    assert 1e-7 < float(r["largest_objective_difference"]) < 2e-6
    assert float(r["largest_violation_difference"]) < 1e-15


def test_a_design_that_is_not_feasible_is_reported(check, tmp_path):
    def change(rows):
        row = next(r for r in rows if r["problem"] == 5 and float(r["v_100000"]) > 1.0)
        row["v_100000"] = "0.0"
    r = result(check, tmp_path, change)["RC05"]
    assert int(r["feasible_in_study"]) == int(r["feasible_in_official_code"]) + 1
    assert float(r["largest_excess"]) > 1.0 and float(r["largest_violation_difference"]) > 0.1


def test_values_of_other_designs_are_refused(check, tmp_path):
    def change(rows):
        rows[0]["design_100000"] = rows[1]["design_100000"]
    with pytest.raises(SystemExit, match="are not those of"):
        result(check, tmp_path, change)
