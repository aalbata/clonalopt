# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The scripts of the study: random streams, scores, accounting of every method and the runner."""

import concurrent.futures
import csv
import http.client
import importlib.util
import io
import itertools
import re
import sys
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import pytest

for package in ("scipy", "pymoo", "cma"):
    pytest.importorskip(package, reason=f"the tests of the study need {package}, see requirements.txt")

import rwcop
from rwcop.budget import CountedProblem

from clonalopt import Settings
from clonalopt.algorithm import update_scale
from evaluation import acceptance
from evaluation import competition as C
from evaluation import diagnosis
from evaluation import lower_values as L
from evaluation import methods
from evaluation import protocol as P
from evaluation import robustness
from evaluation import runner
from evaluation import study
from evaluation import summarize as S
from evaluation.methods import METHODS, Box, Progress, local_search, search
from evaluation.runner import execute, run_tasks


@pytest.fixture
def tables():
    """The official data tables; a test that needs them is skipped when they cannot be obtained."""
    from rwcop.official_data import DataUnavailable, ensure_tables

    try:
        ensure_tables()
    except DataUnavailable as exc:
        pytest.skip(f"official data tables unavailable: {exc}")


class Counting:
    """A problem that counts the designs passed to it."""

    def __init__(self, number):
        self.inner, self.designs, self.outside = rwcop.get_problem(number), 0, 0
        for name in ("dimension", "lower", "upper", "n_ineq", "n_eq", "number"):
            setattr(self, name, getattr(self.inner, name))

    def evaluate(self, x):
        self.designs += len(x)
        self.outside += int(np.sum((x < self.lower) | (x > self.upper)))
        return self.inner.evaluate(x)


def test_the_development_problems_are_those_of_the_random_draw():
    assert P.draw_development_problems() == P.DEVELOPMENT_PROBLEMS
    assert len(P.OTHER_PROBLEMS) == 45


def test_the_released_settings_are_one_of_the_configurations():
    c = P.CONFIGURATIONS[P.RELEASED]
    released = Settings()
    assert all(getattr(released, name) == value for name, value in c.items())
    assert len(P.CONFIGURATIONS) == 24 and len(P.CANDIDATES) == 19 and P.RELEASED in P.CANDIDATES


def test_every_variant_differs_from_the_released_settings_and_is_valid():
    for label, options in P.VARIANTS.items():
        assert Settings(**options) != Settings(), label
    assert Settings(**P.VARIANTS["cloning-equal"]).clone_counts().sum() == 100
    assert Settings().clone_counts().sum() == 101


def test_streams_differ_between_problems_runs_and_methods():
    first = {tuple(P.run_stream(k, r, m).random(3)) for k in (1, 2) for r in (0, 1)
             for m in ("clonalopt", *P.COMPARED_METHODS)}
    assert len(first) == 2 * 2 * 7
    assert np.array_equal(P.run_stream(4, 2).random(3), P.run_stream(4, 2, "clonalopt").random(3))


def test_ranks_follow_the_feasibility_rules_and_share_ties():
    ranks = P.pooled_ranks([5.0, 1.0, 1.0, 0.0, np.inf], [0.0, 0.0, 0.0, 0.2, np.inf])
    np.testing.assert_array_equal(ranks, [3.0, 1.5, 1.5, 4.0, 5.0])
    assert P.outcome_score(1.0, 0.0, 2.0, 0.0) == 1.0 and P.outcome_score(1.0, 0.1, 9.0, 0.0) == 0.0
    assert P.outcome_score(1.0, 0.0, 1.0, 0.0) == 0.5
    scores = {1: {"a": 1.0, "b": 2.0}, 2: {"a": 3.0, "b": 2.0}}
    assert P.select(scores, {1: {"a": 2, "b": 1}, 2: {"a": 2, "b": 1}}, (1, 2))[0] == "b"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("number", [5, 17, 30])
def test_every_method_uses_exactly_the_budget_inside_the_bounds(method, number):
    if method == "isres":
        pytest.importorskip("pymoo")
    if method == "cmaes":
        pytest.importorskip("cma")
    if method in ("de", "slsqp"):
        pytest.importorskip("scipy")
    problem = Counting(number)
    counted = CountedProblem(problem, 700, (0.5, 1.0))
    search(method, counted, P.run_stream(number, 0, method))
    assert counted.used == problem.designs == 700 and problem.outside == 0
    assert [r.evaluations for r in counted.records] == [350, 700]
    assert counted.records[-1].violation == counted.best_violation


def test_failed_evaluations_reach_the_libraries_as_large_finite_numbers():
    class Failing:
        dimension, lower, upper, n_ineq, n_eq = 1, np.zeros(1), np.ones(1), 1, 0

        def evaluate(self, x):
            f = np.where(x[:, 0] < 0.5, np.nan, x[:, 0])
            return rwcop.Evaluation(f, np.full((len(x), 1), -1.0), np.empty((len(x), 0)))

    box = Box(CountedProblem(Failing(), 10))
    f, g, h = box.values(np.array([[0.1], [0.9]]))
    assert f[0] == 1e30 and g[0, 0] == 1e30 and f[1] == 0.9 and g[1, 0] == -1.0


def test_local_search_finds_the_optimum_of_the_truss():
    pytest.importorskip("scipy")
    problem = rwcop.get_problem(20)
    counted = CountedProblem(problem, 2000)
    local_search(counted, np.array([0.9, 0.5]))
    assert counted.best_feasible and counted.best_f == pytest.approx(problem.best_known, rel=1e-5)


def test_scaling_lets_slsqp_solve_a_linear_program(tables):
    pytest.importorskip("scipy")
    problem, start = rwcop.get_problem(52), P.run_stream(52, 0, "slsqp").random(59)
    ends = {}
    for scaling in ("none", "objective", "all"):
        counted = CountedProblem(problem, 5000)
        local_search(counted, start, scaling=scaling)
        ends[scaling] = counted.best_f if counted.best_feasible else None
    assert ends["none"] is None
    assert ends["objective"] == pytest.approx(problem.best_known, rel=1e-3) == ends["all"]


def test_scaling_leaves_small_derivatives_as_they_are():
    pytest.importorskip("scipy")
    designs = []
    for options in ({}, {"scaling": "all", "gradient": 1e6}):
        counted = CountedProblem(rwcop.get_problem(20), 2000)
        local_search(counted, np.array([0.9, 0.5]), **options)
        designs.append((counted.used, *counted.best_x))
    assert designs[0] == designs[1]
    with pytest.raises(ValueError, match="unknown scaling: both"):
        local_search(CountedProblem(rwcop.get_problem(20), 10), np.array([0.9, 0.5]), scaling="both")


class Balance:
    """Two linear equality constraints: h1 = u1 + u2 - 1 = 0 and h2 = u1 - u2 + u3 = 0."""

    def __init__(self):
        self.dimension, self.n_ineq, self.n_eq, self.number = 3, 0, 2, 0
        self.lower, self.upper = np.zeros(3), np.ones(3)

    def evaluate(self, x):
        h = np.column_stack([x[:, 0] + x[:, 1] - 1.0, x[:, 0] - x[:, 1] + x[:, 2]])
        return rwcop.Evaluation(np.zeros(len(x)), np.zeros((len(x), 0)), h)


step_within_limits = partial(diagnosis.changed_step, **diagnosis.CHANGES["repair-limits"])


@pytest.mark.parametrize("change", ["repair-keep", "repair-limits"])
def test_the_changed_repair_step_keeps_equality_constraints_that_are_met(change):
    jacobian = np.array([[1.0, 1.0, 0.0], [1.0, -2.0, 1.0]])
    u, g, h = np.array([0.2, 0.6, 0.4]), np.zeros(0), np.array([-0.2, 0.0])
    changed = jacobian @ diagnosis.changed_step(u, g, h, jacobian, **diagnosis.CHANGES[change])
    assert changed[0] == pytest.approx(0.2) and changed[1] == pytest.approx(0.0, abs=1e-12)
    for step in (diagnosis.step_of_clonalopt(u, g, h, jacobian), diagnosis.changed_step(u, g, h, jacobian, within=True)):
        assert jacobian[0] @ step == pytest.approx(0.2) and jacobian[1] @ step == pytest.approx(-0.1)


def test_only_the_lengths_of_the_gradients_separate_the_scaled_step_from_that_of_clonalopt():
    rng = np.random.default_rng(3)
    for _ in range(50):
        jacobian = rng.standard_normal((3, 5))
        u, g, h = rng.random(5), rng.normal(size=2), rng.normal(size=1)
        u[0] = 0.0
        size = np.linalg.norm(jacobian, axis=1)
        unit = jacobian / size[:, None]
        own = diagnosis.step_of_clonalopt(u, g / size[:2], h / size[2:], unit)
        np.testing.assert_allclose(diagnosis.changed_step(u, g, h, jacobian), own, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("change", ["repair-bounds", "repair-limits"])
def test_the_changed_repair_step_stays_within_the_bounds(change):
    jacobian = np.array([[1.0, 1.0, 0.0]])
    u = np.array([0.95, 0.2, 0.5])
    h = np.array([-0.6])
    changed = u + diagnosis.changed_step(u, np.zeros(0), h, jacobian, **diagnosis.CHANGES[change])
    assert changed.min() >= 0.0 and changed.max() <= 1.0 and changed[:2].sum() == pytest.approx(1.75)
    for step in (diagnosis.step_of_clonalopt(u, np.zeros(0), h, jacobian), diagnosis.changed_step(u, np.zeros(0), h, jacobian, keep=True)):
        assert (u + step).max() > 1.0 and np.clip(u + step, 0.0, 1.0)[:2].sum() < 1.55


def test_the_changed_repair_step_does_not_break_an_inequality():
    jacobian = np.array([[1.0, 0.0], [1.0, 1.0]])
    u, g, h = np.array([0.4, 0.2]), np.array([-0.05]), np.array([-0.4])
    for change in diagnosis.CHANGES.values():
        step = diagnosis.changed_step(u, g, h, jacobian, **change)
        assert g[0] + jacobian[0] @ step <= 0.0 and jacobian[1] @ step == pytest.approx(0.4)
        assert np.all(diagnosis.changed_step(u, np.array([-1.0]), np.array([0.0]), np.zeros((2, 2)), **change) == 0.0)


@pytest.mark.parametrize("step", [diagnosis.step_of_clonalopt, diagnosis.changed_step, step_within_limits])
def test_a_repeated_repair_counts_its_evaluations_and_ends_with_a_feasible_design(step):
    counted = CountedProblem(Balance(), 100)
    diagnosis.repeat_repair(counted, np.array([0.3, 0.3, 0.2]), step)
    assert counted.best_violation == 0.0
    assert counted.used == 1 + (3 + 1) + 1


def test_scaled_constraints_keep_the_feasible_designs_and_the_objective():
    truss = rwcop.get_problem(20)
    scaled = diagnosis.ScaledConstraints(truss, np.array([1e3, 0.5, 20.0]))
    x = truss.lower + np.random.default_rng(2).random((200, 2)) * (truss.upper - truss.lower)
    a, b = truss.evaluate(x), scaled.evaluate(x)
    np.testing.assert_array_equal(a.f, b.f)
    np.testing.assert_allclose(b.g * [1e3, 0.5, 20.0], a.g, rtol=1e-14)
    np.testing.assert_array_equal(a.g <= 0.0, b.g <= 0.0)


def test_a_run_with_scaled_constraints_reports_the_original_violation(monkeypatch):
    monkeypatch.setattr(diagnosis, "LIMIT", 300)
    middle = 0.5 * (rwcop.get_problem(26).lower + rwcop.get_problem(26).upper)
    rounded = diagnosis.run_with_scaled_constraints((26, 0, " ".join(map(repr, map(float, middle)))))
    scales, counted = [], CountedProblem(rwcop.get_problem(26), 300)
    search("clonalopt", counted, P.run_stream(26, 0, "clonalopt"), {}, lambda info: scales.append(info.scale))
    # All gradients of RC26 are zero, so nothing is scaled and the run is that of the default settings
    assert [rounded["f"], rounded["v"], rounded["scale"]] == [repr(counted.best_f), repr(counted.best_violation), repr(scales[-1])]
    truss = diagnosis.run_with_scaled_constraints((20, 3, "0.9 0.5"))
    assert float(truss["v"]) == 0.0 and 263.0 < float(truss["f"]) < 280.0 and 0.0 < float(truss["scale"]) <= np.e


def test_the_summary_of_the_scaled_constraints_counts_pairs(monkeypatch, tmp_path):
    base = {k: [(S.REFERENCE[k] + 1.0, 0.0), (S.REFERENCE[k] + 1.0, 0.0), (S.REFERENCE[k], 0.2)] for k in S.PROBLEMS}
    lines = ["problem,run,f,v,scale"]
    for k in (18, 20):
        for run, (f, v) in enumerate([(S.REFERENCE[k], 0.0), (S.REFERENCE[k] + 1.0, 0.0), (S.REFERENCE[k], 0.3)]):
            lines.append(f"{k},{run},{f!r},{v!r},0.1")
    (tmp_path / "scaled_constraints.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(S, "RESULTS", tmp_path)
    rows = S.scaled_rows({100_000: base})
    assert [r["problem"] for r in rows] == ["RC18", "RC20", "all"]
    for r, runs in zip(rows, (3, 3, 6)):
        assert (r["runs"], r["wins"], r["ties"], r["losses"]) == (runs, runs // 3, runs // 3, runs // 3)
        assert r["feasible_before"] == r["feasible_after"] == 2 * runs // 3
        assert r["p"] == 1.0
    assert rows[0]["near_before"] == rows[0]["near_after"] == 2 and rows[1]["near_before"] == 2
    assert rows[0]["median_gap_after"] == pytest.approx(1.0 / S.REFERENCE[18]) and rows[-1]["median_gap_after"] == ""


def test_the_diagnosis_describes_what_hinders_gradients():
    class Awkward:
        """The third equality constraint is the sum of the others, and f jumps at u1 = 0.5."""
        dimension, lower, upper, n_ineq, n_eq, number = 3, np.zeros(3), np.full(3, 2.0), 1, 3, 0

        def evaluate(self, x):
            h = np.column_stack([x[:, 0] - x[:, 1], 3.0 * x[:, 2] - 1.0, x[:, 0] - x[:, 1] + 3.0 * x[:, 2] - 1.0])
            return rwcop.Evaluation(x[:, 1] + 5.0 * (x[:, 0] > 1.0), 1e-3 * x[:, :1] - 1.0, h)

    seen = diagnosis.describe(Awkward(), np.array([0.5, 0.25, 0.5]))
    assert seen["dependent"] == 1 and seen["jumps"] == 1
    assert float(seen["gradient_ratio"]) == pytest.approx(np.sqrt(11.0) / 1e-3, rel=1e-5)
    seen = diagnosis.describe(Awkward(), np.array([0.4, 0.25, 0.5]))
    assert seen["jumps"] == 0
    rounded = diagnosis.describe(rwcop.get_problem(26), np.full(22, 0.4))
    assert rounded == {"gradient_ratio": "", "dependent": 0, "jumps": 0}


def test_better_copies_become_rarer_with_longer_steps():
    class Sphere:
        dimension, lower, upper, n_ineq, n_eq, number = 10, np.zeros(10), np.ones(10), 0, 0, 0

        def evaluate(self, x):
            return rwcop.Evaluation(np.sum((x - 0.5) ** 2, axis=1), np.zeros((len(x), 0)), np.zeros((len(x), 0)))

    u = np.full(10, 0.4)
    found = [diagnosis.better_copies(Sphere(), u, step, np.random.default_rng(5)) for step in (1.0, 0.1, 1e-3, 1e-6)]
    assert found[0] == 0 and found[1] < found[2] and 35 <= found[2] <= 65 and 35 <= found[3] <= 65
    assert diagnosis.better_copies(Sphere(), np.full(10, 0.5), 1e-3, np.random.default_rng(5)) == 0
    # Copies that violate an equality constraint are repaired before they are compared
    problem, u = Balance(), np.array([0.5, 0.5, 0.5])
    assert diagnosis.better_copies(problem, u, 1e-3, np.random.default_rng(5)) > 0


def test_the_searches_of_the_diagnosis_never_return_a_worse_design():
    x = rwcop.get_problem(1).lower + 0.5 * (rwcop.get_problem(1).upper - rwcop.get_problem(1).lower)
    design = " ".join(repr(float(t)) for t in x)
    for search in diagnosis.SEARCHES:
        r = diagnosis.refine((search, 1, 0, design, {} if search.startswith("slsqp") else None))
        assert (float(r["v_after"]), float(r["f_after"])) <= (float(r["v_before"]), float(r["f_before"]))
        assert r["search"] == search and 0 < r["evaluations"] < diagnosis.LIMIT


def test_a_constraint_that_is_zero_up_to_rounding_is_not_tightened(monkeypatch):
    optimize = pytest.importorskip("scipy.optimize")

    class Rounding:
        dimension, lower, upper, n_ineq, n_eq = 1, np.zeros(1), np.ones(1), 2, 0

        def evaluate(self, x):
            zero = 1e-15 * np.sign(x[:, 0] - 0.25 - 1e-9)
            return rwcop.Evaluation(x[:, 0], np.column_stack([zero, x[:, 0] - 0.5]), np.empty((len(x), 0)))

    seen = []
    monkeypatch.setattr(optimize, "minimize", lambda f, start, constraints, **options: seen.append(constraints[0]["fun"](start)))
    for tolerance in (1e-6, 1e-12):
        local_search(CountedProblem(Rounding(), 10), np.array([0.25]), tolerance=tolerance)
    np.testing.assert_array_equal(seen, [[1e-15, 0.25 - 1e-6], [1e-15, 0.25 - 1e-12]])


def small_tasks():
    released = study.tasks([("released", "clonalopt", {})], problems=(17, 20), runs=2, levels=(100, 400),
                           keep_design=False)
    return released + study.tasks([("random", "random", {})], problems=(20,), runs=1, levels=(100, 400))


def test_the_runner_writes_ordered_rows_and_continues_an_interrupted_study(tmp_path):
    path = run_tasks("small", small_tasks()[:2], 1, tmp_path)
    first = path.read_text(encoding="utf-8").splitlines()
    path = run_tasks("small", small_tasks()[:4], 2, tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[:3] == first and len(lines) == 5 and not (tmp_path / "runs_small.partial").exists()
    rows = list(csv.DictReader(lines))
    assert [(r["problem"], r["run"]) for r in rows] == [("17", "0"), ("17", "1"), ("20", "0"), ("20", "1")]
    for r in rows:
        assert r["status"] == "ok" and r["used"] == "400" and float(r["f_400"]) == float(r["f_end"])
        assert sum(int(r[n]) for n in ("initial", "clones", "gradients", "repair", "newcomers")) == 400


def test_an_incomplete_last_row_is_repeated(tmp_path):
    whole = run_tasks("small", small_tasks()[:3], 1, tmp_path).read_bytes()
    lines = whole.splitlines(keepends=True)
    (tmp_path / "runs_small.csv").unlink()
    (tmp_path / "runs_small.partial").write_bytes(b"".join(lines[:3]) + lines[3][:20])
    assert run_tasks("small", small_tasks()[:3], 1, tmp_path).read_bytes() == whole


def test_stored_runs_with_other_options_are_repeated(tmp_path):
    def two(population, **keep):
        return study.tasks([("es", "es", {"population": population})], problems=(17,), runs=2, levels=(200,), **keep)
    first = run_tasks("small", two(10, keep_options=True), 1, tmp_path).read_bytes()
    assert b"es population=10" in first
    path = run_tasks("small", two(20, keep_options=True), 1, tmp_path)
    other = path.read_bytes()
    assert other != first and b"es population=20" in other
    path.unlink()
    assert run_tasks("small", two(20, keep_options=True), 1, tmp_path).read_bytes() == other
    # A file without the column does not say how its runs were made
    run_tasks("small", two(20), 1, tmp_path)
    path.unlink()
    without = run_tasks("small", two(20), 1, tmp_path).read_bytes()
    assert b"population" not in without and run_tasks("small", two(20, keep_options=True), 1, tmp_path).read_bytes() == other


class Asked:
    """A problem that counts how often the same design is evaluated."""

    def __init__(self, problem):
        self.problem, self.seen, self.repeated = problem, set(), 0

    def __getattr__(self, name):
        return getattr(self.problem, name)

    def evaluate(self, x):
        for design in np.atleast_2d(x):
            self.repeated += design.tobytes() in self.seen
            self.seen.add(design.tobytes())
        return self.problem.evaluate(x)


@pytest.mark.parametrize("handling", ["each", "mean"])
@pytest.mark.parametrize("problem", [7, 18])
def test_differential_evolution_pays_once_for_a_design(problem, handling):
    pytest.importorskip("scipy")
    asked = Asked(rwcop.get_problem(problem))       # RC07 stays without a feasible design here, RC18 does not
    counted = CountedProblem(asked, 3000)
    search("de", counted, np.random.default_rng(1), {"popsize": 5, "handling": handling})
    assert counted.used == 3000 and asked.repeated == 0 and counted.best_feasible == (problem == 18)


def test_the_mean_violation_lets_differential_evolution_accept_infeasible_designs(monkeypatch):
    """RC07 has 38 equality constraints. No new design violates each of them at most as much as an old one."""
    pytest.importorskip("scipy")
    converged, violations = Box.converged, []

    def record(self, designs, f, v):
        violations.append(np.sort(v))
        return converged(self, designs, f, v)
    monkeypatch.setattr(Box, "converged", record)
    ends = {}
    for handling in ("each", "mean"):
        violations.clear()
        search("de", CountedProblem(rwcop.get_problem(7), 3000), np.random.default_rng(1),
               {"popsize": 5, "handling": handling})
        changes = np.diff(violations, axis=0)
        assert np.all(changes <= 0.0)
        assert np.any(changes) == (handling == "mean")
        ends[handling] = violations[-1]
    assert np.all(ends["mean"] < ends["each"])


@pytest.mark.parametrize("handling", ["each", "mean"])
def test_counting_the_accepted_designs_does_not_change_the_run(tables, handling):
    options = dict(strategy="best1bin", popsize=5, recombination=0.7, tolerance=0.0, handling=handling)
    counted = CountedProblem(rwcop.get_problem(34), 3_000)
    search("de", counted, P.run_stream(34, 0, "de"), options)
    row = acceptance.count((34, 0, options, 3_000))
    assert (row["f_end"], row["v_end"]) == (repr(counted.best_f), repr(counted.best_violation))
    assert row["new_designs"] == 3 * 590        # generations 2 to 4 of 5 x 118 designs
    assert row["accepted"] == 0 if handling == "each" else 0 < row["accepted"] < row["new_designs"]


def test_the_best_candidate_with_separate_constraints_is_counted(monkeypatch):
    labels = [P.options_label("de", o) for o in P.COMPARED_OPTIONS["de"]]
    scores = {label: 100.0 + i for i, label in enumerate(labels)}
    mean = next(label for label in labels if label.endswith("handling=mean"))
    scores[mean], scores[labels[7]] = 1.0, 2.0
    rows = [{"candidate": label, "score_10000": s} for label, s in (("es population=10", 0.5), *scores.items())]
    monkeypatch.setattr(acceptance, "outcomes", lambda name: name)
    monkeypatch.setattr(acceptance, "selection_rows", lambda *runs: rows)
    assert P.options_label("de", acceptance.best_separate()) == labels[7]


def test_only_feasible_runs_clearly_below_the_best_known_value_are_reported():
    listed = S.REFERENCE[50]                    # 0.01505147, so the margin is 1e-6
    rows = [{"label": label, "problem": "50", "run": str(run), "f_100000": repr(f), "v_100000": repr(v)}
            for label, run, f, v in (("es", 3, listed - 2e-6, 0.0), ("slsqp", 1, listed - 1e-3, 0.0),
                                     ("slsqp", 2, listed - 5e-7, 0.0), ("de", 4, listed - 1e-2, 1e-9),
                                     ("released", 0, listed, 0.0))]
    assert L.lower_runs(rows) == {50: [(listed - 1e-3, "slsqp", 1), (listed - 2e-6, "es", 3)]}
    assert L.lower_runs(rows[2:]) == {}


@pytest.mark.parametrize("label, method, name", [("slsqp", "slsqp", "slsqp"), ("released", "clonalopt", "clonalopt")])
def test_the_lowest_run_is_repeated_with_its_random_stream(monkeypatch, tmp_path, label, method, name):
    f = S.REFERENCE[50] - 1e-3
    stored = {"label": label, "problem": "50", "run": "7", "f_100000": repr(f), "v_100000": "0.0"}
    task = dict(label=label, problem=50, run=7, method=method, options={}, stream=method, levels=P.LEVELS,
                budget=100_000, keep_design=False, keep_options=False)
    done = []

    def run(task):
        done.append(task)
        return {"options": method, "used": 100_000, "f_100000": repr(f), "v_100000": "0.0", "design_100000": "1.0 2.0"}

    monkeypatch.setattr(L, "RESULTS", tmp_path)
    monkeypatch.setattr(L, "read_rows", lambda path: [stored] * (path.name == f"runs_{'released' if label == 'released' else 'comparison'}.csv"))
    monkeypatch.setattr(L.study, "experiment", lambda experiment: [dict(task, run=r) for r in range(25)])
    monkeypatch.setattr(L, "execute", run)
    L.main([])
    assert len(done) == 1 and (done[0]["run"], done[0]["stream"], done[0]["keep_design"]) == (7, method, True)
    row, = csv.DictReader(open(tmp_path / "lower_values.csv", encoding="utf-8"))
    assert (row["method"], row["run"], row["runs"], row["design_100000"]) == (name, "7", f"{name} 1", "1.0 2.0")
    assert float(row["listed"]) == S.REFERENCE[50] and float(row["f_100000"]) == f


def test_differential_evolution_refuses_an_unknown_handling():
    pytest.importorskip("scipy")
    with pytest.raises(ValueError, match="unknown handling"):
        search("de", CountedProblem(rwcop.get_problem(18), 100), np.random.default_rng(1), {"handling": "none"})


@pytest.mark.parametrize("method, options, package", [
    ("de", {"popsize": 2, "tolerance": 0.0}, "scipy"), ("isres", {"offspring": 25, "ranking_probability": 0.0}, "pymoo")])
def test_a_search_that_has_converged_starts_again(method, options, package, monkeypatch):
    pytest.importorskip(package)
    ended, converged = [], Box.converged

    def record(self, *values):
        ended.append(converged(self, *values))
        return ended[-1]
    monkeypatch.setattr(Box, "converged", record)
    counted = CountedProblem(rwcop.get_problem(31), 15000)
    search(method, counted, np.random.default_rng(1), options)
    assert counted.used == 15000 and sum(ended) > 1
    assert not ended[ended.index(True) + 1]             # the next population is a new one


def test_a_search_without_a_better_design_ends_after_the_number_of_generations_of_the_cma_package():
    cma = pytest.importorskip("cma")
    box = Box(CountedProblem(rwcop.get_problem(12), 100))
    for size in (7, 14, 105):
        progress = Progress(box, size)
        strategy = cma.CMAEvolutionStrategy(7 * [0.5], 0.3, {"popsize": size, "verbose": -9, "verb_log": 0})
        assert progress.patience == strategy.opts["tolstagnation"]
    progress.patience = 3
    designs = np.random.default_rng(1).random((2, 7))
    generations = [([5.0, 9.0], [0.0, 0.0]), ([5.0, 7.0], [0.0, 0.0]),      # only the second design gets better
                   ([4.0, 7.0], [0.1, 0.0]),                                # a lower objective, but infeasible
                   ([4.9, 7.0], [0.0, 0.0]), ([4.9, 7.0], [0.0, 0.0]),      # better, and then nothing new
                   ([6.0, 7.0], [0.0, 0.0]), ([4.9, 6.0], [0.0, 0.0])]
    assert [progress.ended(designs, f, v) for f, v in generations] == [False] * 6 + [True]


@pytest.mark.parametrize("method, options, package", [
    ("de", {"strategy": "currenttobest1bin", "popsize": 2, "tolerance": 0.0, "handling": "mean"}, "scipy"),
    ("isres", {"offspring": 25, "ranking_probability": 0.0}, "pymoo")])
def test_a_search_that_stands_still_starts_again(method, options, package, monkeypatch):
    pytest.importorskip(package)
    monkeypatch.setattr(Box, "converged", lambda *args: False)
    starts, begin = [], Progress.__init__

    def record(self, box, size):
        begin(self, box, size)
        self.patience = 20
        starts.append((box.counted.used, size))
    monkeypatch.setattr(Progress, "__init__", record)
    counted = CountedProblem(rwcop.get_problem(12), 6000)
    search(method, counted, np.random.default_rng(1), options)
    assert counted.used == 6000 and len(starts) > 1
    assert {size for _, size in starts} == {14 if method == "de" else 25}


def test_the_evolution_strategy_starts_again_only_with_restarts(monkeypatch):
    scales = []

    def record(*args):
        scales.append(update_scale(*args))
        return scales[-1]
    monkeypatch.setattr(methods, "update_scale", record)
    for options in ({}, {"restarts": True}):
        scales.clear()
        search("es", CountedProblem(rwcop.get_problem(31), 15000), np.random.default_rng(1), options)
        after = scales[scales.index(1e-8):]
        assert max(after) > 0.1 if options else max(after) < 1e-6


@pytest.mark.parametrize("method", METHODS)
def test_every_method_repeats_a_run_and_leaves_no_files(method, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for package, users in (("pymoo", ("isres",)), ("cma", ("cmaes",)), ("scipy", ("de", "slsqp"))):
        if method in users:
            pytest.importorskip(package)
    task = dict(small_tasks()[0], method=method, stream=method, problem=5, levels=(600,), budget=600)
    np.random.seed(1)
    first = execute(task)
    np.random.seed(2)                       # the global random state of NumPy plays no part
    assert execute(task) == first and first["status"] == "ok" and first["used"] == 600
    assert not any(tmp_path.iterdir())


def test_a_larger_budget_continues_the_same_run():
    short = execute(dict(small_tasks()[0], levels=(300,), budget=300))
    long = execute(dict(small_tasks()[0], levels=(300, 900), budget=900))
    assert short["f_300"] == long["f_300"] and short["v_300"] == long["v_300"]


def test_an_error_is_recorded_with_the_run():
    row = execute(dict(small_tasks()[0], options={"population": 1}))
    assert row["status"].startswith("ValueError") and row["used"] == 0


def test_an_error_before_the_first_evaluation_is_recorded_without_a_design():
    task = dict(small_tasks()[0], options={"population": 1}, levels=(100_000,), budget=100_000, keep_design=True)
    row = execute(task)
    assert row["status"].startswith("ValueError") and row["design_100000"] == row["design_end"] == ""


def test_the_tables_are_downloaded_once_before_the_processes_start(monkeypatch, tmp_path):
    from rwcop.official_data import DataUnavailable

    calls = []
    monkeypatch.setattr(runner, "ensure_tables", lambda: calls.append(1))
    runner.fetch_tables([1, 20])
    assert not calls
    runner.fetch_tables(iter([1, 34, 35]))
    assert len(calls) == 1

    def unavailable():
        raise DataUnavailable("the download failed")

    monkeypatch.setattr(runner, "ensure_tables", unavailable)
    with pytest.raises(SystemExit, match="the download failed"):
        run_tasks("small", [dict(small_tasks()[0], problem=34)], 2, tmp_path)
    assert not list(tmp_path.iterdir())


def test_statistics_of_the_summary():
    stats = pytest.importorskip("scipy.stats")

    # Holm's procedure on a worked example: 0.01, 0.02, 0.03, 0.04 with four tests
    np.testing.assert_allclose(S.holm([0.04, 0.01, 0.03, 0.02]), [0.06, 0.04, 0.06, 0.06])
    # Feasible runs rank above infeasible ones, whatever their objective
    a, b = [(100.0, 0.0)] * 25, [(1.0, 0.1)] * 25
    assert S.rank_sum(a, b) < 1e-9 and S.rank_sum(a, a) == 1.0
    x, y = list(np.arange(25.0)), list(np.arange(25.0) + 6.3)
    assert S.rank_sum([(f, 0.0) for f in x], [(f, 0.0) for f in y]) == pytest.approx(
        stats.mannwhitneyu(x, y, method="asymptotic").pvalue)
    # The interval of the counts agrees with resampling the runs
    counts, rng = [25, 25, 13, 12, 20, 0, 14, 11], np.random.default_rng(0)
    drawn = (rng.binomial(25, np.array(counts) / 25, size=(200_000, 8)) > 12).sum(axis=1)
    assert S.majority_interval(counts, 25) == tuple(np.quantile(drawn, [0.025, 0.975], method="inverted_cdf"))


def test_the_signed_rank_test_is_exact_with_ties_and_zeros():
    stats = pytest.importorskip("scipy.stats")

    different = [1, -2, 3, 4, -5, 6, 7, 8, -9, 10, 11, 12]
    assert S.signed_rank(different) == pytest.approx(stats.wilcoxon(different, method="exact").pvalue, rel=1e-12)
    rng = np.random.default_rng(5)
    for _ in range(20):
        d = rng.integers(-6, 7, 11) / 2.0
        ranks = stats.rankdata(np.abs(d)) * (d != 0)
        signs = np.array(list(itertools.product((-1, 1), repeat=11)))
        expected = np.mean(np.abs(signs @ ranks) >= abs(np.sign(d) @ ranks) - 1e-9)
        assert S.signed_rank(d) == pytest.approx(expected, rel=1e-12)
    assert S.signed_rank([0.0, 0.0]) == 1.0
    # Equal numbers of pairs won and lost have equal ranks: four values of size 3 share the rank 3.5
    pairs = [-5, -11, -9, 3, 7, 1, 4, -3, -7, 5, -3, -3]
    assert S.signed_rank(pairs) == S.signed_rank([-d for d in pairs]) == pytest.approx(0.39501953125, rel=1e-12)
    with pytest.raises(ValueError):
        S.signed_rank([0.56 - 0.5, 0.44 - 0.5])


def test_the_problems_of_a_unit_change_their_signs_together():
    stats = pytest.importorskip("scipy.stats")

    rng = np.random.default_rng(8)
    for _ in range(20):
        d, group = rng.integers(-6, 7, 14) / 2.0, rng.integers(0, 9, 14)
        signed = stats.rankdata(np.abs(d)) * np.sign(d)
        sums = np.array([signed[group == u].sum() for u in np.unique(group)])
        signs = np.array(list(itertools.product((-1, 1), repeat=len(sums))))
        expected = np.mean(np.abs(signs @ sums) >= abs(sums.sum()) - 1e-9)
        assert S.signed_rank(d, group) == pytest.approx(expected, rel=1e-12)
        assert S.signed_rank(d, range(14)) == S.signed_rank(d)
    # Six problems of one model are as little evidence as one problem, and opposite ranks of a unit cancel
    assert S.signed_rank([1, 2, 3, 4, 5, 6], [1] * 6) == 1.0 and S.signed_rank([1, 2, 3, 4, 5, 6]) == 2 / 2**6
    assert S.signed_rank([5, -5, 7, 9], [1, 1, 2, 3]) == S.signed_rank([7, 9]) == 0.5
    with pytest.raises(ValueError):
        S.signed_rank([1, 2, 3], [1, 2])
    assert S.same_sign([3, 1, -2, 0, 4], [1, 1, 1, 1, 2]) == (1 / 3, 2 / 3)
    assert S.same_sign([3, 0], [1, 1]) == ("", "")


def test_a_unit_holds_the_problems_that_the_library_computes_with_one_model():
    from rwcop import core

    models = {}
    for k in S.PROBLEMS:
        function = core._EVALUATORS[k]
        for name in function.__code__.co_names:
            helper = getattr(sys.modules[function.__module__], name, None)
            code = getattr(helper, "__code__", None)
            # A model receives the whole design and is written in the file of the problem
            if code and helper.__module__ == function.__module__ and code.co_varnames[0] == "x":
                models.setdefault((helper.__module__, name), []).append(k)
    # RC06 and RC07 share a function that only gives names to the variables
    shared = {tuple(ks) for (_, name), ks in models.items() if len(ks) > 1 and name not in ("_variable_getter", "_columns")}
    assert shared == set(S.SHARED_MODELS)
    assert S.units([34, 35, 36, 41, 42, 43, 57]) == [34, 35, 35, 41, 40, 40, 55]
    sizes = [len(set(S.units(ks))) for ks in (S.PROBLEMS, P.OTHER_PROBLEMS, P.DEVELOPMENT_PROBLEMS)]
    assert sizes == [42, 34, 10]
    readme = " ".join((Path(S.__file__).parent / "README.md").read_text(encoding="utf-8").split())
    assert ("The 57 problems form 42 units, the 45 problems not used to choose the settings form 34, and the 12 "
            "development problems form 10.") in readme
    # The test of scaled_constraints_summary.csv has no related problems
    assert not {k for ks in S.SHARED_MODELS for k in ks} & {k for k, p in S.PROBLEMS.items() if p.n_eq == 0 or k in S.ZERO_CONSTRAINTS}


def test_runs_that_differ_only_by_rounding_are_equally_good():
    pytest.importorskip("scipy")

    exact, printed = [(7049.0369540, 0.0)] * 25, [(7049.037, 0.0)] * 25
    assert S.rank_sum(exact, printed) == 1.0 and S.share_won(exact, printed) == 0.5
    assert S.score((0.0, 0.0), (9e-7, 0.0)) == 0.5 and S.score((0.0, 0.0), (2e-6, 0.0)) == 1.0
    # The margin starts at the best run, so that a run beyond it is worse than all runs within it
    runs = [(1.0, 0.0), (1.0 + 8e-7, 0.0), (1.0 + 1.6e-6, 0.0), (5.0, 0.0)]
    assert S.tied(runs) == [(1.0, 0.0), (1.0, 0.0), (1.0 + 1.6e-6, 0.0), (5.0, 0.0)]
    # Infeasible runs are compared by their violation, whatever its size
    assert S.score((1.0, 1e-9), (1.0, 2e-9)) == 1.0 and S.tied([(1.0, 0.1)]) == [(1.0, 0.1)]


def test_the_tests_of_an_experiment_are_corrected_together():
    pytest.importorskip("scipy")

    rng = np.random.default_rng(2)

    def method(shift, levels=S.P.LEVELS):
        return {b: {k: [(f, 0.0) for f in shift + rng.random(25)] for k in S.PROBLEMS} for b in levels}

    others = {"random": method(0.2), "de": method(0.0)}
    variants = {"settings": {"decay-0": method(0.1, (1_000, 10_000)), "decay-5": method(0.0, (1_000, 10_000))}}
    rows = S.overall_rows(method(0.0), method(0.1), variants, others)
    families = {}
    for r in rows:
        families.setdefault(r["family"], []).append(r)
    assert {name: len(f) for name, f in families.items()} == {
        "step-size control, 45 other problems": 3, "step-size control, development problems": 3,
        "changed settings (settings)": 4, "optimizers": 6}
    for f in families.values():
        for p in ("p", "p_separate"):
            np.testing.assert_allclose([r[p.replace("p", "p_holm", 1)] for r in f], S.holm([r[p] for r in f]))
    assert {name: (f[0]["problems"], f[0]["units"]) for name, f in families.items()} == {
        "step-size control, 45 other problems": (45, 34), "step-size control, development problems": (12, 10),
        "changed settings (settings)": (57, 42), "optimizers": (57, 42)}
    # Random search is worse on every problem, so each test has its smallest possible p-value
    worse = next(r for r in families["optimizers"] if r["comparison"] == "random" and r["same_sign_between"] == 1.0)
    assert worse["p"] == pytest.approx(2.0**-41) and worse["p_separate"] == pytest.approx(2.0**-56)
    assert all(r["effect"] > 0 and r["p_holm"] < 0.01 for r in families["optimizers"] if r["comparison"] == "random")
    assert all(r["effect"] < 0.5 for r in families["changed settings (settings)"] if r["comparison"] == "decay-0")


def test_the_other_rules_differ_in_the_margin_the_distribution_and_the_correction():
    stats = pytest.importorskip("scipy.stats")

    d = [3, -1, 4, 1, -5, 9, 2, 6, 0, 5]
    ranks = stats.rankdata(np.abs(d))
    total = ranks[np.array(d) > 0].sum() + ranks[8] / 2
    # 1 and 5 occur twice, and each pair of equal ranks lowers the variance by (2**3 - 2) / 48
    spread = (10 * 11 * 21 / 24 - 2 * (2**3 - 2) / 48) ** 0.5
    assert robustness.normal_signed_rank(d) == pytest.approx(2 * stats.norm.sf(abs(total - 10 * 11 / 4) / spread), rel=1e-12)
    assert robustness.normal_signed_rank([0, 0]) == 1.0 and robustness.normal_signed_rank(d, [1] * 10) == robustness.normal_signed_rank(d)

    rng = np.random.default_rng(3)

    def method(shift, levels=P.LEVELS):
        return {b: {k: [(f, 0.0) for f in shift + rng.random(25)] for k in S.PROBLEMS} for b in levels}

    others = {"random": method(0.2), "de": method(0.0)}
    variants = {"settings": {"decay-0": method(0.1, (1_000, 10_000)), "decay-5": method(0.01, (1_000, 10_000))}}
    data = method(0.0), method(0.1), variants, others
    rows = S.overall_rows(*data)
    together, separate = robustness.tests(*data), robustness.tests(*data, by_budget=True)
    single = 57 * 3 * len(others) + 57 * 3
    assert together.keys() == separate.keys() and len(together) == single + len(rows)
    for r in rows:
        key = "overall", f"{r['family']}: {r['comparison']}", r["budget"], "all"
        assert together[key][0] == r["p_holm"]
        family = [q["p"] for q in rows if q["family"] == r["family"]
                  and (q["budget"] == r["budget"] or r["family"].startswith("step-size control"))]
        assert separate[key][0] == S.holm(family)[family.index(r["p"])] <= r["p_holm"]


def test_repeated_short_runs_against_one_long_run():
    pytest.importorskip("scipy")

    # 12 runs per budget, so that every choice of ten short runs can be listed
    rng = np.random.default_rng(3)
    near = 1.005 * S.REFERENCE[28]
    short = [(float(f), 0.0) for f in rng.integers(17_200, 17_230, 9)] + [(near, 0.0), (1.0, 0.5), (1.0, 0.7)]
    long = [(float(f), 0.0) for f in rng.integers(17_200, 17_210, 10)] + [(1.0, 0.6), (near + 1e-3, 0.0)]
    runs = {k: short for k in S.PROBLEMS}, {k: long for k in S.PROBLEMS}
    row = {r["problem"]: r for r in S.repeated_rows(*runs)}["RC28"]
    results = [S.score(S.ordered(short[i] for i in drawn)[0], run) for r, run in enumerate(long)
               for drawn in itertools.combinations([i for i in range(12) if i != r], 10)]
    assert row["short_runs_better"] == pytest.approx(np.mean(np.array(results) == 1.0)) and row["better"] == "short runs"
    assert row["long_run_better"] == pytest.approx(np.mean(np.array(results) == 0.0)) and 0.0 in results and 0.5 in results
    assert row["feasible_short_runs"] == 1.0 and row["feasible_long_run"] == 11 / 12
    assert row["near_short_runs"] == pytest.approx(10 / 12) and row["near_long_run"] == 1 / 12


def test_the_performance_measure_of_the_suite():
    pytest.importorskip("scipy")

    # Weights by the number of variables: 27, 11, 2, 15 and 2 problems, which sum to one
    sizes = [p.dimension for p in S.PROBLEMS.values()]
    assert sum(next(w for largest, w in S.WEIGHTS if d <= largest) for d in sizes) == pytest.approx(1.0)
    # Two runs per problem. The first method is feasible with best 1, mean 2 and median 1. The second
    # is feasible in one run only: best 3, median 3 and a mean violation of 0.2. The third never is.
    methods = {"a": [(1.0, 0.0), (3.0, 0.0)], "b": [(9.0, 0.4), (3.0, 0.0)], "c": [(0.0, 0.5), (0.0, 1.5)]}
    measure = S.competition_measure({m: {1000: {k: runs for k in S.PROBLEMS}} for m, runs in methods.items()}, 1000)
    best, middle = (3.0 - 1.0) / (3.5 - 1.0), (3.0 - 1.0) / (3.5 - 1.0)
    mean = (2.0 + 0.2 - 2.0) / (2.0 + 1.0 - 2.0)
    assert measure["a"] == pytest.approx(0.0) and measure["c"] == pytest.approx(1.0)
    assert measure["b"] == pytest.approx(0.5 * best + 0.3 * mean + 0.2 * middle)
    # Equal results of all methods count as 0, and a result that is not finite as the worst
    same = {m: {1000: {k: [(1.0, 0.0)] for k in S.PROBLEMS}} for m in "ab"}
    assert S.competition_measure(same, 1000) == {"a": 0.0, "b": 0.0}
    same["b"] = {1000: {k: [(np.inf, np.inf)] for k in S.PROBLEMS}}
    assert S.competition_measure(same, 1000)["b"] == pytest.approx(1.0)


def test_the_violated_constraints_are_counted_by_size(tables):
    pytest.importorskip("scipy")

    rng = np.random.default_rng(1)
    for k in (9, 34, 56):
        p = S.PROBLEMS[k]
        x = p.lower + rng.random(p.dimension) * (p.upper - p.lower)
        e = p.evaluate(x[None])
        sizes = [g for g in e.g[0] if g > 0] + [abs(h) for h in e.h[0] if abs(h) > 1e-4]
        expected = sum(s > 1 for s in sizes), sum(0.01 <= s <= 1 for s in sizes), sum(s < 0.01 for s in sizes)
        assert S.violated(k, " ".join(repr(float(t)) for t in x)) == expected and sum(expected) == len(sizes)


def test_the_groups_of_problems_cover_the_suite():
    pytest.importorskip("scipy")

    for group in ("category", "variables", "equality constraints", "rounded variables"):
        members = [k for g, _, m in S.groups() if g == group for k in m]
        assert sorted(members) == list(range(1, 58))


# published runs of the 2020 competition

def workbook(*sheets):
    """Smallest .xlsx file with the given sheets; text cells use the table of shared strings."""
    texts, buffer = [], io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as book:
        for number, rows in enumerate(sheets, 1):
            lines = []
            for r, values in enumerate(rows, 1):
                cells = []
                for k, value in enumerate(values):
                    place = (chr(64 + k // 26) if k >= 26 else "") + chr(65 + k % 26) + str(r)
                    if isinstance(value, str):
                        texts.append(value)
                        cells.append(f'<c r="{place}" t="s"><v>{len(texts) - 1}</v></c>')
                    else:
                        cells.append(f'<c r="{place}"><v>{value!r}</v></c>')
                lines.append(f'<row r="{r}">{"".join(cells)}</row>')
            book.writestr(f"xl/worksheets/sheet{number}.xml",
                          f'<worksheet xmlns="{C.CELL[1:-1]}"><sheetData>{"".join(lines)}</sheetData></worksheet>')
        items = "".join(f"<si><t>{text}</t></si>" for text in texts)
        book.writestr("xl/sharedStrings.xml", f'<sst xmlns="{C.CELL[1:-1]}">{items}</sst>')
    return buffer.getvalue()


def published_file(f, v):
    """Archive like the one of the organizers, with the same two sheets for every algorithm."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for _, name, _ in C.ENTRIES.values():
            archive.writestr(f"Code used For Ranking/{name}", workbook(f, v))
    return buffer.getvalue()


def test_published_runs_are_read_with_their_missing_values():
    f = [[float(100 * r + k) for k in range(57)] for r in range(25)]
    v = [[0.0] * 57 for _ in range(25)]
    v[3][30] = 0.25
    f[0][23] = "nan"                      # objective missing, no violation given
    f[1][26], v[1][26] = "nan", 12345.0   # objective missing, violation given
    f[2][32], v[2][32] = "nan", "nan"
    runs = C.published_runs(published_file(f, v))
    assert set(runs) == set(C.ENTRIES)
    r = runs["SASS"]
    assert len(r) == 57 and all(len(x) == 25 for x in r.values())
    assert r[1][24] == (2400.0, 0.0) and r[57][0] == (56.0, 0.0) and r[31][3] == (330.0, 0.25)
    assert r[24][0] == (np.inf, np.inf) and r[27][1] == (np.inf, 12345.0) and r[33][2] == (np.inf, np.inf)


def test_a_published_file_of_another_shape_is_refused():
    with pytest.raises(SystemExit, match="25 runs of 57 problems"):
        C.published_runs(published_file([[1.0] * 56] * 25, [[0.0] * 56] * 25))


def test_only_the_expected_file_of_published_runs_is_used(tmp_path, monkeypatch):
    copy = tmp_path / "runs.zip"
    copy.write_bytes(b"something else")
    with pytest.raises(SystemExit, match="checksum"):
        C.obtain(copy)
    with pytest.raises(SystemExit, match="--from-zip"):
        C.obtain(tmp_path / "missing.zip")

    def broken(*_, **__):
        raise http.client.IncompleteRead(b"half", 100)

    monkeypatch.setattr(C.urllib.request, "urlopen", broken)
    with pytest.raises(SystemExit, match="--from-zip FILE"):
        C.obtain()


def test_comparison_with_the_published_runs():
    best = {k: S.REFERENCE[k] for k in S.PROBLEMS}
    ours = {k: [(best[k] + r * 1e-9, 0.0) for r in range(25)] for k in best}
    worse = {k: [(best[k] + 5.0 * max(1.0, abs(best[k])) + r, 0.0) for r in range(25)] for k in best}
    never = {k: [(0.0, 1.0 + r) for r in range(25)] for k in best}
    rows, problems = C.compare(ours, {"SASS": worse, "FCHA": never, "VMCH": ours})
    by = {r["algorithm"]: r for r in rows}
    assert list(by) == ["clonalopt", "SASS", "FCHA", "VMCH"]
    # Three problems are left out, because published runs of them belong to another version
    assert set(C.LEFT_OUT) == {22, 28, 30} and [p["problem"] for p in problems if not p["compared"]] == ["RC22", "RC28", "RC30"]
    assert by["clonalopt"]["feasible_in_most_runs"] == by["clonalopt"]["near_best_known"] == 54
    assert by["SASS"]["near_best_known"] == 0 and by["SASS"]["feasible_rate"] == 1.0
    assert by["FCHA"]["feasible_in_most_runs"] == 0
    results = [[by[m][c] for c in ("clonalopt_better", "no_significant_difference", "clonalopt_worse")] for m in ("SASS", "FCHA", "VMCH")]
    assert results == [[54, 0, 0], [54, 0, 0], [0, 54, 0]]
    assert by["clonalopt"]["measure"] == by["VMCH"]["measure"] < by["SASS"]["measure"] < by["FCHA"]["measure"]
    everywhere = S.competition_measure({m: {1: runs} for m, runs in (("clonalopt", ours), ("SASS", worse), ("FCHA", never), ("VMCH", ours))}, 1)
    assert {m: r["measure_all_problems"] for m, r in by.items()} == everywhere
    assert problems[17]["problem"] == "RC18" and problems[17]["lowest_published"] == best[18]
    assert problems[0]["FCHA_median_gap"] == "" and problems[0]["FCHA_feasible_runs"] == 0
    rows, _ = C.compare(worse, {"SASS": ours})
    assert rows[1]["clonalopt_worse"] == 54
    # Feasible runs below the best known value are counted when they lie below it by more than the margin
    unit = 1e-6 * max(1.0, abs(best[18]))
    lower = {**ours, 18: [(best[18] - 0.5 * unit, 0.0), (best[18] - 2.0 * unit, 0.0), (best[18] - 9.0, 1e-3)] + ours[18][3:]}
    counts = {p["problem"]: p["SASS_runs_below"] for p in C.compare(ours, {"SASS": lower})[1]}
    assert counts["RC18"] == 1 and sum(counts.values()) == 1
    # Runs of a problem that is left out change only the measures over all problems
    other = {**worse, 22: ours[22]}
    first, second = C.compare(ours, {"SASS": worse, "VMCH": ours})[0], C.compare(ours, {"SASS": other, "VMCH": ours})[0]
    changed = {c for a, b in zip(first, second) for c in a if a[c] != b[c]}
    assert changed == {"recomputed_measure", "measure_all_problems"}


def reproduction_script():
    path = Path(__file__).resolve().parents[2] / "reproduce.py"
    spec = importlib.util.spec_from_file_location("reproduce", path)
    reproduce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reproduce)
    return reproduce


def test_the_reproduction_compares_pictures_by_their_pixels(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    content = reproduction_script().content
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    picture = Image.new("RGB", (40, 30), "white")
    picture.save(first, compress_level=1)
    picture.save(second, compress_level=9)
    assert first.read_bytes() != second.read_bytes() and content(first) == content(second)
    picture.putpixel((3, 4), (255, 255, 254))
    picture.save(second, compress_level=9)
    assert content(first) != content(second)
    table = tmp_path / "table.csv"
    table.write_bytes(b"a,b\n1,2\n")
    assert content(table) == b"a,b\n1,2\n"


def test_the_analysis_after_a_repeated_study_is_compared_with_the_stored_files(monkeypatch, tmp_path, capsys):
    """The new result files must not be compared with themselves, nor count as missing."""
    reproduce = reproduction_script()
    new, stored, paper = (tmp_path / name for name in ("results", "results_stored", "paper"))
    for folder in (new, stored, paper / "figures", paper / "tables"):
        folder.mkdir(parents=True)
    for name in reproduce.RESULT_FILES:
        (stored / name).write_text("a\n1\n", encoding="utf-8")
    (paper / "numbers.csv").write_text("name\n", encoding="utf-8")

    def write(arguments, folder):
        if arguments == ["-m", "evaluation.summarize"]:
            for name in reproduce.RESULT_FILES:
                (new / name).write_text("a\n2\n" if name == "ranks.csv" else "a\n1\n", encoding="utf-8")

    for name, value in (("ROOT", tmp_path), ("RESULTS", new), ("STORED", stored), ("PAPER", paper), ("step", write)):
        monkeypatch.setattr(reproduce, name, value)
    count = len(reproduce.RESULT_FILES) + 1
    assert reproduce.analysis(stored) == 1
    out = capsys.readouterr().out
    assert f"{count - 1} of {count} files are identical" in out and out.count("differs:") == 1 and "ranks.csv" in out


def test_a_run_that_ends_with_an_error_stops_the_repetition_of_stored_runs(monkeypatch):
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    monkeypatch.setattr(runner, "fetch_tables", lambda problems: None)
    monkeypatch.setattr(runner, "execute", lambda task: {"status": "MemoryError: no memory"})
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    with pytest.raises(SystemExit, match="2 of 2 runs ended with an error, the first with MemoryError: no memory"):
        reproduction_script().sample(2, 1, 1)


def test_the_reproduction_compares_every_result_table():
    reproduce = reproduction_script()
    written = re.findall(r'^    write\("(\w+\.csv)"', Path(S.__file__).read_text(encoding="utf-8"), re.MULTILINE)
    assert len(written) > 10 and sorted([*written, "robustness.csv"]) == sorted(reproduce.RESULT_FILES)
