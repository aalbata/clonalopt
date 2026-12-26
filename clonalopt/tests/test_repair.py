# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
import numpy as np
import pytest

import rwcop
from rwcop.budget import BudgetExhausted, CountedProblem

from clonalopt import FunctionProblem, Settings, optimize
from clonalopt.algorithm import (DIFFERENCE_STEP, OVERSHOOT, clonal_selection, constraint_jacobian,
                                 pseudoinverse, violation_rows)


def simplex_problem():
    """Minimize the sum of squares on the plane x1 + x2 + x3 = 1; optimum 1/3 at (1/3, 1/3, 1/3)."""
    return FunctionProblem("simplex", [("x1", 0, 1), ("x2", 0, 1), ("x3", 0, 1)],
                           lambda x: (float(np.sum(x ** 2)), [], [float(np.sum(x)) - 1.0]))


def test_violation_rows():
    g = np.array([[-1.0, 2.0], [0.0, 0.5]])
    h = np.array([[5e-5, -0.3], [2e-4, 0.0]])
    rows = violation_rows(g, h)
    assert np.allclose(rows, [[0.0, (1 + OVERSHOOT) * 2.0, 0.0, -0.3], [0.0, (1 + OVERSHOOT) * 0.5, 2e-4, 0.0]])


def test_jacobian_of_linear_constraints_is_exact_up_to_rounding():
    a = np.array([[1.0, -2.0, 0.5], [0.0, 3.0, 1.0]])
    lower, upper = np.array([0.0, -1.0, 2.0]), np.array([2.0, 1.0, 6.0])
    problem = FunctionProblem("linear", list(zip("xyz", lower, upper)),
                              lambda x: (0.0, list(a[:1] @ x - 1.0), list(a[1:] @ x)))
    counted = CountedProblem(problem, 100)

    def decode(u):
        return lower + u * (upper - lower)

    for u0 in (np.array([0.3, 0.6, 0.1]), np.array([1.0, 0.2, 1.0])):
        jac = constraint_jacobian(counted, decode, u0)
        assert np.allclose(jac, a * (upper - lower), rtol=1e-6, atol=1e-6)
    assert counted.used == 8
    assert DIFFERENCE_STEP == 1e-7


def test_repair_reaches_the_equality_constraint_and_the_optimum():
    problem = simplex_problem()
    plain = optimize(problem, 3000, Settings(repair_steps=0), seed=1)
    repaired = optimize(problem, 3000, Settings(repair_steps=3), seed=1)
    assert repaired.feasible and abs(repaired.h[0]) <= 1e-4
    assert repaired.f < 0.3340
    assert (not plain.feasible) or repaired.f <= plain.f


def test_repair_keeps_the_budget_and_the_bounds():
    problem = rwcop.get_problem(5)
    seen = []

    class Recorder:
        dimension, lower, upper, name = problem.dimension, problem.lower, problem.upper, problem.name

        def evaluate(self, x):
            seen.append(np.array(x, dtype=float, ndmin=2))
            return problem.evaluate(x)

    res = optimize(Recorder(), 2500, Settings(repair_steps=3), seed=4)
    designs = np.vstack(seen)
    assert res.evaluations == 2500 and designs.shape[0] == 2500
    assert np.all(designs >= problem.lower) and np.all(designs <= problem.upper)


def test_repair_is_off_without_constraints_and_runs_repeat():
    free = FunctionProblem("free", [("x", -1, 1), ("y", -1, 1)], lambda x: float(np.sum(x ** 2)))
    a = optimize(free, 1000, Settings(repair_steps=3), seed=2)
    b = optimize(free, 1000, Settings(repair_steps=0), seed=2)
    assert np.array_equal(a.x, b.x)
    c = optimize(rwcop.get_problem(5), 3000, Settings(repair_steps=3), seed=6)
    d = optimize(rwcop.get_problem(5), 3000, Settings(repair_steps=3), seed=6)
    assert np.array_equal(c.x, d.x) and c.f == d.f


def test_shorter_budget_is_a_prefix_with_repair():
    problem = rwcop.get_problem(47)
    long = CountedProblem(problem, 6000, (0.25, 1.0))
    with pytest.raises(BudgetExhausted):
        clonal_selection(long, np.random.default_rng(3), Settings(repair_steps=3))
    short = CountedProblem(problem, 1500)
    with pytest.raises(BudgetExhausted):
        clonal_selection(short, np.random.default_rng(3), Settings(repair_steps=3))
    assert long.records[0].evaluations == 1500
    assert (long.records[0].f, long.records[0].violation) == (short.best_f, short.best_violation)


def test_repair_is_on_by_default():
    assert Settings().repair_steps == 6


@pytest.mark.parametrize("value", [-1, 1.5])
def test_repair_steps_validation(value):
    with pytest.raises(ValueError):
        Settings(repair_steps=value)


def test_pseudoinverse_when_the_decomposition_does_not_converge(monkeypatch):
    """LAPACK can fail on an ordinary matrix; the transposed matrix is then decomposed."""
    matrix = np.random.default_rng(0).standard_normal((4, 7))
    expected = np.linalg.pinv(matrix)
    original, calls = np.linalg.pinv, []

    def fails_once(a, rcond=None):
        calls.append(a.shape)
        if len(calls) == 1:
            raise np.linalg.LinAlgError("SVD did not converge")
        return original(a, rcond=rcond)

    monkeypatch.setattr(np.linalg, "pinv", fails_once)
    assert np.allclose(pseudoinverse(matrix), expected, rtol=1e-12, atol=1e-14)
    assert calls == [(4, 7), (7, 4)]


def test_run_continues_when_no_decomposition_converges(monkeypatch):
    def fails(a, rcond=None):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "pinv", fails)
    assert np.array_equal(pseudoinverse(np.ones((2, 3))), np.zeros((3, 2)))
    result = optimize(rwcop.get_problem("RC01"), budget=1000, seed=1)
    assert result.evaluations == 1000 and result.evaluations_by_purpose["repair"] == 0
