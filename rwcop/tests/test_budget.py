# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh

import numpy as np
import pytest

import rwcop
from rwcop.budget import BudgetExhausted, CountedProblem, better, sort_key


def test_feasibility_rules():
    # feasible beats infeasible, feasible by f, infeasible by violation, NaN f counts as inf
    assert better(5.0, 0.0, 1.0, 0.1)
    assert better(1.0, 0.0, 2.0, 0.0) and not better(2.0, 0.0, 1.0, 0.0)
    assert better(9.0, 0.1, 1.0, 0.2)
    assert better(1.0, 0.0, np.nan, 0.0) and not better(np.nan, 0.0, 1.0, 0.0)
    order = sort_key(np.array([3.0, 1.0, 0.0, 2.0]), np.array([0.0, 0.0, 0.5, 0.0]))
    assert list(order) == [1, 3, 0, 2]


def test_budget_is_exact_and_best_is_kept():
    p = rwcop.get_problem(17)
    rng = np.random.default_rng(1)
    c = CountedProblem(p, budget=25)
    X = p.lower + (p.upper - p.lower) * rng.random((10, 3))
    c.evaluate(X)
    c.evaluate(X[0])
    with pytest.raises(BudgetExhausted):
        c.evaluate(np.vstack([X, X]))          # only 14 of 20 fit
    assert c.used == 25
    with pytest.raises(BudgetExhausted):
        c.evaluate(X[0])
    # the kept best equals the best over the 25 evaluated designs
    allX = np.vstack([X, X[:1], X, X[:4]])
    e = p.evaluate(allX)
    v = rwcop.mean_violation(e.g, e.h)
    i = sort_key(e.f, v)[0]
    assert c.best_f == e.f[i] and c.best_violation == v[i]
    np.testing.assert_array_equal(c.best_x, allX[i])


def test_records_match_prefix_bests():
    p = rwcop.get_problem(20)
    rng = np.random.default_rng(2)
    X = p.lower + (p.upper - p.lower) * rng.random((100, 2))
    c = CountedProblem(p, budget=100)
    for chunk in (7, 13, 30, 50):
        c.evaluate(X[:chunk]) if chunk == 7 else None
    # evaluate in uneven batches that cross the record marks
    c = CountedProblem(p, budget=100)
    pos = 0
    for size in (7, 13, 30, 33, 17):
        c.evaluate(X[pos:pos + size]); pos += size
    assert [r.evaluations for r in c.records] == list(range(10, 101, 10))
    e = p.evaluate(X)
    v = rwcop.mean_violation(e.g, e.h)
    for r in c.records:
        i = sort_key(e.f[:r.evaluations], v[:r.evaluations])[0]
        assert r.f == (np.inf if np.isnan(e.f[i]) else e.f[i]) and r.violation == v[i]


def test_finish_carries_best_forward():
    p = rwcop.get_problem(17)
    c = CountedProblem(p, budget=1000)
    c.evaluate(np.vstack([p.lower, p.upper]))
    recs = c.finish()
    assert len(recs) == 10 and len({(r.f, r.violation) for r in recs}) == 1


class Tabulated:
    """A problem that returns prescribed values for x = 0, 1, 2, ..."""

    dimension, lower, upper = 1, np.zeros(1), np.full(1, 99.0)

    def __init__(self, f, g):
        self.f, self.g = np.asarray(f, dtype=float), np.asarray(g, dtype=float).reshape(len(f), -1)

    def evaluate(self, x):
        i = np.asarray(x, dtype=float)[:, 0].astype(int)
        return rwcop.Evaluation(self.f[i], self.g[i], np.empty((len(i), 0)))


def test_values_that_are_not_finite_mark_a_failed_evaluation():
    f = [np.nan, np.inf, -np.inf, 1.0, 1.0, 1.0, 7.0]
    g = [-1.0, -1.0, -1.0, np.nan, np.inf, -np.inf, 3.0]
    c = CountedProblem(Tabulated(f, g), budget=7)
    out = c.evaluate(np.arange(7.0)[:, None])
    assert np.array_equal(np.isinf(out.violation), [True] * 6 + [False])
    assert c.used == 7 and c.failed == 6
    # An infeasible design with usable values ranks above every failed evaluation.
    assert c.best_x[0] == 6.0 and c.best_f == 7.0 and c.best_violation == 3.0
    np.testing.assert_array_equal(c.best_g, [3.0])


def test_without_a_usable_result_the_first_design_is_kept_with_an_infinite_objective():
    c = CountedProblem(Tabulated([3.0, 1.0, 2.0, 0.5], [np.nan] * 3 + [1.0]), budget=4)
    c.evaluate([[0.0], [1.0]])
    c.evaluate([[2.0]])
    assert (c.best_x[0], c.best_f, c.best_violation) == (0.0, np.inf, np.inf)
    c.evaluate([[3.0]])
    assert (c.best_x[0], c.best_f, c.best_violation) == (3.0, 0.5, 1.0)


def test_the_best_design_keeps_its_own_constraint_values():
    p = rwcop.get_problem(17)
    c = CountedProblem(p, budget=200)
    c.evaluate(p.lower + (p.upper - p.lower) * np.random.default_rng(3).random((200, 3)))
    e = p.evaluate(c.best_x)
    assert c.best_f == float(e.f) and c.failed == 0
    np.testing.assert_array_equal(c.best_g, e.g)
    assert c.best_h.shape == (0,)
