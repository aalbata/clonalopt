# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
import numpy as np
import pytest

import rwcop
from rwcop.budget import BudgetExhausted, CountedProblem, better

from clonalopt import ProblemError, Settings, StopRequested, optimize
from clonalopt.algorithm import (SCALE_MIN, clonal_selection, rank_affinity, reflect,
                                 round_half_up, step_sizes, update_scale)


class Recorder:
    """Wraps a problem and keeps every design it evaluates."""

    def __init__(self, problem):
        self.problem = problem
        self.dimension = problem.dimension
        self.lower = problem.lower
        self.upper = problem.upper
        self.name = problem.name
        self.batches = []

    def evaluate(self, x):
        self.batches.append(np.array(x, dtype=float, ndmin=2))
        return self.problem.evaluate(x)


def test_reflect_values():
    t = np.array([-0.2, 0.0, 0.3, 1.0, 1.2, 2.5, -1.7])
    assert np.allclose(reflect(t), [0.2, 0.0, 0.3, 1.0, 0.8, 0.5, 0.3])


def test_reflect_stays_in_unit_interval():
    t = np.random.default_rng(1).normal(0.5, 10.0, size=10_000)
    r = reflect(t)
    assert r.min() >= 0.0 and r.max() <= 1.0


def test_reflect_is_identity_inside():
    t = np.linspace(0.0, 1.0, 101)
    assert np.allclose(reflect(t), t)


def test_rank_affinity_follows_feasibility_rules():
    f = np.array([5.0, 1.0, 3.0, 0.0])
    v = np.array([0.0, 0.0, 0.5, 0.1])
    # order: index 1 (feasible, f 1), 0 (feasible, f 5), 3 (violation 0.1), 2 (violation 0.5)
    assert np.allclose(rank_affinity(f, v), [2 / 3, 1.0, 0.0, 1 / 3])


def test_rank_affinity_nan_objective_ranks_last_among_feasible():
    f = np.array([np.nan, 2.0, 1.0])
    v = np.zeros(3)
    assert np.allclose(rank_affinity(f, v), [0.0, 0.5, 1.0])


def test_step_sizes_follow_equation_six_and_never_exceed_the_box():
    a = np.array([1.0, 0.5, 0.0])
    assert np.allclose(step_sizes(a, 5.0), [np.exp(-5.0), np.exp(-2.5), 1.0])
    assert np.allclose(step_sizes(a, 5.0, 0.1), 0.1 * np.array([np.exp(-5.0), np.exp(-2.5), 1.0]))
    assert np.allclose(step_sizes(a, 5.0, np.exp(2.5)), [np.exp(-2.5), 1.0, 1.0])
    assert np.allclose(step_sizes(a, 5.0, np.exp(5.0)), [1.0, 1.0, 1.0])


def test_update_scale_rule():
    s = Settings(target_success=0.2, step_factor=1.5, decay=5.0)
    assert update_scale(1.0, 0.5, s) == pytest.approx(1.5)
    assert update_scale(1.0, 0.1, s) == pytest.approx(1 / 1.5)
    assert update_scale(1.0, 0.2, s) == pytest.approx(1.0)
    assert update_scale(np.exp(5.0), 1.0, s) == pytest.approx(np.exp(5.0))
    assert update_scale(SCALE_MIN, 0.0, s) == pytest.approx(SCALE_MIN)


def test_round_half_up():
    assert [round_half_up(x) for x in (0.4, 0.5, 1.5, 2.5, 4.49)] == [0, 1, 2, 3, 4]


def test_settings_counts():
    s = Settings()
    assert (s.population, s.cloning, s.clone_factor, s.decay) == (20, "proportional", 1.39, 1.0)
    counts = s.clone_counts()
    assert counts[0] == 28 and counts[-1] == 1 and counts.sum() == 101
    assert np.all(np.diff(counts) <= 0)
    assert s.newcomers == 2 and s.evaluations_per_generation() == 103
    e = Settings(population=50, clone_factor=0.1, cloning="equal")
    assert e.clones == 5 and np.all(e.clone_counts() == 5) and e.evaluations_per_generation() == 255
    assert Settings(population=10, newcomer_share=0.99).newcomers == 9
    assert Settings(population=10, clone_factor=0.01, cloning="equal").clones == 1
    assert Settings(population=10, newcomer_share=0.0).newcomers == 0


@pytest.mark.parametrize("kwargs", [
    {"population": 1}, {"population": 2.5}, {"clone_factor": 0.0}, {"decay": -1.0},
    {"newcomer_share": 1.0}, {"newcomer_share": -0.1}, {"target_success": 0.0},
    {"target_success": 1.0}, {"step_factor": 1.0}, {"cloning": "other"},
])
def test_settings_validation(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


@pytest.mark.parametrize("adaptive", [False, True])
def test_budget_is_used_exactly_and_runs_repeat(adaptive):
    problem = rwcop.get_problem(15)
    settings = Settings(adaptive=adaptive)
    a = optimize(problem, 1000, settings, seed=7)
    b = optimize(problem, 1000, settings, seed=7)
    assert a.evaluations == 1000 and a.stopped == "budget"
    assert np.array_equal(a.x, b.x) and a.f == b.f and a.violation == b.violation
    assert a.history[-1][0] == 1000


@pytest.mark.parametrize("number", [15, 22, 33, 44])
def test_designs_stay_within_bounds(number):
    rec = Recorder(rwcop.get_problem(number))
    optimize(rec, 2000, Settings(), seed=3)
    designs = np.vstack(rec.batches)
    assert designs.shape[0] == 2000
    assert np.all(designs >= rec.lower) and np.all(designs <= rec.upper)


def test_population_best_never_gets_worse():
    infos = optimize(rwcop.get_problem(19), 5000, Settings(), seed=11).generations
    assert len(infos) > 5
    for prev, cur in zip(infos[:-1], infos[1:]):
        assert not better(prev.best_f, prev.best_violation, cur.best_f, cur.best_violation)


def test_fixed_variant_keeps_unit_scale_and_adaptive_variant_changes_it():
    problem = rwcop.get_problem(17)
    fixed = optimize(problem, 3000, Settings(adaptive=False), seed=5).generations
    adaptive = optimize(problem, 3000, Settings(adaptive=True), seed=5).generations
    assert all(gi.scale == 1.0 for gi in fixed)
    assert len({round(gi.scale, 12) for gi in adaptive}) > 1


def test_success_share_counts_clones():
    settings = Settings()
    infos = optimize(rwcop.get_problem(19), 3000, settings, seed=8).generations
    clones = int(settings.clone_counts().sum())
    counts = [gi.success_share * clones for gi in infos]
    assert all(abs(c - round(c)) < 1e-9 and 0 <= c <= clones for c in counts)
    assert any(c > 0 for c in counts)


def test_default_rule_is_one_fifth_with_factor_1_3():
    s = Settings()
    assert s.adaptive and s.target_success == 0.2 and s.step_factor == 1.3
    assert update_scale(1.0, 0.21, s) == pytest.approx(1.3)
    assert update_scale(1.0, 0.19, s) == pytest.approx(1 / 1.3)


def test_shorter_budget_is_a_prefix_of_a_longer_run():
    problem = rwcop.get_problem(21)
    long = CountedProblem(problem, 10_000, (0.1, 1.0))
    with pytest.raises(BudgetExhausted):
        clonal_selection(long, np.random.default_rng(3), Settings())
    short = CountedProblem(problem, 1_000)
    with pytest.raises(BudgetExhausted):
        clonal_selection(short, np.random.default_rng(3), Settings())
    assert long.records[0].evaluations == 1_000
    assert (long.records[0].f, long.records[0].violation) == (short.best_f, short.best_violation)


def test_variants_share_the_initial_population():
    problem = rwcop.get_problem(17)
    first = []
    for adaptive in (False, True):
        rec = Recorder(problem)
        optimize(rec, 500, Settings(adaptive=adaptive), seed=9)
        first.append(rec.batches[0])
    assert np.array_equal(first[0], first[1])


def test_stop_request_ends_the_run_early():
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 3

    res = optimize(rwcop.get_problem(15), 100_000, Settings(), seed=1, should_stop=stop)
    assert res.stopped == "stop requested"
    assert res.evaluations < 1000


def test_a_run_stopped_before_its_first_evaluation_has_no_result():
    with pytest.raises(StopRequested, match="before a design was evaluated"):
        optimize(rwcop.get_problem(15), 1000, seed=1, should_stop=lambda: True)


class Plain:
    """A problem of a class that clonalopt does not know."""

    dimension, lower, upper = 2, [0.0, 0.0], [1.0, 1.0]

    def __init__(self, values):
        self.evaluate = values


def test_problems_of_other_classes_return_a_tuple_or_attributes():
    def values(x):
        return x.sum(axis=1), 1.0 - x.sum(axis=1, keepdims=True), np.empty((len(x), 0))

    a = optimize(Plain(values), 500, seed=4)
    b = optimize(Plain(lambda x: rwcop.Evaluation(*values(x))), 500, seed=4)
    assert a.feasible and a.f == b.f == pytest.approx(1.0, abs=0.01) and np.array_equal(a.x, b.x)


@pytest.mark.parametrize("values", [
    lambda x: (x.sum(axis=1), 1.0 - x.sum(axis=1), np.empty((len(x), 0))),
    lambda x: (x.sum(axis=1, keepdims=True), x, x[:, :0]),
    lambda x: (x.sum(axis=1), x[:1], x[:, :0])])
def test_arrays_of_a_wrong_shape_are_refused(values):
    """A constraint array of shape (n,) would otherwise give one violation for the whole batch."""
    with pytest.raises(ValueError, match=r"f of shape \(n,\), g of shape \(n, p\)"):
        optimize(Plain(values), 500, seed=4)


@pytest.mark.parametrize("values", [
    lambda x: (x.sum(axis=1), x.sum(axis=1, keepdims=True) >= 1.0, x[:, :0]),
    lambda x: (x.sum(axis=1), x[:, :0], x.sum(axis=1, keepdims=True) == 1.0)])
def test_conditions_of_other_classes_are_refused(values):
    """True would count as 1 and turn the meaning of the constraint around."""
    with pytest.raises(ProblemError, match="not True or False"):
        optimize(Plain(values), 500, seed=4)


def test_complex_values_of_other_classes_are_failed_evaluations():
    """The square root of a negative number is imaginary in NumPy's complex arithmetic."""
    def values(x):
        return np.sqrt(x[:, 0] - 0.5 + 0j), 0.1 - x[:, 1:], np.empty((len(x), 0))

    run = optimize(Plain(values), 500, seed=4)
    assert run.feasible and run.x[0] >= 0.5 and run.f >= 0.0 and run.failed_evaluations > 0


@pytest.mark.parametrize("settings", [{"population": 20.5}, {"population": float("inf")}, {"repair_steps": -1},
                                      {"decay": float("inf")}, {"clone_factor": float("nan")}, {"decay": 10**400},
                                      {"population": 10**400}, {"repair_steps": 10**400}, {"repair_steps": 1_000_001}])
def test_settings_that_are_not_usable_numbers_are_refused(settings):
    with pytest.raises(ValueError, match=next(iter(settings))):
        Settings(**settings)


def test_run_inside_counted_problem_raises_budget_exhausted():
    counted = CountedProblem(rwcop.get_problem(20), 600)
    with pytest.raises(BudgetExhausted):
        clonal_selection(counted, np.random.default_rng(0), Settings())
    assert counted.used == 600 and counted.best_x is not None


def test_reported_constraints_match_the_best_design():
    problem = rwcop.get_problem(19)
    res = optimize(problem, 3000, Settings(), seed=2)
    e = problem.evaluate(res.x)
    assert np.array_equal(res.g, np.atleast_1d(e.g)) and res.f == pytest.approx(float(e.f))
    assert res.feasible == bool(rwcop.is_feasible(e.g, e.h))


def test_three_bar_truss_smoke():
    problem = rwcop.get_problem(20)
    res = optimize(problem, 20_000, Settings(), seed=0)
    assert res.feasible
    assert res.f <= problem.best_known * 1.01
