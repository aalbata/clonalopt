# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Objective and constraint values that are not finite numbers, and the status of a run."""

import json
import math

import numpy as np
import pytest

from clonalopt import FunctionProblem, ProblemError, optimize
from clonalopt.custom import CustomProblem, Variable

NOT_FINITE = [float("nan"), float("inf"), float("-inf")]


def unit_problem(function):
    return FunctionProblem("p", [("x", 0.0, 1.0)], function)


@pytest.mark.parametrize("value", NOT_FINITE)
def test_an_objective_without_a_finite_value_is_never_reported_as_feasible(value):
    result = optimize(unit_problem(lambda x: (value, [x[0] - 2.0])), 300, seed=1)
    assert result.status == "failed" and result.feasible is False
    assert result.f == math.inf and result.violation == math.inf
    assert result.evaluations == result.failed_evaluations == 300


@pytest.mark.parametrize("value", NOT_FINITE)
@pytest.mark.parametrize("kind", ["inequality", "equality"])
def test_a_constraint_without_a_finite_value_is_never_satisfied(value, kind):
    def function(x):
        return (x[0], [value]) if kind == "inequality" else (x[0], [], [value])

    result = optimize(unit_problem(function), 300, seed=1)
    assert result.status == "failed" and result.feasible is False
    assert result.failed_evaluations == 300


def test_a_failed_run_reports_the_first_design_and_an_infinite_objective():
    designs = []

    def function(x):
        designs.append(x[0])
        return -float(len(designs)), [float("nan")]

    result = optimize(unit_problem(function), 300, seed=1)
    assert result.status == "failed" and result.f == math.inf
    assert result.x[0] == designs[1]            # the first call counted the constraints


def test_a_partly_failing_simulation_still_gives_a_usable_design():
    def simulation(x):
        if x[0] < 0.4:                                      # the simulation does not converge here
            return float("nan"), [-1.0]
        return x[0], [0.5 - x[0]]

    result = optimize(unit_problem(simulation), 2000, seed=3)
    assert result.status == "feasible" and result.f == pytest.approx(0.5, abs=1e-3)
    assert 0 < result.failed_evaluations < result.evaluations


def test_a_failed_design_ranks_below_every_infeasible_design():
    def function(x):
        return (float("nan"), [-1.0]) if x[0] < 0.5 else (0.0, [1.0 + x[0]])

    result = optimize(unit_problem(function), 1000, seed=2)
    assert result.status == "infeasible" and result.x[0] >= 0.5
    assert result.violation == pytest.approx(1.5, abs=1e-2)


def test_the_report_names_the_status_and_is_valid_json():
    failed = optimize(unit_problem(lambda x: float("nan")), 50, seed=0).to_dict()
    assert failed["status"] == "failed" and failed["feasible"] is False
    assert failed["failed_evaluations"] == 50
    assert json.loads(json.dumps(failed))["status"] == "failed"


def test_formulas_outside_their_domain_count_as_failed_evaluations():
    problem = CustomProblem("p", [Variable("x", -1.0, 1.0)], "log(x)", ["x >= 0.25"])
    result = optimize(problem, 1000, seed=4)
    assert result.status == "feasible" and result.x[0] == pytest.approx(0.25, abs=1e-2)
    assert result.failed_evaluations > 0


def test_an_exception_of_the_user_function_is_not_hidden():
    def broken(x):
        if x[0] != 0.5:                                     # the middle of the bounds
            raise RuntimeError("the solver crashed")
        return x[0]

    with pytest.raises(RuntimeError, match="the solver crashed"):
        optimize(unit_problem(broken), 50, seed=0)


def test_an_exception_at_the_middle_of_the_bounds_is_located():
    def broken(x):
        return 1.0 / (x[0] - 0.5) if x[0] < 0.5 else 1 / 0

    with pytest.raises(ProblemError, match=r"at the middle of the bounds \(x = 0\.5\): ZeroDivisionError: division by "
                                           r"zero \(line \d+ of test_failed_evaluations\.py\)"):
        unit_problem(broken)


@pytest.mark.parametrize("vectorized", [False, True])
def test_a_failed_simulation_needs_no_constraint_values(vectorized):
    """``return float("nan")`` marks a failed design, also when the other designs have constraint values."""
    def one(x):
        return float("nan") if x[0] < 0.4 else (x[0], [0.6 - x[0]], [x[1] - x[0]])

    def many(x):
        if np.all(x[:, 0] < 0.4):
            return np.full(len(x), np.nan)
        f = np.where(x[:, 0] < 0.4, np.nan, x[:, 0])
        return f, 0.6 - x[:, :1], x[:, 1:] - x[:, :1]

    problem = FunctionProblem("p", [("x", 0.0, 1.0), ("y", 0.0, 1.0)], many if vectorized else one, vectorized=vectorized)
    assert (problem.n_ineq, problem.n_eq) == (1, 1)
    failed = problem.evaluate([0.1, 0.5])
    assert np.isnan(failed.f) and failed.g.shape == failed.h.shape == (1,)
    result = optimize(problem, 3000, seed=1)
    assert result.feasible and result.f == pytest.approx(0.6, abs=1e-3) and result.failed_evaluations > 0


def test_the_constraints_are_counted_where_the_simulation_does_not_fail():
    designs = []

    def simulation(x):
        designs.append(x[0])
        return float("nan") if x[0] < 0.7 else (x[0], [0.8 - x[0], -1.0])

    problem = unit_problem(simulation)
    assert designs[0] == 0.5 and 1 < len(designs) <= 11 and designs[-1] >= 0.7
    assert (problem.n_ineq, problem.n_eq) == (2, 0)
    assert optimize(problem, 1000, seed=1).status == "feasible"


def test_a_function_that_fails_at_all_first_designs_is_told_to_return_constraint_values():
    problem = unit_problem(lambda x: (x[0], [-1.0]) if x[0] > 0.999 else float("nan"))
    assert (problem.n_ineq, problem.n_eq) == (0, 0)
    with pytest.raises(ProblemError, match=r'returned 1 inequality and 0 equality values .* float\("nan"\), \[0\.0\]'):
        problem.evaluate([0.9999])


def test_reported_values_are_those_of_the_search():
    calls = []

    def function(x):
        calls.append(float(x[0]))
        return x[0] ** 2, [0.3 - x[0]]

    problem = unit_problem(function)
    calls.clear()                                            # FunctionProblem tries one design first
    result = optimize(problem, 500, seed=5)
    assert len(calls) == result.evaluations == 500           # nothing is evaluated outside the budget
    assert result.f == result.x[0] ** 2 and np.array_equal(result.g, [0.3 - result.x[0]])
