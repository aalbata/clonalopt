# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Every evaluation is charged to the budget, whatever it is used for."""

import numpy as np
import pytest

import rwcop

from clonalopt import FunctionProblem, Settings, optimize
from clonalopt.algorithm import EVALUATION_PURPOSES, constraint_jacobian


class Counting:
    """A problem that counts the designs passed to it."""

    def __init__(self, problem):
        self.problem, self.designs = problem, 0
        self.dimension, self.lower, self.upper = problem.dimension, problem.lower, problem.upper

    def evaluate(self, x):
        self.designs += len(np.atleast_2d(x))
        return self.problem.evaluate(x)


@pytest.mark.parametrize("number", [5, 17, 19, 33])
@pytest.mark.parametrize("budget", [1, 19, 20, 777, 5000])
def test_every_design_is_charged_to_the_budget(number, budget):
    counting = Counting(rwcop.get_problem(number))
    result = optimize(counting, budget, seed=1)
    assert counting.designs == result.evaluations == budget
    assert sum(result.evaluations_by_purpose.values()) == budget
    assert tuple(result.evaluations_by_purpose) == EVALUATION_PURPOSES


@pytest.mark.parametrize("arguments, error, message", [
    ({"budget": 2.7}, ValueError, "budget must be a whole number of at least 1, not 2.7"),
    ({"budget": 0}, ValueError, "budget must be a whole number of at least 1, not 0"),
    ({"budget": "100"}, ValueError, "budget must be a whole number"), ({"seed": 1.5}, ValueError, "seed must be a whole number"),
    ({"seed": -1}, ValueError, "seed must be a whole number of at least 0, not -1"),
    ({"settings": {"population": 10}}, TypeError, "settings must be a Settings object"),
    ({"problem": "RC19"}, TypeError, r"not str; use rwcop\.get_problem\('RC19'\)")])
def test_wrong_arguments_are_refused_with_the_reason(arguments, error, message):
    with pytest.raises(error, match=message):
        optimize(**{"problem": rwcop.get_problem("RC19"), "budget": 100, **arguments})


def test_whole_numbers_may_be_floats():
    result = optimize(rwcop.get_problem("RC19"), 1e2, seed=np.int64(3))
    assert result.budget == 100 and result.seed == 3 and type(result.budget) is type(result.seed) is int


def test_a_gradient_estimate_costs_one_evaluation_more_than_the_number_of_variables():
    problem = rwcop.get_problem(5)
    counting = Counting(problem)
    constraint_jacobian(counting, lambda u: problem.lower + u * (problem.upper - problem.lower),
                        np.full(problem.dimension, 0.5))
    assert counting.designs == problem.dimension + 1
    result = optimize(problem, 5000, seed=2)
    assert result.evaluations_by_purpose["gradients"] % (problem.dimension + 1) == 0


def test_purposes_without_evaluations():
    free = FunctionProblem("p", [("x", 0.0, 1.0)], lambda x: x[0] ** 2)
    used = optimize(free, 2000, seed=0).evaluations_by_purpose
    assert used["gradients"] == used["repair"] == 0 and used["initial"] == 20
    used = optimize(rwcop.get_problem(5), 2000, Settings(repair_steps=0), seed=0).evaluations_by_purpose
    assert used["gradients"] == used["repair"] == 0
    used = optimize(rwcop.get_problem(5), 2000, Settings(newcomer_share=0.0), seed=0).evaluations_by_purpose
    assert used["newcomers"] == 0


def test_rounded_variables_have_a_zero_gradient_and_stay_in_place_during_repair():
    """x1 and x2 of the pressure vessel RC18 are rounded to multiples of 0.0625 in the problem."""
    problem = rwcop.get_problem(18)
    span = problem.upper - problem.lower
    u = (np.array([14.2, 7.3, 45.0, 120.0]) - problem.lower) / span
    jacobian = constraint_jacobian(problem, lambda v: problem.lower + v * span, u)
    assert np.all(jacobian[:, :2] == 0.0) and np.any(jacobian[:, 2:] != 0.0)
    result = optimize(problem, 10_000, seed=1)
    assert result.status == "feasible"


def test_time_in_the_problem_function_is_part_of_the_run_time():
    result = optimize(rwcop.get_problem(19), 3000, seed=0)
    assert 0.0 < result.evaluation_seconds < result.seconds
