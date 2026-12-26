# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The suspension example: accuracy of its simulation and a short run."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from clonalopt import load_problem_file, optimize

FILE = Path(__file__).resolve().parents[1] / "examples" / "suspension.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("suspension_example", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_simulation_agrees_with_the_exact_solution(example):
    """With equal damping in both directions the model is linear. After the bump, the state moves
    with the matrix exponential of the equations of motion."""
    k, c = 20e3, 1.5e3
    mb, mw, kt = example.BODY_MASS, example.WHEEL_MASS, example.TYRE_STIFFNESS
    a = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [-k / mb, k / mb, -c / mb, c / mb],
                  [k / mw, -(k + kt) / mw, c / mw, -c / mw]])
    states, _ = example.simulate(k, c, c, 4000)
    first = round(4000 * example.BUMP_TIME / example.DURATION)
    values, vectors = np.linalg.eig(a)
    for i in (first + 200, 2000, 4000):
        t = (i - first) * example.DURATION / 4000
        exact = (vectors @ np.diag(np.exp(values * t)) @ np.linalg.inv(vectors) @ np.array(states[first])).real
        np.testing.assert_allclose(states[i], exact, rtol=1e-6, atol=1e-9)


def test_the_error_falls_with_the_fourth_power_of_the_step(example):
    end = [np.array(example.simulate(20e3, 1.5e3, 1.5e3, n)[0][-1]) for n in (400, 800, 16000)]
    ratio = np.linalg.norm(end[0] - end[2]) / np.linalg.norm(end[1] - end[2])
    assert 12.0 < ratio < 20.0


def test_a_diverging_simulation_counts_as_a_failed_evaluation(example):
    problem = example.make_problem(steps=50)                    # steps too long for stiff designs
    assert math.isnan(problem.evaluate([50.0, 0.1, 5.0]).f)
    assert math.isfinite(problem.evaluate([20.0, 1.0, 1.0]).f)
    result = optimize(problem, 300, seed=1)
    assert 0 < result.failed_evaluations < 300 and result.status == "feasible"


def test_a_run_reports_the_time_in_the_simulations():
    (problem,) = load_problem_file(FILE)
    assert problem.dimension == 3 and (problem.n_ineq, problem.n_eq) == (3, 0)
    result = optimize(problem, 150, seed=1)
    assert result.status == "feasible"
    assert result.evaluation_seconds > 0.5 * result.seconds
