# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
from pathlib import Path

import numpy as np
import pytest

import rwcop

from clonalopt import FunctionProblem, ProblemError, Settings, load_problem_file, optimize
from clonalopt import rc_ladder
from clonalopt.references import REFERENCE_OVERRIDES, reference_value

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "python_problem.py"


def test_return_forms_and_counts():
    only_f = FunctionProblem("p", [("x", 0, 1)], lambda x: x[0] ** 2)
    with_g = FunctionProblem("p", [("x", 0, 1), ("y", 0, 1)], lambda x: (x[0] + x[1], [x[0] - 0.5]))
    with_h = FunctionProblem("p", [("x", 0, 1), ("y", 0, 1, "m")],
                             lambda x: (x[0], [x[0] - 0.5, x[1] - 0.5], [x[0] - x[1]]))
    assert (only_f.n_ineq, only_f.n_eq) == (0, 0)
    assert (with_g.n_ineq, with_g.n_eq) == (1, 0)
    assert (with_h.n_ineq, with_h.n_eq) == (2, 1) and with_h.units == ["", "m"]
    e = with_h.evaluate(np.array([[0.2, 0.7], [0.9, 0.1]]))
    assert np.allclose(e.f, [0.2, 0.9]) and e.g.shape == (2, 2) and np.allclose(e.h[:, 0], [-0.5, 0.8])
    single = with_h.evaluate([0.2, 0.7])
    assert np.ndim(single.f) == 0 and single.g.shape == (2,) and single.h.shape == (1,)
    assert with_h.constraint_labels() == ["g1", "g2", "h1"]


def test_vectorized_function_matches_the_loop_form():
    def loop(x):
        return x[0] * x[1], [x[0] - x[1]]

    def batch(X):
        return X[:, 0] * X[:, 1], (X[:, 0] - X[:, 1])[:, None]

    variables = [("a", 0, 2), ("b", 0, 2)]
    a = FunctionProblem("p", variables, loop)
    b = FunctionProblem("p", variables, batch, vectorized=True)
    X = np.random.default_rng(0).random((50, 2)) * 2
    assert np.array_equal(a.evaluate(X).f, b.evaluate(X).f)
    assert np.array_equal(a.evaluate(X).g, b.evaluate(X).g)


@pytest.mark.parametrize("kwargs", [
    {"variables": [], "function": lambda x: 0.0},
    {"variables": [("x", 0, 1), ("x", 0, 1)], "function": lambda x: 0.0},
    {"variables": [("x", 1, 1)], "function": lambda x: 0.0},
    {"variables": [("x", 0, np.inf)], "function": lambda x: 0.0},
    {"variables": [("x", 0)], "function": lambda x: 0.0},
    {"variables": [("x", 0, 1)], "function": 3},
    {"variables": [("x", 0, 1)], "function": lambda x: (0.0, [], [], [])},
])
def test_rejected_definitions(kwargs):
    with pytest.raises(ProblemError):
        FunctionProblem("p", **kwargs)


@pytest.mark.parametrize("function, vectorized", [
    (lambda x: (x[0], x[0] >= 0.5), False), (lambda x: (x[0], [x[0] >= 0.5]), False),
    (lambda x: (x[0], [x[0] - 1.0, True]), False), (lambda x: (x[0], [], x >= 0.5), False),
    (lambda x: (x[0], [[x[0] >= 0.5]]), False), (lambda x: (x[0], [np.array([x[0] >= 0.5])]), False),
    (lambda x: (x[:, 0], x >= 0.5), True), (lambda x: (x[:, 0], [[bool(v >= 0.5)] for v in x[:, 0]]), True)])
def test_a_condition_is_not_a_constraint_value(function, vectorized):
    """True would count as 1 and turn the meaning of the constraint around."""
    with pytest.raises(ProblemError, match="not True or False"):
        FunctionProblem("p", [("x", 0, 1)], function, vectorized=vectorized)


def without_return(x):
    x.sum()


@pytest.mark.parametrize("function, vectorized", [
    (without_return, False), (without_return, True), (lambda x: (x[0], [without_return(x)]), False),
    (lambda x: (x[0], [x[0] - 1.0], [[without_return(x)]]), False)])
def test_a_function_without_return_is_reported(function, vectorized):
    with pytest.raises(ProblemError, match="does the function end with return"):
        FunctionProblem("p", [("x", 0, 1)], function, vectorized=vectorized)


@pytest.mark.parametrize("function, vectorized", [
    (lambda x: (x[0], without_return(x)), False), (lambda x: (x[0], [x[0] - 1.0], without_return(x)), False),
    (lambda x: (x[0], None, [x[0] - 1.0]), False), (lambda x: (x[:, 0], without_return(x)), True)])
def test_missing_constraints_are_not_taken_for_none(function, vectorized):
    """The design would otherwise count as feasible without any constraint."""
    with pytest.raises(ProblemError, match=r"the constraint values are missing \(None\).*Write \[\] when there are none"):
        FunctionProblem("p", [("x", 0, 1)], function, vectorized=vectorized)


@pytest.mark.parametrize("function, vectorized", [
    (lambda x: (x[0], x[0] - 0.5, x[0] - 0.8), False), (lambda x: (x[:, 0], x[:, 0] - 0.5, x[:, 0] - 0.8), True)])
def test_a_second_inequality_does_not_become_an_equality(function, vectorized):
    with pytest.raises(ProblemError, match=r"return f, (np.column_stack\(\[g1, g2\]\)|\[g1, g2\]) for two inequalities"):
        FunctionProblem("p", [("x", 0, 1)], function, vectorized=vectorized)
    one = FunctionProblem("p", [("x", 0, 1)], (lambda x: (x[:, 0], x - 0.5, x[:, 0] - 0.8)) if vectorized else
                          lambda x: (x[0], [x[0] - 0.5], x[0] - 0.8), vectorized=vectorized)
    assert (one.n_ineq, one.n_eq) == (1, 1)


@pytest.mark.parametrize("kind, function", [
    ("two inequalities", lambda x: (x[:, 0], np.column_stack([x[:, 0] - 0.5, x[:, 0] - 0.8]))),
    ("an inequality and an equality", lambda x: (x[:, 0], (x[:, 0] - 0.5)[:, None], (x[:, 0] - 0.8)[:, None]))])
def test_the_message_for_a_vectorized_function_gives_a_form_that_works(kind, function):
    with pytest.raises(ProblemError) as error:
        FunctionProblem("p", [("x", 0, 1)], lambda x: (x[:, 0], x[:, 0] - 0.5, x[:, 0] - 0.8), vectorized=True)
    assert f"return f, {'np.column_stack([g1, g2])' if 'two' in kind else 'g1[:, None], h1[:, None]'} for {kind}" in str(error.value)
    problem = FunctionProblem("p", [("x", 0, 1)], function, vectorized=True)
    assert problem.n_ineq + problem.n_eq == 2 and problem.evaluate(np.array([[0.5], [1.0]])).f.tolist() == [0.5, 1.0]


def test_constraint_values_for_another_number_of_designs_are_refused():
    """Two values for one design must not become two constraints of a vectorized function."""
    with pytest.raises(ProblemError, match="one row per design"):
        FunctionProblem("p", [("x", 0, 1)], lambda x: (x[:, 0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), vectorized=True)


def test_an_empty_list_stands_for_no_constraints():
    loop = FunctionProblem("p", [("x", 0, 1)], lambda x: (x[0], [], [x[0] - 0.5]))
    batch = FunctionProblem("p", [("x", 0, 1)], lambda x: (x[:, 0], [], x - 0.5), vectorized=True)
    for problem in (loop, batch):
        assert (problem.n_ineq, problem.n_eq) == (0, 1)
        assert problem.evaluate(np.array([[0.25], [1.0]])).h.tolist() == [[-0.25], [0.5]]


def test_the_objective_is_one_number():
    with pytest.raises(ProblemError, match="single number$"):
        FunctionProblem("p", [("x", 0, 1), ("y", 0, 1)], lambda x: x)
    with pytest.raises(ProblemError, match="single number; write return f, .* without brackets around both"):
        FunctionProblem("p", [("x", 0, 1)], lambda x: [x[0], [x[0] - 1.0]])


def test_notes_may_be_one_text_or_several():
    assert FunctionProblem("p", [("x", 0, 1)], lambda x: x[0], notes="Checked by hand").notes == ("Checked by hand",)
    assert FunctionProblem("p", [("x", 0, 1)], lambda x: x[0], notes=["a", "b"]).notes == ("a", "b")


def test_bounds_whose_range_overflows_are_refused():
    with pytest.raises(ProblemError, match="too large"):
        FunctionProblem("p", [("x", -1e308, 1e308)], lambda x: x[0])


def test_the_list_of_problems_may_be_a_single_problem(tmp_path):
    file = tmp_path / "one.py"
    file.write_text("from clonalopt import FunctionProblem\n"
                    "PROBLEMS = FunctionProblem('One', [('x', 0, 1)], lambda x: x[0])\n", encoding="utf-8")
    (problem,) = load_problem_file(file)
    assert problem.name == "One"


@pytest.mark.parametrize("value", ["'beam'", "5", "{'beam': 1}", "len"])
def test_the_problems_of_a_file_must_be_a_list(tmp_path, value):
    file = tmp_path / "wrong.py"
    file.write_text(f"PROBLEMS = {value}\n", encoding="utf-8")
    with pytest.raises(ProblemError, match="PROBLEMS must be a list of problems"):
        load_problem_file(file)


@pytest.mark.parametrize("line, message", [
    ("1 / 0", "ZeroDivisionError: division by zero (line 3 of wrong.py)"),
    ("problem = FunctionProblem('p', [('x', 2, 1)], lambda x: x[0])", "(line 3 of wrong.py)"),
    ("problem = FunctionProblem('p', [('x', 0, 1)], lambda x: x[0] + y)", "NameError: name 'y' is not defined (line 3 of wrong.py)"),
    ("problem = = 1", "wrong.py, line 3")])
def test_an_error_in_a_file_is_reported_with_its_line(tmp_path, line, message):
    file = tmp_path / "wrong.py"
    file.write_text(f"from clonalopt import FunctionProblem\n\n{line}\n", encoding="utf-8")
    with pytest.raises(ProblemError) as error:
        load_problem_file(file)
    assert message in str(error.value) and str(error.value).count("wrong.py") == 1


def test_changing_constraint_count_is_reported():
    problem = FunctionProblem("p", [("x", 0, 1)], lambda x: (x[0], [0.0] if x[0] < 0.75 else [0.0, 1.0]))
    with pytest.raises(ProblemError, match="returned 2 inequality and 0 equality values for a design and 1 and 0"):
        problem.evaluate(np.array([[0.1], [0.9]]))


def test_example_file_reproduces_the_builtin_truss():
    problems = load_problem_file(EXAMPLE)
    assert len(problems) == 1
    custom, builtin = problems[0], rwcop.get_problem(20)
    X = 0.01 + 0.99 * np.random.default_rng(1).random((500, 2))
    a, b = custom.evaluate(X), builtin.evaluate(X)
    assert np.allclose(a.f, b.f, rtol=1e-13, atol=0) and np.allclose(a.g, b.g, rtol=1e-12, atol=1e-13)
    res = optimize(custom, 5000, Settings(), seed=2)
    assert res.feasible and res.f < 264.5 and res.variable_names == ["A1", "A2"]


def test_load_problem_file_errors(tmp_path):
    with pytest.raises(ProblemError):
        load_problem_file(tmp_path / "missing.py")
    text = tmp_path / "beam.py.txt"
    text.write_text("PROBLEMS = []\n", encoding="utf-8")
    with pytest.raises(ProblemError, match=r"must end with \.py, and this file is named beam\.py\.txt"):
        load_problem_file(text)
    empty = tmp_path / "empty.py"
    empty.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ProblemError):
        load_problem_file(empty)
    broken = tmp_path / "broken.py"
    broken.write_text("raise RuntimeError('no')\n", encoding="utf-8")
    with pytest.raises(ProblemError):
        load_problem_file(broken)
    broken.write_text("raise SystemExit(3)\n", encoding="utf-8")
    with pytest.raises(ProblemError, match="SystemExit: 3"):
        load_problem_file(broken)
    helper = tmp_path / "helper_module_for_test.py"
    helper.write_text("SCALE = 3.0\n", encoding="utf-8")
    good = tmp_path / "good.py"
    good.write_text("from clonalopt import FunctionProblem\nfrom helper_module_for_test import SCALE\n"
                    "problem = FunctionProblem('q', [('x', 0, 1)], lambda x: SCALE * x[0])\n", encoding="utf-8")
    (loaded,) = load_problem_file(good)
    assert loaded.evaluate([0.5]).f == pytest.approx(1.5)


def test_a_file_may_define_a_dataclass(tmp_path):
    """Python looks up the module of a dataclass with annotations that are kept as text."""
    file = tmp_path / "with_dataclass.py"
    file.write_text("from __future__ import annotations\nfrom dataclasses import dataclass\n"
                    "from clonalopt import FunctionProblem\n\n@dataclass\nclass Beam:\n    width: float\n\n"
                    "problem = FunctionProblem('p', [('x', 0, 1)], lambda x: Beam(x[0]).width)\n", encoding="utf-8")
    (problem,) = load_problem_file(file)
    assert problem.evaluate([0.25]).f == 0.25


def test_derived_rows():
    problem = FunctionProblem("p", [("x", 0, 1)], lambda x: x[0],
                              outputs=lambda x: [("double", 2 * x[0], "m", 1.0), ("plain", x[0])])
    rows = problem.derived([0.25])
    assert rows == [{"label": "double", "value": 0.5, "unit": "m", "reference": 1.0},
                    {"label": "plain", "value": 0.25, "unit": "", "reference": None}]


# ------------------------------------------------------------------ RC ladder example

def closed_form(log_values, frequencies):
    r1, r2, c1, c2 = 10.0 ** np.asarray(log_values, dtype=float)
    s = 2j * np.pi * np.asarray(frequencies, dtype=float)
    den = 1 + s * (r1 * c1 + r1 * c2 + r2 * c2) + s ** 2 * r1 * r2 * c1 * c2
    v2 = 1 / den
    v1 = (1 + s * r2 * c2) / den
    return np.stack([v1, v2, (1 - v1) / r1], axis=1)


def test_ladder_matches_the_closed_form_transfer_functions():
    rng = np.random.default_rng(5)
    frequencies = np.logspace(0, 6, 25)
    for _ in range(20):
        x = np.array([rng.uniform(3, 5), rng.uniform(3, 5), rng.uniform(-9, -7), rng.uniform(-9, -7)])
        assert np.allclose(rc_ladder.ladder_response(x, frequencies)[0], closed_form(x, frequencies),
                           rtol=1e-11, atol=0)


def test_ladder_limits_and_scaling():
    x = np.array([4.0, 3.5, -8.0, -7.5])
    dc = rc_ladder.ladder_response(x, [0.0])[0, 0]
    assert dc[0] == pytest.approx(1.0) and dc[1] == pytest.approx(1.0) and abs(dc[2]) < 1e-15
    frequencies = np.logspace(1, 5, 9)
    base = rc_ladder.ladder_response(x, frequencies)[0]
    k = np.log10(7.0)
    scaled = rc_ladder.ladder_response(x + np.array([k, k, -k, -k]), frequencies)[0]
    assert np.allclose(scaled[:, :2], base[:, :2], rtol=1e-12)
    assert np.allclose(scaled[:, 2], base[:, 2] / 7.0, rtol=1e-12)


def test_ladder_data_and_reference_values():
    data = rc_ladder.load_data()
    assert data["frequencies"].shape == (80,) and data["frequencies"][0] == 1.0
    assert data["frequencies"][-1] == pytest.approx(1e6)
    assert list(data["calibration"]) == list(range(0, 80, 2)) and list(data["held_out"]) == list(range(1, 80, 2))
    truth = data["truth_log10"]
    assert np.allclose(rc_ladder.ladder_response(truth, data["frequencies"])[0], data["clean"], rtol=1e-12)
    cal = data["calibration"]
    assert np.allclose(np.sqrt(np.mean(np.abs(data["clean"][cal]) ** 2, axis=0)), data["scales"], rtol=1e-12)
    ref = data["reference"]
    assert rc_ladder.objective(truth)[0] == pytest.approx(ref["objective_at_truth"], rel=1e-12)
    assert rc_ladder.objective(ref["least_squares_log10"])[0] == pytest.approx(ref["least_squares_objective"], rel=1e-9)
    assert ref["least_squares_objective"] <= ref["objective_at_truth"]
    noise = (data["observed"] - data["clean"]) / data["scales"]
    assert 0.007 < np.sqrt(np.mean(np.abs(noise) ** 2)) < 0.013


@pytest.mark.parametrize("wrap", [lambda a: a, lambda a: [a], lambda a: np.array([a]), lambda a: np.array(a)])
def test_values_with_an_imaginary_part_are_failed_evaluations(wrap):
    # In Python, a negative number to a fractional power is complex
    def root(x):
        return float(x[0] - 0.5) ** 1.5
    constraint = FunctionProblem("p", [("x", 0, 1)], lambda x: (x[0], wrap(root(x))))
    objective = FunctionProblem("p", [("x", 0, 1)], lambda x: wrap(root(x)))
    x = np.array([[0.25], [0.75]])
    assert np.isnan(constraint.evaluate(x).g[0, 0]) and constraint.evaluate(x).g[1, 0] == 0.125
    assert np.isnan(objective.evaluate(x).f[0]) and objective.evaluate(x).f[1] == 0.125
    r = optimize(constraint, 300, seed=1)
    assert r.failed_evaluations > 0 and r.x[0] >= 0.5
    many = FunctionProblem("p", [("x", 0, 1)], lambda x: (x[:, 0], np.asarray(x, dtype=complex) ** 0.5), vectorized=True)
    assert np.array_equal(many.evaluate(x).g, np.sqrt(x))


def test_reference_values_replace_listed_values_below_the_optimum():
    problems = {p.number: p for p in rwcop.all_problems()}
    assert set(REFERENCE_OVERRIDES) == {13, 18, 28, 29, 30, 32}
    for number, p in problems.items():
        value = reference_value(p)
        if number in REFERENCE_OVERRIDES:
            assert value > p.best_known and str(value) in " ".join(p.notes)
        else:
            assert value == p.best_known


def test_ladder_problem_runs_and_reports_derived_values():
    problem = rc_ladder.make_problem()
    assert problem.dimension == 4 and (problem.n_ineq, problem.n_eq) == (0, 0)
    res = optimize(problem, 20_000, Settings(), seed=0)
    assert res.feasible and res.f < 2.0 * problem.reference
    rows = problem.derived(res.x)
    assert [r["label"] for r in rows[:4]] == ["R1", "R2", "C1", "C2"]
    for r in rows[:4]:
        assert abs(r["value"] - r["reference"]) / r["reference"] < 0.05
    assert rows[4]["value"] < 1.0
