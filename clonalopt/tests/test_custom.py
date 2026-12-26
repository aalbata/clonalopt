# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
import numpy as np
import pytest

import rwcop

from clonalopt import Settings, optimize
from clonalopt.custom import (CustomProblem, ExpressionError, Variable, compile_constraint,
                              compile_expression)
from clonalopt.examples import EXAMPLE_EQUIVALENTS, EXAMPLES

X = np.array([[1.0, 2.0], [3.0, -4.0], [0.5, 0.0]])


def test_arithmetic_functions_and_constants():
    fn = compile_expression("x^2 + 2*y - sqrt(abs(y)) + max(x, y, 0) + pi*0 + e**0 + 7 % 4", ["x", "y"])
    x, y = X[:, 0], X[:, 1]
    expected = x**2 + 2 * y - np.sqrt(np.abs(y)) + np.maximum(np.maximum(x, y), 0) + 1 + 3
    assert np.allclose(fn(X), expected)


def test_constant_expression_broadcasts():
    assert np.array_equal(compile_expression("3", ["x", "y"])(X), [3.0, 3.0, 3.0])


def test_round_is_half_away_from_zero():
    fn = compile_expression("round(x)", ["x"])
    assert np.array_equal(fn(np.array([[0.5], [1.5], [-0.5], [2.4]])), [1.0, 2.0, -1.0, 2.0])


@pytest.mark.parametrize("text, kind, expected", [
    ("x + y <= 1", "ineq", X[:, 0] + X[:, 1] - 1),
    ("x + y < 1", "ineq", X[:, 0] + X[:, 1] - 1),
    ("x*y >= 2", "ineq", 2 - X[:, 0] * X[:, 1]),
    ("x - y = 0.5", "eq", X[:, 0] - X[:, 1] - 0.5),
    ("x - y == 0.5", "eq", X[:, 0] - X[:, 1] - 0.5),
])
def test_constraints(text, kind, expected):
    k, fn = compile_constraint(text, ["x", "y"])
    assert k == kind and np.allclose(fn(X), expected)


@pytest.mark.parametrize("text", [
    "__import__('os')", "x.real", "x[0]", "lambda: 1", "open('f')", "[x]", "x if y else 1",
    "'abc'", "True", "sin", "z + 1", "sin(x, y)", "max(x)", "x <= 1", "", "x +", "exp(x=1)",
])
def test_rejected_expressions(text):
    with pytest.raises(ExpressionError):
        compile_expression(text, ["x", "y"])


@pytest.mark.parametrize("text", ["x + y", "x <= 1 <= y", "x != 1", ""])
def test_rejected_constraints(text):
    with pytest.raises(ExpressionError):
        compile_constraint(text, ["x", "y"])


@pytest.mark.parametrize("text, message", [
    ("x^2 + x^2 + * 3", "at character 13:"), ("   x + * 2", "at character 8:"), ("x +", "at its end:"),
    ("2x", "a product needs the sign *"), ("(x 3)", "an operator such as * is missing"),
    ("2 x", "missing between 2 and x; units cannot be part of a formula"), ("sin x", "as in sin(x)"),
    ("(x + 1) (x + 2)", "missing before a parenthesis"), ("x (x + 2)", "missing before a parenthesis"),
    ("np.sin(x)", "write the function without a point, for example sin(x)"), ("x // 2", "the operator // is not allowed"),
    ("x if x > 1 else 2", "a condition (if) is not allowed"), ("x > 1 and x > 2", "a condition (and, or) is not allowed"),
    ("x\u00b2 + 1", "at character 2: the sign \u00b2 is not allowed; write ^2"),
    ("\u221a(x) + 1", "at character 1: the sign \u221a is not allowed; write sqrt(x)"),
    ("3,5*x", "write decimal numbers with a point"), ("x = 1", "only allowed once, in a constraint"),
    ("x # y", "at character 3: the sign # is not allowed"), ("x \0 y", "cannot read the expression"),
    ("x <> 1", "use <=, >= or = in a constraint"),
    pytest.param("1" + "0" * 400 + "*x", "too large", id="a number with 401 digits"),
    pytest.param("-" * 3000 + "x", "nested too deeply", id="3,000 signs"),
    pytest.param(" + ".join(["x"] * 100_000), "more than 20,000 signs", id="a sum of 100,000 terms"),
])
def test_messages_name_the_error_and_its_position(text, message):
    with pytest.raises(ExpressionError) as error:
        compile_expression(text, ["x"])
    assert message in str(error.value)


def test_the_position_in_a_constraint_is_that_of_the_typed_text():
    for text in ("x + x^2 = * 2", "x + x^2 \u2264 * 2"):
        with pytest.raises(ExpressionError, match="cannot read the constraint at character 11:"):
            compile_constraint(text, ["x"])


@pytest.mark.parametrize("text, message", [
    ("x =< 2", "at character 3: write <= or >="), ("x => 2", "at character 3: write <= or >="),
    ("x <= 0,5", "write decimal numbers with a point"), ("x + 0,5 <= 2", "write decimal numbers with a point")])
def test_common_mistakes_in_a_constraint_are_named(text, message):
    with pytest.raises(ExpressionError) as error:
        compile_constraint(text, ["x"])
    assert message in str(error.value)


def test_the_signs_of_printed_formulas_are_read():
    kind, fn = compile_constraint("2 \u00d7 x \u2212 y \u00f7 4 \u2264 3 \u00b7 y", ["x", "y"])
    assert kind == "ineq" and np.array_equal(fn(X), 2 * X[:, 0] - X[:, 1] / 4 - 3 * X[:, 1])
    kind, fn = compile_constraint("x \u2265 y", ["x", "y"])
    assert kind == "ineq" and np.array_equal(fn(X), X[:, 1] - X[:, 0])
    assert np.array_equal(compile_expression("x\u2217y", ["x", "y"])(X), X[:, 0] * X[:, 1])


@pytest.mark.parametrize("space", ["\u00a0", "\u2009", "\u202f", "\u3000", "\u200b", "\u2060", "\ufeff", "\t"])
def test_the_spaces_of_copied_formulas_are_read_as_spaces(space):
    assert np.array_equal(compile_expression(f"x{space}+{space}2*y", ["x", "y"])(X), X[:, 0] + 2 * X[:, 1])
    with pytest.raises(ExpressionError, match="at character 5:"):
        compile_expression(f"x{space}+{space}* y", ["x", "y"])


def test_variables_that_no_formula_uses_are_found():
    problem = CustomProblem("p", [Variable(name, 0, 1) for name in ("a", "b", "sine", "\u00b5")], "sin(a)", ["2*\u03bc <= 1"])
    assert problem.unused_variables() == ["b", "sine"]


@pytest.mark.parametrize("bounds, message", [
    ({"lower": "0,5", "upper": "2"}, "the lower bound of w is not a number: 0,5; write decimal numbers with a point"),
    ({"lower": "0", "upper": "two"}, "the upper bound of w is not a number: two"), ({"lower": "0", "upper": ""},
     "the upper bound of w is missing"), ({"lower": None, "upper": 1}, "the lower bound of w is missing"),
    ({"lower": True, "upper": 1}, "the lower bound of w is not a number")])
def test_a_bound_that_is_not_a_number_is_named(bounds, message):
    with pytest.raises(ExpressionError) as error:
        CustomProblem.from_dict({"variables": [{"name": "w", **bounds}], "objective": "w"})
    assert message in str(error.value)


def test_bounds_may_be_given_as_text():
    problem = CustomProblem.from_dict({"variables": [{"name": "w", "lower": " 0.5", "upper": "2e1"}], "objective": "w"})
    assert (problem.lower[0], problem.upper[0]) == (0.5, 20.0)


def test_a_formula_may_continue_on_the_next_line():
    assert np.array_equal(compile_expression("x +\n  y", ["x", "y"])(X), X[:, 0] + X[:, 1])
    with pytest.raises(ExpressionError, match="at character 7:"):
        compile_expression("x +\r\n * y", ["x", "y"])


def test_a_long_sum_is_evaluated_from_left_to_right():
    numbers = np.random.default_rng(3).uniform(-1.0, 1.0, 1200).tolist()
    total = 0.0
    for number in numbers:
        total = total + number
    expression = compile_expression(" + ".join(["0"] + [f"({number!r})" for number in numbers]), ["x"])
    assert expression(np.zeros((2, 1))).tolist() == [total, total]


def test_the_micro_sign_and_the_greek_letter_are_the_same_name():
    problem = CustomProblem("m", [Variable("\u00b5", 0.0, 1.0)], "2*\u00b5", ["\u03bc >= 0.5"])
    assert problem.variable_names == ["\u03bc"] and problem.evaluate([0.75]).f == 1.5
    with pytest.raises(ExpressionError, match="must be different"):
        CustomProblem("m", [Variable("\u00b5", 0.0, 1.0), Variable("\u03bc", 0.0, 1.0)], "1")


@pytest.mark.parametrize("variables", [
    [], [Variable("x", 0, 1), Variable("x", 0, 1)], [Variable("1x", 0, 1)], [Variable("sin", 0, 1)],
    [Variable("lambda", 0, 1)], [Variable("x", 1, 1)], [Variable("x", 0, np.inf)],
])
def test_rejected_variables(variables):
    with pytest.raises(ExpressionError):
        CustomProblem("p", variables, "1")


@pytest.mark.parametrize("key", sorted(EXAMPLES))
def test_examples_reproduce_the_builtin_problems(key):
    custom = CustomProblem.from_dict(EXAMPLES[key])
    builtin = rwcop.get_problem(EXAMPLE_EQUIVALENTS[key])
    assert np.array_equal(custom.lower, builtin.lower) and np.array_equal(custom.upper, builtin.upper)
    rng = np.random.default_rng(0)
    batch = builtin.lower + (builtin.upper - builtin.lower) * rng.random((2000, builtin.dimension))
    a, b = custom.evaluate(batch), builtin.evaluate(batch)
    assert a.g.shape == b.g.shape and a.h.shape == b.h.shape
    # the last digit depends on the NumPy version, so equality of every bit is not required
    np.testing.assert_allclose(a.f, b.f, rtol=1e-12)
    np.testing.assert_allclose(a.g, b.g, rtol=1e-12, atol=1e-12 * np.nanmax(np.abs(b.g)))


@pytest.mark.parametrize("key", sorted(EXAMPLES))
def test_runs_on_example_and_builtin_agree(key):
    custom = CustomProblem.from_dict(EXAMPLES[key])
    builtin = rwcop.get_problem(EXAMPLE_EQUIVALENTS[key])
    a = optimize(custom, 3000, Settings(), seed=4)
    b = optimize(builtin, 3000, Settings(), seed=4)
    assert a.violation == b.violation == 0.0 and a.f == pytest.approx(b.f, rel=0.01, abs=0.01)
    assert a.variable_names == [v["name"] for v in EXAMPLES[key]["variables"]]


def test_single_design_and_round_trip():
    p = CustomProblem.from_dict(EXAMPLES["spring"])
    e = p.evaluate([0.05, 0.3, 10.0])
    assert np.ndim(e.f) == 0 and e.g.shape == (4,) and e.h.shape == (0,)
    assert CustomProblem.from_dict(p.to_dict()).to_dict() == p.to_dict()


def test_division_by_zero_gives_infinite_violation_not_an_error():
    p = CustomProblem("p", [Variable("x", 0, 1)], "1/x", ["1/x <= 5"])
    e = p.evaluate(np.array([[0.0]]))
    assert np.isinf(e.f[0]) and np.isinf(e.g[0, 0])
