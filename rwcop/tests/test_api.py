# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
import numpy as np
import pytest

import rwcop
from rwcop.core import matlab_round, mean_violation


def test_suite_metadata():
    problems = rwcop.all_problems()
    assert [p.number for p in problems] == list(range(1, 58))
    for p in problems:
        assert p.lower.shape == p.upper.shape == (p.dimension,)
        assert np.all(p.lower <= p.upper)
        assert p.n_ineq + p.n_eq > 0
        assert not p.lower.flags.writeable
    assert sum(p.dimension <= 10 for p in problems) == 27


def test_lookup_by_label_and_number():
    assert rwcop.get_problem("rc17") is rwcop.get_problem(17) is rwcop.get_problem("RC17")
    for bad in (0, 58, "RC99", "spring", True, 3.0):
        with pytest.raises(KeyError):
            rwcop.get_problem(bad)


def test_single_design_and_batch_shapes():
    p = rwcop.get_problem(17)
    x = (p.lower + p.upper) / 2
    one = p.evaluate(x)
    assert np.ndim(one.f) == 0 and one.g.shape == (4,) and one.h.shape == (0,)
    batch = p.evaluate(np.vstack([x, x, x]))
    assert batch.f.shape == (3,) and batch.g.shape == (3, 4) and batch.h.shape == (3, 0)
    with pytest.raises(ValueError):
        p.evaluate(np.ones(5))


def test_input_is_not_modified():
    p = rwcop.get_problem(17)
    x = np.vstack([p.lower, p.upper])
    before = x.copy()
    p.evaluate(x)
    np.testing.assert_array_equal(x, before)


def test_mean_violation_definition():
    g = np.array([[0.5, -1.0], [0.0, 0.0]])
    h = np.array([[5e-5], [-0.2]])
    np.testing.assert_allclose(mean_violation(g, h), [0.5 / 3, 0.2 / 3])
    assert mean_violation(np.array([np.nan]), np.empty(0)) == np.inf


def test_matlab_round_halves_away_from_zero():
    np.testing.assert_array_equal(matlab_round([0.5, 1.5, 2.5, -0.5, -2.5, 2.4999]),
                                  [1.0, 2.0, 3.0, -1.0, -3.0, 2.0])
    below_half = np.nextafter(0.5, 0.0)          # 0.49999999999999994
    np.testing.assert_array_equal(matlab_round([below_half, -below_half, 1e17, 4.5e15 + 0.5]),
                                  [0.0, 0.0, 1e17, 4.5e15 + 1.0])
