# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Agreement with the official MATLAB code at 67 fixed points per problem.

The reference tables hold, for each problem, the lower bounds, the upper bounds, the midpoint
and 64 uniformly drawn points, with the objective and constraint values returned by the
official MATLAB function for one candidate per call (17 significant digits).
"""

import csv
import gzip
from pathlib import Path

import numpy as np
import pytest

import rwcop

DATA = Path(__file__).parent / "data" / "reference"

# Finite values must satisfy |actual - expected| <= ATOL_FACTOR * max(1, column scale)
# + RTOL * |expected|, where the column scale is the largest finite |expected| in that column.
RTOL = 1e-9
ATOL_FACTOR = 1e-9
# Tolerances for one output of one problem, each with the reason:
# {(number, "f" | "g" | "h"): (rtol, atol_factor, reason)}.
TOLERANCE_OVERRIDES = {
    (12, "f"): (1e-12, 0.0, "the objective reaches 8e43 at the reference points, so a "
                            "column-scaled absolute tolerance would be meaningless; the check is "
                            "relative only, and stricter"),
}
# A constraint that is zero in exact arithmetic returns only rounding errors, which depend on the
# processor. It may differ by this absolute amount: {(number, "f" | "g" | "h", column): allowance}.
ROUNDING_ERRORS_ONLY = {
    (30, "g", 6): 1e-7,  # two deflections + solid height - free length of the spring
}


def load_reference(number):
    with gzip.open(DATA / f"RC{number:02d}.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    values = np.array([[float(v) for v in r] for r in rows[1:]], dtype=float)
    cols = {name: j for j, name in enumerate(header)}
    xi = [j for c, j in cols.items() if c.startswith("x")]
    gi = [j for c, j in cols.items() if c.startswith("g")]
    hi = [j for c, j in cols.items() if c.startswith("h")]
    return values[:, xi], values[:, cols["f"]], values[:, gi], values[:, hi]


def assert_matches(actual, expected, what, rtol, atol_factor, allowances):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape, f"{what}: shape {actual.shape} != {expected.shape}"
    for test, label in ((np.isnan, "NaN"), (np.isposinf, "+Inf"), (np.isneginf, "-Inf")):
        bad = test(actual) != test(expected)
        assert not bad.any(), f"{what}: {label} pattern differs at {np.argwhere(bad)[:5].tolist()}"
    finite = np.isfinite(expected)
    if not finite.any():
        return
    e2 = expected.reshape(expected.shape[0], -1)
    a2 = actual.reshape(actual.shape[0], -1)
    f2 = finite.reshape(e2.shape)
    scale = np.max(np.where(f2, np.abs(e2), 0.0), axis=0, keepdims=True)
    atol = atol_factor * np.maximum(1.0, scale)
    with np.errstate(invalid="ignore"):
        err = np.where(f2, np.abs(a2 - e2), 0.0)
    limit = atol + rtol * np.abs(np.where(f2, e2, 0.0))
    for column, allowance in allowances.items():
        assert np.abs(e2[:, column]).max() < allowance, f"{what}: column {column} is not zero"
        limit[:, column] = allowance
    bad = err > limit
    if bad.any():
        i, j = np.unravel_index(np.argmax(np.where(bad, err / np.maximum(limit, 1e-300), 0)), err.shape)
        raise AssertionError(
            f"{what}: {int(bad.sum())} values outside tolerance; worst at point {i}, column {j}: "
            f"actual {a2[i, j]!r}, expected {e2[i, j]!r}")


@pytest.mark.parametrize("number", range(1, 58), ids=lambda k: f"RC{k:02d}")
def test_reference_values(number):
    problem = rwcop.get_problem(number)
    x, f, g, h = load_reference(number)
    out = problem.evaluate(x)
    for kind, actual, expected in (("f", out.f, f), ("g", out.g, g), ("h", out.h, h)):
        rtol, atol_factor, _ = TOLERANCE_OVERRIDES.get((number, kind), (RTOL, ATOL_FACTOR, ""))
        allowances = {column: a for (n, k, column), a in ROUNDING_ERRORS_ONLY.items() if (n, k) == (number, kind)}
        assert_matches(actual, expected, f"{problem.id} {kind}", rtol, atol_factor, allowances)


@pytest.mark.parametrize("number", range(1, 58), ids=lambda k: f"RC{k:02d}")
def test_memory_layout_does_not_matter(number):
    """C-ordered, Fortran-ordered and strided inputs give bit-identical values."""
    problem = rwcop.get_problem(number)
    x, _, _, _ = load_reference(number)
    a = problem.evaluate(np.ascontiguousarray(x))
    b = problem.evaluate(np.asfortranarray(x))
    c = problem.evaluate(np.repeat(x, 2, axis=0)[::2])
    for other in (b, c):
        for u, w in zip(a, other):
            np.testing.assert_array_equal(u, w)


@pytest.mark.parametrize("number", range(1, 58), ids=lambda k: f"RC{k:02d}")
def test_rows_are_independent(number):
    """A design gets the same values alone as in a batch (no batch-dependent behavior)."""
    problem = rwcop.get_problem(number)
    x, _, _, _ = load_reference(number)
    batch = problem.evaluate(x)
    for i in range(x.shape[0]):
        one = problem.evaluate(x[i])
        np.testing.assert_allclose(one.f, batch.f[i], rtol=1e-12, atol=0, equal_nan=True)
        np.testing.assert_allclose(one.g, batch.g[i], rtol=1e-12, atol=1e-300, equal_nan=True)
        np.testing.assert_allclose(one.h, batch.h[i], rtol=1e-12, atol=1e-300, equal_nan=True)
