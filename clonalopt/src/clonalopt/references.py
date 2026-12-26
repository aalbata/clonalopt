# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Reference objective values of the built-in problems."""

REFERENCE_OVERRIDES = {13: 26887.422210752055, 18: 6059.714335048436, 28: 16958.202286942123,
                       29: 2964895.417339159, 30: 2.6585591659695993, 32: -30665.538671783317}
"""Reference values that replace the best known values listed with the suite, because the listed
values lie below the optima of the official code.

RC18, RC28 and RC30: the listed values belong to versions with other variables. The official code
uses plate thicknesses in steps of 0.0625 inch (RC18), at least 5 balls (RC28), and a whole number of
coils and a wire diameter from a table (RC30).

RC13, RC29 and RC32: the listed values are rounded down. The difference is far below 1 percent, but it
is larger than the 1e-8 that a successful run may be above the reference.

The tests of the library rwcop derive all six values (rwcop/tests/test_optima.py)."""


def reference_value(problem) -> float:
    """Reference objective value of a built-in problem."""
    return REFERENCE_OVERRIDES.get(problem.number, problem.best_known)


def relative_gap(f: float, reference: float) -> float:
    """(f - reference) / max(1, |reference|)."""
    return (f - reference) / max(1.0, abs(reference))
