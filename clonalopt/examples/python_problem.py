# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""A design problem written as a Python function.

Start the page with this problem, from the main folder of the repository:

    python -m clonalopt --problems clonalopt/examples/python_problem.py

The function receives one design and returns the objective and the inequality values, each of
which is satisfied when it is at most zero. The example is the three-bar truss (problem RC20 of
the built-in library): choose the cross-section areas A1 and A2 that minimize the volume of the
truss while the stresses in the three bars stay within the allowable stress.
"""

import math

from clonalopt import FunctionProblem

LOAD = 2.0
ALLOWABLE_STRESS = 2.0
LENGTH = 100.0


def stresses(x):
    a1, a2 = x
    denominator = math.sqrt(2.0) * a1 ** 2 + 2.0 * a1 * a2
    return [
        (math.sqrt(2.0) * a1 + a2) / denominator * LOAD,
        a2 / denominator * LOAD,
        1.0 / (math.sqrt(2.0) * a2 + a1) * LOAD,
    ]


def three_bar_truss(x):
    a1, a2 = x
    volume = (2.0 * math.sqrt(2.0) * a1 + a2) * LENGTH
    return volume, [stress - ALLOWABLE_STRESS for stress in stresses(x)]


def stress_rows(x):
    """Rows (label, value, unit, reference) that the page lists under the best design."""
    return [(f"Stress in bar {i} (at most {ALLOWABLE_STRESS:g})", stress, "", None) for i, stress in enumerate(stresses(x), 1)]


PROBLEMS = [
    FunctionProblem(
        name="Three-bar truss (Python function)",
        variables=[("A1", 0.01, 1.0), ("A2", 0.01, 1.0)],
        function=three_bar_truss,
        outputs=stress_rows,
        description="Minimize the volume of a three-bar truss subject to stress limits.",
        reference=263.89584338,
        notes=("The reference is the best known value of problem RC20, which has the same formulas "
               "with lower bounds of 0.",),
    )
]
