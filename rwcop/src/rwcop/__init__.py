# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Python implementation of the 57 real-world constrained optimization problems of the
CEC 2020 suite, checked against the official MATLAB code."""

from .budget import BudgetExhausted, CountedProblem
from .core import (
    EQUALITY_TOLERANCE,
    Evaluation,
    Problem,
    all_problems,
    get_problem,
    implemented,
    is_feasible,
    mean_violation,
)
from . import problems as _problems  # noqa: F401  (registers the evaluation functions)

__version__ = "1.1.0"

__all__ = [
    "BudgetExhausted",
    "CountedProblem",
    "EQUALITY_TOLERANCE",
    "Evaluation",
    "Problem",
    "all_problems",
    "get_problem",
    "implemented",
    "is_feasible",
    "mean_violation",
    "__version__",
]
