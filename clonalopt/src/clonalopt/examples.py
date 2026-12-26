# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Example problems written as formulas.

Each example is the formula version of a problem in the built-in library and evaluates to the
same values (see tests/test_custom.py).
"""

THREE_BAR_TRUSS = {
    "name": "Three-bar truss (formula version of RC20)",
    "variables": [
        {"name": "A1", "lower": 0.0, "upper": 1.0, "unit": ""},
        {"name": "A2", "lower": 0.0, "upper": 1.0, "unit": ""},
    ],
    "objective": "(2*sqrt(2)*A1 + A2) * 100",
    "constraints": [
        "(sqrt(2)*A1 + A2) / (sqrt(2)*A1^2 + 2*A1*A2) * 2 <= 2",
        "A2 / (sqrt(2)*A1^2 + 2*A1*A2) * 2 <= 2",
        "1 / (sqrt(2)*A2 + A1) * 2 <= 2",
    ],
}

SPRING = {
    "name": "Tension/compression spring (formula version of RC17)",
    "variables": [
        {"name": "d", "lower": 0.05, "upper": 2.0, "unit": ""},
        {"name": "D", "lower": 0.25, "upper": 1.3, "unit": ""},
        {"name": "N", "lower": 2.0, "upper": 15.0, "unit": ""},
    ],
    "objective": "d^2 * D * (N + 2)",
    "constraints": [
        "1 - D^3 * N / (71785 * d^4) <= 0",
        "(4 * D^2 - d * D) / (12566 * (D * d^3 - d^4)) + 1 / (5108 * d^2) - 1 <= 0",
        "1 - 140.45 * d / (D^2 * N) <= 0",
        "(d + D) / 1.5 - 1 <= 0",
    ],
}

EXAMPLES = {"three_bar_truss": THREE_BAR_TRUSS, "spring": SPRING}
"""Examples offered in the interface, keyed by identifier."""

EXAMPLE_EQUIVALENTS = {"three_bar_truss": 20, "spring": 17}
"""Built-in problem number that each example reproduces."""
