# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Optima given in the notes of the library, for problems whose listed best known value lies below them,
the optima of eleven problems with exact equality constraints, which the README file lists, and further
properties of the official code that the notes or the README file state for RC22, RC24, RC33, RC44 to
RC51, RC55 and RC56.

For the optima, every variable that only tightens the constraints is set to its loosest value, and one
variable follows from the constraint that limits it. At most four variables are left, and a grid of them
is narrowed around its best design. The feed problems are linear programs, whose optima are proved with
multipliers of the constraints.
"""

import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import rwcop
from rwcop.official_data import DataUnavailable
from rwcop.problems import rc45_50, rc51_57


def narrowed(function, lower, upper, points, rounds):
    """Lowest value of ``function(columns) -> (values, designs)`` over a box, and its design."""
    lower, upper = np.array(lower, dtype=float), np.array(upper, dtype=float)
    low, high = lower.copy(), upper.copy()
    for _ in range(rounds):
        axes = [a + np.linspace(0.0, 1.0, points) * (b - a) for a, b in zip(low, high)]
        columns = [m.ravel() for m in np.meshgrid(*axes, indexing="ij")]
        values, designs = function(columns)
        best = int(np.argmin(values))
        center, reach = np.array([c[best] for c in columns]), 3.0 * (high - low) / (points - 1)
        low, high = np.maximum(lower, center - reach), np.minimum(upper, center + reach)
    return values[best], designs[best]


def check(number, value, design):
    """The design gives this value, the notes of the library state it, and the listed value is lower."""
    p = rwcop.get_problem(number)
    r = p.evaluate(np.asarray(design, dtype=float)[None, :])
    assert abs(r.f[0] - value) <= 1e-12 * abs(value) and np.all(r.g <= 1e-8)
    assert np.all((p.lower <= design) & (design <= p.upper))
    stated = float(re.search(r"optimum (?:is )?(-?[0-9]+[.][0-9]+)", " ".join(p.notes)).group(1))
    assert abs(stated - value) <= 1e-13 * abs(value) and p.best_known < stated - 1e-8


def test_process_design_problem():
    """RC13. x2 and x5 occur in the constraints only and tighten them, so both take their lower bounds.
    The objective falls with x1 and x3. For a given x3, the second and the third constraint limit x1."""
    p, x5 = rwcop.get_problem(13), 33.0
    lowest = (np.inf, None)
    for x4 in np.arange(78.0, 103.0):
        def largest_x1(columns):
            x3 = columns[0]
            low, high = np.full(x3.shape, 27.0), np.full(x3.shape, 45.0)

            def result(x1):
                return p.evaluate(np.column_stack([x1, np.full_like(x3, 27.0), x3, np.full_like(x3, x4),
                                                   np.full_like(x3, x5)]))
            for _ in range(60):
                middle = 0.5 * (low + high)
                fits = np.all(result(middle).g[:, 1:] <= 0.0, axis=1)
                low, high = np.where(fits, middle, low), np.where(fits, high, middle)
            r = result(low)
            designs = np.column_stack([low, np.full_like(x3, 27.0), x3, np.full_like(x3, x4), np.full_like(x3, x5)])
            return np.where(np.all(r.g <= 1e-9, axis=1), r.f, np.inf), designs
        found = narrowed(largest_x1, [27.0], [45.0], 61, 3)
        lowest = min(lowest, found, key=lambda pair: pair[0])
    assert lowest[1][3] == 78.0
    check(13, *lowest)


def test_pressure_vessel():
    """RC18. The first two variables act as integers from 1 to 99, in units of 0.0625 inch. For a given
    pair and radius, the cost rises with the length, so the shortest length that holds the required
    volume is best."""
    units = np.arange(1, 100)
    first, second = (a.ravel() for a in np.meshgrid(units, units, indexing="ij"))
    shell, head = 0.0625 * first[:, None], 0.0625 * second[:, None]
    low, high = np.full(shell.shape, 10.0), np.minimum(200.0, np.minimum(shell / 0.0193, head / 0.00954))
    kept = (high >= low).ravel()
    first, second, shell, head, low, high = (a[kept] for a in (first, second, shell, head, low, high))
    rows = np.arange(len(first))
    for _ in range(5):
        radius = low + np.linspace(0.0, 1.0, 501) * (high - low)
        length = np.maximum(10.0, (1_296_000.0 / np.pi - 4.0 / 3.0 * radius**3) / radius**2)
        cost = (0.6224 * shell * radius * length + 1.7781 * head * radius**2
                + 3.1661 * shell**2 * length + 19.84 * shell**2 * radius)
        cost[length > 200.0] = np.inf
        best = np.argmin(cost, axis=1)
        low = radius[rows, np.maximum(best - 1, 0)][:, None]
        high = radius[rows, np.minimum(best + 1, 500)][:, None]
    pair = int(np.argmin(cost[rows, best]))
    assert (first[pair], second[pair]) == (13, 7)
    check(18, cost[pair, best[pair]], np.array([13.0, 7.0, radius[pair, best[pair]], length[pair, best[pair]]]))


def test_rolling_element_bearing():
    """RC28. The number of balls Z enters the objective as Z^(2/3), and the only constraint with Z limits
    it from above, so the smallest number within the bounds is best, 5 after rounding. The variables x6
    to x10 occur in the constraints only and take their loosest values. The ball diameter x2 then starts
    at 18, and the pitch diameter x1 lies between 125 and 160 - 1.6 x2."""
    p = rwcop.get_problem(28)
    assert np.rint(p.lower[2]) == 5.0

    def design(columns):
        share, ball, inner, outer = columns
        pitch = 125.0 + share * (35.0 - 1.6 * ball)
        rest = [np.full_like(ball, a) for a in (0.4, 0.7, 0.3, 0.1, 0.6)]
        designs = np.column_stack([pitch, ball, np.full_like(ball, 5.0), inner, outer, *rest])
        r = p.evaluate(designs)
        return np.where(np.all(r.g <= 1e-9, axis=1), r.f, np.inf), designs
    value, best = narrowed(design, [0.0, 18.0, 0.515, 0.515], [1.0, 21.875, 0.6, 0.6], 21, 3)
    np.testing.assert_allclose(best[:5], [131.2, 18.0, 5.0, 0.6, 0.6])
    check(28, value, best)
    # The listed value belongs to 4 balls
    listed = p.evaluate(np.where(np.arange(10) == 2, 4.0, best)[None, :])
    assert abs(listed.f[0] - p.best_known) < 1e-6


def test_gas_transmission_compressor():
    """RC29. The objective rises with x2, so the constraint x2^2 >= 1 + x4 is met with equality. For given
    x1 and x4, the objective is a x3^(-2/3) + 36900 x3 plus a constant, whose minimum is known."""
    p = rwcop.get_problem(29)

    def best_x2_and_x3(columns):
        x1, x4 = columns
        x2 = np.sqrt(1.0 + x4)
        a = 8.61e5 * np.sqrt(x1) * x2 / np.sqrt(x4)
        x3 = np.clip((2.0 * a / (3.0 * 3.69e4)) ** 0.6, 20.0, 50.0)
        designs = np.column_stack([x1, x2, x3, x4])
        return p.evaluate(designs).f, designs
    check(29, *narrowed(best_x2_and_x3, [20.0, 0.1], [50.0, 60.0], 101, 12))


def test_spring_with_discrete_wire():
    """RC30. For each of the 70 numbers of coils and 42 wire diameters, the objective is proportional to
    the coil diameter, and the fifth and the eighth constraint limit it from below."""
    p = rwcop.get_problem(30)
    coils, index = (a.ravel() for a in np.meshgrid(np.arange(1.0, 71.0), np.arange(1.0, 43.0), indexing="ij"))
    wire = np.sqrt(p.evaluate(np.column_stack([coils, np.ones_like(coils), index])).f * 4.0 / (np.pi**2 * (coils + 2.0)))
    smallest = np.maximum(0.6, np.maximum(3.0 * wire, np.cbrt(1.25 * 11.5e6 * wire**4 / (5600.0 * coils))))
    kept = smallest <= 3.0
    designs = np.column_stack([coils, smallest, index])[kept]
    r = p.evaluate(designs)
    f = np.where(np.all(r.g <= 1e-9, axis=1), r.f, np.inf)
    best = int(np.argmin(f))
    assert tuple(designs[best, [0, 2]]) == (9.0, 36.0)
    check(30, f[best], designs[best])


def test_himmelblau_problem():
    """RC32. The objective rises with x3 > 0, and the first, fourth and sixth constraint limit x3 from
    below, so the smallest x3 that meets them is best. For given x1, x2 and x4, the interval of x5 is
    narrowed first, because the best x5 depends on the other three."""
    p, points = rwcop.get_problem(32), 25

    def best_x3_and_x5(columns):
        x1, x2, x4 = (np.repeat(c, points) for c in columns)
        low, high = np.full(len(columns[0]), 27.0), np.full(len(columns[0]), 45.0)
        rows = np.arange(len(low))
        for _ in range(14):
            grid = low[:, None] + np.linspace(0.0, 1.0, points) * (high - low)[:, None]
            x5 = grid.ravel()
            first = (85.334407 + 0.0056858 * x2 * x5 + 0.0006262 * x1 * x4 - 92.0) / (0.0022053 * x5)
            fourth = np.sqrt(np.maximum(0.0, (90.0 - 80.51249 - 0.0071317 * x2 * x5 - 0.0029955 * x1 * x2) / 0.0021813))
            sixth = (20.0 - 9.300961) / (0.0047026 * x5 + 0.0012547 * x1 + 0.0019085 * x4)
            x3 = np.maximum(27.0, np.maximum(first, np.maximum(fourth, sixth)))
            designs = np.column_stack([x1, x2, x3, x4, x5])
            r = p.evaluate(designs)
            f = np.where((x3 <= 45.0) & np.all(r.g <= 1e-9, axis=1), r.f, np.inf).reshape(grid.shape)
            best = np.argmin(f, axis=1)
            low, high = grid[rows, np.maximum(best - 1, 0)], grid[rows, np.minimum(best + 1, points - 1)]
        return f[rows, best], designs.reshape(*grid.shape, 5)[rows, best]
    value, design = narrowed(best_x3_and_x5, [78.0, 33.0, 27.0], [102.0, 45.0, 45.0], 9, 3)
    np.testing.assert_allclose(design[[0, 1, 3]], [78.0, 33.0, 45.0])
    check(32, value, design)


def exact(number, design, value):
    """The design meets the equality constraints within 1e-7, a thousandth of the tolerance of the suite,
    and gives this value. The README file states it, and the listed value is lower."""
    p = rwcop.get_problem(number)
    r = p.evaluate(np.asarray(design, dtype=float)[None, :])
    assert np.all(r.g <= 1e-9) and np.all(np.abs(r.h) <= 1e-7)
    assert np.all((p.lower <= design) & (design <= p.upper)) and abs(r.f[0] - value) <= 1e-12 * abs(value)
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    listed, stated, below = re.search(rf"\| RC{number:02d} \| (\S+) \| (\S+) \| (\S+) \|", readme).groups()
    assert float(listed) == p.best_known and abs(float(stated) - value) <= 1e-11 * abs(value)
    assert float(below) == float(f"{value - p.best_known:.2g}") > 0.0


def test_heat_exchanger_network_with_exact_equations():
    """RC01. The equations give x3 = 10000 (x7 - 100), x5 = 10000 (300 - x7), x8 = 700 - x7 and
    x9 = 600 + x7. Both logarithms of the seventh equation are then equal, so x7 = 100, x1 x4 = x3 / 200 = 0
    and x2 x6 = 10000. The objective 35 x1^0.6 + 35 x2^0.6 is lowest for x1 = 0 and the largest x6, 600."""
    x2 = 50.0 / 3.0
    exact(1, [0.0, x2, 0.0, 0.0, 2e6, 600.0, 100.0, 600.0, 700.0], 35.0 * x2**0.6)


def test_second_heat_exchanger_network_with_exact_equations():
    """RC02. The first three equations add up to x1 + x2 + x3 = 4e6. This is also the sum of the upper
    bounds, so all three variables are at them, and the next equations give x7 to x11. In each of the last
    three equations, both logarithms are then equal, so they hold for all x4 to x6. The objective falls
    with these three variables, which are therefore at their upper bounds as well."""
    heat, size = np.array([819000.0, 1131000.0, 2050000.0]), np.array([120.0, 80.0, 40.0]) * 0.05074
    design = [*rwcop.get_problem(2).upper[:6], 181.9, 295.0, 218.1, 286.9, 395.0]
    exact(2, design, np.sum((heat / size) ** 0.6))


def test_reactor_network_with_exact_equations():
    """RC04. The four equations give x1 to x4 for any x5 and x6. The second variable of the grid is the
    share of the largest x6 that the inequality allows."""
    p, k1, k3 = rwcop.get_problem(4), 0.09755988, 0.0391908
    k2, k4 = 0.99 * k1, 0.9 * k3

    def from_volumes(columns):
        x5, share = columns
        x6 = np.maximum(1e-5, share * np.minimum(16.0, (4.0 - np.sqrt(x5)) ** 2))
        x2 = 1.0 / (1.0 + k1 * x5 + k2 * x6)
        x1 = x2 * (1.0 + k2 * x6)
        x3 = (1.0 - x1) / (1.0 + k3 * x5)
        designs = np.column_stack([x1, x2, x3, (x3 + x1 - x2) / (1.0 + k4 * x6), x5, x6])
        r = p.evaluate(designs)
        return np.where(np.all(r.g <= 1e-9, axis=1), r.f, np.inf), designs
    value, design = narrowed(from_volumes, [1e-5, 0.0], [16.0, 1.0], 401, 4)
    exact(4, design, value)


def test_pooling_problem_with_exact_equations():
    """RC05. The sulfur content q of the pool fixes the cost 21 - 5 q of its content, and the bypass has
    sulfur 2 and cost 10. For given q, the cheapest mixture of both that meets the sulfur limit of each
    product gives an upper bound of the profit, and the design below reaches the largest bound."""
    q = np.linspace(1.0, 3.0, 2001)
    share = np.linspace(0.0, 1.0, 2001)[:, None]
    cost = 10.0 + share * (11.0 - 5.0 * q)
    sulfur = 2.0 + share * (q - 2.0)
    first = np.where(sulfur <= 2.5 + 1e-12, cost, np.inf).min(axis=0)
    second = np.where(sulfur <= 1.5 + 1e-12, cost, np.inf).min(axis=0)
    profit = 100.0 * np.maximum(0.0, 9.0 - first) + 200.0 * np.maximum(0.0, 15.0 - second)
    assert abs(profit.max() - 400.0) < 1e-9 and np.argmax(profit) == 0
    exact(5, [0.0, 200.0, 0.0, 100.0, 0.0, 100.0, 0.0, 100.0, 1.0], -400.0)


def test_process_synthesis_problem_with_exact_equations():
    """RC09. The equation x1 = 2 exp(-x2) makes the objective 4 exp(-x2) + x2 - x3, which falls until
    x2 = ln 4. The inequality x2 + x3 <= x1 excludes x3 = 1 for all x2 >= 0.5 and ends the search at
    x1 = x2 for x3 = 0. For x3 = -1, which the official code allows, the objective is at least 2 + ln 4."""
    low, high = 0.5, 1.4
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if middle < 2.0 * np.exp(-middle) else (low, middle)
    assert 0.5 + 1.0 > 2.0 * np.exp(-0.5) and high < np.log(4.0) and 3.0 * low < 2.0 + np.log(4.0)
    exact(9, [low, low, 0.0], 3.0 * low)


def test_two_reactor_problem_with_exact_equations():
    """RC11. The equations and inequalities select one of the two reactors, and the other one has neither
    feed nor volume. The volume gives the feed, so one variable is left for each reactor."""
    p = rwcop.get_problem(11)

    def one_reactor(number, conversion, rate):
        def from_volume(columns):
            feed = 10.0 / (conversion * (1.0 - np.exp(-rate * columns[0])))
            designs = np.zeros((feed.size, 7))
            designs[:, number], designs[:, 2 + number], designs[:, 4 + number] = feed, columns[0], 1.0
            designs[:, 6] = feed
            return np.where(feed <= 20.0, p.evaluate(designs).f, np.inf), designs
        return narrowed(from_volume, [0.01], [10.0], 1001, 6)
    first, second = one_reactor(0, 0.9, 0.5), one_reactor(1, 0.8, 0.4)
    assert first[0] < second[0]
    exact(11, first[1], first[0])


def test_step_cone_pulley_with_exact_equations():
    """RC23. The first diameter gives the others, because all belts have the same length, and the smallest
    width that carries the power is the best one. One variable is left."""
    p, ratio = rwcop.get_problem(23), np.array([750.0, 450.0, 250.0, 150.0]) / 350.0

    def from_first_diameter(columns):
        square, linear = (ratio - 1.0) ** 2 / 12.0, np.pi / 2.0 * (1.0 + ratio)
        length = (square[0] * columns[0] ** 2 + linear[0] * columns[0])[:, None]
        d = 2.0 * length / (linear + np.sqrt(linear**2 + 4.0 * square * length))
        grip = 1.0 - np.exp(-0.35 * (np.pi - 2.0 * np.arcsin((ratio - 1.0) * d / 6.0)))
        width = np.max(0.75 * 745.6998 / (1.75e6 * 8e-3 * grip * np.pi * d * 350.0 * ratio / 60.0), axis=1)
        designs = 1e3 * np.column_stack([d, width])
        r = p.evaluate(designs)
        valid = np.all(r.g <= 1e-9, axis=1) & np.all(designs <= p.upper, axis=1)
        return np.where(valid, r.f, np.inf), designs
    value, design = narrowed(from_first_diameter, [0.001], [0.06], 2001, 6)
    exact(23, design, value)


@pytest.mark.parametrize("number, ingredients, active", [
    (52, (16, 18, 35, 47, 50, 55, 58), {"tdn": 0, "calcium": 1, "phosphorus": 1, "roughage_share": 0,
                                        "moisture": 0, "concentrate": 0}),
    (53, (12, 36, 37, 39, 50, 54), {"protein": 0, "tdn": 0, "phosphorus": 0, "roughage_share": 0,
                                    "concentrate": 0}),
    (54, (12, 36, 47, 52, 53, 54, 58), {"protein": 0, "tdn": 1, "calcium": 1, "phosphorus": 0,
                                        "roughage_share": 0, "concentrate": 0}),
    (57, (14, 19, 22, 36, 55, 58), {}),
])
def test_rations_with_exact_equations(number, ingredients, active):
    """RC52, RC53, RC54 and RC57 are linear programs, because the limits of the two mass shares can be
    multiplied by the mass of the ration. Let a x = b hold for the equality constraints, and a x >= b or
    a x <= b for the limits in ``active`` (0 lower, 1 upper). The cost c x of every design that meets them
    is at least m b plus the smallest value of (c - m a) x within the bounds, for multipliers m >= 0 of
    lower and m <= 0 of upper limits. The multipliers with c = m a for the ingredients of the design below
    give a limit that this design reaches, so no other design is cheaper."""
    problem = rwcop.get_problem(number)
    try:
        table = rwcop.core.load_data(rc51_57.BEEF_TABLE if number < 55 else rc51_57.DAIRY_TABLE)
    except DataUnavailable as exc:
        pytest.skip(str(exc))
    if number < 55:
        limits, cost = rc51_57.BEEF_CASES[number], table[rc51_57.BEEF_COST]
        roughage, concentrate = np.zeros((2, problem.dimension))
        roughage[rc51_57.ROUGHAGE], concentrate[rc51_57.CONCENTRATE] = 1.0, 1.0
        contents = {"protein": table[rc51_57.BEEF_PROTEIN], "tdn": table[rc51_57.BEEF_TDN],
                    "calcium": table[rc51_57.BEEF_CALCIUM], "phosphorus": table[rc51_57.BEEF_PHOSPHORUS],
                    "concentrate": concentrate}
        shares = {"roughage_share": roughage, "moisture": table[rc51_57.BEEF_MOISTURE]}
        a, b = [table[rc51_57.BEEF_DRY_MATTER]], [limits.dry_matter]
        for name, side in active.items():
            limit = getattr(limits, name)[side]
            a.append(shares[name] - limit if name in shares else contents[name])
            b.append(0.0 if name in shares else limit)
    else:
        cost, b = table[rc51_57.DAIRY_COST], rc51_57.DAIRY_CASES[number]
        a = [table[rc51_57.DAIRY_ENERGY], table[rc51_57.DAIRY_METHIONINE], table[rc51_57.DAIRY_LYSINE],
             table[rc51_57.DAIRY_CALCIUM], table[rc51_57.DAIRY_PHOSPHORUS],
             table[rc51_57.DAIRY_AMINO_ACIDS].sum(axis=0)]
    a, b, chosen = np.array(a), np.array(b), list(ingredients)
    design = np.zeros(problem.dimension)
    design[chosen] = np.linalg.solve(a[:, chosen], b)
    multipliers = np.linalg.solve(a[:, chosen].T, cost[chosen])
    assert all(m >= 0.0 if side == 0 else m <= 0.0 for m, side in zip(multipliers[1:], active.values()))
    rest = cost - multipliers @ a
    lowest = multipliers @ b + np.minimum(rest * problem.lower, rest * problem.upper).sum()
    assert abs(lowest - cost @ design) <= 1e-11 * lowest
    exact(number, design, cost @ design)


def test_planetary_gear_train_has_a_better_design_than_the_listed_one():
    """RC22. The notes name a feasible design whose objective is lower than the listed value."""
    p = rwcop.get_problem(22)
    r = p.evaluate(np.array([[25.0, 15.0, 16.0, 19.0, 14.0, 69.0, 3.0, 3.0, 1.0]]))
    assert np.all(r.g <= 0.0) and np.all(r.h == 0.0)
    assert abs(r.f[0] - 0.52325) < 1e-12 and r.f[0] < p.best_known


def test_robot_gripper_with_a_missed_force():
    """RC24. The objective should be the largest minus the smallest gripping force for displacements z from
    0 to 99.9999. For the design in the notes, the force rises from z = 0, reaches its largest value near
    the middle and falls to its smallest value at the other end. The official code takes the force at z = 0
    for the smallest one."""
    p, design = rwcop.get_problem(24), np.array([150.0, 149.9, 200.0, 0.0, 150.0, 101.0, 2.3])
    r = p.evaluate(design[None, :])
    assert np.all(r.g <= 0.0) and "(150, 149.9, 200, 0, 150, 101, 2.3)" in p.notes[0]
    a, b, c, e, _, l, _ = design
    z = np.linspace(0.0, 99.9999, 20001)
    reach = np.hypot(l - z, e)
    alpha = np.arccos((a**2 + reach**2 - b**2) / (2.0 * a * reach))
    beta = np.arccos((b**2 + reach**2 - a**2) / (2.0 * b * reach))
    force = 100.0 * b * np.sin(alpha + beta) / (2.0 * c * np.cos(alpha + np.arctan(e / (l - z))))
    assert np.argmin(force) == len(z) - 1 and abs(z[np.argmax(force)] - 53.27) < 0.01
    assert abs(r.f[0] - (force.max() - force[0])) < 1e-5 and abs(r.f[0] - 2.669) < 5e-4
    assert abs(force.max() - force.min() - 70.65) < 5e-3


def test_topology_problem_is_solved_by_full_density():
    """RC33. The objective is the work of a fixed load, which falls when any element becomes denser. The
    constraints are weighted means of its derivatives and therefore never positive."""
    p, rng = rwcop.get_problem(33), np.random.default_rng(33)
    full = p.evaluate(np.ones((1, p.dimension)))
    assert abs(full.f[0] - p.best_known) < 1e-9 and np.all(p.upper == 1.0)
    designs = p.lower + rng.random((300, p.dimension)) * (p.upper - p.lower)
    r = p.evaluate(designs)
    assert np.all(r.g < 0.0) and np.all(r.f > full.f[0])
    denser = designs.copy()
    denser[np.arange(300), np.arange(300) % p.dimension] = 1.0
    assert np.all(p.evaluate(denser).f <= r.f)


def test_wind_farm_does_not_check_the_last_turbine():
    """RC44. The turbines stand at least 480 m apart, and the constraints ask for 200 m. Then the last
    one, and after it the last but one, takes the place of the first."""
    p, places = rwcop.get_problem(44), 40.0 + 480.0 * np.arange(5)
    design = np.array([(x, y) for x in places for y in places[:3]]).ravel()
    apart = p.evaluate(design).g
    design[-2:] = design[:2]
    assert np.all(apart <= -280.0) and np.array_equal(p.evaluate(design).g, apart)
    design[-4:-2] = design[:2]
    assert np.sum(p.evaluate(design).g > 0.0) == 1


def test_inverter_problems_leave_out_the_order_89():
    """RC45 to RC50. The orders are odd and not divisible by three, up to 97."""
    orders = {k for k in range(5, 98) if k % 2 and k % 3}
    assert orders - set(rc45_50.HARMONIC_ORDERS) == {89} and len(rc45_50.HARMONIC_ORDERS) == len(orders) - 1
    assert all("89" in rwcop.get_problem(number).notes[0] for number in range(45, 51))


def test_beef_ration_without_a_feasible_design():
    """RC51. Let M be the mass of the ration. The concentrates weigh at least 9.2 kg and the roughages at
    least 0.295 M, and no ingredient belongs to both groups, so M >= 9.2 / (1 - 0.295). At most 0.4712 M is
    moisture. The dry matter and the moisture of every ingredient add up to at least its mass, so the dry
    matter of the ration is at least (1 - 0.4712) M. This is more than the equality constraint allows."""
    problem, exact = rwcop.get_problem(51), lambda number: Fraction(repr(float(number)))
    try:
        table = rwcop.core.load_data(rc51_57.BEEF_TABLE)
    except DataUnavailable as exc:
        pytest.skip(str(exc))
    limits = rc51_57.BEEF_CASES[51]
    assert rc51_57.ROUGHAGE.stop <= rc51_57.CONCENTRATE.start and np.all(problem.lower >= 0.0)
    assert all(exact(dry) + exact(moisture) >= 1
               for dry, moisture in zip(table[rc51_57.BEEF_DRY_MATTER], table[rc51_57.BEEF_MOISTURE]))
    mass = exact(limits.concentrate[0]) / (1 - exact(limits.roughage_share[0]))
    dry_matter = (1 - exact(limits.moisture[1])) * mass
    assert dry_matter > exact(limits.dry_matter) + exact(rwcop.EQUALITY_TOLERANCE)
    assert abs(float(dry_matter) - 6.90065) < 5e-6 and "at least 6.90065 kg of dry matter" in problem.notes[0]
    # A design close to this limit meets all inequality constraints and misses the equality constraint
    design = np.zeros(problem.dimension)
    design[[12, 36, 37, 39, 52, 54]] = 3.8497, 8.8171, 0.0659, 0.0397, 0.1801, 0.0972
    result = problem.evaluate(design)
    assert np.all(result.g <= 1e-12) and result.h[0] == pytest.approx(7.2326e-4, abs=1e-9)


@pytest.mark.parametrize("number, weights, least, amounts", [
    (55, ("-0.307883", "423.941969", "113.13941", "219.922242", "-231.698333", "-10.990162"), "1.4e-5",
     {8: 0.007077, 19: 5.071692, 22: 0.765026, 55: 0.926768, 58: 0.842363}),
    (56, ("-1.302027", "406.452954", "142.557953", "297.091844", "-145.520538", "-7.074685"), "5.1e-5",
     {13: 1.880573, 14: 3.4977, 19: 10.0, 22: 1.611739, 55: 1.930462, 58: 1.714824}),
])
def test_dairy_rations_without_an_exact_solution(number, weights, least, amounts):
    """RC55 and RC56. The weighted sum of the six equality constraints, divided by the sum of the absolute
    weights, is at most the largest deviation from zero. It is linear in the amounts, so its smallest value
    within the bounds follows from the sign of each coefficient. This value is a lower limit of the largest
    deviation of every design. The weights are rounded results of a linear program."""
    problem, exact = rwcop.get_problem(number), lambda value: Fraction(repr(float(value)))
    try:
        table = rwcop.core.load_data(rc51_57.DAIRY_TABLE)
    except DataUnavailable as exc:
        pytest.skip(str(exc))
    weights = [Fraction(weight) for weight in weights]
    rows = [rc51_57.DAIRY_ENERGY, rc51_57.DAIRY_METHIONINE, rc51_57.DAIRY_LYSINE, rc51_57.DAIRY_CALCIUM,
            rc51_57.DAIRY_PHOSPHORUS]
    smallest = -sum(w * exact(need) for w, need in zip(weights, rc51_57.DAIRY_CASES[number]))
    for ingredient in range(problem.dimension):
        contents = [exact(table[row][ingredient]) for row in rows]
        contents.append(sum(exact(value) for value in table[rc51_57.DAIRY_AMINO_ACIDS, ingredient]))
        coefficient = sum(w * content for w, content in zip(weights, contents))
        limits = problem.lower[ingredient], problem.upper[ingredient]
        smallest += min(coefficient * exact(limit) for limit in limits)
    assert smallest / sum(abs(w) for w in weights) > Fraction(least)
    # A design close to this limit is feasible within the tolerance
    design = np.zeros(problem.dimension)
    design[list(amounts)] = list(amounts.values())
    result = problem.evaluate(design)
    assert result.h.size == 6 and result.g.size == 0
    assert float(least) < np.abs(result.h).max() < 1.2 * float(least) < rwcop.EQUALITY_TOLERANCE
