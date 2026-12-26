# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""RC01 to RC14: industrial chemical processes, process synthesis and design."""

import numpy as np

from ..core import load_data, matlab_round, no_constraints, register  # noqa: F401

# Offset added to the arguments of the logarithms of RC01 and RC02.
_LOG_OFFSET = 1e-8

# Separation networks of RC06 and RC07: total feed flow, share of each of the three
# components in the feed, and component amounts required in the product stream.
_FEED_TOTAL = 300.0
_THIRD = 1.0 / 3.0
_PRODUCT_AMOUNTS = np.array([30.0, 50.0, 30.0])

# RC06: component fractions (three components) of each stream, keyed by the variable
# number of the stream flow; fractions fixed at zero (h27 to h32, in this order); cost
# coefficients (constant term, per unit flow x5, per unit flow x13).
_RC06_FRACTIONS = {5: (21, 24, 27), 6: (22, 25, 28), 9: (23, 26, 29),
                   13: (30, 33, 36), 14: (31, 34, 37), 18: (32, 35, 38)}
_RC06_ZERO_FRACTIONS = (25, 28, 23, 37, 32, 35)
_RC06_COST = (0.9979, 0.00432, 0.01517)

# RC07: component fractions of each stream, keyed by the variable number of the stream
# flow; component flows entering the separators fed by x5 and x13; fractions fixed at zero
# (h34, h35); cost coefficients c[k, i] of separator i (rows k = 1 to 6 of the definition).
_RC07_FRACTIONS = {5: (33, 34, 36), 6: (21, 42, 43), 9: (41, 23, 44),
                   13: (38, 39, 40), 14: (45, 22, 48), 18: (46, 47, 30)}
_RC07_COMPONENT_FLOWS = {5: (25, 29, 35), 13: (37, 27, 32)}
_RC07_ZERO_FRACTIONS = (43, 46)
_RC07_COST = np.array([
    [0.23947, 0.75835],
    [-0.0139904, -0.0661588],
    [0.0093514, 0.0338147],
    [0.0077308, 0.0373349],
    [-0.0005719, 0.0016371],
    [0.0042656, 0.0288996],
])

# RC12: exponent of (x1 - 1) in the objective of the official code (the definition has 2).
_RC12_X1_EXPONENT = 22

# RC13: constants a1 to a12 of the constraints.
_RC13_A = (85.334407, 0.0056858, 0.0006262, 0.0022053, 80.51249, 0.0071317,
           0.0029955, 0.0021813, 9.300961, 0.0047026, 0.0012547, 0.0019085)

# RC14: size factors S[i, j] and processing times t[i, j] of product i in stage j,
# production targets Q[i], time horizon H, cost coefficient alpha and cost exponent beta.
_RC14_SIZE_FACTORS = np.array([[2.0, 3.0, 4.0], [4.0, 6.0, 3.0]])
_RC14_TIMES = np.array([[8.0, 20.0, 8.0], [16.0, 4.0, 4.0]])
_RC14_TARGETS = (40000.0, 20000.0)
_RC14_HORIZON = 6000.0
_RC14_COST_COEF = 250.0
_RC14_COST_EXPONENT = 0.6


def _variable_getter(x):
    """Return var(k), the column of x that holds the variable with 1-based number k."""
    def var(k):
        return x[:, k - 1]
    return var


def _columns(x, numbers):
    """Columns of x for a sequence of 1-based variable numbers, as an (n, m) array."""
    return x[:, np.asarray(numbers, dtype=int) - 1]


def _sum_of_columns(a):
    """Row sums of a, adding the columns from left to right."""
    total = a[:, 0]
    for j in range(1, a.shape[1]):
        total = total + a[:, j]
    return total


def _splitter_balances(var):
    """Feed split and splitter flow balances shared by RC06 and RC07 (h1 to h5)."""
    return np.column_stack([
        var(1) + var(2) + var(3) + var(4) - _FEED_TOTAL,
        var(6) - var(7) - var(8),
        var(9) - var(10) - var(11) - var(12),
        var(14) - var(15) - var(16) - var(17),
        var(18) - var(19) - var(20),
    ])


def _product_balances(var, fractions):
    """Component balances of the product stream shared by RC06 and RC07: one third of the
    feed split x3 plus the parts x7, x11, x16 and x19 of streams 6, 9, 14 and 18."""
    return (_THIRD * var(3)[:, None] + var(7)[:, None] * fractions[6]
            + var(11)[:, None] * fractions[9] + var(16)[:, None] * fractions[14]
            + var(19)[:, None] * fractions[18] - _PRODUCT_AMOUNTS)


@register(1)
def _rc01(x):
    """Heat exchanger network design (case 1): exchanger areas x1, x2, heat loads x3, x5,
    temperature differences x4, x6 and stream temperatures x7 to x9; minimize the cost of
    the two exchangers."""
    x1, x2, x3, x4, x5, x6, x7, x8, x9 = x.T
    cost_coef, cost_exponent = 35.0, 0.6
    transfer_coef = 200.0
    heat_capacity_flow = 10000.0
    f = cost_coef * x1**cost_exponent + cost_coef * x2**cost_exponent
    h = np.column_stack([
        transfer_coef * x1 * x4 - x3,
        transfer_coef * x2 * x6 - x5,
        x3 - heat_capacity_flow * (x7 - 100),
        x5 - heat_capacity_flow * (300 - x7),
        x3 - heat_capacity_flow * (600 - x8),
        x5 - heat_capacity_flow * (900 - x9),
        (x4 * np.log(np.abs(x8 - 100) + _LOG_OFFSET) - x4 * np.log((600 - x7) + _LOG_OFFSET)
         - x8 + x7 + 500),
        x6 * np.log(np.abs(x9 - x7) + _LOG_OFFSET) - x6 * np.log(600.0) - x9 + x7 + 600,
    ])
    return f, no_constraints(x.shape[0]), h


@register(2)
def _rc02(x):
    """Heat exchanger network design (case 2): heat loads x1 to x3, temperature-difference
    variables x4 to x6 and stream temperatures x7 to x11; minimize the cost of the three
    exchangers."""
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11 = x.T
    cost_exponent = 0.6
    transfer_coefs = (120.0, 80.0, 40.0)
    heat_capacity_flow = 1e4
    f = ((x1 / (transfer_coefs[0] * x4))**cost_exponent
         + (x2 / (transfer_coefs[1] * x5))**cost_exponent
         + (x3 / (transfer_coefs[2] * x6))**cost_exponent)
    h = np.column_stack([
        x1 - heat_capacity_flow * (x7 - 100),
        x2 - heat_capacity_flow * (x8 - x7),
        x3 - heat_capacity_flow * (500 - x8),
        x1 - heat_capacity_flow * (300 - x9),
        x2 - heat_capacity_flow * (400 - x10),
        x3 - heat_capacity_flow * (600 - x11),
        (x4 * np.log(np.abs(x9 - 100) + _LOG_OFFSET) - x4 * np.log(300 - x7 + _LOG_OFFSET)
         - x9 - x7 + 400),
        (x5 * np.log(np.abs(x10 - x7) + _LOG_OFFSET) - x5 * np.log(np.abs(400 - x8) + _LOG_OFFSET)
         - x10 + x7 - x8 + 400),
        x6 * np.log(np.abs(x11 - x8) + _LOG_OFFSET) - x6 * np.log(100.0) - x11 + x8 + 100,
    ])
    return f, no_constraints(x.shape[0]), h


@register(3)
def _rc03(x):
    """Optimal operation of an alkylation unit: seven process variables x1 to x7; maximize
    the alkylation profit, evaluated as the minimization of its negative."""
    x1, x2, x3, x4, x5, x6, x7 = x.T
    f = -1.715 * x1 - 0.035 * x1 * x6 - 4.0565 * x3 - 10.0 * x2 + 0.063 * x3 * x5
    g = np.column_stack([
        0.0059553571 * x6**2 * x1 + 0.88392857 * x3 - 0.1175625 * x6 * x1 - x1,
        1.1088 * x1 + 0.1303533 * x1 * x6 - 0.0066033 * x1 * x6**2 - x3,
        6.66173269 * x6**2 + 172.39878 * x5 - 56.596669 * x4 - 191.20592 * x6 - 10000,
        1.08702 * x6 + 0.32175 * x4 - 0.03762 * x6**2 - x5 + 56.85075,
        0.006198 * x7 * x4 * x3 + 2462.3121 * x2 - 25.125634 * x2 * x4 - x3 * x4,
        161.18996 * x3 * x4 + 5000.0 * x2 * x4 - 489510.0 * x2 - x3 * x4 * x7,
        0.33 * x7 - x5 + 44.333333,
        0.022556 * x5 - 0.007595 * x7 - 1.0,
        0.00061 * x3 - 0.0005 * x1 - 1.0,
        0.819672 * x1 - x3 + 0.819672,
        24500.0 * x2 - 250.0 * x2 * x4 - x3 * x4,
        1020.4082 * x4 * x2 + 1.2244898 * x3 * x4 - 100000 * x2,
        6.25 * x1 * x6 + 6.25 * x1 - 7.625 * x3 - 100000,
        1.22 * x3 - x6 * x1 - x1 + 1.0,
    ])
    return f, g, no_constraints(x.shape[0])


@register(4)
def _rc04(x):
    """Reactor network design: concentrations x1 to x4 in two stirred tank reactors in
    series and reactor volumes x5, x6; maximize the product concentration x4, evaluated as
    the minimization of -x4."""
    x1, x2, x3, x4, x5, x6 = x.T
    k1 = 0.09755988
    k2 = 0.99 * k1
    k3 = 0.0391908
    k4 = 0.9 * k3
    volume_root_limit = 4.0
    f = -x4
    g = (x5**0.5 + x6**0.5 - volume_root_limit)[:, None]
    h = np.column_stack([
        x1 + k1 * x2 * x5 - 1,
        x2 - x1 + k2 * x2 * x6,
        x3 + x1 + k3 * x3 * x5 - 1,
        x4 - x3 + x2 - x1 + k4 * x4 * x6,
    ])
    return f, g, h


@register(5)
def _rc05(x):
    """Haverly's pooling problem: product flows x1, x2, pool feeds x3, x4, bypass flows
    x5, x6, pool outflows x7, x8 and pool sulfur quality x9; maximize the profit, evaluated
    as the minimization of its negative."""
    x1, x2, x3, x4, x5, x6, x7, x8, x9 = x.T
    price1, price2 = 9.0, 15.0
    cost_a, cost_b, cost_c = 6.0, 16.0, 10.0
    sulfur_a, sulfur_b, sulfur_c = 3.0, 1.0, 2.0
    sulfur_limit1, sulfur_limit2 = 2.5, 1.5
    f = -(price1 * x1 + price2 * x2 - cost_a * x3 - cost_b * x4 - cost_c * (x5 + x6))
    g = np.column_stack([
        x9 * x7 + sulfur_c * x5 - sulfur_limit1 * x1,
        x9 * x8 + sulfur_c * x6 - sulfur_limit2 * x2,
    ])
    h = np.column_stack([
        x7 + x8 - x3 - x4,
        x1 - x7 - x5,
        x2 - x8 - x6,
        x9 * x7 + x9 * x8 - sulfur_a * x3 - sulfur_b * x4,
    ])
    return f, g, h


@register(6)
def _rc06(x):
    """Blending-pooling-separation problem: stream flows x1 to x20 and component fractions
    x21 to x38 of a network of two separators; minimize the separator operating cost."""
    var = _variable_getter(x)
    a = {s: _columns(x, numbers) for s, numbers in _RC06_FRACTIONS.items()}

    def flow(k):
        return var(k)[:, None]

    cost0, cost5, cost13 = _RC06_COST
    f = cost0 + cost5 * var(5) + cost13 * var(13)
    separator1 = flow(5) * a[5] - flow(6) * a[6] - flow(9) * a[9]
    separator2 = flow(13) * a[13] - flow(14) * a[14] - flow(18) * a[18]
    mixer1 = _THIRD * flow(1) + flow(15) * a[14] - flow(5) * a[5]
    mixer2 = _THIRD * flow(2) + flow(10) * a[9] - flow(13) * a[13]
    closure = np.column_stack([_sum_of_columns(a[s]) - 1 for s in (5, 6, 9, 13, 14, 18)])
    h = np.hstack([
        _splitter_balances(var),
        separator1,
        separator2,
        mixer1,
        mixer2,
        _product_balances(var, a),
        closure,
        _columns(x, _RC06_ZERO_FRACTIONS),
    ])
    return f, no_constraints(x.shape[0]), h


@register(7)
def _rc07(x):
    """Propane, isobutane, n-butane nonsharp separation: stream flows x1 to x20 and
    component fractions, recoveries and component flows x21 to x48 of a network of two
    separators; minimize the separator cost."""
    var = _variable_getter(x)
    a = {s: _columns(x, numbers) for s, numbers in _RC07_FRACTIONS.items()}
    m = {s: _columns(x, numbers) for s, numbers in _RC07_COMPONENT_FLOWS.items()}

    def flow(k):
        return var(k)[:, None]

    def separator_cost(i, feed, recovery1, recovery2, fraction1, fraction2):
        c = _RC07_COST[:, i]
        return (c[1] + c[2] * recovery1 + c[3] * recovery2 + c[4] * fraction1
                + c[5] * fraction2) * feed

    f = (_RC07_COST[0, 0] + separator_cost(0, var(5), var(24), var(28), var(33), var(34))
         + _RC07_COST[0, 1] + separator_cost(1, var(13), var(26), var(31), var(38), var(39)))
    recoveries = np.column_stack([
        var(6) * var(21) - var(24) * var(25),
        var(14) * var(22) - var(26) * var(27),
        var(9) * var(23) - var(28) * var(29),
        var(18) * var(30) - var(31) * var(32),
    ])
    feed1 = m[5] - flow(5) * a[5]
    feed2 = m[13] - flow(13) * a[13]
    separator1 = m[5] - flow(6) * a[6] - flow(9) * a[9]
    separator2 = m[13] - flow(14) * a[14] - flow(18) * a[18]
    mixer1 = _THIRD * flow(1) + flow(15) * a[14] - m[5]
    mixer2 = _THIRD * flow(2) + flow(10) * a[9] - m[13]
    closure = np.column_stack([_sum_of_columns(a[s]) - 1 for s in (5, 6, 9, 13, 14, 18)])
    h = np.hstack([
        _splitter_balances(var),
        recoveries,
        feed1,
        feed2,
        separator1,
        separator2,
        mixer1,
        mixer2,
        closure,
        _columns(x, _RC07_ZERO_FRACTIONS),
        _product_balances(var, a),
    ])
    return f, no_constraints(x.shape[0]), h


@register(8)
def _rc08(x):
    """Process synthesis problem with two variables: continuous x1 and binary x2 (rounded
    inside the function); minimize 2 x1 + x2."""
    x1 = x[:, 0]
    y = matlab_round(x[:, 1])
    f = 2 * x1 + y
    g = np.column_stack([
        1.25 - x1**2 - y,
        x1 + y - 1.6,
    ])
    return f, g, no_constraints(x.shape[0])


@register(9)
def _rc09(x):
    """Process synthesis and design problem: continuous x1, x2 and binary x3 (rounded inside
    the function)."""
    x1, x2 = x[:, 0], x[:, 1]
    y = matlab_round(x[:, 2])
    f = -y + 2 * x1 + x2
    g = (-x1 + x2 + y)[:, None]
    h = (x1 - 2 * np.exp(-x2))[:, None]
    return f, g, h


@register(10)
def _rc10(x):
    """Process flow sheeting problem: continuous x1, x2 and binary x3 (rounded inside the
    function)."""
    x1, x2 = x[:, 0], x[:, 1]
    y = matlab_round(x[:, 2])
    f = -0.7 * y + 5 * (x1 - 0.5)**2 + 0.8
    g = np.column_stack([
        -np.exp(x1 - 0.2) - x2,
        x2 + 1.1 * y + 1,
        x1 - y - 0.2,
    ])
    return f, g, no_constraints(x.shape[0])


@register(11)
def _rc11(x):
    """Two-reactor problem: feed flows x1, x2 and volumes x3, x4 of the two reactors,
    reactor selections x5, x6 (binary, rounded inside the function) and total feed x7;
    minimize the cost."""
    feed1, feed2, volume1, volume2, total_feed = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 6]
    y1, y2 = matlab_round(x[:, 4]), matlab_round(x[:, 5])
    demand = 10.0
    max_volume, max_feed = 10.0, 20.0
    output1 = 0.9 * (1 - np.exp(-0.5 * volume1)) * feed1
    output2 = 0.8 * (1 - np.exp(-0.4 * volume2)) * feed2
    f = 7.5 * y1 + 5.5 * y2 + 7 * volume1 + 6 * volume2 + 5 * total_feed
    g = np.column_stack([
        volume1 - max_volume * y1,
        volume2 - max_volume * y2,
        feed1 - max_feed * y1,
        feed2 - max_feed * y2,
    ])
    h = np.column_stack([
        y1 + y2 - 1,
        output1 + output2 - demand,
        feed1 + feed2 - total_feed,
        output1 * y1 + output2 * y2 - demand,
    ])
    return f, g, h


@register(12)
def _rc12(x):
    """Process synthesis problem with seven variables: continuous x1 to x3 and binary x4 to
    x7 (rounded inside the function)."""
    x1, x2, x3 = x[:, 0], x[:, 1], x[:, 2]
    y1, y2, y3, y4 = matlab_round(x[:, 3:7]).T
    f = ((y1 - 1)**2 + (y2 - 1)**2 + (y3 - 1)**2 - np.log(y4 + 1)
         + (x1 - 1)**_RC12_X1_EXPONENT + (x2 - 2)**2 + (x3 - 3)**2)
    g = np.column_stack([
        x1 + x2 + x3 + y1 + y2 + y3 - 5,
        y3**2 + x1**2 + x2**2 + x3**2 - 5.5,
        x1 + y1 - 1.2,
        x2 + y2 - 1.8,
        x3 + y3 - 2.5,
        x1 + y4 - 1.2,
        y2**2 + x2**2 - 1.64,
        y3**2 + x3**2 - 4.25,
        y2**2 + x3**2 - 4.64,
    ])
    return f, g, no_constraints(x.shape[0])


@register(13)
def _rc13(x):
    """Process design problem: continuous x1 to x3 and integers x4 (78 to 102) and x5
    (33 to 45), rounded inside the function."""
    x1, x2, x3 = x[:, 0], x[:, 1], x[:, 2]
    y1, y2 = matlab_round(x[:, 3]), matlab_round(x[:, 4])
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12 = _RC13_A
    limit1, limit2, limit3 = 92.0, 110.0, 25.0
    f = -5.357854 * x1**2 - 0.835689 * y1 * x3 - 37.29329 * y1 + 40792.141
    g = np.column_stack([
        a1 + a2 * y2 * x3 + a3 * y1 * x2 - a4 * y1 * y1 * x3 - limit1,
        a5 + a6 * y2 * x3 + a7 * y1 * x2 + a8 * x1**2 - limit2,
        a9 + a10 * y1 * x2 + a11 * y1 * x1 + a12 * x1 * x2 - limit3,
    ])
    return f, g, no_constraints(x.shape[0])


@register(14)
def _rc14(x):
    """Multi-product batch plant: numbers of parallel units N1 to N3 (x1 to x3, integers
    rounded inside the function), unit volumes V1 to V3 (x4 to x6), cycle times TL1, TL2
    (x7, x8) and batch sizes B1, B2 (x9, x10) of the two products; minimize the equipment
    cost."""
    units = matlab_round(x[:, 0:3])
    volumes = x[:, 3:6]
    cycle1, cycle2 = x[:, 6], x[:, 7]
    batch1, batch2 = x[:, 8], x[:, 9]
    unit_costs = units * volumes**_RC14_COST_EXPONENT
    f = _RC14_COST_COEF * _sum_of_columns(unit_costs)
    horizon = (_RC14_TARGETS[0] * cycle1 / batch1 + _RC14_TARGETS[1] * cycle2 / batch2
               - _RC14_HORIZON)
    sizes = (_RC14_SIZE_FACTORS[0] * batch1[:, None] + _RC14_SIZE_FACTORS[1] * batch2[:, None]
             - volumes)
    times1 = _RC14_TIMES[0] - units * cycle1[:, None]
    times2 = _RC14_TIMES[1] - units * cycle2[:, None]
    g = np.hstack([horizon[:, None], sizes, times1, times2])
    return f, g, no_constraints(x.shape[0])
