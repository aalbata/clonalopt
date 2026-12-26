# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""RC34 to RC39: distributed generation sizing and optimal power flow.

The six problems share one power-flow model in rectangular coordinates. The real and imaginary
parts of the bus voltages V, the specified bus injections S = P + jQ and the outputs of the
generators or distributed generators (DGs) are all decision variables. With I = Y V the bus
currents of the admittance matrix Y = G + jB, the equality constraints at every bus except the
fixed substation or slack nodes are, in this order, the real current mismatch
Re(I) - Re(conj(S / V)), the imaginary current mismatch Im(I) - Im(conj(S / V)), the active
power balance and the reactive power balance.
"""

import numpy as np

from ..core import load_data, no_constraints, register

# Candidates per block when the bus currents are formed from elementwise products.
ROW_BLOCK = 256

# Rotations by 240 and 120 degrees.
ROTATE_240 = np.exp(4j * np.pi / 3)
ROTATE_120 = np.exp(2j * np.pi / 3)

# Voltage of the slack bus (bus 1) of the 38-bus and 30-bus systems, in per unit.
SLACK_VOLTAGE = np.array([1.0 + 0.0j])

# RC34: unbalanced feeder with 30 single-phase nodes. Nodes 1 to 3, phases a, b and c of the
# substation, are held at 1 per unit with angles 0, 240 and 120 degrees; single-phase DGs sit at
# nodes 9, 16, 21, 24 and 30.
FEEDER = "PS1"
FEEDER_NODES = 30
FEEDER_SOURCE_VOLTAGE = np.array([1.0 + 0.0j, ROTATE_240, ROTATE_120])
FEEDER_DG_NODES = np.array([9, 16, 21, 24, 30]) - 1

# RC35 and RC36: 38-bus distribution system with DGs (and, in RC36, shunt capacitors) at
# buses 34 to 38.
RADIAL = "PS2"
RADIAL_BUSES = 38
RADIAL_DG_BUSES = np.array([34, 35, 36, 37, 38]) - 1
# Columns of the 38-bus load tables: nominal load, nominal voltage and voltage exponent of the
# load model nominal * (|V| / nominal voltage) ** exponent.
LOAD_NOMINAL, LOAD_VOLTAGE, LOAD_EXPONENT = 0, 4, 5
# RC36: weights of the active and the reactive power loss in the objective.
ACTIVE_LOSS_WEIGHT = 0.5
REACTIVE_LOSS_WEIGHT = 0.5

# RC37 to RC39: 30-bus transmission system with generators at bus 1 (slack) and at buses 2, 13,
# 22, 23 and 27.
GRID = "PS11"
GRID_BUSES = 30
GRID_GENERATOR_BUSES = np.array([2, 13, 22, 23, 27]) - 1
# RC38 and RC39: fuel cost a + b Pg + c Pg^2 of the generators at buses 1, 2, 13, 22, 23, 27.
COST_A = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
COST_B = np.array([2.0, 1.75, 1.0, 3.25, 3.0, 3.0])
COST_C = np.array([0.02, 0.0175, 0.0625, 0.00834, 0.025, 0.0025])
# RC39: weight of the active power loss added to the fuel cost.
COST_LOSS_WEIGHT = 0.75


def _blocks(x, widths):
    """Consecutive column blocks of x with the given widths."""
    edges = np.cumsum([0, *widths])
    return [x[:, start:stop] for start, stop in zip(edges[:-1], edges[1:])]


def _bus_values(n, buses, columns, values):
    """An (n, buses) array that is zero except in the given columns, which hold values."""
    out = np.zeros((n, buses))
    out[:, columns] = values
    return out


def _voltages(fixed, real_part, imag_part):
    """Complex bus voltages: the fixed source or slack values, then the variable buses."""
    n, free = real_part.shape
    v = np.empty((n, len(fixed) + free), dtype=complex)
    v[:, :len(fixed)] = fixed
    v.real[:, len(fixed):] = real_part
    v.imag[:, len(fixed):] = imag_part
    return v


def _bus_currents(system, v):
    """Bus currents I = Y V of each candidate, with Y = G + jB of one network.

    Every current is summed over the buses with the same fixed-order reduction for every
    candidate, so a candidate gets identical values alone and in a batch.
    """
    g = load_data(f"Function{system}_G.txt")
    b = load_data(f"Function{system}_B.txt")
    current = np.empty(v.shape, dtype=complex)
    for start in range(0, v.shape[0], ROW_BLOCK):
        rows = slice(start, start + ROW_BLOCK)
        vr = v.real[rows, None, :]
        vm = v.imag[rows, None, :]
        current.real[rows] = (g * vr - b * vm).sum(axis=2)
        current.imag[rows] = (b * vr + g * vm).sum(axis=2)
    return current


def _power_flow(system, v, p_inj, q_inj):
    """Bus currents I = Y V and the real and imaginary current mismatches I - conj(S / V).

    A bus voltage of exactly zero makes S / V a division by zero. There the quotient follows the
    official MATLAB code element by element. With c = Re(V) + 0 * Im(V), the signed zero that
    MATLAB forms for Re(x + 1j * y), the real part is 0 when P = 0 and Q != 0 and P / c
    otherwise (NaN when P = Q = 0), and the imaginary part is 0 when Q = 0 and Q / c otherwise.
    """
    current = _bus_currents(system, v)
    quotient = (p_inj + 1j * q_inj) / v
    zero = v == 0
    if zero.any():
        c = v.real + 0.0 * v.imag
        zero_re = np.where((p_inj == 0) & (q_inj != 0), 0.0, p_inj / c)
        zero_im = np.where(q_inj == 0, 0.0, q_inj / c)
        quotient.real[zero] = zero_re[zero]
        quotient.imag[zero] = zero_im[zero]
    specified = np.conj(quotient)
    return current, current.real - specified.real, current.imag - specified.imag


def _voltage_dependent_load(table, v):
    """Load of the 38-bus system at the bus voltage magnitudes |V| (one column per bus)."""
    ratio = np.abs(v) / table[:, LOAD_VOLTAGE]
    return table[:, LOAD_NOMINAL] * ratio ** table[:, LOAD_EXPONENT]


def _slack_power(v, current):
    """Complex power V1 conj(I1) injected at bus 1."""
    return v[:, 0] * np.conj(current[:, 0])


@register(34)
def _rc34(x):
    """Optimal sizing of single-phase DGs with reactive power support for phase balancing at
    the substation of a 30-node unbalanced feeder. Variables (all in [-1, 1]): x1-x27 real and
    x28-x54 imaginary parts of the voltages at nodes 4 to 30; x55-x81 active and x82-x108
    reactive injections at nodes 4 to 30; x109-x113 active and x114-x118 reactive DG outputs at
    nodes 9, 16, 21, 24, 30. Minimize |Ia + Ib + Ic| + |Ia + a^2 Ib + a Ic| of the substation
    phase currents (a = exp(j 2 pi / 3)); 108 equality constraints."""
    n = x.shape[0]
    free = FEEDER_NODES - len(FEEDER_SOURCE_VOLTAGE)
    dg = len(FEEDER_DG_NODES)
    vr, vm, p, q, p_dg, q_dg = _blocks(x, [free, free, free, free, dg, dg])
    variable = slice(len(FEEDER_SOURCE_VOLTAGE), None)
    v = _voltages(FEEDER_SOURCE_VOLTAGE, vr, vm)
    p_inj = _bus_values(n, FEEDER_NODES, variable, p)
    q_inj = _bus_values(n, FEEDER_NODES, variable, q)
    current, d_re, d_im = _power_flow(FEEDER, v, p_inj, q_inj)
    # The feeder load tables hold the loads with a negative sign.
    d_p = (p_inj - _bus_values(n, FEEDER_NODES, FEEDER_DG_NODES, p_dg)
           - load_data("FunctionPS1_P.txt")[:, 0])
    d_q = (q_inj - _bus_values(n, FEEDER_NODES, FEEDER_DG_NODES, q_dg)
           - load_data("FunctionPS1_Q.txt")[:, 0])
    ia, ib, ic = current[:, 0], current[:, 1], current[:, 2]
    # Three times the zero-sequence and the negative-sequence current magnitudes.
    f = np.abs(ia + ib + ic) + np.abs(ia + ROTATE_240 * ib + ROTATE_120 * ic)
    h = np.hstack([d_re[:, variable], d_im[:, variable], d_p[:, variable], d_q[:, variable]])
    return f, no_constraints(n), h


def _radial_system(x, with_capacitors):
    """Power flow of the 38-bus system shared by RC35 and RC36."""
    n = x.shape[0]
    free = RADIAL_BUSES - 1
    dg = len(RADIAL_DG_BUSES)
    widths = [free, free, free, free, dg] + ([dg] if with_capacitors else [])
    vr, vm, p, q, p_dg, *q_sc = _blocks(x, widths)
    variable = slice(1, None)
    v = _voltages(SLACK_VOLTAGE, vr, vm)
    p_inj = _bus_values(n, RADIAL_BUSES, variable, p)
    q_inj = _bus_values(n, RADIAL_BUSES, variable, q)
    current, d_re, d_im = _power_flow(RADIAL, v, p_inj, q_inj)
    p_dg = _bus_values(n, RADIAL_BUSES, RADIAL_DG_BUSES, p_dg)
    q_sc = _bus_values(n, RADIAL_BUSES, RADIAL_DG_BUSES, q_sc[0]) if with_capacitors else 0.0
    d_p = p_inj - p_dg + _voltage_dependent_load(load_data("FunctionPS2_P.txt"), v)
    d_q = q_inj - q_sc + _voltage_dependent_load(load_data("FunctionPS2_Q.txt"), v)
    h = np.hstack([d_re[:, variable], d_im[:, variable], d_p[:, variable], d_q[:, variable]])
    return v, current, p_inj, q_inj, h


@register(35)
def _rc35(x):
    """Optimal sizing of DGs for active power loss minimization in a 38-bus distribution
    system. Variables (all in [-1, 1]): x1-x37 real and x38-x74 imaginary parts of the voltages
    at buses 2 to 38; x75-x111 active and x112-x148 reactive injections at buses 2 to 38;
    x149-x153 DG active outputs at buses 34 to 38. Minimize the total active injection (the
    active power loss); 148 equality constraints with voltage-dependent loads."""
    v, current, p_inj, _, h = _radial_system(x, with_capacitors=False)
    f = _slack_power(v, current).real + p_inj[:, 1:].sum(axis=1)
    return f, no_constraints(x.shape[0]), h


@register(36)
def _rc36(x):
    """Optimal sizing of DGs and shunt capacitors for power loss minimization in a 38-bus
    distribution system. Variables (all in [-1, 1]): x1-x153 as in RC35, x154-x158 capacitor
    reactive outputs at buses 34 to 38. Minimize half the total active injection plus half the
    total reactive injection; 148 equality constraints with voltage-dependent loads."""
    v, current, p_inj, q_inj, h = _radial_system(x, with_capacitors=True)
    slack = _slack_power(v, current)
    f = (ACTIVE_LOSS_WEIGHT * (slack.real + p_inj[:, 1:].sum(axis=1))
         + REACTIVE_LOSS_WEIGHT * (slack.imag + q_inj[:, 1:].sum(axis=1)))
    return f, no_constraints(x.shape[0]), h


def _grid_system(x):
    """Power flow of the 30-bus system shared by RC37 to RC39."""
    n = x.shape[0]
    free = GRID_BUSES - 1
    gen = len(GRID_GENERATOR_BUSES)
    vr, vm, p, q, p_g, q_g = _blocks(x, [free, free, free, free, gen, gen])
    variable = slice(1, None)
    v = _voltages(SLACK_VOLTAGE, vr, vm)
    p_inj = _bus_values(n, GRID_BUSES, variable, p)
    q_inj = _bus_values(n, GRID_BUSES, variable, q)
    current, d_re, d_im = _power_flow(GRID, v, p_inj, q_inj)
    p_gen = _bus_values(n, GRID_BUSES, GRID_GENERATOR_BUSES, p_g)
    q_gen = _bus_values(n, GRID_BUSES, GRID_GENERATOR_BUSES, q_g)
    p_load = load_data("FunctionPS11_P.txt")[:, 0]
    d_p = p_inj - p_gen + p_load
    d_q = q_inj - q_gen + load_data("FunctionPS11_Q.txt")[:, 0]
    h = np.hstack([d_re[:, variable], d_im[:, variable], d_p[:, variable], d_q[:, variable]])
    # The slack generator supplies the active power injected at bus 1.
    p_gen[:, 0] = _slack_power(v, current).real
    return p_inj, p_gen, p_load, h


def _fuel_cost(p_gen):
    """Total fuel cost of the six generators."""
    pg = p_gen[:, np.r_[0, GRID_GENERATOR_BUSES]]
    return (COST_A + COST_B * pg + COST_C * pg**2).sum(axis=1)


@register(37)
def _rc37(x):
    """Optimal power flow of a 30-bus system, minimizing the active power loss. Variables:
    x1-x29 real and x30-x58 imaginary parts of the voltages at buses 2 to 30, x59-x87 active and
    x88-x116 reactive injections at buses 2 to 30 (all in [-1, 1]); x117-x121 active and
    x122-x126 reactive generator outputs at buses 2, 13, 22, 23, 27 (in [0, 1]). The loss is
    the total active injection; 116 equality constraints."""
    p_inj, p_gen, _, h = _grid_system(x)
    f = p_gen[:, 0] + p_inj[:, 1:].sum(axis=1)
    return f, no_constraints(x.shape[0]), h


@register(38)
def _rc38(x):
    """Optimal power flow of a 30-bus system, minimizing the fuel cost of the six generators,
    with the slack output taken from the power flow. Variables as in RC37: x1-x58 bus voltages
    and x59-x116 bus injections (in [-1, 1]), x117-x126 generator outputs (in [0, 1]); 116
    equality constraints."""
    _, p_gen, _, h = _grid_system(x)
    return _fuel_cost(p_gen), no_constraints(x.shape[0]), h


@register(39)
def _rc39(x):
    """Optimal power flow of a 30-bus system, minimizing the fuel cost plus 0.75 times the
    active power loss (total generation minus total load). Variables as in RC37: x1-x58 bus
    voltages and x59-x116 bus injections (in [-1, 1]), x117-x126 generator outputs (in [0, 1]);
    116 equality constraints."""
    _, p_gen, p_load, h = _grid_system(x)
    f = _fuel_cost(p_gen) + COST_LOSS_WEIGHT * (p_gen - p_load).sum(axis=1)
    return f, no_constraints(x.shape[0]), h
