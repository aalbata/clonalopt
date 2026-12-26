# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""RC40 to RC44: microgrid power flow, droop control settings and wind farm layout."""

from functools import lru_cache

import numpy as np

from ..core import load_data, matlab_round, no_constraints, register

# 38-bus microgrid of RC40 to RC43

N_BUS = 38
N_FREE_BUS = N_BUS - 1                 # buses 2 to 38 carry voltage variables
DG_BUSES = np.arange(33, 38)           # buses 34 to 38 (zero-based 33 to 37) host the generators
NOMINAL_FREQUENCY = 1.0                # per unit
NOMINAL_VOLTAGE = 1.0                  # per unit
SLACK_OFFSET = 1e-5                    # added to the bus-1 voltage variable in the islanded cases
# Islanded power flow (RC40): fixed active (Cp) and reactive (Cq) droop gains of the generators
# at buses 34 to 38, defined as reciprocals of the tabulated coefficients.
RC40_ACTIVE_DROOP = 1.0 / np.array([5.102e-03, 1.502e-03, 4.506e-03, 2.253e-03, 2.253e-03])
RC40_REACTIVE_DROOP = 1.0 / np.array([0.05, 0.03, 0.05, 0.01, 0.1])
# Grid-connected power flow (RC41): generator outputs (per unit) and the fixed bus-1 voltage.
RC41_DG_ACTIVE = 0.2
RC41_DG_REACTIVE = 0.18
RC41_SLACK_VOLTAGE = 1.0
# Columns of the load tables FunctionPS2_P and FunctionPS2_Q (zero-based).
LOAD_NOMINAL, LOAD_VOLTAGE, LOAD_EXPONENT = 0, 4, 5


def _complex(re, im):
    """Complex array with the given real and imaginary parts, assigned directly so that an
    infinite part never produces a NaN in the other part."""
    out = np.empty(np.broadcast(re, im).shape, dtype=complex)
    out.real = re
    out.imag = im
    return out


def _quotient(nr, ni, dr, di):
    """Real and imaginary parts of (nr + j ni) / (dr + j di) under MATLAB's rules.

    Where the imaginary part of the denominator is zero, MATLAB divides each part of the
    numerator by the real denominator and keeps an exactly zero numerator part at zero. At a
    zero denominator this gives NaN + 0j for a zero numerator, 0 +/- Inf j for a purely
    imaginary numerator and +/-Inf for every nonzero part otherwise.
    """
    general = _complex(nr, ni) / _complex(dr, di)
    real_den = di == 0
    re = np.where(real_den, np.where((nr == 0) & (ni != 0), 0.0, nr / dr), general.real)
    im = np.where(real_den, np.where(ni == 0, 0.0, ni / dr), general.imag)
    return re, im


def _load_power(table, vmag):
    """Voltage-dependent load P0 (|V| / V0)^alpha of each bus (columns 1, 5 and 6 of a table)."""
    return table[:, LOAD_NOMINAL] * (vmag / table[:, LOAD_VOLTAGE]) ** table[:, LOAD_EXPONENT]


def _bus_voltages(x, slack):
    """Real and imaginary bus voltages (n, 38): bus 1 is real and equal to ``slack``; buses 2 to
    38 take their real parts from x1-x37 and their imaginary parts from x38-x74."""
    n = x.shape[0]
    vr = np.empty((n, N_BUS))
    vm = np.zeros((n, N_BUS))
    vr[:, 0] = slack
    vr[:, 1:] = x[:, :N_FREE_BUS]
    vm[:, 1:] = x[:, N_FREE_BUS:2 * N_FREE_BUS]
    return vr, vm


def _islanded_admittance(frequency):
    """Bus admittance matrices (n, 38, 38) of the line data FunctionPS14_linedata with every
    line reactance multiplied by the per-unit frequency of its row.

    Each line k from bus f to bus t has series admittance y = 1 / (r + j x w), half line
    charging j b and tap ratio a: the off-diagonal entries (f, t) and (t, f) receive -y / a,
    the diagonal entry of f receives y / a^2 + j b and that of t receives y + j b.
    """
    lines = load_data("FunctionPS14_linedata.txt")
    frm = lines[:, 0].astype(int) - 1
    to = lines[:, 1].astype(int) - 1
    resistance, reactance, half_charging, tap = lines[:, 2], lines[:, 3], lines[:, 4], lines[:, 5]
    n = frequency.shape[0]
    series = 1.0 / _complex(np.broadcast_to(resistance, (n, lines.shape[0])),
                            reactance * frequency[:, None])
    shunt = _complex(np.zeros_like(half_charging), half_charging)
    y = np.zeros((n, N_BUS, N_BUS), dtype=complex)
    for k in range(lines.shape[0]):
        y[:, frm[k], to[k]] -= series[:, k] / tap[k]
        y[:, to[k], frm[k]] = y[:, frm[k], to[k]]
    # Diagonal sums accumulate in line order, separately for every bus.
    for k in range(lines.shape[0]):
        y[:, frm[k], frm[k]] = y[:, frm[k], frm[k]] + series[:, k] / tap[k] ** 2 + shunt[k]
        y[:, to[k], to[k]] = y[:, to[k], to[k]] + series[:, k] + shunt[k]
    return y


@lru_cache(maxsize=None)
def _grid_admittance():
    """Tabulated bus admittance matrix G + jB of the grid-connected case (FunctionPS2_G, _B)."""
    y = _complex(load_data("FunctionPS2_G.txt"), load_data("FunctionPS2_B.txt"))
    y.flags.writeable = False
    return y


def _power_flow(admittance_subscripts, admittance, vr, vm, p, q):
    """Current and power mismatches of a power-flow candidate.

    Returns (di_re, di_im, dp, dq), each (n, 38): the network current injection I = Y V minus
    the specified current conj((p + jq) / V), and the specified power p + jq minus the power
    V conj(I) drawn by the network.
    """
    current = np.einsum(admittance_subscripts, admittance, _complex(vr, vm))
    ir, im = current.real, current.imag
    sr, si = _quotient(p, q, vr, vm)
    di_re = ir - sr
    di_im = im + si                     # imaginary part of conj(S / V) is -si
    dp = p - (vr * ir + vm * im)
    dq = q - (vm * ir - vr * im)
    return di_re, di_im, dp, dq


def _islanded_case(x, active_droop, reactive_droop):
    """Droop-controlled islanded microgrid shared by RC40, RC42 and RC43.

    x75 is the per-unit frequency w and x76 + 1e-5 the bus-1 voltage. The generators at buses
    34 to 38 inject Cp (1 - w) and Cq (1 - |V|), and every bus draws a voltage-dependent load.
    Returns the injected powers p and q (n, 38), the equality constraints h (n, 76: current
    mismatch real parts of buses 1-38, then imaginary parts) and the power mismatches dp, dq.
    """
    n = x.shape[0]
    frequency = x[:, 74]
    vr, vm = _bus_voltages(x, x[:, 75] + SLACK_OFFSET)
    vmag = np.hypot(vr, vm)
    cp = np.zeros((n, N_BUS))
    cq = np.zeros((n, N_BUS))
    cp[:, DG_BUSES] = active_droop
    cq[:, DG_BUSES] = reactive_droop
    p = (cp * (NOMINAL_FREQUENCY - frequency[:, None])
         - _load_power(load_data("FunctionPS2_P.txt"), vmag))
    q = (cq * (NOMINAL_VOLTAGE - np.sqrt(vr**2 + vm**2))
         - _load_power(load_data("FunctionPS2_Q.txt"), vmag))
    di_re, di_im, dp, dq = _power_flow("nij,nj->ni", _islanded_admittance(frequency), vr, vm, p, q)
    return p, q, np.hstack([di_re, di_im]), dp, dq


@register(40)
def _rc40(x):
    """Microgrid power flow, islanded case: real (x1-x37) and imaginary (x38-x74) voltage parts
    of buses 2-38, frequency x75 and bus-1 voltage x76 (per unit); minimize the squared active
    and reactive power mismatch of all 38 buses subject to the 76 current-balance equations."""
    _, _, h, dp, dq = _islanded_case(x, RC40_ACTIVE_DROOP, RC40_REACTIVE_DROOP)
    f = np.sum(dp**2, axis=1) + np.sum(dq**2, axis=1)
    return f, no_constraints(x.shape[0]), h


@register(41)
def _rc41(x):
    """Microgrid power flow, grid-connected case: real (x1-x37) and imaginary (x38-x74) voltage
    parts of buses 2-38 (per unit, bus 1 fixed at 1); minimize the squared power mismatch of
    buses 2-38 subject to their 74 current-balance equations."""
    n = x.shape[0]
    vr, vm = _bus_voltages(x, RC41_SLACK_VOLTAGE)
    vmag = np.hypot(vr, vm)
    generation_p = np.zeros(N_BUS)
    generation_q = np.zeros(N_BUS)
    generation_p[DG_BUSES] = RC41_DG_ACTIVE
    generation_q[DG_BUSES] = RC41_DG_REACTIVE
    p = generation_p - _load_power(load_data("FunctionPS2_P.txt"), vmag)
    q = generation_q - _load_power(load_data("FunctionPS2_Q.txt"), vmag)
    di_re, di_im, dp, dq = _power_flow("ij,nj->ni", _grid_admittance(), vr, vm, p, q)
    f = np.sum(dp[:, 1:] ** 2, axis=1) + np.sum(dq[:, 1:] ** 2, axis=1)
    h = np.hstack([di_re[:, 1:], di_im[:, 1:]])
    return f, no_constraints(n), h


@register(42)
def _rc42(x):
    """Droop settings minimizing active power loss in an islanded microgrid: voltage parts
    x1-x74, frequency x75 and bus-1 voltage x76 as in RC40, active droop gains x77-x81 and
    reactive droop gains x82-x86 of the generators at buses 34-38; minimize the total injected
    active power subject to the 76 current-balance equations."""
    p, _, h, _, _ = _islanded_case(x, x[:, 76:81], x[:, 81:86])
    return np.sum(p, axis=1), no_constraints(x.shape[0]), h


@register(43)
def _rc43(x):
    """Droop settings minimizing reactive power loss in an islanded microgrid: variables as in
    RC42; minimize half the sum of the total injected reactive and active power subject to the
    76 current-balance equations."""
    p, q, h, _, _ = _islanded_case(x, x[:, 76:81], x[:, 81:86])
    return 0.5 * (np.sum(q, axis=1) + np.sum(p, axis=1)), no_constraints(x.shape[0]), h


# Wind farm layout (RC44)

N_TURBINES = 15
ROTOR_RADIUS = 40.0
MIN_SPACING = 5 * ROTOR_RADIUS         # minimum distance between turbines
THRUST_COEFFICIENT = 0.8
AXIAL_INDUCTION = 1.0 - np.sqrt(1.0 - THRUST_COEFFICIENT)   # velocity deficit behind a rotor
WAKE_DECAY = 0.01                      # wake expansion per unit downstream distance
SECTOR_WIDTH = 15.0                    # degrees
N_SECTORS = 24                         # 360 / 15 wind-direction sectors
WEIBULL_SHAPE = 2.0
WEIBULL_SCALE = np.array([7, 5, 5, 5, 5, 4, 5, 6, 7, 7, 8, 9.5, 10, 8.5, 8.5, 6.5, 4.6, 2.6, 8,
                          5, 6.4, 5.2, 4.5, 3.9])                       # one per sector
SECTOR_FREQUENCY = np.array([0.0003, 0.0072, 0.0237, 0.0242, 0.0222, 0.0301, 0.0397, 0.0268,
                             0.0626, 0.0801, 0.1025, 0.1445, 0.1909, 0.1162, 0.0793, 0.0082,
                             0.0041, 0.0008, 0.0010, 0.0005, 0.0013, 0.0031, 0.0085, 0.0222])
CUT_IN_SPEED = 3.5
RATED_SPEED = 14.0
CUT_OUT_SPEED = 25.0
SPEED_STEP = 0.3                       # width of the partial-load wind speed bins
N_SPEED_BINS = int(np.floor((RATED_SPEED - CUT_IN_SPEED) / SPEED_STEP))   # 35 bins
RATED_POWER = 1500.0
# Partial-load power curve P(v) = RATED_POWER e^(v - 7.5) / (5 + e^(v - 7.5)).
POWER_CURVE_SHIFT = 7.5
POWER_CURVE_OFFSET = 5.0
# Spacing constraints of the official code: pairs i < j of turbines 1 to 14 (zero-based 0-13).
SPACING_PAIRS = np.array([(i, j) for i in range(N_TURBINES) for j in range(i + 1, N_TURBINES - 1)])


def _cos_sin_degrees(degrees):
    """Cosine and sine of angles in degrees after reduction to [-45, 45] degrees, so that
    multiples of 90 degrees give exact values."""
    quarter = matlab_round(degrees / 90.0)
    rest = np.pi / 180 * (degrees - quarter * 90.0)
    c, s = np.cos(rest), np.sin(rest)
    k = np.mod(quarter, 4)
    cos_d = np.select([k == 0, k == 1, k == 2], [c, -s, -c], s)
    sin_d = np.select([k == 0, k == 1, k == 2], [s, c, -s], -c)
    return cos_d, sin_d


SECTOR_COS, SECTOR_SIN = _cos_sin_degrees((np.arange(1, N_SECTORS + 1) - 0.5) * SECTOR_WIDTH)
SPEED_EDGES = CUT_IN_SPEED + np.arange(N_SPEED_BINS + 1) * SPEED_STEP
_BIN_EXP = np.exp((SPEED_EDGES[:-1] + SPEED_EDGES[1:]) / 2 - POWER_CURVE_SHIFT)
BIN_POWER = RATED_POWER * _BIN_EXP / (POWER_CURVE_OFFSET + _BIN_EXP)    # at the bin midpoints


def _expected_power(scale):
    """Expected output of turbines for an array of Weibull scales (shape WEIBULL_SHAPE): binned
    partial-load output between cut-in and rated speed plus rated output between rated and
    cut-out speed."""
    survival = np.exp(-(SPEED_EDGES / scale[..., None]) ** WEIBULL_SHAPE)
    partial = np.sum(BIN_POWER * (survival[..., :-1] - survival[..., 1:]), axis=-1)
    full = RATED_POWER * (np.exp(-(RATED_SPEED / scale) ** WEIBULL_SHAPE)
                          - np.exp(-(CUT_OUT_SPEED / scale) ** WEIBULL_SHAPE))
    return partial + full


@register(44)
def _rc44(x):
    """Wind farm layout: positions (x1, x2), (x3, x4), ..., (x29, x30) of 15 turbines; minimize
    the negative expected farm output over 24 wind-direction sectors under the Jensen wake
    model, subject to a minimum distance of 200 between each pair of turbines 1 to 14."""
    n = x.shape[0]
    px, py = x[:, 0::2], x[:, 1::2]
    # Displacement from upstream turbine j to downstream turbine i, indexed [row, i, j].
    tx = px[:, :, None] - px[:, None, :]
    ty = py[:, :, None] - py[:, None, :]
    distance2 = tx**2 + ty**2
    distinct = ~np.eye(N_TURBINES, dtype=bool)
    total = np.zeros(n)
    for sector in range(N_SECTORS):
        along = SECTOR_COS[sector] * tx + SECTOR_SIN[sector] * ty
        # Real part of the lateral distance (zero where rounding makes its square negative).
        lateral = np.sqrt(np.maximum(distance2 - along**2, 0.0))
        wake_radius = along * WAKE_DECAY + ROTOR_RADIUS
        waked = distinct & (wake_radius > lateral - ROTOR_RADIUS) & (along > 0)
        single = AXIAL_INDUCTION / (1 + WAKE_DECAY * along / ROTOR_RADIUS) ** 2
        deficit = np.where(waked, single, 0.0)
        speed_loss = np.sqrt(np.sum(deficit**2, axis=2))
        scale = WEIBULL_SCALE[sector] * (1 - speed_loss)
        total = total + SECTOR_FREQUENCY[sector] * np.sum(_expected_power(scale), axis=1)
    i, j = SPACING_PAIRS[:, 0], SPACING_PAIRS[:, 1]
    g = MIN_SPACING - np.sqrt((px[:, i] - px[:, j]) ** 2 + (py[:, i] - py[:, j]) ** 2)
    return -total, g, no_constraints(n)
