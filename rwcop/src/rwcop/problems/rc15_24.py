# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""RC15 to RC24: mechanical engineering design problems."""

import cmath
import math

import numpy as np

from ..core import load_data, matlab_round, no_constraints, register  # noqa: F401


@register(15)
def _rc15(x):
    """Weight minimization of a speed reducer: face width x1, tooth module x2, number of pinion
    teeth x3, shaft lengths x4 and x5 between bearings, shaft diameters x6 and x7."""
    x1, x2, x3, x4, x5, x6, x7 = (x[:, j] for j in range(7))
    f = (0.7854 * x1 * x2**2 * (3.3333 * x3**2 + 14.9334 * x3 - 43.0934)
         - 1.508 * x1 * (x6**2 + x7**2) + 7.477 * (x6**3 + x7**3)
         + 0.7854 * (x4 * x6**2 + x5 * x7**2))
    g = np.column_stack([
        -x1 * x2**2 * x3 + 27,
        -x1 * x2**2 * x3**2 + 397.5,
        -x2 * x6**4 * x3 * x4**-3.0 + 1.93,
        -x2 * x7**4 * x3 / x5**3 + 1.93,
        10 * x6**-3.0 * np.sqrt(16.91 * 10**6 + (745 * x4 / (x2 * x3))**2) - 1100,
        10 * x7**-3.0 * np.sqrt(157.5 * 10**6 + (745 * x5 / (x2 * x3))**2) - 850,
        x2 * x3 - 40,
        -x1 / x2 + 5,
        x1 / x2 - 12,
        1.5 * x6 - x4 + 1.9,
        1.1 * x7 - x5 + 1.9,
    ])
    return f, g, no_constraints(x.shape[0])


@register(16)
def _rc16(x):
    """Optimal design of an industrial refrigeration system: fourteen positive design
    variables x1 to x14 of the refrigeration model (not named in the suite definition)."""
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14 = (x[:, j] for j in range(14))
    f = (63098.88 * x2 * x4 * x12 + 5441.5 * x2**2 * x12 + 115055.5 * x2**1.664 * x6
         + 6172.27 * x2**2 * x6 + 63098.88 * x1 * x3 * x11 + 5441.5 * x1**2 * x11
         + 115055.5 * x1**1.664 * x5 + 6172.27 * x1**2 * x5 + 140.53 * x1 * x11
         + 281.29 * x3 * x11 + 70.26 * x1**2 + 281.29 * x1 * x3 + 281.29 * x3**2
         + 14437 * x8**1.8812 * x12**0.3424 * x10 * x14**-1.0 * x1**2 * x7 * x9**-1.0
         + 20470.2 * x7**2.893 * x11**0.316 * x1**2)
    g = np.column_stack([
        1.524 * x7**-1.0 - 1,
        1.524 * x8**-1.0 - 1,
        0.07789 * x1 - 2 * x7**-1.0 * x9 - 1,
        7.05305 * x9**-1.0 * x1**2 * x10 * x8**-1.0 * x2**-1.0 * x14**-1.0 - 1,
        0.0833 / x13 * x14 - 1,
        0.04771 * x10 * x8**1.8812 * x12**0.3424 - 1,
        0.0488 * x9 * x7**1.893 * x11**0.316 - 1,
        0.0099 * x1 / x3 - 1,
        0.0193 * x2 / x4 - 1,
        0.0298 * x1 / x5 - 1,
        (47.136 * x2**0.333 / x10 * x12 - 1.333 * x8 * x13**2.1195
         + 62.08 * x13**2.1195 * x8**0.2 / (x12 * x10) - 1),
        0.056 * x2 / x6 - 1,
        2 / x9 - 1,
        2 / x10 - 1,
        x12 / x11 - 1,
    ])
    return f, g, no_constraints(x.shape[0])


@register(17)
def _rc17(x):
    """Tension/compression spring design (case 1): wire diameter d, mean coil diameter D,
    number of active coils N; minimize the spring weight."""
    d, D, N = x[:, 0], x[:, 1], x[:, 2]
    f = d**2 * D * (N + 2)
    g = np.column_stack([
        1 - D**3 * N / (71785 * d**4),
        (4 * D**2 - d * D) / (12566 * (D * d**3 - d**4)) + 1 / (5108 * d**2) - 1,
        1 - 140.45 * d / (D**2 * N),
        (d + D) / 1.5 - 1,
    ])
    return f, g, no_constraints(x.shape[0])


_PLATE_STEP = 0.0625
"""Plate thickness increment of the pressure vessel (in)."""


@register(18)
def _rc18(x):
    """Pressure vessel design: shell and head thickness indices x1 and x2 (rounded to integers
    and multiplied by 0.0625 in inside the function), inner radius x3 and length x4 of the
    cylindrical section; minimize the cost of material, forming and welding."""
    shell = _PLATE_STEP * matlab_round(x[:, 0])
    head = _PLATE_STEP * matlab_round(x[:, 1])
    radius, length = x[:, 2], x[:, 3]
    min_volume = 1296000.0
    f = (0.6224 * shell * radius * length + 1.7781 * head * radius**2
         + 3.1661 * shell**2 * length + 19.84 * shell**2 * radius)
    g = np.column_stack([
        -shell + 0.0193 * radius,
        -head + 0.00954 * radius,
        -np.pi * radius**2 * length - 4 / 3 * np.pi * radius**3 + min_volume,
        length - 240,
    ])
    return f, g, no_constraints(x.shape[0])


@register(19)
def _rc19(x):
    """Welded beam design: weld thickness x1, weld length x2, bar height x3 and bar
    thickness x4; minimize the fabrication cost."""
    weld_h, weld_l, bar_t, bar_b = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    load, span = 6000.0, 14.0
    youngs, shear_mod = 30e6, 12e6
    max_shear, max_bending, max_deflection = 13600.0, 30000.0, 0.25
    r2 = np.sqrt(2.0)
    f = 1.10471 * weld_h**2 * weld_l + 0.04811 * bar_t * bar_b * (14 + weld_l)
    buckling = (4.013 * youngs * np.sqrt(bar_t**2 * bar_b**6 / 30) / span**2
                * (1 - bar_t / (2 * span) * np.sqrt(youngs / (4 * shear_mod))))
    bending = 6 * load * span / (bar_b * bar_t**2)
    deflection = 6 * load * span**3 / (youngs * bar_t**2 * bar_b)
    polar = 2 * (r2 * weld_h * weld_l * (weld_l**2 / 4 + (weld_h + bar_t)**2 / 4))
    radius = np.sqrt(weld_l**2 / 4 + (weld_h + bar_t)**2 / 4)
    moment = load * (span + weld_l / 2)
    torsion = moment * radius / polar
    primary = load / (r2 * weld_h * weld_l)
    shear = np.sqrt(primary**2 + 2 * primary * torsion * weld_l / (2 * radius) + torsion**2)
    g = np.column_stack([
        shear - max_shear,
        bending - max_bending,
        weld_h - bar_b,
        deflection - max_deflection,
        load - buckling,
    ])
    return f, g, no_constraints(x.shape[0])


@register(20)
def _rc20(x):
    """Three-bar truss design: cross-section areas A1 and A2; minimize the volume subject to
    stress limits (load P = 2, allowable stress 2, length 100)."""
    a1, a2 = x[:, 0], x[:, 1]
    load, stress, length = 2.0, 2.0, 100.0
    r2 = np.sqrt(2.0)
    f = (2 * r2 * a1 + a2) * length
    den = r2 * a1**2 + 2 * a1 * a2
    g = np.column_stack([
        (r2 * a1 + a2) / den * load - stress,
        a2 / den * load - stress,
        1 / (r2 * a2 + a1) * load - stress,
    ])
    return f, g, no_constraints(x.shape[0])


@register(21)
def _rc21(x):
    """Multiple disk clutch brake design: inner radius x1, outer radius x2, disk thickness x3,
    actuating force x4 and number of friction surfaces x5; minimize the mass."""
    r_in, r_out, thick, force, surfaces = (x[:, j] for j in range(5))
    resisting_torque, input_torque, inertia = 3.0, 40.0, 55.0
    speed, max_stop_time, safety, gap = 250.0, 15.0, 1.5, 0.5
    max_sliding_velocity, density, max_pressure = 10.0, 0.0000078, 1.0
    friction, max_length, min_radius_gap = 0.6, 30.0, 20.0
    friction_radius = 2 / 3 * (r_out**3 - r_in**3) / (r_out**2 * r_in**2)
    sliding_velocity = np.pi * friction_radius * speed / 30
    area = np.pi * (r_out**2 - r_in**2)
    pressure = force / area
    omega = np.pi * speed / 30
    friction_torque = (2 / 3 * friction * force * surfaces * (r_out**3 - r_in**3)
                       / (r_out**2 - r_in**2))
    stop_time = inertia * omega / (friction_torque + resisting_torque)
    f = np.pi * (r_out**2 - r_in**2) * thick * (surfaces + 1) * density
    g = np.column_stack([
        -r_out + r_in + min_radius_gap,
        (surfaces + 1) * (thick + gap) - max_length,
        pressure - max_pressure,
        pressure * sliding_velocity - max_pressure * max_sliding_velocity,
        sliding_velocity - max_sliding_velocity,
        stop_time - max_stop_time,
        safety * input_torque - friction_torque,
        -stop_time,
    ])
    return f, g, no_constraints(x.shape[0])


_PLANET_COUNTS = (3.0, 4.0, 5.0)
_GEAR_MODULES = (1.75, 2.0, 2.25, 2.5, 2.75, 3.0)
_GEAR_G8_FALLBACK = 1e6
"""Value of g8 when the mesh angle beta is not real (arccos argument outside [-1, 1])."""


def _lookup(table, index):
    """table[index - 1] for 1-based indices; NaN where the index lies outside the table."""
    values = np.asarray(table, dtype=float)
    inside = (index >= 1) & (index <= values.size)
    position = np.where(inside, index, 1).astype(np.intp) - 1
    return np.where(inside, values[position], np.nan)


@register(22)
def _rc22(x):
    """Planetary gear train design: numbers of teeth N1 to N6 (x1 to x6), index x7 of the
    number of planets p in (3, 4, 5), indices x8 and x9 of the gear modules m1 and m2 in
    (1.75, 2.0, ..., 3.0); all variables are rounded to integers; minimize the largest
    deviation of the gear ratios from their targets."""
    x = matlab_round(np.abs(x))
    n1, n2, n3, n4, n5, n6 = (x[:, j] for j in range(6))
    planets = _lookup(_PLANET_COUNTS, x[:, 6])
    m1 = _lookup(_GEAR_MODULES, x[:, 7])
    m2 = _lookup(_GEAR_MODULES, x[:, 8])
    target1, target2, target_reverse = 3.11, 1.84, -3.11
    max_diameter, clearance = 220.0, 0.5
    ratio1 = n6 / n4
    ratio2 = n6 * (n1 * n3 + n2 * n4) / (n1 * n3 * (n6 - n4))
    ratio_reverse = -(n2 * n6 / (n1 * n3))
    f = np.fmax(np.fmax(ratio1 - target1, ratio2 - target2), ratio_reverse - target_reverse)
    cos_beta = ((n6 - n3)**2 + (n4 + n5)**2 - (n3 + n5)**2) / (2 * (n6 - n3) * (n4 + n5))
    beta_real = np.isfinite(cos_beta) & (np.abs(cos_beta) <= 1.0)
    beta = np.arccos(np.where(beta_real, cos_beta, 0.0))
    g8 = ((n3 + n5 + 2 + clearance)**2
          - ((n6 - n3)**2 + (n4 + n5)**2
             - 2 * (n6 - n3) * (n4 + n5) * np.cos(2 * np.pi / planets - beta)))
    sin_p = np.sin(np.pi / planets)
    g = np.column_stack([
        m2 * (n6 + 2.5) - max_diameter,
        m1 * (n1 + n2) + m1 * (n2 + 2) - max_diameter,
        m2 * (n4 + n5) + m2 * (n5 + 2) - max_diameter,
        np.abs(m1 * (n1 + n2) - m2 * (n6 - n3)) - m1 - m2,
        -((n1 + n2) * sin_p - n2 - 2 - clearance),
        -((n6 - n3) * sin_p - n3 - 2 - clearance),
        -((n4 + n5) * sin_p - n5 - 2 - clearance),
        np.where(beta_real, g8, _GEAR_G8_FALLBACK),
        -(n6 - 2 * n3 - n4 - 4 - 2 * clearance),
        -(n6 - n4 - 2 * n5 - 4 - 2 * clearance),
    ])
    h = np.fmod(n6 - n4, planets)[:, None]
    return f, g, h


@register(23)
def _rc23(x):
    """Step-cone pulley: step diameters d1 to d4 (x1 to x4, mm) and pulley width w (x5, mm);
    minimize the weight subject to equal belt lengths, belt tension ratios of at least 2 and
    a transmitted power of at least 0.75 hp at each step."""
    d = x[:, :4] * 1e-3
    width = x[:, 4] * 1e-3
    input_speed = 350.0
    step_speeds = np.array([750.0, 450.0, 250.0, 150.0])
    density, centre_distance, friction = 7200.0, 3.0, 0.35
    belt_stress, belt_thickness = 1.75 * 1e6, 8 * 1e-3
    required_power = 0.75 * 745.6998
    ratio = step_speeds / input_speed
    terms = d**2 * (1 + ratio**2)
    f = (density * width * np.pi / 4
         * (terms[:, 0] + terms[:, 1] + terms[:, 2] + terms[:, 3]))
    belt = (np.pi * d / 2 * (1 + ratio) + (ratio - 1)**2 * d**2 / (4 * centre_distance)
            + 2 * centre_distance)
    wrap = np.pi - 2 * np.arcsin((ratio - 1) * d / (2 * centre_distance))
    tension_ratio = np.exp(friction * wrap)
    power = (belt_stress * belt_thickness * width[:, None] * (1 - np.exp(-friction * wrap))
             * np.pi * d * step_speeds / 60)
    g = np.column_stack([-tension_ratio + 2, -power + required_power])
    h = belt[:, :1] - belt[:, 1:]
    return f, g, h


_GRIP_ZMAX = 99.9999
"""Largest actuator displacement z of the robot gripper."""
_GRIP_LOAD = 100.0
_GRIP_YMIN, _GRIP_YMAX, _GRIP_YG = 50.0, 100.0, 150.0
_GRIP_COMPLEX_VALUE = 1e4
"""Value assigned to an objective or constraint whose value is complex (open linkage)."""

_FMINBND_TOLX = 1e-4
"""Default termination tolerance on z of MATLAB's fminbnd."""
_FMINBND_MAX_EVALUATIONS = 500
"""Default limit of fminbnd on function evaluations (and iterations)."""
_SQRT_EPS = math.sqrt(np.finfo(float).eps)
_GOLDEN = 0.5 * (3.0 - math.sqrt(5.0))
"""Golden-section fraction (3 - sqrt(5)) / 2."""


def _narrow(v):
    """A complex scalar with zero imaginary part is returned as a real number."""
    if type(v) is complex and v.imag == 0.0:
        return v.real
    return v


def _ieee_call(np_func, *args):
    """Evaluate np_func on NumPy scalars, which give infinities and NaN instead of exceptions."""
    vals = [np.complex128(a) if type(a) is complex else np.float64(a) for a in args]
    return _narrow(np_func(*vals).item())


def _div(u, v):
    """u / v; a zero divisor gives the IEEE result."""
    try:
        return u / v
    except ZeroDivisionError:
        return _ieee_call(np.divide, u, v)


def _sqrt(w):
    """Square root; the principal complex root for negative or complex arguments."""
    if type(w) is complex:
        if w.imag != 0.0:
            try:
                return cmath.sqrt(w)
            except (ValueError, OverflowError):
                return _ieee_call(np.sqrt, w)
        w = w.real
    if w >= 0.0:
        return math.sqrt(w)
    if w < 0.0:
        return complex(0.0, math.sqrt(-w))
    return w


def _acos(w):
    """Inverse cosine with MATLAB's values for real arguments outside [-1, 1]:
    i*acosh(w) above 1 and pi - i*acosh(-w) below -1."""
    if type(w) is complex:
        if w.imag != 0.0:
            try:
                return cmath.acos(w)
            except (ValueError, OverflowError):
                return _ieee_call(np.arccos, w)
        w = w.real
    if -1.0 <= w <= 1.0:
        return math.acos(w)
    if w > 1.0:
        return complex(0.0, math.acosh(w))
    if w < -1.0:
        return complex(math.pi, -math.acosh(-w))
    return w


def _atan(w):
    if type(w) is complex:
        if w.imag != 0.0:
            try:
                return cmath.atan(w)
            except (ValueError, OverflowError):
                return _ieee_call(np.arctan, w)
        w = w.real
    return math.atan(w)


def _sin(w):
    try:
        if type(w) is complex and w.imag != 0.0:
            return cmath.sin(w)
        return math.sin(w.real)
    except (ValueError, OverflowError):
        return _ieee_call(np.sin, w)


def _cos(w):
    try:
        if type(w) is complex and w.imag != 0.0:
            return cmath.cos(w)
        return math.cos(w.real)
    except (ValueError, OverflowError):
        return _ieee_call(np.cos, w)


def _sign_or_one(v):
    """sign(v) + (v == 0): v/|v| for complex v, +1 or -1 for real v, 1 for zero, NaN for NaN."""
    if type(v) is complex and v.imag != 0.0:
        return v / abs(v)
    v = v.real
    if v > 0.0:
        return 1.0
    if v < 0.0:
        return -1.0
    if v == 0.0:
        return 1.0
    return v


def _fminbnd_value(fun, lower, upper):
    """Value fval returned by MATLAB's fminbnd(fun, lower, upper) with default options
    (TolX 1e-4, at most 500 evaluations).

    Brent's bounded minimizer (Forsythe, Malcolm and Moler 1977): golden-section steps with
    parabolic interpolation through the three best points. The search keeps MATLAB's handling
    of complex function values: comparisons use real parts, magnitudes use the modulus, and the
    interpolation is done in complex arithmetic, so a trial point can leave the real axis.
    """
    # a, b: bracket; best, second, previous: points with the lowest values so far;
    # step, older_step: the last two steps
    a, b = lower, upper
    best = a + _GOLDEN * (b - a)
    second = previous = best
    f_best = f_second = f_previous = fun(best)
    evaluations = 1
    step = older_step = 0.0
    mid = 0.5 * (a + b)
    tol1 = _SQRT_EPS * abs(best) + _FMINBND_TOLX / 3.0
    tol2 = 2.0 * tol1
    while abs(best - mid) > (tol2 - 0.5 * (b - a)).real:
        golden = True
        if abs(older_step) > tol1:
            # minimizer of the parabola through the three points, as best + p / q
            r = (best - second) * (f_best - f_previous)
            q = (best - previous) * (f_best - f_second)
            p = (best - previous) * q - (best - second) * r
            q = 2.0 * (q - r)
            if q.real > 0.0:
                p = -p
            q = abs(q)
            r = older_step
            older_step = step
            # accept the parabolic step if it is shorter than half the step before last
            # and stays inside the bracket
            if (abs(p) < abs(0.5 * q * r) and p.real > (q * (a - best)).real
                    and p.real < (q * (b - best)).real):
                golden = False
                step = p / q
                trial = best + step
                if (trial - a).real < tol2 or (b - trial).real < tol2:
                    step = tol1 * _sign_or_one(mid - best)
        if golden:
            # golden-section step into the larger part of the bracket
            older_step = (a - best) if best.real >= mid.real else (b - best)
            step = _GOLDEN * older_step
        # the trial point lies at least tol1 away from the best point
        length = abs(step)
        if not length >= tol1:
            length = tol1
        trial = _narrow(best + _sign_or_one(step) * length)
        f_trial = fun(trial)
        evaluations += 1
        # shrink the bracket and update the three points
        if f_trial.real <= f_best.real:
            if trial.real >= best.real:
                a = best
            else:
                b = best
            previous, f_previous = second, f_second
            second, f_second = best, f_best
            best, f_best = trial, f_trial
        else:
            if trial.real < best.real:
                a = trial
            else:
                b = trial
            if f_trial.real <= f_second.real or second == best:
                previous, f_previous = second, f_second
                second, f_second = trial, f_trial
            elif f_trial.real <= f_previous.real or previous == best or previous == second:
                previous, f_previous = trial, f_trial
        mid = 0.5 * (a + b)
        tol1 = _SQRT_EPS * abs(best) + _FMINBND_TOLX / 3.0
        tol2 = 2.0 * tol1
        if evaluations >= _FMINBND_MAX_EVALUATIONS:
            break
    return f_best


def _gripper_force(z, a, b, c, e, l):
    """Gripping force P b sin(alpha + beta) / (2 c cos(alpha)) at actuator displacement z,
    in MATLAB arithmetic: complex where the linkage cannot be closed."""
    if type(z) is float:
        try:
            dz = l - z
            dz2 = dz * dz
            hyp = math.sqrt(dz2 + e * e)
            cos_alpha_part = (a * a + dz2 + e * e - b * b) / (2.0 * a * hyp)
            cos_beta_part = (b * b + dz2 + e * e - a * a) / (2.0 * b * hyp)
            if -1.0 <= cos_alpha_part <= 1.0 and -1.0 <= cos_beta_part <= 1.0:
                alpha_part = math.acos(cos_alpha_part)
                return (_GRIP_LOAD * b * math.sin(alpha_part + math.acos(cos_beta_part))
                        / (2.0 * c * math.cos(alpha_part + math.atan(e / dz))))
        except (ArithmeticError, ValueError):
            pass
    return _gripper_force_general(z, a, b, c, e, l)


def _gripper_force_general(z, a, b, c, e, l):
    """Gripping force for any real or complex z, including values that are complex."""
    dz = l - _narrow(z)
    dz2 = dz * dz
    hyp = _sqrt(dz2 + e * e)
    alpha_part = _acos(_div(a * a + dz2 + e * e - b * b, 2.0 * a * hyp))
    beta_part = _acos(_div(b * b + dz2 + e * e - a * a, 2.0 * b * hyp))
    num = _GRIP_LOAD * b * _sin(alpha_part + beta_part)
    den = 2.0 * c * _cos(alpha_part + _atan(_div(e, dz)))
    return _narrow(_div(num, den))


def _gripper_force_spread(a, b, c, e, l):
    """Largest minus smallest gripping force over z in [0, Zmax], each found by fminbnd;
    1e4 when the result is complex."""
    try:
        neg_max = _fminbnd_value(lambda z: -_gripper_force(z, a, b, c, e, l), 0.0, _GRIP_ZMAX)
        low = _fminbnd_value(lambda z: _gripper_force(z, a, b, c, e, l), 0.0, _GRIP_ZMAX)
    except (ArithmeticError, ValueError):
        return math.nan
    spread = _narrow(-neg_max - low)
    if type(spread) is complex:
        return _GRIP_COMPLEX_VALUE
    return spread


@register(24)
def _rc24(x):
    """Robot gripper: link lengths a, b, c (x1 to x3), offsets e and f (x4, x5), actuator
    position l (x6) and angle delta (x7); minimize the difference between the largest and
    smallest gripping force over the actuator displacement z in [0, Zmax], Zmax = 99.9999."""
    a, b, c, e, ff, l, delta = (x[:, j] for j in range(7))
    f = np.array([_gripper_force_spread(*(float(v) for v in row))
                  for row in x[:, [0, 1, 2, 3, 5]]], dtype=float)

    def finger_opening(dz):
        """2 (e + f + c sin(beta + delta)) at l - z = dz; 1e4 where beta is complex."""
        cos_beta = (b**2 + dz**2 + e**2 - a**2) / (2 * b * np.sqrt(dz**2 + e**2))
        complex_beta = np.abs(cos_beta) > 1.0
        beta = np.arccos(np.where(complex_beta, 0.0, cos_beta)) - np.arctan(e / dz)
        return 2 * (e + ff + c * np.sin(beta + delta)), complex_beta

    y_closed, complex_closed = finger_opening(l - _GRIP_ZMAX)
    y_open, complex_open = finger_opening(l)
    g = np.column_stack([
        np.where(complex_closed, _GRIP_COMPLEX_VALUE, y_closed - _GRIP_YMIN),
        np.where(complex_closed, _GRIP_COMPLEX_VALUE, -y_closed),
        np.where(complex_open, _GRIP_COMPLEX_VALUE, _GRIP_YMAX - y_open),
        np.where(complex_open, _GRIP_COMPLEX_VALUE, y_open - _GRIP_YG),
        l**2 + e**2 - (a + b)**2,
        b**2 - (a - e)**2 - (l - _GRIP_ZMAX)**2,
        _GRIP_ZMAX - l,
    ])
    return f, g, no_constraints(x.shape[0])
