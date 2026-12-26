# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""RC45 to RC50: synchronous optimal pulse-width modulation of multilevel inverters."""

import numpy as np

from ..core import load_data, matlab_round, no_constraints, register  # noqa: F401

_HARMONIC_ORDERS_INT = np.array([5, 7, 11, 13, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43, 47, 49,
                                 53, 55, 59, 61, 65, 67, 71, 73, 77, 79, 83, 85, 91, 95, 97])

HARMONIC_ORDERS = _HARMONIC_ORDERS_INT.astype(float)
"""Harmonic orders k of the distortion objective, as listed in the official code (no 89)."""

HARMONIC_FOURTH_POWERS = (_HARMONIC_ORDERS_INT**4).astype(float)
"""k**4 for each harmonic order, computed exactly in integer arithmetic."""

HARMONIC_NORM = np.sqrt(np.sum(1.0 / HARMONIC_FOURTH_POWERS))
"""Square root of the sum of k**-4 over the harmonic orders."""

MIN_ANGLE_GAP = 1e-6
"""Required increase from one switching angle to the next, in degrees."""

DEGREES_PER_PI = 180.0
"""Degrees in pi radians; the switching angles are given in degrees."""

SIGNS_3_LEVEL = (-1.0) ** np.arange(2, 27)
"""Step polarity s(i) = (-1)**(i + 1) of the 25 switching angles of the 3-level inverter."""

SIGNS_5_LEVEL = np.array([1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1,
                          1, -1, 1, 1, -1], dtype=float)
"""Step polarity of the 25 switching angles of the 5-level inverter."""

SIGNS_7_LEVEL = np.array([1, -1, 1, 1, 1, -1, -1, -1, 1, 1, -1, -1, 1, 1, 1, -1, -1, -1, 1, 1,
                          -1, -1, 1, 1, 1], dtype=float)
"""Step polarity of the 25 switching angles of the 7-level inverter."""

SIGNS_9_LEVEL = np.array([1, 1, 1, 1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1, -1, 1, -1, -1,
                          -1, 1, -1, -1, 1, 1, 1, 1, -1, 1], dtype=float)
"""Step polarity of the 30 switching angles of the 9-level inverter."""

SIGNS_11_LEVEL = np.array([1, -1, 1, 1, 1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1,
                           1, 1, -1, 1, 1, -1, -1, 1, -1, -1], dtype=float)
"""Step polarity of the 30 switching angles of the 11-level inverter."""

SIGNS_13_LEVEL = np.array([1, 1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 1, -1, 1, -1,
                           1, 1, 1, 1, -1, -1, -1, 1, -1, 1], dtype=float)
"""Step polarity of the 30 switching angles of the 13-level inverter."""


def _sopwm(x, signs, levels, modulation_index):
    """Objective and constraints shared by the six inverter problems.

    x holds the switching angles in degrees, one design per row; signs holds the polarity of
    the voltage step at each angle; an inverter with `levels` output levels has
    (levels - 1) / 2 positive voltage steps. The objective is the weighted harmonic
    distortion divided by the number of steps; the inequality constraints keep the angles
    increasing; the equality constraint sets the fundamental amplitude to steps * m.
    """
    steps = (levels - 1) // 2
    # The arrays below are kept in C order, so that every sum runs along the contiguous last
    # axis and a design's values do not depend on the batch it is evaluated in.
    angles = np.ascontiguousarray(x)
    n_designs, n_angles = angles.shape
    # k * alpha_i (degrees) for every design, harmonic order k and switching angle.
    phase = np.empty((n_designs, HARMONIC_ORDERS.size, n_angles))
    np.multiply(HARMONIC_ORDERS[:, None], angles[:, None, :], out=phase)
    # Amplitude sum_i s(i) cos(k alpha_i) of every harmonic order, shape (n, number of orders).
    amplitude = (np.cos(phase * np.pi / DEGREES_PER_PI) * signs).sum(axis=2)
    weighted_power = (amplitude**2 / HARMONIC_FOURTH_POWERS).sum(axis=1)
    f = (1.0 / steps) * np.sqrt(weighted_power) / HARMONIC_NORM
    g = angles[:, :-1] - angles[:, 1:] + MIN_ANGLE_GAP
    fundamental = (signs * np.cos(angles * np.pi / DEGREES_PER_PI)).sum(axis=1)
    h = (fundamental - steps * modulation_index)[:, None]
    return f, g, h


@register(45)
def _rc45(x):
    """SOPWM for a 3-level inverter: 25 switching angles alpha_1..alpha_25 in degrees;
    minimize the weighted harmonic distortion at modulation index m = 0.32."""
    return _sopwm(x, SIGNS_3_LEVEL, levels=3, modulation_index=0.32)


@register(46)
def _rc46(x):
    """SOPWM for a 5-level inverter: 25 switching angles alpha_1..alpha_25 in degrees;
    minimize the weighted harmonic distortion at modulation index m = 0.32."""
    return _sopwm(x, SIGNS_5_LEVEL, levels=5, modulation_index=0.32)


@register(47)
def _rc47(x):
    """SOPWM for a 7-level inverter: 25 switching angles alpha_1..alpha_25 in degrees;
    minimize the weighted harmonic distortion at modulation index m = 0.36."""
    return _sopwm(x, SIGNS_7_LEVEL, levels=7, modulation_index=0.36)


@register(48)
def _rc48(x):
    """SOPWM for a 9-level inverter: 30 switching angles alpha_1..alpha_30 in degrees;
    minimize the weighted harmonic distortion at modulation index m = 0.32."""
    return _sopwm(x, SIGNS_9_LEVEL, levels=9, modulation_index=0.32)


@register(49)
def _rc49(x):
    """SOPWM for an 11-level inverter: 30 switching angles alpha_1..alpha_30 in degrees;
    minimize the weighted harmonic distortion at modulation index m = 0.3333."""
    return _sopwm(x, SIGNS_11_LEVEL, levels=11, modulation_index=0.3333)


@register(50)
def _rc50(x):
    """SOPWM for a 13-level inverter: 30 switching angles alpha_1..alpha_30 in degrees;
    minimize the weighted harmonic distortion at modulation index m = 0.32."""
    return _sopwm(x, SIGNS_13_LEVEL, levels=13, modulation_index=0.32)
