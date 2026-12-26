# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Worked example: identifying a two-stage RC ladder from simulated measurements.

Circuit
    An ideal AC source Vin feeds R1 in series to node 1; C1 connects node 1 to ground; R2 connects
    node 1 to node 2; C2 connects node 2 to ground. With s = j 2 pi f and G = 1 / R, the node
    voltages solve

        [G1 + G2 + s C1    -G2      ] [V1]   [G1 Vin]
        [-G2               G2 + s C2] [V2] = [0     ]

    Three responses are observed at each frequency: V1 / Vin, V2 / Vin and the input admittance
    (Vin - V1) G1 / Vin. The two voltage ratios alone do not change when both resistances are
    multiplied and both capacitances divided by the same factor; the admittance fixes that scale.

Task
    Find R1, R2, C1 and C2 from the responses at 40 calibration frequencies. The design variables
    are log10 of the four values in ohm and farad, and the objective is the mean squared modulus
    of the residuals of the three responses, each divided by a fixed scale for its channel.

Data
    The measurements are simulated, not taken from a physical circuit. ``data/rc_ladder.json``
    holds 80 logarithmically spaced frequencies from 1 Hz to 1 MHz, the noise-free responses, the
    responses with one fixed realization of complex Gaussian noise, the channel scales (root mean
    square modulus of each noise-free response over the calibration frequencies) and the true
    component values. Frequencies with even index are used for calibration; those with odd index
    are held out to check the fitted circuit against the noise-free response. The file is written
    by tools/make_rc_data.py.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import numpy as np

from .function_problem import FunctionProblem

__all__ = ["ladder_response", "load_data", "make_problem", "objective"]

BOUNDS = ((3.0, 5.0), (3.0, 5.0), (-9.0, -7.0), (-9.0, -7.0))
"""Bounds of log10 R1, log10 R2 (ohm) and log10 C1, log10 C2 (farad): 1 to 100 kilohm and
1 to 100 nanofarad."""


def ladder_response(log_values, frequencies) -> np.ndarray:
    """Responses of the ladder for n parameter sets at m frequencies.

    log_values : (n, 4) array of log10 R1, log10 R2 (ohm), log10 C1, log10 C2 (farad).
    frequencies : (m,) array in hertz.
    Returns a complex (n, m, 3) array: V1 / Vin, V2 / Vin and the input admittance in siemens.
    """
    values = 10.0 ** np.atleast_2d(np.asarray(log_values, dtype=float))
    r1, r2, c1, c2 = (values[:, j][:, None] for j in range(4))
    s = 2j * np.pi * np.asarray(frequencies, dtype=float)[None, :]
    g1, g2 = 1.0 / r1, 1.0 / r2
    a11 = g1 + g2 + s * c1
    a22 = g2 + s * c2
    det = a11 * a22 - g2 * g2
    v1 = g1 * a22 / det
    v2 = g2 * g1 / det
    return np.stack([v1, v2, (1.0 - v1) * g1], axis=2)


@lru_cache(maxsize=None)
def load_data() -> dict:
    """The simulated measurements as arrays (see the module docstring)."""
    text = resources.files("clonalopt").joinpath("data", "rc_ladder.json").read_text(encoding="utf-8")
    raw = json.loads(text)
    data = dict(raw)
    data["frequencies"] = np.array(raw["frequencies"], dtype=float)
    data["calibration"] = np.array(raw["calibration"], dtype=int)
    data["held_out"] = np.array(raw["held_out"], dtype=int)
    data["clean"] = np.array(raw["clean_re"]) + 1j * np.array(raw["clean_im"])
    data["observed"] = np.array(raw["observed_re"]) + 1j * np.array(raw["observed_im"])
    data["scales"] = np.array(raw["scales"], dtype=float)
    data["truth_log10"] = np.array(raw["truth_log10"], dtype=float)
    return data


def objective(log_values, data=None) -> np.ndarray:
    """Mean squared modulus of the scaled residuals at the calibration frequencies, per design."""
    data = data or load_data()
    cal = data["calibration"]
    model = ladder_response(log_values, data["frequencies"][cal])
    residual = (model - data["observed"][cal][None, :, :]) / data["scales"][None, None, :]
    return np.mean(np.abs(residual) ** 2, axis=(1, 2))


def held_out_error(log_values, data=None) -> float:
    """Root mean square scaled error against the noise-free response at the held-out frequencies."""
    data = data or load_data()
    held = data["held_out"]
    model = ladder_response(log_values, data["frequencies"][held])[0]
    error = (model - data["clean"][held]) / data["scales"][None, :]
    return float(np.sqrt(np.mean(np.abs(error) ** 2)))


def make_problem() -> FunctionProblem:
    """The identification task as a problem for the optimizer."""
    data = load_data()
    truth = data["truth_log10"]

    def outputs(x):
        rows = []
        for j, (label, unit, factor) in enumerate((("R1", "kilohm", 1e-3), ("R2", "kilohm", 1e-3),
                                                   ("C1", "nanofarad", 1e9), ("C2", "nanofarad", 1e9))):
            rows.append((label, 10.0 ** x[j] * factor, unit, 10.0 ** truth[j] * factor))
        rows.append(("Error at the 40 held-out frequencies", 100.0 * held_out_error(x, data),
                     "percent of channel level", None))
        return rows

    true_text = ", ".join(f"{name} = {10.0 ** truth[j] * factor:.4g} {unit}" for j, (name, unit, factor) in
                          enumerate((("R1", "kilohm", 1e-3), ("R2", "kilohm", 1e-3),
                                     ("C1", "nF", 1e9), ("C2", "nF", 1e9))))
    return FunctionProblem(
        name="RC ladder identification (simulated measurements)",
        variables=[("log10 R1", *BOUNDS[0], "R1 in ohm"), ("log10 R2", *BOUNDS[1], "R2 in ohm"),
                   ("log10 C1", *BOUNDS[2], "C1 in farad"), ("log10 C2", *BOUNDS[3], "C2 in farad")],
        function=lambda batch: objective(batch, data),
        vectorized=True,
        outputs=outputs,
        reference=data["reference"]["least_squares_objective"],
        category="worked example",
        description="Recover the two resistors and two capacitors of a two-stage RC ladder from its "
                    "frequency response.",
        notes=("The measurements are simulated: three responses at 40 calibration frequencies between "
               "1 Hz and 1 MHz, with Gaussian noise of 1 percent of each channel's level.",
               f"True values: {true_text}.",
               "The reference value is the objective of a least-squares fit started at the true values."),
    )
