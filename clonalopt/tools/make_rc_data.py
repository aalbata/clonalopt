# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Generate the simulated measurements of the RC ladder example (src/clonalopt/data/rc_ladder.json).

True component values are drawn log-uniformly within the bounds of the example, the responses are
computed at 80 logarithmically spaced frequencies from 1 Hz to 1 MHz, and independent zero-mean
Gaussian noise is added to the real and imaginary parts, each with standard deviation
0.01 / sqrt(2) times the channel scale (the root mean square modulus of the noise-free response of
the channel over the calibration frequencies). The reference objective is that of a nonlinear
least-squares fit started at the true values. Requires SciPy; the example itself does not. The last digit
of some numbers depends on the versions of NumPy and SciPy and on the processor, so a new file can differ
there from the stored one, which every result of the example uses.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clonalopt.rc_ladder import BOUNDS, ladder_response  # noqa: E402

SEED = 20261129
NOISE_FRACTION = 0.01
OUT = ROOT / "src" / "clonalopt" / "data" / "rc_ladder.json"


def main():
    rng = np.random.default_rng(SEED)
    lower = np.array([b[0] for b in BOUNDS])
    upper = np.array([b[1] for b in BOUNDS])
    truth = lower + (upper - lower) * rng.random(4)
    frequencies = np.logspace(0.0, 6.0, 80)
    calibration = np.arange(0, 80, 2)
    held_out = np.arange(1, 80, 2)
    clean = ladder_response(truth, frequencies)[0]
    scales = np.sqrt(np.mean(np.abs(clean[calibration]) ** 2, axis=0))
    sd = NOISE_FRACTION * scales / np.sqrt(2.0)
    noise = rng.standard_normal((80, 3)) * sd + 1j * rng.standard_normal((80, 3)) * sd
    observed = clean + noise

    def residuals(x):
        r = (ladder_response(x, frequencies[calibration])[0] - observed[calibration]) / scales
        return np.concatenate([r.real.ravel(), r.imag.ravel()])

    def objective(x):
        return float(np.mean(residuals(x) ** 2) * 2.0)

    fit = least_squares(residuals, truth, bounds=(lower, upper), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    data = {
        "description": "Simulated measurements of a two-stage RC ladder; see clonalopt/rc_ladder.py.",
        "generator": {"script": "tools/make_rc_data.py", "seed": SEED, "numpy": np.__version__,
                      "noise_fraction": NOISE_FRACTION},
        "truth_log10": truth.tolist(),
        "truth": {"R1_ohm": 10.0 ** truth[0], "R2_ohm": 10.0 ** truth[1],
                  "C1_farad": 10.0 ** truth[2], "C2_farad": 10.0 ** truth[3]},
        "frequencies": frequencies.tolist(),
        "calibration": calibration.tolist(),
        "held_out": held_out.tolist(),
        "scales": scales.tolist(),
        "clean_re": clean.real.tolist(), "clean_im": clean.imag.tolist(),
        "observed_re": observed.real.tolist(), "observed_im": observed.imag.tolist(),
        "reference": {"objective_at_truth": objective(truth),
                      "least_squares_objective": objective(fit.x),
                      "least_squares_log10": fit.x.tolist()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("truth (R1, R2 in kilohm; C1, C2 in nF):",
          [round(float(v), 4) for v in (10 ** truth[:2] / 1e3).tolist() + (10 ** truth[2:] * 1e9).tolist()])
    print("objective at truth:", data["reference"]["objective_at_truth"])
    print("least-squares objective:", data["reference"]["least_squares_objective"], "status", fit.status)
    print("least-squares minus truth (log10):", (fit.x - truth).tolist())


if __name__ == "__main__":
    main()
