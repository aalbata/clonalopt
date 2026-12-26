# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Compare the rwcop implementation with the official MATLAB outputs saved by make_random_check.m.

For each problem: number of points and values, values outside the test tolerance
(|a - e| <= 1e-9 * max(1, column scale) + 1e-9 * |e|), mismatched NaN or infinity positions, the
largest scaled and relative errors, and the largest imaginary parts MATLAB returned.
Usage: python compare_random_check.py <folder with RCxx.mat> <output csv>
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

PACKAGE_SRC = Path(__file__).resolve().parents[3] / "rwcop" / "src"
sys.path.insert(0, str(PACKAGE_SRC))
import rwcop  # noqa: E402


def main(folder, out_csv):
    missing = [name for name in (f"RC{p.number:02d}.mat" for p in rwcop.all_problems()) if not (Path(folder) / name).is_file()]
    if missing:
        sys.exit(f"{folder} lacks {len(missing)} of the 57 files that make_random_check.m writes, for example {missing[0]}")
    rows = []
    for p in rwcop.all_problems():
        m = loadmat(str(Path(folder) / f"RC{p.number:02d}.mat"))
        X, F, G, H = m["X"], m["F"][:, 0], m["G"], m["H"]
        G = G[:, :p.n_ineq] if p.n_ineq else np.empty((X.shape[0], 0))
        H = H[:, :p.n_eq] if p.n_eq else np.empty((X.shape[0], 0))
        e = p.evaluate(X)
        ref = np.column_stack([F, G, H])
        got = np.column_stack([e.f, e.g, e.h])
        pattern = ((np.isnan(ref) != np.isnan(got)) | (np.isposinf(ref) != np.isposinf(got))
                   | (np.isneginf(ref) != np.isneginf(got)))
        finite = np.isfinite(ref) & np.isfinite(got)
        scale = np.maximum(1.0, np.max(np.where(np.isfinite(ref), np.abs(ref), 0.0), axis=0))
        with np.errstate(invalid="ignore"):
            err = np.where(finite, np.abs(got - ref), 0.0)
        outside = err > 1e-9 * scale + 1e-9 * np.abs(np.where(finite, ref, 0.0))
        big = finite & (np.abs(ref) >= 1e-6 * scale)
        rel = np.where(big, err / np.where(big, np.abs(ref), 1.0), 0.0)
        bad_rows = np.flatnonzero((outside | pattern).any(axis=1))
        rows.append({
            "problem": p.id,
            "points": X.shape[0],
            "values": ref.size,
            "outside_tolerance": int(outside.sum()),
            "pattern_mismatch": int(pattern.sum()),
            "rows_with_differences": int(bad_rows.size),
            "max_scaled_error": f"{(err / scale).max():.2e}",
            "max_relative_error": f"{rel.max():.2e}",
            "matlab_imag_max": " ".join(f"{v:.2e}" for v in m["imag_max"].ravel()),
            "matlab_seconds": f"{float(m['seconds'].ravel()[0]):.2f}",
            "first_rows": " ".join(str(i) for i in bad_rows[:5]),
        })
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    flagged = [r for r in rows if r["outside_tolerance"] or r["pattern_mismatch"]]
    print(f"{len(rows)} problems, {sum(r['points'] for r in rows)} points, "
          f"{sum(r['values'] for r in rows)} values")
    print("problems with any difference beyond tolerance:", [(r["problem"], r["outside_tolerance"],
          r["pattern_mismatch"], r["rows_with_differences"]) for r in flagged] or "none")
    print("worst scaled error over clean problems:",
          max(float(r["max_scaled_error"]) for r in rows if r not in flagged))
    print("MATLAB imaginary parts:", [(r["problem"], r["matlab_imag_max"]) for r in rows
                                      if any(float(v) > 0 for v in r["matlab_imag_max"].split())])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
