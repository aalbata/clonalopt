# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Agreement of the Python implementation with the official MATLAB code, per problem.

Reads the reference tables in tests/data/reference (official code, one candidate per call, 67
points per problem) and writes tools/output/verification.csv with, for each problem:
- values: number of objective and constraint values compared;
- identical: share of values that are bit-identical (including identical NaN and infinities);
- nonfinite: number of NaN or infinite reference values, all of which must be matched exactly;
- max_scaled_error: largest |python - matlab| / max(1, largest |matlab| in that column);
- max_relative_error: largest |python - matlab| / |matlab| over values with
  |matlab| >= 1e-6 * max(1, column scale), which leaves out values that are rounding noise
  around zero.
Usage (from the folder rwcop): python tools/verification_table.py
"""

import csv
import gzip
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import rwcop  # noqa: E402

DATA = ROOT / "tests" / "data" / "reference"
OUT = ROOT / "tools" / "output"


def load(number):
    with gzip.open(DATA / f"RC{number:02d}.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, values = rows[0], np.array([[float(v) for v in r] for r in rows[1:]])
    x = values[:, [j for j, c in enumerate(header) if c.startswith("x")]]
    y = values[:, [j for j, c in enumerate(header) if not c.startswith("x")]]
    return x, y


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in rwcop.all_problems():
        x, ref = load(p.number)
        e = p.evaluate(x)
        got = np.column_stack([e.f, e.g, e.h])
        same_nan = np.isnan(got) & np.isnan(ref)
        identical = (got == ref) | same_nan
        nonfinite_ref = ~np.isfinite(ref)
        nonfinite_matched = bool(np.all(identical[nonfinite_ref]))
        finite = np.isfinite(ref) & np.isfinite(got)
        scale = np.maximum(1.0, np.max(np.where(np.isfinite(ref), np.abs(ref), 0.0), axis=0))
        err = np.abs(np.where(finite, got, 0.0) - np.where(finite, ref, 0.0))
        scaled = err / scale
        big = finite & (np.abs(ref) >= 1e-6 * scale)
        rel = np.where(big, err / np.where(big, np.abs(ref), 1.0), 0.0)
        rows.append({
            "problem": p.id,
            "dimension": p.dimension,
            "n_ineq": p.n_ineq,
            "n_eq": p.n_eq,
            "points": x.shape[0],
            "values": ref.size,
            "identical": f"{identical.mean():.4f}",
            "nonfinite": int(nonfinite_ref.sum()),
            "nonfinite_matched": nonfinite_matched,
            "max_scaled_error": f"{scaled.max():.2e}",
            "max_relative_error": f"{rel.max():.2e}",
        })
    with open(OUT / "verification.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    worst_scaled = max(float(r["max_scaled_error"]) for r in rows)
    worst_rel = max(float(r["max_relative_error"]) for r in rows)
    print(f"{len(rows)} problems; worst scaled error {worst_scaled:.2e}; worst relative error "
          f"{worst_rel:.2e}; all non-finite values matched: {all(r['nonfinite_matched'] for r in rows)}")
    print(f"values compared: {sum(r['values'] for r in rows)}; "
          f"bit-identical share (mean over problems): {np.mean([float(r['identical']) for r in rows]):.3f}")


if __name__ == "__main__":
    main()
