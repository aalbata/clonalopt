# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Check of rwcop against the official code at random designs, with MATLAB or GNU Octave.

    python check_points.py write POINTS [--designs 2000] [--seed 57]
    evaluate_points('<folder of the official code>', '<POINTS>', '<VALUES>')      in MATLAB or GNU Octave
    python check_points.py compare POINTS VALUES OUTPUT.csv

"write" draws the designs uniformly within the bounds of each problem and stores them with 17
significant digits, one file per problem. RC44 receives at most 100 designs, because its official
code takes seconds per design in GNU Octave. "compare" evaluates the same designs with rwcop and
writes one row per problem:

    problem, designs, values   number of designs and of compared values
    outside_tolerance          finite values with |a - e| > 1e-9 max(1, s) + 1e-9 |e|, where e is the
                               official value and s the largest magnitude of the same output over the
                               designs of the problem
    not_finite                 values that are not finite in the official code
    other_kind                 values that are not finite in one code and finite, or of another kind,
                               in the other
    largest_relative           largest |a - e| / |e| over the values with |e| of at least 1e-6 max(1, s)
    program                    program that ran the official code
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import rwcop  # noqa: E402

MOST_DESIGNS = {"RC44": 100}


def write(folder, designs, seed):
    folder.mkdir(parents=True, exist_ok=True)
    total = 0
    for p in rwcop.all_problems():
        number = min(designs, MOST_DESIGNS.get(p.id, designs))
        u = np.random.default_rng([seed, p.number]).random((number, p.dimension))
        np.savetxt(folder / f"{p.id}.csv", p.lower + u * (p.upper - p.lower), fmt="%.17g", delimiter=",", newline="\n")
        total += number
    print(f"{total} designs of the 57 problems in {folder}")


def kind(a):
    """0 finite, 1 undefined, 2 plus infinity, 3 minus infinity."""
    return np.where(np.isnan(a), 1, np.where(np.isposinf(a), 2, np.where(np.isneginf(a), 3, 0)))


def compare(points, values, output):
    if not (values / "summary.csv").exists():
        raise SystemExit(f"no values in the folder {values}; run evaluate_points in Octave or MATLAB first")
    program = (values / "program.txt").read_text(encoding="utf-8").strip()
    with open(values / "summary.csv", newline="", encoding="utf-8") as fh:
        counts = {r["problem"]: r for r in csv.DictReader(fh)}
    rows = []
    for p in rwcop.all_problems():
        x = np.loadtxt(points / f"{p.id}.csv", delimiter=",", ndmin=2)
        official = np.loadtxt(values / f"{p.id}.csv", delimiter=",", ndmin=2, converters=float)
        e = p.evaluate(x)
        own = np.column_stack([e.f, e.g, e.h])
        # For a kind of constraint that a problem does not have, the official code may return zeros.
        n_g, n_h = (int(counts[p.id][name]) for name in ("inequality_values", "equality_values"))
        g, h = official[:, 1:1 + n_g], official[:, 1 + n_g:1 + n_g + n_h]
        for part, wanted, name in ((g, p.n_ineq, "inequality"), (h, p.n_eq, "equality")):
            if part.shape[1] != wanted and (wanted or np.any(part != 0.0)):
                raise SystemExit(f"{p.id}: {part.shape[1]} {name} values in the official code, {wanted} in rwcop")
        official = np.column_stack([official[:, 0], g[:, :p.n_ineq], h[:, :p.n_eq]])
        finite = np.isfinite(official) & np.isfinite(own)
        scale = np.maximum(1.0, np.max(np.where(np.isfinite(official), np.abs(official), 0.0), axis=0))
        size = np.where(finite, np.abs(official), 0.0)
        with np.errstate(invalid="ignore"):
            error = np.where(finite, np.abs(own - official), 0.0)
        large = finite & (size >= 1e-6 * scale)
        rows.append({
            "problem": p.id, "designs": len(x), "values": official.size,
            "outside_tolerance": int(np.sum(error > 1e-9 * scale + 1e-9 * size)),
            "not_finite": int(np.sum(~np.isfinite(official))), "other_kind": int(np.sum(kind(official) != kind(own))),
            "largest_relative": f"{np.max(np.where(large, error / np.where(large, size, 1.0), 0.0)):.2e}",
            "program": program})
    with open(output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    bad = [r["problem"] for r in rows if r["outside_tolerance"] or r["other_kind"]]
    worst = max(rows, key=lambda r: float(r["largest_relative"]))
    print(f"{program}: {sum(r['designs'] for r in rows)} designs, {sum(r['values'] for r in rows)} values; "
          f"problems with a difference: {', '.join(bad) or 'none'}; largest relative difference {worst['largest_relative']} ({worst['problem']})")
    return 1 if bad else 0


def main():
    parser = argparse.ArgumentParser(description="Check rwcop against the official code at random designs.")
    parts = parser.add_subparsers(dest="part", required=True)
    w = parts.add_parser("write")
    w.add_argument("points", type=Path)
    w.add_argument("--designs", type=int, default=2000)
    w.add_argument("--seed", type=int, default=57)
    c = parts.add_parser("compare")
    c.add_argument("points", type=Path)
    c.add_argument("values", type=Path)
    c.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.part == "write":
        return write(args.points, args.designs, args.seed)
    return compare(args.points, args.values, args.output)


if __name__ == "__main__":
    sys.exit(main())
