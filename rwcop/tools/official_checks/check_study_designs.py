# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Check of the best designs of the study with the official code, in MATLAB or GNU Octave.

    python check_study_designs.py write RUNS POINTS
    evaluate_points('<folder of the official code>', '<POINTS>', '<VALUES>')      in MATLAB or GNU Octave
    python check_study_designs.py compare RUNS POINTS VALUES OUTPUT.csv

RUNS is the file runs_released.csv of the study, which holds the best design of every run after
100,000 evaluations and at the end of the run. A run that ends after 100,000 evaluations has only one
such design. "write" stores these designs, one file per problem and one design per row. "compare"
writes one row per problem:

    problem, designs           number of designs
    feasible_in_study          designs that the study reports as feasible
    feasible_in_official_code  designs with every inequality value <= 0 and every absolute equality
                               value <= 0.0001 in the official code
    largest_excess             largest amount by which a constraint of a design reported as feasible
                               exceeds its limit in the official code; rounding errors can give small
                               positive amounts
    largest_objective_difference, largest_violation_difference
                               largest |a - e| / max(1, |e|) over the designs, where e is the value of
                               the official code and a the value of the study
    program                    program that ran the official code
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import rwcop  # noqa: E402

RECORDS = ("100000", "end")


def designs(runs):
    """{problem number: [(design, objective, violation)]} of the usable records of the runs."""
    out = {}
    with open(runs, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for record in RECORDS[:1] if r["used"] == RECORDS[0] else RECORDS:
                if np.isfinite(float(r[f"v_{record}"])):
                    out.setdefault(int(r["problem"]), []).append((r[f"design_{record}"].split(), float(r[f"f_{record}"]), float(r[f"v_{record}"])))
    return out


def write(runs, points):
    points.mkdir(parents=True, exist_ok=True)
    stored = designs(runs)
    for number, rows in stored.items():
        text = "\n".join(",".join(design) for design, _, _ in rows) + "\n"
        (points / f"{rwcop.get_problem(number).id}.csv").write_text(text, encoding="ascii", newline="\n")
    print(f"{sum(map(len, stored.values()))} designs of the {len(stored)} problems in {points}")


def compare(runs, points, values, output):
    if not (values / "summary.csv").exists():
        raise SystemExit(f"no values in the folder {values}; run evaluate_points in Octave or MATLAB first")
    program = (values / "program.txt").read_text(encoding="utf-8").strip()
    with open(values / "summary.csv", newline="", encoding="utf-8") as fh:
        counts = {r["problem"]: r for r in csv.DictReader(fh)}
    rows = []
    for number, stored in designs(runs).items():
        p = rwcop.get_problem(number)
        lines = (points / f"{p.id}.csv").read_text(encoding="ascii").split()
        if lines != [",".join(design) for design, _, _ in stored]:
            raise SystemExit(f"{p.id}: the designs in {points} are not those of {runs}")
        official = np.loadtxt(values / f"{p.id}.csv", delimiter=",", ndmin=2, converters=float)
        # For a kind of constraint that a problem does not have, the official code may return zeros.
        n_g = int(counts[p.id]["inequality_values"])
        g, h = official[:, 1:1 + n_g][:, :p.n_ineq], official[:, 1 + n_g:][:, :p.n_eq]
        f, v = (np.array([row[k] for row in stored]) for k in (1, 2))
        limits = np.column_stack([g, np.abs(h) - rwcop.EQUALITY_TOLERANCE])
        excess = np.max(limits, axis=1, initial=-np.inf)
        reported = v == 0.0
        rows.append({
            "problem": p.id, "designs": len(stored), "feasible_in_study": int(reported.sum()),
            "feasible_in_official_code": int(np.sum(excess <= 0.0)),
            "largest_excess": f"{max(0.0, np.max(excess[reported], initial=0.0)):.2e}",
            "largest_objective_difference": f"{np.max(np.abs(f - official[:, 0]) / np.maximum(1.0, np.abs(official[:, 0]))):.2e}",
            "largest_violation_difference": f"{violation_difference(v, g, h):.2e}",
            "program": program})
    with open(output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    total = {k: sum(r[k] for r in rows) for k in ("designs", "feasible_in_study", "feasible_in_official_code")}
    worst = {k: max(float(r[k]) for r in rows) for k in ("largest_excess", "largest_objective_difference", "largest_violation_difference")}
    print(f"{program}: {total['designs']} designs, {total['feasible_in_study']} feasible in the study, "
          f"{total['feasible_in_official_code']} in the official code; largest excess {worst['largest_excess']:.2e}, "
          f"largest difference of the objective {worst['largest_objective_difference']:.2e} and of the violation "
          f"{worst['largest_violation_difference']:.2e}")


def violation_difference(own, g, h):
    """Largest |own - e| / max(1, e) with the mean violation e of the official values. An equality
    value within 1e-9 of the tolerance may count in one code and not in the other."""
    tolerance = rwcop.EQUALITY_TOLERANCE
    undecided = np.sum(np.abs(np.abs(h) - tolerance) <= 1e-9, axis=1) * 1.0001 * tolerance / (g.shape[1] + h.shape[1])
    official = rwcop.mean_violation(g, h)
    return float(np.max(np.maximum(0.0, np.abs(own - official) - undecided) / np.maximum(1.0, official)))


def main():
    parser = argparse.ArgumentParser(description="Check the best designs of the study with the official code.")
    parts = parser.add_subparsers(dest="part", required=True)
    for name, arguments in (("write", ("runs", "points")), ("compare", ("runs", "points", "values", "output"))):
        part = parts.add_parser(name)
        for argument in arguments:
            part.add_argument(argument, type=Path)
    args = vars(parser.parse_args())
    return {"write": write, "compare": compare}[args.pop("part")](*args.values())


if __name__ == "__main__":
    sys.exit(main())
