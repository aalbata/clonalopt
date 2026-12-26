# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Feasible designs of the study with lower objectives than the best known values that the suite lists.

The suite lists a best known value for every problem. This script looks for feasible runs of the default
settings and of the other optimizers that ended below this value after 100,000 evaluations, by more than
the margin TIE of ``evaluation.summarize``. It repeats the run with the lowest objective of each such
problem and stores its design, so that the official code of the suite can check it (rwcop/README.md).

Writes results/lower_values.csv, one row per problem, with the columns
    problem                  number of the problem
    listed                   best known value that the suite lists
    runs                     runs that ended below it, for each method with such runs
    method, run, options     run with the lowest objective
    used, f_100000, v_100000, design_100000
                             evaluations, objective, violation and variables of its best design, as in
                             runs_released.csv
Where this study replaces the listed value (``clonalopt.references``), the reference is the optimum of the
official code, and no design can lie below it.

Usage, from the clonalopt folder, after the experiments ``released`` and ``comparison``:
    python -m evaluation.lower_values
"""

import argparse
import sys

from . import study
from .runner import RESULTS, _write, execute, read_rows  # sets the thread variables before NumPy loads
from .summarize import PROBLEMS, REFERENCE, TIE

BUDGET = 100_000


def lower_runs(rows):
    """{problem: [(objective, label, run)]} of the feasible runs below the best known value, lowest first."""
    found = {}
    for r in rows:
        k, f = int(r["problem"]), float(r[f"f_{BUDGET}"])
        if float(r[f"v_{BUDGET}"]) == 0.0 and f < REFERENCE[k] - TIE * max(1.0, abs(REFERENCE[k])):
            found.setdefault(k, []).append((f, r["label"], int(r["run"])))
    return {k: sorted(found[k]) for k in sorted(found)}


def repeat(problem, label, run):
    """The run once more, with its design."""
    experiment = "released" if label == "released" else "comparison"
    task = next(t for t in study.experiment(experiment) if (t["problem"], t["label"], t["run"]) == (problem, label, run))
    return execute(dict(task, levels=(BUDGET,), budget=BUDGET, keep_design=True, keep_options=True))


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    rows = []
    for k, found in lower_runs([r for name in ("released", "comparison") for r in read_rows(RESULTS / f"runs_{name}.csv")]).items():
        f, label, run = found[0]
        row = repeat(k, label, run)
        if row[f"f_{BUDGET}"] != repr(f):
            print(f"{PROBLEMS[k].id}: the repeated run ended with {row[f'f_{BUDGET}']} instead of {f!r}, "
                  "because this computer rounds some operations differently")
        labels = [name for _, name, _ in found]
        rows.append({"problem": k, "listed": repr(REFERENCE[k]),
                     "runs": ", ".join(f"{'clonalopt' if m == 'released' else m} {labels.count(m)}" for m in dict.fromkeys(labels)),
                     "method": "clonalopt" if label == "released" else label, "run": run,
                     **{name: row[name] for name in ("options", "used", f"f_{BUDGET}", f"v_{BUDGET}", f"design_{BUDGET}")}})
    if not rows:
        print("no run ended below the best known value")
        return
    _write(RESULTS / "lower_values.csv", rows)
    print(f"{len(rows)} problems with runs below the best known value: {', '.join(PROBLEMS[r['problem']].id for r in rows)}")


if __name__ == "__main__":
    sys.exit(main())
