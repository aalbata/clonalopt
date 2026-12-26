# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""New designs that differential evolution accepts with its two treatments of the constraints.

SciPy accepts an infeasible new design only when it violates no constraint more than the design that
it replaces. With many constraints, such a design can be so rare that the population never changes
(``methods.run_de``). This script takes the best candidate that gives SciPy every constraint
separately. It repeats the runs of this candidate on the development problems, makes the same runs
with the mean violation as the only constraint, and counts the designs that enter the population.

Writes results/acceptance.csv with the columns
    problem, run            problem number and index of the run
    handling                "each" for separate constraints, "mean" for the mean violation
    options                 options of differential evolution in the form of ``label`` in
                            runs_candidates.csv
    new_designs             designs evaluated after the initial population of each search, without the
                            first generation, because SciPy does not show the population before it, and
                            without an incomplete last generation
    accepted                those that entered the population
    f_end, v_end            best design at the end of the run

Usage, from the clonalopt folder, after the experiments ``configurations`` and ``candidates``:
    python -m evaluation.acceptance --workers 10
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

from . import methods
from . import protocol as P
from .options import add_workers
from .runner import RESULTS, _write, fetch_tables  # sets the thread variables before NumPy loads
from .summarize import outcomes, selection_rows

import numpy as np

import rwcop
from rwcop.budget import CountedProblem


def best_separate():
    """Options of the candidate with the lowest score among those with separate constraints."""
    options = {P.options_label("de", o): o for o in P.COMPARED_OPTIONS["de"] if o.get("handling", "each") == "each"}
    rows = selection_rows(outcomes("configurations"), outcomes("candidates"))
    return options[min((r for r in rows if r["candidate"] in options), key=lambda r: r["score_10000"])["candidate"]]


def count(task):
    """One run of differential evolution with the number of designs that enter the population."""
    number, run, options, budget = task
    counts = {"new_designs": 0, "accepted": 0}

    class Recorder(methods.Progress):
        members = None

        def ended(self, designs, f, v):
            members = {design.tobytes() for design in np.asarray(designs)}
            if self.members is not None:
                counts["new_designs"] += len(designs)
                counts["accepted"] += len(members - self.members)
            self.members = members
            return super().ended(designs, f, v)

    counted = CountedProblem(rwcop.get_problem(number), budget)
    original, methods.Progress = methods.Progress, Recorder
    try:
        methods.search("de", counted, P.run_stream(number, run, "de"), options)
    finally:
        methods.Progress = original
    return {"problem": number, "run": run, "handling": options.get("handling", "each"),
            "options": P.options_label("de", options), **counts,
            "f_end": repr(counted.best_f), "v_end": repr(counted.best_violation)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_workers(ap)
    args = ap.parse_args(argv)
    separate = best_separate()
    tasks = [(k, r, options, P.SELECTION_BUDGET) for k in P.DEVELOPMENT_PROBLEMS
             for options in (separate, dict(separate, handling="mean")) for r in range(P.DEVELOPMENT_RUNS)]
    fetch_tables(P.DEVELOPMENT_PROBLEMS)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [{name: str(value) for name, value in row.items()} for row in pool.map(count, tasks)]
    _write(RESULTS / "acceptance.csv", rows)
    print(f"{len(rows)} runs of {rows[0]['options']} and of the same options with the mean violation")


if __name__ == "__main__":
    sys.exit(main())
