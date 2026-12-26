# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The experiments of the study. Each writes results/runs_<experiment>.csv (``evaluation.runner``).

    configurations  all configurations examined for the released settings, on all 57 problems
    released        the released settings with the evaluation budgets of the suite
    short           the released settings in separate runs of 1,000 and 10,000 evaluations, for the
                    use of the evaluations at small budgets
    control         the released settings without the step-size control, 100,000 evaluations
    settings        one setting changed at a time, 10,000 evaluations
    populations     larger populations, 100,000 evaluations
    elements        the evolution strategy that shares all operators of the released settings except
                    the elements of clonal selection, on the same random streams, 100,000 evaluations
    candidates      candidate options of the other optimizers on the 12 development problems
    comparison      the other optimizers with their chosen options, 100,000 evaluations

Usage, from the clonalopt folder:
    python -m evaluation.study EXPERIMENT [EXPERIMENT ...] --workers 10
    python -m evaluation.study all --workers 10
"""

import argparse
import sys
from collections import defaultdict

from . import protocol as P
from .options import add_workers
from .runner import RESULTS, read_rows, run_tasks  # sets the thread variables before NumPy loads

import rwcop


def suite_budget(problem):
    return rwcop.get_problem(problem).max_evaluations


def tasks(entries, problems=P.ALL_PROBLEMS, runs=P.RUNS, levels=P.LEVELS, budget=None, keep_design=False,
          keep_options=False):
    """Tasks for ``entries``, a list of (label, method, options)."""
    return [{"label": label, "problem": k, "run": r, "method": method, "options": options, "stream": method,
             "levels": levels, "budget": budget(k) if callable(budget) else budget or max(levels),
             "keep_design": keep_design, "keep_options": keep_options}
            for label, method, options in entries for k in problems for r in range(runs)]


def chosen_options(folder=RESULTS):
    """{method: options} chosen on the development problems by the rule of ``evaluation.protocol``."""
    rows = read_rows(folder / "runs_candidates.csv")
    chosen = {}
    for method, candidates in P.COMPARED_OPTIONS.items():
        if len(candidates) == 1:
            chosen[method] = candidates[0]
            continue
        labels = {P.options_label(method, o): o for o in candidates}
        scores = {}
        for budget in (P.SELECTION_BUDGET, P.TIE_BREAK_BUDGET):
            runs = defaultdict(lambda: {label: [] for label in labels})
            for row in rows:
                if row["label"] in labels:
                    runs[int(row["problem"])][row["label"]].append((float(row[f"f_{budget}"]), float(row[f"v_{budget}"])))
            scores[budget] = {k: P.problem_scores(runs[k]) for k in P.DEVELOPMENT_PROBLEMS}
        label, _ = P.select(scores[P.SELECTION_BUDGET], scores[P.TIE_BREAK_BUDGET], P.DEVELOPMENT_PROBLEMS)
        chosen[method] = labels[label]
    return chosen


def experiment(name):
    short = (P.TIE_BREAK_BUDGET, P.SELECTION_BUDGET)
    if name == "configurations":
        return tasks([(a, "clonalopt", c) for a, c in P.CONFIGURATIONS.items()], runs=P.DEVELOPMENT_RUNS, levels=short)
    if name == "released":
        return tasks([("released", "clonalopt", {})], budget=suite_budget, keep_design=True)
    if name == "short":
        return [t for b in short for t in tasks([(f"budget-{b}", "clonalopt", {})], levels=(), budget=b)]
    if name == "control":
        return tasks([("adaptive-off", "clonalopt", {"adaptive": False})])
    if name == "settings":
        return tasks([(a, "clonalopt", o) for a, o in P.VARIANTS.items()], levels=short)
    if name == "populations":
        return tasks([(a, "clonalopt", P.VARIANTS[a]) for a in P.LARGER_POPULATIONS])
    if name == "elements":
        return [dict(t, stream="clonalopt") for t in tasks([("evolution strategy", "es", {})])]
    if name == "candidates":
        return tasks([(P.options_label(m, o), m, o) for m, options in P.COMPARED_OPTIONS.items() if len(options) > 1
                      for o in options], problems=P.DEVELOPMENT_PROBLEMS, runs=P.DEVELOPMENT_RUNS, levels=short)
    if name == "comparison":
        return tasks([(m, m, o) for m, o in chosen_options().items()], keep_options=True)
    raise SystemExit(f"unknown experiment: {name}")


EXPERIMENTS = ("candidates", "comparison", "released", "short", "control", "elements", "populations", "settings",
               "configurations")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("experiments", nargs="+", choices=EXPERIMENTS + ("all",))
    add_workers(ap)
    args = ap.parse_args(argv)
    names = EXPERIMENTS if "all" in args.experiments else args.experiments
    for name in names:
        run_tasks(name, experiment(name), args.workers)


if __name__ == "__main__":
    sys.exit(main())
