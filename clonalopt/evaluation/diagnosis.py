# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Searches and tests at the best designs of the released settings, to find out why runs stop short.

Each search starts from the best design of a run after 100,000 evaluations (column design_100000 of
results/runs_released.csv). Its evaluations are counted, but they are not part of the budget of the runs.
Two searches (column ``search``) start from every run.

    slsqp           SciPy's SLSQP method with the options chosen for the comparison. A clear improvement
                    shows that the run had stopped at a design from which gradients lead to better ones.
                    Without one, the run had come to rest at a local optimum or at a point from which
                    gradients do not help, for example because variables are rounded
    slsqp-scaled    the same method with the objective and every constraint scaled down to a largest
                    derivative of at most one. Success where ``slsqp`` fails shows that constraints of very
                    different sizes hinder a search with gradients

The other searches start from every infeasible run and repeat a repair step with new gradients before
every step. The step of clonalopt leaves out the equality constraints that are met, so it can violate
them, and it is cut off where it leaves the bounds of a variable. ``changed_step`` changes this.

    repair          the step of clonalopt
    repair-scaled   the same with every constraint divided by the length of its gradient
    repair-keep     repair-scaled with a step that also keeps the equality constraints that are met
    repair-bounds   repair-scaled with a step that is computed within the bounds
    repair-limits   repair-scaled with both changes

Writes results/local_search.csv with the columns
    search, problem, run    search, problem number and index of the run
    f_before, v_before      objective and mean constraint violation of the run after 100,000
                            evaluations
    f_after, v_after        the same after the search; the better of the two designs is kept
    evaluations             evaluations used by the search
    distance                largest change of a variable, as a fraction of its range
    gradient_ratio          longest divided by shortest gradient of the constraints at the first design,
                            on the unit box and without constraints that have no gradient
    dependent               number of equality constraints minus the rank of their gradients there
    jumps                   number of variables for which a step of 1e-7 of the range changes the
                            objective there by more than 1e-3 max(1, |f|) and by more than half of
                            the change of a step of 1e-5

The success rule shortens the steps of clonalopt when fewer than one fifth of the copies rank above
their antibody. A test shows for which steps this happens at the best design of every run. For each
of nine step sizes, 100 copies of the design are changed and repaired as in clonalopt. Writes
results/success_by_step.csv with the columns
    problem, run            problem number and index of the run
    step                    step size of the copies, as a fraction of the ranges of the variables
    better                  number of the 100 copies that rank above the design

A third test shows whether constraints of different sizes hinder clonalopt itself. On the problems
without equality constraints, every run is repeated with the default settings, the same random
numbers and 100,000 evaluations after each constraint has been divided by the length of its gradient
on the unit box at the best design that the original run had found with 100,000 evaluations. The
feasible designs stay the same. Equality constraints cannot be scaled in this way, because the scaling
would change their tolerance. Writes results/scaled_constraints.csv with the columns
    problem, run            problem number and index of the run
    f, v                    objective and mean violation of the original constraints of the best design
    scale                   step scale after the last generation

Usage, from the clonalopt folder:
    python -m evaluation.diagnosis --workers 10
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from .options import add_workers
from .runner import RESULTS, fetch_tables, read_rows  # sets the thread variables before NumPy loads

import numpy as np
from scipy.optimize import lsq_linear

import rwcop
from rwcop.budget import BudgetExhausted, CountedProblem

from clonalopt import Settings
from clonalopt.algorithm import (OVERSHOOT, better, constraint_jacobian, pseudoinverse, ranking_objective,
                                 reflect, repair_designs, repair_step, violation_rows)

from . import protocol as P
from .methods import Box, local_search, search as run_search
from .study import chosen_options
from .summarize import ZERO_CONSTRAINTS

LIMIT = 100_000
"""Largest number of evaluations of one search."""

SCALED = {"scaling": "all", "gradient": 1.0, "tolerance": 1e-12}
"""Options of ``slsqp-scaled``."""

REPAIR_STEPS, HALVINGS, SMALLEST_GAIN = 100, 20, 1e-6
"""A repair ends after this number of steps, or when a step that was halved this often does not reduce
the violation by this share."""

CHANGES = {"repair-scaled": {}, "repair-keep": {"keep": True}, "repair-bounds": {"within": True},
           "repair-limits": {"keep": True, "within": True}}
"""Arguments of ``changed_step`` for the searches that use it."""

SEARCHES = ("slsqp", "slsqp-scaled", "repair", *CHANGES)

COPIES, STEPS = 100, tuple(10.0**-k for k in range(9))
"""Number of copies and step sizes of the test in success_by_step.csv."""

RANK_CUTOFF = 1e-8
"""Singular values below this share of the largest one count as zero for ``dependent``."""


def step_of_clonalopt(u, g, h, jacobian):
    return repair_step(u, g, h, jacobian, {})


def changed_step(u, g, h, jacobian, keep=False, within=False):
    """Repair step from the scaled design u with changes of the step of clonalopt.

    As there, J and V hold the violated constraints, and satisfied inequalities that the step would
    violate are added. Each row is divided by the length of its gradient, and rows without a gradient
    are left out. With ``keep``, J and V hold all equality constraints, also those that are met. With
    ``within``, the step d minimizes the length of J d + V over all designs u + d in the unit box.
    Without it, the step is computed as in clonalopt, which holds a variable at its bound when the step
    would push it outward and is cut off at the bounds afterwards.
    """
    count = len(g)
    values = violation_rows(g, h)
    used = values != 0.0
    if keep:
        values[count:] = h
        used[count:] = True
    size = np.linalg.norm(jacobian, axis=1)
    free = np.ones(len(u), dtype=bool)
    step = np.zeros(len(u))
    for _ in range(6):
        rows = used & (size > 0.0)
        if not rows.any():
            break
        matrix, target = jacobian[rows] / size[rows, None], -values[rows] / size[rows]
        if within:
            step = lsq_linear(matrix, target, bounds=(-u, 1.0 - u), method="bvls").x
            blocked = np.zeros(len(u), dtype=bool)
        else:
            step = np.zeros(len(u))
            step[free] = pseudoinverse(matrix[:, free]) @ target
            blocked = free & (((u <= 0.0) & (step < 0.0)) | ((u >= 1.0) & (step > 0.0)))
        guard = ~used[:count] & (g + jacobian[:count] @ step > 0.0)
        if not blocked.any() and not guard.any():
            break
        free &= ~blocked
        if not free.any():
            return np.zeros(len(u))
        used[:count] |= guard
        values[:count] = np.where(guard, (1.0 - OVERSHOOT) * g, values[:count])
    return step


def repeat_repair(counted, u, step):
    """Repair steps from the scaled design u until a design is feasible or no step helps."""
    box = Box(counted)
    now = counted.evaluate(box.decode(u[None]))
    for _ in range(REPAIR_STEPS):
        violation = now.violation[0]
        if violation == 0.0 or not np.isfinite(violation):
            return
        move = step(u, now.g[0], now.h[0], constraint_jacobian(counted, box.decode, u))
        for halving in range(HALVINGS + 1):
            trial = np.clip(u + 0.5**halving * move, 0.0, 1.0)
            after = counted.evaluate(box.decode(trial[None]))
            if after.violation[0] < (1.0 - SMALLEST_GAIN) * violation:
                break
        else:
            return
        u, now = trial, after


def describe(problem, u):
    """Properties of the scaled design u that hinder a search with gradients (columns of the file)."""
    def decode(points):
        return problem.lower + np.atleast_2d(points) * (problem.upper - problem.lower)

    jacobian = constraint_jacobian(problem, decode, u)
    size = np.linalg.norm(jacobian, axis=1)
    equalities = [i for i in range(problem.n_ineq, len(size)) if size[i] > 0.0]
    dependent = 0
    if equalities:
        values = np.linalg.svd(jacobian[equalities] / size[equalities, None], compute_uv=False)
        dependent = len(equalities) - int(np.sum(values > RANK_CUTOFF * values[0]))
    ratio = repr(float(size[size > 0.0].max() / size[size > 0.0].min())) if np.any(size > 0.0) else ""
    f = problem.evaluate(decode(u)).f[0]
    small, large = (np.abs(problem.evaluate(decode(u + np.diag(np.where(u + step <= 1.0, step, -step)))).f - f) for step in (1e-7, 1e-5))
    jumps = int(np.sum((small > 1e-3 * max(1.0, abs(f))) & (small > 0.5 * large)))
    return {"gradient_ratio": ratio, "dependent": dependent, "jumps": jumps}


def refine(task):
    search, number, run, design, options = task
    problem = rwcop.get_problem(number)
    x = np.array([float(t) for t in design.split()])
    before = CountedProblem(problem, 1)
    before.evaluate(x)
    counted = CountedProblem(problem, LIMIT)
    counted.evaluate(x)
    span = np.where(problem.upper > problem.lower, problem.upper - problem.lower, 1.0)
    u = np.clip((x - problem.lower) / span, 0.0, 1.0)
    try:
        if search in ("slsqp", "slsqp-scaled"):
            local_search(counted, u, **options)
        else:
            repeat_repair(counted, u, step_of_clonalopt if search == "repair" else partial(changed_step, **CHANGES[search]))
    except BudgetExhausted:
        pass
    return {"search": search, "problem": number, "run": run,
            "f_before": repr(before.best_f), "v_before": repr(before.best_violation),
            "f_after": repr(counted.best_f), "v_after": repr(counted.best_violation),
            "evaluations": counted.used - 1,
            "distance": repr(float(np.max(np.abs(counted.best_x - x) / span))), **describe(problem, u)}


def better_copies(problem, u, step, rng):
    """Number of COPIES mutated and repaired copies of the scaled design u that rank above it."""
    counted = CountedProblem(problem, LIMIT)
    decode = Box(counted).decode
    start = counted.evaluate(decode(u[None]))
    copies = reflect(u + step * rng.standard_normal((COPIES, len(u))))
    out = counted.evaluate(decode(copies))
    f, v, g, h = ranking_objective(out.f), *(np.array(a, dtype=float) for a in (out.violation, out.g, out.h))
    if problem.n_ineq + problem.n_eq:
        repair_designs(counted, decode, copies, f, v, g, h, np.arange(COPIES),
                       constraint_jacobian(counted, decode, u), {}, Settings().repair_steps)
    return int(np.sum(better(f, v, ranking_objective(start.f), start.violation)))


def success_by_step(task):
    number, run, design = task
    problem = rwcop.get_problem(number)
    span = np.where(problem.upper > problem.lower, problem.upper - problem.lower, 1.0)
    u = np.clip((np.array([float(t) for t in design.split()]) - problem.lower) / span, 0.0, 1.0)
    rng = np.random.default_rng(np.random.SeedSequence(P.STUDY_SEED, spawn_key=(number, run, len(P.COMPARED_METHODS) + 1)))
    return [{"problem": number, "run": run, "step": repr(step), "better": better_copies(problem, u, step, rng)} for step in STEPS]


class ScaledConstraints:
    """A problem whose inequality constraints are divided by positive numbers."""

    def __init__(self, problem, size):
        self.problem, self.size = problem, size
        self.dimension, self.lower, self.upper = problem.dimension, problem.lower, problem.upper
        self.n_ineq, self.n_eq = problem.n_ineq, problem.n_eq

    def evaluate(self, x):
        out = self.problem.evaluate(x)
        return rwcop.Evaluation(out.f, out.g / self.size[:self.n_ineq], out.h)


def run_with_scaled_constraints(task):
    number, run, design = task
    problem = rwcop.get_problem(number)
    box = Box(CountedProblem(problem, 1))
    span = np.where(problem.upper > problem.lower, problem.upper - problem.lower, 1.0)
    u = np.clip((np.array([float(t) for t in design.split()]) - problem.lower) / span, 0.0, 1.0)
    size = np.linalg.norm(constraint_jacobian(problem, box.decode, u), axis=1)
    counted = CountedProblem(ScaledConstraints(problem, np.where(size > 0.0, size, 1.0)), LIMIT)
    scale = []
    run_search("clonalopt", counted, P.run_stream(number, run, "clonalopt"), {}, lambda info: scale.append(info.scale))
    found = CountedProblem(problem, 1)
    found.evaluate(counted.best_x)
    return {"problem": number, "run": run, "f": repr(found.best_f), "v": repr(found.best_violation), "scale": repr(scale[-1])}


def write(name, rows):
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_workers(ap)
    args = ap.parse_args(argv)
    options = {"slsqp": chosen_options()["slsqp"], "slsqp-scaled": SCALED}
    runs = read_rows(RESULTS / "runs_released.csv")
    todo = [(search, int(r["problem"]), int(r["run"]), r["design_100000"], options.get(search))
            for search in SEARCHES for r in runs if search in options or float(r["v_100000"]) > 0.0]
    fetch_tables(problem for _, problem, *_ in todo)
    with ProcessPoolExecutor(args.workers) as pool:
        write("local_search.csv", list(pool.map(refine, todo, chunksize=5)))
        designs = [(int(r["problem"]), int(r["run"]), r["design_100000"]) for r in runs]
        write("success_by_step.csv", [row for rows in pool.map(success_by_step, designs, chunksize=5) for row in rows])
        scaled = [d for d in designs if rwcop.get_problem(d[0]).n_eq == 0 or d[0] in ZERO_CONSTRAINTS]
        write("scaled_constraints.csv", list(pool.map(run_with_scaled_constraints, scaled, chunksize=5)))
    print(f"{len(todo)} searches, {len(designs)} tests of the steps and {len(scaled)} runs with scaled constraints written")


if __name__ == "__main__":
    sys.exit(main())
