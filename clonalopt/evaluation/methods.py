# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Search methods of the study, all run on the same evaluation counter.

Every method receives an ``rwcop.budget.CountedProblem``, a random generator and its options, and
searches until the counter raises ``BudgetExhausted``. The counter charges one evaluation for
every design a method asks for, computes the objective and all constraints of that design together
and keeps the best design under the feasibility rules. Budgets, constraint tolerances and the
choice of the reported design are therefore identical for all methods.

    clonalopt  the released method (clonalopt.algorithm)
    es         a (mu + lambda) evolution strategy with the step-size rule, the repair, the bound
               handling and the ranking of clonalopt, but without its clonal selection elements
    de         differential evolution of SciPy with Lampinen's rules, applied to every constraint or to
               the mean violation
    isres      improved stochastic ranking evolution strategy of pymoo (Runarsson and Yao)
    cmaes      CMA-ES of the cma package with restarts and a constraint handling chosen by option
    slsqp      SciPy's gradient-based SLSQP method, started again from random designs
    random     independent uniform random designs

In the comparison of the optimizers, every method except clonalopt and random search ends a search that
has converged or stands still and starts again from new random designs until the budget is used. The counter keeps the
best design over all starts. The libraries expect finite numbers, so a design without a usable result
is passed to them with the value FAILED for its objective and every constraint.
"""

import numpy as np

from rwcop.budget import BudgetExhausted, better, ranking_objective, sort_key
from rwcop.core import EQUALITY_TOLERANCE

from clonalopt.algorithm import (EVALUATION_PURPOSES, SCALE_MIN, Settings, clonal_selection,
                                 constraint_jacobian, reflect, repair_designs, update_scale)

FAILED = 1e30
"""Objective and constraint value passed to a library for a failed evaluation."""

SPREAD = SCALE_MIN
"""Differences below which a population has converged (``Box.converged``). The evolution strategy has
converged when its step scale has reached the same value."""


class Box:
    """The problem on the unit box, with values that the libraries can use."""

    def __init__(self, counted):
        self.counted = counted
        self.dimension = counted.dimension
        self.lower = np.asarray(counted.lower, dtype=float)
        self.upper = np.asarray(counted.upper, dtype=float)
        self.n_ineq, self.n_eq = counted.problem.n_ineq, counted.problem.n_eq

    def decode(self, u):
        return np.minimum(np.maximum(self.lower + u * (self.upper - self.lower), self.lower), self.upper)

    def results(self, x):
        """(f, g, h, mean violation) of a batch of designs in the original units."""
        out = self.counted.evaluate(np.minimum(np.maximum(x, self.lower), self.upper))
        bad = np.isinf(out.violation)
        f, g, h, v = (np.array(a, dtype=float) for a in (out.f, out.g, out.h, out.violation))
        for a in (f, g, h, v):
            a[bad] = FAILED
        return f, g, h, v

    def values(self, x):
        return self.results(x)[:3]

    def converged(self, designs, f, v):
        """True when the designs of a population, in the original units, agree within SPREAD of the
        range of every variable, or when their objective values and their violations agree within
        SPREAD, relative to values above 1. The second case covers variables without an effect, for
        example differences that a problem rounds away."""
        return bool(np.all(np.ptp(designs, axis=0) <= SPREAD * (self.upper - self.lower))
                    or all(np.ptp(a) <= SPREAD * max(1.0, np.max(np.abs(a))) for a in (f, v)))


class Progress:
    """Decides when one search with a population has ended.

    A search ends when its population has converged (``Box.converged``) or stands still, that is when
    it has found no better design under the feasibility rules for ``patience`` generations. A population
    can stand still without converging. On RC12, for example, one design can stay at another combination
    of the rounded variables than the rest, whose designs move between equal objective values.
    ``patience`` is the default limit of the option tolstagnation of the cma package, which also ends
    the searches of CMA-ES here, for as many designs per generation as ``generation_size``."""

    def __init__(self, box, generation_size):
        self.box = box
        self.patience = int(100 + 100 * box.dimension**1.5 / generation_size)
        self.best = (np.inf, np.inf)
        self.waiting = 0

    def ended(self, designs, f, v):
        """To be called once per generation with the population."""
        f, v = np.ravel(f), np.ravel(v)
        best = min(zip(v, f))
        self.waiting = 0 if best < self.best else self.waiting + 1
        self.best = min(best, self.best)
        return self.waiting >= self.patience or self.box.converged(designs, f, v)


def run_clonalopt(counted, rng, callback=None, usage=None, **settings):
    clonal_selection(counted, rng, Settings(**settings), callback, usage)


def run_random(counted, rng, batch=1000):
    box = Box(counted)
    while True:
        counted.evaluate(box.decode(rng.random((batch, box.dimension))))


def run_es(counted, rng, population=20, offspring=5, repair_steps=6, target_success=0.2, step_factor=1.3,
           restarts=False):
    """(mu + lambda) evolution strategy: every parent has the same number of offspring, all steps have
    the size min(1, s), and the best ``population`` designs among parents and offspring survive.

    As in clonalopt, the infeasible offspring of the best parent are repaired and one of them is a
    copy of the parent, so that the repair also starts from the best design itself. A copy that the
    repair did not change does not survive beside its parent. The defaults correspond to the released
    settings of clonalopt, which does not start again. With ``restarts``, the strategy starts again
    from new random designs when its step scale s has reached the lower limit."""
    box = Box(counted)
    n, d = int(population), box.dimension
    rule = Settings(target_success=target_success, step_factor=step_factor)
    repairing = repair_steps > 0 and box.n_ineq + box.n_eq > 0
    parents = np.repeat(np.arange(n), offspring)
    while True:
        u = rng.random((n, d))
        out = counted.evaluate(box.decode(u))
        f, v = ranking_objective(out.f).copy(), np.array(out.violation, dtype=float)
        jacobian = jacobian_at = None
        scale, cache = 1.0, {}
        while scale > SCALE_MIN or not restarts:
            order = sort_key(f, v)
            u, f, v = u[order], f[order], v[order]
            z = rng.standard_normal((n * offspring, d))
            if repairing and (jacobian is None or not np.array_equal(jacobian_at, u[0])):
                jacobian, jacobian_at, cache = constraint_jacobian(counted, box.decode, u[0]), u[0].copy(), {}
            children = reflect(u[parents] + min(1.0, scale) * z)
            if repairing:
                children[0] = u[0]
            out = counted.evaluate(box.decode(children))
            cf, cv = ranking_objective(out.f), np.array(out.violation, dtype=float)
            if repairing:
                repair_designs(counted, box.decode, children, cf, cv, np.array(out.g, dtype=float),
                               np.array(out.h, dtype=float), np.arange(offspring), jacobian, cache, repair_steps)
            scale = update_scale(scale, float(better(cf, cv, f[parents], v[parents]).mean()), rule)
            new = np.any(children != u[parents], axis=1)
            everyone = (np.vstack([u, children[new]]), np.concatenate([f, cf[new]]), np.concatenate([v, cv[new]]))
            survivors = sort_key(everyone[1], everyone[2])[:n]
            u, f, v = (a[survivors] for a in everyone)


def run_de(counted, rng, strategy="best1bin", popsize=15, recombination=0.7, tolerance=0.01, handling="each"):
    """SciPy's differential evolution; options not listed keep the defaults of SciPy, except that the
    final local search is switched off and that the best design is updated once per generation, as
    evaluation in batches requires.

    SciPy accepts an infeasible new design only when it violates no single constraint more than the
    old one (Lampinen's rules). With ``handling="each"``, SciPy receives all constraints. With many
    constraints, such a design can be so rare that the population never changes. With
    ``handling="mean"``, SciPy receives the mean violation as the only constraint, and the same rules
    become the feasibility rules by which all methods are compared.

    SciPy asks for the constraints and the objective of a design separately, and until it has a
    feasible design, it asks for the constraints of the whole population again in every generation.
    The values of the population and of the designs of the present generation are therefore kept, and
    these designs are not charged again. A search ends when all designs of the population are feasible
    and their objective values agree within the relative ``tolerance`` (the convergence test of SciPy)
    or by the rules of ``Progress``. The limit of 1000 generations that SciPy sets by default is not used."""
    from scipy.optimize import NonlinearConstraint, differential_evolution

    box = Box(counted)
    known = {}          # objective, constraint values and violation of the population and new designs
    progress = None     # of the present search

    def values(x):
        designs = np.atleast_2d(np.asarray(x, dtype=float).T)
        keys = [design.tobytes() for design in designs]
        missing = {key: i for i, key in enumerate(keys) if key not in known}
        if missing:
            f, g, h, v = box.results(designs[list(missing.values())])
            known.update(zip(missing, zip(f, (row.copy() for row in np.hstack([g, h])), v)))
        return [known[key] for key in keys]

    def constraints(x):
        c = np.array([[v] if handling == "mean" else row for _, row, v in values(x)])
        return c[0] if np.ndim(x) == 1 else c.T

    def objective(x):
        f = np.array([value for value, _, _ in values(x)])
        return f[0] if np.ndim(x) == 1 else f

    def ended(intermediate_result):
        nonlocal progress
        designs = intermediate_result.population
        population = [design.tobytes() for design in designs]
        for key in set(known).difference(population):
            del known[key]
        progress = progress or Progress(box, len(designs))
        return progress.ended(designs, [known[key][0] for key in population], [known[key][2] for key in population])

    if handling == "mean":
        limits = NonlinearConstraint(constraints, -np.inf, 0.0)
    elif handling == "each":
        limits = NonlinearConstraint(
            constraints, np.concatenate([np.full(box.n_ineq, -np.inf), np.full(box.n_eq, -EQUALITY_TOLERANCE)]),
            np.concatenate([np.zeros(box.n_ineq), np.full(box.n_eq, EQUALITY_TOLERANCE)]))
    else:
        raise ValueError(f"unknown handling: {handling}")
    while True:
        progress = None
        differential_evolution(objective, list(zip(box.lower, box.upper)), constraints=limits, rng=rng,
                               strategy=strategy, popsize=popsize, recombination=recombination,
                               tol=tolerance, atol=0.0, maxiter=10**9, polish=False, vectorized=True,
                               updating="deferred", callback=ended)


def run_isres(counted, rng, offspring=200, ranking_probability=0.45):
    """pymoo's ISRES; options not listed keep the defaults of pymoo. A search ends by the rules of
    ``Progress``. The default test of pymoo is not used, because it ended searches that were still
    improving and gave worse results on the development problems."""
    from pymoo.algorithms.soo.nonconvex.isres import ISRES
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem
    from pymoo.core.termination import NoTermination

    box = Box(counted)

    class Adapter(Problem):
        def __init__(self):
            super().__init__(n_var=box.dimension, n_obj=1, n_ieq_constr=box.n_ineq, n_eq_constr=box.n_eq,
                             xl=box.lower, xu=box.upper)

        def _evaluate(self, x, out, *args, **kwargs):
            f, out["G"], out["H"] = box.values(np.asarray(x, dtype=float))
            out["F"] = f[:, None]

    class Repeatable(ISRES):
        """pymoo ranks the designs with a new, unseeded generator, so that no run could be repeated.
        This is the same step with the generator of the algorithm."""

        def _advance(self, infills=None, **kwargs):
            if len(infills) < self.pop_size:
                infills = Population.merge(infills, self.pop)
            self.pop = self.survival.do(self.problem, infills, n_survive=self.pop_size, random_state=self.random_state)

    while True:
        algorithm = Repeatable(n_offsprings=offspring, PF=ranking_probability)
        algorithm.setup(Adapter(), termination=NoTermination(), seed=int(rng.integers(2**31)), verbose=False)
        progress = Progress(box, offspring)
        algorithm.next()
        while not progress.ended(*algorithm.pop.get("X", "F", "CV")):
            algorithm.next()


def run_cmaes(counted, rng, handling="lagrangian", step=0.25, population=1.0):
    """CMA-ES on the unit box with the bound handling of the cma package and restarts from random
    designs with a doubled population (IPOP) whenever a termination criterion of the package is met.

    handling : "lagrangian" is the augmented Lagrangian of the cma package, with an equality h = 0
        written as the two inequalities h - 1e-4 <= 0 and -h - 1e-4 <= 0; "penalty" is the function
        of Deb (2000), the objective of a feasible design and otherwise the worst feasible
        objective of the population plus the mean constraint violation.
    step : initial step size; population : multiple of the package's default population size.
    """
    import warnings

    import cma
    import cma.constraints_handler

    cma.constraints_handler._Logger = cma.logger.LoggerDummy        # no log files in the working folder
    box = Box(counted)
    size = population * (4 + int(3 * np.log(box.dimension)))
    while True:
        options = {"bounds": [0.0, 1.0], "popsize": int(round(size)), "seed": np.nan, "verbose": -9, "verb_log": 0,
                   "verb_disp": 0, "randn": lambda *shape: rng.standard_normal(shape)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search = cma.CMAEvolutionStrategy(rng.random(box.dimension), step, options)
            known = {}
            fitness = cma.ConstrainedFitnessAL(lambda x: known[id(x)][0], lambda x: known[id(x)][1], archives=False)
            while not search.stop():
                asked = search.ask()
                f, g, h = box.values(box.decode(np.array(asked)))
                if handling == "lagrangian":
                    c = np.concatenate([g, h - EQUALITY_TOLERANCE, -h - EQUALITY_TOLERANCE], axis=1)
                    known.clear()
                    known.update((id(x), (f[i], c[i])) for i, x in enumerate(asked))
                    search.tell(asked, [fitness(x) for x in asked])
                    fitness.update(search)
                else:
                    excess = np.concatenate([np.maximum(g, 0.0),
                                             np.where(np.abs(h) > EQUALITY_TOLERANCE, np.abs(h), 0.0)], axis=1)
                    v = excess.mean(axis=1)
                    worst = f[v == 0.0].max() if np.any(v == 0.0) else 0.0
                    search.tell(asked, np.where(v == 0.0, f, worst + v))
        size *= 2


class Derivatives:
    """Values and forward-difference gradients of one design on the unit box, computed when needed.

    A gradient costs one evaluation per variable, because the value at the design itself is known.
    SLSQP overwrites the arrays it receives, so copies of the stored arrays are returned.
    """

    STEP = float(np.sqrt(np.finfo(float).eps))      # the default step of SciPy

    def __init__(self, box):
        self.box, self.at, self.gradient_at = box, None, None

    def value(self, u):
        if self.at is None or not np.array_equal(u, self.at):
            f, g, h = self.box.values(self.box.decode(u[None, :]))
            self.at, self.now = u.copy(), np.concatenate([f, -g[0], h[0]])
        return self.now.copy()

    def gradient(self, u):
        if self.gradient_at is None or not np.array_equal(u, self.gradient_at):
            base = self.value(u)
            steps = np.where(u + self.STEP <= 1.0, self.STEP, -self.STEP)
            f, g, h = self.box.values(self.box.decode(u + np.diag(steps)))
            rows = np.concatenate([f[:, None], -g, h], axis=1)
            slope = ((rows - base) / steps[:, None]).T
            self.gradient_at, self.slope = u.copy(), np.where(np.isfinite(slope), slope, 0.0)
        return self.slope.copy()


def local_search(counted, start, scaling="none", gradient=1.0, tolerance=1e-6, max_iterations=100):
    """One SLSQP run from the design ``start``, given on the unit box. The default values are those of SciPy.

    scaling      SLSQP depends on the size of the objective relative to the constraints. "objective"
                 multiplies the objective by a constant of at most one, so that its largest derivative at
                 ``start`` is at most ``gradient``. "all" does the same for each constraint as well.
    tolerance    SLSQP ends with a sum of constraint violations of up to ``tolerance``, but the suite
                 allows no violation of an inequality. Every inequality is therefore tightened by
                 ``tolerance``, except one whose value and derivatives at ``start`` are zero within 1e-6,
                 because rounding errors divided by the step of the differences reach about 1e-8. Small
                 changes of the design have no effect on such a constraint, and its tightened version
                 could never be met.
    """
    from scipy.optimize import minimize

    if scaling not in ("none", "objective", "all"):
        raise ValueError(f"unknown scaling: {scaling}")
    box = Box(counted)
    cache = Derivatives(box)
    start = np.clip(start, 0.0, 1.0)
    value, steepest = np.abs(cache.value(start)), np.abs(cache.gradient(start)).max(axis=1)
    factor = np.ones(len(value))
    if scaling != "none":
        large = (steepest > gradient) & (value < FAILED)
        factor[large] = gradient / steepest[large]
        if scaling == "objective":
            factor[1:] = 1.0
    margin = np.where(np.maximum(value, steepest) < 1e-6, 0.0, tolerance)

    def values(rows, shift=0.0):
        return lambda u: (factor * cache.value(u))[rows] - shift

    def gradients(rows):
        return lambda u: (factor[:, None] * cache.gradient(u))[rows]

    inequalities, equalities = slice(1, box.n_ineq + 1), slice(box.n_ineq + 1, None)
    constraints = []
    if box.n_ineq:
        constraints.append({"type": "ineq", "fun": values(inequalities, margin[inequalities]), "jac": gradients(inequalities)})
    if box.n_eq:
        constraints.append({"type": "eq", "fun": values(equalities), "jac": gradients(equalities)})
    with np.errstate(all="ignore"):
        return minimize(values(0), start, method="SLSQP", jac=gradients(0), bounds=[(0.0, 1.0)] * box.dimension,
                        constraints=constraints, options={"maxiter": max_iterations, "ftol": tolerance})


def run_slsqp(counted, rng, **options):
    while True:
        local_search(counted, rng.random(counted.dimension), **options)


METHODS = {"clonalopt": run_clonalopt, "es": run_es, "de": run_de, "isres": run_isres,
           "cmaes": run_cmaes, "slsqp": run_slsqp, "random": run_random}


def search(method, counted, rng, options=None, callback=None, usage=None):
    """Run a method until the budget of the counter is used."""
    extra = {"callback": callback, "usage": usage} if method == "clonalopt" else {}
    try:
        METHODS[method](counted, rng, **(options or {}), **extra)
    except BudgetExhausted:
        pass
    return counted


__all__ = ["EVALUATION_PURPOSES", "METHODS", "local_search", "search"]
