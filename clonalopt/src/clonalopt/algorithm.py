# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Clonal selection algorithm for constrained design problems.

The algorithm is CLONALG in the optimization version of de Castro and Von Zuben (2002), adapted to
real-valued designs with constraints, with the mutation step size controlled by the one-fifth
success rule.

Sources
    de Castro, L. N., Von Zuben, F. J. (2002). Learning and optimization using the clonal selection
        principle. IEEE Transactions on Evolutionary Computation 6(3), 239-251.
        doi:10.1109/TEVC.2002.1011539.
    Hansen, N., Arnold, D. V., Auger, A. (2015). Evolution strategies. In: Springer Handbook of
        Computational Intelligence, 871-898. doi:10.1007/978-3-662-43505-2_44.
    Wang, X., Deshpande, A. S., Dadi, G. B. (2017). Application of parameters-free adaptive clonal
        selection in optimization of construction site utilization planning. Journal of
        Construction Engineering and Project Management 7(2), 1-10.
        doi:10.6106/JCEPM.2017.7.2.001.

Steps of the optimization version (de Castro and Von Zuben 2002, Section VI-B and Appendix I-B)
    Step 2  Evaluate the antibodies. Here every antibody is stored with its objective and mean
            constraint violation, so the population is not evaluated again in a later generation.
            Known designs are evaluated again only as the first design of a gradient estimate, as
            the unmutated clone, and in the repair described below, when the best antibody has not
            changed or when two clones reach the same design.
    Step 3  Select n antibodies for cloning. n = N, the setting the source gives for optimization
            with several optima in one population.
    Step 4  Clone the selected antibodies. The source gives two rules. With "proportional" cloning
            the antibody of rank i (1 = best) receives round(beta N / i) clones (Eq. 3), so better
            antibodies are explored more. With "equal" cloning every antibody receives
            round(beta N) clones (Eq. 5), the rule the source suggests when several optima are
            to be kept.
    Step 5  Hypermutate the clones with step size alpha = exp(-rho a) (Eq. 6), where a is the
            affinity normalized to [0, 1], so that better antibodies take smaller steps.
    Step 6  Evaluate the clones.
    Step 7  Re-select. Each antibody is replaced by its best clone when that clone is better, so the
            parent survives when no clone improves on it (the source notes that one unmutated parent per
            clone group can be kept for this purpose).
    Step 8  Replace the d lowest-affinity antibodies by random new ones.

Adaptations for constrained engineering problems
    1. Real-valued designs. The source encodes each variable as a 22-bit string. Here each variable
       is scaled to [0, 1] within its bounds, a clone is u + alpha z with z standard normal, and
       components that leave [0, 1] are reflected back by R(t) = 1 - |(t mod 2) - 1|.
    2. Affinity from the feasibility rules. Antibodies are ordered by Deb's feasibility rules
       (feasible designs by objective, then infeasible designs by mean constraint violation) and
       the antibody of rank r (0 = best) has affinity a = 1 - r / (N - 1).
    3. Budget. The run stops when the evaluation budget is used instead of after a fixed number of
       generations. Every clone and every newcomer costs one evaluation.

Step-size control (Settings.adaptive)
    A common scale s multiplies every step size, and no step exceeds the width of the search box:
    alpha_i = min(1, s exp(-rho a_i)). After each generation the share P of clones that are better
    than their own antibody is compared with the target share of one fifth. s is multiplied by
    c = 1.3 when P is above the target and divided by c when P is below it, and s is kept within
    [SCALE_MIN, exp(rho)]. This is the one-fifth success rule of evolution strategies (Hansen,
    Arnold and Auger 2015, Section 3.1). Wang, Deshpande and Dadi (2017, Eqs. 3 and 4) apply it to
    a clonal selection algorithm with the same clone success share and the same factor 1.3; they
    change rho, where this implementation changes the common scale s and so keeps the ratio
    between the step sizes of better and worse antibodies. With adaptive=False, s stays 1.

Repair of constraint violations (Settings.repair_steps)
    Gradient-based repair moves a design toward the constraints it violates with the Newton step
    -J+ V, where V holds the violated constraints, J their gradients and J+ the Moore-Penrose
    pseudoinverse; satisfied constraints are left out of V and J. The method goes back to Chootinan
    and Chen (2006), and the step follows the description of Molina-Perez et al. (2024, Eqs. 7 to
    11):

        Chootinan, P., Chen, A. (2006). Constraint handling in genetic algorithms using a
        gradient-based repair method. Computers & Operations Research 33(8), 2263-2281.
        doi:10.1016/j.cor.2005.02.002.

        Molina-Perez, D., Portilla-Flores, E. A., Mezura-Montes, E., Vega-Alvarado, E.,
        Calva-Yanez, M. B. (2024). Efficiently handling constraints in mixed-integer nonlinear
        programming problems using gradient-based repair differential evolution. PeerJ Computer
        Science 10, e2095. doi:10.7717/peerj-cs.2095.

    The repair runs only when the problem has constraints and repair_steps = K > 0. It is applied
    in this implementation as follows.
    - It acts on the scaled design u in [0, 1]^D. A trial design is clip(u - eta J+ V, 0, 1),
      with the damping eta starting at 1.
    - J holds the derivatives with respect to the scaled variables, estimated by forward
      differences with step DIFFERENCE_STEP at the best antibody (D + 1 evaluations). They are
      reused for all its clones and repair steps and estimated again only when the best antibody
      has changed, so each repair step costs one evaluation.
    - One clone of the best antibody is left unmutated, so that the antibody itself is repaired.
      The best antibody is therefore mutated only when it has two clones or more.
    - Only the clones of the best antibody that violate a constraint are repaired.
    - A violated inequality g > 0 enters V as (1 + OVERSHOOT) g = 1.1 g, so the linearized step
      aims at -0.1 g, inside the constraint; a violated equality enters V as h, so the step aims
      at h = 0. In the cited description the targets are the limit of the inequality and the edge
      of the tolerance band of the equality.
    - A satisfied inequality that the step is predicted to violate is added to V as
      (1 - OVERSHOOT) g = 0.9 g, so it keeps a tenth of its slack, and a variable at a bound that
      the step would push outward is held fixed; the step is then computed again
      (``repair_step``).
    - Singular values below PINV_CUTOFF times the largest are treated as zero in J+.
    - The linear algebra library uses one thread for the repair steps (``one_thread``). This is
      faster for matrices of this size, and the last digits of the result, which can depend on
      the number of threads, are then the same for every number of processor cores.
    - A trial design replaces the clone only when it ranks higher; eta is then reset to 1,
      otherwise it is halved. A clone receives at most K steps per generation and leaves the
      repair once it meets every constraint.
    - A variable that the problem rounds, such as a plate thickness in steps of 1/16 inch, usually
      keeps its rounded value when it is changed by DIFFERENCE_STEP. Its column of J is then zero,
      the repair leaves the variable where it is, and only mutation and newcomers change it.
    repair_steps = 0 switches the repair off.

Evaluations
    Every design passed to ``problem.evaluate`` costs one evaluation, whatever it is used for: the
    initial population, the clones, the D + 1 designs of a gradient estimate, the repair steps
    and the newcomers (EVALUATION_PURPOSES). ``clonal_selection`` reports how many evaluations
    each purpose used in the dictionary ``usage``.

Failed evaluations
    A design whose objective or constraint values are not all finite numbers has an infinite
    violation (``rwcop.budget``), so it ranks below every design with a usable result.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Callable, NamedTuple, Optional

import numpy as np
from threadpoolctl import ThreadpoolController

from rwcop.budget import better, ranking_objective, sort_key
from rwcop.core import EQUALITY_TOLERANCE

__all__ = ["EVALUATION_PURPOSES", "GenerationInfo", "SCALE_MIN", "Settings", "clonal_selection",
           "constraint_jacobian", "pseudoinverse", "rank_affinity", "reflect", "repair_designs",
           "round_half_up", "step_sizes", "update_scale", "violation_rows"]

EVALUATION_PURPOSES = ("initial", "clones", "gradients", "repair", "newcomers")
"""What evaluations are used for: the initial population, the clones, the estimates of the
constraint gradients, the repair steps and the random newcomers."""

SCALE_MIN = 1e-8
"""Smallest value of the common step scale s."""

DIFFERENCE_STEP = 1e-7
"""Forward-difference step of the constraint gradients, as a fraction of each variable's range."""

OVERSHOOT = 0.1
"""A violated inequality g > 0 is repaired toward -OVERSHOOT g, inside the constraint."""

PINV_CUTOFF = 1e-6
"""Relative singular-value cutoff of the pseudoinverse, above the noise of the differences."""


LARGEST_SETTINGS = {"population": 100_000, "clone_factor": 1_000, "decay": 100, "step_factor": 1_000,
                    "repair_steps": 1_000_000}
LARGEST_GENERATION = 1_000_000
"""Largest accepted settings and number of copies and newcomers per generation. Larger values serve no search
and can exceed the memory."""

_libraries: Optional[ThreadpoolController] = None
_libraries_lock = threading.Lock()


@contextmanager
def one_thread():
    """Context in which the linear algebra library of NumPy uses one thread.

    The number of threads belongs to the whole process, so runs in several Python threads enter
    this context one after the other. OpenBLAS, MKL and BLIS can be controlled in this way; the
    Accelerate library of macOS keeps its own choice.
    """
    global _libraries
    with _libraries_lock:
        if _libraries is None:
            _libraries = ThreadpoolController()
        with _libraries.limit(limits=1, user_api="blas"):
            yield


def round_half_up(x: float) -> int:
    """Nearest integer, halves rounded up (x >= 0). The source does not say how halves are rounded."""
    return int(np.floor(x + 0.5))


@dataclass(frozen=True)
class Settings:
    """Settings of the clonal selection algorithm.

    population : N, the number of antibodies.
    clone_factor : beta, which sets the number of clones (see ``cloning``).
    cloning : "proportional" gives the antibody of rank i (1 = best) round(beta N / i) clones and
        the best antibody at least one; "equal" gives every antibody round(beta N) clones and at
        least one.
    decay : rho in alpha = exp(-rho a); larger values give better antibodies smaller steps.
    newcomer_share : d / N, the share of antibodies replaced by random designs each generation.
    adaptive : True to control the common step scale with the success rule.
    target_success : target share of clones that improve on their antibody (one fifth).
    step_factor : c > 1, the factor by which the step scale grows or shrinks.
    repair_steps : largest number of repair steps applied to a clone of the best antibody that
        violates a constraint (0 switches the repair off).

    The defaults for population, clone_factor, cloning, decay and repair_steps were chosen on 12
    development problems (evaluation/protocol.py); with them a generation creates 101 clones, 28
    of them from the best antibody.
    """

    population: int = 20
    clone_factor: float = 1.39
    decay: float = 1.0
    newcomer_share: float = 0.1
    adaptive: bool = True
    target_success: float = 0.2
    step_factor: float = 1.3
    cloning: str = "proportional"
    repair_steps: int = 6

    def __post_init__(self):
        for name, least in (("repair_steps", 0), ("population", 2)):
            value = getattr(self, name)
            if not abs(value) < np.inf or int(value) != value or value < least:
                raise ValueError(f"{name} must be a whole number of at least {least}")
        for name in ("clone_factor", "decay", "step_factor"):
            if not abs(getattr(self, name)) < np.inf:
                raise ValueError(f"{name} must be a finite number")
        if not self.clone_factor > 0:
            raise ValueError("clone_factor must be positive")
        if self.cloning not in ("equal", "proportional"):
            raise ValueError('cloning must be "equal" or "proportional"')
        if not self.decay >= 0:
            raise ValueError("decay must be zero or positive")
        if not 0 <= self.newcomer_share < 1:
            raise ValueError("newcomer_share must be at least 0 and below 1")
        if not 0 < self.target_success < 1:
            raise ValueError("target_success must lie strictly between 0 and 1")
        if not self.step_factor > 1:
            raise ValueError("step_factor must be greater than 1")
        for name, most in LARGEST_SETTINGS.items():
            if getattr(self, name) > most:
                raise ValueError(f"{name} must be at most {most:,}")
        if self.evaluations_per_generation() > LARGEST_GENERATION:
            raise ValueError(f"clone_factor is too large for this population; a generation can have at most "
                             f"{LARGEST_GENERATION:,} copies and newcomers")

    @property
    def clones(self) -> int:
        """Clones of the best antibody: round(beta N), at least one."""
        return max(1, round_half_up(self.clone_factor * self.population))

    def clone_counts(self) -> np.ndarray:
        """Clones of the antibodies by rank, best first."""
        n = int(self.population)
        if self.cloning == "equal":
            return np.full(n, self.clones, dtype=int)
        counts = [round_half_up(self.clone_factor * n / i) for i in range(1, n + 1)]
        counts[0] = max(1, counts[0])
        return np.array(counts, dtype=int)

    @property
    def newcomers(self) -> int:
        """d, the number of antibodies replaced each generation; the best antibody is never replaced."""
        return min(self.population - 1, round_half_up(self.newcomer_share * self.population))

    def evaluations_per_generation(self) -> int:
        return int(self.clone_counts().sum()) + self.newcomers

    def as_dict(self) -> dict:
        return asdict(self)


class GenerationInfo(NamedTuple):
    """State reported to the callback after each generation.

    scale is the step scale for the next generation and success_share the share of this
    generation's clones that were better than their own antibody.
    """

    generation: int
    scale: float
    success_share: float
    best_f: float
    best_violation: float


def reflect(t):
    """Fold values into [0, 1] by reflection at 0 and 1: R(t) = 1 - |(t mod 2) - 1|."""
    return 1.0 - np.abs(np.mod(t, 2.0) - 1.0)


def rank_affinity(f, v) -> np.ndarray:
    """Affinity in [0, 1] of each antibody from its rank under the feasibility rules (best = 1)."""
    f = np.asarray(f, dtype=float)
    n = f.shape[0]
    if n == 1:
        return np.ones(1)
    ranks = np.empty(n, dtype=float)
    ranks[sort_key(f, v)] = np.arange(n)
    return 1.0 - ranks / (n - 1)


def step_sizes(affinity, decay: float, scale: float = 1.0) -> np.ndarray:
    """Step size of each antibody, min(1, s exp(-rho a)) in units of the variable ranges."""
    return np.minimum(1.0, scale * np.exp(-decay * np.asarray(affinity, dtype=float)))


def update_scale(scale: float, success_share: float, settings: Settings) -> float:
    """Step scale for the next generation under the success rule."""
    if success_share > settings.target_success:
        scale *= settings.step_factor
    elif success_share < settings.target_success:
        scale /= settings.step_factor
    return float(min(max(scale, SCALE_MIN), np.exp(settings.decay)))


class _Charged:
    """The problem as one part of the algorithm sees it; counts the evaluations this part uses."""

    def __init__(self, problem, usage: dict, purpose: str):
        self.problem, self.usage, self.purpose = problem, usage, purpose
        usage.setdefault(purpose, 0)

    def evaluate(self, x):
        before = getattr(self.problem, "used", None)
        try:
            return self.problem.evaluate(x)
        finally:
            # A counted problem stops inside a batch when the budget ends, so its own count is used.
            self.usage[self.purpose] += len(x) if before is None else self.problem.used - before


def violation_rows(g, h, tolerance: float = EQUALITY_TOLERANCE) -> np.ndarray:
    """Violations to be removed by the repair, one row per design.

    A violated inequality g > 0 gives (1 + OVERSHOOT) g, a violated equality |h| > tolerance gives
    h, and a satisfied constraint gives 0 and is left out of the repair step.
    """
    g = np.asarray(g, dtype=float)
    h = np.asarray(h, dtype=float)
    return np.concatenate([np.where(g > 0.0, (1.0 + OVERSHOOT) * g, 0.0),
                           np.where(np.abs(h) > tolerance, h, 0.0)], axis=-1)


def pseudoinverse(matrix) -> np.ndarray:
    """Moore-Penrose pseudoinverse; singular values below PINV_CUTOFF times the largest count as zero.

    The singular value decomposition behind it can fail to converge, in rare cases also for an
    ordinary matrix. The transposed matrix has the same singular values and is then used instead.
    If both fail, the result is zero, so that the repair makes no step and the run continues.
    """
    try:
        return np.linalg.pinv(matrix, rcond=PINV_CUTOFF)
    except np.linalg.LinAlgError:
        pass
    try:
        return np.linalg.pinv(matrix.T, rcond=PINV_CUTOFF).T
    except np.linalg.LinAlgError:
        return np.zeros(matrix.shape[::-1])


def repair_step(x, g, h, jacobian, cache, tolerance: float = EQUALITY_TOLERANCE) -> np.ndarray:
    """Newton step -J+ V of the repair for one scaled design x in [0, 1]^D.

    g and h are the constraint values of the design and ``jacobian`` the constraint gradients
    (inequalities first). V holds the violated constraints as in ``violation_rows``. Two
    situations change the step, which is then computed again (at most six computations in all):

    - a variable at a bound that the step would push outward is held fixed;
    - a satisfied inequality that the step is predicted to violate, from its gradient, is added
      to V with a target just inside its boundary (it keeps the share OVERSHOOT of its slack).

    ``cache`` keeps the pseudoinverses of the current gradients. Returns zeros when no constraint
    is violated or a constraint value is not finite.
    """
    d, p = x.size, g.size
    values = violation_rows(g, h, tolerance)
    mask = values != 0.0
    if not mask.any() or not (np.all(np.isfinite(g)) and np.all(np.isfinite(h))):
        return np.zeros(d)
    free = np.ones(d, dtype=bool)
    step = np.zeros(d)
    for _ in range(6):
        key = (mask.tobytes(), free.tobytes())
        if key not in cache:
            cache[key] = pseudoinverse(jacobian[np.ix_(mask, free)])
        step = np.zeros(d)
        step[free] = -cache[key] @ values[mask]
        blocked = free & (((x <= 0.0) & (step < 0.0)) | ((x >= 1.0) & (step > 0.0)))
        guard = ~mask[:p] & (g + jacobian[:p] @ step > 0.0)
        if not blocked.any() and not guard.any():
            break
        free &= ~blocked
        if not free.any():
            return np.zeros(d)
        mask[:p] |= guard
        values[:p] = np.where(guard, (1.0 - OVERSHOOT) * g, values[:p])
    return step


def constraint_jacobian(problem, decode, u0) -> np.ndarray:
    """Gradients of all constraints at the scaled design u0 by forward differences.

    Returns an (n_ineq + n_eq, D) array of derivatives with respect to the scaled variables. The
    step is DIFFERENCE_STEP, taken backward for a variable at its upper bound. Costs D + 1
    evaluations. Derivatives that are not finite are set to 0.
    """
    steps = np.where(u0 + DIFFERENCE_STEP <= 1.0, DIFFERENCE_STEP, -DIFFERENCE_STEP)
    out = problem.evaluate(decode(np.vstack([u0, u0 + np.diag(steps)])))
    c = np.concatenate([np.asarray(out.g, dtype=float), np.asarray(out.h, dtype=float)], axis=1)
    with np.errstate(invalid="ignore", over="ignore"):
        jac = ((c[1:] - c[0]) / steps[:, None]).T
    return np.where(np.isfinite(jac), jac, 0.0)


def repair_designs(problem, decode, designs, f, v, g, h, members, jacobian, cache, steps: int) -> None:
    """Repair the scaled designs with the indices ``members`` in place, with at most ``steps`` steps each.

    f, v, g and h hold the objectives, violations and constraint values of ``designs`` and are
    updated with them. ``jacobian`` holds the constraint gradients and ``cache`` their
    pseudoinverses. Every trial design costs one evaluation.
    """
    active = members[v[members] > 0.0]
    damping = np.ones(designs.shape[0])
    for _ in range(int(steps)):
        if active.size == 0:
            break
        trial = designs[active].copy()
        with one_thread():
            for j, i in enumerate(active):
                move = repair_step(designs[i], g[i], h[i], jacobian, cache)
                trial[j] = np.clip(designs[i] + damping[i] * move, 0.0, 1.0)
        moved = np.any(trial != designs[active], axis=1)
        active, trial = active[moved], trial[moved]
        if active.size == 0:
            break
        out = problem.evaluate(decode(trial))
        tf = ranking_objective(out.f)
        tv = np.asarray(out.violation, dtype=float)
        gain = better(tf, tv, f[active], v[active])
        kept = active[gain]
        designs[kept] = trial[gain]
        f[kept] = tf[gain]
        v[kept] = tv[gain]
        g[kept] = np.asarray(out.g, dtype=float)[gain]
        h[kept] = np.asarray(out.h, dtype=float)[gain]
        damping[kept] = 1.0
        damping[active[~gain]] *= 0.5
        active = active[v[active] > 0.0]


def clonal_selection(problem, rng: np.random.Generator, settings: Settings = Settings(),
                     callback: Optional[Callable[[GenerationInfo], None]] = None,
                     usage: Optional[dict] = None) -> None:
    """Run the algorithm until ``problem.evaluate`` stops it.

    ``problem`` provides ``dimension``, ``lower``, ``upper`` and ``evaluate(batch)`` returning an
    object with the arrays ``f``, ``g``, ``h`` and ``violation``, as ``rwcop.budget.CountedProblem``
    does. The run ends when ``evaluate`` raises (``BudgetExhausted`` when the budget is used); the
    counter keeps the best design found. ``callback`` receives a ``GenerationInfo`` after each
    generation and may raise an exception to stop the run. ``usage`` receives the number of
    evaluations used for each of the EVALUATION_PURPOSES. No setting depends on the budget, so a run
    with a larger budget passes through the same designs as a run with a smaller one.
    """
    lower = np.asarray(problem.lower, dtype=float)
    upper = np.asarray(problem.upper, dtype=float)
    span = upper - lower
    n, d = int(settings.population), int(problem.dimension)
    k = settings.newcomers
    counts_by_rank = settings.clone_counts()
    total = int(counts_by_rank.sum())

    def decode(u):
        return np.minimum(np.maximum(lower + u * span, lower), upper)

    usage = {} if usage is None else usage
    charge = {purpose: _Charged(problem, usage, purpose) for purpose in EVALUATION_PURPOSES}
    u = rng.random((n, d))
    out = charge["initial"].evaluate(decode(u))
    f = ranking_objective(out.f).copy()
    v = np.asarray(out.violation, dtype=float).copy()
    repairing = settings.repair_steps > 0 and np.shape(out.g)[-1] + np.shape(out.h)[-1] > 0
    jacobian = jacobian_at = None
    pseudoinverses = {}
    scale = 1.0
    generation = 0
    while True:
        generation += 1
        order = sort_key(f, v)
        counts = np.empty(n, dtype=int)
        counts[order] = counts_by_rank
        parents = np.repeat(np.arange(n), counts)
        alpha = step_sizes(rank_affinity(f, v), settings.decay, scale)
        z = rng.standard_normal((total, d))
        if repairing:
            best = int(order[0])
            if jacobian is None or not np.array_equal(jacobian_at, u[best]):
                jacobian = constraint_jacobian(charge["gradients"], decode, u[best])
                jacobian_at = u[best].copy()
                pseudoinverses = {}
            elite = np.flatnonzero(parents == best)
            z[elite[0]] = 0.0
        clones = reflect(u[parents] + alpha[parents, None] * z)
        out = charge["clones"].evaluate(decode(clones))
        cf = ranking_objective(out.f)
        cv = np.array(out.violation, dtype=float)
        if repairing:
            cg = np.array(out.g, dtype=float)
            ch = np.array(out.h, dtype=float)
            repair_designs(charge["repair"], decode, clones, cf, cv, cg, ch, elite, jacobian,
                           pseudoinverses, settings.repair_steps)
        share = float(better(cf, cv, f[parents], v[parents]).mean())
        ranked = np.lexsort((cf, cv))
        cloned, first = np.unique(parents[ranked], return_index=True)
        pick = ranked[first]
        improved = better(cf[pick], cv[pick], f[cloned], v[cloned])
        target, source = cloned[improved], pick[improved]
        u[target] = clones[source]
        f[target] = cf[source]
        v[target] = cv[source]
        if settings.adaptive:
            scale = update_scale(scale, share, settings)
        if k > 0:
            worst = sort_key(f, v)[n - k:]
            u[worst] = rng.random((k, d))
            out = charge["newcomers"].evaluate(decode(u[worst]))
            f[worst] = ranking_objective(out.f)
            v[worst] = np.asarray(out.violation, dtype=float)
        if callback is not None:
            b = int(sort_key(f, v)[0])
            callback(GenerationInfo(generation, scale, share, float(f[b]), float(v[b])))
