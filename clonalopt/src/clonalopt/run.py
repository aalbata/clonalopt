# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""One optimization run with an evaluation budget, progress reporting and a stop request.

A run ends with one of three states (``Result.status``):

    "feasible"    the best design meets every constraint;
    "infeasible"  no evaluated design meets every constraint; the design with the smallest mean
                  constraint violation is reported;
    "failed"      no evaluation gave a usable result, because the objective or a constraint value
                  of every evaluated design was not a finite number.

A design with an objective or constraint value that is not finite counts as a failed evaluation.
It is charged to the budget, ranks below every design with a usable result and is never reported
as feasible. A function that runs a simulation can therefore return ``float("nan")``, also without
constraint values, for a design whose simulation fails. An exception raised by the function is not
caught and ends the run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from rwcop import Evaluation, Problem
from rwcop.budget import BudgetExhausted, CountedProblem

from .algorithm import GenerationInfo, Settings, clonal_selection
from .custom import CustomProblem
from .function_problem import FunctionProblem, constraint_values, real_values

__all__ = ["Result", "STATUSES", "StopRequested", "TrackedProblem", "checked_problem", "optimize"]

STATUSES = ("feasible", "infeasible", "failed")
"""Possible values of ``Result.status`` (see the module docstring)."""


class StopRequested(Exception):
    """Raised inside a run when the caller asks it to stop, and by ``optimize`` when that happens
    before a design was evaluated."""


class _Checked:
    """A problem of another class. The values it returns are converted like those of a FunctionProblem
    and their shapes checked, because an array of a wrong shape or with values True and False could
    give a wrong violation without an error."""

    def __init__(self, problem):
        self.problem = problem

    def __getattr__(self, name):
        return getattr(self.problem, name)

    def evaluate(self, batch) -> Evaluation:
        values = self.problem.evaluate(batch)
        f, g, h = values if isinstance(values, tuple) else (values.f, values.g, values.h)
        f, g, h = real_values(f), constraint_values(g), constraint_values(h)
        n = len(batch)
        if f.shape != (n,) or g.ndim != 2 or h.ndim != 2 or len(g) != n or len(h) != n:
            raise ValueError(f"evaluate(batch) must return f of shape (n,), g of shape (n, p) and h of shape (n, q) "
                             f"for a batch of n designs; for {n} designs it returned {f.shape}, {g.shape} and {h.shape}")
        return Evaluation(f, g, h)


def checked_problem(problem):
    """The problem itself, or a version that checks what it returns when it is of another class."""
    return problem if isinstance(problem, (Problem, FunctionProblem, CustomProblem)) else _Checked(problem)


class TrackedProblem(CountedProblem):
    """A counted problem that records the best design after every batch and honors stop requests.

    ``history`` holds (evaluations used, best objective, best mean violation) after each batch.
    """

    def __init__(self, problem, budget: int, should_stop: Optional[Callable[[], bool]] = None):
        super().__init__(problem, budget)
        self.history: List[Tuple[int, float, float]] = []
        self._should_stop = should_stop

    def evaluate(self, x):
        if self._should_stop is not None and self._should_stop():
            raise StopRequested("stop requested")
        try:
            return super().evaluate(x)
        finally:
            if self.best_x is not None and (not self.history or self.history[-1][0] != self.used):
                self.history.append((self.used, self.best_f, self.best_violation))


@dataclass
class Result:
    """Outcome of one run.

    status : "feasible", "infeasible" or "failed" (see the module docstring).
    x, f, g, h, violation : best design found under the feasibility rules, its objective, its
        constraint values (g <= 0 and h = 0 are satisfied) and its mean constraint violation, as
        computed during the search. For a failed run, x is the first design that was evaluated and
        f and violation are infinite.
    feasible : True when every constraint is satisfied (violation 0).
    evaluations, budget : evaluations used and allowed.
    evaluations_by_purpose : evaluations used for the initial population, the clones, the
        constraint gradients, the repair steps and the random newcomers.
    failed_evaluations : evaluated designs with an objective or constraint value that is not finite.
    history : (evaluations, best objective, best violation) after each evaluated batch.
    generations : the state reported after each generation.
    seconds : wall-clock time of the run.
    evaluation_seconds : part of ``seconds`` spent in the problem's own evaluation function; the
        rest is the time of the search method.
    seed : seed of the random stream. The same seed, settings, problem and budget repeat a run
        exactly on the same computer with the same versions of Python and NumPy. Elsewhere the
        last digits of the arithmetic can differ, and a run can then take another course.
    stopped : "budget" when the budget was used, "stop requested" when the caller stopped it.
    """

    x: np.ndarray
    f: float
    g: np.ndarray
    h: np.ndarray
    violation: float
    feasible: bool
    evaluations: int
    budget: int
    history: List[Tuple[int, float, float]]
    generations: List[GenerationInfo]
    seconds: float
    seed: int
    settings: Settings
    stopped: str
    problem_name: str = ""
    variable_names: List[str] = field(default_factory=list)
    evaluations_by_purpose: Dict[str, int] = field(default_factory=dict)
    failed_evaluations: int = 0
    evaluation_seconds: float = 0.0

    @property
    def status(self) -> str:
        if self.feasible:
            return "feasible"
        return "infeasible" if np.isfinite(self.violation) else "failed"

    def to_dict(self) -> dict:
        """A JSON-serializable summary of the run."""
        return {
            "problem": self.problem_name,
            "status": self.status,
            "variables": self.variable_names,
            "x": [float(t) for t in self.x],
            "f": float(self.f),
            "g": [float(t) for t in self.g],
            "h": [float(t) for t in self.h],
            "violation": float(self.violation),
            "feasible": bool(self.feasible),
            "evaluations": int(self.evaluations),
            "budget": int(self.budget),
            "evaluations_by_purpose": {k: int(n) for k, n in self.evaluations_by_purpose.items()},
            "failed_evaluations": int(self.failed_evaluations),
            "seconds": float(self.seconds),
            "evaluation_seconds": float(self.evaluation_seconds),
            "seed": int(self.seed),
            "stopped": self.stopped,
            "settings": self.settings.as_dict(),
            "history": [[int(e), float(fv), float(vv)] for e, fv, vv in self.history],
            "generations": [list(gi) for gi in self.generations],
        }


def _whole(value, name: str, least: int) -> int:
    """``value`` as a whole number, also when it is a float without decimals such as 1e4."""
    try:
        number = int(value)
        usable = number == value and number >= least and not isinstance(value, (bool, np.bool_))
    except (TypeError, ValueError, OverflowError):
        usable = False
    if not usable:
        raise ValueError(f"{name} must be a whole number of at least {least}, not {value!r}")
    return number


def _check_arguments(problem, settings) -> None:
    if not all(hasattr(problem, name) for name in ("dimension", "lower", "upper", "evaluate")):
        hint = f"; use rwcop.get_problem({problem!r})" if isinstance(problem, (str, int)) else ""
        raise TypeError(f"problem must be a problem object, not {type(problem).__name__}{hint}")
    if not isinstance(settings, Settings):
        raise TypeError(f"settings must be a Settings object, such as Settings(population=30), not {type(settings).__name__}")


def optimize(problem, budget: int, settings: Settings = Settings(), seed: Optional[int] = None,
             on_generation: Optional[Callable[[GenerationInfo, int], None]] = None,
             should_stop: Optional[Callable[[], bool]] = None) -> Result:
    """Minimize ``problem`` with the clonal selection algorithm within ``budget`` evaluations.

    ``problem`` is an ``rwcop.Problem``, a ``FunctionProblem``, a ``CustomProblem`` or any object with
    ``dimension``, ``lower``, ``upper`` and ``evaluate(batch)``, which returns the arrays f, g and h of
    shape (n,), (n, p) and (n, q) for n designs as a tuple or as attributes. ``seed`` fixes the random
    stream; when omitted a fresh seed is drawn and recorded in the result.
    ``on_generation(info, evaluations_used)`` is called after each generation, and the run stops early
    when ``should_stop()``, which is asked before every batch, returns True. A run that is stopped
    before its first evaluation has no result and raises ``StopRequested``.
    Every evaluation is counted, and the reported values of the best design are those computed
    during the search, so a run never evaluates more than ``budget`` designs.
    """
    _check_arguments(problem, settings)
    budget = _whole(budget, "budget", 1)
    seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else _whole(seed, "seed", 0)
    rng = np.random.default_rng(seed)
    tracked = TrackedProblem(checked_problem(problem), budget, should_stop)
    generations: List[GenerationInfo] = []
    usage: Dict[str, int] = {}

    def callback(info: GenerationInfo) -> None:
        generations.append(info)
        if on_generation is not None:
            on_generation(info, tracked.used)

    stopped = "budget"
    start = time.perf_counter()
    try:
        clonal_selection(tracked, rng, settings, callback, usage)
    except BudgetExhausted:
        stopped = "budget"
    except StopRequested:
        stopped = "stop requested"
    seconds = time.perf_counter() - start
    if tracked.best_x is None:
        raise StopRequested("the run was stopped before a design was evaluated")
    names = list(getattr(problem, "variable_names", []) or
                 [f"x{i + 1}" for i in range(int(problem.dimension))])
    return Result(
        x=tracked.best_x.copy(),
        f=float(tracked.best_f),
        g=tracked.best_g.copy(),
        h=tracked.best_h.copy(),
        violation=float(tracked.best_violation),
        feasible=bool(tracked.best_violation == 0.0),
        evaluations=tracked.used,
        budget=budget,
        history=list(tracked.history),
        generations=generations,
        seconds=seconds,
        seed=seed,
        settings=settings,
        stopped=stopped,
        problem_name=str(getattr(problem, "name", "")),
        variable_names=names,
        evaluations_by_purpose=usage,
        failed_evaluations=tracked.failed,
        evaluation_seconds=tracked.problem_seconds,
    )
