# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Evaluation accounting under the suite rules: budget, best design found and progress records.

One evaluation is one candidate design for which the objective and all constraints are computed
(suite guidelines). ``CountedProblem`` charges every candidate it evaluates, stops exactly at the
budget, keeps the best design according to the suite's sorting rule (feasibility rules) and
records the best design at fixed fractions of the budget.

Values that are not finite
    A design has a usable result only when its objective and all its constraint values are finite
    numbers. A design with any other value (not a number, or plus or minus infinity) counts as a
    failed evaluation. It is charged to the budget and receives an infinite violation, so it
    ranks below every design with a usable result and is never feasible.
"""

from __future__ import annotations

import time
from typing import List, NamedTuple, Optional, Sequence

import numpy as np

from .core import Problem, mean_violation

__all__ = ["BudgetExhausted", "ProgressRecord", "CountedProblem", "Outcome", "better",
           "ranking_objective", "ranking_violation", "sort_key"]

DEFAULT_RECORD_FRACTIONS = tuple(k / 10 for k in range(1, 11))
"""Fractions of the budget at which the best design is recorded (10%, 20%, ..., 100%)."""


class BudgetExhausted(Exception):
    """Raised when evaluations are requested beyond the budget."""


class Outcome(NamedTuple):
    """Objective, constraint values and ranking violation of the evaluated designs."""

    f: np.ndarray
    g: np.ndarray
    h: np.ndarray
    violation: np.ndarray


class ProgressRecord(NamedTuple):
    """The best design after a number of evaluations, with its objective and violation."""

    evaluations: int
    f: float
    violation: float
    x: Optional[np.ndarray] = None


def ranking_objective(f) -> np.ndarray:
    """Objective used for ranking; a value that is not finite counts as +inf."""
    f = np.asarray(f, dtype=float)
    return np.where(np.isfinite(f), f, np.inf)


def ranking_violation(f, g, h) -> np.ndarray:
    """Mean constraint violation of each design, infinite for a failed evaluation.

    An evaluation has failed when the objective or any constraint value is not a finite number.
    """
    usable = (np.isfinite(np.asarray(f, dtype=float))
              & np.all(np.isfinite(np.asarray(g, dtype=float)), axis=-1)
              & np.all(np.isfinite(np.asarray(h, dtype=float)), axis=-1))
    return np.where(usable, mean_violation(g, h), np.inf)


def better(f_a, v_a, f_b, v_b) -> np.ndarray:
    """Deb's feasibility rules: True where design a is better than design b.

    A feasible design (violation 0) beats an infeasible one; two feasible designs are compared by
    the objective; two infeasible designs by the mean violation, with ties broken by the
    objective. An objective that is not finite counts as +inf.
    """
    f_a, f_b = ranking_objective(f_a), ranking_objective(f_b)
    v_a = np.asarray(v_a, dtype=float)
    v_b = np.asarray(v_b, dtype=float)
    return (v_a < v_b) | ((v_a == v_b) & (f_a < f_b))


def sort_key(f, v) -> np.ndarray:
    """Indices that order designs from best to worst under the feasibility rules."""
    return np.lexsort((ranking_objective(f), np.asarray(v, dtype=float)))


class CountedProblem:
    """A problem with an evaluation budget, the best design found and progress records.

    Parameters
    ----------
    problem : the ``rwcop.Problem`` to evaluate.
    budget : maximum number of evaluations (candidate designs).
    record_fractions : fractions of the budget at which the best design is recorded.

    ``evaluate`` accepts one design or a batch. When a batch would exceed the budget, only the
    designs that fit are evaluated, the best design is updated, and ``BudgetExhausted`` is raised.
    ``best_x``, ``best_f``, ``best_g``, ``best_h`` and ``best_violation`` hold the best design and
    the values computed for it, ``failed`` the number of failed evaluations and
    ``problem_seconds`` the time spent in the problem's own evaluation function.
    """

    def __init__(self, problem: Problem, budget: int, record_fractions: Sequence[float] = DEFAULT_RECORD_FRACTIONS):
        if budget < 1:
            raise ValueError("budget must be at least 1")
        self.problem = problem
        self.dimension = problem.dimension
        self.lower = problem.lower
        self.upper = problem.upper
        self.budget = int(budget)
        self.used = 0
        marks = sorted({min(self.budget, max(1, int(round(c * self.budget)))) for c in record_fractions})
        if not marks or marks[-1] != self.budget:
            marks.append(self.budget)
        self._marks = marks
        self._next_mark = 0
        self.records: List[ProgressRecord] = []
        self.best_x: Optional[np.ndarray] = None
        self.best_f = np.inf
        self.best_g: Optional[np.ndarray] = None
        self.best_h: Optional[np.ndarray] = None
        self.best_violation = np.inf
        self.failed = 0
        self.problem_seconds = 0.0

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    @property
    def best_feasible(self) -> bool:
        return self.best_violation == 0.0

    def evaluate(self, x) -> Outcome:
        arr = np.asarray(x, dtype=float)
        batch = arr[None, :] if arr.ndim == 1 else arr
        if batch.ndim != 2:
            raise ValueError("x must be one design or a 2-D batch")
        if self.remaining <= 0:
            raise BudgetExhausted(f"budget of {self.budget} evaluations used")
        n = batch.shape[0]
        take = min(n, self.remaining)
        start = time.perf_counter()
        e = self.problem.evaluate(batch[:take])
        self.problem_seconds += time.perf_counter() - start
        v = ranking_violation(e.f, e.g, e.h)
        self.failed += int(np.count_nonzero(np.isinf(v)))
        self._update(batch[:take], e, v)
        if take < n:
            raise BudgetExhausted(f"budget of {self.budget} evaluations used")
        if arr.ndim == 1:
            return Outcome(e.f[0], e.g[0], e.h[0], v[0])
        return Outcome(e.f, e.g, e.h, v)

    def _update(self, X, e, v) -> None:
        start = 0
        n = X.shape[0]
        while start < n:
            stop = n
            if self._next_mark < len(self._marks):
                stop = min(n, start + self._marks[self._next_mark] - self.used)
            self._absorb(X[start:stop], e.f[start:stop], e.g[start:stop], e.h[start:stop], v[start:stop])
            self.used += stop - start
            start = stop
            while self._next_mark < len(self._marks) and self.used >= self._marks[self._next_mark]:
                self._record()

    def _absorb(self, X, f, g, h, v) -> None:
        if X.shape[0] == 0:
            return
        i = int(sort_key(f, v)[0])
        failed = np.isinf(v[i])         # then no design of X gave a usable result
        if self.best_x is None and failed:
            i = 0
        elif self.best_x is not None and (failed or not better(f[i], v[i], self.best_f, self.best_violation)):
            return
        self.best_x = np.array(X[i], dtype=float)
        self.best_f = float("inf") if failed else float(ranking_objective(f[i]))
        self.best_g = np.array(g[i], dtype=float)
        self.best_h = np.array(h[i], dtype=float)
        self.best_violation = float(v[i])

    def finish(self) -> List[ProgressRecord]:
        """Carry the final best design forward to the record points not reached (early stop)."""
        while self._next_mark < len(self._marks):
            self._record()
        return self.records

    def _record(self) -> None:
        self.records.append(ProgressRecord(self._marks[self._next_mark], float(self.best_f),
                                           float(self.best_violation), self.best_x))
        self._next_mark += 1
