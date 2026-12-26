# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Problem metadata, the evaluation interface and the constraint-violation measure."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Callable, Dict, List, NamedTuple, Tuple, Union

import numpy as np

__all__ = [
    "EQUALITY_TOLERANCE",
    "Evaluation",
    "Problem",
    "all_problems",
    "get_problem",
    "implemented",
    "is_feasible",
    "load_data",
    "matlab_round",
    "mean_violation",
    "no_constraints",
    "register",
]

EQUALITY_TOLERANCE = 1e-4
"""An equality constraint counts as satisfied when |h| <= 1e-4, as in the suite guidelines."""

Evaluator = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]
_EVALUATORS: Dict[int, Evaluator] = {}


class Evaluation(NamedTuple):
    """Objective and constraint values of one design or of a batch of designs.

    For a batch of n designs, f has shape (n,), g has shape (n, n_ineq) and h has shape
    (n, n_eq). For a single design given as a vector, f is a scalar and g and h are vectors.
    A design is feasible when every g <= 0 and every |h| <= EQUALITY_TOLERANCE.
    """

    f: np.ndarray
    g: np.ndarray
    h: np.ndarray


def register(number: int) -> Callable[[Evaluator], Evaluator]:
    """Register the evaluation function of problem ``number`` (1 to 57).

    The function receives a float array of shape (n, D), which it may modify, and returns
    (f, g, h) with shapes (n,), (n, n_ineq) and (n, n_eq). Rows must be evaluated
    independently of one another.
    """

    def decorator(func: Evaluator) -> Evaluator:
        if number in _EVALUATORS:
            raise ValueError(f"RC{number:02d} is registered twice")
        _EVALUATORS[number] = func
        return func

    return decorator


def matlab_round(x) -> np.ndarray:
    """Round half away from zero, as MATLAB's ``round`` does (NumPy rounds half to even)."""
    x = np.asarray(x, dtype=float)
    whole = np.trunc(x)
    return whole + np.sign(x) * (np.abs(x - whole) >= 0.5)


def no_constraints(n: int) -> np.ndarray:
    """Return an empty (n, 0) array for a problem without constraints of one kind."""
    return np.empty((n, 0), dtype=float)


@lru_cache(maxsize=None)
def load_data(name: str) -> np.ndarray:
    """Load a whitespace-delimited numeric table of the official code of the suite.

    The tables are downloaded on first use (``rwcop.official_data``). The returned array is
    read-only and shared between calls.
    """
    from .official_data import table_path

    text = table_path(name).read_text(encoding="utf-8")
    rows = [line.split() for line in text.splitlines() if line.strip()]
    table = np.array([[float(v) for v in row] for row in rows], dtype=float)
    table.flags.writeable = False
    return table


def mean_violation(g, h, tolerance: float = EQUALITY_TOLERANCE) -> np.ndarray:
    """Mean constraint violation as defined in the suite guidelines.

    For p inequality and q equality constraints, the violation is
    (sum of max(g_i, 0) + sum of |h_j| over |h_j| > tolerance) / (p + q).
    A constraint value that is not a number counts as an infinite violation.
    """
    g = np.asarray(g, dtype=float)
    h = np.asarray(h, dtype=float)
    gv = np.where(np.isnan(g), np.inf, np.maximum(g, 0.0))
    ah = np.abs(h)
    hv = np.where(np.isnan(h), np.inf, np.where(ah > tolerance, ah, 0.0))
    m = g.shape[-1] + h.shape[-1]
    if m == 0:
        return np.zeros(g.shape[:-1])
    return (gv.sum(axis=-1) + hv.sum(axis=-1)) / m


def is_feasible(g, h, tolerance: float = EQUALITY_TOLERANCE) -> np.ndarray:
    """True where every g <= 0 and every |h| <= tolerance; values that are not numbers fail."""
    g = np.asarray(g, dtype=float)
    h = np.asarray(h, dtype=float)
    return np.all(g <= 0.0, axis=-1) & np.all(np.abs(h) <= tolerance, axis=-1)


@dataclass(frozen=True, eq=False)
class Problem:
    """One problem of the suite: metadata and evaluation.

    Attributes
    ----------
    number, name, category : identification; ``id`` gives the label "RC01" to "RC57".
    dimension : number of decision variables D.
    n_ineq, n_eq : numbers of inequality and equality constraints returned by the
        official code (its parameter file declares other numbers for RC17, RC21 and RC44).
    lower, upper : bounds of the decision variables (read-only arrays).
    best_known : best known feasible objective value listed in the suite guidelines.
    max_evaluations : evaluation budget of the suite rules (depends on D).
    explicit_constraints : False for the problems whose constraint functions the guidelines
        treat as black boxes (RC27, RC33, RC40, RC42, RC43, RC44).
    notes : differences between the official code and the documentation, if any.
    """

    number: int
    name: str
    category: str
    dimension: int
    n_ineq: int
    n_eq: int
    lower: np.ndarray
    upper: np.ndarray
    best_known: float
    max_evaluations: int
    explicit_constraints: bool
    notes: Tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"RC{self.number:02d}"

    @property
    def implemented(self) -> bool:
        return self.number in _EVALUATORS

    def evaluate(self, x) -> Evaluation:
        """Evaluate one design (vector of length D) or a batch of designs ((n, D) array)."""
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            batch = arr[None, :]
        elif arr.ndim == 2:
            batch = arr
        else:
            raise ValueError(f"{self.id}: x must be a vector of length {self.dimension} or an (n, {self.dimension}) array")
        if batch.shape[1] != self.dimension:
            raise ValueError(f"{self.id} has {self.dimension} variables, got {batch.shape[1]}")
        func = _EVALUATORS.get(self.number)
        if func is None:
            raise NotImplementedError(f"{self.id} is not implemented")
        n = batch.shape[0]
        # A C-ordered private copy makes the results independent of the caller's memory layout.
        with np.errstate(all="ignore"):
            f, g, h = func(np.array(batch, dtype=float, order="C", copy=True))
        f = np.asarray(f, dtype=float)
        g = np.asarray(g, dtype=float)
        h = np.asarray(h, dtype=float)
        if f.shape == (n, 1):
            f = f[:, 0]
        if f.shape != (n,) or g.shape != (n, self.n_ineq) or h.shape != (n, self.n_eq):
            raise RuntimeError(
                f"{self.id}: evaluator returned shapes {f.shape}, {g.shape}, {h.shape}; "
                f"expected ({n},), ({n}, {self.n_ineq}), ({n}, {self.n_eq})")
        if arr.ndim == 1:
            return Evaluation(f[0], g[0], h[0])
        return Evaluation(f, g, h)

    def violation(self, x) -> np.ndarray:
        """Mean constraint violation of each design (see ``mean_violation``)."""
        e = self.evaluate(x)
        return mean_violation(e.g, e.h)

    def feasible(self, x) -> np.ndarray:
        """True for each design that satisfies all constraints."""
        e = self.evaluate(x)
        return is_feasible(e.g, e.h)

    def __repr__(self) -> str:
        return (f"Problem({self.id}, {self.name!r}, D={self.dimension}, "
                f"n_ineq={self.n_ineq}, n_eq={self.n_eq})")


def _read_only(values: List[float]) -> np.ndarray:
    a = np.array(values, dtype=float)
    a.flags.writeable = False
    return a


def _load_problems() -> Dict[int, Problem]:
    text = resources.files("rwcop").joinpath("data", "problems.json").read_text(encoding="utf-8")
    items = json.loads(text)["problems"]
    out = {}
    for it in items:
        out[it["number"]] = Problem(
            number=it["number"],
            name=it["name"],
            category=it["category"],
            dimension=it["dimension"],
            n_ineq=it["n_ineq"],
            n_eq=it["n_eq"],
            lower=_read_only(it["lower"]),
            upper=_read_only(it["upper"]),
            best_known=float(it["best_known"]),
            max_evaluations=int(it["max_evaluations"]),
            explicit_constraints=bool(it["explicit_constraints"]),
            notes=tuple(it["notes"]),
        )
    return out


_PROBLEMS = _load_problems()


def get_problem(key: Union[int, str]) -> Problem:
    """Return a problem by number (1 to 57) or label ("RC15", "rc15")."""
    if isinstance(key, str):
        label = key.strip().upper()
        if label.startswith("RC"):
            label = label[2:]
        if not label.isdigit():
            raise KeyError(f"unknown problem {key!r}")
        number = int(label)
    elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        number = int(key)
    else:
        raise KeyError(f"unknown problem {key!r}")
    if number not in _PROBLEMS:
        raise KeyError(f"unknown problem {key!r}; numbers run from 1 to 57")
    return _PROBLEMS[number]


def all_problems() -> List[Problem]:
    """All 57 problems in numerical order."""
    return [_PROBLEMS[k] for k in sorted(_PROBLEMS)]


def implemented() -> List[int]:
    """Numbers of the problems whose evaluation functions are available."""
    return sorted(_EVALUATORS)
