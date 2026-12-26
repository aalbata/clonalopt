# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Problems defined by a Python function.

Use this when a design is evaluated by code: a simulation, a loop, complex arithmetic or a call to
another program. Write a function that takes one design (a NumPy vector) and returns the objective
alone, or the objective with the inequality values (each satisfied when at most 0), or these two
with the equality values (each satisfied when within 0.0001 of 0):

    from clonalopt import FunctionProblem

    def beam(x):
        width, height = x
        cost = width * height
        stress = 6000.0 / (width * height**2)
        return cost, [stress - 100.0]

    PROBLEMS = [FunctionProblem("My beam", [("width", 1.0, 10.0, "cm"), ("height", 1.0, 20.0, "cm")],
                                beam)]

Save the file and start the interface with ``python -m clonalopt --problems my_file.py``, or pass
the problem to ``clonalopt.optimize``.
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import traceback
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import numpy as np

from rwcop.core import Evaluation

__all__ = ["FunctionProblem", "ProblemError", "load_problem_file"]

_counter = itertools.count(1)
LARGEST_BOUND = 1e300
FURTHER_DESIGNS = 10
"""Designs tried after the middle of the bounds when the function fails there without constraint values."""


class ProblemError(ValueError):
    """A problem definition that cannot be used; the message says what is wrong."""


def error_line(exc: BaseException, source) -> str:
    """The line at which an exception arose in ``source``, which is a path or a function that stands for its
    file, for example " (line 12 of beam.py)". Empty when the exception did not pass through this file."""
    file = str(source) if isinstance(source, Path) else getattr(getattr(source, "__code__", None), "co_filename", None)
    lines = [frame.lineno for frame in traceback.extract_tb(exc.__traceback__) if frame.filename == file]
    return f" (line {lines[-1]} of {Path(file).name})" if lines else ""


def _is_single(part, vectorized: bool) -> bool:
    """True for one number or, with a vectorized function, an array of one number per design."""
    return not isinstance(part, (list, tuple)) and np.ndim(part) == int(vectorized) and np.size(part) > 0


def _split(result, vectorized: bool = False):
    """The objective, the inequality values and the equality values that a function returned. Values that it
    leaves out are empty. None is refused, because a helper function without ``return`` gives it, and the
    design would then seem to have no constraints. Two single values after the objective are refused as well:
    ``return f, g1, g2`` would make the second inequality an equality."""
    parts = list(result) if isinstance(result, tuple) else [result]
    if not 1 <= len(parts) <= 3:
        raise ProblemError("the function must return f, (f, g) or (f, g, h)")
    if any(part is None for part in parts[1:]):
        raise ProblemError("the constraint values are missing (None); does the function that computes them end with "
                           "return? Write [] when there are none")
    if len(parts) == 3 and all(_is_single(part, vectorized) for part in parts[1:]):
        two, both = (("np.column_stack([g1, g2])", "g1[:, None], h1[:, None]") if vectorized
                     else ("[g1, g2]", "[g1], [h1]"))
        raise ProblemError(f"write the constraints of each kind together: return f, {two} for two inequalities, "
                           f"return f, {both} for an inequality and an equality")
    return parts + [()] * (3 - len(parts))


def _any_value(values, test: Callable) -> bool:
    """True when ``test`` holds for a value, also inside lists, tuples and arrays of Python objects."""
    if isinstance(values, np.ndarray) and values.dtype == object:
        values = values.ravel().tolist()
    if isinstance(values, (list, tuple)):
        return any(_any_value(v, test) for v in values)
    return test(values)


def real_values(values) -> np.ndarray:
    """The values as real numbers. A value with an imaginary part, such as (-1)**0.5 in Python, has no
    real result and becomes NaN, so that the design counts as a failed evaluation. None is refused,
    because it is what a function without ``return`` gives."""
    if _any_value(values, lambda v: v is None):
        raise ProblemError("a value is missing (None); does the function end with return?")
    values = np.asarray(values)
    if np.iscomplexobj(values):
        return np.where(values.imag == 0.0, values.real, np.nan)
    return np.asarray(values, dtype=float)


def constraint_values(values) -> np.ndarray:
    """The constraint values as numbers. A condition such as ``x[0] >= 1`` is refused, because its
    value True would count as 1 and mark a constraint that is met as violated."""
    if _any_value(values, lambda v: isinstance(v, bool) or getattr(v, "dtype", None) == bool):
        raise ProblemError("a constraint must be a number that is at most 0 when it is met, not True or False")
    return real_values(values)


def _objective(value) -> float:
    try:
        (number,) = real_values(value).reshape(-1)
    except ProblemError:
        raise
    except (TypeError, ValueError):
        pair = isinstance(value, list) and len(value) in (2, 3) and any(isinstance(part, (list, tuple)) for part in value)
        raise ProblemError("the objective must be a single number"
                           + ("; write return f, [g1, g2] without brackets around both" if pair else "")) from None
    return float(number)


def _row(values) -> np.ndarray:
    return np.atleast_1d(constraint_values(values)).reshape(-1)


def _columns(values, n: int) -> np.ndarray:
    arr = constraint_values(values)
    if arr.ndim == 1 and arr.size in (0, n):
        arr = arr.reshape(n, -1) if arr.size else np.empty((n, 0))
    if arr.ndim != 2 or arr.shape[0] != n:
        raise ProblemError("a vectorized function must return constraint arrays with one row per design")
    return arr


class FunctionProblem:
    """A problem evaluated by a Python function, with the interface of the built-in problems.

    name : shown in the interface and in the results.
    variables : one (name, lower, upper) or (name, lower, upper, unit) per design variable.
    function : called with one design (vector of length D). It returns f, or (f, g), or (f, g, h),
        where g holds all inequality values (satisfied when <= 0) and h all equality values
        (satisfied when |h| <= 0.0001). An empty list stands for no constraints of a kind. With
        ``vectorized=True`` it is called with an (n, D) array and returns f of shape (n,), g of shape
        (n, p) and h of shape (n, q). For a design that cannot be evaluated it can return
        ``float("nan")`` alone, also when the problem has constraints.
    outputs : optional function of one design returning rows (label, value, unit, reference) that
        the interface lists under the best design, for example quantities derived from it.
    reference : optional objective value to compare results with, for example a known optimum.
    description, notes : text shown with the problem; ``notes`` is one text or a list of texts.

    The function is called at the middle of the bounds when the problem is created, to count the
    constraints. Only when it fails there and returns no constraint values, up to FURTHER_DESIGNS other
    designs are tried.
    """

    def __init__(self, name: str, variables: Sequence[Sequence], function: Callable,
                 vectorized: bool = False, description: str = "",
                 outputs: Optional[Callable] = None, reference: Optional[float] = None,
                 category: str = "python", notes: Union[str, Sequence[str]] = ()):
        if not callable(function):
            raise ProblemError("function must be callable")
        rows = [tuple(v) for v in variables]
        if not rows:
            raise ProblemError("define at least one variable")
        if any(len(v) not in (3, 4) for v in rows):
            raise ProblemError("each variable is (name, lower, upper) or (name, lower, upper, unit)")
        names = [str(v[0]).strip() for v in rows]
        if any(not n for n in names) or len(set(names)) != len(names):
            raise ProblemError("variable names must be non-empty and different")
        try:
            lower = np.array([float(v[1]) for v in rows])
            upper = np.array([float(v[2]) for v in rows])
        except (TypeError, ValueError):
            raise ProblemError("variable bounds must be numbers") from None
        if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)) and np.all(lower < upper)):
            raise ProblemError("every variable needs finite bounds with lower < upper")
        if max(np.abs(lower).max(), np.abs(upper).max()) > LARGEST_BOUND:
            raise ProblemError("the bounds of a variable are too large")
        self.name = str(name).strip() or "Python problem"
        self.variable_names = names
        self.units = [str(v[3]) if len(v) == 4 else "" for v in rows]
        self.dimension = len(rows)
        self.lower = lower
        self.upper = upper
        self.description = str(description)
        self.notes = (notes,) if isinstance(notes, str) else tuple(str(n) for n in notes)
        self.category = str(category)
        self.reference = None if reference is None else float(reference)
        self._function = function
        self._vectorized = bool(vectorized)
        self._outputs = outputs
        self.n_ineq = self.n_eq = None
        self._count_constraints()

    def _count_constraints(self) -> None:
        """Set the numbers of constraints from the first design at which the function does not fail, or
        fails with constraint values. Zero when it fails without them at all designs that are tried."""
        middle = (self.lower + self.upper) / 2
        others = np.random.default_rng(0).random((FURTHER_DESIGNS, self.dimension)) - 0.5
        for design in (middle, *(middle + others * (self.upper - self.lower))):
            try:
                with np.errstate(all="ignore"):
                    f, g, h = self._call(design[None, :])
            except ProblemError:
                raise
            except Exception as exc:
                place = "at the middle of the bounds" if design is middle else "at a design inside the bounds"
                values = ", ".join(f"{n} = {v:.6g}" for n, v in zip(self.variable_names[:6], design))
                raise ProblemError(f"the function failed {place} ({values}{', ...' if self.dimension > 6 else ''}): "
                                   f"{type(exc).__name__}: {exc}{error_line(exc, self._function)}") from exc
            if np.isfinite(f[0]) or g.size or h.size:
                break
        self.n_ineq, self.n_eq = g.shape[1], h.shape[1]

    def _complete(self, failed: bool, g: np.ndarray, h: np.ndarray, rows: tuple):
        """The constraint values of one design or of a batch, after a check of their number. A failed
        evaluation without constraint values receives undefined ones."""
        if self.n_ineq is None or (g.shape[-1], h.shape[-1]) == (self.n_ineq, self.n_eq):
            return g, h
        if failed and not g.size and not h.size:
            return np.full((*rows, self.n_ineq), np.nan), np.full((*rows, self.n_eq), np.nan)
        raise ProblemError(f"the function returned {g.shape[-1]} inequality and {h.shape[-1]} equality values for a "
                           f"design and {self.n_ineq} and {self.n_eq} for the first one; return the same numbers for "
                           'every design, for example float("nan"), [0.0] for a design that fails')

    def _call(self, batch: np.ndarray):
        n = batch.shape[0]
        if self._vectorized:
            f, g, h = _split(self._function(batch.copy()), vectorized=True)
            f = real_values(f).reshape(-1)
            if f.shape != (n,):
                raise ProblemError("the function must return one objective value per design")
            g, h = self._complete(not np.isfinite(f).any(), _columns(g, n), _columns(h, n), (n,))
            return f, g, h
        rows = []
        for design in batch:
            f, g, h = _split(self._function(design.copy()))
            f = _objective(f)
            rows.append((f, *self._complete(not np.isfinite(f), _row(g), _row(h), ())))
        return (np.array([f for f, _, _ in rows]), np.array([g for _, g, _ in rows]).reshape(n, -1),
                np.array([h for _, _, h in rows]).reshape(n, -1))

    def evaluate(self, x) -> Evaluation:
        """Evaluate one design (vector of length D) or a batch of designs ((n, D) array)."""
        arr = np.asarray(x, dtype=float)
        batch = arr[None, :] if arr.ndim == 1 else arr
        if batch.ndim != 2 or batch.shape[1] != self.dimension:
            raise ValueError(f"expected designs with {self.dimension} variables")
        with np.errstate(all="ignore"):
            f, g, h = self._call(batch)
        if arr.ndim == 1:
            return Evaluation(f[0], g[0], h[0])
        return Evaluation(f, g, h)

    def derived(self, x) -> List[dict]:
        """Rows {label, value, unit, reference} for one design, from the ``outputs`` function."""
        if self._outputs is None:
            return []
        rows = []
        for item in self._outputs(np.asarray(x, dtype=float).copy()):
            item = tuple(item) + (None,) * (4 - len(tuple(item)))
            label, value, unit, reference = item[:4]
            rows.append({"label": str(label), "value": float(value), "unit": str(unit or ""),
                         "reference": None if reference is None else float(reference)})
        return rows

    def constraint_labels(self) -> List[str]:
        return [f"g{i + 1}" for i in range(self.n_ineq)] + [f"h{j + 1}" for j in range(self.n_eq)]


def load_problem_file(path) -> List[object]:
    """Load the problems defined in a Python file.

    The file defines ``PROBLEMS`` (a list of problems) or ``problem`` (one problem). A problem is a
    ``FunctionProblem`` or any object with ``name``, ``dimension``, ``lower``, ``upper`` and
    ``evaluate``. The folder of the file is added to the import path, so the file can import
    modules stored next to it.
    """
    file = Path(path).expanduser().resolve()
    if not file.is_file():
        raise ProblemError(f"problem file not found: {file}")
    folder = str(file.parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location(f"clonalopt_problems_{next(_counter)}", file)
    if spec is None or spec.loader is None:
        raise ProblemError(f"the name of a problem file must end with .py, and this file is named {file.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except (Exception, SystemExit) as exc:
        sys.modules.pop(spec.name, None)
        message = str(exc) if isinstance(exc, ProblemError) else f"{type(exc).__name__}: {exc}"
        raise ProblemError(message + ("" if f" of {file.name})" in message else error_line(exc, file))) from exc
    problems = getattr(module, "PROBLEMS", None)
    if problems is None and hasattr(module, "problem"):
        problems = [module.problem]
    if hasattr(problems, "evaluate"):
        problems = [problems]
    if problems is None or isinstance(problems, (list, tuple)) and not problems:
        raise ProblemError(f"{file.name} defines no problems; set PROBLEMS = [...] or problem = ...")
    if not isinstance(problems, (list, tuple)):
        raise ProblemError("PROBLEMS must be a list of problems, for example [FunctionProblem(name, variables, function)]")
    for p in problems:
        missing = [a for a in ("name", "dimension", "lower", "upper", "evaluate") if not hasattr(p, a)]
        if missing:
            raise ProblemError(f"a problem in {file.name} lacks: {', '.join(missing)}")
    return list(problems)
