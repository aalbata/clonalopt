# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Problems defined by the user as formulas.

A problem consists of variables (name, lower bound, upper bound, optional unit), an objective
expression to minimize and constraints written as comparisons, for example
``x1 + 2*x2 <= 10``, ``x1*x2 >= 3`` or ``x1 - x2 = 0``. An inequality ``a <= b`` becomes
g = a - b <= 0, ``a >= b`` becomes g = b - a <= 0 and an equality ``a = b`` becomes h = a - b = 0,
satisfied when |h| <= 1e-4. Strict comparisons are treated as non-strict.

Expressions may use numbers, the variable names, the constants pi and e, the operators
+ - * / ** % (``^`` is read as a power) and the functions in FUNCTIONS. The signs of printed formulas
in SIGNS, such as the minus sign or "less than or equal to", are read like those of the keyboard. Each
expression is parsed into a tree of these operations and evaluated with NumPy on a whole batch of
designs; no part of it is executed as Python code.
"""

from __future__ import annotations

import ast
import keyword
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np

from rwcop.core import Evaluation, matlab_round

__all__ = ["CONSTANTS", "CustomProblem", "ExpressionError", "FUNCTIONS", "Variable",
           "compile_constraint", "compile_expression"]


def _min(*args):
    out = args[0]
    for a in args[1:]:
        out = np.minimum(out, a)
    return out


def _max(*args):
    out = args[0]
    for a in args[1:]:
        out = np.maximum(out, a)
    return out


FUNCTIONS: Dict[str, tuple] = {
    # name: (function, smallest number of arguments, largest number of arguments)
    "sin": (np.sin, 1, 1), "cos": (np.cos, 1, 1), "tan": (np.tan, 1, 1),
    "asin": (np.arcsin, 1, 1), "acos": (np.arccos, 1, 1), "atan": (np.arctan, 1, 1),
    "atan2": (np.arctan2, 2, 2), "sinh": (np.sinh, 1, 1), "cosh": (np.cosh, 1, 1),
    "tanh": (np.tanh, 1, 1), "exp": (np.exp, 1, 1), "log": (np.log, 1, 1),
    "log10": (np.log10, 1, 1), "log2": (np.log2, 1, 1), "sqrt": (np.sqrt, 1, 1),
    "abs": (np.abs, 1, 1), "floor": (np.floor, 1, 1), "ceil": (np.ceil, 1, 1),
    "round": (matlab_round, 1, 1), "min": (_min, 2, 32), "max": (_max, 2, 32),
}
"""Functions allowed in expressions; ``round`` rounds halves away from zero."""

CONSTANTS = {"pi": math.pi, "e": math.e}

_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
           ast.Pow: np.power, ast.Mod: np.mod}
_UNARY = {ast.UAdd: lambda a: +a, ast.USub: np.negative}
SIGNS = {"^": "**", "=": "==", "\u2264": "<=", "\u2265": ">=", "\u2212": "-", "\u2013": "-", "\u00d7": "*", "\u00b7": "*",
         "\u22c5": "*", "\u2217": "*", "\u00f7": "/"}
"""Signs that Python writes in another way. A single ``=`` marks an equality constraint."""

_SIGN = re.compile(r"(?<![<>=!])=(?!=)|[" + re.escape("".join(s for s in SIGNS if s != "=")) + "]")
_MISSING = "an operator such as * is missing"
_HINTS = {"invalid syntax": "a number, a name or a sign is missing or misplaced here",
          "invalid decimal literal": "a product needs the sign *, as in 2*x",
          "invalid syntax. Perhaps you forgot a comma?": _MISSING}
"""Clearer words for messages of the Python parser."""

_NOT_ALLOWED = {"\u00b2": "write ^2", "\u00b3": "write ^3", "\u221a": "write sqrt(x)", "\u00b0": "angles are in radians",
                "#": "", "$": "", "?": "", ";": ""}
"""Signs that cannot be used in a formula, with what to write instead."""

_NAMES = {"IfExp": "a condition (if)", "BoolOp": "a condition (and, or)", "Subscript": "an index in square brackets",
          "Attribute": "a point after a name", "List": "a list in square brackets", "Dict": "a pair of braces",
          "Set": "a pair of braces", "Lambda": "the word lambda", "FloorDiv": "//", "MatMult": "@", "LShift": "<<",
          "RShift": ">>", "BitOr": "|", "BitAnd": "&", "Not": "not", "Invert": "~"}
"""Words for the parts of an expression of Python that a formula cannot have."""

_TOO_DEEP = "the formula is nested too deeply; divide a very long sum into groups with parentheses"
_COMMA = "a comma is only allowed between the arguments of a function; write decimal numbers with a point"
_COMPARISONS = "use <=, >= or = in a constraint"
_SPACE = re.compile("[\\s\u200b\u2060\ufeff]")
"""Spaces of all kinds, also those without a width, which copied formulas can contain."""
_MOST_SIGNS = 20_000

EQUALITY_TOLERANCE = 1e-4
LARGEST_BOUND = 1e300


class ExpressionError(ValueError):
    """An expression that cannot be read; the message says what is wrong and where."""


@dataclass(frozen=True)
class Variable:
    name: str
    lower: float
    upper: float
    unit: str = ""


def _describe(node) -> str:
    return _NAMES.get(type(node).__name__, type(node).__name__)


def _reason(message: str, text: str) -> str:
    """What to correct in a formula that the Python parser cannot read."""
    if message == "invalid syntax":
        names = "|".join(FUNCTIONS)
        call = re.search(rf"\b({names})\s+([A-Za-z0-9_.]+)", text)
        if call:
            return f"a function needs parentheses, as in {call.group(1)}({call.group(2)})"
        for left, right in re.findall(r"((?<![\w.])[\w.]+(?![\w.])|\))(?=\s+([\w.]+|\())", text):
            if not keyword.iskeyword(left) and not keyword.iskeyword(right):
                return f"{_MISSING} between {left} and {right}; units cannot be part of a formula"
    return _HINTS.get(message, message)


def _compile_node(node, index: Dict[str, int], text: str) -> Callable[[np.ndarray], object]:
    if isinstance(node, ast.Expression):
        return _compile_node(node.body, index, text)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError(f"only numbers are allowed as constants, found {node.value!r}")
        try:
            value = float(node.value)
        except OverflowError:
            raise ExpressionError("a number in the expression is too large") from None
        return lambda X: value
    if isinstance(node, ast.Name):
        if node.id in index:
            j = index[node.id]
            return lambda X: X[:, j]
        if node.id in CONSTANTS:
            value = CONSTANTS[node.id]
            return lambda X: value
        if node.id in FUNCTIONS:
            raise ExpressionError(f"{node.id} is a function and needs parentheses, as in {node.id}(x)")
        raise ExpressionError(f"unknown name {node.id!r}; the variables are {', '.join(index) or 'none'}")
    if isinstance(node, ast.BinOp):
        # In a sum or product of many terms everything before the last sign is the left side. A loop
        # follows it, so that the number of terms is not limited by the depth of nested calls.
        steps = []
        while isinstance(node, ast.BinOp):
            op = _BINARY.get(type(node.op))
            if op is None:
                raise ExpressionError(f"the operator {_describe(node.op)} is not allowed")
            steps.append((op, _compile_node(node.right, index, text)))
            node = node.left
        first = _compile_node(node, index, text)
        steps.reverse()

        def chain(X):
            value = first(X)
            for operation, right in steps:
                value = operation(value, right(X))
            return value
        return chain
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise ExpressionError(f"the operator {_describe(node.op)} is not allowed")
        operand = _compile_node(node.operand, index, text)
        return lambda X: op(operand(X))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            raise ExpressionError(f"write the function without a point, for example {node.func.attr}(x)")
        if not isinstance(node.func, ast.Name) or node.func.id in index or node.func.id in CONSTANTS:
            raise ExpressionError(f"{_MISSING} before a parenthesis")
        if node.func.id not in FUNCTIONS:
            raise ExpressionError(f"{node.func.id} is not an allowed function; allowed: {', '.join(sorted(FUNCTIONS))}")
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            raise ExpressionError(f"{node.func.id} takes plain arguments only")
        func, low, high = FUNCTIONS[node.func.id]
        if not low <= len(node.args) <= high:
            expected = str(low) if low == high else f"{low} to {high}"
            raise ExpressionError(f"{node.func.id} takes {expected} argument(s), got {len(node.args)}")
        args = [_compile_node(a, index, text) for a in node.args]
        return lambda X: func(*(a(X) for a in args))
    if isinstance(node, ast.Compare):
        raise ExpressionError("a comparison (<=, >=, =) is only allowed once, in a constraint")
    if isinstance(node, ast.Tuple):
        raise ExpressionError(_COMMA)
    raise ExpressionError(f"{_describe(node)} is not allowed in an expression")


def _parse(text: str, what: str = "expression"):
    """The tree of a formula, in which ``^`` is a power and ``=`` a comparison."""
    text = _SPACE.sub(" ", text) if isinstance(text, str) else ""
    if not text.strip():
        raise ExpressionError(f"the {what} is empty")
    for sign, instead in _NOT_ALLOWED.items():
        if sign in text:
            raise ExpressionError(f"cannot read the {what} at character {text.index(sign) + 1}: the sign {sign} is not "
                                  f"allowed{'; ' if instead else ''}{instead}")
    reversed_sign = re.search(r"=\s*[<>]", text)
    if reversed_sign:
        raise ExpressionError(f"cannot read the {what} at character {reversed_sign.start() + 1}: write <= or >=, "
                              "with the sign = at the end")
    if re.search(r"<\s*>", text):
        raise ExpressionError(_COMPARISONS)
    if len(re.findall(r"[^\w\s]", text)) > _MOST_SIGNS:  # a longer sum can end Python 3.10 without an error message
        raise ExpressionError(f"the {what} has more than {_MOST_SIGNS:,} signs; write the problem as a Python function")
    source = _SIGN.sub(lambda sign: SIGNS[sign.group()], text)
    try:
        return ast.parse(source.strip(), mode="eval")
    except SyntaxError as exc:
        where = " at its end"
        if exc.offset:
            position = exc.offset - 1 + len(source) - len(source.lstrip())
            for sign in _SIGN.finditer(text):
                if sign.start() < position:
                    position -= len(SIGNS[sign.group()]) - 1
            if position < len(text.rstrip()):
                where = f" at character {position + 1}"
        raise ExpressionError(f"cannot read the {what}{where}: {_reason(exc.msg, text)}") from None
    except (RecursionError, MemoryError):
        raise ExpressionError(_TOO_DEEP) from None
    except ValueError:  # Python 3.10 and 3.11 report a null character in this way
        raise ExpressionError(f"cannot read the {what}: it contains a character that is not allowed") from None


def _compile(node, variables: Sequence[str], text: str) -> Callable[[np.ndarray], object]:
    index = {_normal(name): j for j, name in enumerate(variables)}
    try:
        return _compile_node(node, index, text)
    except RecursionError:
        raise ExpressionError(_TOO_DEEP) from None


def _normal(name: str) -> str:
    """The form in which Python reads a name; the micro sign, for example, becomes the Greek mu."""
    return unicodedata.normalize("NFKC", name)


def _batch_function(fn, text):
    def evaluate(X: np.ndarray) -> np.ndarray:
        value = np.asarray(fn(X), dtype=float)
        return np.broadcast_to(value, (X.shape[0],)).astype(float, copy=True)
    evaluate.text = text
    return evaluate


def compile_expression(text: str, variables: Sequence[str]) -> Callable[[np.ndarray], np.ndarray]:
    """Compile an expression of the variables into a function of an (n, D) batch returning (n,)."""
    return _batch_function(_compile(_parse(text), variables, text), text)


def compile_constraint(text: str, variables: Sequence[str]):
    """Compile a constraint written as a comparison.

    Returns ("ineq", g) with g(X) <= 0 required, or ("eq", h) with h(X) = 0 required.
    """
    body = _parse(text, "constraint").body
    if isinstance(body, ast.Tuple):
        raise ExpressionError(_COMMA)
    if not isinstance(body, ast.Compare) or len(body.ops) != 1:
        raise ExpressionError("write a constraint as one comparison, for example x1 + x2 <= 10")
    left = _compile(body.left, variables, text)
    right = _compile(body.comparators[0], variables, text)
    op = body.ops[0]
    if isinstance(op, (ast.LtE, ast.Lt)):
        return "ineq", _batch_function(lambda X: np.subtract(left(X), right(X)), text)
    if isinstance(op, (ast.GtE, ast.Gt)):
        return "ineq", _batch_function(lambda X: np.subtract(right(X), left(X)), text)
    if isinstance(op, ast.Eq):
        return "eq", _batch_function(lambda X: np.subtract(left(X), right(X)), text)
    raise ExpressionError(_COMPARISONS)


def _formula(what: str, compile_text: Callable, text: str, variables: Sequence[str]):
    """A compiled formula of a problem. The message of an error begins with the name of the formula."""
    try:
        return compile_text(text, variables)
    except ExpressionError as exc:
        raise ExpressionError(f"{what}: {exc}") from None


def _bound(variable: dict, which: str) -> float:
    """A bound of a variable in a problem description, given as a number or as text."""
    value = variable.get(which)
    try:
        if isinstance(value, bool):
            raise ValueError
        return float(value)
    except (TypeError, ValueError):
        name = str(variable.get("name", "")).strip() or "a variable"
        if value is None or not str(value).strip():
            raise ExpressionError(f"the {which} bound of {name} is missing") from None
        point = "; write decimal numbers with a point, for example 0.5" if "," in str(value) else ""
        raise ExpressionError(f"the {which} bound of {name} is not a number: {value}{point}") from None


def _check_name(name) -> str:
    if not isinstance(name, str) or not name.isidentifier():
        raise ExpressionError(f"{name!r} is not a valid variable name; use letters, digits and _")
    name = _normal(name)
    if keyword.iskeyword(name):
        raise ExpressionError(f"{name!r} is a word of the Python language; choose another name, for example {name}_1")
    if name in FUNCTIONS or name in CONSTANTS:
        raise ExpressionError(f"{name!r} is reserved for a function or constant")
    return name


class CustomProblem:
    """A problem built from formulas, with the evaluation interface of the built-in problems."""

    def __init__(self, name: str, variables: Sequence[Variable], objective: str,
                 constraints: Sequence[str] = ()):
        if not variables:
            raise ExpressionError("define at least one variable")
        names = [_check_name(v.name) for v in variables]
        if len(set(names)) != len(names):
            raise ExpressionError("variable names must be different")
        lower = np.array([float(v.lower) for v in variables])
        upper = np.array([float(v.upper) for v in variables])
        for v, lo, hi in zip(variables, lower, upper):
            if not (np.isfinite(lo) and np.isfinite(hi)) or not lo < hi:
                raise ExpressionError(f"the bounds of {v.name} must be finite with lower < upper")
            if max(abs(lo), abs(hi)) > LARGEST_BOUND:
                raise ExpressionError(f"the bounds of {v.name} are too large")
        self.name = str(name or "Custom problem")
        self.variables = list(variables)
        self.variable_names = names
        self.units = [v.unit for v in variables]
        self.dimension = len(names)
        self.lower = lower
        self.upper = upper
        self.objective_text = objective
        self.constraint_texts = list(constraints)
        self._objective = _formula("objective", compile_expression, objective, names)
        self._ineq, self._eq = [], []
        self.ineq_texts, self.eq_texts = [], []
        for number, text in enumerate(self.constraint_texts, 1):
            shown = text if len(text) <= 40 else text[:37] + "..."
            kind, fn = _formula(f"constraint {number} ({shown})", compile_constraint, text, names)
            (self._ineq if kind == "ineq" else self._eq).append(fn)
            (self.ineq_texts if kind == "ineq" else self.eq_texts).append(text)
        self.n_ineq = len(self._ineq)
        self.n_eq = len(self._eq)

    def evaluate(self, x) -> Evaluation:
        arr = np.asarray(x, dtype=float)
        batch = arr[None, :] if arr.ndim == 1 else arr
        if batch.ndim != 2 or batch.shape[1] != self.dimension:
            raise ValueError(f"expected designs with {self.dimension} variables")
        n = batch.shape[0]
        with np.errstate(all="ignore"):
            f = self._objective(batch)
            g = np.column_stack([fn(batch) for fn in self._ineq]) if self._ineq else np.empty((n, 0))
            h = np.column_stack([fn(batch) for fn in self._eq]) if self._eq else np.empty((n, 0))
        if arr.ndim == 1:
            return Evaluation(f[0], g[0], h[0])
        return Evaluation(f, g, h)

    @classmethod
    def from_dict(cls, spec: dict) -> "CustomProblem":
        """Build a problem from {"name", "variables": [{"name", "lower", "upper", "unit"}],
        "objective", "constraints": [text, ...]}."""
        if not isinstance(spec, dict):
            raise ExpressionError("the problem description must be an object")
        rows = spec.get("variables") or []
        if not isinstance(rows, (list, tuple)) or not all(isinstance(v, dict) for v in rows):
            raise ExpressionError("every variable needs a name and numeric lower and upper bounds")
        variables = [Variable(str(v.get("name", "")).strip(), _bound(v, "lower"), _bound(v, "upper"),
                              str(v.get("unit", "") or "")) for v in rows]
        constraints = spec.get("constraints") or []
        if not isinstance(constraints, (list, tuple)):
            raise ExpressionError("the constraints must be a list of texts")
        constraints = [str(c).strip() for c in constraints if str(c).strip()]
        return cls(spec.get("name", ""), variables, str(spec.get("objective", "")), constraints)

    def to_dict(self) -> dict:
        return {"name": self.name,
                "variables": [{"name": v.name, "lower": float(v.lower), "upper": float(v.upper),
                               "unit": v.unit} for v in self.variables],
                "objective": self.objective_text, "constraints": list(self.constraint_texts)}

    def constraint_labels(self) -> List[str]:
        return list(self.ineq_texts) + list(self.eq_texts)

    def unused_variables(self) -> List[str]:
        """Names of the variables that no formula contains."""
        used = {node.id for text in (self.objective_text, *self.constraint_texts)
                for node in ast.walk(_parse(text)) if isinstance(node, ast.Name)}
        return [name for name in self.variable_names if name not in used]
