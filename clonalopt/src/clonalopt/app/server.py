# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Local browser interface.

A small HTTP server bound to 127.0.0.1 serves the page and runs optimization jobs in a background
thread. Problems, settings and results stay on this computer; nothing is sent elsewhere. Requests
that a page of another web site sends to the server are refused.

Start it with ``python -m clonalopt`` (or the ``clonalopt`` command); the page opens in the
default browser. ``--problems my_file.py`` adds the problems defined in a Python file.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

import rwcop
from rwcop.official_data import PROBLEMS_WITH_TABLES, DataUnavailable, ensure_tables, tables_installed

from .. import __version__, rc_ladder
from ..algorithm import Settings
from ..custom import CustomProblem, ExpressionError
from ..environment import environment
from ..examples import EXAMPLES
from ..function_problem import ProblemError, error_line, load_problem_file
from ..references import reference_value, relative_gap
from ..run import StopRequested, checked_problem, optimize

MAX_BUDGET = 2_000_000
MAX_RUNS = 50
MAX_BODY = 1_000_000
MAX_JOBS = 20
HISTORY_POINTS = 400
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".png": "image/png",
                 ".svg": "image/svg+xml", ".pdf": "application/pdf", ".json": "application/json"}

EXTRA_PROBLEMS: Dict[str, object] = {}
"""Worked examples (keys EX01, ...) and problems loaded from Python files (keys PY01, ...)."""


class RequestError(ValueError):
    """A request that cannot be served. The page shows the message."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _whole(value, what: str) -> int:
    """A whole number of a request, given as a number or as text."""
    try:
        number = int(value)
        if isinstance(value, bool) or (not isinstance(value, str) and number != value):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise RequestError(f"{what} must be a whole number") from None
    return number


def _number(value, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        number = float("nan")
    if isinstance(value, bool) or not np.isfinite(number):
        comma = "; write decimal numbers with a point, for example 0.5" if "," in str(value) else ""
        raise RequestError(f"{what} must be a number{comma}")
    return number


# The settings that the page offers: the name that the page shows and the kind of number
SETTING_FIELDS = {"population": ("Antibodies N", _whole), "clone_factor": ("Clone factor \u03b2", _number),
                  "decay": ("Decay \u03c1", _number), "newcomer_share": ("Newcomer share d/N", _number),
                  "target_success": ("Target success share", _number), "step_factor": ("Step factor c", _number),
                  "repair_steps": ("Repair steps", _whole)}


def _finite(x) -> Optional[float]:
    x = float(x)
    return x if np.isfinite(x) else None


def register_problem(problem, prefix: str = "PY") -> str:
    """Add a problem to the interface and return its key."""
    try:
        _counts(problem)
    except (Exception, SystemExit) as exc:
        raise ProblemError(f"the problem {problem.name} cannot be evaluated at the middle of its bounds: "
                           f"{type(exc).__name__}: {exc}") from exc
    key = f"{prefix}{1 + sum(k.startswith(prefix) for k in EXTRA_PROBLEMS):02d}"
    EXTRA_PROBLEMS[key] = problem
    return key


def _counts(problem):
    """Number of inequality and equality constraints. A problem that does not state them is evaluated
    once at the middle of its bounds, and the numbers are stored with it."""
    n_ineq, n_eq = getattr(problem, "n_ineq", None), getattr(problem, "n_eq", None)
    if n_ineq is None or n_eq is None:
        lower = np.asarray(problem.lower, dtype=float)
        upper = np.asarray(problem.upper, dtype=float)
        e = checked_problem(problem).evaluate((lower + upper)[None, :] / 2)
        n_ineq, n_eq = e.g.shape[1], e.h.shape[1]
        try:
            problem.n_ineq, problem.n_eq = n_ineq, n_eq
        except AttributeError:  # an object without room for them is evaluated again when needed
            pass
    return int(n_ineq), int(n_eq)


def describe_problem(problem, kind: str, key: str = "") -> dict:
    """What the page needs to know about a problem."""
    dimension = int(problem.dimension)
    if kind == "builtin":
        n_ineq, n_eq = problem.n_ineq, problem.n_eq
        names = [f"x{i + 1}" for i in range(dimension)]
        units = [""] * dimension
        labels = [f"g{i + 1}" for i in range(n_ineq)] + [f"h{j + 1}" for j in range(n_eq)]
        extra = {"key": problem.id, "id": problem.id, "number": problem.number,
                 "category": problem.category, "best_known": reference_value(problem),
                 "official_budget": problem.max_evaluations, "notes": list(problem.notes),
                 "description": "", "needs_tables": problem.number in PROBLEMS_WITH_TABLES}
    elif kind == "python":
        n_ineq, n_eq = _counts(problem)
        names = list(getattr(problem, "variable_names", None) or [f"x{i + 1}" for i in range(dimension)])
        units = list(getattr(problem, "units", None) or [""] * dimension)
        labels = [f"g{i + 1}" for i in range(n_ineq)] + [f"h{j + 1}" for j in range(n_eq)]
        extra = {"key": key, "id": key, "category": str(getattr(problem, "category", "python")),
                 "best_known": getattr(problem, "reference", None), "official_budget": None,
                 "notes": [str(n) for n in getattr(problem, "notes", ())],
                 "description": str(getattr(problem, "description", ""))}
    else:
        n_ineq, n_eq = problem.n_ineq, problem.n_eq
        names, units, labels = problem.variable_names, problem.units, problem.constraint_labels()
        extra = {"key": "custom", "id": "custom", "category": "custom", "best_known": None,
                 "official_budget": None, "notes": [], "description": "", "spec": problem.to_dict()}
    return {"kind": kind, "name": str(problem.name), "dimension": dimension, "variables": names,
            "units": units, "lower": [float(t) for t in problem.lower],
            "upper": [float(t) for t in problem.upper], "n_ineq": int(n_ineq), "n_eq": int(n_eq),
            "constraint_labels": labels, "needs_tables": False, **extra}


def problem_catalog() -> List[dict]:
    """Built-in problems followed by the worked examples and the problems loaded from files."""
    keep = ("key", "kind", "id", "name", "category", "dimension", "n_ineq", "n_eq", "best_known",
            "official_budget", "notes", "description", "needs_tables")
    entries = [describe_problem(p, "builtin") for p in rwcop.all_problems()]
    entries += [describe_problem(p, "python", key) for key, p in EXTRA_PROBLEMS.items()]
    return [{k: e[k] for k in keep} for e in entries]


def build_problem(desc):
    """The problem named in a request: (problem, kind, key)."""
    if not isinstance(desc, dict):
        raise RequestError("choose a problem first")
    kind = desc.get("kind")
    if kind == "builtin":
        try:
            problem = rwcop.get_problem(desc["key"] if "key" in desc else int(desc.get("number")))
        except (KeyError, TypeError, ValueError):
            raise RequestError("unknown built-in problem") from None
        return problem, "builtin", problem.id
    if kind == "python":
        key = desc.get("key")
        if not isinstance(key, str) or key not in EXTRA_PROBLEMS:
            raise RequestError("unknown problem")
        return EXTRA_PROBLEMS[key], "python", key
    if kind == "custom":
        try:
            return CustomProblem.from_dict(desc.get("spec")), "custom", "custom"
        except ExpressionError as exc:
            raise RequestError(str(exc)) from None
    raise RequestError("choose a built-in problem or define your own")


def build_settings(raw: Optional[dict]) -> Settings:
    values = {}
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise RequestError("the settings must be a JSON object")
    for key, (label, cast) in SETTING_FIELDS.items():
        if raw.get(key) not in (None, ""):
            values[key] = cast(raw[key], label)
    if "adaptive" in raw:
        if not isinstance(raw["adaptive"], bool):
            raise RequestError("adaptive must be true or false")
        values["adaptive"] = raw["adaptive"]
    try:
        return Settings(**values)
    except ValueError as exc:
        name, rest = str(exc).split(" ", 1)
        raise RequestError(f"{SETTING_FIELDS[name][0] if name in SETTING_FIELDS else name} {rest}") from None


def check_custom(spec) -> dict:
    """Validate a problem typed as formulas and try it on three designs."""
    try:
        problem = CustomProblem.from_dict(spec)
    except ExpressionError as exc:
        return {"ok": False, "error": str(exc)}
    lo, hi = problem.lower, problem.upper
    trial = np.vstack([(lo + hi) / 2, lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)])
    try:
        e = problem.evaluate(trial)
    except Exception as exc:  # reported to the user
        return {"ok": False, "error": f"evaluation failed: {exc}"}
    warnings = []
    unused = problem.unused_variables()
    if unused:
        one = len(unused) == 1
        warnings.append(f"the variable{'' if one else 's'} {', '.join(unused)} {'appears' if one else 'appear'} in no "
                        f"formula, so {'its value has' if one else 'their values have'} no meaning")
    if any(re.search(r"\d,\d", text) for text in (problem.objective_text, *problem.constraint_texts)):
        warnings.append("a comma between two digits, as in 0,5, separates two arguments of a function; "
                        "write decimal numbers with a point, as in 0.5")
    failed = "such designs count as failed evaluations and are never reported as feasible"
    if not np.all(np.isfinite(e.f)):
        warnings.append("the objective is not a finite number at some trial designs, for example after "
                        f"a division by zero; {failed}")
    if (e.g.size and not np.all(np.isfinite(e.g))) or (e.h.size and not np.all(np.isfinite(e.h))):
        warnings.append(f"some constraint values are not finite numbers at the trial designs; {failed}")
    return {"ok": True, "dimension": problem.dimension, "n_ineq": problem.n_ineq,
            "n_eq": problem.n_eq, "warnings": warnings}


def thin(history: list, points: int = HISTORY_POINTS) -> list:
    if len(history) <= points:
        return history
    idx = np.unique(np.linspace(0, len(history) - 1, points).round().astype(int))
    return [history[i] for i in idx]


def different(names: List[str]) -> List[str]:
    """Column names without repetition. A name that is in use already receives a number, as in ``seed (2)``."""
    out: List[str] = []
    for name in names:
        number, column = 2, name
        while column in out:
            number, column = number + 1, f"{name} ({number})"
        out.append(column)
    return out


def ordered(results: List[dict]) -> List[dict]:
    """Runs from best to worst under the feasibility rules."""
    return sorted(results, key=lambda r: (r["violation"], r["f"] if np.isfinite(r["f"]) else np.inf))


def summarize(results: List[dict]) -> dict:
    if not results:
        return {"runs": 0}
    ranked = ordered(results)
    pick = {"best": ranked[0], "median": ranked[(len(ranked) - 1) // 2], "worst": ranked[-1]}
    out = {"runs": len(results), "feasible": sum(r["feasible"] for r in results),
           "failed": sum(r["status"] == "failed" for r in results),
           "seconds": float(np.mean([r["seconds"] for r in results]))}
    for name, r in pick.items():
        out[name] = {"f": _finite(r["f"]), "violation": float(r["violation"]),
                     "feasible": r["feasible"], "status": r["status"], "seed": r["seed"],
                     "gap": r.get("gap")}
    return out


class Job:
    def __init__(self, problem, kind: str, key: str, settings: Settings, budget: int, seeds: List[int]):
        self.id = uuid.uuid4().hex[:12]
        self.problem = problem
        self.settings = settings
        self.budget = budget
        self.seeds = seeds
        self.status = "running"
        self.error = ""
        self.note = ""
        self.results: List[dict] = []
        self.current: Optional[dict] = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.created = time.time()
        self.description = describe_problem(problem, kind, key)
        self.reference = self.description["best_known"]

    def run(self) -> None:
        try:
            if self.description["needs_tables"] and not tables_installed():
                self.note = "Downloading the official data tables."
                ensure_tables(self.stop_event.is_set)
                self.note = ""
            for run_index, seed in enumerate(self.seeds):
                if self.stop_event.is_set():
                    break
                current = {"run": run_index, "seed": seed, "evaluations": 0, "history": []}
                with self.lock:
                    self.current = current

                def on_generation(info, used, current=current):
                    with self.lock:
                        current["evaluations"] = used
                        current["history"].append([used, _finite(info.best_f), float(info.best_violation)])

                res = optimize(self.problem, self.budget, self.settings, seed,
                               on_generation=on_generation, should_stop=self.stop_event.is_set)
                record = res.to_dict()
                record["run"] = run_index
                if self.reference is not None and res.feasible:
                    record["gap"] = relative_gap(res.f, self.reference)
                derived = getattr(self.problem, "derived", None)
                if callable(derived) and res.status != "failed":
                    try:
                        record["derived"] = derived(res.x)
                    except (Exception, SystemExit) as exc:  # shown to the user; the run is kept
                        record["derived_error"] = f"{type(exc).__name__}: {exc}"
                with self.lock:
                    self.results.append(record)
                    self.current = None
            with self.lock:
                self.status = "stopped" if self.stop_event.is_set() else "done"
        except StopRequested:  # before the first evaluation of a run
            with self.lock:
                self.status, self.current = "stopped", None
        except BaseException as exc:  # shown to the user, also when a simulation calls sys.exit
            with self.lock:
                self.status, self.current, self.note = "error", None, ""
                if isinstance(exc, DataUnavailable) and self.stop_event.is_set():
                    self.status = "stopped"
                    return
                place = error_line(exc, getattr(self.problem, "_function", None))
                self.error = str(exc) if isinstance(exc, (DataUnavailable, ProblemError)) else f"{type(exc).__name__}: {exc}{place}"

    def snapshot(self) -> dict:
        with self.lock:
            results = [dict(r, history=thin(r["history"]), generations=[]) for r in self.results]
            current = None
            if self.current is not None:
                current = dict(self.current, history=thin(list(self.current["history"])))
            return {"id": self.id, "status": self.status, "error": self.error, "note": self.note,
                    "problem": self.description, "budget": self.budget, "seeds": self.seeds,
                    "settings": self.settings.as_dict(), "runs_total": len(self.seeds),
                    "runs_done": len(self.results), "current": current, "results": results,
                    "summary": summarize(self.results)}

    def export(self, fmt: str):
        with self.lock:
            results = [dict(r) for r in self.results]
        builtin = self.description["kind"] == "builtin"
        base = re.sub(r"[^A-Za-z0-9-]+", "_", self.description["id" if builtin else "name"]).strip("_")[:60] or "problem"
        if fmt == "json":
            body = {"tool": "clonalopt", "version": __version__, "environment": environment(),
                    "problem": self.description, "budget": self.budget,
                    "settings": self.settings.as_dict(), "results": results}
            return (json.dumps(_sanitize(body), indent=2, default=_json_default).encode("utf-8"), "application/json",
                    f"clonalopt_{base}_results.json")
        buf = io.StringIO()
        writer = csv.writer(buf)
        if fmt == "csv":
            writer.writerow(different(["run", "seed", "status", "feasible", "objective", "mean_violation",
                                       "evaluations", "failed_evaluations", "seconds", "evaluation_seconds"]
                                      + self.description["variables"] + self.description["constraint_labels"]))
            for r in results:
                writer.writerow([r["run"], r["seed"], r["status"], r["feasible"], repr(r["f"]),
                                 repr(r["violation"]), r["evaluations"], r["failed_evaluations"],
                                 f"{r['seconds']:.3f}", f"{r['evaluation_seconds']:.3f}"]
                                + [repr(v) for v in r["x"]] + [repr(v) for v in r["g"] + r["h"]])
            return buf.getvalue().encode("utf-8"), "text/csv", f"clonalopt_{base}_runs.csv"
        if fmt == "history":
            writer.writerow(["run", "seed", "evaluations", "best_objective", "best_mean_violation"])
            for r in results:
                for e, fv, vv in r["history"]:
                    writer.writerow([r["run"], r["seed"], e, repr(fv), repr(vv)])
            return buf.getvalue().encode("utf-8"), "text/csv", f"clonalopt_{base}_convergence.csv"
        raise RequestError("unknown export format")


class JobStore:
    def __init__(self):
        self.jobs: Dict[str, Job] = {}
        self.lock = threading.Lock()

    def start(self, payload: dict) -> Job:
        problem, kind, key = build_problem(payload.get("problem"))
        budget = _whole(payload.get("budget", 10_000), "the budget")
        runs = _whole(payload.get("runs", 1), "the number of runs")
        if not 1 <= budget <= MAX_BUDGET:
            raise RequestError(f"the budget must be between 1 and {MAX_BUDGET:,} evaluations")
        if not 1 <= runs <= MAX_RUNS:
            raise RequestError(f"the number of runs must be between 1 and {MAX_RUNS}")
        seed = payload.get("seed")
        if seed in (None, ""):
            seed = int(np.random.SeedSequence().generate_state(1)[0]) % 1_000_000_000
        seed = _whole(seed, "the seed")
        if seed < 0:
            raise RequestError("the seed must be zero or positive")
        settings = build_settings(payload.get("settings"))
        job = Job(problem, kind, key, settings, budget, [seed + i for i in range(runs)])
        with self.lock:
            if any(j.status == "running" for j in self.jobs.values()):
                raise RequestError("a run is already in progress; stop it or wait for it to finish", 409)
            self.jobs[job.id] = job
            finished = sorted((j for j in self.jobs.values() if j.status != "running"), key=lambda j: j.created)
            for old in finished[:max(0, len(self.jobs) - MAX_JOBS)]:
                del self.jobs[old.id]
        threading.Thread(target=job.run, name=f"job-{job.id}", daemon=True).start()
        return job

    def running(self) -> Optional[str]:
        """Identifier of the run in progress."""
        with self.lock:
            return next((j.id for j in self.jobs.values() if j.status == "running"), None)

    def latest(self) -> Optional[str]:
        """Identifier of the last run, so that a page that is loaded again shows it, and can stop it
        when it is in progress."""
        with self.lock:
            return next(reversed(self.jobs), None)

    def get(self, job_id: str) -> Job:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise RequestError("unknown run", 404)
        return job


STORE = JobStore()


def _static(name: str):
    """Content of a file of the page, or None. Only files directly in the folder are served."""
    for path in resources.files("clonalopt.app").joinpath("static").iterdir():
        if path.name == name and path.is_file():
            return path.read_bytes()
    return None


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"cannot serialize {type(obj).__name__}")


def _sanitize(obj):
    """Replace non-finite floats by None so that the page receives valid JSON."""
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


class Server(ThreadingHTTPServer):
    """HTTP server of the page."""

    # Under Windows this option of the base class would let two programs share one port.
    allow_reuse_address = not sys.platform.startswith("win")

    def handle_error(self, request, client_address):
        """A page that is closed while it receives an answer is not an error."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    server_version = "clonalopt"

    def log_message(self, fmt, *args):
        return

    def _send(self, status: int, body: bytes, content_type: str, filename: str = "") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        body = json.dumps(_sanitize(obj), allow_nan=False, default=_json_default).encode("utf-8")
        self._send(status, body, "application/json")

    def _error(self, message: str, status: int = 400) -> None:
        self._json({"error": message}, status)

    def _own_page(self) -> bool:
        """True when the request is addressed to this server and does not come from another site.

        A browser sends the address it was given in the Host header and, with a request made by a
        page, the site of that page in the Origin header. Requests for a picture or a script have no
        Origin header, but Sec-Fetch-Site says whether the page that makes them is this one.
        """
        port = self.server.server_address[1]
        own = {f"{name}:{port}" for name in ("127.0.0.1", "localhost")}
        if port == 80:  # browsers leave out the standard port
            own |= {"127.0.0.1", "localhost"}
        if (self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none")
                and self.headers.get("Sec-Fetch-Dest") != "document"):  # a link to this page is allowed
            return False
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") or "") in own and (
            origin is None or origin in {f"http://{name}" for name in own})

    def _read(self) -> bytes:
        """The content of the request, cut off after MAX_BODY bytes.

        All of it is taken from the connection before the answer is sent. A connection that is
        closed with unread data can be reset, and the answer is then lost.
        """
        try:
            left = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            left = 0
        content = b""
        while left > 0:
            part = self.rfile.read(min(left, 65536))
            if not part:
                break
            left -= len(part)
            if len(content) <= MAX_BODY:
                content += part
        return content

    @staticmethod
    def _data(content: bytes) -> dict:
        if len(content) > MAX_BODY:
            raise RequestError("the request is too large")
        try:
            data = json.loads(content.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RequestError("the request is not valid JSON") from None
        if not isinstance(data, dict):
            raise RequestError("the request must be a JSON object")
        return data

    def do_GET(self):
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        if not self._own_page():
            return self._error("only the page of this server may use it", 403)
        try:
            if not parts:
                return self._send(200, _static("index.html"), CONTENT_TYPES[".html"])
            if parts[0] == "static" and len(parts) == 2:
                body = _static(parts[1])
                ext = parts[1][parts[1].rfind("."):]
                if body is None or ext not in CONTENT_TYPES:
                    return self._error("not found", 404)
                return self._send(200, body, CONTENT_TYPES[ext])
            if parts == ["api", "problems"]:
                return self._json({"problems": problem_catalog(), "tables_installed": tables_installed()})
            if parts == ["api", "defaults"]:
                return self._json({"settings": Settings().as_dict(), "examples": EXAMPLES, "max_budget": MAX_BUDGET,
                                   "max_runs": MAX_RUNS, "running": STORE.running(), "latest": STORE.latest()})
            if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                return self._json(STORE.get(parts[2]).snapshot())
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "export":
                fmt = parse_qs(url.query).get("format", ["json"])[0]
                body, ctype, filename = STORE.get(parts[2]).export(fmt)
                return self._send(200, body, ctype, filename)
            return self._error("not found", 404)
        except RequestError as exc:
            return self._error(str(exc), exc.status)
        except ConnectionError:
            raise
        except Exception as exc:  # the page shows the message instead of a lost connection
            return self._error(f"the server could not answer: {type(exc).__name__}: {exc}", 500)

    def do_POST(self):
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        content = self._read()
        if not self._own_page():
            return self._error("only the page of this server may use it", 403)
        try:
            if parts == ["api", "check"]:
                return self._json(check_custom(self._data(content).get("spec")))
            if parts == ["api", "run"]:
                job = STORE.start(self._data(content))
                return self._json({"id": job.id})
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "stop":
                STORE.get(parts[2]).stop_event.set()
                return self._json({"ok": True})
            return self._error("not found", 404)
        except RequestError as exc:
            return self._error(str(exc), exc.status)
        except ConnectionError:
            raise
        except Exception as exc:  # the page shows the message instead of a lost connection
            return self._error(f"the server could not answer: {type(exc).__name__}: {exc}", 500)


def make_server(port: int = 8765) -> Server:
    """A server on 127.0.0.1, on ``port`` or the next free port (0 lets the system choose)."""
    last = None
    candidates = [0] if port == 0 else range(port, min(port + 20, 65536))
    for candidate in candidates:
        try:
            return Server(("127.0.0.1", candidate), Handler)
        except OSError as exc:
            last = exc
    raise OSError(f"no free port from {port} to {candidates[-1]}: {last}")


register_problem(rc_ladder.make_problem(), "EX")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="clonalopt", description="clonalopt: clonal selection optimizer with a "
                                                               "browser interface on this computer.")
    ap.add_argument("--port", type=int, default=8765, help="first port to try (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--problems", action="append", default=[], metavar="FILE",
                    help="Python file that defines PROBLEMS or problem; may be given several times")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a name with a letter that a redirected output cannot hold
        sys.stdout.reconfigure(errors="backslashreplace")
    if not 0 <= args.port <= 65535:
        ap.error("the port must be a number from 0 to 65535")
    for path in args.problems:
        try:
            for problem in load_problem_file(path):
                key = register_problem(problem, "PY")
                print(f"Loaded {key}: {problem.name}")
        except ProblemError as exc:
            sys.exit(f"Cannot load {path}: {exc}")
    try:
        server = make_server(args.port)
    except OSError as exc:
        sys.exit(f"Cannot start: {exc}. Choose another port with --port.")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"clonalopt is running at {url}")
    print("Everything runs on this computer. Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
