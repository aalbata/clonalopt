# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
import csv
import html
import http.client
import io
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from clonalopt import FunctionProblem, ProblemError, load_problem_file
from clonalopt.app import server
from clonalopt.app.server import EXTRA_PROBLEMS, STORE, make_server, register_problem
from clonalopt.examples import EXAMPLES
from rwcop.official_data import DataUnavailable

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "python_problem.py"


@pytest.fixture(scope="module")
def base_url():
    server = make_server(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=30) as res:
        return res.status, res.headers, res.read()


def get_json(url):
    status, _, body = get(url)
    return status, json.loads(body)


def post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def wait_for(base_url, job_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        _, job = get_json(f"{base_url}/api/jobs/{job_id}")
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("the job did not finish in time")


def run(base_url, payload):
    status, started = post_json(base_url + "/api/run", payload)
    assert status == 200, started
    return wait_for(base_url, started["id"])


def test_page_and_static_files(base_url):
    status, headers, body = get(base_url + "/")
    assert status == 200 and b"<h1>clonalopt</h1>" in body
    for name in ("app.js", "style.css", "flowchart.png", "flowchart.pdf", "icon.svg"):
        status, headers, body = get(f"{base_url}/static/{name}")
        assert status == 200 and len(body) > 100


def test_unknown_paths_are_rejected(base_url):
    for path in ("/static/../server.py", "/static/missing.js", "/api/nothing", "/api/jobs/unknown"):
        with pytest.raises(urllib.error.HTTPError):
            get(base_url + path)


def test_catalog_and_defaults(base_url):
    _, data = get_json(base_url + "/api/problems")
    problems = data["problems"]
    assert [p["key"] for p in problems[:57]] == [f"RC{k:02d}" for k in range(1, 58)]
    assert problems[17]["best_known"] == pytest.approx(6059.714335048436)
    example = next(p for p in problems if p["key"] == "EX01")
    assert example["kind"] == "python" and example["category"] == "worked example"
    assert example["dimension"] == 4 and example["official_budget"] is None and example["notes"]
    _, defaults = get_json(base_url + "/api/defaults")
    assert defaults["settings"]["population"] == 20 and defaults["settings"]["cloning"] == "proportional"
    assert set(defaults["examples"]) == set(EXAMPLES)


def test_the_messages_on_settings_use_the_names_of_the_page(base_url):
    page = html.unescape(get(base_url + "/")[2].decode("utf-8"))
    for key, (label, _) in server.SETTING_FIELDS.items():
        assert re.search(rf'<span>{re.escape(label)}[^<]*</span><input id="s-{key}"', page), key


def test_a_decimal_comma_between_two_arguments_is_pointed_out(base_url):
    spec = {"variables": [{"name": "x", "lower": "0", "upper": "1"}], "objective": "x"}
    for formula, warned in (("max(0,5, x) <= 1", True), ("max(0.5, x) <= 1", False), ("max(0, 5*x) <= 1", False)):
        _, res = post_json(base_url + "/api/check", {"spec": dict(spec, constraints=[formula])})
        assert res["ok"] and bool(res["warnings"]) == warned, formula
    assert "a comma between two digits" in post_json(base_url + "/api/check", {"spec": dict(spec, objective="min(1,5, x)")})[1]["warnings"][0]


def test_check_custom(base_url):
    _, ok = post_json(base_url + "/api/check", {"spec": EXAMPLES["three_bar_truss"]})
    assert ok["ok"] and ok["dimension"] == 2 and ok["n_ineq"] == 3
    bad = dict(EXAMPLES["three_bar_truss"], objective="A1 +* 2")
    _, res = post_json(base_url + "/api/check", {"spec": bad})
    assert not res["ok"] and "character" in res["error"]


def test_a_variable_that_no_formula_uses_is_reported(base_url):
    variables = [{"name": name, "lower": "0", "upper": "1"} for name in ("u", "v", "w")]
    for objective, warning in (("u", ["the variables v, w appear in no formula, so their values have no meaning"]),
                               ("u + v", ["the variable w appears in no formula, so its value has no meaning"]), ("u*v*w", [])):
        _, res = post_json(base_url + "/api/check", {"spec": {"variables": variables, "objective": objective}})
        assert res["ok"] and res["warnings"] == warning


def test_the_message_names_the_formula_with_the_error(base_url):
    spec = {"variables": [{"name": "x", "lower": "0", "upper": "1"}], "objective": "x", "constraints": ["x <= 3", "x <="]}
    assert post_json(base_url + "/api/check", {"spec": spec})[1]["error"].startswith("constraint 2 (x <=): cannot read")
    assert post_json(base_url + "/api/check", {"spec": dict(spec, objective="x +")})[1]["error"].startswith("objective: cannot read")
    long = "x + " * 20 + "y <= 1"
    error = post_json(base_url + "/api/check", {"spec": dict(spec, constraints=[long])})[1]["error"]
    assert error.startswith(f"constraint 1 ({long[:37]}...): ")


def test_the_columns_of_the_file_of_the_runs_have_different_names(base_url):
    spec = {"variables": [{"name": name, "lower": "1", "upper": "2"} for name in ("seed", "objective")],
            "objective": "seed", "constraints": ["seed <= 1.5", "seed <= 1.5"]}
    job = run(base_url, {"problem": {"kind": "custom", "spec": spec}, "budget": 50, "seed": 4})
    rows = list(csv.reader(io.StringIO(get(f"{base_url}/api/jobs/{job['id']}/export?format=csv")[2].decode("utf-8"))))
    assert len(set(rows[0])) == len(rows[0]) == len(rows[1])
    assert rows[0][-4:] == ["seed (2)", "objective (2)", "seed <= 1.5", "seed <= 1.5 (2)"]
    assert dict(zip(*rows))["seed"] == "4" and 1 <= float(dict(zip(*rows))["seed (2)"]) <= 2


def test_builtin_runs_summary_and_exports(base_url):
    job = run(base_url, {"problem": {"kind": "builtin", "key": "RC20"}, "budget": 1500, "runs": 3, "seed": 11})
    assert job["status"] == "done" and job["runs_done"] == 3
    assert [r["seed"] for r in job["results"]] == [11, 12, 13]
    assert all(r["evaluations"] == 1500 and "gap" in r for r in job["results"] if r["feasible"])
    assert job["summary"]["runs"] == 3 and job["summary"]["best"]["f"] <= job["summary"]["worst"]["f"]
    assert all(len(r["history"]) <= 400 for r in job["results"])
    status, headers, body = get(f"{base_url}/api/jobs/{job['id']}/export?format=csv")
    lines = body.decode("utf-8").strip().splitlines()
    assert status == 200 and "attachment" in headers["Content-Disposition"] and len(lines) == 4
    assert lines[0].startswith("run,seed,status,feasible,objective")
    _, _, body = get(f"{base_url}/api/jobs/{job['id']}/export?format=json")
    assert len(json.loads(body)["results"]) == 3
    _, _, body = get(f"{base_url}/api/jobs/{job['id']}/export?format=history")
    assert body.decode("utf-8").startswith("run,seed,evaluations")
    assert file_names(base_url, job) == ["clonalopt_RC20_results.json", "clonalopt_RC20_runs.csv", "clonalopt_RC20_convergence.csv"]


def file_names(base_url, job):
    return [re.search('filename="(.*)"', get(f"{base_url}/api/jobs/{job['id']}/export?format={fmt}")[1]["Content-Disposition"]).group(1)
            for fmt in ("json", "csv", "history")]


@pytest.mark.parametrize("name, part", [("Three-bar truss (2 m)", "Three-bar_truss_2_m"), ("\u68c1", "problem"), ("x" * 200, "x" * 60)])
def test_the_files_of_a_typed_problem_carry_its_name(base_url, name, part):
    spec = dict(EXAMPLES["three_bar_truss"], name=name)
    job = run(base_url, {"problem": {"kind": "custom", "spec": spec}, "budget": 100, "seed": 1})
    assert file_names(base_url, job) == [f"clonalopt_{part}_results.json", f"clonalopt_{part}_runs.csv", f"clonalopt_{part}_convergence.csv"]


def test_formula_run_matches_builtin_run(base_url):
    custom = run(base_url, {"problem": {"kind": "custom", "spec": EXAMPLES["spring"]}, "budget": 2000, "seed": 5})
    builtin = run(base_url, {"problem": {"kind": "builtin", "number": 17}, "budget": 2000, "seed": 5})
    a, b = custom["results"][0], builtin["results"][0]
    assert a["x"] == b["x"] and a["f"] == b["f"]


def test_worked_example_reports_derived_quantities(base_url):
    job = run(base_url, {"problem": {"kind": "python", "key": "EX01"}, "budget": 3000, "seed": 3})
    result = job["results"][0]
    assert job["status"] == "done" and job["problem"]["variables"][0] == "log10 R1"
    assert [d["label"] for d in result["derived"][:4]] == ["R1", "R2", "C1", "C2"]
    assert job["problem"]["best_known"] is not None and "gap" in result


def test_problem_loaded_from_a_python_file(base_url):
    (problem,) = load_problem_file(EXAMPLE)
    key = register_problem(problem, "PY")
    try:
        _, data = get_json(base_url + "/api/problems")
        entry = next(p for p in data["problems"] if p["key"] == key)
        assert entry["category"] == "python" and entry["n_ineq"] == 3
        job = run(base_url, {"problem": {"kind": "python", "key": key}, "budget": 2000, "seed": 1})
        assert job["status"] == "done" and job["problem"]["variables"] == ["A1", "A2"]
    finally:
        del EXTRA_PROBLEMS[key]


@pytest.mark.parametrize("payload, message", [
    ({"problem": {"kind": "builtin", "number": 99}}, "unknown built-in problem"),
    ({"problem": {"kind": "python", "key": "PY99"}}, "unknown problem"),
    ({"problem": {"kind": "builtin", "number": 20}, "budget": 0}, "budget"),
    ({"problem": {"kind": "builtin", "number": 20}, "budget": 200.9}, "the budget must be a whole number"),
    ({"problem": {"kind": "builtin", "number": 20}, "budget": float("inf")}, "the budget must be a whole number"),
    ({"problem": {"kind": "builtin", "number": 20}, "runs": 500}, "number of runs"),
    ({"problem": {"kind": "builtin", "number": 20}, "runs": True}, "the number of runs must be a whole number"),
    ({"problem": {"kind": "builtin", "number": 20}, "seed": -3}, "seed"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": {"population": "1"}}, "Antibodies N must be a whole number of at least 2"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": {"population": 20.7}}, "Antibodies N must be a whole"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": {"decay": float("inf")}}, "Decay \u03c1 must be a number"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": {"clone_factor": "1,39"}}, "write decimal numbers with a point"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": {"newcomer_share": "1"}}, "Newcomer share d/N must be at least 0"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": {"population": 200_000}}, "Antibodies N must be at most 100,000"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": {"clone_factor": 1e9}}, "must be at most 1,000"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": {"adaptive": "yes"}}, "adaptive"),
    ({"problem": {"kind": "builtin", "number": 20}, "settings": [20]}, "settings must be a JSON object"),
    ({"problem": {"kind": "custom", "spec": {"variables": [], "objective": "1"}}}, "variable"),
])
def test_invalid_requests(base_url, payload, message):
    status, res = post_json(base_url + "/api/run", payload)
    assert status == 400 and message in res["error"]


@pytest.mark.parametrize("path, size, status, message", [
    ("/api/jobs/unknown/stop", 900_000, 404, "unknown run"),
    ("/api/unknown", 900_000, 404, "not found"),
    ("/api/run", 900_000, 400, "not valid JSON"),
    ("/api/run", 3_000_000, 400, "too large"),
])
def test_the_request_is_read_completely_before_the_answer(base_url, path, size, status, message):
    """Otherwise the connection is closed with unread data, and the answer can be lost."""
    request = urllib.request.Request(base_url + path, data=b"x" * size)
    with pytest.raises(urllib.error.HTTPError) as answer:
        urllib.request.urlopen(request, timeout=30)
    assert answer.value.code == status and message in json.loads(answer.value.read())["error"]


@pytest.mark.parametrize("path", ["/static/..\\..\\data\\rc_ladder.json", "/static/../../data/rc_ladder.json",
                                  "/static/..%5C..%5Cdata%5Crc_ladder.json", "/static/", "/static/index.htm"])
def test_only_the_files_of_the_page_are_served(base_url, path):
    connection = http.client.HTTPConnection(base_url.split("//")[1], timeout=30)
    connection.putrequest("GET", path)          # sent as it is, without the clean-up of urllib
    connection.endheaders()
    assert connection.getresponse().status == 404


def test_a_port_in_use_is_not_shared():
    first = make_server(0)
    port = first.server_address[1]
    try:
        second = make_server(port)
        second.server_close()
        assert port < second.server_address[1] < port + 20
    finally:
        first.server_close()


class Bare:
    """A problem that does not state its numbers of constraints."""

    name, dimension, lower, upper = "Bare", 2, [0.0, 0.0], [1.0, 2.0]
    calls = 0

    def evaluate(self, x):
        self.calls += 1
        x = np.asarray(x, dtype=float)
        return type("Values", (), {"f": x.sum(axis=-1), "g": x - 0.5, "h": x[..., :0]})


def test_a_problem_without_numbers_of_constraints_is_evaluated_once_for_them(base_url):
    problem = Bare()
    key = register_problem(problem)
    try:
        for _ in range(2):
            entry = get_json(base_url + "/api/problems")[1]["problems"][-1]
            assert (entry["key"], entry["n_ineq"], entry["n_eq"]) == (key, 2, 0)
        assert problem.calls == 1
    finally:
        del EXTRA_PROBLEMS[key]


def test_a_problem_that_cannot_be_evaluated_is_refused_when_it_is_loaded():
    problem = Bare()
    problem.evaluate = lambda x: 1 / 0
    with pytest.raises(ProblemError, match="Bare cannot be evaluated .* ZeroDivisionError"):
        register_problem(problem)


def test_a_simulation_that_ends_the_program_does_not_block_the_page(base_url):
    problem = Bare()
    key = register_problem(problem)
    try:
        problem.evaluate = lambda x: sys.exit("the solver failed")
        job = run(base_url, {"problem": {"kind": "python", "key": key}, "budget": 100, "runs": 3})
        assert job["status"] == "error" and job["error"] == "SystemExit: the solver failed"
        assert get_json(base_url + "/api/defaults")[1]["running"] is None
    finally:
        del EXTRA_PROBLEMS[key]
    problem = Bare()
    problem.evaluate = lambda x: sys.exit("the solver failed")
    with pytest.raises(ProblemError, match="SystemExit: the solver failed"):
        register_problem(problem)


def test_an_error_in_the_derived_quantities_keeps_the_run(base_url):
    problem = Bare()
    problem.derived = lambda x: sys.exit("no table of materials")
    key = register_problem(problem)
    try:
        job = run(base_url, {"problem": {"kind": "python", "key": key}, "budget": 50, "runs": 2})
        assert job["status"] == "done" and len(job["results"]) == 2
        assert job["results"][0]["derived_error"] == "SystemExit: no table of materials"
    finally:
        del EXTRA_PROBLEMS[key]


@pytest.mark.parametrize("headers, status", [
    ({}, 200), ({"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Dest": "empty"}, 200),
    ({"Sec-Fetch-Site": "none", "Sec-Fetch-Dest": "document"}, 200),
    ({"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "document"}, 200),      # a link to the page
    ({"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "script"}, 403),
    ({"Sec-Fetch-Site": "same-site", "Sec-Fetch-Dest": "image"}, 403),
    ({"Origin": "http://example.org"}, 403), ({"Host": "example.org"}, 403)])
def test_other_pages_cannot_read_the_page_or_the_runs(base_url, headers, status):
    connection = http.client.HTTPConnection(base_url.split("//")[1], timeout=30)
    connection.request("GET", "/", headers=headers)
    assert connection.getresponse().status == status


def test_the_standard_port_may_be_left_out_of_the_address():
    handler = object.__new__(server.Handler)
    handler.headers = {"Host": "127.0.0.1", "Origin": "http://127.0.0.1"}
    for port, own in ((80, True), (8765, False)):
        handler.server = type("Port", (), {"server_address": ("127.0.0.1", port)})
        assert handler._own_page() is own


def test_an_error_during_a_run_names_the_line_of_the_function(base_url):
    def crash(x):
        if x[0] != 0.5:
            raise RuntimeError("the solver crashed")
        return x[0]

    key = register_problem(FunctionProblem("Crash", [("x", 0.0, 1.0)], crash))
    try:
        job = run(base_url, {"problem": {"kind": "python", "key": key}, "budget": 100})
        assert re.fullmatch(r"RuntimeError: the solver crashed \(line \d+ of test_server\.py\)", job["error"])
        assert get_json(base_url + "/api/defaults")[1]["latest"] == job["id"]     # a page loaded again shows the last run
    finally:
        del EXTRA_PROBLEMS[key]


def test_a_start_without_a_free_port_ends_with_one_sentence(monkeypatch):
    def busy(address, handler):
        raise OSError("the address is in use")
    monkeypatch.setattr(server, "Server", busy)
    with pytest.raises(SystemExit, match="Cannot start: no free port from 9000 to 9019: the address is in use. Choose another"):
        server.main(["--port", "9000", "--no-browser"])


def test_a_port_out_of_range_is_refused(capsys):
    with pytest.raises(SystemExit):
        server.main(["--port", "70000", "--no-browser"])
    assert "from 0 to 65535" in capsys.readouterr().err


def test_an_unexpected_error_reaches_the_page(base_url, monkeypatch):
    def broken():
        raise KeyError("missing")

    monkeypatch.setattr(server, "problem_catalog", broken)
    with pytest.raises(urllib.error.HTTPError) as answer:
        urllib.request.urlopen(base_url + "/api/problems", timeout=30)
    assert answer.value.code == 500 and "KeyError: 'missing'" in json.loads(answer.value.read())["error"]


def test_stop_and_single_running_job(base_url):
    _, started = post_json(base_url + "/api/run", {"problem": {"kind": "builtin", "number": 15},
                                                   "budget": 2_000_000, "runs": 1, "seed": 1})
    status, res = post_json(base_url + "/api/run", {"problem": {"kind": "builtin", "number": 15}})
    assert status == 409 and "already in progress" in res["error"]
    assert get_json(base_url + "/api/defaults")[1]["running"] == started["id"]     # a new page finds the run
    post_json(f"{base_url}/api/jobs/{started['id']}/stop", {})
    job = wait_for(base_url, started["id"])
    assert get_json(base_url + "/api/defaults")[1]["running"] is None
    assert job["status"] == "stopped" and job["results"][0]["stopped"] == "stop requested"
    assert job["results"][0]["evaluations"] < 2_000_000
    assert STORE.get(started["id"]).status == "stopped"


def test_numpy_numbers_of_a_problem_are_written_to_the_record(base_url):
    problem = Bare()
    problem.reference = np.int64(1)
    problem.derived = lambda x: [("teeth", np.int64(17), "", np.float32(0.5))]
    key = register_problem(problem)
    try:
        job = run(base_url, {"problem": {"kind": "python", "key": key}, "budget": 50})
        record = json.loads(get(f"{base_url}/api/jobs/{job['id']}/export?format=json")[2])
        assert record["problem"]["best_known"] == 1 and record["results"][0]["derived"][0][:2] == ["teeth", 17]
    finally:
        del EXTRA_PROBLEMS[key]


def test_the_download_of_the_tables_is_announced_and_can_be_stopped(base_url, monkeypatch):
    def download(should_stop):
        end = time.time() + 30
        while not should_stop() and time.time() < end:
            time.sleep(0.01)
        raise DataUnavailable("the download was stopped")

    monkeypatch.setattr(server, "tables_installed", lambda: False)
    monkeypatch.setattr(server, "ensure_tables", download)
    _, started = post_json(base_url + "/api/run", {"problem": {"kind": "builtin", "key": "RC34"}, "budget": 50})
    address = f"{base_url}/api/jobs/{started['id']}"
    end = time.time() + 30
    while not get_json(address)[1]["note"] and time.time() < end:
        time.sleep(0.01)
    assert get_json(address)[1]["note"] == "Downloading the official data tables."
    post_json(address + "/stop", {})
    job = wait_for(base_url, started["id"])
    assert (job["status"], job["error"], job["runs_done"]) == ("stopped", "", 0)


def test_a_name_that_the_output_cannot_hold_does_not_end_the_program(monkeypatch, tmp_path):
    def busy(address, handler):
        raise OSError("the address is in use")

    file = tmp_path / "named.py"
    file.write_text("from clonalopt import FunctionProblem\n"
                    "problem = FunctionProblem('Widerstand \u03a9', [('x', 0, 1)], lambda x: x[0])\n", encoding="utf-8")
    written = io.BytesIO()
    monkeypatch.setattr(server, "Server", busy)
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written, encoding="cp1252"))
    before = set(EXTRA_PROBLEMS)
    try:
        with pytest.raises(SystemExit, match="Cannot start"):
            server.main(["--problems", str(file), "--no-browser"])
        sys.stdout.flush()
        assert b"Widerstand \\u03a9" in written.getvalue()
    finally:
        for key in set(EXTRA_PROBLEMS) - before:
            del EXTRA_PROBLEMS[key]
