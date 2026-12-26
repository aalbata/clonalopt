# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""The page as a browser shows it after and during a run.

Microsoft Edge or Google Chrome opens the page without a window and returns its content after the
scripts of the page have run. The tests are skipped when neither browser is installed.
"""

import html
import importlib.util
import json
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from clonalopt import FunctionProblem, Settings
from clonalopt.app import server
from clonalopt.custom import CustomProblem
from rwcop import official_data

TOOL = Path(__file__).resolve().parents[1] / "tools" / "screenshot.py"


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    """The command that prints the content of a page; the runs share one new browser profile."""
    spec = importlib.util.spec_from_file_location("screenshot", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    try:
        program = tool.find_browser()
    except SystemExit as reason:
        pytest.skip(str(reason))
    return [program, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            "--disable-background-networking", "--disable-component-update", "--disable-extensions", "--disable-sync",
            f"--user-data-dir={tmp_path_factory.mktemp('browser')}", "--virtual-time-budget=5000", "--dump-dom"]


@pytest.fixture(scope="module")
def base():
    instance = server.make_server(0)
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{instance.server_address[1]}"
    instance.shutdown()
    instance.server_close()


@pytest.fixture
def start(base):
    """Starts a run and returns its job. The problem is a key, a definition typed in the page or an object."""
    keys, jobs = [], []

    def run(problem, budget, runs=1):
        if isinstance(problem, str):
            chosen = {"kind": "builtin", "key": problem}
        elif isinstance(problem, dict):
            chosen = {"kind": "custom", "spec": problem}
        else:
            keys.append(server.register_problem(problem, "PY"))
            chosen = {"kind": "python", "key": keys[-1]}
        payload = json.dumps({"problem": chosen, "budget": budget, "runs": runs, "seed": 1}).encode("utf-8")
        with urllib.request.urlopen(urllib.request.Request(base + "/api/run", data=payload), timeout=30) as answer:
            jobs.append(server.STORE.get(json.loads(answer.read())["id"]))
        return jobs[-1]

    yield run
    for job in jobs:
        job.stop_event.set()
        wait(job)
    for key in keys:
        del server.EXTRA_PROBLEMS[key]


def wait(job):
    end = time.time() + 60
    while job.status == "running" and time.time() < end:
        time.sleep(0.05)
    return job.status


@pytest.fixture
def content(browser, base):
    """Returns the content of the page at an address of the server."""
    def read(address):
        done = subprocess.run([*browser, base + address], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=300, check=True)
        return done.stdout.decode("utf-8")

    return read


@pytest.fixture
def show(start, content):
    """Runs a problem to its end and returns the content of its page."""
    def page(problem, budget, runs=1, status="done"):
        job = start(problem, budget, runs)
        assert wait(job) == status, job.error
        return content(f"/?job={job.id}")

    return page


IN_THE_PAGE = """<pre id="outcome"></pre><script>(async () => {
  const $ = (id) => document.getElementById(id);
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  const until = async (met) => { while (!met()) await wait(20); };
  const press = (key) => document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
  const type = (field, value) => { field.value = value; field.dispatchEvent(new Event("input", { bubbles: true })); };
  await until(() => document.querySelector(".problem-item.selected"));
  $("outcome").textContent = JSON.stringify(await (async () => { SCRIPT })());
})();</script></body>"""


@pytest.fixture
def act(content, monkeypatch):
    """Runs a script in the page after its start and returns the value that the script returns."""
    static = server._static

    def run(script):
        def changed(name):
            body = static(name)
            return body.replace(b"</body>", IN_THE_PAGE.replace("SCRIPT", script).encode("utf-8")) if name == "index.html" else body

        monkeypatch.setattr(server, "STORE", server.JobStore())
        monkeypatch.setattr(server, "_static", changed)
        return json.loads(html.unescape(element(content("/"), "outcome")))

    return run


def element(page, name):
    """Content of the element with this id, up to the next closing tag of its kind."""
    tag = re.search(rf'<(\w+)[^>]*\bid="{name}"[^>]*>', page)
    return page[tag.end():page.index(f"</{tag.group(1)}>", tag.end())]


def text(fragment):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def tag(page, name):
    """Opening tag of the element with this id."""
    return re.search(rf'<\w+[^>]*\bid="{name}"[^>]*>', page).group(0)


def test_a_finished_run_is_drawn_and_listed(show):
    page = show("RC19", 3000, runs=2)
    assert re.fullmatch(r"Finished 2 runs in [\d.]+ s\.", text(element(page, "status")))
    assert element(page, "chart-objective").count("<path") == 2
    design = text(element(page, "design-table"))
    assert design.startswith("Variable Value Lower Upper") and "NaN" not in page and "undefined" not in page
    assert text(element(page, "constraint-table")).count("Satisfied") == 5
    assert "2 of 2" in text(element(page, "summary-box"))


def test_objectives_that_differ_in_the_last_digit_are_drawn(show):
    calls = []

    def nearly_constant(x):
        calls.append(1)
        return 0.660956679569294 if len(calls) <= 100 else 0.6609566795692939

    page = show(FunctionProblem("Nearly constant", [("x", 0.0, 1.0)], nearly_constant), 600)
    assert text(element(page, "status")).startswith("Finished 1 run in")
    chart = element(page, "chart-objective")
    labels = re.findall(r'class="tick-text"[^>]*>([^<]*)<', chart)
    assert chart.count("<path") == 1 and 3 <= len(set(labels)) <= 30


def test_a_failed_run_is_described_as_failed(show):
    page = show(FunctionProblem("Fails", [("x", 0.0, 1.0)], lambda x: (float("nan"), [x[0] - 2.0])), 200)
    assert "No evaluation has given a usable result." in text(element(page, "chart-violation"))
    assert text(element(page, "design-table")) == "No design is listed, because no evaluation gave a usable result."
    assert text(element(page, "constraint-table")) == ""
    assert "1 of 1 run gave no usable result" in text(element(page, "summary-box"))


def test_an_error_in_the_user_function_is_shown(show):
    def crash(x):
        raise RuntimeError("the solver crashed")

    problem = FunctionProblem("Crash", [("x", 0.0, 1.0)], lambda x: x[0])
    problem.evaluate = crash
    page = show(problem, 100, status="error")
    status = text(element(page, "status"))
    assert status.startswith("The run failed.") and "the solver crashed" in status and status.endswith(".")
    assert text(element(page, "design-table")) == "The run ended with an error, and its designs were not kept."


def test_the_results_name_their_problem(show):
    assert text(element(show("RC20", 100, runs=3), "results-of")) == "RC20 Three-bar truss design problem, 3 runs of 100 evaluations"


def test_an_infeasible_result_names_the_violated_constraint(show):
    page = show(FunctionProblem("No solution", [("x", 0.0, 1.0)], lambda x: (x[0], [2.0 - x[0], x[0] - 1.0])), 500)
    assert "No feasible design was found." in text(element(page, "chart-objective"))
    rows = text(element(page, "constraint-table"))
    assert rows.count("Violated") == 1 and rows.count("Satisfied") == 1


def test_a_page_opened_during_a_run_shows_the_run_and_can_stop_it(start, content, monkeypatch):
    typed = {"name": "Slow", "variables": [{"name": "a", "lower": 0, "upper": 1}, {"name": "b", "lower": 1, "upper": 3}],
             "objective": "a*b", "constraints": ["a + b >= 2"]}
    evaluate = CustomProblem.evaluate

    def slowly(self, x):                    # the run must last until a slow browser has read the page
        time.sleep(0.02)
        return evaluate(self, x)

    monkeypatch.setattr(CustomProblem, "evaluate", slowly)
    job = start(typed, server.MAX_BUDGET)
    page = content("/")
    assert job.status == "running", "the run ended before the page was read"
    assert re.match(r"Run 1 of 1, [\d,]+ of 2,000,000 evaluations\.", text(element(page, "status")))
    assert 'aria-disabled="true"' in tag(page, "run") and 'aria-disabled="false"' in tag(page, "stop")
    assert " hidden" in tag(page, "library-pane") and " hidden" not in tag(page, "custom-pane")


def test_the_page_shows_the_last_run_and_its_formulas_when_it_is_opened_again(start, content):
    typed = {"name": "Typed", "variables": [{"name": "a", "lower": "0.5", "upper": 2}], "objective": "a", "constraints": ["a >= 0.75"]}
    assert wait(start(typed, 200)) == "done"
    page = content("/")
    assert text(element(page, "results-of")) == "Typed, one run of 200 evaluations"
    assert " hidden" not in tag(page, "custom-pane") and text(element(page, "status")).startswith("Finished 1 run in")
    assert element(page, "var-rows").count('type="text"') == 4       # a number field would drop a decimal comma
    assert "b - a for a >= b" in text(element(page, "constraint-table"))


def test_a_problem_loaded_from_a_file_is_selected_at_the_start(content, monkeypatch):
    monkeypatch.setattr(server, "STORE", server.JobStore())
    key = server.register_problem(FunctionProblem("Loaded", [("x", 0.0, 1.0)], lambda x: x[0]), "PY")
    try:
        page = content("/")
        assert text(element(page, "problem-card")).startswith(f"{key} Loaded")
    finally:
        del server.EXTRA_PROBLEMS[key]


def test_without_a_run_the_page_waits_for_the_user(content, monkeypatch):
    monkeypatch.setattr(server, "STORE", server.JobStore())
    page = content("/")
    assert text(element(page, "status")) == "Choose a problem and press Run." and " hidden" in tag(page, "results")
    assert 'aria-disabled="true"' not in tag(page, "run") and 'aria-disabled="true"' in tag(page, "stop")
    assert " hidden" in tag(page, "custom-pane")
    assert len(re.findall(r'class="problem-item', page)) == 57 + len(server.EXTRA_PROBLEMS)


def test_an_example_replaces_a_typed_problem_only_after_a_question(act):
    states = act("""
        const asked = [];
        let answer = false;
        window.confirm = (question) => { asked.push(question); return answer; };
        const now = () => [$("objective").value, asked.length];
        const seen = [now()];
        $("example-select").value = "spring";
        $("example-select").dispatchEvent(new Event("change"));
        seen.push(now());                                    // choosing alone changes nothing
        $("load-example").click();
        seen.push(now());                                    // an unchanged example is replaced without a question
        type($("objective"), "d * D");
        $("example-select").value = "three_bar_truss";
        $("load-example").click();
        seen.push(now());                                    // refused
        answer = true;
        $("load-example").click();
        seen.push(now());                                    // accepted
        return seen;""")
    truss, spring = "(2*sqrt(2)*A1 + A2) * 100", "d^2 * D * (N + 2)"
    assert states == [[truss, 0], [truss, 0], [spring, 0], ["d * D", 1], [truss, 2]]


def test_the_problem_list_is_used_with_the_arrow_keys(act):
    seen = act("""
        const at = () => [document.activeElement.dataset.key, document.querySelector(".problem-item.selected").dataset.key,
                          document.querySelectorAll('.problem-item[tabindex="0"]').length];
        document.querySelector(".problem-item.selected").focus();
        const seen = [at()];
        for (const key of ["ArrowDown", "ArrowUp", "ArrowUp", "Home", "ArrowUp", "End", "ArrowDown"]) {
          press(key);
          seen.push(at());
        }
        return seen;""")
    assert [key for key, _, _ in seen[:6]] == ["RC19", "RC20", "RC19", "RC18", "RC01", "RC01"]
    assert seen[6] == seen[7] and seen[6][0] not in {"RC01", "RC19"}
    assert all(key == chosen and stops == 1 for key, chosen, stops in seen)


def test_a_run_started_with_the_keyboard_keeps_the_focus(act):
    focus, circles, status = act("""
        $("budget").value = "20";
        $("run").focus();
        $("run").click();
        await until(() => $("status").textContent.startsWith("Finished"));
        return [document.activeElement.id, document.querySelectorAll("#results circle").length, $("status").textContent];""")
    assert focus == "run" and status.startswith("Finished 1 run in")
    assert circles == 1                                      # a curve with a single value is drawn as a dot


@pytest.mark.parametrize("field, value, message", [
    ("budget", "10.000", "The budget must be a whole number from 1 to 2,000,000, written without a point or a comma."),
    ("budget", "0", "The budget must be a whole number from 1 to 2,000,000, written without a point or a comma."),
    ("runs", "2.5", "The number of runs must be a whole number from 1 to 50."),
    ("seed", "-1", "The seed must be a whole number from 0 to 9007199254740991, or empty for a random seed."),
    ("seed", "9007199254740992", "The seed must be a whole number from 0 to 9007199254740991, or empty for a random seed.")])
def test_numbers_that_are_not_allowed_are_refused(act, field, value, message):
    assert act(f"""$("{field}").value = "{value}"; $("run").click(); return $("status").textContent;""") == message


def test_a_seed_that_is_not_a_number_is_refused(act):
    assert act("""
        $("seed").focus();
        document.execCommand("insertText", false, "1e");
        $("run").click();
        return [$("seed").value, $("status").textContent];""") == [
            "", "The seed must be a whole number from 0 to 9007199254740991, or empty for a random seed."]


def test_the_seed_of_the_last_run_must_be_a_number_that_the_browser_can_hold(act):
    last = 9007199254740991
    messages = act(f"""
        $("budget").value = "20";
        $("runs").value = "3";
        $("seed").value = "{last - 1}";
        $("run").click();
        const refused = $("status").textContent;
        $("seed").value = "{last - 2}";
        $("run").click();
        await until(() => $("status").textContent.startsWith("Finished"));
        return [refused, $("status").textContent];""")
    assert messages[0] == f"The seed of the last run would be larger than {last}. Choose a smaller seed or fewer runs."
    assert messages[1].startswith("Finished 3 runs")


def test_the_evaluations_per_generation_follow_the_settings(act):
    default, empty, large = act("""
        const now = () => $("per-generation").textContent;
        const seen = [now()];
        for (const value of ["", "100001"]) { type($("s-population"), value); seen.push(now()); }
        return seen;""")
    copies = Settings().clone_counts()
    assert default.startswith(f"Each generation evaluates {copies.sum()} copies ({copies[0]} of the best design, fewer of the others)")
    assert "the repair adds D + 1 evaluations for D variables whenever the best design has changed" in default
    assert empty == default and large == ""                  # an empty field stands for the default


def test_an_error_before_the_end_of_the_first_run_is_not_a_search_without_success(show):
    calls = []

    def crash_later(x):
        calls.append(1)
        if len(calls) > 60:
            raise RuntimeError("the solver crashed")
        return x[0]

    page = show(FunctionProblem("Late", [("x", 0.0, 1.0)], crash_later), 100, status="error")
    assert "No finished run has a feasible design." in text(element(page, "chart-objective"))


def test_the_note_on_the_download_disappears_after_the_first_run(act, monkeypatch):
    if not official_data.tables_installed():
        pytest.skip("the official data tables are not installed")
    monkeypatch.setattr(server, "tables_installed", lambda: False)
    before, after = act("""
        document.querySelector('.problem-item[data-key="RC34"]').click();
        const before = $("problem-card").textContent;
        $("budget").value = "20";
        $("run").click();
        await until(() => $("status").textContent.startsWith("Finished"));
        return [before, $("problem-card").textContent];""")
    assert "The first run downloads them once" in before and "downloads" not in after


def test_the_median_of_an_even_number_of_runs_is_explained(show):
    note = "For an even number of runs, the median run is the better of the two middle runs."
    assert note in show("RC20", 100, runs=4) and note not in show("RC20", 100, runs=3)
