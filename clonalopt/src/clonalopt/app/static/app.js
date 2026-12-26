// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ali Al Bataineh
"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const SETTING_KEYS = ["population", "clone_factor", "decay", "newcomer_share", "target_success", "step_factor",
    "repair_steps"];
  const CATEGORY_LABELS = {
    "industrial chemical process": "Industrial chemical processes",
    "process synthesis and design": "Process synthesis and design",
    "mechanical engineering": "Mechanical design",
    "power system": "Power systems",
    "power electronics": "Power electronics",
    "livestock feed ration": "Livestock feed rations",
    "worked example": "Worked examples",
    "python": "Your Python problems",
  };
  const EQUALITY_TOLERANCE = 1e-4;
  const DEFAULT_PROBLEM = "RC19";
  const CORRECT_FIRST = "Correct the problem definition first.";
  const STORED = "clonalopt-problem";
  const MISSED_ANSWERS = 5;

  const state = {
    problems: [], selected: null, mode: "library", defaults: null, examples: {},
    jobId: null, job: null, timer: null, running: false, missed: 0,
  };

  function fmtNum(x, sig = 8) {
    if (x === null || x === undefined || !Number.isFinite(x)) return "n/a";
    if (x === 0) return "0";
    const a = Math.abs(x);
    if (a >= 1e7 || a < 1e-4) return x.toExponential(Math.max(0, Math.min(sig - 1, 6))).replace("e+", "e");
    return String(Number(x.toPrecision(sig)));
  }

  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function fmtTick(t, step) {
    if (Math.abs(t) < step * 1e-9) return "0";
    const a = Math.abs(t);
    const decimals = Math.max(0, Math.ceil(-Math.log10(step) - 1e-9));
    if ((a >= 1e6 && step >= 1e5) || (a < 1e-3 && decimals > 4)) {
      const sig = Math.max(1, Math.min(6, Math.ceil(Math.log10(a / step) + 1e-9) + 1));
      return t.toExponential(sig - 1).replace("e+", "e");
    }
    return t.toFixed(Math.min(decimals, 10));
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function sentence(s) {
    s = String(s || "").trim();
    if (!s) return s;
    s = s.charAt(0).toUpperCase() + s.slice(1);
    return /[.!?]$/.test(s) ? s : s + ".";
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  async function api(path, options) {
    let res;
    try {
      res = await fetch(path, options);
    } catch (e) {
      throw new Error("The optimizer cannot be reached. Check that the program is still running.");
    }
    let data;
    try {
      data = await res.json();
    } catch (e) {
      throw new Error(`The optimizer sent an unreadable response (status ${res.status}).`);
    }
    if (!res.ok) throw new Error(sentence(data && data.error ? data.error : `request failed with status ${res.status}`));
    return data;
  }

  function post(path, body) {
    return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  }

  /* Problem source tabs and library */

  function setMode(mode) {
    state.mode = mode;
    const library = mode === "library";
    $("tab-library").setAttribute("aria-selected", String(library));
    $("tab-custom").setAttribute("aria-selected", String(!library));
    $("tab-library").tabIndex = library ? 0 : -1;
    $("tab-custom").tabIndex = library ? -1 : 0;
    $("library-pane").hidden = !library;
    $("custom-pane").hidden = library;
    updateOfficialChip();
    keepCustom();
  }

  function categoryLabel(c) {
    return CATEGORY_LABELS[c] || c;
  }

  function renderCategories() {
    const sel = $("category");
    const counts = {};
    state.problems.forEach((p) => { counts[p.category] = (counts[p.category] || 0) + 1; });
    sel.innerHTML = "";
    sel.add(new Option(`All categories (${state.problems.length})`, ""));
    Object.keys(CATEGORY_LABELS).filter((c) => counts[c]).forEach((c) => sel.add(new Option(`${categoryLabel(c)} (${counts[c]})`, c)));
    Object.keys(counts).filter((c) => !(c in CATEGORY_LABELS)).forEach((c) => sel.add(new Option(`${c} (${counts[c]})`, c)));
  }

  function renderProblemList() {
    const ul = $("problem-list");
    const category = $("category").value;
    const query = $("search").value.trim().toLowerCase();
    const items = state.problems.filter((p) => (!category || p.category === category) &&
      (!query || p.name.toLowerCase().includes(query) || p.id.toLowerCase().includes(query)));
    ul.innerHTML = "";
    if (!items.length) {
      const li = document.createElement("li");
      li.className = "empty-item";
      li.textContent = "No problem matches the search.";
      ul.appendChild(li);
      return;
    }
    const isSelected = (p) => !!(state.selected && state.selected.key === p.key);
    const reachable = items.find(isSelected) || items[0];
    for (const p of items) {
      const selected = isSelected(p);
      const li = document.createElement("li");
      li.className = "problem-item" + (selected ? " selected" : "");
      li.setAttribute("role", "option");
      li.setAttribute("aria-selected", String(selected));
      li.tabIndex = p === reachable ? 0 : -1;
      li.dataset.key = p.key;
      li.innerHTML = `<span class="pid">${p.id}</span><span class="pname" title="${escapeHtml(p.name)}">${escapeHtml(p.name)}</span>` +
        `<span class="pmeta">${p.dimension} var, ${p.n_ineq + p.n_eq} con</span>`;
      li.addEventListener("click", () => chooseProblem(p.key));
      ul.appendChild(li);
    }
  }

  // The list is one stop of the Tab key. The arrow keys, Home and End choose another problem in it.
  function moveInList(ev) {
    const items = Array.from($("problem-list").querySelectorAll(".problem-item"));
    const at = items.indexOf(document.activeElement);
    const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: items.length - 1, Enter: at, " ": at }[ev.key];
    if (at < 0 || to === undefined) return;
    ev.preventDefault();
    if (items[to]) chooseProblem(items[to].dataset.key);
  }

  function chooseProblem(key) {
    selectProblem(key);
    const item = $("problem-list").querySelector(".selected");
    if (item) item.focus();
  }

  function selectProblem(key, reveal) {
    state.selected = state.problems.find((p) => p.key === key) || null;
    renderProblemList();
    renderProblemCard();
    updateOfficialChip();
    if (reveal) {
      const ul = $("problem-list");
      const item = ul.querySelector(".selected");
      if (item) {
        ul.scrollTop += item.getBoundingClientRect().top - ul.getBoundingClientRect().top -
          (ul.clientHeight - item.clientHeight) / 2;
      }
    }
  }

  function renderProblemCard() {
    const card = $("problem-card");
    const p = state.selected;
    if (!p) {
      card.innerHTML = '<p class="hint">Select a problem in the list.</p>';
      return;
    }
    const notes = (p.notes || []).map((n) => `<p class="note">${escapeHtml(n)}</p>`).join("");
    const description = p.description ? `<p class="hint">${escapeHtml(p.description)}</p>` : "";
    const reference = p.best_known === null || p.best_known === undefined ? "" :
      `<dt>${p.kind === "builtin" ? "Best known value" : "Reference value"}</dt><dd>${fmtNum(p.best_known)}</dd>`;
    const suite = p.official_budget ? `<dt>Suite budget</dt><dd>${fmtInt(p.official_budget)} evaluations</dd>` : "";
    const tables = p.needs_tables && !state.tablesInstalled ?
      '<p class="note">This problem uses data tables of the official code. The first run downloads them once ' +
      "(a file of 42,941 bytes from the organizers' repository).</p>" : "";
    card.innerHTML = `<h3>${escapeHtml(p.id)} ${escapeHtml(p.name)}</h3>${description}
      <dl class="facts">
        <dt>Category</dt><dd>${escapeHtml(categoryLabel(p.category))}</dd>
        <dt>Variables</dt><dd>${p.dimension}</dd>
        <dt>Constraints</dt><dd>${p.n_ineq} inequality, ${p.n_eq} equality</dd>
        ${reference}${suite}
      </dl>${tables}${notes}`;
  }

  function updateOfficialChip() {
    const chip = $("official-budget");
    if (state.mode === "library" && state.selected && state.selected.official_budget) {
      chip.hidden = false;
      chip.dataset.budget = String(state.selected.official_budget);
      chip.textContent = `Suite budget (${fmtInt(state.selected.official_budget)})`;
    } else {
      chip.hidden = true;
    }
  }

  /* User-defined problems */

  function makeInput(cls, type, value, label, placeholder) {
    const input = document.createElement("input");
    input.type = type;
    input.className = cls;
    input.value = value === undefined || value === null ? "" : String(value);
    input.setAttribute("aria-label", label);
    if (placeholder) input.placeholder = placeholder;
    input.autocomplete = "off";
    input.spellcheck = false;
    input.addEventListener("input", customChanged);
    return input;
  }

  // Bounds are text fields. A browser drops the comma of 0,5 in a number field, and 5 would be used.
  function makeBound(cls, value, label) {
    const input = makeInput(cls, "text", value, label);
    input.inputMode = "decimal";
    return input;
  }

  function removeButton(label, onClick) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "icon-btn";
    b.setAttribute("aria-label", label);
    b.textContent = "×";
    b.addEventListener("click", onClick);
    return b;
  }

  function addVariableRow(v) {
    v = v || {};
    const tbody = $("var-rows");
    const tr = document.createElement("tr");
    const n = tbody.children.length + 1;
    const cells = [
      makeInput("v-name", "text", v.name !== undefined ? v.name : `x${n}`, "Variable name"),
      makeBound("v-lower", v.lower !== undefined ? v.lower : 0, "Lower bound"),
      makeBound("v-upper", v.upper !== undefined ? v.upper : 1, "Upper bound"),
      makeInput("v-unit", "text", v.unit || "", "Unit, optional", "unit"),
    ];
    cells.forEach((el) => {
      const td = document.createElement("td");
      td.appendChild(el);
      tr.appendChild(td);
    });
    const td = document.createElement("td");
    td.appendChild(removeButton("Remove this variable", () => { tr.remove(); customChanged(); }));
    tr.appendChild(td);
    tbody.appendChild(tr);
  }

  function addConstraintRow(text) {
    const row = document.createElement("div");
    row.className = "constraint-row";
    row.appendChild(makeInput("c-text", "text", text || "", "Constraint", "x1 + x2 <= 10"));
    row.appendChild(removeButton("Remove this constraint", () => { row.remove(); customChanged(); }));
    $("constraint-rows").appendChild(row);
  }

  function readCustomSpec() {
    return {
      name: $("custom-name").value.trim(),
      variables: Array.from($("var-rows").children).map((tr) => ({
        name: tr.querySelector(".v-name").value.trim(),
        lower: tr.querySelector(".v-lower").value.trim(),
        upper: tr.querySelector(".v-upper").value.trim(),
        unit: tr.querySelector(".v-unit").value.trim(),
      })),
      objective: $("objective").value.trim(),
      constraints: Array.from(document.querySelectorAll("#constraint-rows .c-text")).map((i) => i.value.trim()).filter(Boolean),
    };
  }

  function setMessage(kind, text) {
    const m = $("custom-message");
    m.className = "message" + (kind ? " " + kind : "");
    m.textContent = text;
  }

  function customChanged() {
    setMessage("", "");
    keepCustom();
  }

  // The browser keeps the typed problem and the open tab until this page is closed, so that loading the page
  // again does not remove them.
  function keepCustom() {
    if (!state.defaults) return;
    try {
      sessionStorage.setItem(STORED, JSON.stringify({ mode: state.mode, spec: readCustomSpec() }));
    } catch (e) {
      /* loading the page again then removes the typed problem */
    }
  }

  function keptCustom() {
    try {
      const kept = JSON.parse(sessionStorage.getItem(STORED));
      return kept && Array.isArray(kept.spec.variables) && Array.isArray(kept.spec.constraints) ? kept : null;
    } catch (e) {
      return null;
    }
  }

  function fillCustom(spec) {
    $("custom-name").value = spec.name;
    $("var-rows").innerHTML = "";
    spec.variables.forEach(addVariableRow);
    $("objective").value = spec.objective;
    $("constraint-rows").innerHTML = "";
    spec.constraints.forEach(addConstraintRow);
    customChanged();
  }

  function sameProblem(a, b) {
    const content = (s) => JSON.stringify([s.name, s.variables.map((v) => [v.name, Number(v.lower), Number(v.upper), v.unit]),
      s.objective, s.constraints]);
    return content(a) === content(b);
  }

  // Loads the chosen example. A problem that the user has typed is replaced only after a question.
  function loadExample() {
    const example = state.examples[$("example-select").value];
    if (!example) return;
    const typed = readCustomSpec();
    const written = typed.name || typed.objective || typed.constraints.length || typed.variables.some((v) => v.name);
    const own = written && !Object.values(state.examples).some((e) => sameProblem(e, typed));
    if (own && !window.confirm("Replace the problem in the editor with this example?")) return;
    fillCustom(example);
  }

  async function checkCustom(quiet) {
    try {
      const r = await post("/api/check", { spec: readCustomSpec() });
      if (!r.ok) {
        setMessage("error", sentence(r.error));
        return false;
      }
      if (!state.running && $("status").textContent === CORRECT_FIRST) setStatus("", "");
      const warnings = (r.warnings || []).map(sentence).join(" ");
      if (!quiet || warnings) {
        const plural = (k, word) => `${k} ${word}${k === 1 ? "" : "s"}`;
        setMessage(warnings ? "error" : "ok",
          `The problem is valid, with ${plural(r.dimension, "variable")}, ${plural(r.n_ineq, "inequality constraint")} and ${plural(r.n_eq, "equality constraint")}.` +
          (warnings ? ` Warning. ${warnings}` : ""));
      }
      return true;
    } catch (e) {
      setMessage("error", e.message);
      return false;
    }
  }

  /* Settings */

  function fillSettings(s) {
    SETTING_KEYS.forEach((k) => { $("s-" + k).value = s[k]; });
    updateSettingsHint();
  }

  function readSettings() {
    const s = {};
    SETTING_KEYS.forEach((k) => {
      const v = $("s-" + k).value.trim();
      if (v !== "") s[k] = v;
    });
    return s;
  }

  function updateSettingsHint() {
    const entered = (key) => Number($("s-" + key).value.trim() ||
      (state.defaults ? state.defaults.settings[key] : ""));                 // an empty field stands for the default
    const n = entered("population");
    const beta = entered("clone_factor");
    const share = entered("newcomer_share");
    const hint = $("per-generation");
    if (!(Number.isInteger(n) && n >= 2 && n <= 100000 && beta > 0 && share >= 0 && share < 1)) {
      hint.textContent = "";
      return;
    }
    const best = Math.max(1, Math.floor(beta * n + 0.5));
    const proportional = !state.defaults || state.defaults.settings.cloning === "proportional";
    let clones = best;
    if (proportional) {
      for (let i = 2; i <= n; i++) clones += Math.floor((beta * n) / i + 0.5);
    } else {
      clones = n * best;
    }
    const newcomers = Math.min(n - 1, Math.floor(share * n + 0.5));
    hint.textContent = `Each generation evaluates ${fmtInt(clones)} copies (${best} of the best design` +
      `${proportional ? ", fewer of the others" : ", the same of every design"}) and ${newcomers} new random ` +
      `designs, ${fmtInt(clones + newcomers)} evaluations in all. With constraints, the repair adds D + 1 ` +
      `evaluations for D variables whenever the best design has changed, and one for each repair step.`;
  }

  /* Running */

  function setStatus(text, kind) {
    const s = $("status");
    s.textContent = text;
    s.className = "status" + (kind ? " " + kind : "");
  }

  // The buttons are only marked as disabled, because a disabled button would lose the focus of the keyboard.
  function setRunning(running) {
    state.running = running;
    $("run").setAttribute("aria-disabled", String(running));
    $("stop").setAttribute("aria-disabled", String(!running));
  }

  function validateInputs() {
    const maxBudget = state.defaults ? state.defaults.max_budget : 2000000;
    const maxRuns = state.defaults ? state.defaults.max_runs : 50;
    const whole = (id) => (/^\d+$/.test($(id).value.trim()) ? Number($(id).value) : NaN);   // 10.000 is not ten
    const budget = whole("budget");
    const runs = whole("runs");
    const seed = $("seed").value.trim();
    if (!Number.isInteger(budget) || budget < 1 || budget > maxBudget) {
      return `The budget must be a whole number from 1 to ${fmtInt(maxBudget)}, written without a point or a comma.`;
    }
    if (!Number.isInteger(runs) || runs < 1 || runs > maxRuns) {
      return `The number of runs must be a whole number from 1 to ${maxRuns}.`;
    }
    if ($("seed").validity.badInput || (seed !== "" && !Number.isSafeInteger(whole("seed")))) {
      return "The seed must be a whole number from 0 to 9007199254740991, or empty for a random seed.";
    }
    if (seed !== "" && !Number.isSafeInteger(whole("seed") + (runs - 1))) {
      return "The seed of the last run would be larger than 9007199254740991. Choose a smaller seed or fewer runs.";
    }
    return "";
  }

  async function startRun() {
    if (state.running) return;
    let problem = null;
    if (state.mode === "library") {
      if (state.selected) problem = { kind: state.selected.kind, key: state.selected.key };
    } else {
      problem = { kind: "custom", spec: readCustomSpec() };
    }
    if (!problem) {
      setStatus("Select a problem first.", "error");
      return;
    }
    const invalid = validateInputs();
    if (invalid) {
      setStatus(invalid, "error");
      return;
    }
    setRunning(true);
    if (problem.kind === "custom" && !(await checkCustom(true))) {
      setRunning(false);
      setStatus(CORRECT_FIRST, "error");
      return;
    }
    const seedText = $("seed").value.trim();
    const payload = {
      problem, budget: Number($("budget").value), runs: Number($("runs").value),
      seed: seedText === "" ? null : Number(seedText), settings: readSettings(),
    };
    setStatus("Starting.", "");
    try {
      const r = await post("/api/run", payload);
      state.jobId = r.id;
      state.job = null;
      clearTimeout(state.timer);
      poll();
    } catch (e) {
      setRunning(false);
      setStatus(e.message, "error");
    }
  }

  async function poll() {
    const id = state.jobId;
    if (!id) return;
    try {
      const job = await api(`/api/jobs/${id}`);
      if (id !== state.jobId) return;
      if (!state.job && job.problem && state.problems.some((p) => p.key === job.problem.key)) {
        selectProblem(job.problem.key, true);
      }
      state.job = job;
      state.missed = 0;
      if (!state.tablesInstalled && job.problem.needs_tables && (job.runs_done || (job.current && job.current.evaluations))) {
        state.tablesInstalled = true;
        renderProblemCard();
      }
      if (job.status === "running" && !state.running) setRunning(true);
      renderJob(job);
      if (job.status === "running") {
        state.timer = setTimeout(poll, 400);
      } else {
        setRunning(false);
      }
    } catch (e) {
      state.missed += 1;
      if (state.running && state.missed < MISSED_ANSWERS) {
        state.timer = setTimeout(poll, 1000);
        return;
      }
      setRunning(false);
      setStatus(e.message, "error");
    }
  }

  async function stopRun() {
    if (!state.jobId || !state.running || $("stop").getAttribute("aria-disabled") === "true") return;
    $("stop").setAttribute("aria-disabled", "true");
    try {
      await post(`/api/jobs/${state.jobId}/stop`, {});
      setStatus("Stopping after the current batch of evaluations.", "");
    } catch (e) {
      $("stop").setAttribute("aria-disabled", String(!state.running));
      setStatus(e.message, "error");
    }
  }

  /* Results */

  function betterThan(a, b) {
    const fa = Number.isFinite(a.f) ? a.f : Infinity;
    const fb = Number.isFinite(b.f) ? b.f : Infinity;
    const va = Number.isFinite(a.violation) ? a.violation : Infinity;
    const vb = Number.isFinite(b.violation) ? b.violation : Infinity;
    return va < vb || (va === vb && fa < fb);
  }

  function statusBadge(status) {
    if (status === "feasible") return '<span class="badge ok">Yes</span>';
    return `<span class="badge bad">${status === "failed" ? "No usable result" : "No"}</span>`;
  }

  function bestResult(results) {
    return results.reduce((best, r) => (best === null || betterThan(r, best) ? r : best), null);
  }

  function allRuns(job) {
    const runs = job.results.map((r) => ({ history: r.history || [] }));
    if (job.current) runs.push({ history: job.current.history || [] });
    return runs;
  }

  function renderJob(job) {
    $("empty-results").hidden = true;
    $("results").hidden = false;
    const total = job.runs_total || 1;
    const partial = job.current ? Math.min(1, job.current.evaluations / job.budget) : 0;
    const fraction = job.status === "done" ? 1 : Math.min(1, (job.runs_done + partial) / total);
    $("progress-bar").style.width = `${(100 * fraction).toFixed(1)}%`;
    if (job.status === "running") {
      if (job.note) {
        setStatus(job.note, "");
      } else if (job.current) {
        setStatus(`Run ${job.runs_done + 1} of ${total}, ` +
          `${fmtInt(job.current.evaluations)} of ${fmtInt(job.budget)} evaluations.`, "");
      } else {
        setStatus(`Run ${Math.min(job.runs_done + 1, total)} of ${total} is starting.`, "");
      }
    } else if (job.status === "done") {
      const seconds = job.results.reduce((s, r) => s + (r.seconds || 0), 0);
      setStatus(`Finished ${job.runs_done} run${job.runs_done === 1 ? "" : "s"} in ${seconds.toFixed(seconds < 10 ? 2 : 1)} s.`, "");
    } else if (job.status === "stopped" && job.runs_done === 0) {
      setStatus("Stopped before a design was evaluated.", "");
    } else if (job.status === "stopped") {
      setStatus(`Stopped. ${job.runs_done} run${job.runs_done === 1 ? " is" : "s are"} reported, ` +
        "and the run that was stopped keeps the best design it had found.", "");
    } else if (job.status === "error") {
      setStatus(`The run failed. ${sentence(job.error)}`, "error");
    }
    renderTitle(job);
    renderCards(job);
    renderCharts(job);
    renderTables(job);
    renderSummary(job);
    renderRunsTable(job);
    renderExports(job);
  }

  function renderTitle(job) {
    const p = job.problem;
    const title = p.kind === "custom" ? p.name : `${p.id} ${p.name}`;
    const runs = job.runs_total === 1 ? "one run" : `${job.runs_total} runs`;
    $("results-of").textContent = `${title}, ${runs} of ${fmtInt(job.budget)} evaluations`;
  }

  function renderCards(job) {
    const box = $("summary-cards");
    const best = bestResult(job.results);
    let info = null;
    if (best) {
      info = { f: best.f, v: best.violation, evals: fmtInt(best.evaluations), seed: best.seed,
        seconds: best.seconds, status: best.status, gap: best.gap, failed: best.failed_evaluations };
    } else if (job.current && job.current.history.length) {
      const last = job.current.history[job.current.history.length - 1];
      info = { f: last[1], v: last[2], evals: `${fmtInt(last[0])} so far`, seed: job.current.seed,
        status: last[2] === 0 ? "feasible" : last[2] === null ? "failed" : "infeasible" };
    }
    if (!info) {
      box.innerHTML = "";
      return;
    }
    const cards = [
      ["Objective of the best design", fmtNum(info.f)],
      ["Feasible", statusBadge(info.status)],
      ["Mean constraint violation", fmtNum(info.v, 3)],
    ];
    const hasReference = job.problem.best_known !== null && job.problem.best_known !== undefined;
    const builtin = job.problem.kind === "builtin";
    if (hasReference) cards.push([builtin ? "Best known value" : "Reference value", fmtNum(job.problem.best_known)]);
    if (info.gap !== undefined && info.gap !== null) cards.push([builtin ? "Relative gap to best known" : "Relative gap to reference", fmtNum(info.gap, 3)]);
    if (job.results.length > 1) {
      const feasible = job.results.filter((r) => r.feasible).length;
      cards.push(["Feasible runs", `${feasible} of ${job.results.length}`]);
    }
    cards.push(["Evaluations", info.evals]);
    if (info.failed) cards.push(["Failed evaluations", fmtInt(info.failed)]);
    cards.push(["Seed", String(info.seed)]);
    if (info.seconds !== undefined) cards.push(["Run time", `${info.seconds.toFixed(2)} s`]);
    if (best && best.seconds > 0) {
      cards.push(["Evaluations per second", fmtInt(Math.round(best.evaluations / best.seconds))]);
      cards.push(["Time in the problem's functions", `${Math.round(100 * best.evaluation_seconds / best.seconds)} %`]);
    }
    box.innerHTML = cards.map(([label, value]) => `<div class="card"><div class="label">${label}</div><div class="value">${value}</div></div>`).join("");
  }

  function niceStep(range, count) {
    const raw = range / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10;
    return step * mag;
  }

  function linearTicks(lo, hi, count) {
    if (!(hi > lo)) return [lo];
    const step = niceStep(hi - lo, count);
    const first = Math.ceil(lo / step - 1e-9);
    const number = Math.floor(hi / step + 1e-9) - first + 1;
    const ticks = [];
    for (let i = 0; i < Math.min(number, 5 * count); i++) ticks.push((first + i) * step);
    return ticks;
  }

  function drawChart(svg, series, opts) {
    const ns = "http://www.w3.org/2000/svg";
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const box = svg.getBoundingClientRect();
    const W = Math.max(280, Math.round(box.width || 600));
    const H = Math.max(120, Math.round(box.height || 260));
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const m = { l: 74, r: 30, t: 10, b: 38 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const add = (tag, attrs, text) => {
      const el = document.createElementNS(ns, tag);
      Object.keys(attrs).forEach((k) => el.setAttribute(k, attrs[k]));
      if (text !== undefined) el.textContent = text;
      svg.appendChild(el);
      return el;
    };
    const usable = (y) => Number.isFinite(y) && (!opts.logY || y > 0);
    const ys = [];
    series.forEach((s) => s.points.forEach((p) => { if (usable(p[1])) ys.push(p[1]); }));
    const sx = (x) => m.l + (x / opts.xMax) * pw;
    const xTicks = linearTicks(0, opts.xMax, Math.max(2, Math.floor(pw / 110)));
    xTicks.forEach((t) => {
      const x = sx(t);
      add("line", { x1: x, y1: m.t, x2: x, y2: m.t + ph, class: "grid-line" });
      add("text", { x, y: m.t + ph + 15, "text-anchor": "middle", class: "tick-text" }, fmtInt(t));
    });
    add("line", { x1: m.l, y1: m.t + ph, x2: m.l + pw, y2: m.t + ph, class: "axis-line" });
    add("line", { x1: m.l, y1: m.t, x2: m.l, y2: m.t + ph, class: "axis-line" });
    add("text", { x: m.l + pw / 2, y: H - 5, "text-anchor": "middle", class: "axis-title" }, "Evaluations");
    add("text", { x: 14, y: m.t + ph / 2, "text-anchor": "middle", class: "axis-title",
      transform: `rotate(-90 14 ${m.t + ph / 2})` }, opts.yTitle);
    if (!ys.length) {
      const lines = (opts.empty || "").split("\n");
      lines.forEach((line, i) => add("text", { x: m.l + pw / 2, y: m.t + ph / 2 + 17 * (i - (lines.length - 1) / 2),
        "text-anchor": "middle", class: "empty-text" }, line));
      return;
    }
    let lo = Math.min(...ys);
    let hi = Math.max(...ys);
    let sy;
    let ticks;
    let label;
    if (opts.logY) {
      let a = Math.floor(Math.log10(lo));
      let b = Math.ceil(Math.log10(hi));
      if (a === b) { a -= 1; b += 1; }
      const step = Math.max(1, Math.ceil((b - a) / 6));
      ticks = [];
      for (let k = a; k <= b; k += step) ticks.push(Math.pow(10, k));
      sy = (y) => m.t + ph - ((Math.log10(y) - a) / (b - a)) * ph;
      label = (t) => {
        const k = Math.round(Math.log10(t));
        return k === 0 ? "1" : `1e${k}`;
      };
    } else {
      const size = Math.max(Math.abs(lo), Math.abs(hi));
      if (hi - lo <= 1e-9 * size) {
        // Values that agree to nine digits are drawn as a constant; a finer axis could not be labeled.
        const pad = size * 0.05 || 1;
        lo -= pad;
        hi += pad;
      } else {
        const pad = (hi - lo) * 0.06;
        lo -= pad;
        hi += pad;
      }
      ticks = linearTicks(lo, hi, 5);
      const step = ticks.length > 1 ? ticks[1] - ticks[0] : niceStep(hi - lo, 5);
      sy = (y) => m.t + ph - ((y - lo) / (hi - lo)) * ph;
      label = (t) => fmtTick(t, step);
    }
    ticks.forEach((t) => {
      const y = sy(t);
      if (y < m.t - 0.5 || y > m.t + ph + 0.5) return;
      add("line", { x1: m.l, y1: y, x2: m.l + pw, y2: y, class: "grid-line" });
      add("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", class: "tick-text" }, label(t));
    });
    series.forEach((s) => {
      const pts = s.points.filter((p) => usable(p[1]));
      if (!pts.length) return;
      if (pts.length === 1) add("circle", { cx: sx(pts[0][0]).toFixed(1), cy: sy(pts[0][1]).toFixed(1), r: 3, fill: s.color });
      let d = `M${sx(pts[0][0]).toFixed(1)},${sy(pts[0][1]).toFixed(1)}`;
      for (let i = 1; i < pts.length; i++) d += `H${sx(pts[i][0]).toFixed(1)}V${sy(pts[i][1]).toFixed(1)}`;
      add("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width, "stroke-opacity": s.opacity, "stroke-linejoin": "round" });
    });
  }

  function renderCharts(job) {
    if (!job || $("results").hidden) return;
    const runs = allRuns(job);
    const many = job.runs_total > 1;
    const color = cssVar("--series-a");
    const width = many ? 1.3 : 2;
    const opacity = many ? 0.7 : 1;
    const objective = runs.map((r) => ({ color, width, opacity,
      points: r.history.filter((p) => p[2] === 0 && p[1] !== null).map((p) => [p[0], p[1]]) }));
    const violation = runs.map((r) => ({ color, width, opacity,
      points: r.history.filter((p) => p[2] !== null && p[2] > 0).map((p) => [p[0], p[2]]) }));
    const values = objective.flatMap((s) => s.points.map((p) => p[1]));
    const canLog = values.length > 0 && values.every((y) => y > 0);
    const logBox = $("log-scale");
    logBox.disabled = !canLog;
    if (!canLog) logBox.checked = false;
    drawChart($("chart-objective"), objective, { xMax: job.budget, logY: logBox.checked, yTitle: "Objective",
      empty: job.status === "running" ? "No feasible design has been found yet." :
        job.status === "error" ? "No finished run has a feasible design." : "No feasible design was found." });
    const started = runs.some((r) => r.history.length);
    const met = runs.some((r) => r.history.some((p) => p[2] === 0));
    drawChart($("chart-violation"), violation, { xMax: job.budget, logY: true, yTitle: "Violation",
      empty: met ? "The best design met every constraint\nfrom the first evaluations shown."
        : started ? "No evaluation has given a usable result." : "" });
    $("legend").innerHTML = many ? `<span><i style="background:${color}"></i>One line per run</span>` : "";
  }

  function renderTables(job) {
    const best = bestResult(job.results);
    const designTable = $("design-table");
    const constraintTable = $("constraint-table");
    if (!best) {
      const reason = job.status === "running" ? "The best design is listed when the first run finishes." :
        job.status === "error" ? "The run ended with an error, and its designs were not kept." : "No design was evaluated.";
      designTable.innerHTML = `<tbody><tr><td>${reason}</td></tr></tbody>`;
      constraintTable.innerHTML = "";
      $("derived-box").hidden = true;
      return;
    }
    if (best.status === "failed") {
      designTable.innerHTML = "<tbody><tr><td>No design is listed, because no evaluation gave a usable result.</td></tr></tbody>";
      constraintTable.innerHTML = "";
      $("derived-box").hidden = true;
      return;
    }
    const p = job.problem;
    const rows = best.x.map((x, i) => {
      const lo = p.lower[i];
      const hi = p.upper[i];
      const tol = 1e-9 * (hi - lo);
      const note = Math.abs(x - lo) <= tol ? "at lower bound" : Math.abs(hi - x) <= tol ? "at upper bound" : "";
      return `<tr><td>${escapeHtml(p.variables[i])}</td><td class="num">${fmtNum(x, 10)}</td><td class="num">${fmtNum(lo)}</td>` +
        `<td class="num">${fmtNum(hi)}</td><td>${escapeHtml(p.units[i] || "")}</td><td>${note}</td></tr>`;
    });
    designTable.innerHTML = '<thead><tr><th>Variable</th><th class="num">Value</th><th class="num">Lower</th>' +
      `<th class="num">Upper</th><th>Unit</th><th>Note</th></tr></thead><tbody>${rows.join("")}</tbody>`;
    const derived = best.derived || [];
    $("derived-box").hidden = derived.length === 0 && !best.derived_error;
    if (best.derived_error) {
      $("derived-table").innerHTML = "<tbody><tr><td>The function that computes these values failed. " +
        `${escapeHtml(best.derived_error)}</td></tr></tbody>`;
    } else if (derived.length) {
      $("derived-table").innerHTML = '<thead><tr><th>Quantity</th><th class="num">Value</th>' +
        '<th class="num">True or reference value</th><th>Unit</th></tr></thead><tbody>' +
        derived.map((d) => `<tr><td>${escapeHtml(d.label)}</td><td class="num">${fmtNum(d.value, 6)}</td>` +
          `<td class="num">${d.reference === null || d.reference === undefined ? "" : fmtNum(d.reference, 6)}</td>` +
          `<td>${escapeHtml(d.unit)}</td></tr>`).join("") + "</tbody>";
    }
    const labels = p.constraint_labels;
    const items = best.g.map((value, i) => ({ label: labels[i], kind: "ineq", value }))
      .concat(best.h.map((value, j) => ({ label: labels[best.g.length + j], kind: "eq", value })));
    if (!items.length) {
      constraintTable.innerHTML = "<tbody><tr><td>The problem has no constraints.</td></tr></tbody>";
      return;
    }
    const body = items.map((c) => {
      const ok = c.value !== null && (c.kind === "ineq" ? c.value <= 0 : Math.abs(c.value) <= EQUALITY_TOLERANCE);
      const requirement = c.kind === "ineq" ? "at most 0" : "within 0.0001 of 0";
      return `<tr><td class="text">${escapeHtml(c.label)}</td><td>${requirement}</td><td class="num">${fmtNum(c.value, 6)}</td>` +
        `<td>${ok ? '<span class="badge ok">Satisfied</span>' : '<span class="badge bad">Violated</span>'}</td></tr>`;
    }).join("");
    const meaning = p.kind !== "custom" ? "" :
      "<caption>The value is a - b for a constraint a &lt;= b or a = b, and b - a for a &gt;= b.</caption>";
    constraintTable.innerHTML = `${meaning}<thead><tr><th>Constraint</th><th>Value must be</th><th class="num">Value</th>` +
      `<th>Status</th></tr></thead><tbody>${body}</tbody>`;
  }

  function renderSummary(job) {
    const box = $("summary-box");
    const s = job.summary;
    const failed = s && s.failed ? `<p class="message error">${s.failed} of ${s.runs} run${s.runs === 1 ? "" : "s"} gave no usable result, ` +
      "because the objective or a constraint had no finite value at every evaluated design.</p>" : "";
    if (!s || !s.runs || s.runs < 2) {
      box.innerHTML = failed;
      return;
    }
    const cell = (r) => (r.status === "failed" ? "no usable result" : `${fmtNum(r.f)}${r.feasible ? "" : " (infeasible)"}`);
    box.innerHTML = `${failed}<div class="compare"><h3>Summary of ${s.runs} runs</h3>
      <div class="table-wrap"><table class="data"><thead><tr><th class="num">Feasible runs</th>
      <th class="num">Best run</th><th class="num">Median run</th><th class="num">Worst run</th></tr></thead>
      <tbody><tr><td class="num">${s.feasible} of ${s.runs}</td><td class="num">${cell(s.best)}</td>
      <td class="num">${cell(s.median)}</td><td class="num">${cell(s.worst)}</td></tr></tbody></table></div>
      <p class="hint">Runs are ordered by the feasibility rules. The search is random, so runs differ.` +
      `${s.runs % 2 ? "" : " For an even number of runs, the median run is the better of the two middle runs."}</p></div>`;
  }

  function renderRunsTable(job) {
    const box = $("runs-box");
    if (job.results.length < 2) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    const best = bestResult(job.results);
    const gap = job.problem.best_known !== null && job.problem.best_known !== undefined;
    const rows = job.results.slice().sort((a, b) => a.run - b.run).map((r) =>
      `<tr class="${r === best ? "best" : ""}"><td>${r.run + 1}</td>` +
      `<td class="num">${r.seed}</td><td>${statusBadge(r.status)}</td>` +
      `<td class="num">${fmtNum(r.f)}</td><td class="num">${fmtNum(r.violation, 3)}</td>` +
      (gap ? `<td class="num">${r.gap !== undefined && r.gap !== null ? fmtNum(r.gap, 3) : "n/a"}</td>` : "") +
      `<td class="num">${fmtInt(r.evaluations)}</td><td class="num">${r.seconds.toFixed(2)}</td></tr>`);
    $("runs-table").innerHTML = '<thead><tr><th>Run</th><th class="num">Seed</th><th>Feasible</th>' +
      '<th class="num">Objective</th><th class="num">Violation</th>' + (gap ? '<th class="num">Relative gap</th>' : "") +
      `<th class="num">Evaluations</th><th class="num">Seconds</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }

  function renderExports(job) {
    const ready = job.results.length > 0;
    [["export-json", "json"], ["export-csv", "csv"], ["export-history", "history"]].forEach(([id, format]) => {
      const a = $(id);
      if (ready) {
        a.href = `/api/jobs/${job.id}/export?format=${format}`;
        a.classList.remove("disabled");
        a.removeAttribute("aria-disabled");
      } else {
        a.removeAttribute("href");
        a.classList.add("disabled");
        a.setAttribute("aria-disabled", "true");
      }
    });
  }

  /* Start-up */

  async function init() {
    $("tab-library").addEventListener("click", () => setMode("library"));
    $("tab-custom").addEventListener("click", () => setMode("custom"));
    [$("tab-library"), $("tab-custom")].forEach((tab) => tab.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        const next = state.mode === "library" ? "custom" : "library";
        setMode(next);
        $(next === "library" ? "tab-library" : "tab-custom").focus();
      }
    }));
    $("category").addEventListener("change", renderProblemList);
    $("search").addEventListener("input", renderProblemList);
    $("problem-list").addEventListener("keydown", moveInList);
    $("add-var").addEventListener("click", () => addVariableRow());
    $("add-constraint").addEventListener("click", () => addConstraintRow(""));
    $("check-custom").addEventListener("click", () => checkCustom(false));
    $("objective").addEventListener("input", customChanged);
    $("custom-name").addEventListener("input", customChanged);
    $("load-example").addEventListener("click", loadExample);
    document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => {
      if (chip.dataset.budget) $("budget").value = chip.dataset.budget;
    }));
    SETTING_KEYS.forEach((k) => $("s-" + k).addEventListener("input", updateSettingsHint));
    $("reset-settings").addEventListener("click", () => { if (state.defaults) fillSettings(state.defaults.settings); });
    $("run").addEventListener("click", startRun);
    $("stop").addEventListener("click", stopRun);
    $("log-scale").addEventListener("change", () => { if (state.job) renderCharts(state.job); });
    $("about-open").addEventListener("click", () => {
      const d = $("about");
      if (typeof d.showModal === "function") d.showModal(); else d.setAttribute("open", "");
    });
    $("about-close").addEventListener("click", () => {
      const d = $("about");
      if (typeof d.close === "function") d.close(); else d.removeAttribute("open");
    });
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => { if (state.job) renderCharts(state.job); }, 150);
    });
    const kept = keptCustom();
    try {
      const [catalog, defaults] = await Promise.all([api("/api/problems"), api("/api/defaults")]);
      state.problems = catalog.problems;
      state.tablesInstalled = catalog.tables_installed;
      state.defaults = defaults;
      state.examples = defaults.examples || {};
      fillSettings(defaults.settings);
      renderCategories();
      const select = $("example-select");
      Object.keys(state.examples).forEach((k) => select.add(new Option(state.examples[k].name, k)));
      loadExample();
      const params = new URLSearchParams(window.location.search);
      const own = state.problems.find((p) => p.key.startsWith("PY"));
      selectProblem(own ? own.key : DEFAULT_PROBLEM, true);
      const asked = params.get("job");
      const named = asked && /^[0-9a-f]{12}$/.test(asked);
      if (named || defaults.latest) {
        state.jobId = named ? asked : defaults.latest;
        await poll();
      }
      if (state.job && state.job.problem.kind === "custom" && (named || !kept)) {
        fillCustom(state.job.problem.spec);
        setMode("custom");
      } else if (kept && !named) {
        fillCustom(kept.spec);
        setMode(kept.mode === "custom" ? "custom" : "library");
      }
    } catch (e) {
      setStatus(e.message, "error");
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
