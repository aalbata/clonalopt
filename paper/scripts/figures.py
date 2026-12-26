# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Figures of the clonalopt paper, produced from the code and the result files.

Writes to the folder figures of the paper folder, the parent of this script's folder:
    architecture.pdf/.png   components of clonalopt and the flow of information
    flowchart.pdf/.png      steps of the search method
    rc_ladder.pdf/.png      circuit example: responses of the fitted ladder
    comparison.pdf/.png     feasible runs of clonalopt and six other optimizers on every problem
    cost.pdf/.png           run time and use of the evaluations against the number of variables
    rc_example.json         numbers of the circuit example quoted in the text
The interface screenshot is written by clonalopt/tools/screenshot.py.

Usage, from the repository folder, after evaluation.summarize:
    python paper/scripts/figures.py
"""

import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path[:0] = [str(ROOT / "rwcop" / "src"), str(ROOT / "clonalopt" / "src"), str(ROOT / "clonalopt" / "tools")]

import flowchart as fc  # noqa: E402

import rwcop  # noqa: E402

from clonalopt import Settings, optimize, rc_ladder  # noqa: E402

OUT = PAPER / "figures"
RESULTS = ROOT / "clonalopt" / "evaluation" / "results"
FONT = 8
# STIXGeneral comes with Matplotlib, so the figures do not depend on the fonts of the computer, and PDF
# files without compression do not depend on the library that would compress them.
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": FONT, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
                     "legend.frameon": False, "pdf.fonttype": 42, "pdf.compression": 0})

CATEGORIES = {
    "industrial chemical process": "Chemical\nprocesses",
    "process synthesis and design": "Process\nsynthesis",
    "mechanical engineering": "Mechanical design",
    "power system": "Power systems",
    "power electronics": "Power\nelectronics",
    "livestock feed ration": "Feed\nrations",
}
METHODS = {"clonalopt": "clonalopt", "es": "Evolution strategy", "de": "Differential evolution", "isres": "ISRES",
           "cmaes": "CMA-ES", "slsqp": "SLSQP", "random": "Random search"}
NAVY, RUST, TEAL, GRAY = "#1F3B73", "#B5562B", "#2A7F79", "#5B6770"
EXTRA_STYLES = {
    "manual": ("#F9C9DE", "#EE6FA6", "#C9558A"),
    "document": ("#E6D5EE", "#A780BF", "#8A63A3"),
}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def shape(kind, cx, cy, w, h):
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    if kind == "manual":
        s = 0.12
        return Polygon([(x0, y1), (x1, y1), (x1 - s, y0), (x0 + s, y0)], closed=True)
    if kind == "document":
        a = 0.06 * h
        xs = np.linspace(x1, x0, 60)
        ys = y0 + a + a * np.sin(2 * np.pi * (xs - x0) / w)
        return Polygon([(x0, y1), (x1, y1)] + list(zip(xs, ys)), closed=True)
    return fc.make_patch(kind, cx, cy, w, h)


def node(ax, kind, cx, cy, w, h, lines, size=FONT):
    top, bottom, edge = EXTRA_STYLES.get(kind) or fc.STYLES[kind]
    patch = shape(kind, cx, cy, w, h)
    patch.set_facecolor("none")
    patch.set_edgecolor(edge)
    patch.set_linewidth(0.6)
    patch.set_zorder(3)
    ax.add_patch(patch)
    cmap = LinearSegmentedColormap.from_list(kind, [top, bottom])
    image = ax.imshow(np.linspace(0, 1, 256).reshape(-1, 1), cmap=cmap, origin="upper", aspect="auto",
                      extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), interpolation="bilinear", zorder=2)
    image.set_clip_path(patch)
    if lines:
        ax.text(cx, cy, "\n".join(lines), ha="center", va="center", fontsize=size, linespacing=1.35, zorder=4)


def arrow(ax, start, end, both=False):
    ax.annotate("", xy=end, xytext=start, zorder=5,
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color="#222222", lw=0.6,
                                mutation_scale=7, shrinkA=0, shrinkB=0))


def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_autoscale_on(False)
    ax.axis("off")
    return fig, ax


def architecture():
    fig, ax = canvas(5.6, 3.2)
    left, mid, right = 0.98, 2.92, 4.66
    server, core, scripts = 2.42, 1.36, 0.36
    node(ax, "manual", right, 2.98, 1.3, 0.3, ["Engineer"])
    node(ax, "display", right, server, 1.72, 0.62, ["Browser page", "problem list, formula editor,", "settings, live charts, tables"])
    node(ax, "document", right, core, 1.4, 0.5, ["Result files", "JSON and CSV"])
    node(ax, "process", mid, server, 1.44, 0.62, ["Local server", "Python standard library,", "this computer only"])
    node(ax, "process", mid, core, 1.44, 0.78, ["Optimizer core", "clonal selection, repair,", "feasibility ranking,", "evaluation counting"])
    node(ax, "candidate", mid, scripts, 1.44, 0.46, ["Python scripts", "same functions, no page"])
    sources = [(core + 0.78, ["57 built-in problems", "checked against official code"]),
               (core, ["Problems typed as formulas", "parsed, never executed"]),
               (core - 0.78, ["Python functions", "loaded from the user's file"])]
    for y, lines in sources:
        node(ax, "io", left, y, 1.9, 0.46, lines)
    arrow(ax, (right, 2.98 - 0.15), (right, server + 0.31))
    arrow(ax, (mid + 0.72, server), (right - 0.86, server), both=True)
    arrow(ax, (mid, server - 0.31), (mid, core + 0.39), both=True)
    arrow(ax, (mid, scripts + 0.23), (mid, core - 0.39), both=True)
    arrow(ax, (right, server - 0.31), (right, core + 0.25))
    for y, _ in sources:
        arrow(ax, (left + 0.95 - 0.11, y), (mid - 0.72, core + 0.4 * (y - core)))
    save(fig, "architecture")


def flowchart():
    width = 5.6
    nodes = [
        ("start", "terminal", 1.0, 0.24, ["Start"]),
        ("input", "io", 4.6, 0.4, ["Minimize an objective under inequality constraints, equality constraints",
                                   r"and bounds, with settings $N$, $\beta$, $\rho$, $d$, $P^{*}$, $c$, $K$ and budget $B$"]),
        ("init", "process", 4.3, 0.4, [r"Create $N$ random antibodies (designs) in the scaled box $[0,1]^D$",
                                       r"and evaluate them (Step 2); set the step scale $s=1$"]),
        ("rank", "adapted", 4.5, 0.4, [r"Rank the antibodies by the feasibility rules and give the antibody",
                                       r"of rank $r$ ($r=1$ for the best) the affinity $a_r = 1 - (r-1)/(N-1)$"]),
        ("clone", "process", 4.3, 0.4, [r"Copy the antibodies, round$(\beta N/r)$ copies for the antibody",
                                        r"of rank $r$ (Steps 3 and 4)"]),
        ("mutate", "adapted", 4.5, 0.54, [r"Move each copy by a Gaussian step of size $\min(1,\,s\,\exp(-\rho a_r))$",
                                          "and reflect it into the box (Step 5). With the repair, one copy",
                                          "of the best antibody stays unchanged"]),
        ("eval", "process", 4.3, 0.26, ["Evaluate the copies (Step 6)"]),
        ("repair", "adapted", 4.5, 0.54, [r"If the problem has constraints and $K>0$, repair the copies of the",
                                          r"best antibody that violate a constraint by at most $K$ Newton steps",
                                          "along constraint gradients estimated at that antibody"]),
        ("resel", "adapted", 4.5, 0.4, ["Replace each antibody by its best copy",
                                        "when that copy ranks higher (Step 7)"]),
        ("adapt", "candidate", 4.5, 0.54, [r"Multiply $s$ by $c$ when more than the share $P^{*}=1/5$ of the copies",
                                           r"improved on their antibody and divide it by $c$ when fewer did;",
                                           r"keep $s$ between $10^{-8}$ and $\exp(\rho)$"]),
        ("replace", "process", 4.3, 0.4, [r"Replace the $d$ lowest-ranked antibodies by random",
                                          "designs and evaluate them (Step 8)"]),
        ("decision", "decision", 1.7, 0.52, ["Evaluations", "left?"]),
        ("output", "display", 4.0, 0.3, ["Report the best design, its objective and constraint values"]),
        ("end", "terminal", 1.0, 0.24, ["End"]),
    ]
    legend = [("process", "Step of the clonal selection algorithm CLONALG; step numbers follow de Castro and Von Zuben"),
              ("adapted", "Step changed or added in clonalopt"),
              ("candidate", "Step-size control by the one-fifth success rule of evolution strategies")]
    gap = 0.15
    height = 0.12 + sum(n[3] for n in nodes) + gap * (len(nodes) - 1) + 0.25 + 0.24 * len(legend)
    fig, ax = canvas(width, height)
    cx = 3.0
    pos = {}
    y = height - 0.08
    for key, kind, w, h, lines in nodes:
        cy = y - h / 2
        pos[key] = (cy, w, h)
        node(ax, kind, cx, cy, w, h, lines, size=7.5)
        y = cy - h / 2 - gap
    keys = [n[0] for n in nodes]
    for a, b in zip(keys[:-1], keys[1:]):
        arrow(ax, (cx, pos[a][0] - pos[a][2] / 2), (cx, pos[b][0] + pos[b][2] / 2))
    cy_d, w_d, h_d = pos["decision"]
    cy_r, w_r, _ = pos["rank"]
    loop_x = 0.3
    ax.plot([cx - w_d / 2, loop_x, loop_x], [cy_d, cy_d, cy_r], color="#222222", lw=0.6, zorder=5)
    arrow(ax, (loop_x, cy_r), (cx - w_r / 2, cy_r))
    ax.text(cx - w_d / 2 - 0.08, cy_d + 0.05, "Yes", ha="right", va="bottom", fontsize=7.5)
    ax.text(cx + 0.07, cy_d - h_d / 2 - 0.03, "No", ha="left", va="top", fontsize=7.5)
    cy_e, _, h_e = pos["end"]
    y = cy_e - h_e / 2 - 0.25
    for kind, label in legend:
        node(ax, kind, 0.62, y, 0.42, 0.16, [])
        ax.text(0.95, y, label, ha="left", va="center", fontsize=7.5)
        y -= 0.24
    save(fig, "flowchart")


def rc_ladder_example():
    problem = rc_ladder.make_problem()
    data = rc_ladder.load_data()
    result = optimize(problem, 10_000, Settings(), seed=1)
    freqs = data["frequencies"]
    fitted = rc_ladder.ladder_response(result.x, freqs)[0]
    cal, held = data["calibration"], data["held_out"]
    noise = data["generator"]["noise_fraction"] * data["scales"]
    rows = problem.derived(result.x)
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), constrained_layout=True)
    for j, (label, color, line, marker) in enumerate((("Node 1", NAVY, "-", "o"), ("Node 2", RUST, "--", "s"))):
        axes[0].loglog(freqs, np.abs(fitted[:, j]), color=color, lw=1.0, ls=line, label=f"{label}, fitted circuit")
        axes[0].loglog(freqs[cal], np.abs(data["observed"][cal, j]), marker, ms=2.6, mfc="none", mec=color,
                       mew=0.6, label=f"{label}, simulated measurements")
    axes[0].axhline(noise[1], color=GRAY, lw=0.7, ls=":")
    axes[0].text(1.0, 1.12 * noise[1], "noise level of node 2", ha="left", va="bottom", fontsize=6.5)
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Node voltage relative to source voltage")
    axes[0].legend(loc="lower left", fontsize=6.5, handlelength=1.8)
    admittance = 1e3 * np.abs(fitted[:, 2])
    axes[1].axhline(1e3 * noise[2], color=GRAY, lw=0.7, ls=":")
    axes[1].text(1e6, 1.12e3 * noise[2], "noise level", ha="right", va="bottom", fontsize=6.5)
    symbols = {"R1": "$R_1$", "R2": "$R_2$", "C1": "$C_1$", "C2": "$C_2$"}
    units = {"kilohm": r"k$\Omega$", "nanofarad": "nF"}
    values = [f"{symbols[r['label']]} {r['value']:.3f} ({r['reference']:.3f}) {units[r['unit']]}" for r in rows[:4]]
    axes[1].text(0.03, 0.97, f"Fitted (true) values: {values[0]},\n{values[1]}, {values[2]},\n{values[3]}\n"
                             f"Error of the three complex responses\nat the held-out frequencies: {rows[4]['value']:.2f} %",
                 transform=axes[1].transAxes, ha="left", va="top", fontsize=6.5, linespacing=1.3)
    axes[1].loglog(freqs, admittance, color="#2A7F79", lw=1.0, label="Fitted circuit")
    axes[1].set_ylim(6e-5, 30.0)  # room for the text above the curve
    axes[1].loglog(freqs[cal], 1e3 * np.abs(data["observed"][cal, 2]), "o", ms=2.6, mfc="none", mec="#2A7F79",
                   mew=0.6, label="Simulated measurements")
    axes[1].loglog(freqs[held], 1e3 * np.abs(data["clean"][held, 2]), "x", ms=2.6, color="#5B6770", mew=0.6,
                   label="Noise-free, held-out frequencies")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Input admittance magnitude (mS)")
    axes[1].legend(loc="lower right", fontsize=6.5, handlelength=1.6)
    for ax, letter in zip(axes, "ab"):
        ax.set_title(f"({letter})", fontsize=FONT)
    save(fig, "rc_ladder")
    record = {"seed": 1, "budget": 10_000, "evaluations": result.evaluations,
              "objective": result.f, "reference": problem.reference,
              "values": {r["label"]: {"fitted": r["value"], "true": r["reference"], "unit": r["unit"]} for r in rows[:4]},
              "held_out_error_percent": rows[4]["value"],
              "largest_relative_error": max(abs(r["value"] - r["reference"]) / r["reference"] for r in rows[:4])}
    (OUT / "rc_example.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")


def read(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def comparison():
    """Runs with a feasible design (shade) and medians near the best known value (dot), per problem."""
    runs, near = {}, {}
    for r in read("comparison.csv"):
        for method, prefix in (("clonalopt", "clonalopt"), (r["method"], "method")):
            key = method, r["budget"], int(r["problem"][2:])
            runs[key], near[key] = int(r[f"{prefix}_feasible_runs"]), r[f"{prefix}_near_best_known"] == "True"
    problems = rwcop.all_problems()
    most = max(runs.values())
    shades = LinearSegmentedColormap.from_list("runs", ["#FFFFFF", "#C9D3E6", "#7E95C4", NAVY])
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 3.5))
    fig.subplots_adjust(left=0.205, right=0.845, top=0.875, bottom=0.18, hspace=0.42)
    for ax, budget, letter in zip(axes, ("10000", "100000"), "ab"):
        grid = np.array([[runs[m, budget, p.number] for p in problems] for m in METHODS])
        image = ax.pcolormesh(np.arange(58) + 0.5, np.arange(len(METHODS) + 1) - 0.5, grid, cmap=shades, vmin=0, vmax=most,
                              edgecolors="#D5D9DE", linewidth=0.25)
        dots = [(p.number, i) for i, m in enumerate(METHODS) for p in problems if near[m, budget, p.number]]
        ax.plot([a for a, _ in dots], [b for _, b in dots], "o", ms=1.7, mfc="white", mec="none", zorder=3)
        ax.set_ylim(len(METHODS) - 0.5, -0.5)
        ax.set_yticks(range(len(METHODS)), METHODS.values(), fontsize=7)
        ax.set_xticks([1, *range(5, 58, 5), 57], [f"{k:02d}" for k in (1, *range(5, 58, 5), 57)], fontsize=6.5)
        ax.tick_params(length=2, pad=2)
        for i, m in enumerate(METHODS):
            feasible = sum(2 * n > most for n in grid[i])
            ax.text(61.9, i, f"{feasible}", ha="right", va="center", fontsize=7)
            ax.text(68.9, i, f"{sum(near[m, budget, p.number] for p in problems)}", ha="right", va="center", fontsize=7)
        ax.text(64.5, -2.12, "Number of problems", ha="center", va="bottom", fontsize=6.5)
        for x, heading in ((61.0, "feasible in\nmost runs"), (68.0, "near best\n(dots)")):
            ax.text(x, -0.72, heading, ha="center", va="bottom", fontsize=6.5, linespacing=1.0)
        ax.text(-0.29, 1.0, f"({letter})", transform=ax.transAxes, ha="left", va="center", fontsize=FONT)
        first = 1
        for category, label in CATEGORIES.items():
            size = sum(p.category == category for p in problems)
            if first > 1:
                ax.axvline(first - 0.5, color="#222222", lw=0.6)
            if ax is axes[0]:
                ax.text(first - 0.5 + size / 2, -0.72, label, ha="center", va="bottom", fontsize=6.5, linespacing=1.0)
            first += size
    axes[1].set_xlabel("Problem number, RC01 to RC57", fontsize=7, labelpad=2)
    bar = fig.colorbar(image, cax=fig.add_axes([0.205, 0.075, 0.3, 0.022]), orientation="horizontal", ticks=[0, 5, 10, 15, 20, 25])
    bar.ax.tick_params(labelsize=6.5, length=2, pad=1.5)
    bar.outline.set_linewidth(0.5)
    fig.text(0.525, 0.086, "Runs with a feasible design, out of 25", fontsize=6.5, ha="left", va="center")
    save(fig, "comparison")


def cost():
    """Run time against the number of variables, and what the evaluations are used for."""
    timing = [r for r in read("timing.csv") if r["method"] == "clonalopt"]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.45), constrained_layout=True, gridspec_kw={"width_ratios": [1.0, 1.12]})
    ax = axes[0]
    x = np.array([int(r["dimension"]) for r in timing])
    total = np.array([float(r["median_seconds"]) for r in timing])
    inside = np.array([float(r["median_problem_seconds"]) for r in timing])
    ax.loglog(x, total, "o", ms=2.8, mfc="none", mec=NAVY, mew=0.7, label="whole run")
    ax.loglog(x, inside, "x", ms=2.8, color=RUST, mew=0.7, label="problem functions")
    middle = statistics.median(total)
    ax.axhline(middle, color=GRAY, lw=0.6, ls="--")
    ax.text(1.85, middle * 1.08, f"median {middle:.2f} s", ha="left", va="bottom", fontsize=6.5)
    worst = int(np.argmax(total))
    ax.annotate(f"{timing[worst]['problem']}, {total[worst]:.2f} s", (x[worst], total[worst]), xytext=(-4, 4),
                textcoords="offset points", ha="right", va="bottom", fontsize=6.5)
    ax.set_xlim(1.7, 210)
    ax.set_ylim(inside.min() / 3, 6.0 * total.max())
    ax.set_xticks([2, 5, 10, 20, 50, 100, 158])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.text(1.85, 0.62 * ax.get_ylim()[1], "one marker per problem, median of 11 runs", ha="left", va="center", fontsize=6.5)
    ax.set_xlabel("Number of variables")
    ax.set_ylabel("Time for 10,000 evaluations (s)")
    ax.legend(loc="lower right", fontsize=6.5, handletextpad=0.2, borderaxespad=0.3)

    ax = axes[1]
    effort = [r for r in read("effort.csv") if int(r["inequality"]) + int(r["equality"]) > 0]
    classes = ((2, 5), (6, 10), (11, 30), (31, 64), (74, 158))
    parts = (("clones", "copies", "#C9D3E6", "black"), ("repair", "repair steps", "#7E95C4", "black"),
             ("gradients", "gradient estimates", NAVY, "white"), ("rest", "initial and random designs", "#FFFFFF", "black"))
    for shift, budget in ((-0.21, "1000"), (0.21, "10000")):
        for i, (low, high) in enumerate(classes):
            chosen = [r for r in effort if r["budget"] == budget and r["suite_budget"] == "False" and low <= int(r["variables"]) <= high]
            below = 0.0
            for name, label, color, ink in parts:
                names = ("initial", "newcomers") if name == "rest" else (name,)
                height = 100 * statistics.mean(sum(float(r[f"{n}_share"]) for n in names) for r in chosen)
                ax.bar(i + shift, height, 0.38, below, color=color, edgecolor="#222222", linewidth=0.4,
                       label=label if i == 0 and shift < 0 else None)
                if name != "rest" and height >= 6:
                    ax.text(i + shift, below + height / 2, f"{height:.0f}", ha="center", va="center", fontsize=6.5, color=ink)
                below += height
    ax.set_xticks(range(len(classes)), [f"{low} to {high}" for low, high in classes])
    ax.set_xlabel("Number of variables")
    ax.set_ylabel("Share of the evaluations (%)")
    ax.set_ylim(0, 109)
    ax.set_yticks(range(0, 101, 20))
    ax.text(2, 104.5, "left bars: 1,000 evaluations, right bars: 10,000", ha="center", va="center", fontsize=6.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncols=2, fontsize=6.5, handlelength=1.0, handletextpad=0.35,
              columnspacing=0.8, borderaxespad=0.0)
    for ax, letter in zip(axes, "ab"):
        ax.tick_params(labelsize=7)
        ax.set_title(f"({letter})", fontsize=FONT)
    save(fig, "cost")


if __name__ == "__main__":
    architecture()
    flowchart()
    rc_ladder_example()
    comparison()
    cost()
    print("figures written to", OUT)
