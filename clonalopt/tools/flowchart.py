# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Flowchart of the clonal selection algorithm adapted to constrained engineering design.

Writes flowchart.pdf and flowchart.png to the folder given on the command line (default: the
static folder of the browser interface). Step numbers in the
labels follow de Castro and Von Zuben (2002), IEEE Trans. Evol. Comput. 6(3):239-251.
"""

from pathlib import Path as FilePath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon  # noqa: E402
from matplotlib.path import Path  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],  # comes with Matplotlib
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "pdf.fonttype": 42,
})

OUT = FilePath(__file__).resolve().parents[1] / "src" / "clonalopt" / "app" / "static"
ARROW = "#222222"
LW = 0.7
GAP = 0.27
WIDTH = 6.6
CX = 3.45
LOOP_X = 0.55

# gradient top, gradient bottom, border
STYLES = {
    "terminal": ("#F8D5E6", "#E07BAE", "#C0558E"),
    "io": ("#FFF2B3", "#FFD54F", "#D6B03A"),
    "process": ("#B8E3DA", "#5FB3A3", "#3F8F80"),
    "adapted": ("#D6D3F2", "#8F89DD", "#6C66B8"),
    "candidate": ("#C6E0FF", "#66AAFF", "#4A86D6"),
    "decision": ("#C3E3A8", "#7DB84E", "#5E9A35"),
    "display": ("#FFD9B0", "#FF9F40", "#E07B1A"),
}

NODES = [
    ("start", "terminal", 1.2, 0.34, ["Start"]),
    ("input", "io", 5.0, 0.78, [
        r"Minimize $f(\mathbf{x})$ subject to $g(\mathbf{x})\leq 0$, $h(\mathbf{x})=0$ and the variable bounds",
        r"Settings: $N$ antibodies, clone factor $\beta$, decay $\rho$, $d$ newcomers,",
        r"target share $P^{*}$, step factor $c$, $K$ repair steps, budget $B$"]),
    ("init", "process", 4.4, 0.52, [
        r"Create $N$ random antibodies (designs) within the bounds",
        "and evaluate each one (Step 2)"]),
    ("rank", "adapted", 4.7, 0.58, [
        "Rank the antibodies by the feasibility rules, feasible designs first",
        "(ordered by objective), then infeasible ones (ordered by violation)"]),
    ("clone", "process", 4.7, 0.52, [
        r"Clone the antibodies, with round($\beta N / r$) copies for the antibody of rank $r$,",
        "so that better antibodies are explored more (Steps 3 and 4)"]),
    ("hyper", "adapted", 4.7, 0.78, [
        r"Hypermutate each clone with a Gaussian step of size $\alpha=\min(1,\,s\,\exp(-\rho\,a))$,",
        r"with rank affinity $a$ in [0, 1], so better antibodies take smaller steps (Step 5).",
        "With the repair, one clone of the best antibody stays unchanged"]),
    ("eval", "process", 4.4, 0.52, [
        "Evaluate the clones (Step 6)",
        r"Every evaluation counts toward the budget $B$"]),
    ("repair", "adapted", 4.7, 0.58, [
        r"If the problem has constraints and $K>0$, repair the infeasible clones of the",
        r"best antibody with at most $K$ Newton steps along gradients computed at that antibody"]),
    ("resel", "adapted", 4.7, 0.58, [
        "Re-select, replacing each antibody by its best clone",
        "when that clone ranks higher (Step 7)"]),
    ("adapt", "candidate", 4.7, 0.52, [
        r"Multiply the step scale $s$ by $c$ (1.3) when more than the share $P^{*}$ (one fifth)",
        r"of the clones improved on their antibody, and divide it by $c$ when fewer did"]),
    ("replace", "process", 4.4, 0.52, [
        r"Replace the $d$ lowest-ranked antibodies by new random",
        "designs and evaluate them (Step 8)"]),
    ("decision", "decision", 2.0, 0.82, ["Evaluations", "left?"]),
    ("output", "display", 4.4, 0.58, [
        "Report the best design, its objective and constraint values,",
        "and the convergence curve"]),
    ("end", "terminal", 1.2, 0.34, ["End"]),
]

LEGEND = [
    ("process", "Step of the clonal selection algorithm CLONALG; step numbers follow "
                "de Castro and Von Zuben (2002)"),
    ("adapted", "Step changed or added in clonalopt (real-valued designs, feasibility rules, repair, "
                "one best clone per antibody)"),
    ("candidate", "Step-size control by the one-fifth success rule of evolution strategies"),
]


def make_patch(kind, cx, cy, w, h):
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    if kind == "terminal":
        return FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2.5}")
    if kind == "candidate":
        return FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}")
    if kind == "process":
        return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True)
    if kind == "io":
        s = 0.22
        return Polygon([(x0 + s, y1), (x1, y1), (x1 - s, y0), (x0, y0)], closed=True)
    if kind == "adapted":
        k = min(0.22, w / 4)
        return Polygon([(x0, cy), (x0 + k, y1), (x1 - k, y1), (x1, cy), (x1 - k, y0),
                        (x0 + k, y0)], closed=True)
    if kind == "decision":
        return Polygon([(cx, y1), (x1, cy), (cx, y0), (x0, cy)], closed=True)
    if kind == "display":
        a, r = 0.35, h / 2
        verts = [(x0, cy), (x0 + 0.15 * a, y1), (x0 + a, y1), (x1 - r, y1),
                 (x1 - r + 4 / 3 * r, y1), (x1 - r + 4 / 3 * r, y0), (x1 - r, y0),
                 (x0 + a, y0), (x0 + 0.15 * a, y0), (x0, cy), (x0, cy)]
        codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
                 Path.CURVE4, Path.CURVE4, Path.CURVE4,
                 Path.LINETO, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY]
        return PathPatch(Path(verts, codes))
    raise ValueError(kind)


def draw_node(ax, kind, cx, cy, w, h, lines, size=8.5):
    top, bottom, edge = STYLES[kind]
    patch = make_patch(kind, cx, cy, w, h)
    patch.set_facecolor("none")
    patch.set_edgecolor(edge)
    patch.set_linewidth(LW)
    patch.set_zorder(3)
    ax.add_patch(patch)
    cmap = LinearSegmentedColormap.from_list(kind, [top, bottom])
    gradient = np.linspace(0, 1, 256).reshape(-1, 1)
    image = ax.imshow(gradient, cmap=cmap, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2),
                      origin="upper", aspect="auto", interpolation="bilinear", zorder=2)
    image.set_clip_path(patch)
    if lines:
        ax.text(cx, cy, "\n".join(lines), ha="center", va="center", fontsize=size,
                linespacing=1.45, color="black", zorder=4)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=LW, mutation_scale=8,
                                shrinkA=0, shrinkB=0))


def main(out=OUT):
    heights = sum(h for *_, h, _ in NODES)
    legend_height = 0.35 + 0.3 * len(LEGEND)
    height = 0.2 + heights + GAP * (len(NODES) - 1) + legend_height + 0.15
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.set_autoscale_on(False)
    ax.axis("off")

    pos = {}
    y = height - 0.2
    for key, kind, w, h, lines in NODES:
        cy = y - h / 2
        pos[key] = (CX, cy, w, h)
        draw_node(ax, kind, CX, cy, w, h, lines)
        y = cy - h / 2 - GAP

    keys = [n[0] for n in NODES]
    for upper, lower in zip(keys[:-1], keys[1:]):
        _, cy_u, _, h_u = pos[upper]
        _, cy_l, _, h_l = pos[lower]
        arrow(ax, (CX, cy_u - h_u / 2), (CX, cy_l + h_l / 2))

    # loop back from the decision to the ranking step
    _, cy_d, w_d, h_d = pos["decision"]
    _, cy_r, w_r, _ = pos["rank"]
    x_left_d = CX - w_d / 2
    x_left_r = CX - w_r / 2
    ax.plot([x_left_d, LOOP_X, LOOP_X], [cy_d, cy_d, cy_r], color=ARROW, lw=LW,
            solid_joinstyle="miter", zorder=5)
    arrow(ax, (LOOP_X, cy_r), (x_left_r, cy_r))
    ax.text(x_left_d - 0.12, cy_d + 0.09, "Yes", ha="right", va="bottom", fontsize=8)
    ax.text(CX + 0.1, cy_d - h_d / 2 - 0.05, "No", ha="left", va="top", fontsize=8)

    _, cy_e, _, h_e = pos["end"]
    y = cy_e - h_e / 2 - 0.4
    for kind, label in LEGEND:
        draw_node(ax, kind, 0.85, y, 0.5, 0.2, [])
        ax.text(1.22, y, label, ha="left", va="center", fontsize=8)
        y -= 0.3

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "flowchart.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "flowchart.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(FilePath(sys.argv[1]) if len(sys.argv) > 1 else OUT)
