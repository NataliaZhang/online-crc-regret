"""Draw the paper's experiment figures from the saved results.

    python -m scripts.make_figures

Reads results/{manufacturing_mean,manufacturing_cvar,fraud,portfolio}.npz
and writes to figures/:

    main_experiments.png                             main text, all four panels
    appendix_manufacturing_trajectories.png          appendix, manufacturing (mean)
    appendix_manufacturing_oce_trajectories.png      appendix, manufacturing (CVaR)
    appendix_fraud_trajectories.png                  appendix, fraud detection
    appendix_fraud_roc.png                           appendix, fraud detection ROC
    appendix_portfolio_vol_target_trajectories.png   appendix, portfolio

A figure whose results are missing is skipped. Text is typeset with LaTeX.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.transforms  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
RC = {
    "text.usetex": True, "font.family": "serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}\usepackage{amssymb}",
    "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK_2, "axes.linewidth": 0.6, "xtick.color": INK_2,
    "ytick.color": INK_2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.labelcolor": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
}
COL_W, FULL_W = 3.25, 6.75          # column / text width, inches

# --- methods ----------------------------------------------------------------
# An OCE method key is "oce_" + the key of its base algorithm; both share a
# name and a marker.
NAMES = {"buffered_ogd": "Buffered OGD", "buffered_ogd_v": "Buffered OGD-V",
         "anytime_coco": "A-COCO", "tightened_anytime_coco": "Tightened A-COCO",
         "coco": "COCO", "cc": "CC", "rucc": "RUCC", "fixed": r"Fixed-$\hat\lambda$",
         "cost_ogd": "Cost-only OGD"}
#: the baselines: the safety-only CC, RUCC and Fixed lambda-hat, and cost-only OGD
BASELINES = ("cc", "rucc", "fixed", "cost_ogd")
#: per algorithm: (marker, line colour in the appendix figures, dash pattern)
STYLE = {
    "buffered_ogd": ("^", "#eb6834", (0, (6, 2))),
    "buffered_ogd_v": ("v", "#1baf7a", (0, (2, 1))),
    "anytime_coco": ("P", "#2a78d6", (0, ())),
    "tightened_anytime_coco": ("h", "#4a3aa7", (0, (5, 1.5))),
    "coco": ("X", "#e34948", (0, (4, 1.5))),
    "rucc": ("*", "#4a3aa7", (0, (4, 1.5))),
    "cc": ("D", "#52514e", (0, ())),
    "fixed": ("8", "#52514e", (0, (1, 1))),
    "cost_ogd": ("s", "#8a8984", (0, (5, 1.5, 1.2, 1.5))),
}
#: drawing order (Tightened A-COCO first, so A-COCO stays visible on top)
ORDER = ["buffered_ogd", "buffered_ogd_v", "tightened_anytime_coco", "anytime_coco", "coco",
         "rucc", "cc", "fixed", "cost_ogd"]
#: main figure: blue for decision-aware base algorithms, orange for OCE
#: methods, hollow grey for baselines
GROUP_COLOR = {"mean": "#2a78d6", "oce": "#eb6834", "baseline": "#8a8984"}
HOLLOW_AWARE = ("tightened_anytime_coco",)
TARGET_COLOR = INK
MISSED_TINT = "#e34948"


def base(key):
    return key[4:] if key.startswith("oce_") else key


def name(key, oce_prefix=False):
    label = NAMES[base(key)]
    return f"OCE {label}" if oce_prefix and key.startswith("oce_") else label


def group(key):
    if base(key) in BASELINES:
        return "baseline"
    return "oce" if key.startswith("oce_") else "mean"


def ordered(keys):
    return sorted(keys, key=lambda k: ORDER.index(base(k)))


def load(stem):
    path = RESULTS_DIR / f"{stem}.npz"
    return np.load(path) if path.exists() else None


# --- main figure ------------------------------------------------------------

#: (results file, title, methods, CVaR target?). In the CVaR panels the base
#: algorithms Buffered OGD and A-COCO (run against L_t <= alpha) are drawn
#: beneath their OCE versions.
MAIN_PANELS = [
    ("manufacturing_mean", "(a) Manufacturing, mean",
     ["buffered_ogd", "buffered_ogd_v", "anytime_coco", "tightened_anytime_coco", "cc",
      "cost_ogd"], False),
    ("manufacturing_cvar", "(b) Manufacturing, CVaR",
     ["buffered_ogd", "oce_buffered_ogd", "oce_buffered_ogd_v", "anytime_coco",
      "oce_anytime_coco", "rucc", "cc", "cost_ogd"], True),
    ("fraud", "(c) Fraud detection, mean",
     ["anytime_coco", "tightened_anytime_coco", "coco", "cc", "cost_ogd"], False),
    ("portfolio", "(d) Portfolio, CVaR",
     ["buffered_ogd", "oce_buffered_ogd", "oce_buffered_ogd_v", "anytime_coco",
      "oce_anytime_coco", "rucc", "fixed", "cost_ogd"], True),
]
MAIN_WIDTHS = (1.0, 1.06, 0.88, 1.06)
MAIN_LABEL_SIZE = 5.7
#: Heights in inches: the panels, the room below them (tick labels and the
#: risk symbol) and above them (titles and the two-row legend).
MAIN_PANEL_H, MAIN_BELOW, MAIN_ABOVE = 1.2, 0.40, 0.50

#: Axes of each panel. An axis is broken where a baseline lies far from the
#: decision-aware methods: `x` lists the horizontal segments (left to right)
#: in multiples of 1/T, `y` the vertical segments (bottom to top); `*_ratio`
#: are the segments' relative sizes. `x_abs` gives an unbroken horizontal
#: range directly.
AXES = {
    "manufacturing_mean": dict(x=[(-6, 128)], x_ratio=(1,), x_ticks=[(0, 0.025, 0.05)],
                               y=[(-0.02, 0.5), (94.5, 96.5)], y_ratio=(0.6, 0.4),
                               y_ticks=[(0, 0.2, 0.4), (95, 96)]),
    "manufacturing_cvar": dict(x=[(-8, 215)], x_ratio=(1,), x_ticks=[(0, 0.05, 0.1)],
                               y=[(-0.3, 6.3), (15, 105)], y_ratio=(0.6, 0.4),
                               y_ticks=[(0, 2, 4, 6), (25, 50, 75, 100)]),
    "fraud": dict(x_abs=[(0, 6.5e-4), (0.030, 0.034)], x_ratio=(0.88, 0.12),
                  x_ticks=[(0, 5e-4), (0.032,)],
                  y=[(-4e4, 1.1e6)], y_ratio=(1,), y_ticks=[(0, 2.5e5, 5e5, 7.5e5, 1e6)]),
    "portfolio": dict(x=[(0, 95), (165, 185)], x_ratio=(0.82, 0.18),
                      x_ticks=[(0, 0.005, 0.01), (0.02,)],
                      y=[(-1.94, -1.10), (1.80, 1.95)], y_ratio=(0.8, 0.2),
                      y_ticks=[(-1.8, -1.6, -1.4, -1.2), (1.9,)]),
}

#: Direct labels: key -> (text, dx, dy, ha, va[, relpos[, shrink]]), with
#: (dx, dy) the text anchor in points from the marker. A sixth entry draws a
#: thin grey leader from that point of the text box (fractions of its width and
#: height) to the marker; a seventh sets where it stops short of the marker
#: centre (points). (None,): no label, for a base run beneath its OCE marker
#: (labelled "(OCE) ...") and for Buffered OGD-V, which lies on Buffered OGD in (a).
LABELS = {
    "manufacturing_mean": {
        "buffered_ogd": ("Buffered OGD(-V)", 5, 0, "left", "center"),
        "buffered_ogd_v": (None,),
        "tightened_anytime_coco": ("Tightened A-COCO", 9.7, 12.5, "left", "center", (0, 0.5)),
        "cost_ogd": ("Cost-only OGD", 9.7, 5.5, "left", "center", (0, 0.5)),
        "anytime_coco": ("A-COCO", 5.6, -1.5, "left", "center"),
        "cc": ("CC", 5, 0, "left", "center"),
    },
    "manufacturing_cvar": {
        "oce_buffered_ogd_v": ("OCE Buffered\nOGD-V", -4.2, 4.2, "right", "top"),
        "oce_buffered_ogd": ("(OCE) Buffered\nOGD", -3.0, 13.8, "left", "bottom", (0.16, 0)),
        "cost_ogd": ("Cost-only\nOGD", 5.0, 9.7, "left", "bottom", (0, 0.25)),
        "oce_anytime_coco": ("(OCE)\nA-COCO", 7, -1.7, "left", "bottom", (0, 0.2)),
        "buffered_ogd": (None,),
        "anytime_coco": (None,),
        "rucc": ("RUCC", -5, 0, "right", "center"),
        "cc": ("CC", -5, 0, "right", "center"),
    },
    "fraud": {
        "tightened_anytime_coco": ("Tightened\nA-COCO", 5.7, 2, "left", "center"),
        "anytime_coco": ("A-COCO", -4.5, -4.7, "left", "top"),
        "coco": ("COCO", -3, 3, "right", "bottom"),
        "cc": ("CC", -6, 0, "right", "center"),
        "cost_ogd": ("Cost-only\nOGD", 4.3, 4, "right", "bottom"),
    },
    "portfolio": {
        "fixed": (r"Fixed-$\hat\lambda$", 6, -4, "right", "top"),
        "rucc": ("RUCC", -5, 0, "right", "center"),
        "oce_buffered_ogd_v": ("OCE Buffered OGD-V", 5.5, 4, "right", "bottom"),
        "oce_buffered_ogd": ("(OCE)\nBuffered\nOGD", -3.8, -3.6, "right", "center"),
        "buffered_ogd": (None,),
        "cost_ogd": ("Cost-only\nOGD", -5.6, 6.4, "right", "bottom", (1, 0), 3.7),
        "anytime_coco": ("A-COCO", -5.9, 8.0, "left", "bottom", (0.3, 0)),
        "oce_anytime_coco": ("OCE\nA-COCO", -2.3, -6.0, "left", "top", (0, 1)),
    },
}
#: patchA=None: the leader starts at the given point of the text box itself
LEADER = dict(arrowstyle="-", color="#9a9994", lw=0.5, patchA=None, shrinkA=1.0, shrinkB=3.2)
#: The shared legend, column by column (two rows, the baselines last).
LEGEND_COLUMNS = [["buffered_ogd", "oce_buffered_ogd"],
                  ["buffered_ogd_v", "oce_buffered_ogd_v"],
                  ["anytime_coco", "oce_anytime_coco"],
                  ["tightened_anytime_coco", "coco"],
                  ["rucc", "cc"],
                  ["fixed", "cost_ogd"]]


def mean_se(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0


def panel_data(stem, methods, cvar):
    """Points (key, x, x s.e., y, y s.e.): x is the empirical risk (mean safety
    loss, or CVaR for a CVaR target) and y the cumulative decision loss, each
    averaged over replications, and the panel's axis segments."""
    d = load(stem)
    T, alpha = int(d["T"]), float(d["alpha"])
    items = []
    for key in ordered(methods):
        x, xse = mean_se(d[f"{key}/risk"])
        y, yse = mean_se(d[f"{key}/cum_decision"])
        items.append((key, x, xse, y, yse))
    ax = AXES[stem]
    xsegs = ax["x_abs"] if "x_abs" in ax else [(a / T, b / T) for a, b in ax["x"]]
    for key, x, _, y, _ in items:      # every point must land in exactly one segment
        hits = [1 for y0, y1 in ax["y"] for x0, x1 in xsegs if x0 <= x <= x1 and y0 <= y <= y1]
        if len(hits) != 1:
            raise RuntimeError(f"{stem}: {key} at ({x:g}, {y:g}) is outside the drawn axes")
    beneath = {k for k in methods if cvar and group(k) == "mean"}   # base runs, CVaR panels
    return dict(stem=stem, cvar=cvar, alpha=alpha, items=items, xsegs=xsegs, ysegs=ax["y"],
                axes=ax, beneath=beneath)


def _decorate(ax, alpha, xlim, label=True):
    """The target x = alpha (dashed) and the tinted unsafe side x > alpha."""
    if alpha < xlim[1]:
        ax.axvspan(max(alpha, xlim[0]), xlim[1], color=MISSED_TINT, alpha=0.06, lw=0, zorder=0)
    if xlim[0] <= alpha <= xlim[1]:
        ax.axvline(alpha, color=TARGET_COLOR, ls="--", lw=0.8, zorder=3)
    ax.set_xlim(*xlim)
    if label:
        ax.annotate(r"$\alpha$", xy=(alpha, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(2, -1.5), textcoords="offset points", ha="left",
                    va="top", fontsize=7, color=TARGET_COLOR)


def _points(ax, items, ms, beneath=()):
    for key, x, xse, y, yse in items:
        marker = STYLE[base(key)][0]
        c = GROUP_COLOR[group(key)]
        if key == "cost_ogd":     # unfilled, so A-COCO stays visible inside it in (a), (b)
            ax.errorbar(x, y, xerr=xse or None, yerr=yse or None, fmt=marker, ms=ms * 1.15,
                        mew=0.9, color=c, mfc="none", mec=c, ecolor=c, elinewidth=0.7,
                        capsize=0, zorder=3.4)
            continue
        if base(key) in HOLLOW_AWARE:
            ax.errorbar(x, y, xerr=xse or None, yerr=yse or None, fmt=marker, ms=ms * 1.2,
                        mew=1.0, color=c, mfc="white", mec=c, ecolor=c, elinewidth=0.7,
                        capsize=0, zorder=3.5)
            continue
        ax.errorbar(x, y, xerr=xse or None, yerr=yse or None, fmt=marker, ms=ms,
                    mew=0.9, color=c, mfc=c if group(key) != "baseline" else "white", mec=c,
                    ecolor=c, elinewidth=0.7, capsize=0, zorder=3.9 if key in beneath else 4)


def _sci(v, _=None):
    """Tick text: plain below 10^4, a x 10^k above."""
    if v == 0 or abs(v) < 1e4:
        return f"${v:g}$"
    k = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** k
    return f"$10^{{{k}}}$" if np.isclose(m, 1) else f"${m:g}{{\\times}}10^{{{k}}}$"


def _sci_log(v, _=None):
    k = int(np.floor(np.log10(v)))
    m = v / 10 ** k
    return f"$10^{{{k}}}$" if np.isclose(m, 1) else f"${m:g}{{\\times}}10^{{{k}}}$"


def _break_marks(ax, where, size=4.5):
    """Diagonal break marks at spine ends, given in axes fraction."""
    d = 0.6
    for x, y in where:
        ax.plot([x], [y], transform=ax.transAxes, marker=[(-1, -d), (1, d)],
                markersize=size, linestyle="none", color=INK_2, mec=INK_2, mew=0.7,
                clip_on=False, zorder=10)


def _draw_panel(fig, gs, p, ms):
    """One axes per (vertical segment, horizontal segment); returns
    {(i, j): ax} with i = 0 the bottom segment."""
    xsegs, ysegs, items, axd = p["xsegs"], p["ysegs"], p["items"], p["axes"]
    nr, nc = len(ysegs), len(xsegs)
    panels = {}
    for i, (y0, y1) in enumerate(ysegs):
        for j, (x0, x1) in enumerate(xsegs):
            ax = fig.add_subplot(gs[nr - 1 - i, j])
            panels[i, j] = ax
            _points(ax, [it for it in items if x0 <= it[1] <= x1 and y0 <= it[3] <= y1], ms,
                    p["beneath"])
            ax.set_ylim(y0, y1)
            _decorate(ax, p["alpha"], (x0, x1), label=(i == nr - 1 and x0 <= p["alpha"] <= x1))
            ax.grid(True, which="major", color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.set_yticks(axd["y_ticks"][i])
            ax.set_xticks(axd["x_ticks"][j])
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_sci))
            if y1 >= 1e4:                            # one shared x 10^k
                ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
                ax.yaxis.get_offset_text().set_fontsize(6.5)
            else:
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_sci))
            if i > 0:
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            if j > 0:
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", which="both", left=False, labelleft=False)
            marks = []
            if i == 0 and nc > 1:
                marks.append((1, 0) if j == 0 else (0, 0))
            if j == 0 and i < nr - 1:
                marks.append((0, 1))
            if j == 0 and i > 0:
                marks.append((0, 0))
            _break_marks(ax, marks)
    return panels


def _compact(text, size):
    """`text` in the 10 pt design of Computer Modern scaled to `size`."""
    return "\n".join(r"{\font\lbl=ecrm1000 at %gpt\lbl %s}" % (size, line)
                     for line in text.split("\n"))


def _label_panel(panels, p, size):
    labels = LABELS[p["stem"]]
    for (i, j), ax in panels.items():
        (y0, y1), (x0, x1) = p["ysegs"][i], p["xsegs"][j]
        for key, x, _, y, _ in p["items"]:
            text, *at = labels[key]
            if text is None or not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            dx, dy, ha, va, *leader = at
            arrow = None
            if leader:                       # (relpos[, shrinkB])
                arrow = {**LEADER, "relpos": leader[0],
                         **({"shrinkB": leader[1]} if len(leader) > 1 else {})}
            ax.annotate(_compact(text, size), (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=size, color=INK, zorder=6, arrowprops=arrow)


def _legend_grid():
    handles, labels = [], []
    for col in LEGEND_COLUMNS:
        for k in col:
            if k is None:
                handles.append(Line2D([], [], ls="none"))
                labels.append("")
                continue
            c, hollow = GROUP_COLOR[group(k)], base(k) in HOLLOW_AWARE
            handles.append(Line2D([0], [0], ls="none", marker=STYLE[base(k)][0],
                                  ms=5.5 if hollow else 5.0, mew=0.9, color=c,
                                  mfc="white" if (hollow or group(k) == "baseline") else c,
                                  mec=c))
            labels.append(name(k, oce_prefix=True))
    return handles, labels, len(LEGEND_COLUMNS)


def main_figure():
    plt.rcParams.update(RC)
    ps = [panel_data(stem, methods, cvar) for stem, _, methods, cvar in MAIN_PANELS]
    fig_h = MAIN_BELOW + MAIN_PANEL_H + MAIN_ABOVE
    fig = plt.figure(figsize=(FULL_W, fig_h))
    outer = fig.add_gridspec(1, len(ps), left=0.075, right=0.995, bottom=MAIN_BELOW / fig_h,
                             top=(MAIN_BELOW + MAIN_PANEL_H) / fig_h,
                             width_ratios=MAIN_WIDTHS, wspace=0.28)
    panels = {}
    for k, ((stem, title, _, _), p) in enumerate(zip(MAIN_PANELS, ps)):
        gs = outer[0, k].subgridspec(len(p["ysegs"]), len(p["xsegs"]),
                                     width_ratios=p["axes"]["x_ratio"],
                                     height_ratios=p["axes"]["y_ratio"][::-1],
                                     wspace=0.16, hspace=0.12)
        panels[stem] = _draw_panel(fig, gs, p, ms=4.5)
        box = outer[0, k].get_position(fig)
        xc = (box.x0 + box.x1) / 2
        fig.text(xc, box.y1, title, fontsize=8, ha="center", va="bottom",
                 transform=matplotlib.transforms.offset_copy(fig.transFigure, fig, y=4,
                                                             units="points"))
        xlabel = (r"$\widehat{\mathrm{CVaR}}_\beta(L_1, \dots, L_T)$" if p["cvar"]
                  else r"$\frac{1}{T} \sum_{t=1}^{T} L_t$")
        fig.text(xc, box.y0, xlabel, fontsize=8, ha="center", va="top",
                 transform=matplotlib.transforms.offset_copy(fig.transFigure, fig, y=-14.5,
                                                             units="points"))
    box = outer[0, 0].get_position(fig)
    fig.text(0.0, (box.y0 + box.y1) / 2, "Cumulative decision cost", fontsize=8,
             rotation=90, ha="left", va="center")
    for (stem, _, _, _), p in zip(MAIN_PANELS, ps):
        _label_panel(panels[stem], p, MAIN_LABEL_SIZE)
    # a x10^k multiplier (fraud) goes inside its panel's top-left corner, since
    # above the panel is the title's place; a draw sets the multiplier's text
    fig.canvas.draw()
    for (stem, _, _, _), p in zip(MAIN_PANELS, ps):
        ax = panels[stem][len(p["ysegs"]) - 1, 0]
        off = ax.yaxis.get_offset_text()
        if off.get_text():
            off.set_visible(False)
            ax.text(0.015, 1.0, off.get_text(), transform=ax.transAxes, fontsize=6.5,
                    ha="left", va="top", color=INK_2)
    handles, labels, ncol = _legend_grid()
    # centred so the legend, a little wider than the panels, ends at their
    # right edge and the figure keeps its width
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.527, 1.0), ncol=ncol,
               frameon=False, handlelength=1.0, handletextpad=0.3, columnspacing=0.75,
               labelspacing=0.25, borderaxespad=0.0)
    _save(fig, "main_experiments")


# --- appendix figures -------------------------------------------------------

def _save(fig, stem):
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / f"{stem}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def _line(ax, x, y, key, lw=1.15):
    _, color, dash = STYLE[base(key)]
    ax.plot(x, y, color=color, lw=lw, ls=dash, alpha=0.95, zorder=3,
            dash_capstyle="butt", solid_capstyle="round")


def _legend(fig, keys, extra=(), ncol=6, y=-0.02):
    """A legend with more entries than `ncol` is set in two even rows."""
    n = len(keys) + len(extra)
    ncol = ncol if n <= ncol else -(-n // 2)
    handles = [Line2D([0], [0], color=STYLE[base(k)][1], ls=STYLE[base(k)][2], lw=1.4)
               for k in keys]
    labels = [name(k) for k in keys]
    for h, lab in extra:
        handles.append(h)
        labels.append(lab)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
               frameon=False, handlelength=2.6, columnspacing=1.2, handletextpad=0.5)


def _style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _target(ax, alpha):
    ax.axhline(alpha, color=TARGET_COLOR, ls="--", lw=0.9, zorder=4)
    ax.annotate(r"$\alpha$", xy=(1.0, alpha), xycoords=("axes fraction", "data"),
                xytext=(2, 0), textcoords="offset points", ha="left", va="center",
                fontsize=7, color=TARGET_COLOR)


TARGET_HANDLE = (Line2D([0], [0], color=TARGET_COLOR, ls="--", lw=0.9), r"target $\alpha$")


def appendix_manufacturing(d, cvar):
    T, alpha, beta = int(d["T"]), float(d["alpha"]), float(d["beta"])
    keys = ordered(["oce_buffered_ogd", "oce_buffered_ogd_v", "oce_anytime_coco", "rucc", "cc",
                    "cost_ogd"] if cvar else
                   ["buffered_ogd", "buffered_ogd_v", "anytime_coco", "tightened_anytime_coco",
                    "cc", "cost_ogd"])
    t = np.arange(1, T + 1)
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.05))

    ax = axes[0]
    for k in keys:
        _line(ax, t, d[f"{k}/avg_decision"], k)
    ax.set_ylabel(r"$\tfrac{1}{t}\textstyle\sum_{s\leq t}\ell_s(\lambda_s)$")
    ax.set_title("Average decision loss")

    ax = axes[1]
    if cvar:
        for k in keys:
            _line(ax, d["cvar_rounds"], d[f"{k}/running_cvar"], k)
        ax.set_ylabel(r"$\widehat{\mathrm{CVaR}}_{%g}(L_{1:t})$" % beta)
        ax.set_title(r"Running CVaR$_{%g}$ of the safety loss" % beta)
    else:
        for k in keys:
            _line(ax, t, d[f"{k}/avg_safety"], k)
        ax.set_ylabel(r"$\tfrac{1}{t}\textstyle\sum_{s\leq t}L_s(\lambda_s)$")
        ax.set_title("Average safety loss")
    ax.set_yscale("log")
    _target(ax, alpha)

    ax = axes[2]
    for k in keys:
        _line(ax, t, d[f"{k}/lambda_run0"], k, lw=1.0)
    ax.plot(t, d["demand_run0"], color=INK, lw=0.8, ls=(0, (1, 1.2)), zorder=5)
    ax.set_ylabel(r"$\lambda_t$")
    ax.set_title(r"Played $\lambda_t$ (one run)")
    top = max(float(np.max(d[f"{k}/lambda_run0"][T // 20:])) for k in keys)
    ax.set_ylim(0, min(1.0, 1.15 * top))

    for ax in axes:
        ax.set_xlabel(r"$t$")
        ax.set_xlim(1, T)
        _style(ax)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    demand = (Line2D([0], [0], color=INK, lw=0.8, ls=(0, (1, 1.2))), r"demand $r_t$")
    _legend(fig, keys, [demand, TARGET_HANDLE], ncol=7)
    _save(fig, "appendix_manufacturing_oce_trajectories" if cvar
          else "appendix_manufacturing_trajectories")


def appendix_portfolio(d):
    alpha, beta = float(d["alpha"]), float(d["beta"])
    keys = ordered(["oce_buffered_ogd", "oce_buffered_ogd_v", "oce_anytime_coco", "rucc", "fixed",
                    "cost_ogd"])
    dates = d["dates"].astype("datetime64[D]")
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.05))
    skip = 250      # the vertical range of the left panel excludes the first trading year

    ax = axes[0]
    vals = []
    for k in keys:
        y = d[f"{k}/avg_decision"]
        _line(ax, dates, y, k)
        vals.append(y[skip:])
    v = np.concatenate(vals)
    pad = 0.08 * (v.max() - v.min())
    ax.set_ylim(v.min() - pad, v.max() + pad)
    ax.axhline(0, color=INK_2, lw=0.5, zorder=2)
    ax.set_ylabel(r"$\tfrac{1}{t}\textstyle\sum_{s\leq t}\ell_s(\lambda_s)$")
    ax.set_title("Average decision loss")

    ax = axes[1]
    for k in keys:
        _line(ax, dates[d["cvar_rounds"] - 1], d[f"{k}/running_cvar"], k)
    ax.set_ylabel(r"$\widehat{\mathrm{CVaR}}_{%g}(L_{1:t})$" % beta)
    ax.set_title(r"Running CVaR$_{%g}$ of the safety loss" % beta)
    ax.set_ylim(bottom=0)
    _target(ax, alpha)

    ax = axes[2]
    for k in keys:
        _line(ax, dates, d[f"{k}/lambda_run0"], k, lw=1.0)
    ax.set_ylabel(r"$\lambda_t$ (equity share)")
    ax.set_title(r"Played $\lambda_t$")
    ax.set_ylim(-0.02, 1.02)

    for ax in axes:
        ax.set_xlim(dates[0], dates[-1])
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(10))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        _style(ax)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    _legend(fig, keys, [TARGET_HANDLE], ncol=6)
    _save(fig, "appendix_portfolio_vol_target_trajectories")


FRAUD_APPENDIX_METHODS = ["anytime_coco", "tightened_anytime_coco", "coco", "cc", "cost_ogd"]


def appendix_fraud(d):
    alpha = float(d["alpha"])
    keys = ordered(FRAUD_APPENDIX_METHODS)
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W * 0.72, 2.05))
    ax = axes[0]
    for k in keys:
        _line(ax, d[f"{k}/rounds"], d[f"{k}/avg_decision"], k)
    ax.set_ylabel(r"$\tfrac{1}{t}\textstyle\sum_{s\leq t}\ell_s(\lambda_s)$")
    ax.set_title("Average decision loss")
    ax = axes[1]
    for k in keys:
        _line(ax, d[f"{k}/rounds"], d[f"{k}/avg_safety"], k)
    ax.set_yscale("log")
    ax.set_yticks([1e-5, 1e-4, 5e-4, 5e-3, 3e-2])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_sci_log))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel(r"$\tfrac{1}{t}\textstyle\sum_{s\leq t}L_s(\lambda_s)$")
    ax.set_title("Average safety loss")
    _target(ax, alpha)
    for ax in axes:
        ax.set_xlabel(r"$t$ (transactions)")
        ax.set_xlim(1, int(d["T"]))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.xaxis.get_offset_text().set_fontsize(6.5)
        _style(ax)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    _legend(fig, keys, [TARGET_HANDLE], ncol=4)
    _save(fig, "appendix_fraud_trajectories")


def appendix_fraud_roc(d):
    keys = ordered(FRAUD_APPENDIX_METHODS)
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    for k in keys:
        _line(ax, d["fpr_grid"], d[f"{k}/tpr_mean"], k, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    _style(ax)
    handles = [Line2D([0], [0], color=STYLE[k][1], ls=STYLE[k][2], lw=1.4) for k in keys]
    labels = [f"{name(k)} (AUC {d[f'{k}/auc'].mean():.3f})" for k in keys]
    fig.tight_layout(pad=0.3)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.55, 0.0), ncol=2,
               frameon=False, handlelength=2.6, columnspacing=1.0)
    _save(fig, "appendix_fraud_roc")


def main():
    data = {stem: load(stem) for stem in
            ("manufacturing_mean", "manufacturing_cvar", "fraud", "portfolio")}
    missing = [stem for stem, d in data.items() if d is None]
    if not missing:
        main_figure()
    else:
        print(f"skipping main_experiments.png: no results for {', '.join(missing)}")
    if data["manufacturing_mean"] is not None:
        appendix_manufacturing(data["manufacturing_mean"], cvar=False)
    if data["manufacturing_cvar"] is not None:
        appendix_manufacturing(data["manufacturing_cvar"], cvar=True)
    if data["portfolio"] is not None:
        appendix_portfolio(data["portfolio"])
    if data["fraud"] is not None:
        appendix_fraud(data["fraud"])
        appendix_fraud_roc(data["fraud"])


if __name__ == "__main__":
    main()
