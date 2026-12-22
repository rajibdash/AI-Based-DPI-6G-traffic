# Author: Rajib Dash
"""Shared chart style."""

from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib.figure import Figure

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK, MUTED, GRID = "#b9b9b9", "#191919", "#666666", "#e6e6e6"
SEQUENTIAL = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

RC = {
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "grid.color": GRID, "grid.linewidth": .8, "figure.facecolor": "white",
    "savefig.facecolor": "white", "lines.linewidth": 2, "legend.frameon": False,
}


def new_figure(*args, **kwargs):
    """Figure on the Agg canvas: works without a display and leaves pyplot alone."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    rows, cols = args or (1, 1)
    fig = Figure(layout="constrained", **kwargs)
    FigureCanvasAgg(fig)
    return fig, fig.subplots(rows, cols, squeeze=False)


def hbars(ax, labels, values, title, fmt="{:.1f}", highlight=None, errors=None, zero_max=None):
    """Horizontal bars from zero, one emphasised, value at the tip."""
    colors = [BLUE if highlight is None or n == highlight else GRAY for n in labels]
    ax.barh(range(len(labels)), values, height=.58, color=colors)
    if errors is not None:
        ax.errorbar(values, range(len(labels)), xerr=errors, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ends = [v + e for v, e in zip(values, errors or [0] * len(values))]
    top = zero_max or max(max(ends), 1e-9)
    for i, (v, end) in enumerate(zip(values, ends)):
        ax.text(end + top * .015, i, fmt.format(v), va="center", fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlim(0, top * 1.17)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_title(title)


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path
