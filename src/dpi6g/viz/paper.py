# Author: Rajib Dash
"""Redraws the paper's Figures 5-13 from the numbers in its Tables 1, 2 and 4.

These are the PAPER'S claims, not output of this package.
Source: S. K. Nadendla, WJARR 22(01), 2024, doi:10.30574/wjarr.2024.22.1.1030 (CC BY 4.0).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

from .style import MUTED, RC, hbars, new_figure, save

METRICS = ("Detection accuracy (%)", "False positive rate (%)", "Processing latency (ms)",
           "High-traffic scalability (%)")
TABLE_1 = {
    "CNN": (92.5, 4.5, 5.2, 91.2),
    "LSTM": (94.1, 3.8, 4.8, 93.5),
    "Transformer": (97.3, 2.1, 3.8, 98.7),
    "Autoencoder": (89.8, 6.3, 6.1, 87.9),
    "Reinforcement learning": (95.6, 3.2, 4.2, 95.1),
}
TABLE_2 = {
    "Traditional DPI": (88.5, 7.8, 6.2, 72.3),
    "AI-based IDS (baseline)": (91.2, 5.4, 5.7, 84.1),
    "Hybrid AI-SDN framework": (94.5, 3.8, 4.5, 92.0),
    "Proposed AI-powered DPI": (97.3, 2.1, 3.8, 98.7),
}


def _panel(table: dict, figures: list[str], title: str, highlight: str, path: Path) -> Path:
    fig, axes = new_figure(2, 2, figsize=(11, 5.6))
    for i, ax in enumerate(axes.flat):
        hbars(ax, list(table), [row[i] for row in table.values()], f"{METRICS[i]}  ·  {figures[i]}",
              highlight=highlight)
    fig.suptitle(title, x=.01, ha="left", fontsize=13, fontweight="bold")
    fig.supxlabel("Values reported by the paper (Nadendla 2024, CC BY 4.0), not measured by this repository",
                  fontsize=9, color=MUTED)
    return save(fig, path)


def plot_paper(out: str | Path) -> list[Path]:
    out = Path(out)
    with matplotlib.rc_context(RC):
        return [
            _panel(TABLE_1, ["Fig. 5", "Fig. 6", "Fig. 7", "Fig. 8"],
                   "Paper-reported: AI models for DPI (Table 1)", "Transformer", out / "ai_models.png"),
            _panel(TABLE_2, ["Fig. 9, 13", "Fig. 10, 13", "Fig. 11, 13", "Fig. 12, 13"],
                   "Paper-reported: security models for DPI (Tables 2 and 4)", "Proposed AI-powered DPI",
                   out / "security_models.png"),
        ]
