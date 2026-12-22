# Author: Rajib Dash
"""Charts of this package's own benchmark (``results/benchmark.json``)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from .style import (AQUA, BLUE, INK, MUTED, ORANGE, RC, SEQUENTIAL, YELLOW, hbars, new_figure, save)

NAMES = {
    "signature": "Signature rules", "random_forest": "Random forest", "autoencoder": "Autoencoder",
    "gan": "GAN", "rl": "RL policy", "dnn": "DNN", "cnn": "CNN", "lstm": "LSTM",
    "cnn_lstm": "CNN-LSTM", "transformer": "Transformer",
}


def _caption(fig, r: dict, extra: str = "") -> None:
    m = r["meta"]
    fig.supxlabel(f"Measured on synthetic traffic, {m['test_flows']:,} test flows × {m['seeds']} seed(s). {extra}",
                  fontsize=9, color=MUTED)


def detection(r: dict, path: Path) -> Path:
    models, labels = r["models"], [NAMES[n] for n in r["models"]]
    fig, axes = new_figure(1, 3, figsize=(13, 4.4))
    for ax, (key, title) in zip(axes[0], (("accuracy", "Accuracy (%)"), ("fpr", "False positive rate (%)"),
                                          ("fnr", "False negative rate (%)"))):
        hbars(ax, labels, [100 * m[key] for m in models.values()], title,
              errors=[100 * m[f"{key}_std"] for m in models.values()])
    for ax in axes[0][1:]:
        ax.set_yticks([])
    _caption(fig, r, f"Whiskers: standard deviation across seeds. Thresholds set for "
                     f"{r['meta']['target_fpr']:.0%} FPR on validation data.")
    return save(fig, path)


def speed(r: dict, path: Path) -> Path:
    models, labels = r["models"], [NAMES[n] for n in r["models"]]
    fig, axes = new_figure(1, 2, figsize=(11, 4.4))
    hbars(axes[0][0], labels, [m["latency_ms_p50"] for m in models.values()],
          "Median latency, one flow at a time (ms)", "{:.2f}")
    ax = axes[0][1]
    rates = [m["flows_per_s"] for m in models.values()]
    ax.scatter(rates, range(len(labels)), s=64, color=BLUE)
    for i, v in enumerate(rates):
        ax.annotate(f"{v / 1e3:,.0f}K", (v, i), (8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(min(rates) / 2, max(rates) * 4)
    ax.set_yticks([])
    ax.set_ylim(len(labels) - .5, -.5)
    ax.grid(axis="x")
    ax.set_title("Throughput, batches of 512 (flows/s, log scale)")
    fig.supxlabel(f"Model scoring only, {r['meta']['machine']}. Feature extraction adds "
                  f"{r['extract_ms']:.2f} ms per flow.", fontsize=9, color=MUTED)
    return save(fig, path)


def roc(r: dict, path: Path) -> Path:
    fig, axes = new_figure(figsize=(6.4, 5))
    ax = axes[0][0]
    grid = np.linspace(0, 1, len(r["models"]["transformer"]["roc_tpr"]))
    for name, color in (("transformer", BLUE), ("random_forest", ORANGE),
                        ("autoencoder", AQUA), ("signature", YELLOW)):
        m = r["models"][name]
        ax.plot(grid, m["roc_tpr"], color=color, label=f"{NAMES[name]} (AUC {m['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (5, 3)), label="Chance (AUC 0.500)")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01),
           title="ROC curves")
    ax.grid()
    ax.legend(loc="lower right")
    _caption(fig, r)
    return save(fig, path)


def _heatmap(fig, ax, values, rows, cols, title, label, hide_below=0.0) -> None:
    values = np.asarray(values)
    image = ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if v >= hide_below:
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v > .55 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    bar = fig.colorbar(image, ax=ax, shrink=.8, format=lambda v, _: f"{100 * v:.0f}%")
    bar.outline.set_visible(False)
    bar.set_label(label)


def recall_by_attack(r: dict, path: Path) -> Path:
    attacks = list(next(iter(r["models"].values()))["recall_by_attack"])
    fig, axes = new_figure(figsize=(9, 5))
    _heatmap(fig, axes[0][0], [[m["recall_by_attack"][a] for a in attacks] for m in r["models"].values()],
             [NAMES[n] for n in r["models"]], attacks, "Share of each attack class detected (%)", "Recall")
    _caption(fig, r)
    return save(fig, path)


def confusion(r: dict, path: Path) -> Path:
    classes = r["meta"]["classes"]
    fig, axes = new_figure(figsize=(8.6, 6.6))
    _heatmap(fig, axes[0][0], r["confusion"], classes, classes, "Transformer: true class vs prediction (%)",
             "Share of true class", hide_below=.005)
    axes[0][0].set(xlabel="Predicted", ylabel="True")
    fig.supxlabel("Measured on synthetic traffic, first seed only.", fontsize=9, color=MUTED)
    return save(fig, path)


def zero_day(r: dict, path: Path) -> Path:
    z = dict(sorted(r["zero_day"].items(), key=lambda kv: -kv[1]))
    fig, axes = new_figure(figsize=(7, 3.2))
    hbars(axes[0][0], [NAMES[n] for n in z], [100 * v for v in z.values()],
          f"Unseen attack detected (%): {r['meta']['holdout_class']} held out of training", zero_max=100)
    _caption(fig, r)
    return save(fig, path)


def federated(r: dict, path: Path) -> Path:
    auc = r["federated_auc"]
    central = r["models"]["cnn_lstm"]["auc"]
    fig, axes = new_figure(figsize=(7, 4))
    ax = axes[0][0]
    ax.axhline(central, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.plot(range(1, len(auc) + 1), auc, color=BLUE, marker="o", ms=7, mec="white", mew=1.5)
    ax.annotate(f"Centralised training {central:.3f}", (1, central), (0, 5), textcoords="offset points",
                fontsize=9, color=MUTED)
    ax.annotate(f"{auc[-1]:.3f}", (len(auc), auc[-1]), (0, -16), textcoords="offset points",
                ha="center", fontsize=9)
    low, high = min(auc + [central]), max(auc + [central])
    ax.set_ylim(low - .15 * (high - low), high + .15 * (high - low))
    ax.set_xticks(range(1, len(auc) + 1))
    ax.set(xlabel="Federated round", ylabel="Test ROC AUC",
           title=f"Federated CNN-LSTM, {r['meta']['federated_clients']} clients with different traffic mixes")
    ax.grid(axis="y")
    _caption(fig, r, "The vertical axis does not start at zero.")
    return save(fig, path)


def importance(r: dict, path: Path) -> Path:
    top = list(r["importance"].items())[:10]
    fig, axes = new_figure(figsize=(7.4, 4.2))
    hbars(axes[0][0], [k for k, _ in top], [max(v, 0) for _, v in top],
          "Transformer: ROC AUC lost when a flow feature is shuffled", "{:.4f}")
    fig.supxlabel("Measured on synthetic traffic, first seed only. Top 10 of 25 features.",
                  fontsize=9, color=MUTED)
    return save(fig, path)


def plot_measured(results: dict, out: str | Path) -> list[Path]:
    charts = (detection, speed, roc, recall_by_attack, confusion, zero_day, federated, importance)
    with matplotlib.rc_context(RC):
        return [chart(results, Path(out) / f"{chart.__name__}.png") for chart in charts]
