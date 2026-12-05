"""Figures. Static PNGs (matplotlib), one idea per figure.

Colour rules: each signal keeps one colour everywhere (the colour follows
the signal, never its rank), taken in a fixed order from a palette checked
for colour blindness. Three of the light colours are below 3:1 contrast on
white, so every line is also labelled directly and every figure has a
matching table in the report.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from . import metrics

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3de"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SIGNAL_ORDER = ["cf_traffic", "ioda_bgp", "ioda_ping", "ioda_telescope", "ooni_volume", "ioda_google",
                "ripe_bgp", "cp_valid_volume"]
STATE_COLORS = {"normal": "#dcdad3", "disrupted": "#eb6834", "missing": SURFACE}
LABELS = {"cf_traffic": "Cloudflare traffic", "ioda_bgp": "IODA BGP", "ioda_ping": "IODA active probing",
          "ioda_telescope": "IODA telescope", "ooni_volume": "OONI volume", "ioda_google": "Google traffic",
          "ripe_bgp": "RIPE RIS BGP", "cp_valid_volume": "Censored Planet"}


def color_of(signal: str) -> str:  # the fixed colour for a signal
    base = signal.split("@")[0]
    i = SIGNAL_ORDER.index(base) if base in SIGNAL_ORDER else len(SIGNAL_ORDER) - 1
    return SLOTS[i % len(SLOTS)]


def _style(ax):  # quiet axes and grid
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def state_strip(cells: pd.DataFrame, window: str, entities: list[str], signals: list[str], path: str,
                reference: dict[str, np.ndarray] | None = None, title: str | None = None):
    """Rows = network x signal, columns = hours; disrupted / normal / missing.

    Reference rows (if given) are drawn in dark ink so they read as the
    yardstick, not as another signal.
    """
    sub = cells[(cells["window"] == window) & cells["entity"].isin(entities) & cells["signal"].isin(signals)]
    hours = pd.DatetimeIndex(sorted(sub["ts"].unique()))
    rows, labels = [], []
    for ent in entities:
        if reference and ent in reference:
            r = np.asarray(reference[ent], dtype=float)
            rows.append(np.where(np.isnan(r), 2, np.where(r == 1, 3, 4)))
            labels.append(f"{ent}  REFERENCE")
        e = sub[sub["entity"] == ent]
        for sig in signals:
            es = e[e["signal"] == sig]
            if es.empty:
                continue  # this signal doesn't exist for this entity (e.g. Google per network)
            s = es.set_index("ts")["state"].reindex(hours).to_numpy(dtype=float)
            rows.append(np.where(np.isnan(s), 2, s))
            labels.append(f"{ent}  {LABELS.get(sig, sig)}")
    M = np.vstack(rows).astype(int)  # colour codes: 0 normal, 1 disrupted, 2 missing, 3 ref disrupted, 4 ref normal
    cmap = ListedColormap([STATE_COLORS["normal"], STATE_COLORS["disrupted"], STATE_COLORS["missing"],
                           "#2b2b29", "#efeee9"])
    fig, ax = plt.subplots(figsize=(11, 0.3 * len(rows) + 1.6), facecolor=SURFACE)
    ax.imshow(M, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-0.5, vmax=4.5,
              extent=(0, len(hours), len(rows), 0))
    ax.set_yticks(np.arange(len(rows)) + 0.5, labels, fontsize=8, color=INK)
    step = max(1, len(hours) // 10)
    ax.set_xticks(np.arange(0, len(hours), step), [h.strftime("%b %d") for h in hours[::step]], fontsize=8, color=INK2)
    for y in range(1, len(rows)):
        ax.axhline(y, color=SURFACE, linewidth=1.2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    handles = [Patch(facecolor=STATE_COLORS["disrupted"], label="signal: disrupted"),
               Patch(facecolor=STATE_COLORS["normal"], label="signal: normal"),
               Patch(facecolor=SURFACE, edgecolor=INK2, label="missing (no data, or below visibility floor)")]
    if reference:
        handles.insert(0, Patch(facecolor="#2b2b29", label="reference: disrupted"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.04 - 0.6 / len(rows)), ncol=4,
              frameon=False, fontsize=8)
    ax.set_title(title or f"Signal states, window {window} (UTC hours)", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def roc_curves(curves: dict[str, metrics.Roc], path: str, title: str, max_fpr: float = 0.25):
    """ROC per signal, zoomed in on low false-alarm rates, which is what matters
    for an hourly monitor (a 25% false-alarm rate is already useless). The
    legend (with AUC) and the report table carry which line is which.
    """
    fig, ax = plt.subplots(figsize=(8.6, 5), facecolor=SURFACE)
    _style(ax)
    ax.plot([0, max_fpr], [0, max_fpr], color=GRID, linewidth=1, linestyle="--")
    for sig in sorted(curves, key=lambda s: SIGNAL_ORDER.index(s.split("@")[0]) if s.split("@")[0] in SIGNAL_ORDER else 99):
        r = curves[sig]
        if np.isnan(r.auc):
            continue
        c = color_of(sig)
        ax.plot(r.fpr, r.tpr, color=c, linewidth=2, label=f"{LABELS.get(sig, sig)} (AUC {r.auc:.2f})",
                drawstyle="steps-post")
    ax.set_xlim(0, max_fpr)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"False-alarm rate (share of normal hours flagged), axis cut at {max_fpr:g}", color=INK2, fontsize=9)
    ax.set_ylabel("Recall (share of disrupted hours flagged)", color=INK2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def latent_dots(table: pd.DataFrame, path: str, ci: pd.DataFrame | None = None, title: str | None = None):
    """Small multiples by stratum: sensitivity (circle) and specificity (diamond) per signal."""
    strata = list(pd.unique(table["stratum"])) if "stratum" in table else [None]
    sigs = [s for s in SIGNAL_ORDER if s in set(table["signal"])] + \
        [s for s in pd.unique(table["signal"]) if s not in SIGNAL_ORDER]
    fig, axes = plt.subplots(1, len(strata), figsize=(3.6 * len(strata), 0.45 * len(sigs) + 1.6),
                             sharey=True, facecolor=SURFACE, squeeze=False)
    for ax, st in zip(axes[0], strata):
        _style(ax)
        t = table if st is None else table[table["stratum"] == st]
        for i, sig in enumerate(sigs):
            r = t[t["signal"] == sig]
            if r.empty:
                continue
            se, sp = float(r["sensitivity"].iloc[0]), float(r["specificity"].iloc[0])
            ax.plot([se], [i], "o", color=color_of(sig), markersize=8)
            ax.plot([sp], [i + 0.25], "D", color=INK2, markersize=6)
            if ci is not None:
                key = sig if st is None else f"{sig}@{st}"
                c = ci[ci["signal"] == key]
                if not c.empty:
                    ax.plot([c["sensitivity_lo"].iloc[0], c["sensitivity_hi"].iloc[0]], [i, i], color=color_of(sig), linewidth=2)
                    ax.plot([c["specificity_lo"].iloc[0], c["specificity_hi"].iloc[0]], [i + 0.25] * 2, color=INK2, linewidth=2)
        ax.set_xlim(-0.02, 1.02)
        ax.set_title(str(st) if st else "", fontsize=10, color=INK, loc="left")
        ax.set_yticks(np.arange(len(sigs)) + 0.12, [LABELS.get(s, s) for s in sigs], fontsize=9, color=INK)
        ax.invert_yaxis()
    axes[0][0].legend(handles=[plt.Line2D([], [], marker="o", linestyle="", color=INK2, label="sensitivity"),
                               plt.Line2D([], [], marker="D", linestyle="", color=INK2, label="specificity")],
                      frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, -0.35), ncol=2)
    fig.suptitle(title or "Latent-class estimates (no gold standard)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
