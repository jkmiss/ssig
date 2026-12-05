"""Milestone III analyses on top of a scored run (results/real/cells.csv.gz).

"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ssig import pipeline  # noqa: E402
from ssig.config import load_events, load_signals  # noqa: E402

INK, INK2, GRID = "#1f2328", "#5b6470", "#e6e8eb"
COL = {"ioda_bgp": "#4269d0", "ripe_bgp": "#97bbf5", "ioda_ping": "#efb118", "ioda_telescope": "#ff725c",
       "ooni_volume": "#6cc5b0", "ioda_any": "#3ca951"}
LABEL = {"ioda_bgp": "BGP (IODA)", "ripe_bgp": "BGP (RIPEstat)", "ioda_ping": "Active probing",
         "ioda_telescope": "Telescope", "ooni_volume": "OONI volume", "ioda_any": "Probing + telescope"}
EVENTS = ["E1", "E2", "E3", "E4", "E5"]


def _style(ax):  # quiet axes
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def ripestat_vs_ioda(cells, events, specs, out: Path) -> pd.DataFrame:
    """Score both BGP gauges with ripe_bgp switched to a scored signal."""
    sp = copy.deepcopy(specs)
    sp["ripe_bgp"] = dataclasses.replace(sp["ripe_bgp"], role="shutdown")
    sub = cells[cells["signal"].isin(["ioda_bgp", "ripe_bgp"])]
    _, summ = pipeline.score(sub, events, "documentary", specs=sp, boot=200)
    keep = ["window", "technique", "entity_type", "signal", "coverage_pos", "recall", "far", "auc"]
    t = summ[[c for c in keep if c in summ.columns]].sort_values(["window", "entity_type", "signal"])
    t.to_csv(out / "m3_bgp_ripestat_vs_ioda.csv", index=False)
    return t


def auc_figure(summ: pd.DataFrame, bgp: pd.DataFrame, path: Path):
    """One dot per (signal, event) on fixed and mobile networks, documentary
    reference. RIPEstat comes from the BGP table, so E1 has a BGP point."""
    sigs = ["ioda_bgp", "ripe_bgp", "ioda_ping", "ioda_telescope", "ooni_volume"]
    d = pd.concat([summ[summ["signal"].isin(sigs)], bgp[bgp["signal"] == "ripe_bgp"]], ignore_index=True)
    d = d[d["entity_type"].isin(["fixed", "mobile"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, et in zip(axes, ["fixed", "mobile"]):
        g = d[d["entity_type"] == et]
        for i, s in enumerate(sigs):
            gs = g[g["signal"] == s]
            x = [EVENTS.index(w) + (i - 2) * 0.12 for w in gs["window"]]
            ax.scatter(x, gs["auc"], s=26, color=COL[s], label=LABEL[s], zorder=3, edgecolor="white", linewidth=0.6)
        ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(4.45, 0.51, "chance", fontsize=7, color=INK2, ha="right", va="bottom")
        ax.set_xticks(range(5))
        ax.set_xticklabels(EVENTS)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{et} networks", fontsize=9, color=INK, loc="left")
        _style(ax)
    axes[0].set_ylabel("ROC area (AUC)", fontsize=8, color=INK2)
    axes[0].legend(frameon=False, fontsize=7, loc="lower left", ncol=2, handletextpad=0.2, columnspacing=0.6)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def merged_refit(cells, specs, out: Path):
    """Latent fit with the three IODA signals as separate raters vs merged into one."""
    base = pipeline.fit_latent(cells, specs)
    iod = ["ioda_ping", "ioda_telescope"]  # BGP stays separate, or each hour has fewer than 3 raters
    w = cells[cells["signal"].isin(iod)].pivot_table(index=["entity", "ts"], columns="signal", values="state",
                                                    aggfunc="first")
    anyd = w.max(axis=1, skipna=True)  # 1 if any says disrupted, 0 if all with data say normal, NaN if none
    meta = cells.drop_duplicates(["entity", "ts"]).set_index(["entity", "ts"])
    m = meta.loc[anyd.index, ["window", "technique", "entity_type"]].copy()
    m["signal"] = "ioda_any"
    m["state"] = anyd.to_numpy()
    m = m.reset_index()
    keep_cols = [c for c in cells.columns if c in m.columns]
    cells2 = pd.concat([cells[~cells["signal"].isin(iod)], m[keep_cols]], ignore_index=True)
    sp = copy.deepcopy(specs)
    sp["ioda_any"] = dataclasses.replace(specs["ioda_ping"], name="ioda_any")
    merged = pipeline.fit_latent(cells2, sp)
    t1 = base.table.assign(fit="separate")
    t2 = merged.table.assign(fit="merged")
    tab = pd.concat([t1, t2], ignore_index=True)
    tab.to_csv(out / "m3_latent_separate_vs_merged.csv", index=False)
    dep = pd.concat([base.dependence.assign(fit="separate"), merged.dependence.assign(fit="merged")],
                    ignore_index=True)
    dep.to_csv(out / "m3_latent_dependence.csv", index=False)
    return tab, dep


def latent_figure(tab: pd.DataFrame, path: Path):
    """Sensitivity per signal and technique, separate vs merged fit."""
    strata = [s for s in ["null_route", "curfew_mobile", "phased", "bgp_partial"] if s in set(tab["stratum"])]
    sigs = ["ioda_bgp", "ioda_ping", "ioda_telescope", "ioda_any", "ooni_volume"]
    fig, axes = plt.subplots(1, len(strata), figsize=(7.0, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, st in zip(axes, strata):
        g = tab[tab["stratum"] == st]
        for j, s in enumerate(sigs):
            for fit, mk in (("separate", "o"), ("merged", "D")):
                r = g[(g["signal"] == s) & (g["fit"] == fit)]
                if r.empty:
                    continue
                ax.scatter(r["sensitivity"], [j], marker=mk, s=24 if fit == "separate" else 20,
                           color=COL[s], edgecolor=INK if fit == "merged" else "white", linewidth=0.6, zorder=3)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(st.replace("_", " "), fontsize=9, color=INK, loc="left")
        ax.set_xlabel("estimated sensitivity", fontsize=8, color=INK2)
        _style(ax)
    axes[0].set_yticks(range(len(sigs)))
    axes[0].set_yticklabels([LABEL[s] for s in sigs], fontsize=8)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", linestyle="", color=INK2, label="separate fit"),
         Line2D([], [], marker="D", linestyle="", color="white", markeredgecolor=INK, label="probing + telescope merged")]
    fig.legend(handles=h, frameon=False, fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--summary", required=True, help="summary_documentary.csv from the same run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(a.cells, parse_dates=["ts"])
    events = load_events()
    specs = load_signals()
    t = ripestat_vs_ioda(cells, events, specs, out)
    print(t.to_string(index=False))
    auc_figure(pd.read_csv(a.summary), t, out / "fig_m3_auc.png")
    tab, dep = merged_refit(cells, specs, out)
    print(tab.to_string(index=False))
    print(dep.sort_values("fit").to_string(index=False))
    latent_figure(tab, out / "fig_m3_latent.png")


if __name__ == "__main__":
    main()
