"""Milestone II figures and numbers, from results/real/cells.csv.gz.

  python scripts/m2_figures.py [--cells results/real/cells.csv.gz] [--out paper]

Fig. R1 (paper Fig. 4)  country-level states per signal around each national event
Fig. R2 (paper Fig. 5)  E2 mobile curfews: share of mobile networks flagged, by date and Tehran hour
Also writes the onset/recovery hours per signal used in the text
(m2_timing.csv) and the rows of the results table (table_rows.tex).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ssig.config import load_events  # noqa: E402
from ssig.plots import GRID, INK, INK2, LABELS, STATE_COLORS, SURFACE  # noqa: E402

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 8})

SIGS = ["ioda_bgp", "ioda_ping", "ioda_telescope", "ioda_google", "ooni_volume"]
# documented envelopes (config/events.yaml); E2 gets its own figure
# envelopes come from config/events.yaml; set M2_ENVELOPE=robustness for
# the Milestone III E3 dates
_TITLES = {"E1": "Nov 2019: partial route withdrawal", "E3": "Jun 2025: phased, routes up",
           "E4": "Jan 2026: null route", "E5": "Mar-May 2026: null route, 86 days"}
_EV = {e.id: e for e in load_events(envelope=os.environ.get("M2_ENVELOPE", "main"))}
EVENTS = {k: (t, _EV[k].start.tz_localize(None), _EV[k].end.tz_localize(None))
          for k, t in _TITLES.items()}
PAD_BEFORE, PAD_AFTER = pd.Timedelta(days=3), pd.Timedelta(days=4)


def runs(state: np.ndarray, minlen: int = 6):  # disrupted stretches of at least minlen hours
    s = np.nan_to_num(state, nan=0).astype(int)
    out, i = [], 0
    while i < len(s):
        if s[i] == 1:
            j = i
            while j < len(s) and s[j] == 1:
                j += 1
            if j - i >= minlen:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def fig_country(c: pd.DataFrame, path: Path):  # paper Figure 4
    cmap = ListedColormap([STATE_COLORS["normal"], STATE_COLORS["disrupted"]])
    fig, axes = plt.subplots(len(EVENTS), 1, figsize=(7.0, 5.6), facecolor=SURFACE,
                             gridspec_kw={"hspace": 0.75})
    for ax, (eid, (title, a, b)) in zip(axes, EVENTS.items()):
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        x = c[(c.entity == "country:IR") & (c.ts >= a - PAD_BEFORE) & (c.ts < b + PAD_AFTER)]
        hours = pd.date_range(a - PAD_BEFORE, b + PAD_AFTER, freq="h", inclusive="left")
        rows = [np.ones(len(hours))]  # top row: the documented envelope
        rows[0] = np.where((hours >= a) & (hours < b), 1.0, 0.0)
        for s in SIGS:
            v = x[x.signal == s].set_index("ts")["state"].reindex(hours)
            rows.append(v.to_numpy(dtype=float))
        M = np.vstack(rows)
        days = (hours - a) / pd.Timedelta(days=1)
        ext = [days[0], days[-1] + 1 / 24, len(rows), 0]
        ax.set_facecolor(SURFACE)
        # missing cells stay white
        ax.imshow(np.ma.masked_invalid(M[1:]), aspect="auto", cmap=cmap, vmin=0, vmax=1,
                  interpolation="nearest", extent=[ext[0], ext[1], len(rows), 1])
        doc = np.ma.masked_equal(M[:1], 0)
        ax.imshow(doc, aspect="auto", cmap=ListedColormap([INK]), vmin=0, vmax=1,
                  interpolation="nearest", extent=[ext[0], ext[1], 1, 0.25])
        for k in range(1, len(rows) + 1):
            ax.axhline(k, color=SURFACE, lw=1.2)
        ax.set_ylim(len(rows), 0)
        ax.set_yticks(np.arange(len(rows)) + 0.5)
        ax.set_yticklabels(["documented"] + [LABELS[s] for s in SIGS], fontsize=7, color=INK2)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=INK2, labelsize=7)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("days from documented start", fontsize=7, color=INK2, labelpad=1)
        ax.set_title(f"{eid}  {title}", loc="left", fontsize=8, color=INK, pad=3)
        # label rows that have no data at all
        for k, s in enumerate(SIGS, start=1):
            if np.isnan(M[k]).all():
                ax.text(days[len(days) // 2], k + 0.55, "no data from the API", ha="center", va="center",
                        fontsize=6.5, color=INK2, style="italic")
    handles = [Patch(color=INK, label="documented envelope"),
               Patch(color=STATE_COLORS["disrupted"], label="signal: disrupted"),
               Patch(color=STATE_COLORS["normal"], label="signal: normal"),
               Patch(facecolor=SURFACE, edgecolor=GRID, label="missing")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.17, right=0.99, top=0.96, bottom=0.09)
    fig.savefig(path, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def fig_e2(c: pd.DataFrame, path: Path):  # paper Figure 5
    a, b = pd.Timestamp("2022-09-14", tz="UTC"), pd.Timestamp("2022-10-11", tz="UTC")
    panels = [("country", "ioda_google", "Google traffic (country)"),
              ("mobile", "ioda_bgp", "IODA BGP (3 mobile networks)"),
              ("mobile", "ioda_ping", "IODA active probing (3 mobile networks)"),
              ("mobile", "ooni_volume", "OONI volume (3 mobile networks)"),
              ("fixed", "ooni_volume", "OONI volume (7 fixed networks)")]
    cmap = LinearSegmentedColormap.from_list("seq", ["#f1efe9", "#f2a27f", "#eb6834", "#a8401a"])
    cmap.set_bad(SURFACE)
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.4, 5.4), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"hspace": 0.45})
    dates = pd.date_range(a.tz_convert("Asia/Tehran").date(), b.tz_convert("Asia/Tehran").date(), freq="D")
    for ax, (et, sig, title) in zip(axes, panels):
        x = c[(c.entity_type == et) & (c.signal == sig) & (c.ts >= a) & (c.ts < b)].copy()
        loc = x.ts.dt.tz_convert("Asia/Tehran")
        x["d"] = loc.dt.tz_localize(None).dt.normalize()
        x["h"] = loc.dt.hour
        g = x.groupby(["h", "d"]).state.mean().unstack("d").reindex(index=range(24), columns=dates.tz_localize(None))
        im = ax.imshow(g.to_numpy(dtype=float), aspect="auto", cmap=cmap, vmin=0, vmax=1, origin="lower",
                       interpolation="nearest", extent=[0, len(dates), 0, 24])
        for y in (16, 24):
            ax.axhline(y, color=INK, lw=0.6, ls=(0, (2, 2)))
        ax.set_yticks([0, 8, 16, 24])
        ax.tick_params(colors=INK2, labelsize=6.5, length=2)
        ax.set_ylabel("Tehran\nhour", fontsize=6.5, color=INK2, labelpad=1)
        ax.set_title(title, loc="left", fontsize=7.5, color=INK, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
    ticks = [i for i, d in enumerate(dates) if (d.month == 9 and d.day in (15, 21)) or (d.month == 10 and d.day in (1, 8))]
    ticks = sorted(set(ticks))
    axes[-1].set_xticks([t + 0.5 for t in ticks])
    axes[-1].set_xticklabels([dates[t].strftime("%b %-d") for t in ticks], fontsize=6.5, color=INK2)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.025, pad=0.06, aspect=40)
    cb.set_label("share of network-hours flagged disrupted (white = no data)", fontsize=6.5, color=INK2)
    cb.ax.tick_params(labelsize=6, colors=INK2)
    cb.outline.set_visible(False)
    fig.savefig(path, dpi=300, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def timing_table(c: pd.DataFrame) -> pd.DataFrame:
    """First disrupted hour and end of the last disrupted run (>= 6 h), per
    signal, country level. This is the recovery rule the paper uses for now."""
    rows = []
    for eid, (_, a, b) in EVENTS.items():
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        x = c[(c.entity == "country:IR") & (c.ts >= a - PAD_BEFORE) & (c.ts < b + pd.Timedelta(days=10))]
        for s in SIGS:
            g = x[x.signal == s].sort_values("ts").reset_index(drop=True)
            r = runs(g["state"].to_numpy(dtype=float))
            if not r:
                rows.append({"event": eid, "signal": s})
                continue
            rows.append({"event": eid, "signal": s, "first_disrupted": g.ts[r[0][0]],
                         "last_disrupted_end": g.ts[r[-1][1] - 1] + pd.Timedelta(hours=1),
                         "runs_ge6h": len(r), "disrupted_h": sum(j - i for i, j in r)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="results/real/cells.csv.gz")
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(args.cells, parse_dates=["ts"])
    fig_country(c, out / "fig_m2_country.png")
    fig_e2(c, out / "fig_m2_e2.png")
    t = timing_table(c)
    t.to_csv(out / "m2_timing.csv", index=False)
    summ = Path(args.cells).with_name("summary_documentary.csv")
    if summ.exists():
        results_table(str(summ), out / "table_rows.tex")
    print(t.to_string())



def results_table(summary_csv: str, path: Path):
    """LaTeX rows for the main results table (paper Table 4, documentary reference)."""
    s = pd.read_csv(summary_csv)
    names = {"ioda_bgp": "BGP", "ioda_ping": "Active probing", "ioda_telescope": "Telescope",
             "ioda_google": "Google traffic", "ooni_volume": "OONI volume"}
    types = [("country", "Country"), ("fixed", "Fixed (7)"), ("mobile", "Mobile (3)")]
    evs = ["E2", "E3", "E4", "E5"]

    def f(v):
        if pd.isna(v):
            return "--"
        t = f"{v:.2f}"
        return "1" if t == "1.00" else t.replace("0.", ".", 1)

    lines = []
    for et, tl in types:
        first = True
        for sig in SIGS:
            r = s[(s.entity_type == et) & (s.signal == sig)]
            if r.empty or (et != "country" and sig == "ioda_google"):
                continue
            cells = []
            for e in evs:
                q = r[r.window == e]
                if q.empty or pd.isna(q.coverage_pos.iloc[0]):
                    cells += ["--"] * 4
                    continue
                q = q.iloc[0]
                cov = q.coverage_pos
                if cov == 0:
                    cells += [f(cov), "--", "--", "--"]
                else:
                    cells += [f(cov), f(q.recall), f(q.far), f(q.auc)]
            lab = tl if first else ""
            first = False
            lines.append(f"{lab} & {names[sig]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    path.write_text("\n".join(lines[:-1]) + "\n")


if __name__ == "__main__":
    main()
