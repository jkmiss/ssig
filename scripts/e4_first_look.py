"""First look at the January 2026 shutdown (E4) in the real data.

Run after 'python -m ssig run --obs data/obs --out results/real ...':

    python scripts/e4_first_look.py --cells results/real/cells.csv.gz --out results/real

Makes two figures that don't depend on any threshold or visibility floor:

  e4_ratio_strip.png  every signal as value / baseline, hour by hour. The
                      baseline is the pipeline's (same Tehran hour of the week,
                      median of four event-free weeks). Darker = bigger drop.
  e4_recovery.png     when each signal came back, per network.

plus e4_recovery.csv with the numbers behind the second figure.

Recovery rule (I fixed it here before reading any dates off): smooth the
ratio with a 6-hour rolling median; the signal is "down" while the smoothed
ratio is below 0.5. Recovery = the first hour after the onset from which the
smoothed ratio stays at or above 0.5 for 24 hours. A network-signal pair is
left out if the same rule calls more than 5% of the quiet weeks before the
event (Dec 11 to Jan 4) "down", because then the series is too noisy to date
anything.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["hatch.color"] = "#c3c2b7"
plt.rcParams["hatch.linewidth"] = 0.6
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# palette checked for colour blindness: one blue scale, three category colours, greys
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SERIES = {"ioda_ping": "#2a78d6", "ioda_telescope": "#eb6834", "ioda_google": "#1baf7a"}
MARKER = {"ioda_ping": "o", "ioda_telescope": "s", "ioda_google": "^"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
LABEL = {"ioda_bgp": "BGP", "ioda_ping": "active probing", "ioda_telescope": "telescope",
         "ioda_google": "Google traffic", "ooni_volume": "OONI volume"}

ONSET = pd.Timestamp("2026-01-08 16:30", tz="UTC")       # from Aceto et al. 2026
QUIET = (pd.Timestamp("2025-12-11", tz="UTC"), pd.Timestamp("2026-01-05", tz="UTC"))
VIEW = (pd.Timestamp("2025-12-28", tz="UTC"), pd.Timestamp("2026-02-04", tz="UTC"))
MARKS = [(pd.Timestamp("2026-01-08 16:30", tz="UTC"), "onset"),
         (pd.Timestamp("2026-01-18", tz="UTC"), "Jan 18"),
         (pd.Timestamp("2026-01-24", tz="UTC"), "Jan 24"),
         (pd.Timestamp("2026-01-27", tz="UTC"), "Jan 27")]

STRIP_ROWS = [("country:IR", ["ioda_bgp", "ioda_ping", "ioda_telescope", "ioda_google", "ooni_volume"]),
              ("asn:58224", ["ioda_bgp", "ioda_ping", "ioda_telescope", "ooni_volume"]),
              ("asn:31549", ["ioda_bgp", "ioda_ping", "ioda_telescope"]),
              ("asn:197207", ["ioda_bgp", "ioda_ping", "ioda_telescope"]),
              ("asn:44244", ["ioda_bgp", "ioda_ping", "ioda_telescope"]),
              ("asn:57218", ["ioda_bgp", "ioda_ping", "ioda_telescope"]),
              ("asn:6736", ["ioda_bgp", "ioda_ping", "ioda_telescope"])]


def names(asns_file: str) -> dict[str, str]:
    cfg = yaml.safe_load(Path(asns_file).read_text())
    out = {"country:IR": "Iran (country)"}
    for a in cfg["asns"]:
        short = a["name"].split(" (")[0]
        out[f"asn:{int(a['asn'])}"] = f"{short}, AS{int(a['asn'])} ({a['type'].replace('_', ' ')})"
    return out


def ratio_series(cells: pd.DataFrame, entity: str, signal: str) -> pd.Series:
    g = cells[(cells["entity"] == entity) & (cells["signal"] == signal)].set_index("ts").sort_index()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = g["value"] / g["baseline"]
    r[(g["baseline"] <= 0) | g["baseline"].isna()] = np.nan
    return r


def recovery(r: pd.Series) -> tuple[pd.Timestamp | None, float]:
    """(recovery hour, share of quiet-period hours called down) for one ratio series."""
    sm = r.rolling(6, min_periods=3).median()
    down = sm < 0.5
    quiet = sm[(sm.index >= QUIET[0]) & (sm.index < QUIET[1])].dropna()
    fdr = float((quiet < 0.5).mean()) if len(quiet) else np.nan
    after = sm[sm.index >= ONSET].dropna()
    if after.empty or not (after < 0.5).any():
        return None, fdr
    first_down = after[after < 0.5].index[0]
    tail = after[after.index > first_down]
    up = (tail >= 0.5).astype(int)
    run = up.groupby((up != up.shift()).cumsum()).cumcount() + 1
    ok = tail.index[(up == 1) & (run >= 24)]
    if len(ok) == 0:
        return None, fdr
    return ok[0] - pd.Timedelta(hours=23), fdr


def strip(cells, nm, out):
    hours = pd.date_range(VIEW[0], VIEW[1], freq="h", inclusive="left")
    rows, labels, groups = [], [], []
    for ent, sigs in STRIP_ROWS:
        for s in sigs:
            r = ratio_series(cells, ent, s).reindex(hours)
            rows.append(np.clip(1 - r.to_numpy(dtype=float), 0, 1))
            labels.append(f"{LABEL[s]}")
            groups.append(ent)
    M = np.vstack(rows)
    cmap = LinearSegmentedColormap.from_list("drop", SEQ)
    cmap.set_bad("#ffffff")
    fig, ax = plt.subplots(figsize=(10, 0.24 * len(rows) + 1.6))
    x0, x1 = matplotlib.dates.date2num(hours[0]), matplotlib.dates.date2num(hours[-1] + pd.Timedelta(hours=1))
    im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap, vmin=0, vmax=1,
                   extent=[x0, x1, len(rows), 0], interpolation="nearest")
    # hatch missing cells so "no data" never looks like "normal"
    miss = np.isnan(M)
    if miss.any():
        ax.contourf(np.linspace(x0, x1, M.shape[1]), np.arange(len(rows)) + 0.5, miss.astype(float),
                    levels=[0.5, 1.5], colors="none", hatches=["////"], alpha=0)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels(labels, fontsize=8, color=INK2)
    # lines between network types, and network names
    start = 0
    for ent, sigs in STRIP_ROWS:
        if start:
            ax.axhline(start, color="#ffffff", lw=3)
        ax.annotate(nm.get(ent, ent), xy=(-0.16, start + len(sigs) / 2), xycoords=("axes fraction", "data"),
                    ha="right", va="center", fontsize=8.5, color=INK, annotation_clip=False)
        start += len(sigs)
    ax.tick_params(axis="y", pad=2, length=0)
    for t, lab in MARKS:
        xv = matplotlib.dates.date2num(t)
        ax.axvline(xv, color=INK, lw=0.6, ls=(0, (2, 2)), alpha=0.7)
        ax.text(xv, -0.4, lab, ha="center", va="bottom", fontsize=8, color=INK2)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    ax.tick_params(axis="x", labelsize=8, colors=INK2, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.08, aspect=40)
    cb.set_label("drop below baseline (1 - value/baseline); white with hatching = no data", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2, length=0)
    cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.30, right=0.98, top=0.95, bottom=0.12)
    fig.savefig(out, dpi=200, facecolor="#fcfcfb")
    plt.close(fig)


def recovery_plot(cells, nm, out_png, out_csv, compact_png=None):
    ents = ["country:IR"] + sorted([e for e in cells["entity"].unique() if e.startswith("asn:")],
                                   key=lambda e: (cells.loc[cells["entity"] == e, "entity_type"].iloc[0], e))
    recs = []
    for e in ents:
        for s in ["ioda_ping", "ioda_telescope", "ioda_google", "ooni_volume", "ioda_bgp"]:
            r = ratio_series(cells, e, s)
            if r.dropna().empty:
                continue
            t, fdr = recovery(r)
            recs.append(dict(entity=e, name=nm.get(e, e), signal=s, recovery=t, quiet_false_down=round(fdr, 3),
                             usable=bool(fdr <= 0.05) if fdr == fdr else False))
    df = pd.DataFrame(recs)
    df.to_csv(out_csv, index=False)
    plot = df[df["signal"].isin(SERIES) & df["usable"] & df["recovery"].notna()]
    order = [e for e in ents if e in set(plot["entity"])]
    _dots(plot, order, nm, out_png, compact=False)
    if compact_png:
        _dots(plot, order, nm, compact_png, compact=True)
    return df


def _dots(plot, order, nm, out_png, compact=False):
    """Dot plot of recovery times. compact=True sizes it for one paper column."""
    fs = 6.5 if compact else 8
    label = (lambda e: re.sub(r", AS\d+", "", nm.get(e, e))) if compact else (lambda e: nm.get(e, e))
    size = (3.35, 0.19 * len(order) + 0.95) if compact else (8, 0.32 * len(order) + 1.4)
    fig, ax = plt.subplots(figsize=size)
    y = {e: i for i, e in enumerate(order)}
    for i, e in enumerate(order):
        ax.axhline(i, color=GRID, lw=0.8, zorder=0)
    for s, col in SERIES.items():
        g = plot[plot["signal"] == s]
        ax.scatter(g["recovery"], g["entity"].map(y), s=22 if compact else 46, color=col, marker=MARKER[s],
                   edgecolor="#fcfcfb", linewidth=1.0 if compact else 1.5, zorder=3,
                   label={"ioda_ping": "probing", "ioda_telescope": "telescope", "ioda_google": "Google"}[s]
                   if compact else LABEL[s])
    for t, lab in MARKS[1:]:
        ax.axvline(t, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
        ax.annotate(lab, xy=(t, 1.0), xycoords=("data", "axes fraction"), xytext=(0, -2),
                    textcoords="offset points", ha="center", va="top", fontsize=fs - 1, color=INK2,
                    bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label(e) for e in order], fontsize=fs, color=INK)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[10, 14, 18, 22, 26, 30]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    ax.tick_params(axis="x", labelsize=fs, colors=INK2, length=0)
    ax.tick_params(axis="y", length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if not compact:
        ax.set_xlabel("recovery time (UTC): first hour of 24 h back at 50% of baseline or more.\n"
                  "Dashed lines: recovery dates in IODA's report (Google, telescope, active probing).",
                  fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=fs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_png, dpi=300 if compact else 200, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="results/real/cells.csv.gz")
    ap.add_argument("--asns", default="config/asns.yaml")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    cells = pd.read_csv(a.cells)
    cells["ts"] = pd.to_datetime(cells["ts"], utc=True)
    cells = cells[cells["window"] == "E4"]
    nm = names(a.asns)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    strip(cells, nm, out / "e4_ratio_strip.png")
    df = recovery_plot(cells, nm, out / "e4_recovery.png", out / "e4_recovery.csv",
                       compact_png=out / "e4_recovery_col.png")
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
