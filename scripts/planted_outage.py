"""Planted-outage test: the whole pipeline on real noise with known truth.

I take the real hourly data, pick event-free stretches before E2-E5 (the
same quiet weeks the visibility rule uses), and plant a national outage in
each one with a known start and end. Inside it every network's value is
cut by the depth E4 really had for that signal and network type: the
median of 1 - value/baseline over the E4 envelope. BGP barely moves in E4,
probing and the telescope drop most of the way, and the planted outages
copy that. Then the planted outages go into the event list like real ones
(so they stay out of baselines), the usual pipeline runs, and each signal
is scored against the known truth: recall, false-alarm rate, coverage, and
how many hours late it fires and clears.

Unlike the synthetic run (ssig synth-demo), the noise, gaps and visibility
here are real. Unlike the documentary reference, the truth is exact to the
hour.

    python scripts/planted_outage.py --obs <data/obs> --out results/planted
    python scripts/planted_outage.py --obs <data/obs> --out results/planted \
        --visibility quiet       # telescope with the quiet-week rule
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ssig import pipeline  # noqa: E402
from ssig.cli import load_obs  # noqa: E402
from ssig.config import Event, load_asns, load_events, load_signals  # noqa: E402
from ssig.grid import hourly_index  # noqa: E402

SIGS = ["ioda_bgp", "ioda_ping", "ioda_telescope", "ooni_volume"]
TYPES = ["fixed", "mobile"]
INK, INK2, GRID = "#1f2328", "#5b6470", "#e6e8eb"
COL = {"ioda_bgp": "#4269d0", "ioda_ping": "#efb118",
       "ioda_telescope": "#ff725c", "ooni_volume": "#6cc5b0"}
LABEL = {"ioda_bgp": "BGP", "ioda_ping": "Active probing",
         "ioda_telescope": "Telescope", "ooni_volume": "OONI volume"}


def e4_depths(cells: pd.DataFrame, event: Event,
              signals=SIGS, types=TYPES) -> dict[tuple[str, str], float]:
    """Median drop (1 - value/baseline) per (signal, network type) inside
    the event's envelope, clipped to [0, 1]. Uses the baseline column, so a
    network under the telescope floor still gives its depth."""
    c = cells[(cells.ts >= event.start) & (cells.ts < event.end)
              & cells.signal.isin(signals) & cells.entity_type.isin(types)]
    c = c[(c.baseline > 0) & c.value.notna()]
    drop = 1.0 - c.value / c.baseline
    d = drop.groupby([c.signal, c.entity_type]).median().clip(0.0, 1.0)
    return {k: float(v) for k, v in d.items()}


def plant(obs: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
          depth: dict[tuple[str, str], float],
          etype: dict[str, str]) -> pd.DataFrame:
    """Copy of the hourly obs with an outage planted in [start, end).

    A row of (signal, network type) with a depth d gets value * (1 - d).
    Missing values stay missing (I can't cut what wasn't measured), and
    rows with no depth (country, context signals, other types) are left
    alone. Depths are clipped to [0, 1] so a value never goes negative.
    """
    out = obs.copy()
    et = out["entity"].map(etype)
    d = pd.Series([depth.get((s, t), np.nan)
                   for s, t in zip(out["signal"], et)], index=out.index)
    hit = (out["ts"] >= start) & (out["ts"] < end) & d.notna()
    out.loc[hit, "value"] = out.loc[hit, "value"] * (1.0 - d[hit].clip(0, 1))
    return out


def pick_slots(quiet: dict[str, np.ndarray], index: pd.DatetimeIndex,
               rng: np.random.Generator, min_h: int = 24,
               max_h: int = 120) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """One planted outage per quiet stretch: random length in
    [min_h, max_h] hours and a random start hour, so onsets don't all fall
    at midnight. The whole outage sits inside the quiet hours."""
    slots = []
    for _, m in sorted(quiet.items()):
        hours = index[np.asarray(m, dtype=bool)]
        if len(hours) < max_h + 48:
            continue
        length = int(rng.integers(min_h, max_h + 1))
        i = int(rng.integers(24, len(hours) - length - 24))
        s = hours[i]
        if hours[i + length] - s != pd.Timedelta(hours=length):
            continue    # a gap in the quiet hours; skip rather than bridge
        slots.append((s, s + pd.Timedelta(hours=length)))
    return slots


def truth_series(cells: pd.DataFrame, planted: list[Event],
                 events: list[Event],
                 guard: pd.Timedelta = pd.Timedelta(days=7)) -> pd.Series:
    """1 inside a planted outage, 0 elsewhere, NaN within 'guard' of a real
    event (a real tail must not count as a false alarm)."""
    keys = cells.drop_duplicates(["entity", "ts"])[["entity", "ts"]]
    ts = pd.DatetimeIndex(keys["ts"])
    t = np.zeros(len(keys))
    for ev in events:
        t[np.asarray((ts >= ev.start - guard) & (ts < ev.end + guard))] = np.nan
    for ev in planted:
        t[np.asarray((ts >= ev.start) & (ts < ev.end))] = 1.0
    return pd.Series(t, index=pd.MultiIndex.from_frame(keys))


def run_once(obs, specs, events, asns, depth, seed, visibility):
    """Plant one outage per quiet stretch, run the pipeline, score against
    the truth. Returns the per-network rows for the planted windows."""
    index = hourly_index(obs.ts.min(), obs.ts.max() + pd.Timedelta(hours=1))
    quiet = pipeline._quiet_masks(index, events, 28, 7)
    quiet.pop("E1", None)       # no IODA data in 2019
    rng = np.random.default_rng(seed)
    slots = pick_slots(quiet, index, rng)
    etype = dict(zip(asns["entity"], asns["type"]))
    planted, o = [], obs
    for k, (s, e) in enumerate(slots):
        o = plant(o, s, e, depth, etype)
        planted.append(Event(f"P{k + 1}", "planted", s, e, "national",
                             "planted"))
    cells = pipeline.build_cells(o, specs, events + planted, asns,
                                 index=index, visibility=visibility)
    cells = cells[cells.window.isin([p.id for p in planted])]
    truth = truth_series(cells, planted, events)
    sub = {s: specs[s] for s in specs if s in SIGS}
    per, _ = pipeline.score(cells[cells.signal.isin(SIGS)],
                            events + planted, "truth", specs=sub,
                            truth=truth, boot=0)
    per["seed"] = seed
    per = per.merge(pd.DataFrame({"window": [p.id for p in planted],
                                  "start": [p.start for p in planted],
                                  "end": [p.end for p in planted]}),
                    on="window")
    return per


def summarize(per: pd.DataFrame) -> pd.DataFrame:
    """Pool the confusion counts over networks, planted outages and seeds,
    per (network type, signal). Lags are medians over network-outages."""
    rows = []
    for (et, sig), g in per.groupby(["entity_type", "signal"]):
        tp, fn, fp, tn = (int(g[k].sum()) for k in ["tp", "fn", "fp", "tn"])
        pos = int(g["n_ref_pos"].sum())
        rows.append({
            "entity_type": et, "signal": sig,
            "networks": g.entity.nunique(),
            "outages": len(g[g.n_pos_covered > 0]),
            "coverage_pos": g["n_pos_covered"].sum() / pos if pos else np.nan,
            "recall": tp / (tp + fn) if tp + fn else np.nan,
            "far": fp / (fp + tn) if fp + tn else np.nan,
            "onset_err_med_h": g["onset_lag_med_h"].median(),
            "recovery_err_med_h": g["recovery_lag_med_h"].median(),
            "recovery_err_p90_abs_h": g["recovery_lag_med_h"].abs()
                                       .quantile(0.9),
            "never_recovered": int(g["n_recovery_censored"].sum())})
    return pd.DataFrame(rows)


def _style(ax):  # same quiet axes as the M3 figures
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figure(per: pd.DataFrame, path: Path):
    """Left: recall per signal and network type. Right: onset and recovery
    error per network-outage (hours, 0 = exactly on time)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6),
                             gridspec_kw={"width_ratios": [1, 1.4]})
    s = summarize(per)
    ax = axes[0]
    ylab = []
    for i, (et, sig) in enumerate([(t, g) for t in TYPES for g in SIGS]):
        r = s[(s.entity_type == et) & (s.signal == sig)]
        ylab.append(f"{LABEL[sig]} ({et})")
        if len(r) and pd.notna(r.recall.iloc[0]):
            ax.barh(i, r.recall.iloc[0], color=COL[sig], height=0.6)
            ax.text(r.recall.iloc[0] + 0.02, i,
                    f"{r.recall.iloc[0]:.2f} (FA {r.far.iloc[0]:.2f})",
                    va="center", fontsize=7, color=INK)
        else:
            ax.text(0.02, i, "no data", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(ylab)))
    ax.set_yticklabels(ylab, fontsize=7.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("recall against planted truth\n(FA = false-alarm rate)",
                  fontsize=8, color=INK2)
    _style(ax)
    ax = axes[1]
    rng = np.random.default_rng(0)
    for i, (et, sig) in enumerate([(t, g) for t in TYPES for g in SIGS]):
        g = per[(per.entity_type == et) & (per.signal == sig)]
        for col, mk, dy in [("onset_lag_med_h", "o", -0.15),
                            ("recovery_lag_med_h", "D", 0.15)]:
            v = g[col].dropna().clip(-48, 96)
            ax.scatter(v, i + dy + rng.uniform(-0.06, 0.06, len(v)), s=9,
                       marker=mk, color=COL[sig], alpha=0.6, linewidths=0)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(range(len(ylab)))
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlim(-50, 100)
    ax.set_xlabel("hours late (circle: onset, diamond: recovery; "
                  "clipped at -48 and 96)", fontsize=8, color=INK2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", required=True)
    ap.add_argument("--out", default="results/planted")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--visibility", choices=["floor", "quiet"],
                    default="floor")
    ap.add_argument("--events-file", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    events = load_events(args.events_file)
    asns = load_asns()
    specs = load_signals()
    obs = load_obs(args.obs, specs)
    # depths come from a plain run of the real data, E4 envelope
    real = pipeline.build_cells(obs, specs, events, asns)
    e4 = next(e for e in events if e.id == "E4")
    depth = e4_depths(real, e4)
    pd.Series(depth).rename("depth").rename_axis(
        ["signal", "entity_type"]).to_csv(out / "planted_depths.csv")
    per = pd.concat([run_once(obs, specs, events, asns, depth, s,
                              args.visibility)
                     for s in range(args.seeds)], ignore_index=True)
    # only fixed and mobile networks get a depth, so only they're scored
    per = per[per.entity_type.isin(TYPES)]
    per.to_csv(out / "planted_per_entity.csv", index=False)
    s = summarize(per)
    s.to_csv(out / "planted_summary.csv", index=False)
    figure(per[per.entity_type.isin(TYPES)], out / "fig_planted.png")
    with pd.option_context("display.width", 200):
        print(pd.Series(depth).round(3).to_string())
        print(s.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
