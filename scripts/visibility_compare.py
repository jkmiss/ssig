"""Telescope visibility: the fixed 20-IP floor against the quiet-week rule.

Takes two scored runs of the same data, one with the default floor and one
with --visibility quiet, and writes one small table: networks the telescope
can see, its coverage, recall, false-alarm rate and ROC area per event and
network type, and the H3 timing (telescope recovery minus probing recovery)
at country level and per network.

    python scripts/visibility_compare.py --floor results/real \
        --quiet results/quiet --out results/quiet/compare
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2_figures import EVENTS, runs  # noqa: E402

TYPES = ["fixed", "mobile", "country"]


def visible_networks(cells: pd.DataFrame, sig: str = "ioda_telescope"):
    """Networks with at least one telescope state in each event window."""
    c = cells[(cells.signal == sig) & cells.state.notna()]
    return c.groupby(["window", "entity_type"])["entity"].nunique()


def recovery(g: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp):
    """End of the last disrupted run of 6 h or more, the rule the paper uses
    for country-level timing (m2_figures.timing_table)."""
    x = g[(g.ts >= a - pd.Timedelta(days=2))
          & (g.ts < b + pd.Timedelta(days=10))].sort_values("ts")
    x = x.reset_index(drop=True)
    r = runs(x["state"].to_numpy(dtype=float))
    if not r:
        return pd.NaT
    return x.ts[r[-1][1] - 1] + pd.Timedelta(hours=1)


def h3_lags(cells: pd.DataFrame) -> pd.DataFrame:
    """Telescope minus probing recovery, in hours, in E4 and E5. Negative
    means the telescope recovered first, which is what H3 predicts."""
    rows = []
    for eid in ["E4", "E5"]:
        _, a, b = EVENTS[eid]
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        for (ent, et), g in cells[cells.signal.isin(
                ["ioda_ping", "ioda_telescope"])].groupby(
                ["entity", "entity_type"]):
            rec = {s: recovery(gs, a, b) for s, gs in g.groupby("signal")}
            t, p = rec.get("ioda_telescope"), rec.get("ioda_ping")
            if t is None or p is None or pd.isna(t) or pd.isna(p):
                continue
            rows.append({"event": eid, "entity": ent, "entity_type": et,
                         "lag_h": (t - p) / pd.Timedelta(hours=1)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", default="results/real")
    ap.add_argument("--quiet", default="results/quiet")
    ap.add_argument("--out", default="results/quiet/compare")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, h3 = [], []
    for rule, d in [("floor", args.floor), ("quiet", args.quiet)]:
        cells = pd.read_csv(Path(d) / "cells.csv.gz", parse_dates=["ts"])
        s = pd.read_csv(Path(d) / "summary_documentary.csv")
        s = s[(s.signal == "ioda_telescope") & s.entity_type.isin(TYPES)]
        vis = visible_networks(cells)
        for _, r in s.iterrows():
            rows.append({"rule": rule, "event": r.window,
                         "entity_type": r.entity_type,
                         "visible": int(vis.get((r.window, r.entity_type), 0)),
                         "coverage_pos": r.coverage_pos, "recall": r.recall,
                         "far": r.far, "auc": r.auc})
        lg = h3_lags(cells)
        lg["rule"] = rule
        h3.append(lg)
    t = pd.DataFrame(rows).sort_values(["event", "entity_type", "rule"])
    t.to_csv(out / "telescope_floor_vs_quiet.csv", index=False)
    h = pd.concat(h3, ignore_index=True)
    h.to_csv(out / "h3_lags_floor_vs_quiet.csv", index=False)
    summ = h.groupby(["rule", "event", "entity_type"])["lag_h"].agg(
        ["count", "median", "min", "max"]).reset_index()
    summ.to_csv(out / "h3_lags_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t.round(3).to_string(index=False))
        print(summ.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
