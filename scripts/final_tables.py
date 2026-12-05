"""LaTeX rows for the two tables added in the final paper, straight from
the result files, so no number in them is typed by hand.

    python scripts/final_tables.py \
        --telescope results/final_quiet/compare/telescope_floor_vs_quiet.csv \
        --planted results/final_planted/planted_summary.csv \
        --planted-quiet results/final_planted_quiet/planted_summary.csv \
        --out results/final/tables
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LABEL = {"ioda_bgp": "BGP", "ioda_ping": "Active probing",
         "ioda_telescope": "Telescope", "ooni_volume": "OONI volume"}


def num(v, nd: int = 2) -> str:
    """0.734 -> '.73', 1 -> '1', 0 -> '.00', NaN -> '--' (the style of the
    M2 results table)."""
    if v is None or pd.isna(v):
        return "--"
    s = f"{float(v):.{nd}f}"
    if s == f"{1:.{nd}f}":
        return "1"
    return s[1:] if s.startswith("0.") else s


def hours(v) -> str:
    """Signed whole hours with a real minus sign: 0, +8, $-$12, --."""
    if pd.isna(v):
        return "--"
    h = int(round(float(v)))
    return "0" if h == 0 else (f"+{h}" if h > 0 else f"$-${-h}")


def pair(a, b, nd: int = 2) -> str:
    """'floor / quiet' in one cell."""
    return f"{num(a, nd)} / {num(b, nd)}"


def telescope_rows(t: pd.DataFrame) -> list[str]:
    """One row per (event, type) with floor / quiet in every cell. E1 has
    no telescope data at all and fixed networks have no disrupted hours in
    E2, so both are left out."""
    rows = []
    for (ev, et), g in t[t.entity_type.isin(["fixed", "mobile"])].groupby(
            ["event", "entity_type"]):
        f = g[g.rule == "floor"].iloc[0]
        q = g[g.rule == "quiet"].iloc[0]
        if ev == "E1" or (ev == "E2" and et == "fixed"):
            continue
        rows.append(" & ".join([
            ev, et.capitalize(), f"{int(f.visible)} / {int(q.visible)}",
            pair(f.coverage_pos, q.coverage_pos), pair(f.recall, q.recall),
            pair(f.far, q.far), pair(f.auc, q.auc)]) + r" \\")
    return rows


def planted_rows(p: pd.DataFrame, pq: pd.DataFrame) -> list[str]:
    """Per type and signal; the telescope gets a second row with the
    quiet-week rule."""
    rows = []
    for et in ["fixed", "mobile"]:
        first = True
        for sig in ["ioda_bgp", "ioda_ping", "ioda_telescope",
                    "ooni_volume"]:
            for rule, d in [("", p), (" (quiet)", pq)]:
                if rule and sig != "ioda_telescope":
                    continue
                r = d[(d.entity_type == et) & (d.signal == sig)].iloc[0]
                lab = f"{et.capitalize()} ({int(r.networks)})" if first else ""
                first = False
                rows.append(" & ".join([
                    lab, LABEL[sig] + rule, num(r.coverage_pos),
                    num(r.recall), num(r.far),
                    hours(r.onset_err_med_h), hours(r.recovery_err_med_h),
                    str(int(r.never_recovered))]) + r" \\")
        if et == "fixed":
            rows.append(r"\midrule")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telescope", required=True)
    ap.add_argument("--planted", required=True)
    ap.add_argument("--planted-quiet", required=True)
    ap.add_argument("--out", default="results/final/tables")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = telescope_rows(pd.read_csv(a.telescope))
    p = planted_rows(pd.read_csv(a.planted), pd.read_csv(a.planted_quiet))
    (out / "telescope_rows.tex").write_text("\n".join(t) + "\n")
    (out / "planted_rows.tex").write_text("\n".join(p) + "\n")
    print("\n".join(t))
    print("\n".join(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
