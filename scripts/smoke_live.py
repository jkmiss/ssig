"""Five live API calls, printed compactly, before the long pulls.

Run from the repo root:  python scripts/smoke_live.py
Prints the shape of each reply and what my parsers make of it, so a wrong
assumption shows up in one minute instead of after an hour of pulling.
Replies are cached under data/raw_smoke (safe to delete).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssig.collect import ioda, ooni  # noqa: E402
from ssig.collect.http import Fetcher  # noqa: E402

F = Fetcher("data/raw_smoke")
DAY0, DAY1 = "2026-01-08", "2026-01-09"   # first day of the January 2026 shutdown (E4)


def show_ioda(entity_type, code, ds):
    print(f"\n=== IODA {entity_type}/{code} {ds} {DAY0}..{DAY1}")
    try:
        payloads = ioda.fetch_raw(F, entity_type, code, DAY0, DAY1, ds)
    except Exception as e:  # print the error and keep going
        print("ERROR:", repr(e)[:400])
        return
    p = payloads[0]
    print("top-level keys:", sorted(p.keys()) if isinstance(p, dict) else type(p))
    series = list(ioda._series_objects(p.get("data", [])))
    print("series found:", len(series))
    for s in series[:6]:
        vals = s.get("values") or []
        meta = {k: v for k, v in s.items() if k != "values"}
        print("  meta:", json.dumps(meta, default=str)[:300])
        print(f"  n_values={len(vals)}  n_null={sum(v is None for v in vals)}  first={vals[:5]}")
    df = ioda.parse_raw(p)
    print("parsed rows:", len(df), "| signals:", sorted(df["signal"].unique()) if len(df) else "-",
          "| entities:", sorted(df["entity"].unique()) if len(df) else "-")


def show_ooni():
    print(f"\n=== OONI aggregation IR hourly by ASN 2026-01-01..2026-01-08")
    try:
        wins = ooni.fetch_hourly(F, "2026-01-01", "2026-01-08")
    except Exception as e:
        print("ERROR:", repr(e)[:400])
        return
    t0, t1, body = wins[0]
    print("top-level keys:", sorted(body.keys()))
    res = body.get("result", [])
    print("result rows:", len(res))
    for r in res[:3]:
        print("  row:", json.dumps(r, default=str)[:300])
    df = ooni.parse(wins, asns=[44244, 197207, 58224])
    vol = df[(df["signal"] == "ooni_volume") & (df["entity"] == "country:IR")]
    print("parsed rows:", len(df), "| country hours:", len(vol), "| country measurements:", int(vol["value"].sum()))


if __name__ == "__main__":
    show_ioda("country", "IR", "bgp")
    show_ioda("asn", "44244", "ping-slash24")
    show_ioda("asn", "44244", "merit-nt")
    show_ioda("country", "IR", "gtr")
    show_ooni()
    print("\nDone. Compare the shapes above with what the collectors expect.")
