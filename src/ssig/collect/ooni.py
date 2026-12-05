"""OONI aggregation API.

Checked against the ooni/backend source and live calls for all five events
(Oct 2026).

  GET https://api.ooni.io/api/v1/aggregation
      probe_cc, probe_asn ("AS58224", comma-separated), test_name, since, until,
      time_grain (hour | day | week | month | year | auto),
      axis_x, axis_y (measurement_start_day, probe_asn, test_name, ...),
      format (JSON | CSV)
  Hourly grain is only allowed for windows of 7 days or less, so I pull
  hourly history week by week. Quirk: the time column is still called
  `measurement_start_day` even when it holds hours.
  Result rows: anomaly_count, confirmed_count, failure_count, ok_count,
  measurement_count + the axis fields (probe_asn as an integer). Each test
  lands in exactly one bucket: ok = nothing blocked, anomaly = looked
  blocked, confirmed = known block page, failure = the test itself broke.

Three signals per network-hour:
  ooni_volume   number of tests (measurement_count). This is the one I score.
                Zero means something: if OONI returns nothing for an hour
                inside a week I fetched fine, nobody ran a test, so it's 0,
                not missing.
  ooni_anomaly  (anomaly + confirmed) / (anomaly + confirmed + ok); NaN when
                there are no usable tests. Measures censorship, not
                shutdowns, so context only.
  ooni_failure  failure_count / measurement_count. Idea: if phones run tests
                during a blackout and upload them later, the blackout shows
                up as failures, not silence. Unverified. Context only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .http import Fetcher

URL = "https://api.ooni.io/api/v1/aggregation"


def _check(body) -> str | None:  # error text for a 200-but-error reply, else None
    if not isinstance(body, dict) or "result" not in body:
        return f"no 'result' in reply: {str(body)[:200]}"
    if body.get("error") or body.get("msg"):
        return str(body.get("error") or body.get("msg"))
    return None
MAX_HOURLY_WINDOW = pd.Timedelta(days=7)


def fetch_hourly(fetcher: Fetcher, start, end, probe_cc: str = "IR", test_name: str | None = None) -> list[tuple]:
    """One request per 7-day window. Returns [(window_start, window_end, reply), ...]
    so the parser knows exactly which hours each reply covers."""
    out = []
    t = pd.Timestamp(start).floor("D")
    end = pd.Timestamp(end)
    while t < end:
        u = min(t + MAX_HOURLY_WINDOW, end.ceil("D"))
        params = {"probe_cc": probe_cc, "since": t.strftime("%Y-%m-%d"), "until": u.strftime("%Y-%m-%d"),
                  "time_grain": "hour", "axis_x": "measurement_start_day", "axis_y": "probe_asn"}
        if test_name:
            params["test_name"] = test_name
        out.append((t, u, fetcher.get("ooni", URL, params, validate=_check)))
        t = u
    return out


def _utc(t) -> pd.Timestamp:  # make sure a timestamp is in UTC
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


COUNTS = ["measurement_count", "anomaly_count", "confirmed_count", "failure_count", "ok_count"]


def parse(windows: list[tuple], asns: list[int] | None = None, country: str = "IR") -> pd.DataFrame:
    """Replies from fetch_hourly -> rows for each ASN and the country.

    Rows are clipped to [window_start, window_end), so it doesn't matter
    whether the API treats `until` as inclusive. The country series sums ALL
    Iranian networks the API returned, not only my 15.
    """
    asn_parts, cc_parts = [], []
    for t0, t1, payload in windows:
        hours = pd.date_range(_utc(t0), _utc(t1), freq="h", inclusive="left")
        err = _check(payload)
        if err:
            # never turn an error reply into a week of zero tests: that would
            # look exactly like a shutdown
            raise RuntimeError(f"OONI window {t0}..{t1}: {err}")
        res = pd.DataFrame(payload.get("result", []))
        if res.empty:
            res = pd.DataFrame(columns=["measurement_start_day", "probe_asn"] + COUNTS)
        res["ts"] = pd.to_datetime(res["measurement_start_day"], utc=True)
        for c in COUNTS:
            res[c] = pd.to_numeric(res[c], errors="coerce").fillna(0)
        cc = res.groupby("ts")[COUNTS].sum().reindex(hours, fill_value=0)
        cc.index.name = "ts"
        cc_parts.append(cc.reset_index())
        keep = asns if asns is not None else sorted(pd.to_numeric(res["probe_asn"]).dropna().astype(int).unique().tolist())
        full = pd.MultiIndex.from_product([keep, hours], names=["probe_asn", "ts"])
        res["probe_asn"] = pd.to_numeric(res["probe_asn"], errors="coerce")
        a = res.dropna(subset=["probe_asn"]).astype({"probe_asn": int}).groupby(["probe_asn", "ts"])[COUNTS].sum()
        asn_parts.append(a.reindex(full, fill_value=0).reset_index())
    out = []
    frames = []
    if asn_parts:
        g = pd.concat(asn_parts, ignore_index=True)
        frames.append((g, g["probe_asn"].map(lambda x: f"asn:{int(x)}")))
    if cc_parts:
        c = pd.concat(cc_parts, ignore_index=True)
        frames.append((c, f"country:{country}"))
    for df, ent in frames:
        bad = df["anomaly_count"] + df["confirmed_count"]
        usable = bad + df["ok_count"]
        # no usable tests -> rate is missing, not 0
        with np.errstate(divide="ignore", invalid="ignore"):
            anomaly = np.where(usable > 0, bad / usable, np.nan)
            failure = np.where(df["measurement_count"] > 0, df["failure_count"] / df["measurement_count"], np.nan)
        for sig, v in (("ooni_volume", df["measurement_count"]), ("ooni_anomaly", anomaly), ("ooni_failure", failure)):
            out.append(pd.DataFrame({"entity": ent, "ts": df["ts"], "signal": sig,
                                     "value": np.asarray(v, dtype=float)}))
    if not out:
        return pd.DataFrame(columns=["entity", "ts", "signal", "value"])
    return pd.concat(out, ignore_index=True)
