"""IODA API v2 (Georgia Tech Internet Intelligence Lab).

Checked against the ioda-api source (InetIntel/ioda-api, Aug 2026) and live
calls for all five events (Oct 2026).

Finding: the API returns empty data for bgp, ping-slash24 and merit-nt for all
of 2019, including the E1 week itself (checked live, Oct 28, 2026). Only
Google traffic (gtr) is served for 2019.

  GET /v2/signals/raw/{entityType}/{entityCode}?from=&until=&datasource=&maxPoints=&sourceParams=
      entityType: continent | country | region | geoasn | asn
      entityCode: "IR" or "58224" (bare ASN number)
      from/until: Unix seconds
      datasource: bgp (300 s) | ping-slash24 (600 s) | merit-nt (300 s) |
                  gtr / gtr-norm / gtr-sarima (1800 s) | ...
      ucsd-nt is commented out server-side, so the pre-2022 UCSD telescope
      can't be requested at all. I omit maxPoints to get full resolution.
  Response: {type, metadata, requestParameters, error, perf, data, ...};
      data holds series objects {entityType, entityCode, datasource, from,
      until, step, nativeStep, values[]}, sometimes wrapped in an extra
      list. parse_raw handles either shape.

  Also documented (alerts used by fetch_alerts, not in the current results):
  GET /v2/outages/alerts?from=&until=&entityType=&entityCode=&datasource=&limit=&page=
  GET /v2/outages/events?from=&until=&entityType=&entityCode=&datasource=&format=codf|ioda&includeAlerts=
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .http import Fetcher

BASE = "https://api.ioda.inetintel.cc.gatech.edu/v2"
# IODA's datasource names -> the names I use in the project
SIGNAL_NAMES = {"bgp": "ioda_bgp", "ping-slash24": "ioda_ping", "merit-nt": "ioda_telescope",
                "ucsd-nt": "ioda_telescope_ucsd", "gtr": "ioda_google", "gtr-norm": "ioda_google_norm"}
DEFAULT_CHUNK = pd.Timedelta(days=7)  # max per request: small replies, and an interrupted pull resumes


def _unix(t) -> int:  # timestamp -> Unix seconds, UTC (no time zone = UTC)
    return int(pd.Timestamp(t).tz_convert("UTC").timestamp()) if pd.Timestamp(t).tzinfo else int(
        pd.Timestamp(t).tz_localize("UTC").timestamp())


def _chunks(start, end, step: pd.Timedelta) -> Iterable[tuple[pd.Timestamp, pd.Timestamp]]:  # [start, end) in step-sized pieces
    t = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while t < end:
        u = min(t + step, end)
        yield t, u
        t = u


def fetch_raw(fetcher: Fetcher, entity_type: str, entity_code: str, start, end, datasource: str,
              chunk: pd.Timedelta = DEFAULT_CHUNK, source_params: str | None = None) -> list[dict]:
    """Fetch one raw signal in 7-day chunks; returns the list of JSON replies.
    Replies with a non-empty `error` field raise and aren't cached."""
    url = f"{BASE}/signals/raw/{entity_type}/{entity_code}"
    out = []
    for a, b in _chunks(start, end, chunk):
        params = {"from": _unix(a), "until": _unix(b), "datasource": datasource}
        if source_params:
            params["sourceParams"] = source_params
        out.append(fetcher.get("ioda", url, params,
                               validate=lambda b: (b.get("error") if isinstance(b, dict) else "not JSON object")))
    return out


def _series_objects(data) -> Iterable[dict]:  # every object with "values", however deep it's nested
    if isinstance(data, dict):
        if "values" in data:
            yield data
        else:
            for v in data.values():
                yield from _series_objects(v)
    elif isinstance(data, list):
        for x in data:
            yield from _series_objects(x)


def _entity(entity_type: str, code) -> str:  # "asn:58224" or "country:IR"
    if entity_type == "asn":
        return f"asn:{int(code)}"
    if entity_type == "country":
        return f"country:{code}"
    return f"{entity_type}:{code}"


def parse_raw(payload: dict) -> pd.DataFrame:
    """One reply -> rows of (entity, ts, signal, value).

    null -> NaN, i.e. missing, never zero. Telescope nulls only become zeros
    later (grid.telescope_nulls_as_zero), where the control series shows the
    telescope was running."""
    if payload.get("error"):
        raise RuntimeError(f"IODA error: {payload['error']}")
    rows = []
    for s in _series_objects(payload.get("data", [])):
        ds = s.get("datasource", "")
        # gtr carries several Google products (subtype); I only score web search
        if ds.startswith("gtr") and s.get("subtype") not in (None, "", "WEB_SEARCH"):
            continue
        # IODA sends a start time and a step, not a timestamp per value
        step = int(s.get("step") or s.get("nativeStep"))
        start = int(s["from"])
        vals = np.array([np.nan if v is None else float(v) for v in s["values"]], dtype=float)
        ts = pd.to_datetime(start + step * np.arange(len(vals)), unit="s", utc=True)
        rows.append(pd.DataFrame({"entity": _entity(s.get("entityType", ""), s.get("entityCode", "")),
                                  "ts": ts, "signal": SIGNAL_NAMES.get(ds, f"ioda_{ds}"), "value": vals}))
    if not rows:
        return pd.DataFrame(columns=["entity", "ts", "signal", "value"])
    df = pd.concat(rows, ignore_index=True)
    # neighbouring chunks can both include the boundary point; keep one
    return df.drop_duplicates(["entity", "ts", "signal"], keep="first")


def collect(fetcher: Fetcher, entities: list[tuple[str, str]], start, end,
            datasources: Iterable[str] = ("bgp", "ping-slash24", "merit-nt"),
            country_only: Iterable[str] = ("gtr",), country: str = "IR") -> pd.DataFrame:
    """BGP, probing and telescope for every entity, plus Google traffic for the
    country only (IODA has no per-network Google data)."""
    parts = []
    for et, code in entities:
        for ds in datasources:
            for p in fetch_raw(fetcher, et, code, start, end, ds):
                parts.append(parse_raw(p))
    for ds in country_only:
        for p in fetch_raw(fetcher, "country", country, start, end, ds):
            parts.append(parse_raw(p))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["entity", "ts", "signal", "value"])


CONTROL_SIGNAL = "ioda_telescope_control"


def collect_control(fetcher: Fetcher, start, end, country: str = "US") -> pd.DataFrame:
    """Merit telescope series for a big country outside Iran (US), as a control.

    IODA returns null when no packets came from an entity in an interval.
    During a shutdown that null means zero traffic, but it could also mean the
    telescope itself was down. The control tells the two apart: if the US has
    data at that time, the telescope was up, so Iran's null is a real zero.
    """
    parts = [parse_raw(p) for p in fetch_raw(fetcher, "country", country, start, end, "merit-nt")]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["entity", "ts", "signal", "value"])
    df["signal"] = CONTROL_SIGNAL
    return df


def fetch_alerts(fetcher: Fetcher, entity_type: str, entity_code: str, start, end,
                 datasource: str | None = None, limit: int = 500) -> list[dict]:
    """IODA's own alerts, to score IODA's live detector as it actually runs.
    Pages through 500 at a time. Not used in the current results (planned
    for Milestone III)."""
    out, page = [], 0
    while True:
        params = {"from": _unix(start), "until": _unix(end), "entityType": entity_type,
                  "entityCode": entity_code, "limit": limit, "page": page}
        if datasource:
            params["datasource"] = datasource
        p = fetcher.get("ioda", f"{BASE}/outages/alerts", params)
        batch = p.get("data") or []
        out.extend(batch)
        if len(batch) < limit:
            return out
        page += 1


def parse_alerts(alerts: list[dict]) -> pd.DataFrame:
    """Alerts -> a table, with Unix times converted and entity names normalized."""
    if not alerts:
        return pd.DataFrame(columns=["time", "datasource", "level", "condition", "value", "historyValue", "entity"])
    df = pd.DataFrame(alerts)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    if "entity" in df and isinstance(df["entity"].iloc[0], dict):
        df["entity"] = df["entity"].map(lambda e: _entity(e.get("type", ""), e.get("code", "")))
    return df
