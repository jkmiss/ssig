"""RIPEstat routing history: a second, independent BGP gauge next to IODA's.

  https://stat.ripe.net/data/routing-history/data.json?resource=AS58224&starttime=&endtime=&min_peers=10
  Response: data.by_origin[].prefixes[].{prefix, timelines[{starttime, endtime, full_peers_seeing, ...}]}

Each timeline is a stretch of time when the prefix was seen by at least
`min_peers` RIS full-feed peers. I turn that into hourly "/24 equivalents
visible", the same unit as IODA's BGP signal, so the two gauges can be
compared directly (a gauge R&R check on the control-plane signal).

Caveat: routing-history is built from RIS table dumps every few hours, so it's
coarser than hourly. Good for "routes stayed up for days", not for the onset
hour. For onset timing use IODA bgp or BGP update streams (PyBGPStream).
It's the only BGP source for E1 (2019), since IODA serves none."""
from __future__ import annotations

import ipaddress

import numpy as np
import pandas as pd

from .http import Fetcher

URL = "https://stat.ripe.net/data/routing-history/data.json"


def fetch(fetcher: Fetcher, asn: int, start, end, min_peers: int = 10) -> dict:  # one request per network, whole window
    params = {"resource": f"AS{asn}", "starttime": pd.Timestamp(start).strftime("%Y-%m-%dT%H:%M:%S"),
              "endtime": pd.Timestamp(end).strftime("%Y-%m-%dT%H:%M:%S"), "min_peers": min_peers}
    return fetcher.get("ripestat", URL, params)


def slash24_equiv(prefix: str) -> float:  # /22 = 4, /16 = 256, /25 = 0.5; IPv6 = 0 (IPv4 only)
    net = ipaddress.ip_network(prefix, strict=False)
    if net.version != 4:
        return 0.0
    return float(2 ** (24 - net.prefixlen)) if net.prefixlen <= 24 else 1.0 / 2 ** (net.prefixlen - 24)


def parse(payload: dict, asn: int, start, end) -> pd.DataFrame:
    """Hourly count of unique /24s covered by visible IPv4 prefixes.

    Nested prefixes are collapsed, so a /24 inside an announced /16 isn't
    counted twice (IODA counts the same way). An empty reply gives NaN
    (unknown), never 0 (withdrawn): mixing those up would invent shutdowns."""
    def utc(x):
        t = pd.Timestamp(x)
        return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    hours = pd.date_range(utc(start), utc(end), freq="h", inclusive="left")
    origins = payload.get("data", {}).get("by_origin", [])
    if not origins:
        return pd.DataFrame({"entity": f"asn:{asn}", "ts": hours, "signal": "ripe_bgp", "value": np.nan})
    visible: list[list] = [[] for _ in range(len(hours))]
    h0 = hours[0]
    for origin in origins:
        for p in origin.get("prefixes", []):
            net = ipaddress.ip_network(p["prefix"], strict=False)
            if net.version != 4:
                continue
            for tl in p.get("timelines", []):
                a, b = utc(tl["starttime"]), utc(tl["endtime"])
                i = max(0, int(np.ceil((a - h0) / pd.Timedelta(hours=1))))
                j = min(len(hours), int(np.floor((b - h0) / pd.Timedelta(hours=1))) + 1)
                for k in range(i, j):
                    visible[k].append(net)
    vals = np.array([sum(slash24_equiv(str(n)) for n in ipaddress.collapse_addresses(v)) if v else 0.0
                     for v in visible])
    return pd.DataFrame({"entity": f"asn:{asn}", "ts": hours, "signal": "ripe_bgp", "value": vals})
