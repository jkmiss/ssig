"""Tor Metrics user estimates (daily, per country).

  https://metrics.torproject.org/userstats-relay-country.csv?start=YYYY-MM-DD&end=YYYY-MM-DD&country=ir&events=off
      columns: date, country, users, lower, upper, frac
  https://metrics.torproject.org/userstats-bridge-country.csv?start=&end=&country=ir
      columns: date, country, users, frac
The CSVs start with comment lines beginning with '#', which parse skips.

Context only, not a shutdown detector: during a shutdown Tor use can fall
(people are offline) or rise (people work around the block), depending on
what's whitelisted. The direction is ambiguous, so I report it, never score it."""
from __future__ import annotations

import io

import pandas as pd

from .http import Fetcher

BASE = "https://metrics.torproject.org"


def fetch(fetcher: Fetcher, start, end, country: str = "ir", kind: str = "relay") -> str:
    """Daily users CSV for relays (direct) or bridges (hidden entry points).
    events=off turns off Tor's own event markers."""
    path = {"relay": "userstats-relay-country.csv", "bridge": "userstats-bridge-country.csv"}[kind]
    params = {"start": pd.Timestamp(start).strftime("%Y-%m-%d"), "end": pd.Timestamp(end).strftime("%Y-%m-%d"),
              "country": country.lower()}
    if kind == "relay":
        params["events"] = "off"
    return fetcher.get("tor", f"{BASE}/{path}", params, as_json=False)


def parse(csv_text: str, kind: str = "relay", country: str = "IR") -> pd.DataFrame:
    """CSV -> rows of tor_users or tor_bridge_users for the country."""
    df = pd.read_csv(io.StringIO(csv_text), comment="#")
    df = df.dropna(subset=["date"])
    ts = pd.to_datetime(df["date"], utc=True)
    sig = "tor_users" if kind == "relay" else "tor_bridge_users"
    return pd.DataFrame({"entity": f"country:{country}", "ts": ts, "signal": sig,
                         "value": pd.to_numeric(df["users"], errors="coerce").astype(float)})
