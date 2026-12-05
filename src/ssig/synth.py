"""Synthetic Iran-like data with known truth, to test the pipeline end to end.

Three events copy the techniques in the real study:

S1  bgp_partial    national, ~5 days. Routes partly withdrawn: every signal drops.
S2  curfew_mobile  mobile networks only, nightly 12:30-20:30 UTC on 10 of 15
                   days. BGP barely moves; fixed lines unaffected.
S3  null_route     national, ~15 days. Routes stay up (BGP flat), traffic ~2%.
                   Staggered "recovery": Google traffic comes back 6 days
                   early through whitelisting, the telescope recovers with
                   the truth, active probing 72 h late.

Blind spots built in on purpose (what I expected to find in the real data):
- Mobile networks have ~3 pingable /24s (carrier-grade NAT), below the
  probing floor, so active probing abstains on them. The real data turned
  out differently: probing had data on mobile networks and called curfew
  hours normal (H2).
- One small fixed network has too few telescope sources (< 20) to be scored.
- OONI volume on the transit network is too low to be scored.

Truth: per network, z = 1 when ordinary users can't reach the global
Internet. Country truth: z = 1 when >= 50% of traffic is cut.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Event


@dataclass
class SynthData:
    """The synthetic observations, the truth, the events and the networks."""
    obs: pd.DataFrame
    truth: pd.Series         # (entity, hour) -> 0/1
    events: list[Event]
    asns: pd.DataFrame


def _asns() -> pd.DataFrame:
    """Eight made-up networks: baseline traffic, /24 count, pingable /24s, telescope sources."""
    rows = [
        ("asn:1001", 1001, "Mobile A", "mobile", 1200, 450, 3, 70),
        ("asn:1002", 1002, "Mobile B", "mobile", 900, 350, 3, 60),
        ("asn:1003", 1003, "Mobile C", "mobile", 300, 150, 2, 40),
        ("asn:2001", 2001, "Fixed A", "fixed", 800, 900, 450, 160),
        ("asn:2002", 2002, "Fixed B", "fixed", 500, 600, 300, 110),
        ("asn:2003", 2003, "Fixed C", "fixed", 300, 300, 160, 60),
        ("asn:2004", 2004, "Fixed D (small)", "fixed", 80, 60, 35, 12),
        ("asn:3001", 3001, "Transit", "transit", 150, 250, 150, 40),
    ]
    df = pd.DataFrame(rows, columns=["entity", "asn", "name", "type", "traffic", "n24", "ping24", "tele"])
    return df


def make_synthetic(seed: int = 0, start: str = "2026-01-01", days: int = 160) -> SynthData:
    """Build 160 days of hourly data for 8 networks + the country, with the three events above."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start, tz="UTC")
    idx = pd.date_range(t0, t0 + pd.Timedelta(days=days), freq="h", inclusive="left")
    T = len(idx)
    hours = np.arange(T)
    day = hours // 24
    hod = np.asarray(idx.hour)
    dow = np.asarray(idx.dayofweek)  # Friday = 4, Iran's weekend

    def D(d, h=0):
        return t0 + pd.Timedelta(days=d, hours=h)

    events = [
        Event("S1", "synthetic route withdrawal", D(60), D(66), "national", "bgp_partial"),
        Event("S2", "synthetic mobile curfews", D(95), D(110), "mobile", "curfew_mobile",
              daily_window_utc=("12:30", "20:30")),
        Event("S3", "synthetic null-route blackout", D(130), D(150), "national", "null_route"),
    ]
    asns = _asns()

    # --- truth per ASN --------------------------------------------------------
    s1 = (idx >= D(60, 6)) & (idx < D(65, 18))
    curfew_days = sorted(rng.choice(np.arange(95, 110), size=10, replace=False))
    tod = hod * 60 + 30
    in_curfew_time = (tod >= 12 * 60 + 30) & (tod < 20 * 60 + 30)
    s2 = np.isin(day, curfew_days) & in_curfew_time
    s3 = (idx >= D(130, 18)) & (idx < D(146))
    s3_whitelist = (idx >= D(140)) & (idx < D(146))       # Google comes back early
    s3_ping_late = (idx >= D(146)) & (idx < D(149))       # probing comes back 72 h late

    diurnal = 1 + 0.45 * np.sin(2 * np.pi * (hod - 12) / 24)
    weekly = np.where(dow == 4, 0.85, 1.0)

    obs_rows = []
    truth_parts = []
    country_traffic = np.zeros(T)
    country_cut = np.zeros(T)
    country_parts = {k: np.zeros(T) for k in ["ioda_bgp", "ioda_ping", "ioda_telescope", "cf_traffic", "ooni_volume"]}

    for a in asns.itertuples():
        jit = int(rng.integers(-2, 3))
        zb = np.roll(s1, jit) | np.roll(s3, jit)
        if a.type == "mobile":
            zb = zb | s2
        z = zb.astype(float)
        truth_parts.append(pd.Series(z, index=pd.MultiIndex.from_arrays([[a.entity] * T, idx], names=["entity", "ts"])))

        traffic_mult = np.where(z == 1, 0.03, 1.0)
        base_traffic = a.traffic * diurnal * weekly
        traffic = base_traffic * traffic_mult * rng.lognormal(0, 0.08, T)
        country_traffic += base_traffic
        country_cut += base_traffic * (z == 1)

        # BGP: partial withdrawal only in S1, tiny dip during curfews, flat in S3
        bgp_mult = np.ones(T)
        bgp_mult[np.roll(s1, jit)] = 0.55
        if a.type == "mobile":
            bgp_mult[s2] = 0.995
        bgp = np.round(a.n24 * bgp_mult * (1 + rng.normal(0, 0.0015, T)))

        # active probing: drops in every blackout, comes back 72 h late in S3
        ping_mult = np.where(z == 1, 0.04, 1.0)
        ping_mult[np.roll(s3_ping_late, jit)] = 0.04
        ping = rng.poisson(np.maximum(a.ping24 * (1 + 0.04 * np.sin(2 * np.pi * hod / 24)) * ping_mult, 0.01))

        # telescope: unique sources, Poisson, follows the truth
        tele = rng.poisson(np.maximum(a.tele * diurnal * np.where(z == 1, 0.08, 1.0), 0.01))

        # OONI: test volume, silent when offline
        ooni_rate = {"mobile": 7.0, "fixed": 5.0, "transit": 0.3}[a.type] * (a.traffic / 800) * diurnal
        ooni = rng.poisson(np.maximum(ooni_rate * np.where(z == 1, 0.0, 1.0), 0.0))

        for sig, v in [("ioda_bgp", bgp), ("ioda_ping", ping), ("ioda_telescope", tele),
                       ("cf_traffic", traffic), ("ooni_volume", ooni)]:
            obs_rows.append(pd.DataFrame({"entity": a.entity, "ts": idx, "signal": sig, "value": v.astype(float)}))
            country_parts[sig] += v

    # --- country entity -----------------------------------------------------------
    cz = (country_cut / country_traffic >= 0.5).astype(float)
    truth_parts.append(pd.Series(cz, index=pd.MultiIndex.from_arrays([["country:IR"] * T, idx], names=["entity", "ts"])))
    google_mult = np.where(cz == 1, 0.04, 1.0)
    google_mult[s3_whitelist] = 0.6
    google = country_traffic * google_mult * rng.lognormal(0, 0.05, T)
    for sig, v in country_parts.items():
        obs_rows.append(pd.DataFrame({"entity": "country:IR", "ts": idx, "signal": sig, "value": v.astype(float)}))
    obs_rows.append(pd.DataFrame({"entity": "country:IR", "ts": idx, "signal": "ioda_google", "value": google}))

    # a few random outages of the data feeds themselves (missing, not zero)
    obs = pd.concat(obs_rows, ignore_index=True)
    drop = rng.random(len(obs)) < 0.01
    obs.loc[drop, "value"] = np.nan

    asns_out = pd.concat([asns[["entity", "asn", "name", "type"]],
                          pd.DataFrame([{"entity": "country:IR", "asn": None, "name": "IR", "type": "country"}])],
                         ignore_index=True)
    truth = pd.concat(truth_parts).sort_index()
    return SynthData(obs=obs, truth=truth, events=events, asns=asns_out)
