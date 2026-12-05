"""Put every signal on one grid: one row per (entity, UTC hour, signal).

The basic "obs" table has four columns: entity, ts, signal, value.
- entity: "asn:58224" or "country:IR"
- ts: UTC timestamp (any resolution coming in; hourly after to_hourly)
- value: a number; NaN means the source gave no value for that time
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .config import Event, SignalSpec

OBS_COLUMNS = ["entity", "ts", "signal", "value"]
HOUR = pd.Timedelta(hours=1)


def validate_obs(obs: pd.DataFrame) -> pd.DataFrame:
    """Make sure the obs table has the four columns, UTC times and float values."""
    missing = [c for c in OBS_COLUMNS if c not in obs.columns]
    if missing:
        raise ValueError(f"obs table missing columns {missing}")
    out = obs[OBS_COLUMNS].copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype(float)
    return out


def to_hourly(obs: pd.DataFrame, specs: dict[str, SignalSpec]) -> pd.DataFrame:
    """Squash sub-hourly points into UTC hours, using each signal's 'agg'
    (mean for IODA, sum for OONI volume).

    An hour with only NaN inputs stays NaN (missing); it doesn't become 0.
    Signals coarser than an hour (Tor is daily) keep their own timestamps;
    fill_coarse spreads them over the hours if needed.
    """
    obs = validate_obs(obs)
    obs["ts"] = obs["ts"].dt.floor("h")
    parts = []
    for sig, g in obs.groupby("signal", sort=False):
        how = specs[sig].agg if sig in specs else "mean"
        if how == "sum":
            # a sum of only NaNs has to stay NaN, not become 0
            agg = g.groupby(["entity", "ts"])["value"].agg(lambda v: v.sum(min_count=1))
        else:
            agg = g.groupby(["entity", "ts"])["value"].agg(how)
        agg = agg.reset_index()
        agg["signal"] = sig
        parts.append(agg)
    if not parts:
        return pd.DataFrame(columns=OBS_COLUMNS)
    return pd.concat(parts, ignore_index=True)[OBS_COLUMNS]


def telescope_nulls_as_zero(obs: pd.DataFrame, signal: str = "ioda_telescope",
                            control: str = "ioda_telescope_control") -> tuple[pd.DataFrame, int]:
    """Turn telescope nulls into zeros where I can show the telescope was up.

    A null in IODA's merit-nt series means no packets came from that entity
    in the interval, or that the telescope itself was down. If the control
    series (the US) has data at the same time, the telescope was running, so
    the null is a real zero. If the control is also null, the hour stays
    missing. Returns (obs, how many values it filled).
    """
    if control not in set(obs["signal"]):
        return obs, 0
    obs = obs.copy()
    obs["ts"] = pd.to_datetime(obs["ts"], utc=True)
    up = set(obs.loc[(obs["signal"] == control) & obs["value"].notna(), "ts"])
    m = (obs["signal"] == signal) & obs["value"].isna() & obs["ts"].isin(up)
    obs.loc[m, "value"] = 0.0
    return obs, int(m.sum())


def fill_coarse(obs: pd.DataFrame, signal: str, freq: str = "1D") -> pd.DataFrame:
    """Spread a coarse signal (e.g. daily Tor users) over every hour of its period."""
    sub = obs[obs["signal"] == signal]
    rest = obs[obs["signal"] != signal]
    rows = []
    step = pd.Timedelta(freq)
    for _, r in sub.iterrows():
        hours = pd.date_range(r["ts"], r["ts"] + step, freq="h", inclusive="left")
        rows.append(pd.DataFrame({"entity": r["entity"], "ts": hours, "signal": signal, "value": r["value"]}))
    return pd.concat([rest] + rows, ignore_index=True) if rows else obs


def hourly_index(start, end) -> pd.DatetimeIndex:  # every UTC hour from start to end
    return pd.date_range(pd.Timestamp(start).floor("h"), pd.Timestamp(end).ceil("h"),
                         freq="h", inclusive="left", tz="UTC")


def regularize(obs: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Line up every (entity, signal) series on the same hourly index.

    Returns a wide table: rows = hours, columns = (entity, signal). Hours a
    source never reported become NaN, which from here on means missing, never
    normal.
    """
    wide = obs.pivot_table(index="ts", columns=["entity", "signal"], values="value", aggfunc="mean")
    return wide.reindex(index)


# --- which hours belong to which event ---------------------------------------

def _daily_window_mask(index: pd.DatetimeIndex, window: tuple[str, str], tz: str = "UTC") -> np.ndarray:
    """True for hours whose midpoint falls inside a daily [HH:MM, HH:MM) window,
    read on the wall clock of 'tz', since curfews are announced in local time.
    """
    def minutes(s):
        h, m = s.split(":")
        return int(h) * 60 + int(m)
    lo, hi = minutes(window[0]), minutes(window[1])
    mid = (index + pd.Timedelta(minutes=30)).tz_convert(tz)
    tod = mid.hour * 60 + mid.minute
    tod = np.asarray(tod)
    if lo <= hi:
        return (tod >= lo) & (tod < hi)
    return (tod >= lo) | (tod < hi)  # window wraps past midnight (e.g. 16:00-00:00)


def envelope_mask(index: pd.DatetimeIndex, event: Event, entity_type: str,
                  buffer: pd.Timedelta = pd.Timedelta(0), use_daily_window: bool = True) -> np.ndarray:
    """Hours inside an event's envelope, for a network of this type.
    All False if the event doesn't target this type.
    """
    if not event.applies_to(entity_type):
        return np.zeros(len(index), dtype=bool)
    m = np.asarray((index >= event.start - buffer) & (index < event.end + buffer))
    if use_daily_window and event.daily_window_utc and buffer == pd.Timedelta(0):
        m &= _daily_window_mask(index, event.daily_window_utc, event.daily_window_tz)
    return m


def any_envelope_mask(index: pd.DatetimeIndex, events: Iterable[Event], entity_type: str,
                      buffer: pd.Timedelta = pd.Timedelta(0)) -> np.ndarray:
    """All hours near any event that targets this network type (envelope plus
    buffer).

    This keeps event hours out of baselines. Daily curfew windows are ignored
    here on purpose: the whole envelope stays out of the baseline, not just the
    curfew hours.
    """
    m = np.zeros(len(index), dtype=bool)
    for ev in events:
        m |= envelope_mask(index, ev, entity_type, buffer=buffer, use_daily_window=False)
    return m


def assign_windows(index: pd.DatetimeIndex, events: list[Event],
                   pre: pd.Timedelta = pd.Timedelta(days=28),
                   post: pd.Timedelta = pd.Timedelta(days=7)) -> pd.Series:
    """Tag each hour with the event whose analysis window it falls in.

    Analysis window = [start - pre, end + post), by default 28 days before to
    7 days after. Where two windows overlap (E4 and E5 do), the hour goes to
    the event whose envelope is closer. Hours outside every window get None and
    aren't scored.
    """
    lab = np.full(len(index), None, dtype=object)
    best = np.full(len(index), np.inf)
    # longest envelopes first, and ties go to the later (shorter) one, so an
    # event sitting inside another one keeps its own hours
    for ev in sorted(events, key=lambda e: e.end - e.start, reverse=True):
        inwin = np.asarray((index >= ev.start - pre) & (index < ev.end + post))
        # how many hours away from the envelope; 0 inside it
        before = np.asarray((ev.start - index) / HOUR)
        after = np.asarray((index - ev.end) / HOUR) + 1.0   # the first hour after the end counts as 1 h away
        dist = np.maximum(np.maximum(before, after), 0.0)
        take = inwin & (dist <= best)
        lab[take] = ev.id
        best[take] = dist[take]
    return pd.Series(lab, index=index, name="window")
