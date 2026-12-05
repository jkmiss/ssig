"""Baselines, disruption scores and the three states (disrupted, normal, missing).

Two ways to get a baseline:

how       Same hour of the week. For hour t, look at t-1 week, t-2 weeks, ...,
          skip any hour near an event, keep the first 'n_weeks' good ones
          (default 4, looking back at most 26 weeks), and take their median.
          This takes out the daily and weekly cycle (nights and Fridays
          aren't outages), and stops long shutdowns from becoming their own
          baseline: without the skip, four weeks into the 86-day E5 blackout
          the blackout IS the baseline and the disruption disappears.
          Method: seasonal baselines as in outage detection (Guillot et al.
          2019). This is what the results use.

trailing  IODA-style: median of the previous 'window_h' hours, no skipping.
          Replays IODA's alert rules (24 h for BGP, 7 days for probing and
          the telescope; Bischof et al. 2023). Not used in the current
          results.

Score: down-signals  s = 1 - value/baseline   (0 = normal, 1 = gone)
       up-signals    s = value/baseline - 1
State: 1 = disrupted (s >= threshold), 0 = normal, NaN = missing.
Missing means no data, no baseline, or a baseline below the signal's
visibility floor ('min_baseline'). Missing is never counted as normal.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import SignalSpec

WEEK_H = 168


def how_baseline(values: np.ndarray, exclude: np.ndarray | None = None, n_weeks: int = 4,
                 max_weeks: int = 26, min_weeks: int = 2, period: int = WEEK_H):
    """Same-hour-of-week median baseline, skipping event hours.

    Returns (baseline, n_used). n_used is how many past weeks went into each
    hour's median; an hour with fewer than 'min_weeks' gets NaN.
    """
    values = np.asarray(values, dtype=float)
    T = len(values)
    excl = np.zeros(T, dtype=bool) if exclude is None else np.asarray(exclude, dtype=bool)
    stack = np.full((max_weeks, T), np.nan)
    for k in range(1, max_weeks + 1):
        lag = k * period
        if lag >= T:
            break
        past = values[:-lag].copy()
        past[excl[:-lag]] = np.nan
        stack[k - 1, lag:] = past
    valid = ~np.isnan(stack)
    rank = np.cumsum(valid, axis=0)
    use = valid & (rank <= n_weeks)
    picked = np.where(use, stack, np.nan)
    n_used = use.sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        base = np.nanmedian(picked, axis=0)
    base[n_used < min_weeks] = np.nan
    return base, n_used


def trailing_baseline(values: np.ndarray, window_h: int, exclude: np.ndarray | None = None,
                      min_frac: float = 0.5) -> np.ndarray:
    """Median of the previous 'window_h' hours (not counting the current one).
    Excluded hours are blanked BEFORE shifting, so they never get into a baseline.
    Not used in the current results.
    """
    s = pd.Series(np.asarray(values, dtype=float))
    if exclude is not None:
        s[np.asarray(exclude, dtype=bool)] = np.nan
    s = s.shift(1)
    return s.rolling(window_h, min_periods=max(1, int(window_h * min_frac))).median().to_numpy()


def how_baseline_local(values: np.ndarray, index_utc: pd.DatetimeIndex, exclude: np.ndarray | None, tz: str,
                       **kw):
    """Same-hour-of-week baseline on the LOCAL clock of 'tz' (Tehran here).

    The UTC series is moved onto a regular local-time grid (a local hour that
    happens twice when daylight saving ends is averaged; a skipped one is NaN),
    the weekly look-back is done there, and the result is mapped back to UTC.
    Needed because Iran dropped daylight saving on Sep 21, 2022, in the
    middle of E2.
    """
    local = index_utc.tz_convert(tz).tz_localize(None)
    v = pd.Series(np.asarray(values, dtype=float), index=local).groupby(level=0).mean()
    ex = np.zeros(len(index_utc), dtype=bool) if exclude is None else np.asarray(exclude, dtype=bool)
    e = pd.Series(ex, index=local).groupby(level=0).max()
    grid = pd.date_range(local.min(), local.max(), freq="h")
    base, n = how_baseline(v.reindex(grid).to_numpy(), e.reindex(grid, fill_value=False).to_numpy(dtype=bool), **kw)
    base_s = pd.Series(base, index=grid).reindex(local).to_numpy()
    n_s = pd.Series(n, index=grid).reindex(local).fillna(0).to_numpy().astype(int)
    return base_s, n_s


# IODA's alert windows (Bischof et al. 2023): BGP against a 24 h median,
# probing and the telescope against a 7-day median.
IODA_TRAILING_WINDOWS = {"ioda_bgp": 24, "ioda_ping": WEEK_H, "ioda_telescope": WEEK_H}


def score_and_state(values: np.ndarray, baseline: np.ndarray, spec: SignalSpec,
                    threshold: float | None = None):
    """Returns (score, state). State is 1 (disrupted), 0 (normal) or NaN (missing).
    This is where the visibility floor (min_baseline) applies.
    """
    values = np.asarray(values, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    thr = spec.threshold if threshold is None else threshold
    valid = ~np.isnan(values) & ~np.isnan(baseline) & (baseline >= spec.min_baseline) & (baseline > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = values / baseline
    score = (1.0 - ratio) if spec.direction == "down" else (ratio - 1.0)
    score = np.where(valid, score, np.nan)
    state = np.where(valid, (score >= thr).astype(float), np.nan)
    return score, state


def quiet_week_visible(state: np.ndarray, quiet: dict[str, np.ndarray],
                       windows: np.ndarray, max_rate: float = 0.05,
                       min_hours: int = 168) -> tuple[np.ndarray, dict]:
    """Visibility by a quiet-week false-alarm rule instead of a fixed floor.

    For each event window, 'quiet[event_id]' marks the event-free hours
    before that event. If the signal has at least 'min_hours' states there
    and calls at most 'max_rate' of them disrupted, I count it as able to
    see this network for the whole window. Otherwise every hour of the
    window is missing. A fixed floor (20 IPs for the telescope) hides small
    networks even when their series is steady; this rule asks the question
    that matters, whether the signal stays quiet when nothing happens.

    Returns (visible, info). 'visible' is a bool per hour (hours outside
    every window stay True so they don't change); 'info' maps event id to
    (n quiet hours with a state, share called disrupted, visible?).
    """
    state = np.asarray(state, dtype=float)
    windows = np.asarray(windows, dtype=object)
    visible = np.ones(len(state), dtype=bool)
    info = {}
    for ev_id, qmask in quiet.items():
        s = state[np.asarray(qmask, dtype=bool)]
        s = s[~np.isnan(s)]
        rate = float((s == 1).mean()) if len(s) else float("nan")
        ok = len(s) >= min_hours and rate <= max_rate
        info[ev_id] = (int(len(s)), rate, bool(ok))
        if not ok:
            visible[windows == ev_id] = False
    return visible, info
