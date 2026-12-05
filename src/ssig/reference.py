"""Reference labels to score the signals against.

There's no ground truth for "users on this network could reach the global
Internet in this hour". So I report every result against more than one
imperfect reference, plus the latent-class model (latent.py, hmm.py) as the
estimate that needs no reference at all. Where they agree, that's the
evidence; where they don't, that's a finding to explain.

documentary  From the event table: inside the envelope = disrupted, far from
             any envelope = normal, in between = unknown. Coarse in time
             (envelopes are days wide) but independent of every signal.
             Networks an event didn't target (fixed lines during the 2022
             mobile curfews) are labelled normal inside the envelope, which
             is a documented claim I can test.
signal       One signal's own states, e.g. Cloudflare traffic, with flicker
             shorter than 'min_run' hours removed. Never used to score itself.
consensus    Majority vote of the other signals (each signal is left out of
             its own vote).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Event
from .grid import envelope_mask
from .metrics import runs


def documentary(index: pd.DatetimeIndex, entity_type: str, events: list[Event],
                control_buffer: pd.Timedelta = pd.Timedelta(days=7)) -> np.ndarray:
    """Documentary reference for one network type (see the module docstring).
    Hours more than 'control_buffer' (7 days) from any event are normal."""
    ref = np.full(len(index), np.nan)
    near_any = np.zeros(len(index), dtype=bool)
    for ev in events:
        near_any |= np.asarray((index >= ev.start - control_buffer) & (index < ev.end + control_buffer))
    ref[~near_any] = 0.0
    for ev in events:
        inside = np.asarray((index >= ev.start) & (index < ev.end))
        if not ev.applies_to(entity_type):
            # the event didn't target this network type: label it normal
            ref[inside & np.isnan(ref)] = 0.0
            continue
        if ev.technique == "curfew_mobile" or ev.daily_window_utc:
            if ev.daily_window_utc:
                ref[envelope_mask(index, ev, entity_type, use_daily_window=True)] = 1.0
            # no daily window to go on, so I can't say which hours were cut
            continue
        ref[inside] = 1.0
    return ref


def from_signal(states: np.ndarray, min_run: int = 2) -> np.ndarray:
    """One signal's states as a reference, dropping disrupted runs with fewer
    than 'min_run' observed disrupted hours.

    Missing hours inside a run don't split it: a NaN with a 1 on both sides
    is bridged when finding runs (it stays NaN in the output). Without this, an
    outage with gaps in its data would get cut into 1-hour pieces and wiped out
    as flicker.
    """
    ref = np.asarray(states, dtype=float).copy()
    obs = ~np.isnan(ref)
    if not obs.any():
        return ref
    s_ = pd.Series(ref)
    prev = s_.ffill().to_numpy()
    nxt = s_.bfill().to_numpy()
    bridged = np.where(obs, ref, np.where((prev == 1) & (nxt == 1), 1.0, 0.0))
    for s, e in runs(bridged):
        seg = ref[s:e]
        if np.nansum(seg == 1) < min_run:
            seg[seg == 1] = 0.0
    return ref


def consensus(states_wide: pd.DataFrame, exclude: str | None = None, include: list[str] | None = None,
              min_votes: int = 2) -> np.ndarray:
    """Leave-one-out majority vote. Ties, or fewer than 2 votes, give NaN.

    Pass 'include' = the shutdown signals only; context signals (OONI
    anomalies, Tor) don't get a vote.
    """
    cols = [c for c in (include or states_wide.columns) if c != exclude and c in states_wide.columns]
    if not cols:
        return np.full(len(states_wide), np.nan)
    X = states_wide[cols].to_numpy(dtype=float)
    n = (~np.isnan(X)).sum(axis=1)
    s = np.nansum(X, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = s / n
    ref = np.where(frac > 0.5, 1.0, np.where(frac < 0.5, 0.0, np.nan))
    ref[n < min_votes] = np.nan
    return ref
