"""Change-point detection (PELT; Killick, Fearnhead & Eckley 2012) for shifts in level.

A way to find when a signal changed level without picking a threshold. Meant
for comparing onset/recovery times across signals and as a sanity check on
the threshold-based states. No extra dependency (the 'ruptures' package does
the same and more). Not used in the current results; it's one option for
dating recoveries.
"""
from __future__ import annotations

import numpy as np


def _cost_factory(y: np.ndarray):  # fast squared-error cost of any segment, from cumulative sums
    s1 = np.concatenate([[0.0], np.cumsum(y)])
    s2 = np.concatenate([[0.0], np.cumsum(y * y)])

    def cost(a: np.ndarray, b: int) -> np.ndarray:
        n = b - a
        seg1 = s1[b] - s1[a]
        seg2 = s2[b] - s2[a]
        return seg2 - seg1 * seg1 / n
    return cost


def robust_sigma(y: np.ndarray) -> float:  # noise level that ignores the big jumps
    d = np.diff(y)
    mad = np.median(np.abs(d - np.median(d)))
    return float(1.4826 * mad / np.sqrt(2)) or float(np.std(y)) or 1.0


def pelt(y, penalty: float | None = None, min_size: int = 2) -> list[int]:
    """Indices (into the original array) where a new segment starts.

    NaNs are skipped. The default penalty is BIC-like, 2 * sigma^2 * log(n), with
    sigma from the median absolute deviation of first differences, so the very
    level shifts I'm looking for don't inflate it.
    """
    y = np.asarray(y, dtype=float)
    pos = np.flatnonzero(~np.isnan(y))
    x = y[pos]
    n = len(x)
    if n < 2 * min_size:
        return []
    if penalty is None:
        penalty = 2.0 * robust_sigma(x) ** 2 * np.log(n)
    cost = _cost_factory(x)
    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, dtype=int)
    R = np.array([0])
    pending: dict[int, np.ndarray] = {}
    for t in range(min_size, n + 1):
        # A candidate that fails the pruning test at time t can only be dropped
        # for end points T >= t + min_size. Before that, t itself can't be the
        # last change point (the segment (t, T] would be too short), so the
        # pruning argument doesn't apply yet.
        if t in pending:
            R = R[~np.isin(R, pending.pop(t))]
        old_enough = (t - R) >= min_size
        ok = R[old_enough]
        vals = F[ok] + cost(ok, t) + penalty
        i = int(np.argmin(vals))
        F[t] = vals[i]
        last[t] = ok[i]
        bad = ok[(F[ok] + cost(ok, t)) > F[t]]  # PELT pruning (K = 0 for this cost): drop candidates that can't win later
        if bad.size:
            due = t + min_size
            pending[due] = np.union1d(pending.get(due, np.array([], dtype=int)), bad)
        R = np.append(R, t)
    cps = []
    t = n
    while t > 0:
        s = last[t]
        if s > 0:
            cps.append(s)
        t = s
    return sorted(int(pos[c]) for c in cps)
