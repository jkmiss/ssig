"""Scoring a signal's states against a reference.

All functions take aligned 1-D arrays where 1 = disrupted, 0 = normal and
NaN = missing. Point metrics use only cells where BOTH are present; how often
the signal abstained is reported separately as coverage, so "silent" and
"says normal" never get mixed up.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# --- hour by hour --------------------------------------------------------------

def confusion(pred, ref) -> dict:
    """TP/FN/FP/TN over hours where both the signal and the reference have a
    value, plus how many reference positives/negatives the signal covered."""
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    has_ref = ~np.isnan(ref)
    both = has_ref & ~np.isnan(pred)
    p, r = pred[both], ref[both]
    out = {
        "tp": int(np.sum((p == 1) & (r == 1))),
        "fn": int(np.sum((p == 0) & (r == 1))),
        "fp": int(np.sum((p == 1) & (r == 0))),
        "tn": int(np.sum((p == 0) & (r == 0))),
        "n_ref_pos": int(np.sum(has_ref & (ref == 1))),
        "n_ref_neg": int(np.sum(has_ref & (ref == 0))),
    }
    out["n_pos_covered"] = out["tp"] + out["fn"]
    out["n_neg_covered"] = out["fp"] + out["tn"]
    return out


def _div(a, b):  # a / b, NaN when b is 0
    return float(a) / float(b) if b else float("nan")


def rates(c: dict) -> dict:
    """Recall, false-alarm rate, precision and agreement stats from the counts.

    kappa   Cohen's kappa between signal and reference (Cohen 1960).
    pabak   prevalence-adjusted bias-adjusted kappa = 2*p_o - 1. Shutdown hours
            are rare, so plain kappa gets dragged down just by that; I report
            both, plus the prevalence and bias indices that explain the gap
            (Byrt, Bishop & Carlin 1993).
    recall_strict counts the hours where the signal had no data, on truly
            disrupted hours, as misses.
    """
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    n = tp + fn + fp + tn
    po = _div(tp + tn, n)
    pe = _div((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), n * n) if n else float("nan")
    kappa = _div(po - pe, 1 - pe) if n and pe != 1 else float("nan")
    out = {
        "recall": _div(tp, tp + fn),
        "far": _div(fp, fp + tn),
        "specificity": _div(tn, fp + tn),
        "precision": _div(tp, tp + fp),
        "accuracy": po,
        "kappa": kappa,
        "pabak": 2 * po - 1 if n else float("nan"),
        "prevalence_index": _div(abs(tp - tn), n),
        "bias_index": _div(abs(fp - fn), n),
        "coverage_pos": _div(c["n_pos_covered"], c["n_ref_pos"]),
        "coverage_neg": _div(c["n_neg_covered"], c["n_ref_neg"]),
        "recall_strict": _div(tp, c["n_ref_pos"]),
    }
    p, r = out["precision"], out["recall"]
    out["f1"] = 2 * p * r / (p + r) if (p + r) and not np.isnan(p + r) else float("nan")
    out["youden_j"] = out["recall"] + out["specificity"] - 1
    return out


# --- runs and lags ----------------------------------------------------------

def runs(x) -> list[tuple[int, int]]:
    """Stretches of 1s as (start, end_exclusive). A NaN or a 0 ends a stretch."""
    x = np.asarray(x, dtype=float)
    on = np.nan_to_num(x, nan=0.0) == 1
    if not on.any():
        return []
    d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def merge_runs(rs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """Join runs separated by fewer than 'gap' cells (e.g. a 1-hour flicker)."""
    if not rs:
        return []
    out = [list(rs[0])]
    for s, e in rs[1:]:
        if s - out[-1][1] < gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [tuple(r) for r in out]


def lags(pred, ref, pre_h: int = 24, post_h: int = 240, k_recover: int = 3,
         min_run: int = 1, merge_gap: int = 2) -> pd.DataFrame:
    """How late each signal fires and clears, for every disrupted run in the reference.

    onset_lag_h     first hour the signal says 1 in [run_start - pre_h, run_end),
                    minus run_start. Negative = the signal fired early.
    recovery_lag_h  first hour after the signal fired where it's 0 (and has data)
                    for k_recover hours in a row, minus run_end. Negative = the
                    signal said "restored" while the reference still says
                    disrupted (e.g. Google traffic coming back through
                    whitelisted access).
    recovery_censored  True if the signal still hadn't recovered by run_end + post_h.
    """
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    T = len(pred)
    rows = []
    rr = [r for r in merge_runs(runs(ref), merge_gap) if r[1] - r[0] >= min_run]
    normal = (pred == 0)
    for i, (s, e) in enumerate(rr):
        # the search never reaches into the previous or next reference run, so a
        # curfew night doesn't get credit for the previous night's alarm
        prev_end = rr[i - 1][1] if i > 0 else 0
        next_start = rr[i + 1][0] if i + 1 < len(rr) else T
        lo = max(prev_end, s - pre_h)
        on = np.nan_to_num(pred, nan=0.0) == 1
        # detected = the signal fires somewhere INSIDE the run; firing early
        # only counts if that alarm is still on when the run starts
        hit = np.flatnonzero(on[s:e])
        row = {"run_start": s, "run_end": e, "run_len_h": e - s, "detected": bool(hit.size),
               "onset_lag_h": float("nan"), "recovery_lag_h": float("nan"), "recovery_censored": False}
        if hit.size:
            first = s + int(hit[0])
            if first == s:
                while first - 1 >= lo and on[first - 1]:
                    first -= 1
            row["onset_lag_h"] = float(first - s)
            stop = min(next_start, e + post_h)
            rec = None
            # recovery = first time it stays normal after the run started
            for h in range(max(first, s) + 1, stop - k_recover + 1):
                if normal[h:h + k_recover].all():
                    rec = h
                    break
            if rec is None:
                row["recovery_censored"] = True
                row["recovery_lag_h"] = float(max(stop - e, 0))
            else:
                row["recovery_lag_h"] = float(rec - e)
        rows.append(row)
    return pd.DataFrame(rows, columns=["run_start", "run_end", "run_len_h", "detected", "onset_lag_h",
                                       "recovery_lag_h", "recovery_censored"])


# --- range-based precision / recall (Tatbul et al., NeurIPS 2018) -----------

def _delta(i: int, length: int, bias: str) -> float:  # weight of position i in a range
    if bias == "flat":
        return 1.0
    if bias == "front":
        return float(length - i + 1)
    if bias == "back":
        return float(i)
    raise ValueError(bias)


def _omega(rng: tuple[int, int], overlap_positions: np.ndarray, bias: str) -> float:  # weighted share of a range that's covered
    s, e = rng
    length = e - s
    my = mx = 0.0
    for i in range(1, length + 1):
        d = _delta(i, length, bias)
        mx += d
        if overlap_positions[s + i - 1]:
            my += d
    return my / mx if mx else 0.0


def _range_score(targets, others, other_mask, alpha, bias):  # average score over target ranges
    if not targets:
        return float("nan")
    total = 0.0
    for rng in targets:
        s, e = rng
        n_overlapping = sum(1 for (a, b) in others if a < e and b > s)
        existence = 1.0 if n_overlapping else 0.0
        card = 1.0 if n_overlapping <= 1 else 1.0 / n_overlapping
        overlap = card * _omega(rng, other_mask, bias) if n_overlapping else 0.0
        total += alpha * existence + (1 - alpha) * overlap
    return total / len(targets)


def range_pr(pred, ref, alpha: float = 0.0, bias: str = "flat") -> dict:
    """Range-based recall and precision (Tatbul et al. 2018).

    alpha = how much credit for just catching a range at all.
    bias  = 'front' gives more credit for catching the START of each disruption,
            which is what someone watching for shutdowns cares about.
    Hours where the reference is missing are dropped first, and a missing
    prediction counts as 0.
    """
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    keep = ~np.isnan(ref)
    p = np.nan_to_num(pred[keep], nan=0.0)
    r = ref[keep]
    R, P = runs(r), runs(p)
    pm, rm = p == 1, r == 1
    return {"range_recall": _range_score(R, P, pm, alpha, bias),
            "range_precision": _range_score(P, R, rm, 0.0, bias)}


# --- ROC ----------------------------------------------------------------------

@dataclass
class Roc:
    """ROC curve points, AUC, and how many positive/negative hours went in."""
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    auc: float
    n_pos: int
    n_neg: int


def roc(score, ref) -> Roc:
    """ROC over every threshold of the continuous score (higher = more disrupted),
    plus the area under it (Fawcett 2006). AUC = chance that a random disrupted
    hour scores higher than a random normal one; 0.5 is a coin flip.
    """
    score = np.asarray(score, dtype=float)
    ref = np.asarray(ref, dtype=float)
    ok = ~np.isnan(score) & ~np.isnan(ref)
    s, y = score[ok], ref[ok]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return Roc(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([np.inf, -np.inf]), float("nan"), n_pos, n_neg)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.flatnonzero(np.diff(s)) if len(s) > 1 else np.array([], dtype=int)
    idx = np.concatenate([distinct, [len(s) - 1]])
    tps = np.cumsum(y == 1)[idx]
    fps = np.cumsum(y == 0)[idx]
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    thr = np.concatenate([[np.inf], s[idx]])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return Roc(fpr, tpr, thr, auc, n_pos, n_neg)


def operating_point(r: Roc, max_far: float) -> dict:
    """Best recall any threshold gets while keeping the false-alarm rate at or
    below max_far, and that threshold.
    """
    ok = r.fpr <= max_far
    if not ok.any():
        return {"threshold": float("nan"), "recall": float("nan"), "far": float("nan")}
    i = int(np.flatnonzero(ok)[np.argmax(r.tpr[ok])])
    return {"threshold": float(r.thresholds[i]), "recall": float(r.tpr[i]), "far": float(r.fpr[i])}


# --- uncertainty --------------------------------------------------------------

def cluster_bootstrap(counts: pd.DataFrame, B: int = 2000, seed: int = 0, level: float = 0.95,
                      min_clusters: int = 5) -> dict:
    """95% intervals for recall, false-alarm rate and precision, by resampling
    whole networks (Davison & Hinkley 1997).

    'counts' has one row per network with tp, fn, fp, tn. Hours inside one
    network move together, so resampling hours would make the intervals far
    too narrow; resampling networks is the honest unit. With this few networks
    the intervals are wide, and with fewer than 5 networks I report none.
    """
    rng = np.random.default_rng(seed)
    m = counts[["tp", "fn", "fp", "tn"]].to_numpy(dtype=float)
    k = len(m)
    if k < min_clusters:
        # too few networks to say anything about how they vary
        return {f"{n}_{b}": float("nan") for n in ("recall", "far", "precision") for b in ("lo", "hi")}
    idx = rng.integers(0, k, size=(B, k))
    tot = m[idx].sum(axis=1)  # shape (B, 4): pooled tp, fn, fp, tn per draw
    tp, fn, fp, tn = tot.T
    with np.errstate(divide="ignore", invalid="ignore"):
        stats = {"recall": tp / (tp + fn), "far": fp / (fp + tn), "precision": tp / (tp + fp)}
    a = (1 - level) / 2
    out = {}
    for name, v in stats.items():
        v = v[~np.isnan(v)]
        out[f"{name}_lo"] = float(np.quantile(v, a)) if v.size else float("nan")
        out[f"{name}_hi"] = float(np.quantile(v, 1 - a)) if v.size else float("nan")
    return out


def moving_block_bootstrap(pred, ref, stat, block: int = 168, B: int = 1000, seed: int = 0,
                           level: float = 0.95) -> tuple[float, float]:
    """Interval for any stat(pred, ref) on one series, resampling week-long
    blocks so the within-week pattern stays intact (Kunsch 1989).
    Not used in the current results.
    """
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    T = len(pred)
    if T < block:
        block = max(1, T)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    starts_max = T - block + 1
    vals = []
    for _ in range(B):
        st = rng.integers(0, starts_max, size=n_blocks)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:T]
        v = stat(pred[idx], ref[idx])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
