"""Estimating each signal's error rates with no ground truth (latent-class model).

The model (binary Dawid-Skene / Hui-Walter latent class model):

    z_i ~ Bernoulli(pi)                       true state of cell i (1 = disrupted)
    y_ij | z_i ~ Bernoulli(se_j)       if z_i = 1   (sensitivity of signal j)
    y_ij | z_i ~ Bernoulli(1 - sp_j)   if z_i = 0   (specificity of signal j)

In words: some share pi of hours are disrupted; a disrupted hour makes signal
j say "disrupted" with probability se_j; a normal hour makes it say "normal"
with probability sp_j; and given the true state, signals make their mistakes
independently. With 3+ signals per hour, the pattern of agreements and
disagreements is enough to estimate se and sp without ever seeing the truth.
Method: Dawid & Skene (1979); Hui & Walter (1980).

Missing readings just drop out (Pullin et al. 2023), which assumes a signal
isn't missing BECAUSE of the shutdown. That's fine for "IODA has no telescope
data before 2022" and wrong when OONI goes quiet because people can't
upload. That's why OONI volume is its own signal. Known weak point.

Fitted by EM to the posterior mode (MAP), with the default priors from the
'rater' R package: pi ~ Beta(3, 3); se_j, sp_j ~ Beta(4.8, 3.2), i.e. a weak
belief that each signal beats a coin. The priors keep estimates off 0 and 1,
which plain EM tends to hit, and fix which class is "disrupted".

Known problem: losing BGP routes also kills probing replies and telescope
traffic, so those signals aren't independent during route withdrawals.
pairwise_dependence measures how bad it is. I stratify by technique (separate
parameters for 2019 vs 2022+) and treat the results as estimates, not truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class DSResult:
    """What a Dawid-Skene fit returns."""
    signals: list[str]
    se: np.ndarray            # sensitivity per signal: P(says disrupted | disrupted)
    sp: np.ndarray            # specificity per signal: P(says normal | normal)
    pi: float                 # share of disrupted cells
    posterior: np.ndarray     # P(disrupted | data) per item
    loglik: list[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    n_obs_per_signal: np.ndarray | None = None
    pi_groups: pd.Series | None = None  # share of disrupted cells per group

    def table(self) -> pd.DataFrame:  # one row per signal: se, sp, Youden's J, n
        return pd.DataFrame({"signal": self.signals, "sensitivity": self.se, "specificity": self.sp,
                             "youden_j": self.se + self.sp - 1, "n_obs": self.n_obs_per_signal})


def _log(x):  # log that never hits -inf
    return np.log(np.clip(x, 1e-12, 1.0))


def dawid_skene(Y: np.ndarray, signals: list[str] | None = None, max_iter: int = 500, tol: float = 1e-7,
                prior_pi=(3.0, 3.0), prior_se=(4.8, 3.2), prior_sp=(4.8, 3.2),
                init: np.ndarray | None = None, groups: np.ndarray | None = None) -> DSResult:
    """Binary Dawid-Skene with missing data, fitted by MAP-EM.

    Y: (n_items, n_signals) of 1, 0 or NaN. Drop items with no ratings before
    calling (they carry no information).

    groups: optional label per item; each group gets its own prevalence pi_g.
    Use it. With one shared prevalence, a rare targeted event (mobile curfews:
    ~2% of hours) sits next to long national blackouts (~30% of hours), and EM
    can land in a broken solution where every signal looks insensitive. The
    synthetic test shows this happening.
    """
    Y = np.asarray(Y, dtype=float)
    n, J = Y.shape
    signals = signals or [f"s{j}" for j in range(J)]
    obs = ~np.isnan(Y)
    y1 = np.where(obs, Y == 1, False).astype(float)
    y0 = np.where(obs, Y == 0, False).astype(float)
    if (obs.sum(axis=1) == 0).any():
        raise ValueError("drop items with no observed ratings before fitting")

    # start from the majority vote of the signals that have data
    if init is None:
        T = y1.sum(axis=1) / obs.sum(axis=1)
        T = np.clip(T, 0.05, 0.95)
    else:
        T = np.asarray(init, dtype=float)

    if groups is None:
        groups = np.zeros(n, dtype=int)
    codes, group_labels = pd.factorize(np.asarray(groups))
    groups = np.asarray(codes)
    G = int(groups.max()) + 1
    n_g = np.bincount(groups, minlength=G).astype(float)
    a_pi, b_pi = prior_pi
    a_se, b_se = prior_se
    a_sp, b_sp = prior_sp
    ll_hist = []
    converged = False
    for it in range(1, max_iter + 1):
        # M-step (MAP): update pi, se, sp from the current guesses
        pi_g = (np.bincount(groups, weights=T, minlength=G) + a_pi - 1) / (n_g + a_pi + b_pi - 2)
        pi = pi_g[groups]
        se = ((T[:, None] * y1).sum(0) + a_se - 1) / ((T[:, None] * obs).sum(0) + a_se + b_se - 2)
        sp = (((1 - T)[:, None] * y0).sum(0) + a_sp - 1) / (((1 - T)[:, None] * obs).sum(0) + a_sp + b_sp - 2)
        # E-step: update each item's P(disrupted) from pi, se, sp
        l1 = _log(pi) + y1 @ _log(se) + y0 @ _log(1 - se)
        l0 = _log(1 - pi) + y1 @ _log(1 - sp) + y0 @ _log(sp)
        m = np.maximum(l1, l0)
        lse = m + np.log(np.exp(l1 - m) + np.exp(l0 - m))
        T = np.exp(l1 - lse)
        # log posterior (up to a constant), to check convergence
        lp = lse.sum() + ((a_pi - 1) * _log(pi_g) + (b_pi - 1) * _log(1 - pi_g)).sum() \
            + ((a_se - 1) * _log(se) + (b_se - 1) * _log(1 - se)).sum() \
            + ((a_sp - 1) * _log(sp) + (b_sp - 1) * _log(1 - sp)).sum()
        ll_hist.append(float(lp))
        if it > 1 and abs(ll_hist[-1] - ll_hist[-2]) < tol * max(1.0, abs(ll_hist[-2])):
            converged = True
            break

    # if EM landed on the flipped solution (class 1 = "normal"), flip it back
    if np.mean(se + sp) < 1.0:
        se, sp = 1 - sp, 1 - se
        pi_g = 1 - pi_g
        T = 1 - T
    return DSResult(signals=list(signals), se=se, sp=sp, pi=float(np.average(pi_g, weights=n_g)), posterior=T,
                    loglik=ll_hist, n_iter=it, converged=converged, n_obs_per_signal=obs.sum(0),
                    pi_groups=pd.Series(pi_g, index=pd.Index(group_labels, name="group"), name="prevalence"))


def prepare(states_wide: pd.DataFrame, min_raters: int = 3) -> tuple[pd.DataFrame, pd.Series]:
    """Keep only items rated by at least 'min_raters' signals.

    With two classes and independent signals, the model needs 3+ ratings per
    item to be identifiable. Returns (kept rows, ratings per row).
    """
    n_r = states_wide.notna().sum(axis=1)
    keep = states_wide[n_r >= min_raters]
    return keep, n_r


def expand_by_stratum(states_wide: pd.DataFrame, stratum: pd.Series) -> pd.DataFrame:
    """Give each signal separate parameters per stratum.

    E.g. stratum = technique ('bgp_partial' vs 'null_route'): column 'ioda_bgp'
    becomes 'ioda_bgp@bgp_partial' and 'ioda_bgp@null_route', each NaN outside
    its stratum. This lets the model learn that BGP works in 2019 and not in
    2026, instead of averaging the two.
    """
    stratum = stratum.reindex(states_wide.index)
    parts = []
    for lev in pd.unique(stratum.dropna()):
        mask = np.broadcast_to((stratum == lev).to_numpy()[:, None], states_wide.shape)
        sub = states_wide.where(mask)
        sub.columns = [f"{c}@{lev}" for c in states_wide.columns]
        parts.append(sub)
    return pd.concat(parts, axis=1)


def fit_frame(states_wide: pd.DataFrame, min_raters: int = 3, groups: pd.Series | None = None,
              **kw) -> tuple[DSResult, pd.Series]:
    """Fit on a wide table (rows = items, columns = signals). Returns the result
    and a P(disrupted) Series lined up with the kept rows. 'groups' gives each
    group its own prevalence.
    """
    kept, _ = prepare(states_wide, min_raters=min_raters)
    # drop signals with no data among the kept items
    kept = kept.loc[:, kept.notna().any(axis=0)]
    g = None if groups is None else groups.reindex(kept.index).astype(str).to_numpy()
    res = dawid_skene(kept.to_numpy(dtype=float), list(kept.columns), groups=g, **kw)
    return res, pd.Series(res.posterior, index=kept.index, name="p_disrupted")


def bootstrap(states_wide: pd.DataFrame, clusters: pd.Series, B: int = 100, seed: int = 0,
              min_raters: int = 3, level: float = 0.95, groups: pd.Series | None = None, **kw) -> pd.DataFrame:
    """Cluster-bootstrap intervals for each signal's sensitivity and specificity.

    Resamples whole networks with replacement and refits each time. The model's
    own posterior treats hours as independent, which they aren't, so this is the
    interval to report.
    """
    rng = np.random.default_rng(seed)
    clusters = clusters.reindex(states_wide.index)
    labels = pd.unique(clusters.dropna())
    members = {c: np.flatnonzero((clusters == c).to_numpy()) for c in labels}
    garr = None if groups is None else groups.reindex(states_wide.index).to_numpy()
    draws = []
    for _ in range(B):
        pick = rng.choice(labels, size=len(labels), replace=True)
        idx = np.concatenate([members[c] for c in pick])
        sub = states_wide.iloc[idx].reset_index(drop=True)
        g = None if garr is None else pd.Series(garr[idx])
        try:
            res, _ = fit_frame(sub, min_raters=min_raters, groups=g, **kw)
        except ValueError:
            continue
        draws.append(res.table().set_index("signal")[["sensitivity", "specificity"]])
    if not draws:
        return pd.DataFrame()
    allv = pd.concat(draws, keys=range(len(draws)), names=["b", "signal"]).reset_index()
    a = (1 - level) / 2
    q = allv.groupby("signal")[["sensitivity", "specificity"]].quantile([a, 1 - a]).unstack()
    q.columns = [f"{m}_{'lo' if p == a else 'hi'}" for m, p in q.columns]
    q["n_boot"] = allv.groupby("signal").size()
    return q.reset_index()


def pairwise_dependence(Y: np.ndarray, posterior: np.ndarray, signals: list[str],
                        min_var: float = 0.01) -> pd.DataFrame:
    """How much pairs of signals fail together, within each latent class.

    If signals were independent given the true state, this would be 0. Values
    far from 0 flag pairs that share a way of failing, e.g. BGP and probing
    during route withdrawals. Reported as a correlation per class, weighted by
    the posterior. This is the check on the model's main assumption.
    """
    Y = np.asarray(Y, dtype=float)
    rows = []
    for cls, w_all in (("disrupted", posterior), ("normal", 1 - posterior)):
        for j in range(len(signals)):
            for k in range(j + 1, len(signals)):
                ok = ~np.isnan(Y[:, j]) & ~np.isnan(Y[:, k])
                w = w_all[ok]
                if w.sum() < 10:
                    continue
                a, b = Y[ok, j], Y[ok, k]
                ma, mb = np.average(a, weights=w), np.average(b, weights=w)
                cov = np.average((a - ma) * (b - mb), weights=w)
                va, vb = ma * (1 - ma), mb * (1 - mb)
                # correlation means nothing when a signal is (almost) constant
                # within the class, so only report it when both vary a bit
                corr = cov / np.sqrt(va * vb) if va > min_var and vb > min_var else float("nan")
                rows.append({"class": cls, "a": signals[j], "b": signals[k], "p_a": ma, "p_b": mb,
                             "cov": cov, "corr": corr, "weight": float(w.sum())})
    return pd.DataFrame(rows)
