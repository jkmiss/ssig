"""Two-state hidden Markov model over hours: Dawid-Skene with memory.

Dawid-Skene treats every hour on its own. Shutdowns don't work like that: an
hour next to a disrupted hour is probably disrupted too. Here the true state
follows a Markov chain (normal <-> disrupted), and each signal is a noisy
yes/no reading of it, with the same sensitivity/specificity as
latent.dawid_skene. Missing readings drop out, so an hour where every signal
is silent gets filled in from its neighbours.

Fitted by Baum-Welch (EM with forward-backward; Rabiner 1989) to the
posterior mode, one sequence per (network, event window). The transition
priors favour staying in the same state, which smooths out one-hour flicker.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class HMMResult:
    """What an HMM fit returns."""
    signals: list[str]
    se: np.ndarray
    sp: np.ndarray
    trans: np.ndarray        # trans[k, l] = P(state l now | state k last hour); state 1 = disrupted
    init: np.ndarray
    posteriors: list[np.ndarray]  # P(disrupted) per hour, one array per sequence
    loglik: list[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False

    @property
    def mean_disruption_h(self) -> float:
        """How long a disrupted spell lasts on average, from the transition matrix."""
        return 1.0 / max(self.trans[1, 0], 1e-12)


def _emission_logs(Y: np.ndarray, se: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """Log-likelihood of each hour's readings under each state; NaN readings drop out."""
    obs = ~np.isnan(Y)
    y1 = np.where(obs, Y == 1, False).astype(float)
    y0 = np.where(obs, Y == 0, False).astype(float)
    lse, l1se = np.log(np.clip(se, 1e-12, 1)), np.log(np.clip(1 - se, 1e-12, 1))
    lsp, l1sp = np.log(np.clip(sp, 1e-12, 1)), np.log(np.clip(1 - sp, 1e-12, 1))
    log_b1 = y1 @ lse + y0 @ l1se          # disrupted
    log_b0 = y1 @ l1sp + y0 @ lsp          # normal
    return np.stack([log_b0, log_b1], axis=1)


def _forward_backward(logB: np.ndarray, A: np.ndarray, init: np.ndarray):
    """Scaled forward-backward for 2 states, in plain floats (fast for 2x2)."""
    T = logB.shape[0]
    shift = logB.max(axis=1)
    B = np.exp(logB - shift[:, None])
    b0, b1 = B[:, 0].tolist(), B[:, 1].tolist()
    a00, a01, a10, a11 = float(A[0, 0]), float(A[0, 1]), float(A[1, 0]), float(A[1, 1])
    f0 = [0.0] * T
    f1 = [0.0] * T
    c = [0.0] * T
    x0, x1 = init[0] * b0[0], init[1] * b1[0]
    s = x0 + x1
    f0[0], f1[0], c[0] = x0 / s, x1 / s, s
    for t in range(1, T):
        p0, p1 = f0[t - 1], f1[t - 1]
        x0 = (p0 * a00 + p1 * a10) * b0[t]
        x1 = (p0 * a01 + p1 * a11) * b1[t]
        s = x0 + x1
        f0[t], f1[t], c[t] = x0 / s, x1 / s, s
    g0 = [0.0] * T
    g1 = [0.0] * T
    r0 = r1 = 1.0
    g0[T - 1], g1[T - 1] = f0[T - 1], f1[T - 1]
    xi = np.zeros((2, 2))
    x00 = x01 = x10 = x11 = 0.0
    for t in range(T - 2, -1, -1):
        e0, e1 = b0[t + 1] * r0, b1[t + 1] * r1
        ct = c[t + 1]
        # xi_t(k,l) = f_t(k) A(k,l) b_{t+1}(l) beta_{t+1}(l) / c_{t+1}
        x00 += f0[t] * a00 * e0 / ct
        x01 += f0[t] * a01 * e1 / ct
        x10 += f1[t] * a10 * e0 / ct
        x11 += f1[t] * a11 * e1 / ct
        n0 = (a00 * e0 + a01 * e1) / ct
        n1 = (a10 * e0 + a11 * e1) / ct
        r0, r1 = n0, n1
        g0[t], g1[t] = f0[t] * r0, f1[t] * r1
    xi[:] = [[x00, x01], [x10, x11]]
    gamma = np.column_stack([g0, g1])
    gamma /= gamma.sum(axis=1, keepdims=True)
    loglik = float(sum(math.log(v) for v in c) + shift.sum())
    return gamma, xi, loglik


def fit_hmm(sequences: list[np.ndarray], signals: list[str] | None = None, max_iter: int = 200,
            tol: float = 1e-6, se0: float = 0.8, sp0: float = 0.95,
            prior_se=(4.8, 3.2), prior_sp=(4.8, 3.2), prior_stay: float = 20.0, prior_leave: float = 2.0,
            prior_init=(9.0, 1.0)) -> HMMResult:
    """Fit on a list of (hours, signals) arrays of 1/0/NaN states."""
    J = sequences[0].shape[1]
    signals = signals or [f"s{j}" for j in range(J)]
    se = np.full(J, se0)
    sp = np.full(J, sp0)
    A = np.array([[0.99, 0.01], [0.05, 0.95]])
    init = np.array([0.9, 0.1])
    obs_all = [~np.isnan(Y) for Y in sequences]
    y1_all = [np.where(o, Y == 1, False).astype(float) for Y, o in zip(sequences, obs_all)]
    hist = []
    converged = False
    posts = []
    for it in range(1, max_iter + 1):
        n_se = np.zeros(J); d_se = np.zeros(J)
        n_sp = np.zeros(J); d_sp = np.zeros(J)
        xi_tot = np.zeros((2, 2))
        g0_tot = np.zeros(2)
        ll = 0.0
        posts = []
        for Y, o, y1 in zip(sequences, obs_all, y1_all):
            logB = _emission_logs(Y, se, sp)
            gamma, xi, l = _forward_backward(logB, A, init)
            ll += l
            posts.append(gamma[:, 1])
            xi_tot += xi
            g0_tot += gamma[0]
            g1 = gamma[:, 1][:, None]
            g0 = gamma[:, 0][:, None]
            n_se += (g1 * y1).sum(0)
            d_se += (g1 * o).sum(0)
            n_sp += (g0 * (o & (Y == 0))).sum(0)
            d_sp += (g0 * o).sum(0)
        # M-step: update se, sp and transitions, with the priors as pseudo-counts
        se = (n_se + prior_se[0] - 1) / (d_se + prior_se[0] + prior_se[1] - 2)
        sp = (n_sp + prior_sp[0] - 1) / (d_sp + prior_sp[0] + prior_sp[1] - 2)
        pri = np.array([[prior_stay, prior_leave], [prior_leave, prior_stay]]) - 1
        A = (xi_tot + pri) / (xi_tot + pri).sum(axis=1, keepdims=True)
        init = (g0_tot + np.array(prior_init) - 1)
        init = init / init.sum()
        hist.append(ll)
        if it > 1 and abs(hist[-1] - hist[-2]) < tol * max(1.0, abs(hist[-2])):
            converged = True
            break
    if np.mean(se + sp) < 1.0:  # flipped labels: swap back
        se, sp = 1 - sp, 1 - se
        A = A[::-1, ::-1].copy()
        init = init[::-1].copy()
        posts = [1 - p for p in posts]
    return HMMResult(signals=list(signals), se=se, sp=sp, trans=A, init=init, posteriors=posts,
                     loglik=hist, n_iter=it, converged=converged)
