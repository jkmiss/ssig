"""Latent-class model and HMM get back known parameters from simulated ratings."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssig import latent  # noqa: E402
from ssig.hmm import fit_hmm  # noqa: E402

SE = np.array([0.95, 0.80, 0.60, 0.90, 0.30])
SP = np.array([0.99, 0.97, 0.90, 0.85, 0.995])


def simulate_iid(n=20000, pi=0.2, miss=0.2, seed=0):
    rng = np.random.default_rng(seed)
    z = (rng.random(n) < pi).astype(int)
    p1 = np.where(z[:, None] == 1, SE[None, :], 1 - SP[None, :])
    Y = (rng.random((n, len(SE))) < p1).astype(float)
    Y[rng.random(Y.shape) < miss] = np.nan
    return Y, z


def simulate_markov(T=3000, n_seq=6, p01=0.004, p10=0.03, seed=0):
    rng = np.random.default_rng(seed)
    seqs, zs = [], []
    for _ in range(n_seq):
        z = np.zeros(T, int)
        for t in range(1, T):
            z[t] = (rng.random() < p01) if z[t - 1] == 0 else (rng.random() >= p10)
        p1 = np.where(z[:, None] == 1, SE[None, :], 1 - SP[None, :])
        Y = (rng.random((T, len(SE))) < p1).astype(float)
        Y[rng.random(Y.shape) < 0.3] = np.nan
        seqs.append(Y)
        zs.append(z)
    return seqs, zs


class TestDawidSkene(unittest.TestCase):
    def test_recovers_parameters(self):
        Y, z = simulate_iid()
        keep = (~np.isnan(Y)).sum(axis=1) > 0
        res = latent.dawid_skene(Y[keep])
        self.assertTrue(res.converged)
        np.testing.assert_allclose(res.se, SE, atol=0.03)
        np.testing.assert_allclose(res.sp, SP, atol=0.02)
        self.assertAlmostEqual(res.pi, 0.2, delta=0.02)
        acc = np.mean((res.posterior > 0.5) == z[keep])
        self.assertGreater(acc, 0.95)

    def test_group_prevalence(self):
        Y1, _ = simulate_iid(n=10000, pi=0.4, seed=1)
        Y2, _ = simulate_iid(n=10000, pi=0.02, seed=2)
        Y = np.vstack([Y1, Y2])
        g = np.r_[np.zeros(10000), np.ones(10000)]
        keep = (~np.isnan(Y)).sum(axis=1) > 0
        res = latent.dawid_skene(Y[keep], groups=g[keep])
        np.testing.assert_allclose(sorted(res.pi_groups), [0.02, 0.4], atol=0.02)

    def test_frame_and_strata(self):
        Y, _ = simulate_iid(n=4000)
        W = pd.DataFrame(Y, columns=[f"s{i}" for i in range(5)])
        strat = pd.Series(np.where(np.arange(4000) < 2000, "A", "B"))
        X = latent.expand_by_stratum(W, strat)
        self.assertEqual(X.shape[1], 10)
        self.assertTrue(X.loc[:1999, "s0@B"].isna().all())
        res, post = latent.fit_frame(X, min_raters=3)
        self.assertEqual(len(post), (W.notna().sum(axis=1) >= 3).sum())

    def test_dependence_flags_shared_failure(self):
        rng = np.random.default_rng(3)
        n = 5000
        z = (rng.random(n) < 0.3).astype(int)
        a = np.where(z == 1, rng.random(n) < 0.7, rng.random(n) < 0.05).astype(float)
        b = a.copy()  # b copies a: as dependent as it gets
        c = np.where(z == 1, rng.random(n) < 0.9, rng.random(n) < 0.05).astype(float)
        dep = latent.pairwise_dependence(np.c_[a, b, c], z.astype(float), ["a", "b", "c"])
        ab = dep[(dep["class"] == "disrupted") & (dep.a == "a") & (dep.b == "b")]["corr"].iloc[0]
        ac = dep[(dep["class"] == "disrupted") & (dep.a == "a") & (dep.b == "c")]["corr"].iloc[0]
        self.assertGreater(ab, 0.9)
        self.assertLess(abs(ac), 0.1)


class TestHMM(unittest.TestCase):
    def test_recovers_parameters_and_states(self):
        seqs, zs = simulate_markov()
        res = fit_hmm(seqs)
        np.testing.assert_allclose(res.se, SE, atol=0.05)
        np.testing.assert_allclose(res.sp, SP, atol=0.03)
        acc = np.mean(np.concatenate([(p > 0.5) == z for p, z in zip(res.posteriors, zs)]))
        self.assertGreater(acc, 0.97)
        self.assertAlmostEqual(res.trans[1, 0], 0.03, delta=0.015)

    def test_bridges_all_missing_hours(self):
        seqs, zs = simulate_markov(n_seq=3)
        seqs[0][100:110] = np.nan
        res = fit_hmm(seqs)
        self.assertFalse(np.isnan(res.posteriors[0][100:110]).any())


if __name__ == "__main__":
    unittest.main()
