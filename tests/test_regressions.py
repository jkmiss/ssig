"""Regression tests for bugs found in a code review, so they stay fixed."""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssig import metrics, pipeline, reference  # noqa: E402
from ssig.baseline import how_baseline_local, trailing_baseline  # noqa: E402
from ssig.changepoint import _cost_factory, pelt  # noqa: E402
from ssig.collect import ooni, ripestat  # noqa: E402
from ssig.config import Event, load_signals  # noqa: E402
from ssig.grid import assign_windows, hourly_index, to_hourly  # noqa: E402
from ssig.synth import make_synthetic  # noqa: E402

NAN = np.nan


def brute_force_cost(x, pen, min_size):
    """Exact best split by dynamic programming, no pruning, to check PELT against."""
    n = len(x)
    cost = _cost_factory(np.asarray(x, float))
    F = np.full(n + 1, np.inf)
    F[0] = -pen
    for t in range(min_size, n + 1):
        s = np.arange(0, t - min_size + 1)
        s = s[(s == 0) | (s >= min_size)]
        F[t] = np.min(F[s] + cost(s, t) + pen)
    return F[n]


def segmentation_cost(x, cps, pen):
    cost = _cost_factory(np.asarray(x, float))
    b = [0] + list(cps) + [len(x)]
    return sum(float(cost(np.array([a]), e)[0]) + pen for a, e in zip(b[:-1], b[1:])) - pen


class TestReviewFixes(unittest.TestCase):
    def test_from_signal_keeps_gappy_outage(self):
        x = np.array([0, 0, 1, NAN, 1, NAN, 1, 1, NAN, 1, 0, 0], float)
        out = reference.from_signal(x, min_run=2)
        self.assertEqual(list(np.nan_to_num(out, nan=-1)), [0, 0, 1, -1, 1, -1, 1, 1, -1, 1, 0, 0])
        # a truly isolated one-hour blip still gets removed
        y = np.array([0, 0, 1, 0, 0], float)
        self.assertEqual(list(reference.from_signal(y, min_run=2)), [0, 0, 0, 0, 0])

    def test_lags_ignore_false_alarm_before_onset(self):
        ref = np.zeros(200); ref[100:150] = 1
        pred = np.zeros(200); pred[80] = 1
        lg = metrics.lags(pred, ref)
        self.assertFalse(lg.loc[0, "detected"])
        # an alarm that's still on when the run starts does count as early
        pred2 = np.zeros(200); pred2[95:150] = 1
        self.assertEqual(metrics.lags(pred2, ref).loc[0, "onset_lag_h"], -5.0)

    def test_bootstrap_needs_enough_clusters(self):
        ci = metrics.cluster_bootstrap(pd.DataFrame([{"tp": 40, "fn": 60, "fp": 5, "tn": 900}]))
        self.assertTrue(np.isnan(ci["recall_lo"]))

    def test_trailing_mask_before_shift(self):
        v = np.r_[np.full(10, 10.0), np.zeros(3), np.full(5, 10.0)]
        ex = np.zeros(len(v), bool); ex[10:13] = True
        b = trailing_baseline(v, 3, exclude=ex, min_frac=0.3)
        self.assertEqual(b[11], 10.0)          # hours 8 and 9 clean; event hour 10 blanked
        self.assertTrue(np.isnan(b[13]))       # window 10-12 is all event: no baseline, not 0

    def test_pelt_matches_exact_optimum(self):
        rng = np.random.default_rng(0)
        worse = 0
        for trial in range(400):
            n = int(rng.integers(8, 30))
            x = rng.normal(0, 1, n) + (rng.random(n) < 0.3) * 3
            ms = int(rng.integers(1, 5))
            pen = float(rng.uniform(0.5, 6))
            cps = pelt(x, penalty=pen, min_size=ms)
            if segmentation_cost(x, cps, pen) > brute_force_cost(x, pen, ms) + 1e-9:
                worse += 1
        self.assertEqual(worse, 0)

    def test_window_end_hour(self):
        a = Event("A", "a", pd.Timestamp("2026-03-01", tz="UTC"), pd.Timestamp("2026-03-20", tz="UTC"), "national", "x")
        b = Event("B", "b", pd.Timestamp("2026-03-10", tz="UTC"), pd.Timestamp("2026-03-12", tz="UTC"), "national", "y")
        idx = hourly_index("2026-02-20", "2026-03-25")
        w = assign_windows(idx, [a, b])
        self.assertEqual(w[pd.Timestamp("2026-03-12 00:00", tz="UTC")], "A")
        self.assertEqual(w[pd.Timestamp("2026-03-11 23:00", tz="UTC")], "B")

    def test_local_baseline_across_iran_dst_end(self):
        # a daily peak at 20:00 Tehran time; Iran dropped DST on 2022-09-21 (+04:30 -> +03:30)
        idx = pd.date_range("2022-07-01", "2022-10-15", freq="h", tz="UTC")
        local_h = idx.tz_convert("Asia/Tehran").hour
        v = np.where(local_h == 20, 100.0, 10.0)
        base, _ = how_baseline_local(v, idx, None, "Asia/Tehran")
        after = idx >= pd.Timestamp("2022-09-25", tz="UTC")
        np.testing.assert_allclose(base[after], v[after])

    def test_consensus_ignores_context_signals(self):
        d = make_synthetic(seed=2)
        extra = d.obs[d.obs.signal == "cf_traffic"].assign(signal="ooni_anomaly", value=0.1)
        specs = load_signals()
        obs = to_hourly(pd.concat([d.obs, extra]), specs)
        cells = pipeline.build_cells(obs, specs, d.events, d.asns)
        base = pipeline.build_cells(to_hourly(d.obs, specs), specs, d.events, d.asns)
        _, s1 = pipeline.score(cells, d.events, "consensus", specs=specs, boot=0)
        _, s0 = pipeline.score(base, d.events, "consensus", specs=specs, boot=0)
        k = ["window", "entity_type", "signal"]
        m = s1.merge(s0, on=k, suffixes=("_ctx", "_base"))
        self.assertTrue((m["n_ref_pos_ctx"] == m["n_ref_pos_base"]).all())

    def test_ooni_error_reply_raises(self):
        w = [(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-08"), {"error": "invalid time_grain"})]
        with self.assertRaises(RuntimeError):
            ooni.parse(w, asns=[58224])

    def test_ripestat_nested_and_empty(self):
        p = {"data": {"by_origin": [{"origin": "1", "prefixes": [
            {"prefix": "10.0.0.0/16", "timelines": [{"starttime": "2026-01-01T00:00:00", "endtime": "2026-01-01T03:00:00"}]},
            {"prefix": "10.0.5.0/24", "timelines": [{"starttime": "2026-01-01T00:00:00", "endtime": "2026-01-01T03:00:00"}]},
        ]}]}}
        df = ripestat.parse(p, 1, "2026-01-01", "2026-01-01 05:00")
        self.assertEqual(df["value"].iloc[0], 256.0)
        e = ripestat.parse({"data": {"by_origin": []}}, 1, "2026-01-01", "2026-01-01 05:00")
        self.assertTrue(e["value"].isna().all())


if __name__ == "__main__":
    unittest.main()
