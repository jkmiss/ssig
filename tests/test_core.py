"""Unit tests for baselines, metrics, references and change points.

Run:  python -m unittest discover -s tests -v      (or: pytest)
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssig import metrics, reference  # noqa: E402
from ssig.baseline import how_baseline, score_and_state, trailing_baseline  # noqa: E402
from ssig.changepoint import pelt  # noqa: E402
from ssig.config import Event, SignalSpec, load_asns, load_events, load_signals  # noqa: E402
from ssig.grid import assign_windows, envelope_mask, hourly_index, to_hourly  # noqa: E402

NAN = np.nan


class TestConfig(unittest.TestCase):
    def test_real_config_loads(self):
        ev = load_events()
        self.assertEqual([e.id for e in ev], ["E1", "E2", "E3", "E4", "E5"])
        self.assertTrue(all(e.end > e.start for e in ev))
        e2 = ev[1]
        self.assertTrue(e2.applies_to("mobile"))
        self.assertFalse(e2.applies_to("fixed"))
        self.assertTrue(e2.applies_to("country"))
        asns = load_asns()
        self.assertIn("asn:58224", set(asns.entity))
        self.assertIn("country:IR", set(asns.entity))
        specs = load_signals()
        self.assertEqual(specs["ioda_telescope"].min_baseline, 20)

    def test_robustness_envelope(self):
        main = {e.id: e for e in load_events()}
        wide = {e.id: e for e in load_events(envelope="robustness")}
        self.assertEqual(main["E3"].start, pd.Timestamp("2025-06-18T13:00Z"))
        self.assertEqual(main["E3"].end, pd.Timestamp("2025-06-25T11:00Z"))
        self.assertEqual(wide["E3"].start, pd.Timestamp("2025-06-13T00:00Z"))
        self.assertEqual(wide["E3"].end, pd.Timestamp("2025-06-26T00:00Z"))
        # events without a robustness envelope keep their dates
        self.assertEqual(main["E4"].start, wide["E4"].start)
        with self.assertRaises(ValueError):
            load_events(envelope="other")


class TestBaseline(unittest.TestCase):
    def test_how_baseline_recovers_weekly_pattern(self):
        T = 168 * 8
        t = np.arange(T)
        v = 100 + 30 * np.sin(2 * np.pi * t / 24) + 10 * (t % 168 >= 144)
        base, n = how_baseline(v)
        self.assertTrue(np.isnan(base[: 168 * 2]).all())          # fewer than 2 past weeks: no baseline
        np.testing.assert_allclose(base[168 * 5:], v[168 * 5:])   # perfectly periodic

    def test_event_hours_are_skipped(self):
        T = 168 * 6
        v = np.full(T, 100.0)
        excl = np.zeros(T, bool)
        v[168 * 4: 168 * 5] = 0.0      # a week-long blackout
        excl[168 * 4: 168 * 5] = True
        base, n = how_baseline(v, excl, n_weeks=2)
        # the week after the blackout still has to have a baseline of 100
        self.assertTrue(np.allclose(base[168 * 5:], 100.0))

    def test_trailing(self):
        v = np.r_[np.full(48, 10.0), np.full(5, 0.0)]
        b = trailing_baseline(v, 24)
        self.assertEqual(b[48], 10.0)

    def test_score_state_and_floor(self):
        spec = SignalSpec("x", "s", "down", threshold=0.5, min_baseline=20)
        sc, st = score_and_state(np.array([100, 40, 10, 5, NAN]), np.array([100, 100, 100, 10, 100]), spec)
        np.testing.assert_allclose(sc[:3], [0.0, 0.6, 0.9])
        self.assertEqual(list(st[:3]), [0.0, 1.0, 1.0])
        self.assertTrue(np.isnan(st[3]))   # baseline below the visibility floor: missing
        self.assertTrue(np.isnan(st[4]))   # no data: missing
        up = SignalSpec("y", "s", "up", threshold=1.0, min_baseline=0.01)
        _, st2 = score_and_state(np.array([0.1, 0.25]), np.array([0.1, 0.1]), up)
        self.assertEqual(list(st2), [0.0, 1.0])


class TestGrid(unittest.TestCase):
    def test_to_hourly_sum_keeps_missing(self):
        ts = pd.date_range("2026-01-01", periods=12, freq="10min", tz="UTC")
        obs = pd.DataFrame({"entity": "asn:1", "ts": ts, "signal": "ooni_volume",
                            "value": [1, 2, NAN, 3, 4, 5] + [NAN] * 6})
        specs = {"ooni_volume": SignalSpec("ooni_volume", "ooni", "down", 0.8, 3, agg="sum")}
        h = to_hourly(obs, specs).set_index("ts")["value"]
        self.assertEqual(h.iloc[0], 15.0)
        self.assertTrue(np.isnan(h.iloc[1]))

    def test_daily_window_and_windows(self):
        ev = Event("C", "c", pd.Timestamp("2022-09-20", tz="UTC"), pd.Timestamp("2022-09-22", tz="UTC"),
                   "mobile", "curfew_mobile", daily_window_utc=("12:30", "20:30"))
        idx = hourly_index("2022-09-19", "2022-09-23")
        m = envelope_mask(idx, ev, "mobile")
        on = idx[m]
        self.assertEqual(len(on), 16)
        self.assertEqual(on[0].hour, 12)  # hour 12:00-13:00 has its midpoint at 12:30, inside [12:30, 20:30)
        self.assertFalse(envelope_mask(idx, ev, "fixed").any())
        w = assign_windows(idx, [ev], pre=pd.Timedelta(days=1), post=pd.Timedelta(days=1))
        self.assertEqual(w.notna().sum(), 4 * 24)


class TestMetrics(unittest.TestCase):
    def test_confusion_and_rates(self):
        pred = np.array([1, 1, 0, 0, NAN, 1, 0, 0])
        ref = np.array([1, 1, 1, 0, 1, 0, 0, NAN])
        c = metrics.confusion(pred, ref)
        self.assertEqual((c["tp"], c["fn"], c["fp"], c["tn"]), (2, 1, 1, 2))
        self.assertEqual(c["n_ref_pos"], 4)
        r = metrics.rates(c)
        self.assertAlmostEqual(r["recall"], 2 / 3)
        self.assertAlmostEqual(r["far"], 1 / 3)
        self.assertAlmostEqual(r["coverage_pos"], 3 / 4)
        self.assertAlmostEqual(r["recall_strict"], 2 / 4)
        self.assertAlmostEqual(r["pabak"], 2 * (4 / 6) - 1)

    def test_kappa_perfect(self):
        r = metrics.rates(metrics.confusion([1, 0, 1, 0], [1, 0, 1, 0]))
        self.assertAlmostEqual(r["kappa"], 1.0)

    def test_runs_and_lags(self):
        ref = np.zeros(100); ref[20:40] = 1
        pred = np.zeros(100); pred[23:50] = 1
        self.assertEqual(metrics.runs(ref), [(20, 40)])
        lg = metrics.lags(pred, ref)
        self.assertEqual(lg.loc[0, "onset_lag_h"], 3.0)
        self.assertEqual(lg.loc[0, "recovery_lag_h"], 10.0)
        # coming back early gives a negative recovery lag
        pred2 = np.zeros(100); pred2[20:30] = 1
        self.assertEqual(metrics.lags(pred2, ref).loc[0, "recovery_lag_h"], -10.0)

    def test_lags_do_not_borrow_previous_night(self):
        ref = np.zeros(72); ref[10:18] = 1; ref[34:42] = 1
        pred = np.zeros(72); pred[10:18] = 1           # only the first night was caught
        lg = metrics.lags(pred, ref, pre_h=24)
        self.assertFalse(lg.loc[1, "detected"])

    def test_range_pr(self):
        ref = np.zeros(20); ref[5:10] = 1
        pred = np.zeros(20); pred[5:10] = 1
        r = metrics.range_pr(pred, ref)
        self.assertAlmostEqual(r["range_recall"], 1.0)
        self.assertAlmostEqual(r["range_precision"], 1.0)
        pred2 = np.zeros(20); pred2[8:10] = 1
        r2 = metrics.range_pr(pred2, ref, bias="flat")
        self.assertAlmostEqual(r2["range_recall"], 2 / 5)
        r3 = metrics.range_pr(pred2, ref, bias="front")  # missing the start costs more
        self.assertLess(r3["range_recall"], r2["range_recall"])
        r4 = metrics.range_pr(pred2, ref, alpha=1.0)     # only credit for catching it at all
        self.assertAlmostEqual(r4["range_recall"], 1.0)

    def test_roc(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 2000).astype(float)
        self.assertAlmostEqual(metrics.roc(y, y).auc, 1.0)
        self.assertAlmostEqual(metrics.roc(rng.random(2000), y).auc, 0.5, delta=0.05)
        op = metrics.operating_point(metrics.roc(y, y), 0.01)
        self.assertEqual(op["recall"], 1.0)

    def test_cluster_bootstrap(self):
        df = pd.DataFrame({"tp": [10, 8, 9], "fn": [0, 2, 1], "fp": [1, 0, 0], "tn": [90, 95, 99]})
        ci = metrics.cluster_bootstrap(df, B=500, min_clusters=1)
        self.assertLessEqual(ci["recall_lo"], 0.9)
        self.assertGreaterEqual(ci["recall_hi"], 0.9)

    def test_block_bootstrap(self):
        ref = np.r_[np.zeros(500), np.ones(100), np.zeros(400)]
        lo, hi = metrics.moving_block_bootstrap(ref, ref, lambda p, r: float(np.mean(p == r)), B=50)
        self.assertEqual((lo, hi), (1.0, 1.0))


class TestReference(unittest.TestCase):
    def test_documentary(self):
        evs = [Event("N", "n", pd.Timestamp("2026-01-10", tz="UTC"), pd.Timestamp("2026-01-12", tz="UTC"),
                     "national", "null_route"),
               Event("M", "m", pd.Timestamp("2026-03-01", tz="UTC"), pd.Timestamp("2026-03-05", tz="UTC"),
                     "mobile", "curfew_mobile")]
        idx = hourly_index("2025-12-01", "2026-04-01")
        r = reference.documentary(idx, "fixed", evs)
        s = pd.Series(r, index=idx)
        self.assertEqual(s["2026-01-11 00:00"], 1.0)
        self.assertTrue(np.isnan(s["2026-01-08 00:00"]))       # inside the 7-day buffer: unknown
        self.assertEqual(s["2025-12-15 00:00"], 0.0)
        self.assertEqual(s["2026-03-02 00:00"], 0.0)            # fixed lines documented as up: normal
        rm = pd.Series(reference.documentary(idx, "mobile", evs), index=idx)
        self.assertTrue(np.isnan(rm["2026-03-02 00:00"]))       # no daily window: curfew hours unknown

    def test_consensus_and_from_signal(self):
        W = pd.DataFrame({"a": [1, 1, 0, NAN], "b": [1, 0, 0, 1], "c": [1, 1, NAN, NAN]})
        np.testing.assert_array_equal(reference.consensus(W, exclude="c"), [1, NAN, 0, NAN])
        self.assertEqual(list(reference.from_signal(np.array([0, 1, 0, 1, 1, 0]), min_run=2)), [0, 0, 0, 1, 1, 0])


class TestChangepoint(unittest.TestCase):
    def test_step(self):
        rng = np.random.default_rng(1)
        y = np.r_[rng.normal(10, 1, 200), rng.normal(2, 1, 100), rng.normal(10, 1, 200)]
        y[50] = np.nan
        cps = pelt(y)
        self.assertEqual(len(cps), 2)
        self.assertLessEqual(abs(cps[0] - 200), 2)
        self.assertLessEqual(abs(cps[1] - 300), 2)


if __name__ == "__main__":
    unittest.main()
