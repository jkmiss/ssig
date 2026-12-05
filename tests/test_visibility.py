"""The quiet-week visibility rule (an option next to the fixed floor)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssig import pipeline  # noqa: E402
from ssig.baseline import quiet_week_visible  # noqa: E402
from ssig.config import Event, SignalSpec  # noqa: E402


class TestQuietWeekRule(unittest.TestCase):
    def test_quiet_signal_kept_noisy_signal_dropped(self):
        n = 400
        windows = np.array(["E1"] * n, dtype=object)
        quiet = {"E1": np.r_[np.ones(200, bool), np.zeros(200, bool)]}
        calm = np.zeros(n)
        calm[:5] = 1.0                      # 2.5% false alarms: visible
        noisy = np.zeros(n)
        noisy[:20] = 1.0                    # 10%: not visible
        vis, info = quiet_week_visible(calm, quiet, windows)
        self.assertTrue(vis.all())
        self.assertEqual(info["E1"][0], 200)
        self.assertAlmostEqual(info["E1"][1], 0.025)
        vis, info = quiet_week_visible(noisy, quiet, windows)
        self.assertFalse(vis.any())

    def test_too_few_quiet_hours_is_not_visible(self):
        state = np.r_[np.full(100, np.nan), np.zeros(100)]
        windows = np.array(["E1"] * 100 + ["E2"] * 100, dtype=object)
        quiet = {"E1": np.r_[np.ones(100, bool), np.zeros(100, bool)],
                 "E2": np.r_[np.zeros(100, bool), np.ones(100, bool)]}
        vis, info = quiet_week_visible(state, quiet, windows, min_hours=50)
        self.assertFalse(vis[:100].any())   # no states at all in E1's quiet hours
        self.assertTrue(vis[100:].all())    # E2 decided on its own
        self.assertEqual(info["E1"][0], 0)

    def test_build_cells_quiet_shows_small_network(self):
        # one network with a steady telescope of 8 IPs: under the 20-IP
        # floor it is invisible; under the quiet-week rule it is visible and
        # catches the outage
        idx = pd.date_range("2026-01-01", periods=24 * 7 * 10, freq="h", tz="UTC")
        ev = Event("E1", "test", idx[24 * 7 * 8], idx[24 * 7 * 8 + 48], "national", "null_route")
        v = np.full(len(idx), 8.0)
        v[24 * 7 * 8: 24 * 7 * 8 + 48] = 0.0
        obs = pd.DataFrame({"entity": "asn:1", "ts": idx, "signal": "ioda_telescope", "value": v})
        specs = {"ioda_telescope": SignalSpec("ioda_telescope", "ioda", "down", 0.75, 20.0)}
        asns = pd.DataFrame({"entity": ["asn:1"], "type": ["fixed"]})
        floor = pipeline.build_cells(obs, specs, [ev], asns, baseline_tz=None)
        self.assertTrue(floor["state"].isna().all())
        log = []
        quiet = pipeline.build_cells(obs, specs, [ev], asns, baseline_tz=None, visibility="quiet",
                                     visibility_log=log)
        inside = (quiet.ts >= ev.start) & (quiet.ts < ev.end)
        self.assertTrue((quiet.loc[inside, "state"] == 1).all())
        self.assertTrue(log and all(r["visible"] for r in log))
        # cells must still concatenate (a DataFrame in attrs broke this)
        pd.concat([quiet, quiet])
        with self.assertRaises(ValueError):
            pipeline.build_cells(obs, specs, [ev], asns, visibility="sometimes")


if __name__ == "__main__":
    unittest.main()
