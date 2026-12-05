"""The planting helpers in scripts/planted_outage.py."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from planted_outage import e4_depths, pick_slots, plant, truth_series  # noqa: E402
from ssig.config import Event  # noqa: E402

IDX = pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC")


def _obs():
    rows = []
    for ent in ["asn:1", "asn:2", "country:IR"]:
        for sig in ["ioda_ping", "ioda_bgp"]:
            v = np.full(len(IDX), 100.0)
            if ent == "asn:2" and sig == "ioda_ping":
                v[10] = np.nan
            rows.append(pd.DataFrame({"entity": ent, "ts": IDX,
                                      "signal": sig, "value": v}))
    return pd.concat(rows, ignore_index=True)


class TestPlant(unittest.TestCase):
    def setUp(self):
        self.obs = _obs()
        self.etype = {"asn:1": "fixed", "asn:2": "mobile",
                      "country:IR": "country"}
        self.depth = {("ioda_ping", "fixed"): 0.9,
                      ("ioda_ping", "mobile"): 1.5,     # clipped to 1
                      ("ioda_bgp", "fixed"): 0.02}
        self.s, self.e = IDX[5], IDX[15]

    def test_only_the_outage_hours_change(self):
        out = plant(self.obs, self.s, self.e, self.depth, self.etype)
        inside = (out.ts >= self.s) & (out.ts < self.e)
        same = ~inside
        pd.testing.assert_series_equal(out.loc[same, "value"],
                                       self.obs.loc[same, "value"])
        # the input isn't modified
        self.assertTrue((self.obs["value"].dropna() == 100.0).all())

    def test_depth_per_signal_and_type(self):
        out = plant(self.obs, self.s, self.e, self.depth, self.etype)
        inside = (out.ts >= self.s) & (out.ts < self.e)

        def v(ent, sig):
            return out[inside & (out.entity == ent) & (out.signal == sig)]

        np.testing.assert_allclose(v("asn:1", "ioda_ping").value, 10.0)
        np.testing.assert_allclose(v("asn:1", "ioda_bgp").value, 98.0)
        m = v("asn:2", "ioda_ping").value
        self.assertEqual(int(m.isna().sum()), 1)        # missing stays missing
        np.testing.assert_allclose(m.dropna(), 0.0)     # depth clipped at 1
        # no depth given: untouched
        np.testing.assert_allclose(v("asn:2", "ioda_bgp").value, 100.0)
        np.testing.assert_allclose(v("country:IR", "ioda_ping").value, 100.0)

    def test_truth_series(self):
        cells = self.obs.rename(columns={"value": "x"})
        planted = [Event("P1", "p", self.s, self.e, "national", "planted")]
        real = [Event("E9", "r", IDX[40], IDX[44], "national", "null_route")]
        t = truth_series(cells, planted, real, guard=pd.Timedelta(hours=2))
        one = t.xs("asn:1")
        self.assertTrue((one[(one.index >= self.s) & (one.index < self.e)] == 1).all())
        self.assertEqual(one[IDX[0]], 0.0)
        self.assertTrue(np.isnan(one[IDX[39]]))         # guard before E9
        self.assertTrue(np.isnan(one[IDX[45]]))         # guard after E9

    def test_e4_depths(self):
        cells = pd.DataFrame({
            "ts": list(IDX[:4]) * 2, "signal": "ioda_ping",
            "entity_type": ["fixed"] * 4 + ["mobile"] * 4,
            "value": [0, 0, 10, 100, 50, 50, 50, np.nan],
            "baseline": [100, 100, 100, 100, 100, 100, 0, 100]})
        ev = Event("E4", "e", IDX[0], IDX[4], "national", "null_route")
        d = e4_depths(cells, ev)
        self.assertAlmostEqual(d[("ioda_ping", "fixed")], 0.95)
        self.assertAlmostEqual(d[("ioda_ping", "mobile")], 0.5)

    def test_pick_slots_inside_quiet_hours(self):
        idx = pd.date_range("2026-01-01", periods=24 * 30, freq="h", tz="UTC")
        q = np.zeros(len(idx), bool)
        q[100:600] = True
        slots = pick_slots({"E1": q}, idx, np.random.default_rng(3))
        self.assertEqual(len(slots), 1)
        s, e = slots[0]
        self.assertTrue(idx[100] <= s and e <= idx[599])
        self.assertTrue(24 <= (e - s) / pd.Timedelta(hours=1) <= 120)
        # a quiet stretch too short for an outage gets none
        q2 = np.zeros(len(idx), bool)
        q2[:50] = True
        self.assertEqual(pick_slots({"E1": q2}, idx, np.random.default_rng(0)), [])


if __name__ == "__main__":
    unittest.main()
