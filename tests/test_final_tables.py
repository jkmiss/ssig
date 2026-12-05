"""Number formatting for the final paper's tables."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from final_tables import hours, num, pair, telescope_rows  # noqa: E402


class TestFinalTables(unittest.TestCase):
    def test_num(self):
        self.assertEqual(num(0.734), ".73")
        self.assertEqual(num(1.0), "1")
        self.assertEqual(num(0.999), "1")
        self.assertEqual(num(0.0), ".00")
        self.assertEqual(num(np.nan), "--")
        self.assertEqual(pair(0.5, None), ".50 / --")
        self.assertEqual(hours(0.4), "0")
        self.assertEqual(hours(8), "+8")
        self.assertEqual(hours(-12.0), "$-$12")
        self.assertEqual(hours(np.nan), "--")

    def test_telescope_rows_skip_empty_cases(self):
        t = pd.DataFrame([
            {"rule": r, "event": ev, "entity_type": et, "visible": v,
             "coverage_pos": 0.5, "recall": 0.9, "far": 0.0, "auc": 1.0}
            for ev, et in [("E1", "fixed"), ("E2", "fixed"), ("E4", "fixed")]
            for r, v in [("floor", 1), ("quiet", 6)]])
        rows = telescope_rows(t)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].startswith("E4 & Fixed & 1 / 6"))


if __name__ == "__main__":
    unittest.main()
