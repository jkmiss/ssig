"""The whole pipeline on synthetic data with known truth (about 20 s)."""
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssig.cli import main  # noqa: E402
from ssig.synth import make_synthetic  # noqa: E402


class TestSynthDemo(unittest.TestCase):
    def test_all_expectations_hold(self):
        with tempfile.TemporaryDirectory() as d:
            rc = main(["synth-demo", "--out", d, "--boot", "100"])
            self.assertEqual(rc, 0, "a synthetic expectation failed; see the printed PASS/FAIL list")
            text = (Path(d) / "report.md").read_text()
            self.assertIn("PASS:", text)
            self.assertNotIn("FAIL:", text)
            for f in ["states_S1.png", "roc_S3.png", "latent.png", "summary_truth.csv"]:
                self.assertTrue((Path(d) / f).exists(), f)


class TestRunCommand(unittest.TestCase):
    """The real-data path ('ssig run') on synthetic obs files and configs."""

    def test_run(self):
        data = make_synthetic(seed=1)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "obs").mkdir()
            data.obs.to_csv(d / "obs" / "synthetic.csv.gz", index=False)
            ev = [{"id": e.id, "name": e.name, "start": e.start.isoformat(), "end": e.end.isoformat(),
                   "scope": e.scope, "technique": e.technique,
                   "daily_window_utc": list(e.daily_window_utc) if e.daily_window_utc else None} for e in data.events]
            (d / "events.yaml").write_text(yaml.safe_dump({"events": ev}))
            asns = data.asns[data.asns["asn"].notna()]
            (d / "asns.yaml").write_text(yaml.safe_dump({"asns": [
                {"asn": int(a.asn), "name": a.name, "type": a.type} for a in asns.itertuples()], "country": "IR"}))
            rc = main(["--events-file", str(d / "events.yaml"), "--asns-file", str(d / "asns.yaml"),
                       "run", "--obs", str(d / "obs"), "--out", str(d / "out"), "--boot", "50",
                       "--latent-boot", "5"])
            self.assertEqual(rc, 0)
            for f in ["report.md", "summary_documentary.csv", "summary_signal_cf_traffic.csv",
                      "summary_consensus.csv", "cells.csv.gz", "latent.png"]:
                self.assertTrue((d / "out" / f).exists(), f)


if __name__ == "__main__":
    unittest.main()
