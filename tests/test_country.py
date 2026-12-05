"""The collect command pulls the country named in asns.yaml, not always Iran."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssig import cli  # noqa: E402
from ssig.config import country_code, load_asns  # noqa: E402

EMPTY = pd.DataFrame({"entity": ["x"], "ts": [pd.Timestamp("2022-09-01", tz="UTC")],
                      "signal": ["s"], "value": [0.0]})


class TestCountry(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.asns = self.tmp / "asns.yaml"
        self.asns.write_text("asns:\n  - {asn: 37197, name: Sudatel, type: fixed}\n"
                             "country: SD\n")

    def args(self, source):
        return argparse.Namespace(events_file=None, envelope="main", asns_file=str(self.asns),
                                  events=["E2"], raw=str(self.tmp / "raw"),
                                  obs=str(self.tmp / "obs"), source=source)

    def test_country_code(self):
        self.assertEqual(country_code(load_asns(self.asns)), "SD")
        # the real config still says Iran
        self.assertEqual(country_code(load_asns()), "IR")

    def test_collect_passes_country(self):
        with mock.patch("ssig.collect.ioda.collect", return_value=EMPTY) as c, \
             mock.patch("ssig.collect.ioda.collect_control", return_value=EMPTY):
            cli.cmd_collect(self.args("ioda"))
        ents = c.call_args.args[1]
        self.assertIn(("country", "SD"), ents)
        self.assertNotIn(("country", "IR"), ents)
        self.assertEqual(c.call_args.kwargs["country"], "SD")

        with mock.patch("ssig.collect.ooni.fetch_hourly", return_value=[]) as fh, \
             mock.patch("ssig.collect.ooni.parse", return_value=EMPTY) as pa:
            cli.cmd_collect(self.args("ooni"))
        self.assertEqual(fh.call_args.kwargs["probe_cc"], "SD")
        self.assertEqual(pa.call_args.kwargs["country"], "SD")

        with mock.patch("ssig.collect.cloudflare.collect", return_value=EMPTY) as cf:
            cli.cmd_collect(self.args("cloudflare"))
        self.assertEqual(cf.call_args.kwargs["location"], "SD")

        with mock.patch("ssig.collect.tor.fetch", return_value="") as tf, \
             mock.patch("ssig.collect.tor.parse", return_value=EMPTY) as tp:
            cli.cmd_collect(self.args("tor"))
        self.assertEqual(tf.call_args.kwargs["country"], "SD")
        self.assertEqual(tp.call_args.kwargs["country"], "SD")


if __name__ == "__main__":
    unittest.main()
