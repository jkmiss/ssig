"""Parsers tested on example replies shaped like the documented API responses.

These test MY parsing of the documented shapes. They don't prove the live
APIs still return exactly these shapes; TestLiveShapes covers what the first
live replies actually looked like.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssig.collect import cloudflare, ioda, ooni, ripestat, tor  # noqa: E402
from ssig.collect.http import Fetcher  # noqa: E402

T0 = 1767830400  # 2026-01-08 00:00 UTC


class TestIODA(unittest.TestCase):
    def series(self, ds="bgp", code="58224", et="asn", vals=(100, None, 98)):
        return {"entityType": et, "entityCode": code, "datasource": ds, "from": T0, "until": T0 + 900,
                "step": 300, "nativeStep": 300, "values": list(vals)}

    def test_flat_and_nested(self):
        for data in ([self.series()], [[self.series()]]):
            df = ioda.parse_raw({"type": "signals", "error": None, "data": data})
            self.assertEqual(list(df["signal"].unique()), ["ioda_bgp"])
            self.assertEqual(df["entity"].iloc[0], "asn:58224")
            self.assertEqual(df["ts"].iloc[1], pd.Timestamp("2026-01-08 00:05", tz="UTC"))
            self.assertTrue(np.isnan(df["value"].iloc[1]))

    def test_country_and_names(self):
        df = ioda.parse_raw({"data": [[self.series("merit-nt", "IR", "country"), self.series("gtr", "IR", "country")]]})
        self.assertEqual(set(df["signal"]), {"ioda_telescope", "ioda_google"})
        self.assertEqual(set(df["entity"]), {"country:IR"})

    def test_error_raises(self):
        with self.assertRaises(RuntimeError):
            ioda.parse_raw({"error": "bad datasource", "data": []})


class TestOONI(unittest.TestCase):
    def test_zero_fill_and_rates(self):
        payload = {"result": [
            {"measurement_start_day": "2026-01-02T05:00:00Z", "probe_asn": 58224, "measurement_count": 10,
             "anomaly_count": 2, "confirmed_count": 1, "failure_count": 2, "ok_count": 5},
            {"measurement_start_day": "2026-01-02T05:00:00Z", "probe_asn": 99999, "measurement_count": 4,
             "anomaly_count": 0, "confirmed_count": 0, "failure_count": 0, "ok_count": 4},
            {"measurement_start_day": "2026-01-09T00:00:00Z", "probe_asn": 58224, "measurement_count": 99,
             "anomaly_count": 0, "confirmed_count": 0, "failure_count": 0, "ok_count": 99},  # outside window
        ]}
        w = [(pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-09"), payload)]
        df = ooni.parse(w, asns=[58224, 197207])
        vol = df[df.signal == "ooni_volume"].set_index(["entity", "ts"])["value"]
        self.assertEqual(vol[("asn:58224", pd.Timestamp("2026-01-02 05:00", tz="UTC"))], 10)
        self.assertEqual(vol[("asn:197207", pd.Timestamp("2026-01-02 05:00", tz="UTC"))], 0)   # zero-filled
        self.assertEqual(vol[("country:IR", pd.Timestamp("2026-01-02 05:00", tz="UTC"))], 14)  # all ASNs
        self.assertEqual(len(vol.xs("asn:58224")), 7 * 24)     # clipped to the window
        an = df[df.signal == "ooni_anomaly"].set_index(["entity", "ts"])["value"]
        self.assertAlmostEqual(an[("asn:58224", pd.Timestamp("2026-01-02 05:00", tz="UTC"))], 3 / 8)
        self.assertTrue(np.isnan(an[("asn:197207", pd.Timestamp("2026-01-02 05:00", tz="UTC"))]))


class TestCloudflare(unittest.TestCase):
    def test_collect_splits_long_spans(self):
        """Radar refuses hourly data over long ranges; collect has to split until
        it's accepted, then stitch the pieces onto one scale.
        """
        import os
        import requests
        test = self

        class Resp:
            status_code = 400

        class FakeFetcher:
            calls = 0

            def get(self, source, url, params, **kw):
                FakeFetcher.calls += 1
                s = pd.Timestamp(params["dateStart"]); e = pd.Timestamp(params["dateEnd"])
                if e - s > pd.Timedelta(days=10):
                    raise requests.HTTPError("400: aggregation interval is too low for date range", response=Resp())
                n = int((e - s) / pd.Timedelta(hours=1))
                p = test.payload(s, n)
                # like MIN0_MAX: a different scale for each request
                hrs = pd.date_range(s, periods=n, freq="h").hour
                p["result"]["serie_0"]["values"] = [str(float(h + 1) / (1 + FakeFetcher.calls)) for h in hrs]
                return p

        os.environ.setdefault("CLOUDFLARE_API_TOKEN", "test")
        w = [(pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-02-01", tz="UTC"))]
        df = cloudflare.collect(FakeFetcher(), w, asns=[])
        self.assertGreater(FakeFetcher.calls, 3)
        self.assertFalse(df.duplicated(["entity", "ts"]).any())
        # after stitching everything's on one scale, so value / hour-of-day is constant
        d = df.sort_values("ts")
        self.assertTrue(np.allclose(d["value"].to_numpy() / (d["ts"].dt.hour + 1).to_numpy(),
                                    d["value"].iloc[0] / (d["ts"].iloc[0].hour + 1), rtol=1e-6))

    def test_collect_skips_rejected_span(self):
        """Radar has no 2019 data and answers 400; collect has to skip that range, not crash."""
        import requests
        test = self

        class Resp:
            status_code = 400

        class FakeFetcher:
            def get(self, source, url, params, **kw):
                if params["dateStart"].startswith("2019"):
                    raise requests.HTTPError("400: no data", response=Resp())
                return test.payload(params["dateStart"][:10], 48)

        w = [(pd.Timestamp("2019-11-01", tz="UTC"), pd.Timestamp("2019-11-03", tz="UTC")),
             (pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-03", tz="UTC"))]
        import os
        os.environ.setdefault("CLOUDFLARE_API_TOKEN", "test")
        df = cloudflare.collect(FakeFetcher(), w, asns=[])
        self.assertTrue(len(df) > 0)
        self.assertTrue((df["ts"] >= pd.Timestamp("2026-01-01", tz="UTC")).all())

    def payload(self, start, n, scale=1.0):
        ts = pd.date_range(start, periods=n, freq="h", tz="UTC")
        return {"success": True, "result": {"meta": {"aggInterval": "ONE_HOUR"}, "serie_0": {
            "timestamps": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in ts],
            "values": [str(scale * (1 + 0.5 * np.sin(i / 3))) for i in range(n)]}}}

    def test_parse(self):
        df = cloudflare.parse_timeseries(self.payload("2026-01-01", 5), "asn:58224")
        self.assertEqual(len(df), 5)
        self.assertEqual(df["signal"].iloc[0], "cf_traffic")
        self.assertIsInstance(df["value"].iloc[0], float)

    def test_spans_and_stitch(self):
        w = [(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-03-01")),
             (pd.Timestamp("2025-02-15"), pd.Timestamp("2026-06-01"))]
        spans = cloudflare.merge_spans(w)
        self.assertTrue(all(e - s <= cloudflare.MAX_SPAN for s, e in spans))
        self.assertGreaterEqual(len(spans), 2)
        a = cloudflare.parse_timeseries(self.payload("2026-01-01", 100, 1.0), "x")
        b = cloudflare.parse_timeseries(self.payload("2026-01-01", 100, 2.0), "x")
        b = b.iloc[50:]  # overlaps a by 50 hours, at twice the scale
        b = b.assign(value=b["value"])
        st = cloudflare.stitch([a.iloc[:80], b])
        self.assertEqual(len(st), 100)
        np.testing.assert_allclose(st["value"].to_numpy(), a["value"].to_numpy(), rtol=1e-9)


class _BlackoutSeries:
    """A steady series with a blackout, served the way Radar serves it."""

    T0 = pd.Timestamp("2026-01-01", tz="UTC")

    def truth(self, start, end):
        # steady daily cycle, blacked out from hour 70 to hour 110; near-zero
        # noise in the blackout, as Radar's MIN0_MAX replies have
        ts = pd.date_range(start, end, freq="h", inclusive="left")
        h = np.asarray((ts - self.T0) / pd.Timedelta(hours=1))
        v = 2.0 + np.sin(2 * np.pi * h / 24)
        black = (h >= 70) & (h < 110)
        v[black] = 1e-5 * (1 + (h[black] % 3))
        return ts, v

    def piece(self, start, end):
        # like MIN0_MAX: each request scaled to its own max
        ts, v = self.truth(start, end)
        return pd.DataFrame({"entity": "asn:44244", "ts": ts, "signal": "cf_traffic", "value": v / v.max()})



class TestCloudflareBlackoutStitch(_BlackoutSeries, unittest.TestCase):
    """Regression: the overlap between two pieces falls inside a blackout
    (Irancell, Jan 12-14, 2026). stitch used to raise and stop the pull."""

    def setUp(self):
        h = pd.Timedelta(hours=1)
        self.a = self.piece(self.T0, self.T0 + 100 * h)
        self.b = self.piece(self.T0 + 80 * h, self.T0 + 200 * h)   # overlap 80-100: all blackout
        self.calls = []

    def refetch(self, s, e):
        self.calls.append((s, e))
        return self.piece(s, e)

    def test_plain_stitch_still_refuses(self):
        with self.assertRaises(cloudflare.StitchError):
            cloudflare.stitch([self.a, self.b])
        # near-zero noise doesn't count as traffic, even with values above 0
        ok = cloudflare.usable_overlap(self.a, self.b)
        self.assertEqual(len(ok), 0)
        self.assertEqual(len(cloudflare.usable_overlap(self.a, self.b, min_level=0.0)), 20)

    def test_extend_overlap_and_rescale(self):
        st, log = cloudflare.stitch_extend([self.a, self.b], self.refetch)
        self.assertEqual(log, [])
        self.assertGreaterEqual(len(self.calls), 1)
        self.assertLess(self.calls[-1][0], self.T0 + pd.Timedelta(hours=80))
        self.assertEqual(len(st), 200)
        self.assertFalse(st.duplicated(["ts"]).any())
        # one scale throughout: the stitched series is the truth on a's scale
        _, v = self.truth(self.T0, self.T0 + pd.Timedelta(hours=200))
        _, va = self.truth(self.T0, self.T0 + pd.Timedelta(hours=100))
        np.testing.assert_allclose(st.sort_values("ts")["value"].to_numpy(), v / va.max(), rtol=1e-9)

    def test_refused_extension_is_logged_not_raised(self):
        import requests

        def refuse(s, e):
            raise requests.HTTPError("400: aggregation interval is too low for date range")

        st, log = cloudflare.stitch_extend([self.a, self.b], refuse)
        self.assertEqual(len(st), 100)                 # the first piece survives
        self.assertTrue(any("refused" in x for x in log))
        self.assertTrue(any("dropped 1 later piece" in x for x in log))


class TestCloudflareDailyAnchor(_BlackoutSeries, unittest.TestCase):
    """When Radar refuses a longer hourly overlap (a blackout longer than any
    hourly request), the pieces go on the scale of one daily request."""

    def daily(self, s, e):
        ts, v = self.truth(s, e)
        d = pd.Series(v, index=ts).groupby(ts.floor("D")).mean()
        d = d / d.max() * 7.0                        # its own scale again
        return pd.DataFrame({"entity": "asn:44244", "ts": d.index, "signal": "cf_traffic",
                             "value": d.to_numpy()})

    def test_daily_anchor_rescales(self):
        import requests

        def refuse(s, e):
            raise requests.HTTPError("400: aggregation interval is too low for date range")

        h = pd.Timedelta(hours=1)
        a = self.piece(self.T0, self.T0 + 96 * h)            # 4 whole days
        b = self.piece(self.T0 + 72 * h, self.T0 + 240 * h)  # overlap 72-96: blackout
        st, log = cloudflare.stitch_extend([a, b], refuse, anchor=self.daily)
        self.assertTrue(any("daily series" in x for x in log), log)
        self.assertEqual(len(st), 240)
        _, v = self.truth(self.T0, self.T0 + 240 * h)
        _, va = self.truth(self.T0, self.T0 + 96 * h)
        np.testing.assert_allclose(st.sort_values("ts")["value"].to_numpy(), v / va.max(), rtol=1e-6)

    def test_daily_factor_needs_whole_days(self):
        p = self.piece(self.T0, self.T0 + pd.Timedelta(hours=30))   # 1 whole day
        f, n = cloudflare.daily_factor(p, self.daily(self.T0, self.T0 + pd.Timedelta(days=3)))
        self.assertEqual(n, 1)


class TestTorRipe(unittest.TestCase):
    def test_tor(self):
        csv = "# comment\n# more\ndate,country,users,lower,upper,frac\n2026-01-07,ir,5000,,,90\n2026-01-08,ir,9000,,,90\n"
        df = tor.parse(csv)
        self.assertEqual(list(df["value"]), [5000.0, 9000.0])
        self.assertEqual(df["entity"].iloc[0], "country:IR")

    def test_ripestat(self):
        p = {"data": {"by_origin": [{"origin": "58224", "prefixes": [
            {"prefix": "5.0.0.0/22", "timelines": [{"starttime": "2026-01-08T00:00:00", "endtime": "2026-01-08T05:00:00"}]},
            {"prefix": "2a01::/32", "timelines": [{"starttime": "2026-01-08T00:00:00", "endtime": "2026-01-09T00:00:00"}]},
        ]}]}}
        df = ripestat.parse(p, 58224, "2026-01-08", "2026-01-08 10:00")
        self.assertEqual(df["value"].iloc[0], 4.0)   # a /22 = 4 x /24; IPv6 ignored
        self.assertEqual(df["value"].iloc[5], 4.0)
        self.assertEqual(df["value"].iloc[6], 0.0)


class TestFetcherCache(unittest.TestCase):
    def test_offline_reads_cache(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fetcher(d, offline=True)
            path = f._key("x", "https://example.org/a", {"q": 1})
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"body": {"ok": 1}}))
            self.assertEqual(f.get("x", "https://example.org/a", {"q": 1}), {"ok": 1})
            with self.assertRaises(FileNotFoundError):
                f.get("x", "https://example.org/b")


if __name__ == "__main__":
    unittest.main()


class TestLiveShapes(unittest.TestCase):
    """Shapes seen in the first live IODA replies (Oct 12, 2026)."""

    def _payload(self, ds, subtype, values, step=300, code="IR", etype="country"):
        return {"type": "signals", "metadata": {}, "requestParameters": {}, "error": None, "perf": [],
                "data": [[{"entityType": etype, "entityCode": code, "entityName": "x", "entityFqid": "x",
                           "datasource": ds, "subtype": subtype, "from": 1767830400, "until": 1767916800,
                           "step": step, "nativeStep": step, "values": values}]],
                "copyright": "x"}

    def test_gtr_keeps_web_search_only(self):
        from ssig.collect import ioda
        p = self._payload("gtr", "WEB_SEARCH", [5, 6], step=1800)
        p["data"][0].append(dict(p["data"][0][0], subtype="IMAGE_SEARCH", values=[1, 1]))
        df = ioda.parse_raw(p)
        self.assertEqual(sorted(df["value"].tolist()), [5.0, 6.0])

    def test_telescope_null_becomes_zero_only_when_control_up(self):
        from ssig.grid import telescope_nulls_as_zero
        ts = pd.date_range("2026-01-08 18:00", periods=3, freq="5min", tz="UTC")
        obs = pd.DataFrame({
            "entity": ["asn:44244"] * 3 + ["country:US"] * 3,
            "ts": list(ts) * 2,
            "signal": ["ioda_telescope"] * 3 + ["ioda_telescope_control"] * 3,
            "value": [2.0, np.nan, np.nan, 900.0, 910.0, np.nan]})
        out, n = telescope_nulls_as_zero(obs)
        tel = out[out["signal"] == "ioda_telescope"]["value"].tolist()
        self.assertEqual(n, 1)
        self.assertEqual(tel[:2], [2.0, 0.0])
        self.assertTrue(np.isnan(tel[2]))
