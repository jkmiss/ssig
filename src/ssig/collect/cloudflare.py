"""Cloudflare Radar API.

Checked against Cloudflare's API reference and live calls (Oct 2026).

  GET https://api.cloudflare.com/client/v4/radar/netflows/timeseries
      aggInterval=15m|1h|1d|1w, location=IR, asn=58224, dateStart, dateEnd
      (ISO 8601), format=json, normalization=PERCENTAGE_CHANGE|MIN0_MAX
  Header: Authorization: Bearer <token> (needs Radar read access; keep it in
      the CLOUDFLARE_API_TOKEN environment variable, never in a file)
  Response: result.meta{...}, result.serie_0{timestamps[], values[]}; the
      values come back as strings.
  Not used for scoring: /radar/http/timeseries, /radar/annotations/outages,
      /radar/traffic_anomalies

Normalisation is the main thing to get right. MIN0_MAX scales each REQUEST so
its own max is 1, so two requests are on different scales, like two photos
with different exposure. Never join separately fetched pieces without
rescaling them on a stretch of time both cover (see stitch).

Live limits (found Oct 28, 2026): netflows start on 2021-12-27, so E1 (2019)
has no Cloudflare data, and hourly data is refused for long ranges
("aggregation interval is too low for date range"). So collect() clips to
RADAR_START and fetch_adaptive halves a rejected range (with a 2-day overlap
for rescaling) until Radar accepts it.

Blackouts and stitching (fixed Dec 2026): stitch needs 24 overlapping hours
where both pieces carry real traffic. When an overlap falls inside a blackout
(Irancell, AS44244, Jan 12-14, 2026 inside E4) the values there are zero or
near-zero noise, and a ratio of noise is not a scale. So "real traffic" means
above min_level (1%) of each piece's own maximum, and when an overlap has
fewer than 24 such hours, stitch_extend asks Radar again for the later piece
with an earlier start, doubling the overlap, until the overlap reaches
traffic from before the blackout. If Radar refuses the longer range (the
86-day E5 blackout is longer than any hourly request it takes), both pieces
are put on the scale of one daily request over the whole range. If that
fails too, the rest of that network's event window is dropped and logged
rather than put on a made-up scale. min_level=0 gives the old rule (above
zero)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import requests

from .http import Fetcher

BASE = "https://api.cloudflare.com/client/v4/radar"
MAX_SPAN = pd.Timedelta(days=364)                    # longest range in one request
RADAR_START = pd.Timestamp("2021-12-27", tz="UTC")    # first date Radar has netflows
SPLIT_OVERLAP = pd.Timedelta(days=2)                  # overlap between the two halves of a split
MIN_SPLIT = pd.Timedelta(days=4)                      # stop splitting below this and give up


def _iso(t) -> str:  # timestamp -> "2026-01-08T16:00:00Z", the format Radar wants
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def merge_spans(windows: list[tuple[pd.Timestamp, pd.Timestamp]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Merge event windows that overlap (E4 and E5 do), and cut anything longer
    than MAX_SPAN into pieces that share 14 days, for rescaling. In practice no
    window is that long."""
    ws = sorted(windows)
    merged = []
    for s, e in ws:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    out = []
    ov = pd.Timedelta(days=14)
    for s, e in merged:
        t = s
        while True:
            u = min(t + MAX_SPAN, e)
            out.append((t, u))
            if u >= e:
                break
            t = u - ov
    return out


def fetch_timeseries(fetcher: Fetcher, start, end, location: str | None = None, asn: int | None = None,
                     endpoint: str = "netflows", agg: str = "1h", normalization: str = "MIN0_MAX",
                     token: str | None = None) -> dict:
    """One Radar time series request. Fails clearly if the token isn't set."""
    token = token or os.environ.get("CLOUDFLARE_API_TOKEN")
    if not token:
        raise RuntimeError("set CLOUDFLARE_API_TOKEN (Cloudflare API token with Radar read access)")
    params = {"aggInterval": agg, "dateStart": _iso(start), "dateEnd": _iso(end), "format": "json",
              "normalization": normalization}
    if location:
        params["location"] = location
    if asn is not None:
        params["asn"] = str(asn)
    return fetcher.get("cloudflare", f"{BASE}/{endpoint}/timeseries", params,
                       headers={"Authorization": f"Bearer {token}"},
                       validate=lambda b: None if b.get("success", False) else str(b.get("errors")))


def parse_timeseries(payload: dict, entity: str, signal: str = "cf_traffic") -> pd.DataFrame:
    """Reply -> rows. Takes serie_0 (or the first series if it's named
    differently) and turns the string values into numbers."""
    if not payload.get("success", True):
        raise RuntimeError(f"Cloudflare error: {payload.get('errors')}")
    res = payload["result"]
    serie = res.get("serie_0") or next(v for k, v in res.items() if k != "meta" and isinstance(v, dict))
    ts = pd.to_datetime(serie["timestamps"], utc=True)
    vals = pd.to_numeric(pd.Series(serie["values"]), errors="coerce").to_numpy(dtype=float)
    return pd.DataFrame({"entity": entity, "ts": ts, "signal": signal, "value": vals})


class StitchError(ValueError):
    """Two pieces share too few usable hours to put them on one scale."""


MIN_USABLE_H = 24      # overlap hours with real traffic needed to rescale
MIN_LEVEL = 0.01       # "real traffic": above 1% of the piece's own max


def usable_overlap(a: pd.DataFrame, b: pd.DataFrame,
                   min_level: float = MIN_LEVEL) -> pd.DataFrame:
    """The hours a and b share where both carry traffic: above min_level of
    each piece's own maximum (and above zero). Columns value_a, value_b."""
    ov = a.merge(b, on=["entity", "ts", "signal"], suffixes=("_a", "_b"))
    lo_a = max(min_level * float(np.nanmax(a["value"])), 0.0) if len(a) else 0.0
    lo_b = max(min_level * float(np.nanmax(b["value"])), 0.0) if len(b) else 0.0
    return ov[(ov["value_a"] > lo_a) & (ov["value_b"] > lo_b)]


def _join(out: pd.DataFrame, nxt: pd.DataFrame, ok: pd.DataFrame) -> pd.DataFrame:
    """Rescale nxt by the median overlap ratio and append its new hours."""
    nxt = nxt.copy()
    nxt["value"] *= float(np.median(ok["value_a"] / ok["value_b"]))
    nxt = nxt[nxt["ts"] > out["ts"].max()]
    return pd.concat([out, nxt], ignore_index=True)


def stitch(parts: list[pd.DataFrame], min_level: float = MIN_LEVEL) -> pd.DataFrame:
    """Join consecutive pieces of one series onto one scale.

    Where two pieces overlap, compare them hour by hour on the hours where
    both carry traffic, take the median ratio, and multiply the later piece
    by it. Raises StitchError if fewer than 24 such hours; stitch_extend is
    the version that asks Radar for a longer overlap instead.
    """
    if not parts:
        return pd.DataFrame(columns=["entity", "ts", "signal", "value"])
    out = parts[0].copy()
    for nxt in parts[1:]:
        ok = usable_overlap(out, nxt, min_level)
        if len(ok) < MIN_USABLE_H:
            raise StitchError(f"spans overlap by {len(ok)} < {MIN_USABLE_H} usable hours; "
                              "cannot rescale safely")
        out = _join(out, nxt, ok)
    return out


def daily_factor(piece: pd.DataFrame, daily: pd.DataFrame) -> tuple[float, int]:
    """How to put an hourly piece on the scale of a daily series: the median,
    over days where both are above zero, of daily value / the piece's mean
    for that day. Returns (factor, days used). Only whole days count."""
    d = piece.assign(day=piece["ts"].dt.floor("D")).groupby("day")["value"].agg(["mean", "count"])
    d = d[d["count"] == 24]["mean"]
    dd = daily.set_index(daily["ts"].dt.floor("D"))["value"]
    j = pd.concat([d.rename("m"), dd.rename("D")], axis=1, join="inner")
    j = j[(j["m"] > 0) & (j["D"] > 0)]
    return (float(np.median(j["D"] / j["m"])) if len(j) else float("nan")), len(j)


MIN_ANCHOR_DAYS = 3


def stitch_extend(parts: list[pd.DataFrame], refetch, min_level: float = MIN_LEVEL,
                  max_steps: int = 5, anchor=None) -> tuple[pd.DataFrame, list[str]]:
    """stitch, but a short overlap is fixed by fetching again instead of
    failing.

    refetch(start, end) returns the same series for a new range. When the
    overlap between what's stitched so far and the next piece has fewer
    than 24 usable hours (a blackout), I ask for the next piece again with
    its start moved back by 2, 4, 8, ... days, never before the start of
    what's stitched, until the overlap reaches real traffic. If Radar
    refuses the longer range (too long for hourly data) or it still isn't
    enough, I try anchor(start, end) if given: one DAILY request over the
    whole range, which Radar accepts for long ranges and which puts
    everything on one scale, blackout days included. Both pieces are
    rescaled to it (daily_factor) and the later one is joined on the
    earlier one's scale. Only if that fails too do I stop: the stitched part
    is returned, the rest is dropped, and the reason goes into the log.
    """
    log: list[str] = []
    if not parts:
        return stitch([]), log
    out = parts[0].copy()
    for i, nxt in enumerate(parts[1:], start=1):
        ok = usable_overlap(out, nxt, min_level)
        start, end = nxt["ts"].min(), nxt["ts"].max() + pd.Timedelta(hours=1)
        step = 0
        while len(ok) < MIN_USABLE_H and step < max_steps:
            new_start = max(start - SPLIT_OVERLAP * 2 ** step, out["ts"].min())
            step += 1
            try:
                nxt = refetch(new_start, end)
            except requests.HTTPError as err:
                log.append(f"{_iso(start)}: longer overlap refused ({err})")
                break
            ok = usable_overlap(out, nxt, min_level)
            if new_start <= out["ts"].min():
                break
        if len(ok) < MIN_USABLE_H and anchor is not None:
            try:
                daily = anchor(out["ts"].min(), end)
                f_out, n_out = daily_factor(out, daily)
                f_nxt, n_nxt = daily_factor(nxt, daily)
            except requests.HTTPError as err:
                log.append(f"{_iso(start)}: daily anchor refused ({err})")
                n_out = n_nxt = 0
            if min(n_out, n_nxt) >= MIN_ANCHOR_DAYS:
                log.append(f"{_iso(start)}: joined on the daily series "
                           f"({n_out} and {n_nxt} days)")
                nxt = nxt.assign(value=nxt["value"] * f_nxt / f_out)
                out = pd.concat([out, nxt[nxt["ts"] > out["ts"].max()]], ignore_index=True)
                continue
            log.append(f"{_iso(start)}: daily anchor has {min(n_out, n_nxt)} usable days")
        if len(ok) < MIN_USABLE_H:
            ent = parts[0]["entity"].iloc[0]
            log.append(f"{ent}: only {len(ok)} usable overlap hours at {_iso(start)}; "
                       f"dropped {len(parts) - i} later piece(s) up to {_iso(parts[-1]['ts'].max())}")
            return out, log
        out = _join(out, nxt, ok)
    return out, log


def _too_long(err: requests.HTTPError) -> bool:  # Radar's "range too long for hourly data" error
    return "aggregation interval is too low" in str(err)


def fetch_adaptive(fetcher: Fetcher, start, end, ent: str, endpoint: str = "netflows", **kw) -> list[pd.DataFrame]:
    """One range -> a list of consecutive, overlapping pieces.

    Try the whole range. If Radar says it's too long for hourly data, split it
    in half with a 2-day overlap (so stitch can rescale) and try each half
    again, as many times as needed. Any other error is passed up."""
    try:
        return [parse_timeseries(fetch_timeseries(fetcher, start, end, endpoint=endpoint, **kw), ent)]
    except requests.HTTPError as err:
        if not _too_long(err) or (end - start) <= MIN_SPLIT:
            raise
    mid = start + (end - start) / 2
    mid = mid.floor("h")
    return (fetch_adaptive(fetcher, start, mid + SPLIT_OVERLAP / 2, ent, endpoint, **kw)
            + fetch_adaptive(fetcher, mid - SPLIT_OVERLAP / 2, end, ent, endpoint, **kw))


def collect(fetcher: Fetcher, windows: list[tuple], asns: list[int], location: str = "IR",
            endpoint: str = "netflows", min_level: float = MIN_LEVEL) -> pd.DataFrame:
    """Country + every ASN, for all event windows from RADAR_START on.
    Prints progress and every skipped range to stderr."""
    windows = [(max(pd.Timestamp(s), RADAR_START), pd.Timestamp(e)) for s, e in windows
               if pd.Timestamp(e) > RADAR_START]
    skipped = [w for w in windows if w[0] >= w[1]]
    windows = [w for w in windows if w[0] < w[1]]
    if skipped:
        print(f"cloudflare: {len(skipped)} window(s) before {RADAR_START.date()} skipped", file=sys.stderr)
    spans = merge_spans(windows)
    frames = []
    targets = [(f"country:{location}", {"location": location})] + [(f"asn:{a}", {"asn": a}) for a in asns]
    for ent, kw in targets:
        # pieces of one event window get stitched into one series; separate
        # windows (2022, 2025, 2026) keep their own scales, which is fine because
        # the baseline only compares an hour with the few weeks before it
        groups, cur = [], []
        for s, e in spans:
            if cur and s > cur[-1][1]:
                groups.append(cur)
                cur = []
            cur.append((s, e))
        if cur:
            groups.append(cur)
        def refetch(s, e, ent=ent, kw=kw):  # same series, new range
            return parse_timeseries(fetch_timeseries(fetcher, s, e, endpoint=endpoint, **kw), ent)

        def anchor(s, e, ent=ent, kw=kw):  # one daily series over the whole range
            return parse_timeseries(fetch_timeseries(fetcher, s, e, endpoint=endpoint, agg="1d", **kw), ent)

        def flush(parts):  # stitch what's fetched, extending overlaps if needed
            st, log = stitch_extend(parts, refetch, min_level, anchor=anchor)
            for line in log:
                print(f"cloudflare: {line}", file=sys.stderr)
            return st

        for g in groups:
            parts = []
            for s, e in g:
                try:
                    parts.extend(fetch_adaptive(fetcher, s, e, ent, endpoint, **kw))
                except requests.HTTPError as err:
                    if err.response is not None and err.response.status_code in (401, 403):
                        raise  # bad token: stop, don't quietly skip every network
                    # any other error: skip this range, say why, and don't stitch across the gap
                    print(f"cloudflare: skipped {ent} {_iso(s)}..{_iso(e)}: {err}", file=sys.stderr)
                    if parts:
                        frames.append(flush(parts))
                    parts = []
            if parts:
                frames.append(flush(parts))
        print(f"cloudflare: {ent} done", file=sys.stderr)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["entity", "ts", "signal", "value"])


def fetch_outage_annotations(fetcher: Fetcher, start, end, location: str = "IR", token: str | None = None,
                             limit: int = 500) -> pd.DataFrame:
    """Cloudflare's own outage notes, written by their staff: an independent
    event list. Not used in the current results (a possible extra reference
    for Milestone III)."""
    token = token or os.environ.get("CLOUDFLARE_API_TOKEN")
    p = fetcher.get("cloudflare", f"{BASE}/annotations/outages",
                    {"dateStart": _iso(start), "dateEnd": _iso(end), "location": location, "limit": limit,
                     "format": "json"}, headers={"Authorization": f"Bearer {token}"} if token else None)
    ann = p.get("result", {}).get("annotations", [])
    return pd.DataFrame(ann)
