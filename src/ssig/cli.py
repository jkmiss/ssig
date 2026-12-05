"""Command line.

python -m ssig synth-demo --out results/synth
python -m ssig collect --source ioda --events E4 E5 --raw data/raw --obs data/obs
python -m ssig run --obs data/obs --out results/real

collect without --events pulls every event. Running collect again for one
source overwrites data/obs/<source>.csv.gz, so pull all events in one go.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline, plots, report
from .config import country_code, load_asns, load_events, load_signals
from .grid import fill_coarse, telescope_nulls_as_zero, to_hourly


def _summaries(cells, events, specs, refs, truth=None, boot=1000):
    """Score against each reference; returns (summaries, per-entity tables)."""
    out, per = {}, {}
    for ref in refs:
        pe, s = pipeline.score(cells, events, ref, specs=specs, truth=truth, boot=boot)
        out[ref], per[ref] = s, pe
    return out, per


def _figures(cells, events, specs, out: Path, reference_name: str, truth=None, entities=None):
    """State strips and ROC curves for each event window; returns the file names."""
    figs = []
    shutdown = [s for s in plots.SIGNAL_ORDER if s in specs and specs[s].role == "shutdown"
                and s in set(cells["signal"])]
    for ev in events:
        sub = cells[cells["window"] == ev.id]
        if sub.empty:
            continue
        ents = entities or sorted(sub["entity"].unique(), key=lambda e: (not e.startswith("country"), e))[:5]
        ref = None
        if truth is not None:
            hours = pd.DatetimeIndex(sorted(sub["ts"].unique()))
            ref = {e: truth.reindex(pd.MultiIndex.from_arrays([[e] * len(hours), hours])).to_numpy() for e in ents}
        p = out / f"states_{ev.id}.png"
        plots.state_strip(cells, ev.id, ents, shutdown, str(p), reference=ref,
                          title=f"{ev.id} ({ev.technique}): signal states by hour")
        figs.append(str(p))
        # one ROC per signal, pooling the networks in this window
        curves = {}
        for sig in shutdown:
            g = sub[(sub["signal"] == sig) & sub["entity"].str.startswith("asn:")]
            if g.empty:
                continue
            refs = []
            for ent, ge in g.groupby("entity"):
                wide = pipeline.states_wide(sub[sub["entity"] == ent])
                r = pipeline._reference_for(ge, wide, reference_name, sig, events,
                                            ge["entity_type"].iloc[0], truth)
                sc = pipeline.states_wide(sub[sub["entity"] == ent], value="score")[sig].to_numpy(dtype=float)
                refs.append((sc, r))
            from .metrics import roc
            curves[sig] = roc(np.concatenate([a for a, _ in refs]), np.concatenate([b for _, b in refs]))
        p = out / f"roc_{ev.id}.png"
        plots.roc_curves(curves, str(p), f"{ev.id}: recall vs false alarms, all thresholds (ref: {reference_name})")
        figs.append(str(p))
    return figs


def cmd_synth(args):
    """Run the whole pipeline on synthetic data with known truth and check it."""
    from .synth import make_synthetic
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = make_synthetic(seed=args.seed)
    specs = load_signals(args.signals)
    obs = to_hourly(d.obs, specs)
    cells = pipeline.build_cells(obs, specs, d.events, d.asns)
    refs = ["truth", "documentary", "signal:cf_traffic", "consensus"]
    summ, per = _summaries(cells, d.events, specs, refs, truth=d.truth, boot=args.boot)
    lf = pipeline.fit_latent(cells, specs)
    hres, hpost = pipeline.fit_temporal(cells, specs)
    tr = pipeline.truth_rates(cells[cells["entity"].str.startswith("asn:")], d.truth)
    lt = lf.table.merge(tr.rename(columns={"technique": "stratum"}), on=["signal", "stratum"], how="left")
    ht = pd.DataFrame({"signal": hres.signals, "sensitivity": hres.se, "specificity": hres.sp})
    figs = _figures(cells, d.events, specs, out, "truth", truth=d.truth,
                    entities=["country:IR", "asn:1001", "asn:2001", "asn:3001"])
    p = out / "latent.png"
    plots.latent_dots(lf.table, str(p), title="Synthetic data: latent-class estimates by technique")
    figs.append(str(p))
    checks = synth_checks(summ["truth"], lt, hres, hpost, d.truth, lf)
    notes = ["SYNTHETIC DATA. Numbers test the pipeline, they are not findings."] + \
            [f"{'PASS' if ok else 'FAIL'}: {msg}" for ok, msg in checks]
    for ref, s in summ.items():
        s.to_csv(out / f"summary_{ref.replace(':', '_')}.csv", index=False)
    lt.to_csv(out / "latent.csv", index=False)
    path = report.write(out, summ, latent_table=lt, hmm_table=ht, dependence=lf.dependence, figures=figs,
                        notes=notes, title="Synthetic end-to-end run")
    print("\n".join(notes))
    print(f"report: {path}")
    return 0 if all(ok for ok, _ in checks) else 1


def synth_checks(s: pd.DataFrame, lt: pd.DataFrame, hres, hpost, truth, lf):
    """What the synthetic data was built to show. If any of these fail, the
    pipeline is wrong, not the data.
    """
    def get(win, et, sig, col):
        r = s[(s.window == win) & (s.entity_type == et) & (s.signal == sig)]
        return float(r[col].iloc[0]) if len(r) else float("nan")
    c = []
    c.append((get("S1", "fixed", "ioda_bgp", "recall") > 0.9, "BGP catches the route-withdrawal event (S1)"))
    c.append((get("S3", "fixed", "ioda_bgp", "recall") < 0.05, "BGP misses the routes-up blackout (S3)"))
    c.append((get("S2", "mobile", "ioda_ping", "coverage_pos") < 0.3, "active probing is mostly blind on mobile (CGNAT)"))
    c.append((get("S3", "country", "ioda_google", "recovery_lag_med_h") < -100,
              "Google traffic reports recovery days early during whitelisting (S3)"))
    c.append((50 < get("S3", "fixed", "ioda_ping", "recovery_lag_med_h") < 90, "active probing recovers ~72 h late (S3)"))
    c.append((abs(get("S3", "fixed", "ioda_telescope", "recovery_lag_med_h")) <= 3, "telescope recovers with the truth (S3)"))
    m = lt.dropna(subset=["true_se"])
    m = m[m["n"] > 200]
    err = (m["sensitivity"] - m["true_se"]).abs().max()
    c.append((err < 0.12, f"Dawid-Skene sensitivity within 0.12 of truth (max error {err:.3f})"))
    acc = float(((hpost > 0.5).astype(float) == truth.reindex(hpost.index)).mean())
    c.append((acc > 0.97, f"HMM posterior matches truth on >97% of hours ({acc:.3f})"))
    return c


def _event_span(events, ids, pre_weeks=12, post_weeks=2):
    """Pull window per event: 12 weeks before (so the baseline has clean weeks) to 2 weeks after."""
    sel = [e for e in events if not ids or e.id in ids]
    return [(e.start - pd.Timedelta(weeks=pre_weeks), e.end + pd.Timedelta(weeks=post_weeks)) for e in sel]


def cmd_collect(args):
    """Pull one source for the chosen events and write data/obs/<source>.csv.gz."""
    from .collect.http import Fetcher
    events = load_events(args.events_file, args.envelope)
    asns = load_asns(args.asns_file)
    asn_list = [int(a) for a in asns["asn"].dropna()]
    # The country comes from asns.yaml; it used to be "IR" here and in each
    # collector's default, which tied the collectors to Iran.
    cc = country_code(asns)
    spans = _event_span(events, args.events)
    f = Fetcher(args.raw)
    obs_dir = Path(args.obs)
    obs_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    if args.source == "ioda":
        from .collect import ioda
        ents = [("country", cc)] + [("asn", str(a)) for a in asn_list]
        for s, e in spans:
            frames.append(ioda.collect(f, ents, s, e, country=cc))
            frames.append(ioda.collect_control(f, s, e))
    elif args.source == "ooni":
        from .collect import ooni
        for s, e in spans:
            frames.append(ooni.parse(ooni.fetch_hourly(f, s, e, probe_cc=cc),
                                     asns=asn_list, country=cc))
    elif args.source == "cloudflare":
        from .collect import cloudflare
        frames.append(cloudflare.collect(f, spans, asn_list, location=cc))
    elif args.source == "tor":
        from .collect import tor
        for s, e in spans:
            frames.append(tor.parse(tor.fetch(f, s, e, country=cc),
                                    country=cc))
    elif args.source == "ripestat":
        from .collect import ripestat
        for s, e in spans:
            for a in asn_list:
                frames.append(ripestat.parse(ripestat.fetch(f, a, s, e), a, s, e))
    else:
        raise SystemExit(f"unknown source {args.source}")
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["entity", "ts", "signal"])
    path = obs_dir / f"{args.source}.csv.gz"
    df.to_csv(path, index=False)
    print(f"{len(df)} rows -> {path}")
    return 0


def load_obs(obs_dir, specs) -> pd.DataFrame:
    """Every obs file in obs_dir as one hourly table, ready for build_cells.
    Shared by 'ssig run' and scripts/planted_outage.py."""
    files = sorted(Path(obs_dir).glob("*.csv*"))
    if not files:
        raise SystemExit(f"no obs files in {obs_dir}")
    obs = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    obs, n_zero = telescope_nulls_as_zero(obs)
    if n_zero:
        print(f"telescope: {n_zero} null intervals set to 0 (telescope up per control series)")
    obs = obs[obs["signal"].isin(specs)]
    obs = to_hourly(obs, specs)
    for sig, sp in specs.items():
        if sp.extra.get("resolution") == "1D" and sig in set(obs["signal"]):
            obs = fill_coarse(obs, sig, "1D")
    return obs


def cmd_run(args):
    """Score the pulled data: cells, summaries, latent models, figures, report."""
    events = load_events(args.events_file, args.envelope)
    asns = load_asns(args.asns_file)
    specs = load_signals(args.signals)
    obs = load_obs(args.obs, specs)
    vis = []
    cells = pipeline.build_cells(obs, specs, events, asns, baseline_mode=args.baseline,
                                 visibility=args.visibility, quiet_signals=tuple(args.quiet_signals),
                                 visibility_log=vis)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if vis:
        pd.DataFrame(vis).to_csv(out / "visibility.csv", index=False)
    cells.to_csv(out / "cells.csv.gz", index=False)
    summ, per = _summaries(cells, events, specs, args.reference, boot=args.boot)
    for ref in args.reference:
        summ[ref].to_csv(out / f"summary_{ref.replace(':', '_')}.csv", index=False)
        per[ref].to_csv(out / f"per_entity_{ref.replace(':', '_')}.csv", index=False)
    lf = pipeline.fit_latent(cells, specs)
    ci = None
    if args.latent_boot:
        from . import latent
        meta = cells.drop_duplicates(["entity", "ts"]).set_index(["entity", "ts"])
        W = pipeline.states_wide(cells[cells["signal"].map(lambda s: specs[s].role == "shutdown")
                                       & cells["entity"].str.startswith("asn:")])
        W = latent.expand_by_stratum(W, meta["technique"].reindex(W.index))
        groups = meta[["window", "entity_type"]].reindex(W.index).astype(str).agg("|".join, axis=1)
        ci = latent.bootstrap(W, pd.Series(W.index.get_level_values("entity"), index=W.index),
                              B=args.latent_boot, groups=groups)
    hres, _ = pipeline.fit_temporal(cells, specs)
    ht = pd.DataFrame({"signal": hres.signals, "sensitivity": hres.se, "specificity": hres.sp})
    figs = _figures(cells, events, specs, out, args.reference[0])
    p = out / "latent.png"
    plots.latent_dots(lf.table, str(p), ci=ci)
    figs.append(str(p))
    path = report.write(out, summ, latent_table=lf.table, latent_ci=ci, hmm_table=ht, dependence=lf.dependence,
                        figures=figs, title="Iran shutdown signals: scoring report")
    print(f"report: {path}")
    return 0


def main(argv=None):  # argument parsing for the three commands
    ap = argparse.ArgumentParser(prog="ssig")
    ap.add_argument("--events-file", default=None)
    ap.add_argument("--asns-file", default=None)
    ap.add_argument("--signals", default=None)
    ap.add_argument("--envelope", choices=["main", "robustness"], default="main",
                    help="robustness: use each event's robustness_envelope (E3: Jun 13-26)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth-demo", help="end-to-end run on synthetic data with known truth")
    s.add_argument("--out", default="results/synth")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--boot", type=int, default=500)
    s.set_defaults(fn=cmd_synth)

    c = sub.add_parser("collect", help="download one source for the configured events")
    c.add_argument("--source", required=True, choices=["ioda", "ooni", "cloudflare", "tor", "ripestat"])
    c.add_argument("--events", nargs="*", default=None, help="event ids (default: all)")
    c.add_argument("--raw", default="data/raw", help="HTTP cache folder")
    c.add_argument("--obs", default="data/obs", help="where parsed obs CSVs go")
    c.set_defaults(fn=cmd_collect)

    r = sub.add_parser("run", help="score everything in --obs")
    r.add_argument("--obs", default="data/obs")
    r.add_argument("--out", default="results/real")
    r.add_argument("--reference", nargs="+", default=["documentary", "signal:cf_traffic", "consensus"])
    r.add_argument("--baseline", choices=["how", "trailing"], default="how")
    r.add_argument("--boot", type=int, default=2000)
    r.add_argument("--latent-boot", type=int, default=0, help="cluster-bootstrap refits for latent CIs")
    r.add_argument("--visibility", choices=["floor", "quiet"], default="floor",
                   help="floor: fixed min_baseline (default); quiet: quiet-week false-alarm rule")
    r.add_argument("--quiet-signals", nargs="+", default=["ioda_telescope"],
                   help="signals the quiet-week rule applies to (with --visibility quiet)")
    r.set_defaults(fn=cmd_run)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
