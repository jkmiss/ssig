"""Glue: hourly observations -> scored cells -> metrics tables.

    cells = build_cells(obs_hourly, specs, events, asns)
    per_entity, summary = score(cells, events, reference="documentary")
    ds = fit_latent(cells, events)

'cells' is the main long table, one row per (entity, hour, signal):
    entity, entity_type, ts, window, technique, signal,
    value, baseline, n_base, score, state
If you can read one row of it, you can explain any number in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import latent, metrics, reference
from .baseline import (IODA_TRAILING_WINDOWS, how_baseline, how_baseline_local, quiet_week_visible,
                       score_and_state, trailing_baseline)
from .config import Event, SignalSpec
from .grid import any_envelope_mask, assign_windows, hourly_index, regularize
from .hmm import fit_hmm


def build_cells(obs_hourly: pd.DataFrame, specs: dict[str, SignalSpec], events: list[Event],
                asns: pd.DataFrame, baseline_mode: str = "how", exclude_buffer_h: int = 24,
                n_weeks: int = 4, max_weeks: int = 26, min_weeks: int = 2,
                window_pre_days: int = 28, window_post_days: int = 7,
                thresholds: dict[str, float] | None = None, index: pd.DatetimeIndex | None = None,
                baseline_tz: str | None = "Asia/Tehran", visibility: str = "floor",
                quiet_signals: tuple[str, ...] = ("ioda_telescope",), quiet_max_rate: float = 0.05,
                quiet_min_hours: int = 168, quiet_buffer_days: int = 7,
                visibility_log: list | None = None) -> pd.DataFrame:
    """Build the cells table: for every (entity, signal), compute the baseline,
    score and state of every hour, and tag the hour with its event window.

    baseline_tz: compare each hour with the same LOCAL hour of the week. Iran
    kept daylight saving until Sep 21, 2022 (+04:30 -> +03:30), in the middle
    of E2, so a plain UTC lag would compare evenings with late afternoons for
    the rest of that event. None = plain UTC lag.

    visibility: 'floor' (default) drops hours whose baseline is under the
    signal's min_baseline. 'quiet' replaces that floor, for the signals in
    quiet_signals only, with the quiet-week rule in
    baseline.quiet_week_visible: the signal sees a network in an event
    window if it calls at most quiet_max_rate of the event-free hours
    before that event disrupted. Event-free means more than
    quiet_buffer_days from any event, inside the window_pre_days before it.
    Pass a list as visibility_log to get the per-window decisions back as
    dict rows (entity, signal, window, n_quiet, quiet_rate, visible). Not
    kept in cells.attrs: a DataFrame there breaks pd.concat later on.
    """
    if visibility not in ("floor", "quiet"):
        raise ValueError(f"unknown visibility rule {visibility!r}")
    if obs_hourly.empty:
        raise ValueError("no observations")
    if index is None:
        index = hourly_index(obs_hourly["ts"].min(), obs_hourly["ts"].max() + pd.Timedelta(hours=1))
    wide = regularize(obs_hourly, index)
    windows = assign_windows(index, events, pd.Timedelta(days=window_pre_days), pd.Timedelta(days=window_post_days))
    tech = {ev.id: ev.technique for ev in events}
    in_win = windows.notna().to_numpy()
    etype = dict(zip(asns["entity"], asns["type"]))
    thresholds = thresholds or {}
    quiet = _quiet_masks(index, events, window_pre_days, quiet_buffer_days) if visibility == "quiet" else {}
    vis_rows = []
    parts = []
    for (entity, sig), col in wide.items():
        if sig not in specs:
            continue
        spec = specs[sig]
        et = etype.get(entity, "country" if str(entity).startswith("country:") else "unknown")
        v = col.to_numpy(dtype=float)
        excl = any_envelope_mask(index, events, et, buffer=pd.Timedelta(hours=exclude_buffer_h))
        if baseline_mode == "how" and baseline_tz:
            base, n_used = how_baseline_local(v, index, excl, baseline_tz, n_weeks=n_weeks, max_weeks=max_weeks,
                                              min_weeks=min_weeks)
        elif baseline_mode == "how":
            base, n_used = how_baseline(v, excl, n_weeks=n_weeks, max_weeks=max_weeks, min_weeks=min_weeks)
        elif baseline_mode == "trailing":
            base = trailing_baseline(v, IODA_TRAILING_WINDOWS.get(sig, 168))
            n_used = np.full(len(v), -1)
        else:
            raise ValueError(baseline_mode)
        if visibility == "quiet" and sig in quiet_signals:
            # no fixed floor; the quiet weeks decide (baseline > 0 still needed)
            score, state = score_and_state(v, base, replace(spec, min_baseline=0.0), thresholds.get(sig))
            vis, info = quiet_week_visible(state, quiet, windows.to_numpy(), quiet_max_rate, quiet_min_hours)
            score, state = np.where(vis, score, np.nan), np.where(vis, state, np.nan)
            vis_rows += [{"entity": entity, "entity_type": et, "signal": sig, "window": w,
                          "n_quiet": n, "quiet_rate": r, "visible": ok} for w, (n, r, ok) in info.items()]
        else:
            score, state = score_and_state(v, base, spec, thresholds.get(sig))
        df = pd.DataFrame({
            "entity": entity, "entity_type": et, "ts": index[in_win], "window": windows.to_numpy()[in_win],
            "signal": sig, "value": v[in_win], "baseline": base[in_win], "n_base": n_used[in_win],
            "score": score[in_win], "state": state[in_win],
        })
        parts.append(df)
    cells = pd.concat(parts, ignore_index=True)
    cells["technique"] = cells["window"].map(tech)
    if visibility_log is not None:
        visibility_log.extend(vis_rows)
    return cells


def _quiet_masks(index: pd.DatetimeIndex, events: list[Event], pre_days: int,
                 buffer_days: int) -> dict[str, np.ndarray]:
    """Per event, the event-free hours in the weeks before it: inside the
    pre-event part of its analysis window and more than buffer_days from
    every event (any scope, so another event's tail never counts as quiet)."""
    buf = pd.Timedelta(days=buffer_days)
    near = np.zeros(len(index), dtype=bool)
    for ev in events:
        near |= np.asarray((index >= ev.start - buf) & (index < ev.end + buf))
    out = {}
    for ev in events:
        pre = np.asarray((index >= ev.start - pd.Timedelta(days=pre_days)) & (index < ev.start))
        out[ev.id] = pre & ~near
    return out


def states_wide(cells: pd.DataFrame, value: str = "state", signals: list[str] | None = None) -> pd.DataFrame:
    """Cells -> wide table: rows = (entity, hour), columns = signals."""
    sub = cells if signals is None else cells[cells["signal"].isin(signals)]
    w = sub.pivot_table(index=["entity", "ts"], columns="signal", values=value, aggfunc="first", dropna=False)
    return w.sort_index()


def _reference_for(group: pd.DataFrame, wide_g: pd.DataFrame, ref: str, signal: str, events: list[Event],
                   entity_type: str, truth: pd.Series | None,
                   specs: dict[str, SignalSpec] | None = None) -> np.ndarray:
    """The reference labels for one (window, entity) group and one signal:
    documentary, consensus (the signal left out), a signal, or truth."""
    idx = pd.DatetimeIndex(wide_g.index.get_level_values("ts"))
    if ref == "documentary":
        return reference.documentary(idx, entity_type, events)
    if ref.startswith("signal:"):
        rs = ref.split(":", 1)[1]
        if rs == signal or rs not in wide_g.columns:
            return np.full(len(idx), np.nan)
        return reference.from_signal(wide_g[rs].to_numpy(dtype=float))
    if ref == "consensus":
        voters = [c for c in wide_g.columns if specs is None or (c in specs and specs[c].role == "shutdown")]
        return reference.consensus(wide_g, exclude=signal, include=voters)
    if ref == "truth":
        if truth is None:
            raise ValueError("reference 'truth' needs a truth series (synthetic data only)")
        return truth.reindex(wide_g.index).to_numpy(dtype=float)
    if ref == "latent":
        raise ValueError("use fit_latent / fit_temporal for the reference-free estimate")
    raise ValueError(f"unknown reference {ref!r}")


def score(cells: pd.DataFrame, events: list[Event], reference_name: str = "documentary",
          specs: dict[str, SignalSpec] | None = None, truth: pd.Series | None = None,
          boot: int = 1000, max_far: float = 0.01, seed: int = 0):
    """Score every signal against one reference.

    Returns (per_entity, summary):
      per_entity  one row per (window, entity, signal): confusion counts, run
                  counts, median onset and recovery lags.
      summary     one row per (window, technique, network type, signal): rates
                  pooled over networks, cluster-bootstrap intervals, ROC AUC,
                  and the best recall at a false-alarm rate <= max_far.
    """
    rows = []
    roc_pool: dict[tuple, list] = {}
    for (win, entity), g in cells.groupby(["window", "entity"], sort=True):
        et = g["entity_type"].iloc[0]
        wide_g = states_wide(g)
        scores_g = states_wide(g, value="score")
        for sig in wide_g.columns:
            if specs is not None and specs[sig].role != "shutdown":
                continue
            ref = _reference_for(g, wide_g, reference_name, sig, events, et, truth, specs)
            pred = wide_g[sig].to_numpy(dtype=float)
            c = metrics.confusion(pred, ref)
            lg = metrics.lags(pred, ref)
            unc = lg[~lg["recovery_censored"]] if len(lg) else lg
            rows.append({"window": win, "entity": entity, "entity_type": et, "signal": sig,
                         "reference": reference_name, **c,
                         "n_runs": len(lg), "n_runs_detected": int(lg["detected"].sum()) if len(lg) else 0,
                         "onset_lag_med_h": float(lg["onset_lag_h"].median()) if len(lg) else np.nan,
                         # recoveries that never happened (no return to normal before the next
                         # run or the search limit) are counted, not averaged in
                         "recovery_lag_med_h": float(unc["recovery_lag_h"].median()) if len(unc) else np.nan,
                         "n_recovery_censored": int(lg["recovery_censored"].sum()) if len(lg) else 0,
                         **metrics.range_pr(pred, ref, alpha=0.0, bias="front")})
            key = (win, et, sig)
            roc_pool.setdefault(key, []).append((scores_g[sig].to_numpy(dtype=float), ref))
    per_entity = pd.DataFrame(rows)
    if per_entity.empty:
        return per_entity, per_entity
    tech = {ev.id: ev.technique for ev in events}
    per_entity["technique"] = per_entity["window"].map(tech)

    summ = []
    for (win, et, sig), g in per_entity.groupby(["window", "entity_type", "signal"], sort=True):
        c = {k: int(g[k].sum()) for k in ["tp", "fn", "fp", "tn", "n_ref_pos", "n_ref_neg", "n_pos_covered", "n_neg_covered"]}
        r = metrics.rates(c)
        ci = metrics.cluster_bootstrap(g, B=boot, seed=seed) if boot else {}
        sc = np.concatenate([a for a, _ in roc_pool[(win, et, sig)]])
        rf = np.concatenate([b for _, b in roc_pool[(win, et, sig)]])
        rc = metrics.roc(sc, rf)
        op = metrics.operating_point(rc, max_far)
        summ.append({"window": win, "technique": tech.get(win), "entity_type": et, "signal": sig,
                     "reference": reference_name, "n_entities": len(g), **c, **r, **ci,
                     "auc": rc.auc, f"recall_at_far{max_far:g}": op["recall"], "thr_at_op": op["threshold"],
                     "runs": int(g["n_runs"].sum()), "runs_detected": int(g["n_runs_detected"].sum()),
                     "onset_lag_med_h": float(g["onset_lag_med_h"].median()),
                     "recovery_lag_med_h": float(g["recovery_lag_med_h"].median()),
                     "n_recovery_censored": int(g["n_recovery_censored"].sum()),
                     "range_recall_front": float(g["range_recall"].mean()),
                     "range_precision_front": float(g["range_precision"].mean())})
    return per_entity, pd.DataFrame(summ)


@dataclass
class LatentFit:
    """Dawid-Skene result, P(disrupted) per item, the se/sp table and the dependence check."""
    result: latent.DSResult
    posterior: pd.Series
    table: pd.DataFrame
    dependence: pd.DataFrame


def _item_meta(sub: pd.DataFrame) -> pd.DataFrame:  # window, technique, type per (entity, hour)
    return sub.drop_duplicates(["entity", "ts"]).set_index(["entity", "ts"])[["window", "technique", "entity_type"]]


def fit_latent(cells: pd.DataFrame, specs: dict[str, SignalSpec] | None = None, stratify: str | None = "technique",
               level: str = "asn", min_raters: int = 3,
               prevalence_by: tuple[str, ...] | None = ("window", "entity_type")) -> LatentFit:
    """Dawid-Skene over (entity, hour) items.

    level='asn' uses the networks only; level='country' uses the country (where
    Google traffic lives). stratify='technique' gives each signal separate
    parameters per shutdown technique. prevalence_by gives each (window,
    network type) its own share of disrupted hours; without it the
    mobile-curfew group collapses (see latent.dawid_skene).
    """
    sub = cells[cells["entity"].str.startswith("asn:")] if level == "asn" else cells[cells["entity"].str.startswith("country:")]
    if specs is not None:
        sub = sub[sub["signal"].map(lambda s: specs[s].role == "shutdown")]
    W = states_wide(sub)
    meta = _item_meta(sub).reindex(W.index)
    if stratify:
        W = latent.expand_by_stratum(W, meta[stratify])
    groups = meta[list(prevalence_by)].astype(str).agg("|".join, axis=1) if prevalence_by else None
    res, post = latent.fit_frame(W, min_raters=min_raters, groups=groups)
    tab = res.table()
    if stratify:
        tab[["signal", "stratum"]] = tab["signal"].str.split("@", n=1, expand=True)
    kept = W.loc[post.index, res.signals]
    dep = latent.pairwise_dependence(kept.to_numpy(dtype=float), res.posterior, res.signals)
    return LatentFit(res, post, tab, dep)


def fit_temporal(cells: pd.DataFrame, specs: dict[str, SignalSpec] | None = None, stratify: str | None = "technique",
                 level: str = "asn", **kw):
    """HMM over hours, one sequence per (entity, window). Returns (HMMResult, P(disrupted) per hour)."""
    sub = cells[cells["entity"].str.startswith("asn:")] if level == "asn" else cells[cells["entity"].str.startswith("country:")]
    if specs is not None:
        sub = sub[sub["signal"].map(lambda s: specs[s].role == "shutdown")]
    W = states_wide(sub)
    meta = _item_meta(sub).reindex(W.index)
    if stratify:
        W = latent.expand_by_stratum(W, meta[stratify])
    W = W.loc[:, W.notna().any(axis=0)]
    win = meta["window"]
    seqs, keys = [], []
    for (entity, w), idx in W.groupby([W.index.get_level_values("entity"), win.to_numpy()]).groups.items():
        block = W.loc[idx].sort_index()
        ts = pd.DatetimeIndex(block.index.get_level_values("ts"))
        # a sequence has to be back-to-back hours; split wherever time jumps
        breaks = np.flatnonzero(np.asarray((ts[1:] - ts[:-1]) != pd.Timedelta(hours=1))) + 1
        for part in np.split(np.arange(len(block)), breaks):
            if len(part) < 2:
                continue
            seqs.append(block.iloc[part].to_numpy(dtype=float))
            keys.append(block.index[part])
    if not seqs:
        raise ValueError("no contiguous hourly sequences to fit")
    res = fit_hmm(seqs, list(W.columns), **kw)
    post = pd.concat([pd.Series(p, index=k) for p, k in zip(res.posteriors, keys)]).sort_index()
    return res, post


def truth_rates(cells: pd.DataFrame, truth: pd.Series, by=("technique", "signal")) -> pd.DataFrame:
    """Sensitivity/specificity against known truth. Only for the synthetic data."""
    t = truth.rename("truth")
    m = cells.join(t, on=["entity", "ts"])
    m = m[m["state"].notna() & m["truth"].notna()]
    out = m.groupby(list(by)).apply(lambda g: pd.Series({
        "true_se": float(((g.state == 1) & (g.truth == 1)).sum() / max((g.truth == 1).sum(), 1)),
        "true_sp": float(((g.state == 0) & (g.truth == 0)).sum() / max((g.truth == 0).sum(), 1)),
        "n": len(g)}), include_groups=False)
    return out.reset_index()
