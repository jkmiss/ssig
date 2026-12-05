"""Writes report.md: every table behind every figure, in one file."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """A DataFrame as a markdown table, numbers rounded."""
    if df.empty:
        return "_(empty)_\n"
    cols = list(df.columns)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


SUMMARY_COLS = ["window", "technique", "entity_type", "signal", "n_entities", "n_ref_pos", "coverage_pos",
                "recall", "recall_lo", "recall_hi", "far", "far_lo", "far_hi", "auc", "recall_at_far0.01",
                "onset_lag_med_h", "recovery_lag_med_h", "pabak", "kappa"]


def write(out_dir: str | Path, summaries: dict[str, pd.DataFrame], latent_table: pd.DataFrame | None = None,
          latent_ci: pd.DataFrame | None = None, hmm_table: pd.DataFrame | None = None,
          dependence: pd.DataFrame | None = None, figures: list[str] | None = None,
          notes: list[str] | None = None, title: str = "Shutdown signal scoring report") -> Path:
    """Write report.md with the summaries, latent and HMM tables, the
    dependence check, figures and notes. Returns the path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts = [f"# {title}\n"]
    if notes:
        parts.append("\n".join(f"- {n}" for n in notes) + "\n")
    parts.append("""
How to read this: one row per (event window, network type, signal).
'recall' and 'far' use only hours where both the signal and the reference
have a value; 'coverage_pos' is the share of reference-disrupted hours where
the signal had a value at all (low coverage = the signal is blind there, not
wrong). '_lo/_hi' are 95% cluster-bootstrap intervals over networks. Lags are
medians over disruption runs, in hours; negative recovery lag = the signal
said "restored" before the reference did.
""")
    for ref, s in summaries.items():
        cols = [c for c in SUMMARY_COLS if c in s.columns]
        parts.append(f"\n## Reference: '{ref}'\n\n")
        parts.append(md_table(s[cols]))
    if latent_table is not None:
        parts.append("\n## Latent-class (Dawid-Skene) estimates\n\n")
        t = latent_table.copy()
        if latent_ci is not None and not latent_ci.empty:
            key = t["signal"] + ("@" + t["stratum"] if "stratum" in t else "")
            t = t.assign(_k=key).merge(latent_ci.rename(columns={"signal": "_k"}), on="_k", how="left").drop(columns="_k")
        parts.append(md_table(t))
    if hmm_table is not None:
        parts.append("\n## Hidden Markov model estimates\n\n")
        parts.append(md_table(hmm_table))
    if dependence is not None and not dependence.empty:
        d = dependence.dropna(subset=["corr"]).copy()
        d["abs"] = d["corr"].abs()
        parts.append("\n## Conditional dependence check (largest |corr| within a latent class)\n\n")
        parts.append("Conditional independence is the model's key assumption. Large values here mean two "
                     "signals share a failure mode and their estimates should be read with care.\n\n")
        parts.append(md_table(d.sort_values("abs", ascending=False).drop(columns="abs").head(15)))
    if figures:
        parts.append("\n## Figures\n\n" + "\n".join(f"![{Path(f).stem}]({Path(f).name})" for f in figures) + "\n")
    path = out / "report.md"
    path.write_text("".join(parts))
    return path
