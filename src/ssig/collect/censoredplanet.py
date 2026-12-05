"""Censored Planet, as a negative control for shutdowns.

Why it's here: I expect Censored Planet to miss hour-scale shutdowns. This is
an expected pattern, not a hypothesis (the M1 hypotheses are H1-H4). Its
scans run twice a week for Hyperquack/Quack/Satellite and weekly for Augur
(Raman et al., CCS 2020), and Tsai et al. (NDSS 2024) say it "is not equipped
to measure" blackouts. During a blackout its measurements should fail their
control tests and get filtered out (Sundara Raman et al., FOCI 2023: "Any
measurements where the control measurement failed are not marked as
censorship"). So the signal I can build is the share of measurements to
Iranian vantage points that fail controls, per ASN per scan day.

Data access is NOT wired up yet. Censored Planet publishes raw scans and
processed BigQuery tables; check https://docs.censoredplanet.org for the
current dataset and table names before writing the query (they've changed
between pipeline versions). Export a CSV with these columns and load it with
`load_export`:
    date               scan date (UTC, YYYY-MM-DD)
    asn                vantage point's ASN
    n_measurements     measurements to vantage points in that ASN
    n_control_failed   of those, how many failed the control measurement"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_export(path: str, country: str = "IR") -> pd.DataFrame:
    """CSV export -> two signals per ASN-day: cp_valid_volume (measurements
    that passed controls) and cp_control_fail (share that failed)."""
    df = pd.read_csv(path)
    need = {"date", "asn", "n_measurements", "n_control_failed"}
    if not need.issubset(df.columns):
        raise ValueError(f"Censored Planet export needs columns {sorted(need)}")
    ts = pd.to_datetime(df["date"], utc=True)
    n = pd.to_numeric(df["n_measurements"], errors="coerce")
    f = pd.to_numeric(df["n_control_failed"], errors="coerce")
    valid = (n - f).clip(lower=0)
    rate = np.where(n > 0, f / n, np.nan)
    ent = df["asn"].map(lambda a: f"asn:{int(a)}")
    return pd.concat([
        pd.DataFrame({"entity": ent, "ts": ts, "signal": "cp_valid_volume", "value": valid.astype(float)}),
        pd.DataFrame({"entity": ent, "ts": ts, "signal": "cp_control_fail", "value": rate.astype(float)}),
    ], ignore_index=True)
