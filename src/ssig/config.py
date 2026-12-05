"""Load and check the YAML config: events, networks (ASNs), signal settings."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@dataclass(frozen=True)
class Event:
    """One shutdown event from events.yaml."""
    id: str
    name: str
    start: pd.Timestamp
    end: pd.Timestamp  # exclusive: the event ends right before this
    scope: str  # who it targets: national | mobile | fixed
    technique: str
    daily_window_utc: Optional[tuple[str, str]] = None
    sources: tuple[str, ...] = ()
    notes: str = ""
    verify: str = ""
    daily_window_tz: str = "UTC"  # which clock daily_window_utc is read on (E2 uses Asia/Tehran)

    def applies_to(self, entity_type: str) -> bool:
        """Is this event aimed at networks of this type?

        The country counts for every event: a mobile-only curfew still partly
        disrupts the country as a whole.
        """
        if self.scope == "national" or entity_type == "country":
            return True
        if self.scope == "mobile":
            return entity_type == "mobile"
        if self.scope == "fixed":
            return entity_type in ("fixed", "fixed_wireless")
        raise ValueError(f"unknown scope {self.scope!r} in event {self.id}")


@dataclass(frozen=True)
class SignalSpec:
    """How to read one signal: direction, threshold, visibility floor
    (min_baseline), how to aggregate to hours, and whether it's scored
    (role: shutdown) or only reported (role: context)."""
    name: str
    source: str
    direction: str  # down = drops in a shutdown, up = rises
    threshold: float
    min_baseline: float
    agg: str = "mean"
    entity_level: str = "asn"
    role: str = "shutdown"
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.direction not in ("down", "up"):
            raise ValueError(f"{self.name}: direction must be 'down' or 'up'")
        if self.agg not in ("mean", "sum", "min", "max", "median"):
            raise ValueError(f"{self.name}: unsupported agg {self.agg!r}")


def _ts(x) -> pd.Timestamp:  # parse a time and make sure it's UTC
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def load_events(path: Path | str | None = None,
                envelope: str = "main") -> list[Event]:
    """Events from events.yaml. Fails if an event ends before it starts.

    envelope='robustness' takes each event's robustness_envelope where it
    has one (E3's Milestone III dates), so the old results stay
    reproducible."""
    if envelope not in ("main", "robustness"):
        raise ValueError(f"unknown envelope {envelope!r}")
    path = Path(path) if path else DEFAULT_CONFIG_DIR / "events.yaml"
    raw = yaml.safe_load(Path(path).read_text())
    out = []
    for e in raw["events"]:
        win = e.get("daily_window_utc")
        span = e
        if envelope == "robustness" and e.get("robustness_envelope"):
            span = e["robustness_envelope"]
        out.append(Event(
            id=e["id"], name=e.get("name", e["id"]),
            start=_ts(span["start"]), end=_ts(span["end"]),
            scope=e.get("scope", "national"), technique=e.get("technique", "unknown"),
            daily_window_utc=tuple(win) if win else None,
            sources=tuple(e.get("sources", [])),
            notes=(e.get("notes") or "").strip(), verify=(e.get("verify") or "").strip(),
            daily_window_tz=e.get("daily_window_tz", "UTC"),
        ))
        if out[-1].end <= out[-1].start:
            raise ValueError(f"event {e['id']}: end must be after start")
    return out


def load_asns(path: Path | str | None = None) -> pd.DataFrame:
    """Networks as a table (entity, asn, name, type), plus a row for the country."""
    path = Path(path) if path else DEFAULT_CONFIG_DIR / "asns.yaml"
    raw = yaml.safe_load(Path(path).read_text())
    rows = [{"entity": f"asn:{a['asn']}", "asn": int(a["asn"]), "name": a.get("name", ""),
             "type": a.get("type", "unknown")} for a in raw["asns"]]
    cc = raw.get("country", "IR")
    rows.append({"entity": f"country:{cc}", "asn": None, "name": cc, "type": "country"})
    return pd.DataFrame(rows)


def country_code(asns: pd.DataFrame) -> str:
    """The two-letter country code from the country row of load_asns, so the
    collectors pull whatever country asns.yaml names instead of always Iran."""
    ent = asns.loc[asns["type"] == "country", "entity"]
    if len(ent) != 1:
        raise ValueError("asns table needs exactly one country row")
    return ent.iloc[0].split(":", 1)[1]


def load_signals(path: Path | str | None = None) -> dict[str, SignalSpec]:
    """Signal settings from signals.yaml; any extra keys go into 'extra'."""
    path = Path(path) if path else DEFAULT_CONFIG_DIR / "signals.yaml"
    raw = yaml.safe_load(Path(path).read_text())
    known = {"source", "direction", "threshold", "min_baseline", "agg", "entity_level", "role"}
    specs = {}
    for name, s in raw["signals"].items():
        specs[name] = SignalSpec(
            name=name, source=s["source"], direction=s["direction"],
            threshold=float(s["threshold"]), min_baseline=float(s["min_baseline"]),
            agg=s.get("agg", "mean"), entity_level=s.get("entity_level", "asn"),
            role=s.get("role", "shutdown"),
            extra={k: v for k, v in s.items() if k not in known},
        )
    return specs
