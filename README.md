# ssig: scoring public Internet-shutdown signals per network, per hour

Code for my CS8803-O23 project *Evaluating Public Internet-Shutdown Signals: A Per-Network, Hourly Study of Iran, 2019–2026*. It puts the public shutdown signals (IODA BGP, active probing, telescope and Google traffic; Cloudflare Radar; OONI; Tor; RIPEstat; Censored Planet) on one grid of **network × UTC hour**, scores each one against several imperfect references, and estimates each signal's error rates with latent-class models that don't need any ground truth.

The pulled data and the API cache are not in this repository. The collectors rebuild them from the public APIs (see Install and Reproducing below); Cloudflare needs a free token.

## Status (Dec 2026, final)

| Part | State |
|---|---|
| Baselines, states, metrics, references, Dawid–Skene, HMM, change points, figures, report | Written and unit-tested. The synthetic end-to-end run passes all 8 built-in checks. A code review checked the EM, forward-backward and ROC math against brute force and sklearn and found 8 bugs, all fixed with regression tests (`tests/test_regressions.py`). |
| `ssig run` (real data) | Run on IODA, OONI, RIPEstat and Tor for all five events (final paper results) |
| Telescope visibility | Fixed 20-IP floor by default; quiet-week rule as an option (`--visibility quiet`) |
| Planted-outage test | `scripts/planted_outage.py`: E4-deep outages planted into real quiet weeks, scored against the known truth |
| IODA, OONI, RIPEstat, Tor collectors | Pulled live for all five events. IODA serves no BGP, probing or telescope data for 2019 |
| Cloudflare collector | Handles Radar's limits (no data before Dec 27, 2021; hourly data only over short ranges) and blackouts inside a split's overlap. Still can't stitch across the 86-day E5 blackout, so Cloudflare isn't in the results (see below) |
| Censored Planet | Loader for a CSV export only; the BigQuery query isn't written |
| ACLED (war confound) | Not started |

## Scripts

- `scripts/smoke_live.py`: five live API calls, printed compactly, to check reply shapes before a long pull.
- `scripts/e4_first_look.py`: the E4 ratio strip and recovery plot (Milestone I; final paper Figure 3).
- `scripts/m2_figures.py`: country-level state strips (Figure 6), the E2 curfew heat maps (Figure 7), the onset/recovery table (`m2_timing.csv`) and the rows of the results table (Table 4). Envelopes come from `config/events.yaml`; `M2_ENVELOPE=robustness` uses the old E3 dates.
- `scripts/m3_extra.py`: RIPEstat vs IODA BGP, the ROC-area figure (Figure 4), the latent-class figure with the merged refit (Figure 5) and the dependence table.
- `scripts/visibility_compare.py`: the telescope under the fixed floor and the quiet-week rule, and the H3 recovery gaps per network.
- `scripts/planted_outage.py`: the planted-outage test (Table 6, Figure 8).
- `scripts/final_tables.py`: the LaTeX rows of Tables 5 and 6, straight from the result CSVs.

## Install

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
python -m unittest discover -s tests -v      # 67 tests, ~15 s
python -m ssig synth-demo --out results/synth
```

If you skip `pip install -e .`, put `PYTHONPATH=src` in front of commands. Run commands from this folder (the default config is read from `./config`). Checked from a fresh venv with Python 3.11, pandas 3.1 and numpy 2.4: all tests pass and the final run matches the paper's numbers exactly.

## How it fits together

```code
collect/*.py   API -> cached raw JSON (data/raw) -> obs rows (entity, ts, signal, value)
grid.py        obs -> hourly UTC grid; event envelopes; analysis windows
baseline.py    value -> baseline -> score -> state (1 disrupted / 0 normal / NaN missing)
reference.py   documentary | one signal (e.g. Cloudflare) | leave-one-out consensus
metrics.py     recall, false-alarm rate, coverage, kappa/PABAK, onset & recovery lag,
               range-based P/R (Tatbul 2018), ROC, cluster & block bootstrap
latent.py      Dawid–Skene latent-class model (MAP-EM), strata, group prevalence,
               cluster bootstrap, dependence check
hmm.py         two-state HMM over hours (Dawid–Skene with memory)
changepoint.py PELT change points (threshold-free timing)
pipeline.py    build_cells -> score -> fit_latent / fit_temporal
plots.py       state strips, ROC, latent-estimate dot plots
report.py      markdown report with the table behind every figure
synth.py       synthetic Iran-like data with known truth
cli.py         `python -m ssig synth-demo | collect | run`
```

Design choices:

1. **Missing isn't normal.** A signal with no data, or below its visibility floor (`min_baseline`), sits out. Recall is computed where it said something; `coverage_pos` says how often it said anything at all. "BGP said fine" and "probing couldn't see the network" are different findings.
2. **The baseline skips event weeks and runs on the Tehran clock.** It's the same local hour of the week over the previous 4 clean weeks. Without the skip, the 86-day E5 blackout becomes its own baseline after a month. Iran dropped daylight saving on Sep 21, 2022, inside E2, so a plain UTC lag would knock the daily cycle out of line for the rest of that event.
3. **No signal scores itself.** The Cloudflare reference isn't used to score Cloudflare, and the consensus reference is leave-one-out.
4. **Intervals resample networks, not hours.** Hours inside one network move together.
5. **The latent model gets per-technique parameters and per-(window, network type) prevalence.** With one shared prevalence, Dawid–Skene collapses on rare targeted events. The synthetic mobile curfews show it: every signal's sensitivity came out 0.1–0.5 instead of about 1.0. With per-group prevalence, or with the HMM, it recovers.

## Running it on real data

```bash
# Pull every event per source in one go: running a source again for a single
# event overwrites data/obs/<source>.csv.gz. Everything is cached in data/raw,
# so an interrupted pull resumes for free. IODA takes 1-2 hours.
python -m ssig collect --source ioda
python -m ssig collect --source ooni
python -m ssig collect --source ripestat
python -m ssig collect --source tor
export CLOUDFLARE_API_TOKEN=...            # free token with Radar read access; never in a file
python -m ssig collect --source cloudflare --obs data/obs_cloudflare_partial   # see the Cloudflare note
```

The data isn't in the repository. Pass its folders explicitly (`--obs`, `--raw`); scratch results go to `results/`, which git ignores.

## Reproducing the final paper

Every figure and table in the final paper comes from these commands (about 4 minutes in all). `<obs>` is the folder with `ioda`, `ooni`, `ripestat` and `tor` CSVs.

```bash
# main run (E3 = Jun 18-25): Table 4, Figures 4-7, latent and timing tables
python -m ssig run --obs <obs> --out results/final --reference documentary consensus --boot 200 --latent-boot 20
python scripts/m2_figures.py --cells results/final/cells.csv.gz --out results/final/m2
python scripts/m3_extra.py --cells results/final/cells.csv.gz --summary results/final/summary_documentary.csv --out results/final/m3

# E3 robustness check (the old Jun 13-26 envelope); reproduces Milestone III exactly
python -m ssig --envelope robustness run --obs <obs> --out results/e3wide --reference documentary consensus --boot 200 --latent-boot 20
M2_ENVELOPE=robustness python scripts/m2_figures.py --cells results/e3wide/cells.csv.gz --out results/e3wide/m2

# telescope: fixed floor vs quiet-week rule (Table 5, H3 per network)
python -m ssig run --obs <obs> --out results/final_quiet --reference documentary consensus --boot 200 --latent-boot 20 --visibility quiet
python scripts/visibility_compare.py --floor results/final --quiet results/final_quiet --out results/final_quiet/compare

# planted outages (Table 6, Figure 8)
python scripts/planted_outage.py --obs <obs> --out results/final_planted
python scripts/planted_outage.py --obs <obs> --out results/final_planted_quiet --visibility quiet

# LaTeX rows for Tables 5 and 6
python scripts/final_tables.py --telescope results/final_quiet/compare/telescope_floor_vs_quiet.csv \
    --planted results/final_planted/planted_summary.csv \
    --planted-quiet results/final_planted_quiet/planted_summary.csv --out results/final/tables
```

| Paper | File |
|---|---|
| Figure 3 | `scripts/e4_first_look.py` (Milestone I) |
| Table 4 | `results/final/m2/table_rows.tex` |
| Figure 4 | `results/final/m3/fig_m3_auc.png` |
| Figure 5 | `results/final/m3/fig_m3_latent.png` |
| Figure 6, Figure 7 | `results/final/m2/fig_m2_country.png`, `fig_m2_e2.png` |
| Table 5 | `results/final/tables/telescope_rows.tex` |
| Table 6, Figure 8 | `results/final/tables/planted_rows.tex`, `results/final_planted/fig_planted.png` |
| Figure 2 (synthetic) | `python -m ssig synth-demo --out results/synth` |

Rerunning the commands above rebuilds the result CSVs behind the text.

Notes from the live pulls:

- IODA returns empty data for bgp, ping-slash24 and merit-nt for all of 2019, including the E1 week. Only Google traffic (`gtr`) is there for 2019. IODA doesn't serve the UCSD telescope (`ucsd-nt`), and Merit starts in 2022.
- IODA's `gtr` carries several Google products; I keep `WEB_SEARCH` only.
- Telescope nulls mean "no packets" or "telescope down"; the US control series tells them apart.
- OONI only allows hourly grain over 7-day windows, so it's pulled week by week.
- Cloudflare's MIN0_MAX normalisation is per request, so pieces always go through `stitch`. Only overlap hours above 1% of each piece's max count, because inside a blackout the values are scaled noise. When an overlap falls inside a blackout, `stitch_extend` asks again with a longer overlap, then tries one daily request as a common scale.
- Cloudflare status: that fixed the E4 case (Irancell, Jan 12-14, 2026) but not E5. The 86-day blackout is longer than any hourly range Radar serves, and the daily request over the whole window was refused too ("increase to one week aggregation interval"), so 11 of the 16 series stop on March 14, 2026 (Pars Online, AS16322, on January 29; IPM, AS6736, on March 28). Only the three transit networks stitch through E5. The partial pull goes to its own folder so `ssig run` on `data/obs` doesn't pick it up; Cloudflare is not in the paper's results.

## Config

- `config/events.yaml`: event envelopes (UTC), scope (national/mobile), technique, sources, and a `verify:` note per event. E2's daily curfew window (16:00–24:00 Tehran) comes from the OONI 2022 report. E3 runs Jun 18 13:00 to Jun 25 11:00 UTC (Niere et al.); its old war-period envelope is kept as `robustness_envelope` and used with `ssig --envelope robustness`.
- `config/asns.yaml`: networks and their type (mobile/fixed/transit/...), and the `country` code the collectors pull (IODA, OONI, Cloudflare and Tor all use it). Holder names checked against RIPEstat. To study another country, change `country`, replace the network list, and pass the new file with `--asns-file`; events go in a copy of `events.yaml` passed with `--events-file`.
- `config/signals.yaml`: per-signal direction, default threshold (IODA's own alert thresholds where they exist), visibility floor, aggregation, and role (`shutdown` = scored, `context` = reported only).

## Ethics

Public, already-collected data only.

## License

MIT, see `LICENSE`. If you use the collectors or the scoring code, please cite the paper above.
