# Peaky — Pipeline index ("how the numbers are transformed")

This is the index to Peaky's **per-module deep-dives** — one doc per pipeline
module, each tracing *inputs → stages (with the exact constants/thresholds) →
outputs → gotchas* for that module. Read them in the order below to follow a
number from a Mascope peak all the way to a figure.

For the design and the one-ledger model see [`ARCHITECTURE.md`](ARCHITECTURE.md);
for what assignment *produces* (for a scientist) see [`ASSIGNMENT.md`](ASSIGNMENT.md);
for where every artifact lands see [`OUTPUTS.md`](OUTPUTS.md).

```
INGEST       Mascope  → peak / score DataFrames     DATA_IO · SCORING
CHEMISTRY    m/z      → candidate neutral formulas  CHEMISTRY · ISOTOPES · REAGENTS
ASSIGNMENT   candidates → committed formulas        ASSIGNMENT (+ ASSIGNMENT_DETAIL)
BATCH        many samples → one merged ledger       SAMPLING · MERGE · TIMESERIES
CLUSTERING   time series → co-varying families      CLUSTERING
REPORTING    ledger → figures + PDF                 VANKREVELEN · GKA · QC_AND_REPORT
```

---

## 1. Ingest — Mascope → DataFrames

| doc | module | transform |
| --- | --- | --- |
| [`DATA_IO.md`](DATA_IO.md) | `io/io_mascope.py` | the only Mascope I/O: pull + cache peaks / batch time series, detect adducts, estimate offset, flatten the score tree; fetch one sample's MS2 payloads |
| [`SCORING.md`](SCORING.md) | `io/local_scoring.py` | in-process IsoSpec + `score_pattern_v2` — a candidate `(neutral × adduct)` → a 0–1 match score at the sample's own mass width (default backend; `PEAKY_LOCAL_SCORING`) |

## 2. Chemistry — m/z → candidate formulas

| doc | module | transform |
| --- | --- | --- |
| [`CHEMISTRY.md`](CHEMISTRY.md) | `chem/chemistry.py` | exact masses, integer-DBE / Senior / oxygen-cap gates, the valence-legal formula grid, the complexity penalty |
| [`ISOTOPES.md`](ISOTOPES.md) | `chem/isotopes.py` | isotopologue-envelope prediction + the prescan that caps the grid's carbon from 13C satellites |
| [`REAGENTS.md`](REAGENTS.md) | `chem/reagents.py` + `chem/profiles.py` | the reagent profile (the single mode switch) + the labeled reagent-ion cluster library |
| [`MS2.md`](MS2.md) | `ms2/subformula.py` + `ms2/sources.py` + `ms2/scans.py` + `ms2/readings.py`, `attribute.py`, `breakdown.py`, `replicates.py`, `channels.py`, `arbitrate.py`, `analyze.py` | MS2 peak m/z → sub-formulas of every isolation-window ion whose neutral loss splits into ≤ `k_max` (3) molecules; a composition test, pure arithmetic (no Mascope I/O). Its input: Mascope's MS2 endpoints → energy-resolved spectra / parents / MS1-window tables (`peaky ms2 list \| extract`, §10); per scan (§12, `ms2/scans.py`): the scans behind each server spectrum (`ms2 extract --per-scan`), or a raw file's MS2 rebuilt from its per-scan trailers and centroids (`ms2 extract --file`; `ms2 files` lists an instrument's raw files). Its output across energies (`peaky ms2 analyze`, §11, offline): readings per energy (a fourth loss piece only on a ladder), survival curves and E50 per window ion, fragment onsets and attributions; with the per-scan tables, the scan-to-scan spread of every curve and a bootstrap interval of every E50 (`ms2/replicates.py`); Orbitrap harmonic ghosts read as no formula; given each ion's adduct, its products' channels (reagent ion / reagent loss / monomer shedding / skeletal) and a heuristic binding class per ion, adduct / cluster / covalent (`ms2/channels.py`, §11.13); rival formulas of one precursor read once each, against decoys, and the one its products support named (`ms2/arbitrate.py`, §11.14); the MS2 facts the evidence scale reads -- the ion, the reagent release, a class loss above its own mass decoys (`ms2/levelfacts.py`, EVIDENCE_LEVELS §7.4) |

## 3. Assignment — candidates → committed formulas

*Already documented — not duplicated here.*

| doc | module | transform |
| --- | --- | --- |
| [`ASSIGNMENT.md`](ASSIGNMENT.md) | `assignment/*` | what assignment does + what the results mean (for a scientist) |
| [`ASSIGNMENT_DETAIL.md`](ASSIGNMENT_DETAIL.md) | `assignment/*` | the full pass-by-pass internals (arbitration, tiers, cleanup, degeneracy) |
| [`EVIDENCE_LEVELS.md`](EVIDENCE_LEVELS.md) | `assignment/evidence.py` | what the evidence behind a committed formula is worth on the evidence scale (2c / 3b / 3c / 4a / 4b / 4c / 5a / 5b, the reagent and NA buckets, beside the tier) and the claim that level supports (identified / neutral / ion / tentative) |

## 4. Batch — many samples → one merged ledger

| doc | module | transform |
| --- | --- | --- |
| [`SAMPLING.md`](SAMPLING.md) | `batch/sampling.py` | which real samples get assigned: greedy presence set-cover over the batch's m/z bins with a marginal-gain stop |
| [`MERGE.md`](MERGE.md) | `batch/assign_batch.py` | assign each rep file, then offset-aware m/z merge + the file-to-file jitter accounting |
| [`TIMESERIES.md`](TIMESERIES.md) | `batch/timeseries.py` | the samples × m/z-bin matrix, reagent-normalised variability, and TS disposition |
| [`MASS_AXIS.md`](MASS_AXIS.md) | `batch/assign_batch.py` (`measure_axis`) + `batch/axislock.py` + `batch/axisframe.py` + `batch/massqc.py` | the batch's m/z axis before assignment: the calibration's band steps from each sample's served axis fingerprint (`--axis-fingerprints`), the lock model fitted on the step-free series, the reference-ion wave as the fallback; gated, recorded, reversible |

## 5. Clustering — time series → co-varying families

| doc | module | transform |
| --- | --- | --- |
| [`CLUSTERING.md`](CLUSTERING.md) | `batch/clustering.py` + `batch/cluster.py` | per-channel traces → log-shape correlation → complete-linkage families (changing / changers / flat) |

## 6. Reporting — ledger → figures + PDF

| doc | module | transform |
| --- | --- | --- |
| [`VANKREVELEN.md`](VANKREVELEN.md) | `reporting/analyte_viz.py` | the analyte table + H/C–O/C Van Krevelen + per-ion/compound RAW time traces |
| [`GKA.md`](GKA.md) | `reporting/gka_figure.py` + `assignment/series_gka.py` + `series_detect.py` | Kendrick/GKA series: anchor propagation, decoy-controlled detection, the KMD figure |
| [`QC_AND_REPORT.md`](QC_AND_REPORT.md) | `reporting/qc_figure.py` + `reporting/pdf_report.py` | the mass-defect/mass-error QC figure + the iterable A4 PDF assembly |
