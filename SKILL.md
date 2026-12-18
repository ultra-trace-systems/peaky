---
name: mascope-peak-assign
description: >-
  Multi-pass chemical-formula assignment for high-resolution mass-spec peaks
  stored in Mascope. Use when a user asks to assign formulas, annotate a
  spectrum, identify compounds, build a target list, or explain unassigned /
  contaminant / homolog peaks for a Mascope sample_id. SDK-native, runs locally
  via the Bash tool / `peaky` CLI; defers all mass + isotope scoring to Mascope's
  match_compounds; produces an 11-sheet tiered Excel (Assigned / Candidates /
  below-assignability) with commentary, close alternatives, per-isotopologue
  scores, a peak-ownership audit, and an interactive rotating-GKA widget. Also runs
  a BATCH pipeline (a greedy presence set-cover picks the samples that together
  hold the batch's m/z bins, assigned and merged), time-series correlation
  clustering, a full Van Krevelen, and a standard iterable PDF assignment
  report. Can also PUBLISH a finished ledger
  back into Mascope as a first-class assignment run, so a peaky run sits beside
  the in-app engine's on the same sample and the two can be compared where they
  disagree. Triggers: "assign formulas", "peak
  assignment", "what's in sample X", "annotate spectrum", "unassigned peaks",
  "Kendrick / GKA", "homologous series", "CIMS", "HOM", "PFAS / contaminants",
  "assign a batch", "Van Krevelen", "cluster figures", "PDF report",
  "publish to Mascope", "import the ledger", "compare peaky with Mascope".
---

# Mascope multi-pass peak assignment

> This skill is **Peaky** (`import peaky`, CLI `peaky`); the skill id stays
> `mascope-peak-assign` for back-compat. See `README.md` / `docs/ARCHITECTURE.md`.

A reproducible, test-driven, SDK-native pipeline. **All heavy work runs on the
host Python** (which has `mascope-sdk`) via the **Bash tool / `peaky` CLI** (a
shell MCP only if your Claude runs sandboxed); the `mascope__*` MCP is never used
to transport peak tables through context. (Outside Claude, just run the `peaky`
CLI in a terminal.)

Canonical home and iteration repo: `~/.claude/skills/mascope-peak-assign/`.

## Operating principle

Division of labor is the core design decision:

- **Mascope is the scoring oracle.** Its isotope-scored maths runs **in-process by
  default** via `mascope_tools` (`local_scoring.py`; IsoSpec + `score_pattern_v2`),
  with the network `match_compounds` as an opt-in fallback (`PEAKY_LOCAL_SCORING=0`).
  Either way we get, per candidate ion, a per-isotopologue verdict (each
  isotopologue's `match_score` + the attributed `sample_peak_id`). We never invent a
  match score; we hand it candidate neutral formulas and read its verdict.
- **We own candidate generation, chemistry plausibility, series logic, and
  arbitration** — i.e. _which_ formulas are worth asking about and _which_
  answer wins each peak.

State lives in one mutable **ledger DataFrame** (one row per physical peak).
Passes are functions ledger→ledger; they fill and annotate, never drop rows. The
ledger's commit API enforces structural invariants so no pass can corrupt it.

## Pre-flight

1. Run on the host Python via the Bash tool / `peaky` CLI (host has `mascope-sdk`),
   not a sandboxed shell. **First-time setup from a fresh clone:** `pip install -e .`
   then **`peaky setup`** — that one command creates the workspace `.env` + `output/`,
   verifies the install (and the connection if creds are set), and prints the layout
   + next steps. Re-run `peaky setup` any time to re-check.
2. Creds: edit the repo-root `.env` (or `~/.mascope/.env`) with `MASCOPE_URL` +
   `MASCOPE_ACCESS_TOKEN` (auto-loaded; or `--env` / `$MASCOPE_ENV`). Batch outputs
   default to the workspace `output/` (`$PEAKY_OUTPUT_DIR`, set by `peaky setup`)
   else `~/peaky-output`; override per run with `peaky batch --out-dir ...`.
3. Pick `--reagent` (forces analyte channels) and/or `--context` for the sample.

## Running

Discover data, then assign — one sample, or a whole batch (the `peaky` console
command; `mascope-assign` is a back-compat alias, `python3 -m peaky …` equivalent):

```bash
peaky list datasets
peaky list samples --batch "<batch>" --dataset "<workspace>"

# one sample
peaky assign --sample-id <ID> --reagent <Br|Ur|NO3|NO3_15N|I|EasyIC|LUMO_neg|NH4_15N|NH4_14N|PAm|auto> \
    [--height-cutoff-x-edge 2.5] [--ts-batch "<batch>" --occurrence-min auto] \
    --output-dir ~/peaky-output/<name>

# a whole batch (assign subset -> merge -> cluster -> Van Krevelen -> PDF report)
peaky batch --batch "<batch>" --dataset "<workspace>" --reagent <Br|Ur|...> \
    [--k-max 30 --k-min 6 --min-gain 0.005] [--occurrence-min auto] \
    [--no-residual | --bright-sn 5 --residual-min-cps N --residual-k-max N] [--slice-above 60 --slice-min 30] \
    --out-dir ~/peaky-output

# a TOF batch: measure the axis first, then roll the centres (trace-first: EXPERIMENTAL)
peaky mass-qc --batch "<batch>" --dataset "<workspace>" --reagent <NO3|NO3_15N|Br> [--ts <ts.parquet>]
peaky batch ... --rolling-centre                      # adaptive centre + per-trace stamp window
peaky batch ... --tof-flag-mz 350                     # TOF: the m/z where the mass-only flag says "saturated"
peaky batch ... --trace-first --resolving-power 6500  # EXPERIMENTAL: one synthetic sample of centred traces
peaky batch ... --tier-calibration cal.json           # small window no file / batch pool calibrates: lend a json (`peaky calibration pool <run dirs> --out cal.json`; `peaky relevel <run> --tier-calibration cal.json --out <dir>` offline, levels only: no tier stage)

# MANY same-chemistry batches -> ONE unified ledger + whole-pool + per-group reports
peaky pool --batches "<regex over batch names>" --dataset "<workspace>" \
    --reagent <Br|Ur|NO3_15N|...> [--k-max 30] [--group-by sample_batch_name]

# regenerate figures + PDF of an existing run, offline (no assignment, no network)
peaky report --run-dir <run-folder> --reagent <Br|Ur|...> --ts <ts.parquet>

# publish a finished ledger back into Mascope as an assignment run
# (--dry-run translates + validates offline and sends nothing)
peaky publish <run-folder>/<sample>_<stamp>_ledger.csv --dry-run
peaky publish <run-folder>/<sample>_<stamp>_ledger.csv

# MS2 (Mascope >= 1.8, read-only): list what each sample holds, then extract
# energy-resolved spectra + parents + isolation-window tables (docs/MS2.md §10)
peaky ms2 list --batch "<batch>" --dataset "<workspace>"   # or --sample-id <ID...>
peaky ms2 extract --sample-id <ID...> [--iso-width 0.4]    # -> <out-dir>/ms2/<ID>/
peaky ms2 extract --sample-id <ID> --per-scan              # + ms2_scans.csv, ms2_scan_peaks.parquet
# a raw file the server cannot read (garbled tMS2 filters; listed '+-' / needs_chemistry):
# find it, then rebuild its MS2 from the per-scan trailers + centroids (docs/MS2.md §12)
peaky ms2 files --instrument <NAME> --since <ISO> [--until <ISO>] --check   # times in UTC
peaky ms2 extract --file <FILE_ID> --inclusion-list <list.csv> --polarity <+|->
# offline, no credentials: readings per energy, breakdown curves + E50, fragment
# onsets + attributions for the NAMED window ions (docs/MS2.md §11); a fourth loss
# piece only on a ladder (--no-ladder-k4 = strict 3, --k-max K = ungated)
peaky ms2 analyze --run-dir <out-dir>/ms2/<ID> --ion MZ=FORMULA [--ion ...] [--iso-width 0.4]
# a --file folder's m/z axis offset is read from its manifest (--mass-offset-ppm replaces it)
# with the per-scan tables (--per-scan / --file): ms2_replicates.csv, each curve's scan-to-scan
# spread and a 16-84 % E50 band (--bootstrap N, default 1000, 0 = none, else >= 100); 2f / 3f
# Orbitrap harmonic ghosts (m/z / 4, / 9) are never read (--keep-harmonics to debug)
# each ion's adduct (an 'adduct' column in --ions, else --adduct LABEL, else the --reagent
# PROFILE's forms): product channels (ms2_channels.csv) and a heuristic binding class per ion --
# adduct / cluster / covalent / mixed / unknown (ms2_classes.csv; docs/MS2.md §11.13)
peaky ms2 analyze --run-dir <out-dir>/ms2/<ID> --ion MZ=FORMULA --reagent NH4_15N   # or --adduct '[M+NH4]+'
# rival formulas of one ion (--rival MZ=F1,F2, or rows sharing a 'group' cell in --ions): its
# window read per rival and on mass-shifted decoys -> supported / outscored / contradicted /
# undecided per rival (ms2_arbitration.csv; --pick-supported reads the tables with the winner;
# docs/MS2.md §11.14)
peaky ms2 analyze --run-dir <out-dir>/ms2/<ID> --rival MZ=F1,F2 [--rival-ppm PPM] [--pick-supported]
```

`peaky pool` pools every batch matching `--batches` (a REGEX over batch names, e.g.
`'HR-CIMS 100-500.*zone'` = the per-zone batches of one mode x range) into ONE
unified ledger, so an analyte present in ANY group is discovered once, then each
group's own time series is read against that shared peak list. Selection is ONE
presence set-cover over the pooled table (`sampling.select_cover_samples` with the
group column): the objective is presence, not brightness, so a loud group cannot
hog the picks, and `batch_summary.json['selection']['coverage_by_group']` records
each group's own achieved coverage (measured on a pooled 5-zone campaign: every
zone 87–93 %, the smallest with zero explicit picks). Emits the whole-pool run + one
report per `--group-by` value (default `sample_batch_name`, i.e. per batch), each
sharing the unified ledger + re-clustering on its own TS slice.

Sample selection (batch and pool) is a greedy **presence set-cover** over the
batch's m/z bins: bins present in ≥2 samples (no height floor), each pick the
sample covering the most not-yet-covered bins, stop when the next pick would add
< `--min-gain` (0.5 %) after `--k-min` (6) picks; `--k-max` (30) is a budget and a
run that hits it is flagged (`selection.stop_reason == "k_max"`). The achieved
coverage is in `batch_summary.json['selection']`. An **episode stage** (on by
default in `peaky batch`, off in `peaky pool` unless `--episodes`; `--no-episodes` reproduces the run without it) follows the cover: every
short bright episode (units in 3 to max(19, 1 %) samples, ≥ 5× their baseline,
detected at S/N ≥ 3 at their peak, grouped by time overlap) is covered by rule: every such unit
peaking at S/N ≥ 5 (`--bright-sn`) has its peak spectrum
assigned, with its episode's peak sample and up to 2 neighbours -- no budget (a
coverage guarantee, not a cost bound; `--k-episode-max N` is an optional safety
cap, flagged when it binds), assigned with
them (role `episode`; `tables/episodes.csv`, `selection.episodes`; per-file rows
on an episodic bin carry `episode = True`; `docs/SAMPLING.md` §3c). The merge then judges an episodic reading in <= 3 files on its episode's own spectra (Assigned from it only when mass window, own isotope lines, alias rivals, holds and a second fact agree; `--episode-evidence measured|promote-only|strict` for a vote-Assigned row that fails), reads a persistent ion's line + NMP / DMSO confined to the solvent's episode as that ion's cluster (Candidate unless it tracks parent x solvent specifically), and holds a low-file reading its brighter neighbour explains proportionally across the spectra (`tables/episode_evidence.csv`, `solvent_clusters.csv`, `sideband_holds.csv`; docs/MERGE.md steps 4 bis, 4d, 6g). A **residual stage** (on by
default; `--no-residual` reproduces the cover-only run) then closes THE COVERAGE
RULE: every unit that reaches S/N ≥ 5 (`--bright-sn`; the line scorer's S/N) in any
spectrum but is bright in no assigned file, not explained by the whole-batch stamp
and not a confirmed sidelobe, is covered where it is bright (≥ 50 % of its maximum
S/N, above that file's admission gate; no cap by default, `--residual-k-max N` is a
flagged safety valve); those files are assigned too and ONE merge covers both stages.
`selection.rule` and `tables/rule_not_held.csv` name every bright unit not held and
why. Files longer than `--slice-above` (60 min) join the rule as `--slice-min` (30 min)
time slices beside their average (`docs/SAMPLING.md` §3f, §3g). Merged
rows carry `stage` = `cover` | `residual`, `selected_samples.csv` the extra picks
(role `residual`), `tables/residual_bins.csv` the targets, and
`batch_summary.json['selection']['residual']` the record (`docs/SAMPLING.md` §3b).

Admission (which peaks are eligible for formula search at the eight gated sites:
the pass-1 grid, pass-2 series growth, pass-3 contaminant families and pass-3's
two cluster resolvers — those five share `directors._target_peaks` — plus the
pass-6 ladder gap-fill, residual stage B and the siloxane ladder) is
**persistence OR brightness**: `height >= height_cutoff` (an edge multiple,
`--height-cutoff-x-edge`; `auto` by default = derived from the batch: a picker
that leaves more than 5 in 10 000 peaks below 0.75× the noise edge picks into the
noise and gets the smallest of 1/1.5/2/3/5/8/12/20 whose admitted peaks are ≤ 20 %
transient, e.g. a TOF 5×; a hard-threshold picker — every Orbitrap mode measured —
keeps 1×) OR a peak within tolerance of *this* peak's m/z recurs
in >= `--occurrence-min` of the batch's spectra (`auto` = the trace-weighted Otsu
split of the batch's own bimodal occurrence distribution, 0.38–0.55 in practice;
a number fixes it; `0` = brightness only; per-peak windows at 6 ppm, the one
batch tolerance — no binner, so a peak's occurrence is read by the rule it was
computed with). Noise does not recur at a fixed m/z; ions do — on a
low-sensitivity TOF the recurrent weak population is the real chemistry and sits
far below any height gate. Persistence admits a peak for consideration only: an
occurrence-admitted peak is capped at Candidate (`persistent-weak`) unless an
isotopologue / second channel / series anchor corroborates the formula; per-file
ledgers record `admitted_by` (`height` / `occurrence` / `''` = not eligible at
those sites). Residual stage A, the reflist rescue, pass-3's series *detection*
statistics and the isotope-satellite tests in `passes/postprocess` are still
brightness-only (follow-up). After the merge, each merged anchor is **re-centred
on its own trace** and competing labels on one trace are collapsed (n_files
first) before the batch time series is stamped from the trace centres with a
window sized to the batch's per-ion scatter (`docs/TIMESERIES.md` §9) — on a
TOF this is what carries a weak ion's identity from the assigned samples to the
rest (C10H16O9 stamped in 14 % → 86 % of spectra; Orbitrap unchanged).
Single-sample `assign` writes `<ID>_<UTC>_{ledger.csv, assignments.xlsx, summary.md,
manifest.json, gka.html}` + per-pass checkpoints (~5 min on a ~1000-peak Br-CIMS
sample). Batch writes one versioned run folder — see **Outputs** below and
`docs/OUTPUTS.md`.

### MCP server (drive peaky from ChatGPT / Claude Desktop / Cursor)

`peaky mcp` (extra: `pip install 'mascope-peaky[mcp]'`) serves the pipeline as MCP
tools — `list_*`, `certify_neutrals` (offline), `assign_sample`/`run_batch`
(background jobs → `job_status`; both start new runs with list roles `off`,
names only, as a CLI run without `--list-roles`). It runs HOST-SIDE: `io_mascope` stays a direct
in-process HTTP client so peak tables never cross the MCP boundary, and creds stay
in `.env`. ChatGPT Developer Mode connectors need a URL (SSE/streamable-HTTP) via a
tunnel, not localhost. See `docs/MCP.md`.

### Contexts

`ambient-air` (= atmospheric), `chamber`, `indoor-air`, `object-headspace`,
`combustion`, `water`, `food`, **`uronium`** (= positive urea-CIMS), `none`.
Context sets plausibility bounds + which Pass-3 contaminant families are eligible,
and carries `polarity` + grid-box width. Reagent adducts are NOT set by context —
they are **detected from the sample** (`ionization_mechanism` column).

### Polarity (negative Br-CIMS vs positive urea-CIMS)

The pipeline was built negative-mode Br-specialized; positive-mode support
(2026-06-16) is reagent/polarity-driven, detected from the adducts:

- **`uronium` context** (positive urea-CIMS): N-heavy VK priors, wider C46/O32
  grid, channels `[M+H]+` / `[M+(CH4N2O)H]+` (urea adduct, +61.0396) + the declared
  side channel `[M+NH4]+` (the batch's amine gate keeps or re-reads each reading);
  urea `[urea_n+H]+` reagent-cluster library.
- **Side channels are declared per reagent, closed by default**
  (`ReagentProfile.side_channels`; docs/REAGENTS.md §3b): only Ur declares one
  (`[M+NH4]+`). `--side-channels ADDUCT ...` on assign / batch / pool opens exactly
  those instead (e.g. `'[M+CO3]-'` on a source with a bright CO3- ion), `none`
  closes them all. `[M+CO3]-`, `[M+Br2]-` and `[M+Na]+` are no longer opened by
  polarity; `batch_summary.json['side_channels']` records what the files opened.
- **Br-specific passes are guarded in positive mode**: `detect_composites` is
  gated on a halogen among the declared analyte channels (its M+1 test misfires
  without one; an opted-in halogen side channel such as `[M+Br2]-` on a nitrate
  run does not turn it on); the carbon-clamp
  skips Si (²⁹Si dominates the M+1, not ¹³C); di-bromide / iso-pair / `reagent_element`
  logic goes inert when no halogen is in the adduct.
- **`NH4_15N` profile / `ammonium-15n` context (¹⁵N-labelled ammonium⁺,
  `^NH4+` ionisation mode):** server mechanism `+^NH4+`; channels `[M+^NH4]+` (+19.0309) and
  `[M+H]+` (a DECLUSTERING product, 0.3–0.95× the adduct). The ¹⁵N label puts the
  adduct 0.997 Da above any unlabelled ion, so the `[M+NH4]+`/amine `[M+H]+`
  degeneracy and the reagent-N isobar gate do not apply; ambient amines are read on
  `[M+H]+` at their ¹⁴N mass. The ¹⁴N reagent impurity (2 %, measured 0.018–0.021
  on the 2026-09-10 file) is the scorer's `^N` purity satellite, so `[M+NH4]+` is
  kept closed, as is `[M+Na]+`, even when `--side-channels` asks. Oxygenates dehydrate in-source
  (`[M+H-H2O]+`, `[M+^NH4-H2O]+`, both MS2-proven): `cleanup.relabel_ammonium_dehydration`
  re-reads those alkene/enone readings onto the corroborated hydrate. Reagent ions
  (19.03/37.04/37.05) sit below a 40 Da window → TIC normaliser.
- **`PAm` profile / `aminium` context (protonated n-propylamine⁺, provisional):** server
  mechanism `[M+C3H7NH3]+` (auto-detects); channels `[M+C3H7NH3]+` (+60.0808) and `[M+H]+`
  (bases stronger than the reagent amine, mostly other amines, hence the H/C ceiling of 3.0
  rather than uronium's 2.6). The cluster donates N (X·C3H10N⁺ = `[M+H]+` of X+C3H9N), so the
  reagent-N isobar gate and the hydrocarbon re-read apply as on urea. Reagent ions
  [(C3H9N)ₙ+H]⁺ (60.081/119.154) are labelled reagent.
- **`NO3_15N` context (¹⁵N-labelled nitrate⁻):** server mechanism `+^NO3-`; adduct
  `[M+^NO3]-` adds ¹⁵NO₃ (+62.985, not the ¹⁴N +61.988). Both nitrate profiles open the
  **ion-only channel** `[M]-.` (`ion_only_channels`): the +1.0078 Da electron-attachment line
  beside each committed `[M-H]-` acid becomes a Candidate carrying the acid's composition, levelled
  4c at best (an ion-only channel reads the ion only; `ion_only_why` `ion-only channel`), kept out of every tier count and corroboration (stage `ion_only`). The server models the
  reagent ¹⁵N as natural-abundance, so it tags the real 100%-¹⁵N peak as a non-base
  `[15N]` isotopologue and a phantom ¹⁴N line as M0 — `io_mascope.flatten_match_tree`
  **re-anchors** `is_base` onto the ¹⁵N line (else the whole `[M+^NO3]-` channel is
  dropped; same ¹⁵N-modeling also depresses the aggregate score of ¹⁵N poly-halogens).

### Halogen / heteroatom policy (two-sided)

**Isotope-confirmable (Cl/Br/S) → open + tier on the envelope; monoisotopic (F/P) →
off the grid except specific known families.** Negative pass-0 known-species now
include: **PFCAs** `CnHF(2n-1)O2` (TFA…PFOA, exact-mass committed — F is off the
grid so the clean low-F acids would otherwise be missed); **chlorinated paraffins**
`CnH(2n+2-x)Clx` (SCCP/MCCP/LCCP, committed+locked **only** with a confirmed ³⁷Cl
envelope ≥2 satellites → Assigned, bypassing the ¹⁵N-depressed compound_score);
positive pass-0 adds **organophosphates** (TEP/TBP/TPPO…, cross-channel-gated since
P is monoisotopic), **volatile methylsiloxanes** (D3–D7, L2–L5; ≥2 channels or a
²⁹Si/³⁰Si envelope + Si-count M+1 check), **indoor/rubber organosulfur** (benzothiazoles,
dithiocarbamate ester, thiazoles, DMSO/DMSO₂, sulfides, thiophenes, sulfolane, NBBS; ≥2
channels or a ³⁴S envelope) **and organothiophosphate/-dithioate insecticides** (~19 OP-thioates:
malathion `C10H19O6PS2` ±CH₂ homologs + des-ethyl product, chlorpyrifos, diazinon,
parathion, phorate, dimethoate, phosmet…; P off the grid, S₂/S₃ above `max_S`). The
P-bearing corroboration gate: a known P species commits with **≥2 ion channels OR** a
confirmed **diagnostic** heavy-isotope envelope (³⁴S / ³⁷Cl / ⁸¹Br, **not ¹³C** — ¹³C
can't refute an off-grid P) standing in for the 2nd channel.
`cleanup.demote_unconfirmed_fluorine` (run **after**
`apply_tiers`) demotes F≥4 M0 that are not a PFCA and lack a Cl/Br/S anchor —
¹⁹F mass-coincidence "monsters" → Candidate + `below_assignability` — unless the
reading sits on a CF₂ ladder (`assignment/fluorine.py`: ≥ 2 lines ± k·CF₂ in the
file, one of them a ±1 neighbour, not refuted by its ¹⁵N alias's ¹⁴N twin or its own
¹³C line): then it is Candidate without the flag, and keeps its tier once 3 ladder
members are committed -- on a ¹⁵N-nitrate run only once its C₂F₃ ↔ H₂^NO₄ alias is
tested (an ^N-free reading bright enough for the alias's ¹⁴N twin to show, and it
does not) or cannot exist (a DBE-0 reading: the swap lowers the DBE by one); else
it stays Candidate.

- **Mass offset ("be aware of the −X ppm"):** the reported `ppm_error` stays RAW,
  but every quality gate is offset-aware. `io_mascope.estimate_offset` seeds a
  rough offset (`cfg.prior_offset`) for the pre-calibration pass-0 gate; pass-1
  self-`calibrate` (score-based backbone) refines it; `confidence_label`,
  `tiers._calibrate`, arbitration (`CAL_ARB_WEIGHT` off-trend penalty), and
  `relabel_confidence` all judge ppm vs the calibrated center, not 0. Without
  these a large uniform offset collapses everything to Candidate and lets
  off-trend mass-coincidences win then z-reject (peak left unexplained).

### Mass-axis QC, the Orbitrap axis and the trace-level flags

* `peaky mass-qc` probes formula-certain reference ions (`chem/reference_ions`: the
  30-ion nitrate core, its 15N variant, a provisional bromide ladder with 81Br twins)
  in the batch time series and returns `clean` / `axis_offset` / `axis_trend` /
  `blended`, `+drifting` when the centres roll, with the remedy — and WHICH calibrant
  tier it used. Read it before assigning a TOF batch; it is the only mass reference
  that is not the engine's own output.
* Orbitrap batches (`batch`, `pool`): `--mass-axis auto` fits the lock model;
  `--axis-fingerprints auto|refresh|off` first takes the calibration's band steps out
  using Mascope's served axis fingerprint (gated, all or nothing; `off` = previous
  behaviour; `--axis-fingerprint-dir DIR` offline); see docs/MASS_AXIS.md.
* `--rolling-centre` (`batch`, `pool`): `batch/centre.py` measures each merged ion's
  per-spectrum noise and random-walk step; where a walk is resolvable the centre rolls
  and the stamp follows it; the stamping window is per trace. Off = today's behaviour.
* `--trace-first --resolving-power R` (`batch`): `batch/tracefirst.py` builds the
  persistent traces (dedup at 0.4 HWHM, membership from the reference ions' noise, a
  KS uniform-fill gate, satellite positions by co-occurrence), applies the mass-qc wave
  inside its calibrant range and assigns ONE synthetic sample; merge, stamp and the
  residual stage run as usual. `tables/traces.csv` and `batch_summary.json['trace_first']`
  carry the build. Opt-in and EXPERIMENTAL: on its one A/B it recovered about half the
  ions a file cover found in two or more files and Assigned fewer of them (the isotope
  evidence that earns Assigned lives inside a spectrum); use it for batch-level centred
  masses, not as a replacement for the cover. Orbitrap batches keep the file cover.

### Key flags

`--ppm` (m/z trust, default 1.0) · `--search-ppm` (enumeration tol, 3.0) ·
`--height-cutoff` (absolute cps override; default = a multiple of the sample's
own noise edge) · `--height-cutoff-x-edge` (that multiple, a number or `auto`;
default = the reagent profile's own value, else `auto` = derived from the batch,
1.0 for a single sample — see `docs/REAGENTS.md` §3a) · `--no-pass2/3/4` ·
`--no-cache` · `--no-sidelobe-guard` (`assign` / `batch` / `pool`: keep the Orbitrap
same-spectrum side lobes assignable) · `--no-isotopologue-gate` (`batch` / `pool`:
keep merged rows that sit on another merged ion's isotope line; for A/B runs).

**Lists and names** (`assign` / `batch` / `pool`; `docs/LISTS.md`,
`docs/EVIDENCE_LEVELS.md` §7): `--list-roles off|on|none|PARTS` -- a new run
without the flag runs `off`, **names only**: the reference lists name a pinned
formula and never steer assignment (no near-tie prior, no curated exemption,
no reflist rescue, no re-arbitration; the pass-0 registry keeps its roles).
`on` restores those roles, `none` drops pass 0 too, `prior=0,rescue=1,...`
sets parts over `on`; `legacy` only with `--reproduce RUN`. The preset is
recorded in the run. A list whose universe source has `assign = never`
(`peaky/data/universe/sources.toml`) never acts at assignment but under
`legacy`. 3c comes from
the local name universe (`peaky universe build` / `install`; `--universe
V|PATH|none`, `--universe-roles FILE`, `--level-options k=v,...`), not from the
lists a run activates. The level options are `tof_3c_base=4a|4b`,
`inpass_listed=active|all`, `row_open=on|off`, `hc0_g6=require|ignore`,
`rule=universe|legacy` (`cluster_split` is retired and refused), and the HC0 options of an
Orbitrap run's whole-cluster halogen table (`docs/HALOGEN_CLUSTERS.md`), all off
in this release: `hc0_routes=off|on` (the routes SP2 / V4 / weak),
`hc0_rownull=a_class|r_class|r_tw` (the weak route's reading; default
`a_class`), `hc0_vk=off|on` (the VK exemption in an opened space) and
`hc0_step1=off|on` (step 1 reads the HC0 set on opened rows). `label_alone_4b=off|on`
(default `off`): on, a pinned reading whose only 4a fact is the 15N label reads
4b (the label still pins the split; any other 4a fact keeps 4a). The assignment-side
HC0 rules are env switches, recorded in `batch_summary.json["halclusters"]`:
`PEAKY_HC0_VK`, `PEAKY_HC0_TIER` (R3), `PEAKY_HC0_ASSOC` (R4), all `0`, and
`PEAKY_POOL_GATE_AREA=1` (the pool isotopologue gate's area store).

## Batch pipeline (assign a whole batch, not one file)

A single averaged file misses analytes present only part of a run. The batch
pipeline assigns a **presence-cover subset and merges by m/z**:

- **`sampling.select_cover_samples(peaks)`** — THE RULE: greedy presence set-cover
  over the batch's m/z bins (universe = bins present in ≥2 samples, no height
  floor; marginal-gain stop at 0.5 % after 6 picks; 30 = flagged budget). Returns
  the picks in order with `bins_new` / `coverage`, and `.attrs['selection']` with
  the achieved coverage + stop reason. The merge has no prevalence filter, so this
  selection is what decides recall.
- **`assign_batch.run(batch=NAME | peaks=, reagent=, out_dir=, ts_peaks=, amine_r_min=0.6)`**
  — resolves the `profiles.ReagentProfile` (`reagent='auto'`, the default, reads the
  server matches of `peaks`, else of `ts_peaks`; the `batch=` roster carries none, so
  `batch=` alone needs `reagent=NAME`), runs `assign.run` per selected file
  (keeps each `per_file/<sid>_ledger.csv`), then an **offset-aware merge** (`align`)
  - a file-to-file **jitter** table. Pass `ts_peaks` (the full-batch per-peak time
    series) to enable the positive-mode NH4→amine gate below. Writes `merged_ledger.csv`
    + `batch_summary.json` at the **run root**, per-file ledgers in `per_file/`, and
    `selected_samples.csv` / `jitter.csv` in `tables/`. The run folder is organized by
    `paths.RunPaths`: `.png`→`figures/`, `.csv`/`.xlsx`→`tables/`, the PDF→`report/`,
    a live-fetched TS→`data/` (a TS passed by path is referenced, not copied).
- **Instrument class and the Orbitrap merge gates.** `assign_batch.run` resolves
  `PassConfig.instrument_class` once (`orbitrap` / `tof` / `None`; a TOF roster wins
  over a width model that reads Orbitrap-class) and hands it to every file; the
  class-gated stages (side-lobe guard, element-evidence gate, the narrowed twin /
  iso-pair windows, the NOx-skeleton switches) read it, and the trace-first sample
  runs with `trace_sample=True` (no same-spectrum stage). On an Orbitrap-class batch
  two merged-ledger gates remove rows: the **isotopologue gate**
  (`iso_checks.satellite_rows`, before the stamp; needs peak areas in the time
  series) strips a merged row whose line is another merged ion's 13C / 18O / 15N /
  34S / 37Cl / 81Br / Si isotopologue at its expected area ratio
  (`tables/isotopologue_rows.csv`, check `SAT` in `tables/iso_checks.csv`), and the
  **element-signature removal** drops a reading whose element-signature line the
  batch REQ check refutes, then re-stamps the series. Both spare curated readings
  and known-species decisions; the per-file ledgers record both (the line as
  the parent's isotopologue, the removed reading released to unexplained;
  `batch_summary.json['merge_gates']`, `docs/MERGE.md` §3 steps 4c / 6a). The
  (HNO3)2.NO3- dimer core is a reagent row (rung n = 0) of the reagent-water ladder
  on any class.
- IDs must be fetched FRESH from the live server (`io_mascope.fetch_batch_samples`,
  by batch id or name) — cached `sample_item_id`s 404 when a server copy is
  renamed.

### Reagent-aware chemistry

`assign.run(..., adducts=)` forces a known reagent's channels (a sparse-match positive
file otherwise falls back to `[M-H]-` = wrong polarity). For positive urea-CIMS,
**`cleanup.prefer_amine_over_ammonium(ledger, ts_peaks=, r_min=0.6, protected=)`** resolves
the exact-mass degeneracy `[M+NH4]+` of X ≡ `[M+H]+` of the amine X+NH3 by TIME: a real
ammonium adduct must TRACK X's own `[M+H]+`/urea parent (2 h-binned log-corr), and only a
WEAK X (≤1 O or ≤4 C, `nh4_weak_neutral`) is ever re-read: a multifunctional X (≥2 O on ≥5 C)
keeps its adduct reading by default (on the uronium side channel its absent parent channels
still re-read it), and a weak X that tracks is kept, tier and all, with a note that the split is
open when it has ≤6 C or no O (`nh4_weak_tracked`: its source-made amide tracks too). For a weak X it **keeps** the adduct
when it tracks a shaped parent (r≥`r_min`) and otherwise **re-reads** it as the `[M+H]+`
amine: it fails to track a shaped parent (r≤0.2), the parent channels are absent from the
TS (their absence refutes the ammonium reading), the pairing is weak (0.2<r<`r_min`) or the
present parent is FLAT (no shape to correlate — the NBBS blind spot; there the amine is a
default, not a finding). A re-read is the same ion: it keeps the tier the merge vote gave
the ion (the tier answers "is the ion right?"), and the open split is the evidence level's
(a re-read row takes the level of the pooled pair it replaced: 4b, `ion`, where that pair
established the ion). Overrides that keep the adduct: Si-bearing X (siloxane adducts are
real), a `protected` neutral
(reflist-rescue / known-species / certified provenance, established independent of the NH4
channel — this holds NBBS, whose weak isobar-contaminated NH4 trace fails the tracking
test), and a valence-impossible amine (forced). Without a TS it degrades to the binary
presence test. (Run via `assign_batch` at the merged level, where corroboration is complete;
`assign_batch` gathers the `protected` set from the per-file `method` provenance.)

### Time-series clustering + figures + report

- **`cluster.py`** — TIC/reagent-normalised log-correlation, COMPLETE linkage at r>0.6
  (signed distance keeps anti-phase apart) → `render_a4` A4-portrait paginated panel
  figures (all clusters + a "remaining peaks" overview, panel legend = `formula
(ion-channels / isotope-peaks / match-score)`). **Flatness gate:** `split_varying(traces,
cols, cv_min=FLAT_CV)` pulls flat traces (cv<0.30, no reliable shape) OUT of clustering and
  `render_flat_panel` bunches them into ONE overview (so flat noise doesn't shatter into spurious
  n3-4 clusters). `FLAT_CV` knob — now serves only the UNASSIGNED path. **⚠ "flat" means
  LOW-AMPLITUDE, not necessarily structureless.** Both flat gates are amplitude-family —
  `split_varying` (cv gate) AND `split_flat_clusters` (smoothed max/median gate) — neither tests
  for time-of-day *structure*, so a coherent low-amplitude diurnal wave can be mislabeled flat.
  Measured on one ambient positive urea-CIMS batch (2026-07-07): of ~1010 channels binned "flat
  background", the MEDIAN diurnal η² (log-variance explained by time-of-day) was ~0.52 and ~70% had
  η²≥0.3 — most carry a shared low-amplitude ~15:00 afternoon wave; after removing that common-mode
  wave, ~42% still retain independent structure (real weak analytes). Numbers are one batch, not universal. **Per-ion:** assigned analytes
  cluster PER ION CHANNEL (formula+adduct), not the per-neutral sum (`analyte_viz.ion_traces`), because
  channels often diverge in time (`analyte_viz.channel_agreement` QC: Ur 44% / Br 22% of multi-channel
  neutrals' brightest pair disagree). Legend = `formula+adduct (score)`. `cluster.write_cluster_workbook`
  emits a per-cluster XLSX (one tab per cluster: formula / channel / m/z / match_score / tier).
  **Shape-cluster (assigned):** cluster ALL bright organic channels on RAW log-correlation (NOT
  reagent-norm — that makes the flat background spuriously 'rise' together), then `cluster.merge_similar`
  (COMPLETE-linkage centroid merge, `MERGE_R`) folds near-identical-shape families, then
  `cluster.split_flat_clusters` (via `cluster_flatness` = smoothed max/median of the member-MEAN trace,
  `FLAT_CLUSTER_RANGE`) DEMOTES clusters that co-vary but whose family mean is flat into the flat panel.
  The non-clustering remainder + flat clusters + Si = the flat panel; only dynamic families are shown.
  **Big standalone changers:** `cluster.big_changers` (per-channel smoothed max/median ≥ `BIG_CHANGE_FOLD`,
  ~≥5-10× raw, no family needed) + `render_changers` (A4-PORTRAIT small-multiples, paginated, decade-
  snapped log y) pull dramatically-changing single channels into their own report section (the `changers`
  SECTION), out of the flat panel.
- **`analyte_viz.render_van_krevelen_full`** — every assigned peak by CHO/CHON/CHOS
  backbone (Si/F/halogen folded into the backbone, not split out).
- **`pdf_report.build(out_dir, tag=, label=, ts_path=, batch_name=, run_id=, generated=)`** — the
  STANDARD iterable PDF report (uniform A4 portrait). Structure = `SECTIONS = [cover, findings, coverage,
composition, scrutiny, gka, families, changers, clusters, methods]`, each a `section(ctx, pdf)` fn over
  a context loaded once by `load_context`. To change the report, edit/reorder a section — nothing else
  couples. Section highlights:
  - `findings` (page 2): event-TIC of the FULL batch (total signal vs wall-clock, rep samples ticked) +
    data-driven takeaways — event rise×, SIGNAL-weighted composition, top species, oligomer/HOM line.
  - `composition`: distinct-neutral COUNT by backbone AND signal-weighted, + the ammonium/amine
    degeneracy two-way (`composition.py`: [M+NH4]+(CHO) is mass-identical to [M+H]+(amine X+NH3) so many
    CHON are double-counted — disclosed + collapsed count). Positive-only messaging gated on `ctx['positive']`.
  - coverage `Signal & peaks by role`: splits explained signal into analyte(M0+iso)/reagent/unexplained
    (a reagent-dominated Br- spectrum isn't "fully characterised"); the cover echoes the split.
  - `scrutiny` (`plausibility.py`): flags Candidate-tier mass-coincidence formulas (high heteroatom /
    very low H/C / wrong-mode halogen); Assigned never flagged; renders only if something is flagged.
  - The `gka` section renders `gka_figure.render_gka` on demand from the merged ledger.
    The cover stamps `run_id` (Report ID) + a date+TIME `generated` line; the PDF FILENAME embeds the
    Report ID (`report_<run_id>.pdf`). Cover formula-disagreements read from the merged ledger's own
    `formula_agree` (authoritative). **Reproducible content:** figures/PDF-figures/CSV/xlsx are a
    deterministic fn of the INPUT DATA ONLY — `stamp_source_date_epoch()` pins `SOURCE_DATE_EPOCH` to a
    FIXED content epoch, so they're byte-identical whenever you re-run the same data. The run time appears
    ONLY as the PDF cover's "generated" text + the Report ID + the run-folder name (so a re-analysis next
    week reproduces the same numbers/pixels; only the Report ID differs). The live `match_compounds` step
    is the only server-side non-determinism.
- **Run versioning** — `pipeline.make_run_dir(base, batch_name, when)` / `run_id` / `run_stamp` /
  `slugify`: every set of outputs goes in its own timestamped folder `<batch-slug>_<date>_<time>/`
  (folder name == Report ID). Pass ONE `datetime.now()` per run so folder, id and cover agree.
- **`gka_figure.render_gka(ledger, png, …)`** — STATIC GKA findings page (print
  counterpart of the rotating-GKA widget): a small-multiple grid of Kendrick mass-defect
  plots, one per repeat-unit FAMILY (alkyl CH2 / oxidation O,CO,CO2,H2O / alkoxylate
  C2H4O,C3H6O / siloxane / fluorinated CF2), each rotated to its own base so that family's
  homologous series flatten into horizontal ladders, over a grey cloud of every assigned
  neutral. A family is shown ONLY if it forms a SERIES (`present_families`): organic needs a
  ≥min_len ladder; CONTAMINANT families (siloxane→Si, fluorinated→F) need only a short
  ≥`contam_min_len`(2) ladder under their base, then highlight all element-bearing peaks. A
  scattered element set with NO series (e.g. assorted F mass-fits that never step by CF2) is NOT
  plotted. Pure fns: `detect_series` / `element_members` / `present_families` / `family_summary` / `kmd`.

The whole assign → merge → cluster → Van Krevelen → PDF chain is now in-package:
run **`peaky batch --batch ... --dataset ... --reagent ...`** (one versioned run
folder), and **`peaky report --run-dir ...`** to regenerate figures + the PDF
offline from an existing run. (The old `run_assign.py` / `run_clusters.py` /
`run_vankrevelen.py` / `run_report.py` scratch drivers are superseded by these.)
**A server may sit behind a Cloudflare WAF** — a burst of live runs can trip a 403
("Attention Required") that clears after 15-30 min of no traffic (polling extends it).

## The pipeline

| pass          | what it does                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pre-0         | the Orbitrap **side-lobe guard** (`sidelobe_guard`, before the reagent labelling and pass 0; Orbitrap class only, never on a trace sample): a weak peak 1-5 parent widths beside a ≥50× brighter line of the SAME spectrum, narrower than a line, at the negative lobe's offset (−2.6…−2.1 FWHM) or mirrored, is marked `artifact` and locked; isotope fine-structure lines (²H/¹⁷O/¹⁵N beside ¹³C, ¹³C¹⁵N↔¹⁸O) and a candidate at an isotopologue offset of any brighter line of the list are exempt; per-file stats key `sidelobe_guard`; `--no-sidelobe-guard` turns it off |
| Pre           | detect reagent adducts from the sample; prescan isotope fingerprint; **label reagent-ion clusters** (Brₙ, Brₙ·neutral, BrO/BrO₂/BrO₃ with **both ⁷⁹/⁸¹Br isotopologues**) so they are never assignment candidates — each is **recorded with its `ion_formula`** (known formula = assigned, whatever the class)                                                                                                                                                                    |
| 0             | **known species** (committed + locked, runs first): families the generic grid/gates would miss — atmospheric acids/radicals, nitroaromatics, **PFCAs**, **chlorinated paraffins** (only with a confirmed ³⁷Cl envelope; a low-server-score CP may be re-anchored to a real peak + ³⁷Cl envelope, never fabricated), silanediol contaminants (the ²⁹Si M+1 must **match** the Si count, not merely be present), and (positive mode) **organophosphates** AND **organothiophosphate/-dithioate insecticides** (malathion family, chlorpyrifos, diazinon…; P off the grid, S above `max_S`) — a P-bearing known species commits with **≥2 ion channels OR** a confirmed diagnostic ³⁴S/³⁷Cl/⁸¹Br isotope envelope (**not ¹³C**) substituting for the 2nd channel                                                                                                          |
| 0s            | **source-solvent clusters** (positive mode, committed + locked, straight after pass 0): the proton- and hydride-bound ladders a solvent-vapour source builds out of itself — `[Sₙ+H]⁺`, `[Sₙ−H]⁺` and their `−H₂O` condensation rung, over ethanol/methanol/acetone/water. These are **unreachable by the neutral grid on purpose** (the ethanol dimer's implied neutral C₄H₁₂O₂ has DBE −1), and on one EasyIC⁺ acquisition `(C₂H₅OH)₂H⁺` alone was **6.5 % of total signal** and half the unexplained residual. A rung commits only with its solvent's own **monomer ion present and ≥0.2 % of signal**, the **rung below observed** and the spacing exact; a rung that would displace a legal covalent reading (C₄H₁₁O₂⁺ is also protonated butanediol) must additionally be a major ion, and may never be a **water** rung (water is anchored by nothing and +18.0106 is the commonest mass difference in a spectrum); a rung that does displace is tiered **Candidate** with the covalent reading recorded. Opened per context (`ContextProfile.source_solvents`); inert wherever the solvent monomers are absent or out of window |
| 1             | lock the high-confidence **CHO/CHON backbone**: grid-enumerate, score with `match_compounds`, arbitrate (complexity-penalised, isotopologue-gated, **reference-list near-tie prior** under `--list-roles on`), commit M0 owners + attach Mascope's isotopologue children, lock High peaks                                                                                                                                                                                                                  |
| 2             | **iterative GKA series** expansion from locked anchors (CH₂/O/H₂O/CO/CO₂/C₂H₂O + siloxane/CF₂), chaining confirmed members as new anchors                                                                                                                                                                                                                                                                                                                                         |
| 3             | **automatic series detection** (the machine "rotating plot") opens contaminant families on decoy-controlled evidence; HBr-cluster ladder; organosulfate/nitrate/siloxane/amine + iso-gated bromo/chloro-organics; the siloxane / pdms families take only the run channels siloxanes show (`run_adducts`), never an anion cluster such as `[M+NO3]-` / `[M+Br]-`                                                                                                                                                                                                                                                                  |
| 4             | **residual explainer**: isotope-pair resolution of ~1.998-Da doublets + deep 2-step series; DBE-only plausibility; ppm-disciplined acceptance                                                                                                                                                                                                                                                                                                                                     |
| 5             | **known-neutral completion**: cross-channel partners + series gaps of passes 1–4 (no new formula space)                                                                                                                                                                                                                                                                                                                                                                           |
| 6             | **anchored ladder gap-fill** (`ladders.py`): walk homolog/oxidation diagonals (+O/+CH₂/+CO₂/−H₂O, constant-DBE for carbon growth) out from Assigned anchors, satellite-guarded, Candidate tier                                                                                                                                                                                                                                                                                  |
| 7             | **certified-neutral discovery** (`certified_neutral.py` + `run_pass_certified`): groups of UNEXPLAINED peaks whose back-calculated neutral masses CONVERGE across >=2 distinct ion channels (adducts / reagent-cluster ladder rungs, urea step 60.0324) certify ONE neutral core -> only for certified cores is the expanded element box (P/S/Cl) enumerated, oracle-scored, and committed onto EVERY member peak (cross-channel tier evidence). Interrogates the unexplained residual PLUS weak M0s (Low/Suspect/near-tie, unlocked) -- a strong certificate (iso-confirmed or >=3 channels) DISPLACES a bogus single-channel incumbent (e.g. an unsupported [M+Na]+ fit), audit-trailed. The pass-5 INVERSE: cross-channel evidence LICENSES new formula space instead of completing known formulas. Optional ts_peaks co-variation corroboration (guarded; reagent-free primary path); ladder-shift ambiguity resolved by parsimony (fewest assumed cluster units). Ground truth: NBBS urea ladder (214/274/334 -> C10H15NO2S) + malathion cross-channel. **Element gate**: on an Orbitrap-class run "iso-confirmed" means the element-evidence predicate (below) confirms one of the winner's own S/Cl/Br/Si lines on a member ion (or, on ≥3 channels, a member's own reagent-halogen line), not a scorer label; a winner a member contradicts never displaces; a non-curated P / I its context budgets at 0 needs ≥3 channels to displace; and a two-channel `[M-H]-` / `[M+NO3]-` (`[M+Br]-` ...) pair, which differs by the reagent acid (the ordinary cluster pattern), commits no such P / I on any class, nor an unconfirmed S/Cl/Br/Si winner on an Orbitrap. See docs/CERTIFIED_NEUTRAL.md |
| iso-env       | **isotope-envelope completion** (`complete_isotope_envelopes`, before pass 4 + post-audit): claim every committed peak's full predicted M+2/M+4 envelope (Si/Br/Cl combos), attaching unexplained satellites and **displacing weak M0s that are really a parent's satellite** — kills the ~44% of "residual" peaks that are isotope lines (the silanediol M+2 mis-read as a Cl-F-S organic)                                                                                       |
| composite     | **composite detection** (`detect_composites`, post-audit, **halogen-adduct-gated**): the M+1 region (¹³C/²⁹Si) is halogen-free so it scales only with the assigned compound; if observed M0 exceeds the M+1-implied intensity, an unresolved co-eluting compound shares the m/z. Flags (does not demote) + reads the co-component's halogen content off the even-shift residual. Skipped in positive/no-halogen mode (the even-shift residual is then ordinary isotope structure) |
| siloxane      | **PDMS/siloxane-ladder assignment** (`siloxane.py`, late + locked): the +C₂H₆OSi (74.0188) silicone oligomer ladder is mass-degenerate per peak (CHON O-monsters out-score the true Si formula at the offset), so a dedicated pass claims it on the **ladder spacing + the ²⁹Si/³⁰Si isotope envelope**, displacing UNLOCKED monsters, Candidate tier — bypassing the CHON-centric heuristics. Inert where the context forbids Si                                                 |
| iso-env (3rd) | **post-pass-6 envelope sweep**: the di-bromide `[M+HBr+Br]⁻` SOA cores commit in pass 6, too late for the earlier two sweeps — this claims their M+2/M+4 satellites                                                                                                                                                                                                                                                                                                               |
| cleanup       | **residual cleanup** (`cleanup.py`, post-pass-6): (1) **isotope-confirmed recovery** — commit CHO + isotope-confirmed covalent-halogen molecules the score gate dropped; (2) **bromide-cluster labelling** with a covalent-fit oracle check ("reagent-adduct preferred over degenerate di-bromo organic"); (3) **ringing/sidelobe artifact flagging** — weak peaks within ~10 mDa of a ≥50k-cps, ≥100× ion → `ROLE_ARTIFACT` (not unexplained); (4) **plausibility demotes** (post-tier, never delete a row) — carbon-cluster (F-free H/C<0.35), implausible-ionization (a heteroatom-free hydrocarbon, or an N-only neutral with no room for a carboxylic acid or phenol, detected through an anion channel that needs an acidic / H-bond site), and speculative-residual (a `residual:*` commit resting on off-cal z, uncorroborated multi-N, a 0-anchor series, or a sole minor channel) each drop a tier; (5) **reagent-halocarbon relabel** (Br-reagent runs only) — bromomethane fragments mis-read as a bare element + Br-cluster (e.g. CH₂Br₂ as "C" via `[M+HBr+Br]-`) are reclassified on their invariant ion composition (→ reagent / named) |
| reflist       | **reference-peaklist rescue** (`reflists.py`, context-gated by run metadata; the contaminant list is always active; runs only under `--list-roles on` or `rescue=1` -- a new CLI or MCP run, `off` by default, skips it): **unexplained** peaks matched by mass to an acting curated list (e.g. Keller-2008 MS contaminants; a list whose universe source has `assign = never`, such as the α-pinene OH-oxidation HOM list, never acts and only names) are **re-scored by the server** and committed if confirmed, else kept as a tentative low-quality Candidate. Soft + provenance-tagged (`reflist-rescue:*`) — it never overrides an isotope-scored Assigned (the near-tie selection prior lives in pass-1 arbitration). A same-ion tie between two list entries (an acid's reagent cluster vs the deprotonated organonitrate one HNO₃ heavier) is decided by chemistry — the cluster reading, the list's native detection — and the other entry is recorded on the row as its alias (`alternatives` + commentary); the winner no longer depends on hash order                                                                                                          |
| ion-only      | **ion-only electron-attachment rows** (`cleanup.commit_ion_only_electron_attachment`, stage `ion_only`, only where the reagent profile opens `ion_only_channels` — the nitrate profiles declare `[M]-.`): for every committed `[M-H]⁻` acid, the **unexplained** peak +1.0078 Da above it inside the calibrated gate is committed as a Candidate `[M]-.` carrying the acid's composition (`ion_only:electron_attachment`, pass 9, `ion_only_of` = the parent's peak) — the radical anion a primary source ion attaches to an O-rich closed-shell compound, a source-state effect. Two separability guards keep a ¹³C line or an unresolved ¹³C/+H blend (4.47 mDa apart) out of the bucket: the gate's half-width at that mass must be under half the gap, and the file's own picked peaks must show resolved pairs at that spacing near the parent (a ~4k TOF never does; an Orbitrap above ~m/z 400 does not). Never a grid channel; nothing existing moves; the final sweep claims the new row's own ¹³C; `evidence` levels it 4c at best (the ion only) and never lets it corroborate anything. (The negative fluoranthene profile `LUMO_neg` is the one place `[M]-.` IS a grid channel: it lists it in `adducts`, opens no ion-only bucket, and its rows read at the tier and level the existing rules give; `io_mascope.PROFILE_ONLY_ADDUCTS`) |
| element_evidence | **element-evidence gate** (`plausibility.gate_element_evidence`, stage `element_evidence`, after the off-cal re-arbitration and before resolvability / degeneracy / tiers; the one plausibility rule that CLEARS a commit — the peak returns to unexplained, locked, so no later stage gives it a formula): every S/Cl/Br/Si/P/I formula comes from a widened search (the grid proposes C/H/N/O only) that proposed a neutral mass and never asked for the element's line. A non-curated, non-`known:` / `ion_only:`, unlocked M0 is cleared when `satellites.element_evidence` says its Br / Cl / Si (any count) or S (≥2, or over the cap) is **contradicted** — Orbitrap class: the ⁸¹Br / ³⁷Cl / ³⁴S / ²⁹Si / ³⁰Si line absent (or low) at its EXACT offset within max(1 ppm, 4σ) where the file's own **self-calibration** on the ¹³C / ¹⁸O lines of its committed CHON rows says it would show (under 30 calibration lines nothing is contradicted; a side-lobe artifact is no confirming line); TOF class: Br / Cl by the ion's own M+2 line, with a width model, no S / Si verdict (a picked line under its prediction is reported `low`, with its share, not `absent`); unknown class or the trace sample: no isotope verdict — and when a widened proposer other than pass 7 put a monoisotopic P / I in a context that budgets it at 0 (every class). Si pinned by a C₂H₆OSi ladder neighbour is exempt; F stays with the CF₂ rule; "unobservable" leaves the budget demote's lead. One `plausibility_audit` row per cleared peak. At the batch merge, an Orbitrap-class REQ veto on an element-signature line removes the merged reading (`docs/MERGE.md` §3 step 6a) |
| degeneracy    | **honest mass-degeneracy count** (`degeneracy.apply_degeneracy`, before tiers): re-count the distinct plausible IONS in the calibrated window over what THIS run could have committed -- its channels (the adducts it scored), its context's element budget (a zero cap raised only by a contaminant family the file opened) plus the curated formulas, no element box (C / O to the context's grid limits); stamps `degeneracy_density` + note (unique / mass-degenerate+tie-set / MASS-SATURATED; a commit outside that space gives a lower bound, and under three ions `not measured`, NaN). The tier engine consumes this -- an uncorroborated mass-degenerate commit is capped at Candidate |
| evidence      | **evidence level** (`evidence.apply_levels`, after every tier/demote stage, the reflist rescue, the ion-only stage and the final envelope sweep; before `timeseries`): the evidence scale (CIMS-adapted Schymanski) on every committed M0, for Orbitrap-class width models and, on its merged levels, a TOF-class batch with a fitted TOF axis (any other TOF-class or class-less run reads `NA`, not assessed). Step 0 sorts out reagent ions and rejected readings (5b); step 1 establishes the ion (no competitor left in the calibrated window after the isotope-line tests and CH2/CF2 series exclusion, else 5a); step 2 asks whether the neutral / adduct split is pinned (only decomposition over the run's adducts with the side channels locked, the 15N label, the amine gate); **3c** = pinned (4b or 4a) + exactly one compound for the neutral formula in the installed name universe, named by a lifting source (no positive fact needed on an Orbitrap; a TOF keeps it under `tof_3c_base=4a`; with no universe installed nothing reaches 3c by name, except under the level option `rule = legacy` -- `peaky universe build` + `install`; every known name is listed in `universe_candidates`), **4a** = pinned + a positive fact (own in-band isotope line of the neutral's elements, the 15N label, a route; NH4 tracking is a tag only and leaves the split open), **4b** = pinned, no fact, **4c** = the ion formula only (split open or an ion-only channel); two routes, ladders, class lists and other-source partners are tags with their base rates. Columns `evidence_level`, `evidence`, `would_lift`, `competitors_left`, `tags`, `context`, `context_source`, `claim`. The file is levelled alone here (every minimum 1); a batch levels its pooled per-file ledgers and stamps the merged ledger by `(neutral, adduct)`. Beside the level, `claim` = what it lets a reader say: **identified** (2c, 3c), **neutral** (4a, 4b; 3b), **ion** (4c) or **tentative** (5a, 5b, no level), plus the buckets `reagent` and `not assessed` — a separate verdict from the tier, read by nothing upstream (`batch_summary.json['claims']`; the workbook's first sheet, **By claim**; the PDF's Claims page). `docs/EVIDENCE_LEVELS.md` |
| audits        | 13C carbon-clamp (pre-pass-4 + post), Br-doublet repair, calibrated mass gate                                                                                                                                                                                                                                                                                                                                                                                                     |

## Chemistry rules (enforced + regression-tested)

- **DBE on the neutral**: non-negative INTEGER + Senior's rule. Half-integer is
  an ion-only artifact (deprotonation), so organic nitrates pass as neutrals.
- **Halogens count as hydrogens** everywhere: DBE, and the Van Krevelen ratio
  uses `(H+F+Cl+Br+I)/(C+Si)` (Si is a C-equivalent backbone atom).
- **Structural oxygen cap**: `O ≤ 2·(C+N+S+P)+4` (valence, not a Van Krevelen
  prior — kills `C3H5ClO17`-type mass-fits; real HOMs pass).
- **Reagent-halogen policy**: the reagent halogen's ION isotope can't prove it
  sits in the NEUTRAL (covalent `X(Br)[M-H]⁻` ≡ `Y·HBr·Br⁻`). The complexity
  prior on the reagent element is never waived by isotope confirmation, and
  anchor·HX clusters are resolved as clusters of the bare analyte.
- **Isotopologue-gated heteroatoms**: a neutral S/Cl/Br needs its Mascope-
  confirmed ³⁴S/³⁷Cl/⁸¹Br or its complexity skepticism is not waived; a widened
  search's S/Cl/Br/Si whose own line the file's peak list contradicts is cleared
  (`element_evidence`), and an off-budget P / I stands only on a pass-7
  certificate that is more than a two-channel reagent-acid pair.
- **Organonitrate skeletons (nitrate Orbitrap runs)**: an -ONO₂ / -NO₂ group adds
  N, 2 O and one DBE, so with the run-level `nox_skeleton` switch the Van Krevelen
  windows and the O-monster / heteroatom / carbon-cluster demotes also read the
  carbon skeleton of up to three groups (Ceff ≥ 3) and pass a formula when any
  reading fits; `small_acid_band` widens the windows of C3-C4 polycarbonyl acids.
  `contexts.run_profile` turns both on only for the NO3 / NO3_15N reagents on an
  Orbitrap-class run in a context that opens organonitrates (never a TOF, an
  unknown class or the trace sample); a skeleton-only `[M-H]-` reading yields to its
  same-ion `[M+NO3]-` twin. Recorded as `context_flags` (per file, per batch). A row
  whose outcome the skeleton changed -- admitted through it by a proposer that runs
  the context filter, or spared the carbon-cluster / mass-degenerate O-monster demote,
  or re-arbitrated on it, or standing on such a row (a ladder fill's anchor, a
  completion row's sibling) -- is Candidate, never Assigned (MS1 cannot confirm the
  chemistry the reading presumes; on deuterium-labelled data 14N3 is C2 + D + O
  within 0.2 mDa); curated readings are exempt. `tier_reason` says how, per file and
  on the merged row (`stats["nox_skeleton_gate"]`).

## Outputs

**Batch runs** write one versioned folder (`<slug>_<UTC>Z/`) with subdirs
`figures/` `tables/` `report/` `data/` + `merged_ledger.csv` / `run_manifest.json`
/ `batch_summary.json` / `per_file/` at the root — full reference in
**[`docs/OUTPUTS.md`](docs/OUTPUTS.md)**. The **single-sample** `assign` files:

| file                | contents                                                                                                                                                                                                                                                                                                                                                      |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `_ledger.csv`       | every peak: **role** (M0 / iso_child / reagent / **artifact** / unexplained), formula, adduct, scores (incl. arbitration `eff_score`/`eff_margin`/`tied`), ppm, confidence, **tier + tier_reason + candidate_density + degeneracy_density/degeneracy_note + evidence_level / evidence / would_lift / competitors_left / tags / context / context_source / claim + ion_only_of** (the `[M-H]-` parent of an ion-only `[M]-.` row), provenance, commentary, alternatives, isotopologues (reagent rows now carry their `ion_formula`) |
| `_assignments.xlsx` | **By claim** (with levels) · Summary · Read me (legend) · **Assigned** · **Candidates** (one row per candidate formula) · By evidence level · Unassigned (evidence-characterized) · By class · Unique formulas · Isotopologues · Peak ownership (all peaks) · Target list · Reagent ions — styled: frozen headers, autofilters, number formats, tier/confidence color chips                                  |
| `_summary.md`       | narrative + top assignments + coverage                                                                                                                                                                                                                                                                                                                        |
| `_manifest.json`    | module versions, prescan, series evidence table, per-pass timing                                                                                                                                                                                                                                                                                              |
| `_gka.html`         | interactive rotating-GKA widget (see below)                                                                                                                                                                                                                                                                                                                   |

## Interactive rotating-GKA widget

`python3 scripts/gka_widget.py LEDGER.csv [-o out.html] [--ppm 2]` → a
self-contained HTML (no server). Slider rotates the scaling factor X so
homologous series flatten into horizontal rows; peaks colored by status
(backbone / low / unassigned). Band detector uses the mass-accuracy-derived
tolerance `δGKA ≈ (X/mass(R))·δm`, `δm = ppm·(m/z)·1e-6`. Use it to spot
structure (CF₂ contaminant ladders, oxidation series) the auto-detector did not
already open. `peaky assign` emits one per run (plus a second over the unexplained residual).

## Diel (time-of-day) composition figures

`python3 scripts/diel_classes.py --run-dir <RUN_FOLDER> --label 'NO3 CIMS' --tz-offset -5`
→ `figures/story_<tag>_diel_{composite,individual}.png`. Per-ion HOUR-OF-DAY
profile (median within each local hour on log intensity, normalised to the ion's
own mean) grouped by backbone class (`cluster.formula_class`): the **composite**
overlays one median line per class; the **individual** small-multiples show every
ion's profile (thin) + class median (bold), one panel per class. `--tz-offset H`
sets local time (UTC+H; CDT = −5), `--tier {assigned,all}`, `--classes` to
restrict panels. Reveals the oxidation-state→time-of-day clock (daytime
photochemistry builds oxygen ~13–15 h; nocturnal reduced fatty acids ~03–05 h;
semivolatile chloroparaffins lag to ~17 h). Pure helpers `load_ion_diel` /
`diel_profile` / `peak_hour` are importable. Also accepts `--ledger/--ts-parquet`
directly instead of `--run-dir`.

## Module map (`peaky/`)

| module                | role                                                                                                                                                                                                                                                                                                                                                                                                                     |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `chemistry.py`        | masses (incl. positive adducts: `[M+H]+`/`[M+Na]+`/`[M+NH4]+`/urea), formula algebra, grid (integer-DBE / Senior / O-cap), complexity penalty, grid cache                                                                                                                                                                                                                                                                |
| `contexts.py`         | context profiles (incl. positive `uronium` + `polarity`/grid-width fields) + plausibility filter + contaminant families (incl. long-PDMS `pdms`)                                                                                                                                                                                                                                                                         |
| `ledger.py`           | the peak DataFrame + invariants + commit API                                                                                                                                                                                                                                                                                                                                                                             |
| `io_mascope.py`       | the ONLY Mascope I/O: peaks, cheminfo, parallel `match_compounds` + per-isotopologue parser, adduct detection, `estimate_offset` (rough pre-calibration)                                                                                                                                                                                                                                                                 |
| `io/replay.py`       | record / replay of a run's server answers: `peaky batch --record`, `peaky replay <run dir>` (offline; a miss stops the run). See `docs/REPLAY.md`                                                                                                                                                                                                                                                                        |
| `isotopes.py`         | prescan fingerprint → grid constraints; **`isotope_pattern()`** envelope predictor (per-element convolution)                                                                                                                                                                                                                                                                                                             |
| `series_gka.py`       | GKA/Kendrick math, repeat units, propagation                                                                                                                                                                                                                                                                                                                                                                             |
| `ladders.py`          | pass-6 anchored homolog/oxidation ladder gap-fill                                                                                                                                                                                                                                                                                                                                                                        |
| `series_detect.py`    | automatic decoy-controlled series detection + chain extraction                                                                                                                                                                                                                                                                                                                                                           |
| `reagents.py`         | reagent-cluster library + labeler (Br isotopologues; positive `[urea_n+H]+`; records `ion_formula`)                                                                                                                                                                                                                                                                                                                      |
| `passes/` (package)   | arbitration (complexity + **calibration-aware off-trend penalty**) + the pass director + offset-tolerant `calibrate`/`confidence_label`/`relabel_confidence` + polarity-aware pass-0. Split: `directors.py` (pass drivers + known-species registry), `core.py` (`arbitrate`/`calibrate`/`commit_winners`/`confidence_label`/`relabel_confidence`/`z_of`), `postprocess.py` (iso-envelopes, audits, composites, demotions), `config.py` (`PassConfig`)                                                                                                                                                                                                                                     |
| `residual.py`         | Pass 4 residual explainer                                                                                                                                                                                                                                                                                                                                                                                                |
| `siloxane.py`         | dedicated PDMS/siloxane-ladder assignment (+C₂H₆OSi spacing + ²⁹Si/³⁰Si envelope, late + locked)                                                                                                                                                                                                                                                                                                                         |
| **`certified_neutral.py`** | PURE certified-neutral core: `channel_offsets` (adduct + cluster-ladder offsets, alias de-dup), `find_certificates` (>=2-channel convergence -> `Certificate`, parsimony selection), `enumerate_certified` (expanded P/S/Cl box for a certified mass ONLY), `ts_covariation` (optional batch-TS corroboration), `corroboration_count`. Pipeline entry `run_pass_certified` (passes/directors, pass 7); standalone `scripts/certify_neutrals.py` (offline certificate table / full oracle mode) |
| `analyte_viz.py`      | **consistent** Van Krevelen + raw time-series from a ledger + batch TS (one row per neutral, RAW intensity, changing-cv threshold). **`render_van_krevelen_full`** = EVERY assigned peak by CHO/CHON/CHOS backbone (Si/F/halogen folded in). `attach_dynamics(bin_minutes=)` for short batches. CLIs: `scripts/analyte_plots.py`, `scripts/analyte_widgets.py` (interactive HTML)                                        |
| `degeneracy.py`       | honest mass-degeneracy measurement over the run's own channels and committable element space (`degeneracy_density`/note); analytic per-peak enumeration, no grid |
| `cleanup.py`          | residual cleanup: isotope-confirmed recovery, bromide-cluster labelling, ringing-artifact flagging, satellite reclaim, **`prefer_amine_over_ammonium`** (positive: THREE-WAY time-tracking gate — keep `[M+NH4]+` adduct that tracks a shaped parent, re-read a weak X to the `[M+H]+` amine otherwise (fails to track, parent absent, weak or flat: the same ion, so the tier stands and the split stays the level's); a multifunctional X keeps its adduct by default, a tracking weak X is noted (tier kept); Si + `protected`-provenance + valence overrides); **plausibility demotes** `demote_implausible_carbon` / `demote_implausible_ionization` / `demote_speculative_residual` + `relabel_reagent_halocarbons` (Br-reagent-gated)                                                                                                                                                                               |
| **`reflists.py`**     | curated, self-describing **reference-peaklist** catalog (`peaky/data/peaklists/`: metadata + version + references + provenance) — `load_catalog`/`active_lists` (context-gated; contaminants always on), `match_assigned` (selection-prior corroboration), `rescue_unexplained_by_reflist` (mass-match → server re-score → commit-if-confirmed, else tentative Candidate). Soft + provenance-tagged; never overrides an isotope-scored Assigned. The lists' assignment roles are one switch, `--list-roles` (`ListRoles`, `list_roles_of`, `acting`; `off` = names only is a new CLI run's default, `on` restores prior / exemption / rescue / re-arbitration; `docs/LISTS.md`) |
| **`io/publish.py`**   | `peaky publish` -- translate a ledger into Mascope's run-import contract and upload it (chunked assembly, row-offset idempotency, resume via `--import-id`). Sends peaky's own verdict as `engine_tier` and **no** `tier` (the server derives that), resolves adducts to ionization-mechanism ids, excludes synthetic sub-peaks. See `docs/PUBLISH.md` |
| **`admission.py`**    | the admission gate — which peaks are ELIGIBLE for formula search at the eight gated sites (pass-1 grid, pass-2 series growth, pass-3 families + its two cluster resolvers — the five callers of `directors._target_peaks` — plus ladder gap-fill, residual stage B, siloxane ladder): `bin_occurrence` (the per-PEAK occurrence table from the batch time series at `sampling.BATCH_TOL_PPM`, built on `batch/traces.PeakIndex`), `otsu_threshold`/`auto_threshold`/`resolve_threshold` (the batch-derived, trace-weighted persistence threshold, clamped 0.25–0.75), `lookup_occurrence` (the table's own rule), `derive_height_cutoff_x_edge` (the batch-derived brightness floor), `admissible` (height ≥ gate OR occurrence ≥ threshold), `stamp_admission` (per-peak `occurrence` + `admitted_by`), `why_off` (which of the four reasons the persistence path is off) |
| **`batch/traces.py`** | the ONE trace primitive over the m/z-sorted batch peak list: `PeakIndex` (per-peak `occurrence` sweep, `occurrence_at`, `coverage_at`, `members`, `mean_shift` re-centring with a drift cap, `scatter_ppm`, per-sample noise edges), `batch_scatter_ppm` — serves the admission table and the trace reconciliation of the merged ledger (`timeseries.recentre_ledger` / `collapse_trace_labels` / `stamp_tolerance`) |
| **`sampling.py`**     | THE RULE — `select_cover_samples` (greedy presence set-cover over m/z bins, prevalence ≥2, marginal-gain stop) for batch + pool assignment                                                                                                                                                                                                                                                                                              |
| **`assign_batch.py`** | `run(batch\|peaks, ts_peaks=, amine_r_min=)` — assign the reps, keep per-file ledgers, offset-aware merge (`align`) + jitter table; applies the positive amine gate at merge level (three-way time-tracking)                                                                                                                                                                                                                                       |
| **`cluster.py`**      | correlation clustering (log-corr, COMPLETE linkage r>0.6, signed distance) → `render_a4` A4-portrait paginated panels + remaining-peaks overview. **Flatness gate** `split_varying`/`render_flat_panel` (cv<`FLAT_CV` bunched, not clustered). `render_changers` = A4-portrait big-standalone-changers page. `write_cluster_workbook(when=)` — byte-reproducible per-cluster XLSX (timestamps pinned to a FIXED content epoch, not the run time) |
| **`composition.py`**  | report composition accounting (pure): `signal_by_backbone` (intensity-weighted CHO/CHON/CHOS), `amine_shadow_stats`/`collapsed_composition` (the [M+NH4]+/[M+H]+-amine degeneracy two-way), `top_species_by_signal`, `oligomer_flag` (high-C high-O HOM-dimer candidates)                                                                                                                                                |
| **`plausibility.py`** | chemical-plausibility QC: `scan(merged, polarity)` flags Candidate-only mass-coincidence formulas (high heteroatom / very low H/C / wrong-mode halogen); Assigned never flagged (powers the `scrutiny` report section)                                                                                                                                                                                                 |
| **`pdf_report.py`**   | STANDARD iterable PDF report (uniform A4) — `build()` over `SECTIONS=[cover, findings, coverage, composition, scrutiny, gka, families, changers, clusters, methods]`, ctx loaded once. PDF filename = `report_<run_id>.pdf`                                                                                                                                                                                              |
| **`gka_figure.py`**   | STATIC GKA findings page: per-family small-multiple Kendrick mass-defect plots (`render_gka`), each rotated to flatten its homologous series into horizontal ladders. a family shows ONLY if it forms a series (`present_families`); contaminants (siloxane/fluorinated) need a short ≥2 ladder, else not plotted. Print counterpart of `scripts/gka_widget.py`                                                          |
| `profiles.py`         | `ReagentProfile` (Br/Ur/NO3: polarity/adducts/normaliser/context) + `resolve('auto', config=)`; `register()` / `load_config()` add reagents from a JSON/TOML file (`--reagent-config`) without forking the package                                                                                                                                                                                                       |
| `timeseries.py`       | **time-resolved disposition** (optional, `--ts-batch`): reagent-normalise a batch's per-sample peaks, cv_norm + family co-variation -> classify each M0 inlet-flat-background vs ambient analyte (a label; it never changes a tier)                                                                                                                                                                                      |
| `sidelobe_guard.py`   | the per-file Orbitrap side-lobe guard before pass 0 (`flag_orbitrap_sidelobes`: lobes → `artifact`, locked; stats `sidelobe_guard`); the rule on one peak list is `chem/sidelobes.py` (numpy only) |
| `satellites.py`       | heavy-line tests on one file's peak list: `twin_verdict` (window `twin_ppm`), the TOF M+2 primitive `heavy_line_verdict`, and the **element-evidence predicate** `element_evidence` with its per-file exact-offset calibration |
| `tiers.py`            | Assigned/Candidate tiering (margin, density, lattice/BrCl, **mass-error gate, CO₃-channel gate, degeneracy-aware**)                                                                                                                                                                                                                                                                                                    |
| `report.py`           | Excel / markdown / sheets                                                                                                                                                                                                                                                                                                                                                                                                |
| `assign.py`           | orchestrator + `PassConfig` + module manifest                                                                                                                                                                                                                                                                                                                                                                            |

## Testing & iteration

`pytest tests/` (or `for t in tests/test_*.py; do python3 "$t"; done`) — **the
offline suite must stay green**, no network (io_mascope live smoke gated behind
`MASCOPE_LIVE=1`). `python3 tests/test_smoke.py` is a 2-second no-creds install check.
Every module has a matching `tests/test*<module>.py`; CI (`.github/workflows/test.yml`)
runs the suite on 3.12–3.13 with no credentials. Add a test with each change; keep it green.
See `docs/ARCHITECTURE.md` for the design (ledger model, pass sequence, data
flow), `README.md` for the dev loop, and `docs/ROADMAP.md` for current state +
the open quality work + lessons.

## Publishing a run back into Mascope (`peaky publish`)

A finished ledger can be uploaded into Mascope as a first-class
`PeakAssignmentRun` -- same tables, same read model, same batch fold-in as an
in-app run, always attributed to the `peaky` engine. It then appears in the run
selector, the peak inspector, the batch Assignments overview and the
verification loop, beside whatever the in-app engine made of the same sample.
Full contract: `docs/PUBLISH.md`; the server's side is Mascope's
`docs/dev/sdk_peak_assignment.md` section 8.

**The point is the comparison, not the upload.** A published row carries TWO
tiers and they mean different things:

- `engine_tier` -- peaky's own verdict, on committed M0 rows only (null
  elsewhere, and absence is not agreement). peaky tiers mechanically: window
  uniqueness, corroboration, the degeneracy audit, O-count, F/H coherence.
- `tier` -- Mascope's banding of the row's *evidence* (fit x chemical
  plausibility) against the run's declared bands. **peaky does not send this
  at all**; the server derives it. Do not try to compute or supply one -- it
  would be a second copy of the server's own rule, and a copy that disagrees at
  a band edge refuses the whole import.

Rows where the two differ are the interesting ones (on a real run: 383 of 1412
verdicts, nearly all peaky demoting a peak Mascope's banding calls `assigned`).
The app filters on it with `tier_disagrees=true`.

Things that bite:

- **Always `--dry-run` first.** It translates and validates offline and reports
  what will land: rows, roles, both tier distributions, the disagreement count,
  and anything dropped. The only rules it cannot check without the server are
  peak existence and whether another run is in flight.
- **The ledger must be for ONE sample and the sample it was computed against.**
  Peak ids come from the sample's peak file; a merged/pooled ledger is refused,
  and a ledger computed before the sample's peaks were re-detected will fail
  peak existence (ids are not stable across a recompute).
- **Intensity is instrument-determined** -- heights for Orbitrap, areas for TOF.
  `--intensity auto` reads it off the sample and refuses to guess. Never
  override it to make an import go through: the wrong quantity silently
  mis-weights the sample in the batch overview and nothing can detect it.
- **Republishing creates a NEW run** (imports are append-only). Mascope keeps
  only the newest few completed runs per (sample, engine), so repeated
  publishing evicts older runs on that sample. Re-using `--import-id` resumes an
  interrupted upload; it does not overwrite a finished one.
- **An interrupted upload leaves an `importing` run that blocks the sample** --
  every later import and in-app assign for it -- until it is resumed with the
  same `--import-id` or deleted. The error message says which.
- Mascope owns the confidence numbers: `p_correct` and friends stay empty on an
  imported row, and `evidence` / `plausibility` are the server's own. peaky's
  numbers ride along under `provenance.engine_provenance`.

Contract drift against a real server is covered by
`tests/test_publish_contract.py` (opt-in: `MASCOPE_LIVE=1 MASCOPE_SID=<id>`).
It writes, so point it at a test or demo deployment.

## Gotchas

- **Keep `mascope-sdk` at the latest release** (`pip install -U mascope-sdk`, or
  re-run `uv tool install` for a tool install). peaky's I/O layer tracks the
  SDK's unified name-matching contract — batch names are passed RAW and match as
  case-insensitive literal substrings; only a compiled `re.Pattern` is a regex
  (the pool path) — and version skew makes batch resolution silently match
  nothing. After an SDK bump, the real-SDK tripwires in `tests/test_io_mascope.py`
  and `tests/test_batch_resolution.py` pin the contract.
- **`--batch` takes a batch name or id and is settled ONCE** (exact id > exact
  name > unique substring; an ambiguous name is refused, never pooled): the time
  series is loaded by the exact resolved name and the roster by id, so a batch
  whose name is a prefix of a sibling's (`Site A Ur 122-600` beside
  `Site A Ur 122-600 11`) selects itself alone, and a run addressed by id still
  gets a run folder and report cover named after the batch.
- `match_compounds` (plural); integer `mz_tolerance`; batched at 200, now scored
  concurrently (5 workers).
- `cheminfo` is flaky/slow and OFF by default (`cfg.use_cheminfo`) — the local
  grid is the primary, complete enumerator. It only adds compound names.
- Extra channels (e.g. `+CO3-`) must be passed as explicit `mechanism_ids`;
  the server's auto-select only covers the sample's own channels.
- `% signal explained` is a coverage metric, not a quality metric — see ROADMAP.
- **Time-series reagent-normalisation needs the reagent IN the measured mass
  range.** A positive urea-CIMS spectrum starting at 122 m/z excludes the main
  `[urea_n+H]+` ions (61/121); `timeseries.reagent_total` then normalises to a
  weak high-n cluster (or falls back to TIC, which is analyte-dominated → closure
  artifact). Check the reagent is actually measured before trusting cv_norm
  magnitudes / disposition timing; use RAW when no good normaliser exists.
- **Per-file assignment ≠ experiment assignment.** `assign.run` assigns ONE
  sample; a time-series event peak weak in that file is missed. For an experiment,
  assign the cover-selected subset of files and merge by m/z (`peaky batch`).
- **Cross-CIMS comparison is ionisation-selective**: Br⁻ and urea⁺ detect
  different compound sets; a matching formula need not be the same molecule.
