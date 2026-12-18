# Peaky

**AI-native analysis toolbox for Mascope.** Describe what you want in plain
language and get reproducible peak assignments, figures, and reports from
high-resolution CIMS mass-spec data — without writing notebook code.

Peaky sits on top of [**Mascope**](https://github.com/ultra-trace-systems/mascope)
(the open-source data platform / database) and turns
post-processing into a conversation: you ask, [Claude Code](https://claude.com/claude-code)
drives Peaky's deterministic pipeline, and the numbers come out the same every time.

```
Mascope   →  data platform   (the app + database; system of record)
Peaky     →  analysis layer   (this toolbox; assignment, clustering, reports)
Claude    →  the interface    (you drive Peaky by asking in plain language)
```

_Peaky is part of the [Mascope ecosystem](https://github.com/ultra-trace-systems/mascope)
— the SDK-powered, AI-driven power-user path alongside the Mascope web app._

## Getting started (2 minutes)

Using [Claude Code](https://claude.com/claude-code) or another coding agent?
Clone the repo, open your agent inside it, and paste:

> _"Set up Peaky from this clone: install it, run `peaky setup`, install the
> Claude Code skill (`peaky install-skill`), and tell me what to put in `.env`."_

Restart your agent so the skill loads, then just ask:
_"List my Mascope datasets"_ → _"Assign formulas for `<your batch>` with the
bromide reagent."_

Prefer to do it by hand? Follow **[QUICKSTART.md](QUICKSTART.md)**, or the
[Install](#install) section below.

## What it does

- **Chemical-formula assignment** — multi-pass, isotope-pattern-aware peak → formula
  annotation, with an **evidence level** (2c–5b on the evidence scale, a
  CIMS-adapted Schymanski scale for Orbitrap-class data; `NA` on a TOF without a fitted axis) on every
  committed formula and the **claim** it supports beside the tier — identified (the
  compound named), neutral (the neutral established among the run's declared
  reagent channels), ion (the ion composition
  established) or tentative. Produces a
  tiered Excel (Assigned / Candidate / below-assignability) with commentary, close alternatives, per-isotopologue scores, and a peak-ownership
  audit, plus an interactive rotating-GKA widget.
- **Batch pipeline** — assigns the presence set-cover subset (the samples that
  together hold the batch's m/z bins, chosen greedily with a marginal-gain stop),
  merges them with the files voting on each reading, runs a second, targeted
  selection for the bright bins the cover never reached (the residual stage), stamps
  every spectrum of the batch from the merged ledger — predicted isotope satellites
  included — then builds time-series correlation clusters, a full Van Krevelen, and
  an iterable PDF report.
- **Reagent-aware** — bromide (Br⁻), urea/uronium (Ur⁺), and nitrate (¹⁴N / ¹⁵N)
  CIMS reagents are built in; add your own with a small JSON/TOML file, no code changes.
- **Literature-aware** — curated, provenance-tagged reference peaklists (α-pinene
  OH-oxidation HOM, common MS contaminants, NORMAN suspect lists) name what a run
  finds. By default a new run uses them for names only: they never steer
  assignment. `--list-roles on` lets the acting lists corroborate near-ties and
  rescue mass-matched unexplained peaks, always re-scored by Mascope before commit
  and never over the isotope evidence ([docs/LISTS.md](docs/LISTS.md)). The 3c
  level names a compound when a local name universe, built on your machine from
  the integrated chemical lists (`peaky universe build` / `install`), holds
  exactly one compound for the formula ([docs/EVIDENCE_LEVELS.md](docs/EVIDENCE_LEVELS.md) §7).
- **Data curation** — the write side of the Mascope API (create / rename / copy / move
  workspaces, datasets, batches, samples), so you can _organise_ a campaign, not just
  analyse it: split a run by time window, pull background/zero samples into their own
  batch, copy a subset into a new dataset. Name-driven, dry-run-safe, delete-gated.
  See **[docs/DATA_CURATION.md](docs/DATA_CURATION.md)**.
- **Reproducible by construction** — same inputs → same bytes out (determinism tests,
  byte-stable workbooks/reports), so any figure or assignment can be regenerated exactly.

## What it is (and isn't)

Peaky is a deterministic Python toolbox with two faces:

- a **natural-language interface** — installed as a Claude Code skill, you drive it by asking; and
- a **CLI** (`peaky`) for scripted / headless runs.

Mascope's scoring maths is the only scorer — run in-process by default via
`mascope_tools` (same IsoSpec + `score_pattern_v2`), with the network `match_compounds`
as an opt-in fallback — and the chemistry gates (integer DBE, Senior, O-cap,
evidence-gated heteroatoms/halogens) are structural. **No LLM is in the assignment
loop** — the AI orchestrates, it never does the chemistry — which is
why results are reproducible and auditable. It is not an autonomous agent; you stay
in the loop and it asks when a choice (reagent, cutoff) actually matters.

**On TOF data** the evidence levels of 0.10.0 are not assessed (`NA`), and the tier
rests on mass and isotope evidence. Where the formula space is crowded — at higher
m/z, and at any m/z on a low-resolution TOF (R of a few thousand) — mass alone
cannot separate formulas: treat an Assigned reading without isotope support as
mass-only. Isotope support is the line the ion's formula demands (reagent atoms
included) at the predicted ratio: ⁸¹Br about 1:1 for one Br, 1:2:1 for two, a ¹³C
satellite that matches the carbon count. An isotopologue row in the ledger is not
support by itself, and at higher m/z on a TOF even a present line is weak evidence.
A TOF-class batch marks these rows itself: `mass_only` on the merged ledger flags
an Assigned reading that no attached isotope line of the neutral's own elements
supports, at its expected height, in any file that assigned it (a reagent's own ⁸¹Br
twin shows the adduct, not the neutral; known species are exempt). The flag is
information — tier and level are unchanged — and at or above m/z 350
(`--tof-flag-mz`) its reason says the formula space is saturated there; an unflagged
reading there is not supported either ([docs/OUTPUTS.md](docs/OUTPUTS.md)).

**Very bright ions on a high-intensity Orbitrap** can sit about +0.6 to +1.0 ppm
off their formula's mass while their own isotope lines sit on centre; the pattern
score then falls low enough that 0.10.0 commits no reading for them, so a batch's
brightest analytes can be left without a formula rather than misassigned.

## Install

Needs Python ≥ 3.12. Everything (including `mascope-sdk`) installs from public PyPI —
no private index, and **no Mascope account is needed just to install or to run the
offline tests.** (On PyPI the distribution is **`mascope-peaky`** — `peaky` was
taken; the import package and CLI are still `peaky`.)

```bash
git clone https://github.com/ultra-trace-systems/peaky.git
cd peaky
python3 -m pip install -e .          # registers the `peaky` command (and `mascope-assign` alias)
peaky setup                          # creates .env + output/, verifies, prints what to do next
```

`peaky setup` turns the clone into a **self-contained workspace** and tells you
what to do — re-run it any time:

```
peaky/                 ← the workspace (= your clone)
  .env                 your Mascope creds (URL + token)   ← edit this
  output/              every run's results land here  (PEAKY_OUTPUT_DIR)
  peaky/  scripts/     the package + helper scripts
  SKILL.md             Claude Code skill instructions
  docs/                ARCHITECTURE / ASSIGNMENT / OUTPUTS / ROADMAP
```

`pip install -e .` resolves the conservative version ranges in `pyproject.toml`.
For the **exact pinned versions** validated in CI, use the lockfile instead:
`uv sync`. `uv.lock` is the single source of truth for pins — there is no separate
`requirements.txt`. A no-network smoke check: `python3 tests/test_smoke.py`.

### Credentials

`peaky setup` created a git-ignored `.env` in the repo root — edit it with your
Mascope server URL + API token (from the Mascope web app's account / API settings):

```
.env  ->  MASCOPE_URL=...   MASCOPE_ACCESS_TOKEN=...
```

Prefer a shared location? Use `~/.mascope/.env` instead, or just `export MASCOPE_URL=…
MASCOPE_ACCESS_TOKEN=…`. Search order: `--env` / `$MASCOPE_ENV` > repo-root `.env`
(or cwd) > `~/.mascope/.env`.

## Run it with Claude Code (natural language)

Peaky ships as a Claude Code **skill**. Install [Claude Code](https://claude.com/claude-code),
register the skill (cross-platform — copies `SKILL.md` into your skills dir), restart
Claude Code, and just ask:

```bash
peaky install-skill      # -> ~/.claude/skills/peaky/SKILL.md   (re-run after editing SKILL.md)
```

Then, in Claude Code, ask in plain language — the skill triggers automatically:

> - "List my Mascope datasets."
> - "Assign formulas for `<your batch>` with the bromide reagent."
> - "Run the batch pipeline on `<your batch>` and build the Van Krevelen + PDF report."
> - "Why are these peaks unassigned?"

Claude reads `SKILL.md`, picks the right reagent and parameters, runs the
deterministic pipeline locally, and shows you the assignments / figures / report.

**The mental model** (paste this if a fresh Claude needs orienting): _Mascope =
data + scorer. Peaky = analysis. Claude = interface._ Mascope's `match_compounds`
is the **only** scorer — Peaky enumerates candidate formulas, hands them to
Mascope, and arbitrates; the chemistry gates are structural; **no LLM is in the
assignment loop**, so every run is reproducible and auditable. Claude orchestrates
(picks the reagent, runs the pipeline, reads results back) — it never does the
chemistry. Heavy work runs on the **host Python** (which has `mascope-sdk`) via the
Bash tool / `peaky` CLI — never transport peak tables through an MCP into context.

## Run it from any MCP client (ChatGPT, Cursor, Claude Desktop)

Claude Code is the most direct interface (it runs the CLI for you), but any
[MCP](https://modelcontextprotocol.io) client can drive Peaky too:

```bash
pip install 'mascope-peaky[mcp]'
peaky mcp                       # streamable-HTTP on 127.0.0.1:8765
peaky mcp --transport stdio     # for a local stdio client (Claude Desktop)
```

It exposes the pipeline as tools — `list_*`, `certify_neutrals` (offline),
`assign_sample` / `run_batch` (background jobs). The server runs **host-side**:
`io_mascope` stays a direct in-process HTTP client, so peak tables never cross
the MCP boundary and your credentials never leave the host. For **ChatGPT**
(Developer Mode connectors speak SSE / streamable-HTTP over a URL, not
localhost), expose it through a tunnel — full setup, incl. the ngrok +
connector steps, in **[docs/MCP.md](docs/MCP.md)**.

## Run it as a CLI (scripted)

```bash
peaky list datasets
peaky list batches  --dataset "<your workspace>"
peaky list samples  --batch "<your batch>" --dataset "<your workspace>"

# one sample
peaky assign --sample-id <ID> --reagent <Br|Ur|NO3|NO3_15N|I|EasyIC|LUMO_neg|NH4_15N|NH4_14N|PAm|auto> \
    --output-dir ~/peaky-output/<name>

# a whole batch (presence-cover subset -> merge -> clusters -> Van Krevelen -> PDF)
peaky batch  --batch "<your batch>" --dataset "<your workspace>" \
    --reagent <Br|Ur|NO3|NO3_15N|I|EasyIC|LUMO_neg|NH4_15N|NH4_14N|PAm|auto> --out-dir ~/peaky-output --jobs 6 --progress

# measure a batch's mass axis against formula-certain reference ions BEFORE assigning
# (offset / trend / drift / blending, with the remedy each implies; --ts = offline)
peaky mass-qc --batch "<your batch>" --dataset "<your workspace>" --reagent NO3 --out ./qc
peaky mass-qc --ts <run>/per_file/_batch_ts.parquet --reagent Br

# TOF batches: the rolling centre and per-trace stamping window (off by default),
# or (EXPERIMENTAL) assign the persistent ions ONCE from their centred traces instead of a file cover
peaky batch ... --rolling-centre
peaky batch ... --trace-first --resolving-power 6500

# publish a finished ledger back into Mascope's run ledger (run selector,
# peak inspector, batch overview) — --dry-run translates and checks, sends nothing
peaky publish output/<run>/<sample>_<stamp>_ledger.csv --dry-run
peaky publish output/<run>/<sample>_<stamp>_ledger.csv

# MS2 (Mascope >= 1.8): what each sample holds, then energy-resolved spectra +
# isolation-window tables per sample (docs/MS2.md §10); then, offline, breakdown
# curves, E50s and fragment attributions for the window ions you name (§11)
peaky ms2 list    --batch "<your batch>" --dataset "<your workspace>"
peaky ms2 extract --sample-id <ID...> --out-dir ~/peaky-output
peaky ms2 extract --sample-id <ID> --per-scan      # + the scans behind each spectrum (§12)
peaky ms2 files   --instrument <NAME> --since 2026-09-11T10:00 --check   # raw files; tMS2 ones
peaky ms2 extract --file <FILE_ID> --inclusion-list <list.csv> --polarity +   # rebuilt per scan
peaky ms2 analyze --run-dir ~/peaky-output/ms2/<ID> --ion 137.1323=C10H17+
# a folder with the per-scan tables also gets each curve's scan-to-scan spread and an
# E50 interval (--bootstrap N, default 1000; §11.11)
# with each ion's adduct, its product channels (ms2_channels.csv) and a heuristic binding
# class -- adduct, cluster, covalent (ms2_classes.csv; §11.13)
peaky ms2 analyze --run-dir ~/peaky-output/ms2/<ID> --ion 155.1559=C10H20^N+ --reagent NH4_15N  # or --adduct '[M+^NH4]+'
# formulas MS1 cannot tell apart: which one the products support (ms2_arbitration.csv; §11.14)
peaky ms2 analyze --run-dir ~/peaky-output/ms2/<ID> --rival 315.106=C8H28^NO4Si4+,C10H20^NO10+

# organise data — the write API (--dry-run previews, sends nothing; deletes need --yes)
peaky curate tree --deep                                  # read the workspace/dataset/batch layout
peaky curate new-dataset  --workspace "<ws>" --name "<name>"
peaky curate copy-samples --sample-ids <ID...> \
    --to-workspace "<ws>" --to-dataset "<ds>" --to-batch "<batch>"
```

`--reagent` forces the analyte channels (`auto` reads the sample's server matches
and stops with an error when none names a reagent; pass `--reagent` then).
Extra adduct channels (side channels) are declared per reagent and closed by
default: only `Ur` opens one, `[M+NH4]+`, which the batch's amine gate keeps or
re-reads as the protonated amine. `--side-channels ADDUCT ...` opens exactly the
channels you name instead (e.g. `--side-channels '[M+CO3]-'` on a source with a
bright CO3- ion) and `--side-channels none` closes them all; what each file opened
is recorded in `batch_summary.json` (docs/REAGENTS.md §3b).
On an Orbitrap a few precision gates run by default, keyed on the run's instrument
class: weak same-spectrum side lobes of a much brighter line are marked `artifact`
before any pass sees them (`--no-sidelobe-guard` keeps them assignable), a merged row
that is another merged ion's isotope line at its expected ratio leaves the merged
ledger (`--no-isotopologue-gate` keeps it; `tables/isotopologue_rows.csv`), and a
nitrate-reagent run reads the carbon skeleton of organonitrates against its Van
Krevelen windows. A Br / Cl / Si / S that a widened search proposed is cleared when
its own isotope line contradicts it (Orbitrap: the exact-offset line; TOF: the
Br / Cl M+2 line), and a P / I the context budgets at 0 stands only on a pass-7
certificate that is more than a reagent-acid channel pair; a cleared peak is locked
as unexplained (docs/ASSIGNMENT_DETAIL.md §3.6b, docs/MERGE.md §3).
`peaky mass-qc` probes the 30-ion nitrate core (or the provisional bromide
ladder) in the batch time series and reports whether the axis
is flat, offset, curved, drifting or blended — an external yardstick, so a wrong
axis is caught before the engine self-calibrates on its own output.
`peaky batch` / `pool` go further on an Orbitrap (`--mass-axis auto`, the default):
the batch's own peaks lock a model of the axis (a smooth curve plus the steps an
Orbitrap's axis takes) and the series and every peak table are corrected before
anything is assigned; with `--axis-fingerprints auto` (the default) each sample's
served **axis fingerprint** -- Mascope's measurement of the band-wise m/z steps the
mass calibration left -- is read first and the steps taken out in front of the lock
model, applied only when a truth-free gate passes (`--axis-fingerprints off`
reproduces a run without them, `refresh` reads them from the server again past the
cached copies; `--axis-fingerprint-dir DIR` reads documents from disk).
docs/MASS_AXIS.md has the whole stage.
`--rolling-centre` lets each merged ion's centre roll along the batch where its
drift is resolvable and sizes its stamping window from its own scatter;
`--trace-first` (with `--resolving-power`, the instrument's R) builds the batch's
persistent traces, centres and gates them, applies the mass-qc wave, and assigns
them as one synthetic sample through the same merge, stamp and residual stages.
It is **EXPERIMENTAL**: on its one A/B it recovered about half the ions a file
cover found in two or more files and Assigned fewer of them, because the isotope
evidence that earns Assigned lives inside a spectrum and a trace sample averages it
away — use it for batch-level centred masses, not as a replacement for the cover path. `--no-residual` skips the second, targeted selection
(`--bright-sn` / `--residual-min-cps` / `--residual-k-max` tune it; the coverage rule: every unit at S/N ≥ 5
in any spectrum is held or named, `docs/SAMPLING.md` §3g). `--jobs/-j N` (or `PEAKY_JOBS`) assigns the selected
samples across `N` worker processes — ~3.5× faster on multicore, output identical
to a serial run; default is your physical-core count, `--jobs 1` is the serial
path. A live progress window — sample/stage bars, elapsed + ETA, and the run's stats +
total runtime when it finishes — **opens by default** when you run peaky at an
interactive terminal. `--no-progress` (or `PEAKY_PROGRESS=0`) turns it off, and
`--progress` / `PEAKY_PROGRESS=1` forces it on. The ETA is extrapolated over
completed samples, so a single-sample `peaky assign` shows elapsed alone (its one
sample completes when the run does); its bars still fill. While a batch's files are
being assigned the stats panel shows running per-file totals — samples done, M0 and
tiers (summed), the unexplained-peak share, peaks admitted by persistence — and reads
`pending merge` for the merge-level numbers, which the finished run fills in exactly
from its own summary. The finished window then stays up so those numbers can be read
— **at an interactive terminal**, or anywhere it was asked for explicitly
(`--progress` / `PEAKY_PROGRESS=1`) and a window actually opened, a `nohup` run with
`DISPLAY` set included — until you close it, press Ctrl-C (which closes it at once),
or `PEAKY_PROGRESS_HOLD_S` seconds pass (default 600; `0` disables the hold); the
terminal fallback never waits, so a pipe, a CI job or a skill-driven run cannot hang
on a window it cannot show. With no display it falls back to a one-line terminal
status, as it always does on **macOS**, where Tk driven off the process's main thread
aborts the run rather than raising. The default is interactive-only for the same
reason: a pipe, a CI job or a skill-driven run has nobody to read a window, so
scripted runs are unchanged. `mascope-assign` is kept as an alias of `peaky`.
`peaky publish` uploads a ledger into Mascope so a peaky run sits beside the
in-app engine's own on the same sample. The row carries **two** tiers: peaky's
own verdict (`engine_tier`) and Mascope's banding of the evidence (`tier`,
derived server-side and never sent). Mascope tiers by threshold where peaky
tiers mechanically, so the two disagree on real rows — which is the point, and
the app can filter on it. Mascope's tier column, tier strip and tier filter read its
own banding, so a row peaky holds Candidate can show there as `assigned` (the
publish summary leads with how many); peaky's verdict is the `engine tier` column
and the `tier_disagrees` filter. `peaky publish-batch <run_dir>` lands a batch
run's merged ledger on Mascope's batch ledger, where a row carries no verdict at
all, so it sends only the rows peaky holds Assigned unless you pass
`--include-candidates`. Details and failure modes:
**[docs/PUBLISH.md](docs/PUBLISH.md)**.

Step-by-step walkthrough: **[QUICKSTART.md](QUICKSTART.md)**. Reagent depth, the
module map, and chemistry rules: **[SKILL.md](SKILL.md)**.

## Validation

A release is validated on whole `peaky batch` runs of real CIMS data — both
polarities, Orbitrap and TOF — against yardsticks that do not rest on the
engine's own scores:

- **A frozen truth set per run.** Readings of each validation run are checked
  against the raw spectra (isotope lines, adduct partners, time behaviour), with
  the evidence computed outside the engine; each reading is reviewed, marked TRUE
  or FALSE, and frozen before the code under test changes. A release is scored on
  how many TRUE readings it still assigns and how many FALSE readings it assigns.
- **Decoy arms.** The engine is re-run offline on the run's brightest cover
  file(s) with every m/z shifted off its true mass (the mass-shift arm) and with
  the adduct set of the wrong chemistry (the wrong-adduct arm). A shifted peak
  that is still Assigned is false by construction, so the shift arm estimates how
  often the engine Assigns a mass with no true formula behind it, counted per tier
  and evidence level. It is reported below and above m/z 350, because a fixed
  0.35 Da shift lands in the empty mass-defect gap below ~350 and reads near zero
  there by construction; below it a ppm-shift arm (every m/z a few ppm off,
  the control's calibration kept) tests the formula grid. The wrong-adduct arm shows how readily the engine reads ions
  through chemistry the run did not have (some such readings are the same ion
  written another way).
- **Isotope checks.** The scorecard tests each Assigned reading against its own
  isotopologues: the carbon count its ¹³C satellite implies, whether the ledger
  holds the line each heteroatom of the ion demands (³⁴S, ³⁷Cl, ⁸¹Br, ²⁹Si), and
  whether satellites and adduct partners co-vary with their parent over the batch.

`scripts/scorecard.py` runs the decoy arms and the isotope checks on any run
directory ([docs/SCORECARD.md](docs/SCORECARD.md)); the truth sets belong to the
validation data and are not part of this repository.

**This release, measured.** Three whole batches run with the default
configuration (`peaky batch`, declared side channels, no patches): a
labelled-nitrate Orbitrap batch (12 files), a uronium Orbitrap batch (10 files)
and a bromide/nitrate TOF batch (28 files). The decoy arms ran on each batch's
brightest file; a rate is the shifted copies' Assigned readings over the
control's Assigned readings, counted once per shifted copy.

| batch | truth set: TRUE Assigned | FALSE Assigned | merged Assigned | shift decoy arm |
|---|---|---|---|---|
| labelled nitrate, Orbitrap | 38 of 41 | 0 of 12 | 506 | ±9 ppm: 51 of 662 (7.7 %); below m/z 350 48 of 660 (7.3 %) |
| uronium, Orbitrap | 35 of 42 | 0 of 8 | 644 | ±9 ppm: 9 of 796 (1.1 %) |
| bromide/nitrate TOF | 34 of 34 | 0 of 10 | 266 | +0.35 Da below m/z 350: 3 of 32 (9.4 %); at or above: 39 against the control's 23 |

On the TOF batch the shift arm Assigns more readings at or above m/z 350 than
the control does, so an Assigned TOF reading there rests on its mass alone; such
readings carry the `mass_only` flag rather than a demotion (196 of the batch's
266 Assigned readings, 50 of the 67 at or above m/z 350).

## Development

One ledger DataFrame (one row per peak; passes only fill/annotate), Mascope's scoring
maths is the only scorer (in-process by default), chemistry gates are structural. Every
change ships with a test, and the offline suite (no network) must stay green:

```bash
pytest tests/                        # or run any tests/test_*.py as a standalone script
```

CI runs the suite on Python 3.12–3.13 with no credentials.

- **How Peaky works** — the ledger model, pass sequence, data flow, module map:
  **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** (start here).
- **Assignment explained** (for a scientist): **[docs/ASSIGNMENT.md](docs/ASSIGNMENT.md)**.
- **Outputs** — every artifact, where it's stored, what it is: **[docs/OUTPUTS.md](docs/OUTPUTS.md)**.
- **Data curation** — the reverse-engineered Mascope write API + the curation engine:
  **[docs/DATA_CURATION.md](docs/DATA_CURATION.md)**.
- **Claude-Code operating instructions** — reagents, flags, chemistry rules:
  **[SKILL.md](SKILL.md)**.
- **Development history + open items**: **[docs/ROADMAP.md](docs/ROADMAP.md)**.
- **Release notes**: **[CHANGELOG.md](CHANGELOG.md)**.
- **Contributing**: setup, tests, conventions, and the one-time Contributor
  License Agreement: **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## License

Peaky is released under the **[Apache License 2.0](LICENSE)** — see [`LICENSE`](LICENSE)
for the full text and [`NOTICE`](NOTICE) for attribution. `mascope-sdk` and the Mascope /
Ultra Trace Systems platform are separately licensed and owned by their respective owners.
Contributions are accepted under the
[Individual Contributor License Agreement](https://github.com/ultra-trace-systems/cla/blob/main/ICLA.md)
— see [CONTRIBUTING.md](CONTRIBUTING.md#contributor-license-agreement).

## Citation

If you use **peaky** in your research, please cite the software using the
metadata in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository"
button) or the archived Zenodo release:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21058928.svg)](https://doi.org/10.5281/zenodo.21058928)

**Mascope** has its own DOI:

> Mascope at Zenodo: https://doi.org/10.5281/zenodo.21037634
