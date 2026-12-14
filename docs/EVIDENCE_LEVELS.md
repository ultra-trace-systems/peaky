# Evidence levels — how much a committed formula is worth

This is the contract of **the evidence scale of peaky 0.13.0** (the release is
the constant `evidence.SCALE_RELEASE`; 0.13.0 reads 3c by the name universe,
§7; 0.12.1 makes NH4 tracking a tag only,
§6.5; 0.12.0 is the level gradient, 0.11.0 the one scale
(`scale.PREVIOUS_SCALE_RELEASE`, claims schema 3), 0.10.0 the first release.
Ledgers of 0.10.0-0.12.1 read as they are: their letters are this scale's (a
0.12.x ledger shares 0.13.0's codes and claims schema; its 3c rows were made by
the pre-universe rule, a named context-list entry on a 4a, and it carries no
universe columns; a 0.12.0 ledger's tracked urea `[M+NH4]+` pairs read 4a / 3c
where 0.12.1 reads 4c), and the scorecard renders each older board row with its
own vector and takes no delta across releases (a board row's `scale` key keeps
0.12.x and 0.13.0 rows apart). The vocabulary lives in `peaky/assignment/levels/scale.py`, the
machinery in the `peaky/assignment/levels/` package, and the public entry
points in `peaky/assignment/evidence.py`. Where this document and the code
disagree, the code is the contract and the document has a bug.

**The rule behind the scale.** Every level-3 unlock must be evidence that has
been measured to carry formula-specific information. Everything else —
co-detection in two channels, a homologous ladder, a class list, another
source's sighting — is printed as a **tag**, with its measured base rate where
one exists, and is never itself a level unlock (§9). One designed exception to
"a tag moves nothing": two routes, a ladder or another source's partner can
ANCHOR the step-1 series exclusion (§5.4), which removes competitors and so can
lift a pair out of 5a. 3c is the one level that names: since 0.13.0 it reads
the name universe, not a list the run activated (§7). It asks whether the
pinned neutral formula has exactly one known compound, and moves no ion, no
split and no fact.

## 1. What a level is

`tier` says whether the engine is willing to *print* a formula (Assigned) or
only to *offer* it (Candidate). It is a verdict on the assignment. A level
says what the evidence behind a committed formula is worth, on the scale a
reader of an identification paper already knows — Schymanski et al. (2014),
*Environ. Sci. Technol.* 48, 2097 — numbered **downward, 1 = best**, adapted
to chemical ionization, where there is no chromatography, no fragment
spectrum, no library, and the reagent is part of the ion.

**The unit** is a pooled pair `(neutral_formula, adduct)` of one *source* (a
batch's pooled files, or one file alone, §10). The level is stamped on every
committed M0 row of that pair. Each pair takes the FIRST outcome that applies,
in this order: **reagent, 5b, 5a, 4c (ion-only), 4c (split open), 2c, 3c, 4a,
4b**. On this scale level 2
builds on 4a on every instrument: 2c needs the split pinned AND a positive
fact. Since scale 0.13.0 3c builds on a pinned
split, 4b or 4a: on an Orbitrap it needs no positive fact; on a TOF the level
option `tof_3c_base = 4a` (the default) keeps the fact (§7).

**The level gradient (scale release
0.12.0).** The old 4b held three different states. It is split by what the
evidence pins: **4a** ion unique, split pinned, >= 1 positive fact (the
split *measured* with a split fact; the ion confirmed and the split by
exclusion with ion facts only -- the fact families, §2.1.1), **4b** the neutral formula *by exclusion* (ion
unique, split pinned, no fact testable; every known name is a candidate in
`universe_candidates`, and a formula with exactly one named compound in the
universe reads 3c, §7), **4c** the *ion* formula only (the split open,
or an ion-only channel; the reason in `ion_only_why`, §2.1). The kind of each
fact behind a 4a / 3c / 2c / 3b is printed in `fact_kind` (13C, 34S, 37Cl,
81Br, Si, 15N label, route, ...). Step 1 of the gradient is a relabel:
no evidence rule moved, the old 4b rows read 4b or 4c by `split_pinned` and the
ion-only flag. The fact rules (batch per-spectrum checks as facts, the
max-file isotope test, the positive-mode route) come after it, each with a
truth count. Same-neutral carry-over (step 4) was built and withdrawn: a
co-variation link cannot tell the same neutral from a chemical relative, so
'other adduct' stays a defined, unbuilt fact kind. 3a and 3d stay defined and off: no rule
assigns them, so no output vector carries them.

| `evidence_level` | meaning (`LEVEL_MEANING`) |
|---|---|
| `1` | confirmed by an authentic standard in the same source and chemistry — defined, never assigned |
| `2a` | 4a plus a library spectrum match — defined, never assigned (placeholder wording) |
| `2b` | 4a plus MS2 diagnostic evidence that leaves one structure — defined, never assigned (placeholder wording) |
| `2c` | 4a, and the formula permits a single structure, shown by enumeration (e.g. HIO3, H2SO4; §7.2) — assigned (placeholder wording) |
| `3a` | data and a list agree — not a grade for now; defined, never assigned |
| `3b` | a class from the data on a 4a: an MS2 neutral loss that beats its own mass decoys on its channel; the row names the loss (§7.4) — assigned only where a source carries MS2 facts (placeholder wording) |
| `3c` | ion established, neutral / adduct split **pinned** (4b or 4a); **exactly one compound** is known for the neutral formula across the integrated lists of the installed name universe, and its name comes from a **lifting** source (§7); on 4a, `fact_family` names the facts. No positive fact is needed on an Orbitrap (`rung_base` 4b); on a TOF `tof_3c_base = 4a` (the default) keeps it. With no universe installed nothing reaches 3c by name (`rule = legacy` alone keeps the pre-universe 3c, §7.0). Said "named candidate" |
| `3d` | a homologous series — off; defined, never assigned |
| `4a` | ion established, split pinned, and a **positive fact** (§8; the kinds in `fact_kind`, their family in `fact_family`, §2.1.1): with a **split fact** (the 15N label, two routes co-varying above the run's bar, the same-air partner, the MS2 reagent release; NH4 tracking is a tag only since scale 0.12.1, §6.5) it reads "split measured"; with **ion facts** only (own in-band isotope lines of the neutral's elements -- 13C only at predicted S/N >= 10 inside the run's own band, or the fixed 0.5-2x band where the run has none) it reads "ion confirmed by a measured line, split by exclusion": an isotope line confirms the ion formula and cannot tell the split, so such a row's split stands by exclusion exactly as at 4b. Never "neutral measured" without a split fact. Under the level option `label_alone_4b = on` (§7.0; off by default) the 15N label alone is no positive fact: a row whose only 4a fact it is reads 4b, the label still pinning the split |
| `4b` | the neutral formula **by exclusion**: ion established, split pinned, no positive fact testable; every name is a candidate (`universe_candidates`) unless the formula has exactly one compound, named by a lifting source (3c, §7; on a TOF under `tof_3c_base = 4a` such a row stays 4b and says so) |
| `4c` | the **ion** formula only: the split is open, or the channel reads the ion only (an ion-only adduct, an acid cluster, a record-made row, a batch-level re-read); the reason in `ion_only_why` |
| `5a` | a competitor ion is left in the calibrated window (§5) |
| `5b` | rejected by a check (§4), or nothing could be enumerated or tested |
| `reagent` | a bucket, not a level: a reagent ion or reagent cluster (§4) |
| `NA` | a bucket, not a level: not assessed on this instrument class (§1.2) |

`LEVEL_ORDER = ["1", "2a", "2b", "2c", "3a", "3b", "3c", "3d", "4a", "4b",
"4c", "5a", "5b"]` (the one scale and its level gradient);
`LEVELS = ["2c", "3b", "3c", "4a", "4b", "4c", "5a", "5b"]` (the
ones that are assigned today; a level outside
them is never written, `decide.records`); `BUCKETS =
["reagent", "NA"]`. The pipeline assigns one level-3 rung, 3c: two routes,
ladders and class lists, which earlier drafts read as level-3 evidence, are
tags here. At levels 4 and 5 the letter is a rank; at levels 2 and 3 it is a
kind (where the evidence came from), never a rank. "One plausible structure by
judgement" is level 3, never 2b or 2c.

### 1.0 One vocabulary

`peaky/assignment/levels/scale.py` is the only place a level code is defined;
every reader and writer imports it. A reader that met a letter outside
`LEVEL_ORDER` ∪ `BUCKETS` reads the whole run as levelled on an older scale and
blanks every level of it (`scale.levelled_before_scale`, read by
`publish.levelled_before_scale`, `report.scale_view` and, restated,
`scripts/ab_compare.py`), so a code is added here before, or with, its first
emitter. **The vocabulary trap of 4c:** 4c was a pre-0.10.0 trunk letter
(exact mass only). The old-scale test therefore no longer keys on the letter
alone: a ledger is old-scale when it carries a `RESERVED_OLD_COLUMNS` column
(every pre-0.10.0 ledger wrote `evidence_axes` / `level_reason`), a letter this
scale does not define, or a reused code without the column its release always
writes (`REUSED_CODE_MARK`: a 4c without `ion_only_why` is the trunk letter).
A 0.12.0 4c is never blanked; a 0.10.0 / 0.11.0 ledger never wrote a 4c.
Besides the codes the module holds:

- `SOURCE_CODES`: which source may emit which code (MS1: 2c, 3c-5b, 4c included;
  MS2: 2a, 2b, 3b; a standard: 1) and `OFF_CODES` (3a: no grade 3a for now;
  3d: off -- both stay defined);
- `LEVEL_MEANING`, `LEVEL_SAY` (how to say it), `LEVEL_ROLE` (rank / kind),
  `LEVEL_TEXT` (the evidence string's opening) and `PLACEHOLDER_CODES`: the
  texts of 2a, 2b, 2c, 3a, 3b and 3d are placeholders (`[placeholder wording]`)
  until their wording is settled;
- the claim sets, one entry per code (`CLAIM_OF`; §1.1);
- the test sets `orbitrap` and `tof-provisional` (`TEST_SETS`, `test_set_of`);
- the legacy maps (`LEGACY_TRUNK`: trunk 4c / 4d → 4c; `LEGACY_MS2_TABLE`: the
  external MS2 review table's 4c → 4c; `legacy_level`): they read the ion
  formula only, the `ion` claim they mapped to (as the old 4b) before the level gradient. They
  run only on a ledger levelled before the scale, never on this scale's own 4c.
  Every other trunk code needs a re-level, never a relabel: its rule differs;
- the merge vote's private trunk codes and classes (`TRUNK_ORDER`,
  `TRUNK_VOTE_GOOD`, `TRUNK_VOTE_MID`, `TRUNK_VOTE_TOF_GOOD`; §13). The trunk
  codes 4c and 4d are retired: those readings read a held 4b
  (`VOTE_CROSS_HOLDS`), the classes unchanged (§13); a stored 4c / 4d is read
  by `legacy_trunk` (`TRUNK_LEGACY_CODES`), and `LEGACY_BOARD_LEVELS` is the
  scorecard's pre-0.10.0 board vector (`BOARD_LEVELS_0100`, `BOARD_LEVELS_0110`
  the 0.10.0 and 0.11.0 ones). The private trunk codes never meet this scale's
  4c: the vote reads its own decision (§13), and a stored trunk 4c is read
  there as the held 4b it became;
- the 5b reason fields' column names (`REASON_COLUMNS`, §2.1), the gradient's
  columns (`GRADIENT_COLUMNS`: `ion_only_why`, `fact_kind`, `fact_family`), their kinds
  (`ION_ONLY_WHY`, `FACT_KINDS`, `FACT_FAMILY`) and `SCALE_MARK_COLUMNS` (the eight columns a
  ledger on the scale has carried since 0.10.0: the test "is this ledger on the
  scale?" keys on these);
- the internal pass's tokens (`INPASS_ROUTES` `routes`, `INPASS_ROUTES_LISTED`
  `routes+listed`, `INPASS_LADDER` `ladder`, `INPASS_LADDER_LISTED`
  `ladder+listed`; before the one scale they were named 3b, 3a, 3d, 3a). They stay in
  memory (`INTERNAL_COLUMNS`) and are no level;
- the colours (`LEVEL_COLOUR`, `CLAIM_COLOUR`) and `RESERVED_OLD_COLUMNS`:
  `evidence_axes`, `level_reason` and `n_plausible_structures` mark an older
  scale, so no new field may take one of those names.

The why_code list (why a reading sits where it sits; one closed list in six
groups) is its sibling, `peaky/assignment/levels/vocab.py`;
`peaky/batch/why_codes.py` re-exports it under the same names.

#### 1.0.1 The level map: rules and reviews

The scale defines thirteen codes; the automatic rules assign eight of them
(`scale.LEVELS`). The other five -- 1, 2a, 2b, 3a, 3d -- need evidence a run
does not hold (an authentic standard, a reference spectrum, diagnostic
fragments, an exchange experiment, a homologue series anchored on an
identified member). They are reached by a **review** only (§7.5), and only
when the review cites evidence that covers one of the code's **evidence
sets**. `peaky/assignment/levels/levelmap.py` holds the map; `peaky levels
map [--format md|json] [--evidence-kinds FILE]` prints it.

- **The evidence kinds are data**: `peaky/data/levels/evidence_kinds.toml`.
  Each kind has a `label`, what it `shows`, and the fields a citation of it
  `needs` (always `ref`: where the evidence is -- a run key, a file, a record
  id, a DOI; `orthogonal_property` also `property`, `homologue_series` also
  `anchor`). The kind `other` never satisfies a set. A study extends the
  table with its own file (`--evidence-kinds FILE` on the review commands
  and on `peaky levels map`, else `$PEAKY_EVIDENCE_KINDS`): it may add
  kinds, add sets to a level (`add_any_of`) and replace a level's sets
  (`any_of`); it may not change the label or the meaning of a shipped kind,
  may only add fields to its `needs` (a list that drops a shipped field is
  refused), and may not add a set the level already has. A code the rules
  assign takes no set; a set is never empty and never names `other`. A table
  with any problem -- a wrong type anywhere, a file that is missing, a
  directory, not UTF-8 or not TOML, a label or `shows` with a control
  character -- is refused with one message naming every problem, and every
  command that needs it exits with that message. The merged table is
  recorded by its canonical TOML text (kinds, needs and sets sorted, so the
  order a file writes them in never moves it) and sha256; a review that read
  the table stores the sha256 it was validated against.
- **Status**: `rule+review` for every code the rules assign (a review may
  lift or lower a row to it with a justification; cited evidence is checked
  but not required), `review` for the five codes above, `rule` for the two
  buckets (no review gives a bucket). 3a and 3d stay off for the rules
  (`scale.OFF_CODES`); a review may still reach them.
- **The automatic rules** of each code are a fixed table
  (`levelmap.AUTOMATIC`): each rule's short name and the sections here that
  define it (a test checks each section by its number and its heading text),
  then the level options that act on that code's own rule. The options that
  decide whether a split is pinned (`levelmap.PINNING_OPTIONS`) feed every
  code from 2c to 4c and 5a and are named once, under the table.
  `inpass_listed` is no option of any code: its `3c` is an in-pass token,
  never a level. The claim is the scale's claim of the code
  (`scale.claim_class`, §1.1).

The map as shipped (`levelmap.render_markdown`; a test keeps this table equal
to the code's):

<!-- level-map:begin -->
| code | claim | status | automatic rule (section) | level options of the rule | review: evidence (any one set) | off for the rules |
|---|---|---|---|---|---|---|
| `1` | identified | review | none |  | authentic_standard + introduced_compound or authentic_standard + orthogonal_property or authentic_standard + single_structure_formula |  |
| `2a` | identified | review | none |  | reference_spectrum_own or reference_spectrum_public |  |
| `2b` | identified | review | none |  | ms2_diagnostic |  |
| `2c` | identified | rule+review | a pinned split with a positive fact (4a) whose neutral formula permits one structure, by enumeration (§7.2); an MS2-made 4a whose formula permits one structure (§7.4) | label_alone_4b, cluster_partner, cluster_partner_r, cluster_partner_min_r, cluster_partner_min_points (cluster_partner: a settled urea cluster can enter here) | any review (no evidence set needed) |  |
| `3a` | identified | review | none |  | exchange_count + list_name or list_name + ms2_class_loss | no grade 3a for now |
| `3b` | neutral | rule+review | an MS2 class loss above its own mass decoys, on a 4a, where MS2 facts are passed (§7.4); the naming step: a legacy 3c that no longer names, with an MS2 class loss (§7, §7.4) | rule, series_name_hold, label_alone_4b | any review (no evidence set needed) |  |
| `3c` | identified | rule+review | the name rule: one compound for the neutral formula in the name universe, named by a lifting source, on a pinned split (§7, §7.0); under rule = legacy: a citable named list entry on a 4a (§7.1) | rule, tof_3c_base, series_name_hold, label_alone_4b, cluster_partner, cluster_partner_r, cluster_partner_min_r, cluster_partner_min_points (cluster_partner: a settled urea cluster can enter here) | any review (no evidence set needed) |  |
| `3d` | neutral | review | none |  | homologue_series | homologous series: off (a ladder is a tag) |
| `4a` | neutral | rule+review | a pinned split with a positive fact: the 15N label, an own in-band isotope line, a route, the same-air partner, the batch 13C reading (rule C), the MS2 reagent release (§8) | label_alone_4b, rule, series_name_hold, cluster_partner, cluster_partner_r, cluster_partner_min_r, cluster_partner_min_points (cluster_partner: a settled urea cluster can enter here) | any review (no evidence set needed) |  |
| `4b` | neutral | rule+review | the neutral formula by exclusion: a pinned split, no positive fact (§8); MS2 precedence onto a pinned split with no positive fact and no name (§7.4) | label_alone_4b, tof_3c_base, series_name_hold, rule, cluster_partner, cluster_partner_r, cluster_partner_min_r, cluster_partner_min_points (cluster_partner: a settled urea cluster can enter here) | any review (no evidence set needed) |  |
| `4c` | ion | rule+review | the ion formula only, or the split open (an ion-only channel, an acid cluster) (§8); the amine gate and the NH4 admissibility rule (§6.5); a record-made row; the batch-level re-read of an established pair (§10.2); MS2 precedence over a 5a onto an open split, and over a 5b (§7.4) | cluster_partner, cluster_partner_r, cluster_partner_min_r, cluster_partner_min_points (cluster_partner: a settled urea cluster leaves 4c) | any review (no evidence set needed) |  |
| `5a` | tentative | rule+review | a competitor ion left in the calibrated window (§5); a 5a ceiling: lowconf, unconfirmed fluorine, the incomplete fluorine ladder; on a TOF the extrapolated stretch, unresolved silicon, the off-window reading (§4, §2.7); the batch-level re-read of a pair that left a competitor (§10.2) | hc0_step1 | any review (no evidence set needed) |  |
| `5b` | tentative | rule+review | rejected by a check, or nothing could be enumerated or tested (§4) |  | any review (no evidence set needed) |  |
| `reagent` | reagent | rule | the reagent bucket: a reagent ion or reagent cluster (§4) |  | no review gives a bucket |  |
| `NA` | not assessed | rule | not assessed on this instrument class (§1.2) |  | no review gives a bucket |  |

Shared by every code from 2c to 4c and 5a (they decide whether a split is pinned; §6, §7.0): row_open, own_line_open, br_own_line_open, hc0_g6, hc0_routes, hc0_rownull, hc0_vk, hc0_step1.
<!-- level-map:end -->

### 1.1 Claims — what a level lets a reader say

A reader of a result table asks something coarser than the level: may this
formula be reported as a compound? `evidence.claim_class(level)` reads the
level as one of four **claims** (`evidence.CLAIMS`), and two non-claim
buckets are reported beside them, never folded into them:

| claim | levels | what a reader may say (`CLAIM_MEANING`) |
|---|---|---|
| `identified` | 1, 2a, 2b, 2c, 3a, 3c (`CLAIM_IDENTIFIED`) | the compound or its structure is identified: on a pinned split (4b or 4a; on a TOF under `tof_3c_base = 4a`, the default, 4a only) the neutral formula has exactly one compound in the name universe, named by a lifting source (3c, a "named candidate"), or on an established neutral (4a) the formula permits a single structure, named or not (2c); the standard and spectrum levels count too once assigned. 3b and 3d name no compound and read `neutral` |
| `neutral` | 4a, 4b; 3b, 3d (`CLAIM_NEUTRAL`; for 4b the level gradient's reading -- "neutral formula by exclusion" -- and for 3b and 3d a placeholder ruling: a class or a series names no compound) | the neutral formula among the run's declared reagent channels, with no named identity: with a positive fact (4a: the split measured with a split fact, or the ion confirmed by a measured line and the split by exclusion with ion facts only, §2.1.1) or by exclusion (4b); the claim does not read the family (a locked side channel could re-read an `[M-H]-` ion as a cluster of a smaller neutral; §12) |
| `ion` | 4c (`CLAIM_ION`) | the ion composition is established; the neutral / adduct split or the process stays open |
| `tentative` | 5a, 5b (`CLAIM_TENTATIVE`), no level | a competitor is left, the reading is rejected, or the row has no level |
| `reagent` (bucket) | `reagent` | a reagent ion or reagent cluster, not levelled |
| `not assessed` (bucket) | `NA` | not assessed on this instrument class |

`CLAIM_KEYS` = the four claims + `reagent` + `not assessed`, in that order;
`summarize_claims` returns all six keys, zeros kept.

- **A pure function of the level.** `claim_class` reads `evidence_level` and
  nothing else. NaN, `pd.NA`, `None`, `''`, 5a, 5b and any string it does not
  know read `tentative`; the literal `NA` reads `not assessed`.
- **Only a committed formula makes a claim.** Every committed M0 row carries
  one (per file from the file's own level, §10.1; on the merged ledger from
  the pooled level, §10.2). Isotope children, reagent ions, artifacts and
  unexplained peaks carry nothing (empty). A committed row with no level — a
  merged row whose reading no pooled pair holds and that is no levelled
  re-read (§10.2), or a file the per-file stage could not level — reads
  `tentative`.
- **Tier and claim are separate verdicts.** The tier says whether the engine
  prints a formula; the claim says what the evidence lets a reader say of it.
  They are not nested, and the outputs show the two side by side. Neither is
  read off, corrected from or routed into the other.
- **The tier answers "is the ion right?"; a doubt about the neutral / adduct
  split or the ionization process is the claim's.** A rule whose doubt is the
  split never moves the tier: the reagent-N isobar (the same ion read as an
  N-free neutral on `[M+NH4]+` / urea or as a protonated N-richer neutral), the
  amine gate's default and the hydrocarbon-on-N-cluster re-read each leave the
  tier to the ion's own evidence, and the split step (§6) decides such a pair:
  it keeps most open, so they read 4c (`ion`) at best, and pins a few where the
  NH4 admissibility rule rules a reading out. Until 0.10 the three capped the
  tier at Candidate. A reader who takes Assigned for "neutral identified" reads the
  claim: Assigned + `ion` is an established ion whose neutral is open.
- **Nothing upstream reads it.** Not the tiers, not the merge vote (whose
  class is its own, §13), not a check: the level and the claim change no ion,
  no tier and no assignment.

### 1.2 The instrument class: `NA` — not assessed

The scale is built for Orbitrap-class data. It is assessed when the source's
width model resolves **≥ 50 000 at m/z 200** (`evidence.ORBITRAP_R200`,
`evidence.instrument`), and on a TOF-class source whose batch fitted a TOF mass
axis (`mass_axis.tof_axis`, `docs/MASS_AXIS.md`) with the TOF test set of §1.3
(merged levels only: the per-file ledgers of a TOF stay `NA`). Any other
TOF-class source and a class-less one (no width model: a ledger CSV, an old run,
a single-sample run with `--resolving-power none` or through the MCP
`assign_sample` tool) read `NA` on every committed M0 row, with the claim
`not assessed`, the evidence string

```
NA · not assessed on this instrument class (width model R(200) = 9 652 < 50 000)
NA · not assessed on this instrument class (no width model: the instrument class is unknown)
```

and every other column empty. The check runs before any fact work: no gate,
no enumeration, no isotope probe runs on such a source. A batch records the
class as `batch_summary.evidence_levels.instrument = {class, r200}`.

### 1.3 The TOF test set

A TOF resolves about a tenth of what an Orbitrap does and its mass error
wanders with m/z and between files, so the scale's steps read a TOF-class
source with a fitted axis differently. Nothing changes on an Orbitrap.

- **The window.** A pair's calibrated window is the axis's centre(m) ± 3 σ(m)
  at its pooled m/z (`RunContext.window_at`; a batch that corrected its m/z by
  the axis records the residual axis: centre 0), its σ widened by the pair's own
  position uncertainty: its files' m/z against its pooled m/z,
  sqrt(median offset² + (1.4826 MAD)² / n) (`RunContext.pair_window`; a pooled
  position its files disagree with is known no better). Competitors are
  enumerated at the pooled m/z only (no per-file probes: a TOF peak's per-file
  position wanders). The widening serves the competitors only: a committed
  reading whose own mono ion lies outside the axis's own (unwidened) window
  reads at most 5a (the ceiling `committed reading outside its calibrated
  window (TOF)`, pair fact `tof_off_window`). Past the fitted span there is no
  span ceiling on either side: below the first anchor the pair is flagged
  `tof_below_span`, above the last anchor `tof_above_span`; it keeps its own
  off-window test and gets the F2 note (§1.4). Truth checks: below
  the first anchor the ceiling broke 11 levels and fixed 1 on the TOF gold
  truth; above the last anchor it broke 6 and fixed 4 on the surest truth.
  Both sides were dropped. A same-air registration still takes no anchor from
  a partner pair flagged `tof_below_span`, `tof_above_span` or
  `tof_extrapolated`. The span ceiling (`m/z on an untrusted self-calibrated
  stretch of the TOF axis`, pair fact `tof_extrapolated`) is left on the
  self-calibrated stretch below only. A self-calibrated axis
  (batch.tofselfcal, `scope: self-calibrated`) adds a scope: inside its span but
  outside the reference ions' span the mass rests on the context's formula
  space, so the window σ is max(σ, the self-calibrants' leave-one-out σ) and the
  position is in the calibrated window only while that σ ≤ 2.5 ppm (else the
  5a ceiling, as extrapolated) -- held-out self-calibrants measure what a
  level-5 window needs, where a flat 5a cap would hold every such ion there
  however well the ladder predicts. A self-calibrant's own reading is judged at
  its leave-one-out error, never the zero the axis drew through it; the σ is
  taken over every self-calibrant, the ones the fit clipped included. A
  same-air registration leaves a self-calibrated axis (and this scope) standing.
- **Isotope lines.** Only a nominal line that ³⁴S, ³⁷Cl or ⁸¹Br carry at least
  half of, at ≥ 0.03 × the anchor, is testable (never an M+1 line); only one that
  ³⁷Cl / ⁸¹Br carry at ≥ 0.25 × the anchor can be a positive fact. ¹³C, ¹⁵N and
  ¹⁸O lines and the carbon count test nothing. The position tolerance is
  0.15 × FWHM.
- **Silicon.** ²⁹Si / ³⁰Si sit inside the ¹³C / ¹⁸O lines' width, so the
  context's Si cap is 0 on a TOF -- in the level space and in the shadow space
  (a family raises only a cap the context sets to zero, so an unevidenced
  siloxane / PDMS family would otherwise put Si₆–Si₁₂ readings there) -- unless
  a siloxane-step chain of ≥ 3 Assigned Si readings evidences the family. A
  committed Si reading off any such chain reads at most 5a (`silicon
  unconfirmable on a TOF`).
- **The split.** The HNO₃ twins (`[M+HNO3+NO3]-`, `[M+HNO3+Br]-`) join the
  decompositions; a declared siloxane family is not kept without its chain.
  This is the one place the nitrate acid cluster enters the decompositions: the
  acid-cluster side channel's record in `batch_summary` (opened or not, acted or
  not) is read by no level, so an Orbitrap or unknown-class run whose gate opened
  without acting levels exactly as before.
- **An acid-cluster row** (Y `[M+HNO3+NO3]-`, committed or relabelled where a
  file's gate opened on a TOF-class run; [REAGENTS.md](REAGENTS.md) §3b) is the
  cluster of an anchor Y the file committed, on a channel the file opened because
  of those very anchors. It is levelled as an ion-only reading (4c at best, `ion
  formula only`; `ion_only_why` `acid cluster`): the ion is pinned, its split between Y's cluster and the
  organonitrate Y + HNO₃ is not, and it never gives Y a second channel, the acid
  branch, a route or an anchor (that would be circular). The tier pass does not
  count it among Y's ionization channels either. The labelled cluster
  `[M+H^NO3+^NO3]-` is levelled the same way (`evidence.ACID_CLUSTER_ADDUCTS`).
- **Positive facts.** An own in-band ³⁷Cl / ⁸¹Br line of the neutral, or its two
  routes ([M−H]⁻ and the reagent cluster) co-varying beyond the run's common
  trend at the run's own bar (`tof_route_fact`; the same rule reads
  an Orbitrap too, column `route_fact`, §8), or the same neutral through the
  other reagent channel (below): each spectrum's median log
  height over the committed M0s is removed, and the bar is the lowest r at which
  ≥ 5 of the run's CHO neutrals co-vary with their own cluster ≥ 10 × as often
  as with a formula neighbour's (the base rate's deltas,
  `routes.route_calibration`). A neutral carrying N or Br gets no route fact
  (its [M−H]⁻ is also (M−HNO₃)·NO₃⁻ / (M−HBr)·Br⁻), nor one whose formate alias
  is committed. Without a run bar there is no route fact.
- **The same air** (`levels.sameair`, a TOF-class `--corroborate` run dir or
  `level_source(..., same_air=)`): the same instrument's other reagent channel.
  It extends the axis (`docs/MASS_AXIS.md`, same-air registration), and the same
  neutral read through it is a positive fact (`tof_cross_fact`) when its
  cluster there co-varies with this pair beyond each run's common trend
  (residuals averaged per UTC hour, the two batches' spectra being minutes
  apart) at a bar this source calibrates against formula neighbours as the
  route fact does. Like the route fact it lifts a pinned pair and pins no
  split.
- **3c** is the universe rule of §7 with the level option `tof_3c_base = 4a`
  (the default): a TOF 3c needs a positive fact, and a TOF row the universe
  would lift without one stays at 4b and says so; `tof_3c_base = 4b` reads a
  TOF as an Orbitrap.
- **The other reagent, carried over.** A bromide TOF batch whose probe finds
  NO₃⁻ itself in ≥ 90 % of the spectra and ≥ 3 nitrate clusters of non-reagent
  neutrals located (`batch.tofaxis.carryover`, recorded as
  `mass_axis.tof_axis.carryover`; a run made before the record reads it off its
  `tables/tof_axis.csv`) carries the nitrate reagent over: `[M+NO3]-` joins the
  channels the competitors are enumerated over (`RunContext.channels`; never an
  engine channel, never a decomposition of the committed ion). A TFA·NO₃⁻ line
  in a bromide spectrum then has its nitrate cluster as a competitor instead of
  reading "unique" because the profile declares no nitrate channel. The
  clusters the probe located are also committed by every file's pass 0
  ([ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md) §3.0), so TFA·NO₃⁻ or oxalic
  acid·NO₃⁻ is the reading, not only a competitor.
  The test reads the batch's own spectra: a single-reagent instrument whose
  NO₃⁻ comes from ambient HNO₃ is treated the same, one without NO₃⁻ not at all.
- **The context window, disclosed.** A pair at 4b or above whose ion is unique
  only because the context's H/C, O/C, N/C or DBE/C window keeps readings out
  names them in `window_outside` and carries the tag `ion unique only within
  the <context> context window` (`source.window_disclosure`; never a competitor
  -- the window is a declared rule -- and never tested).

Pass A can run in forked worker processes (`PEAKY_LEVEL_JOBS`, or the `jobs`
argument of `competitors.q1_pass`; ≥ 2 000 pairs); the result is the same.

### 1.4 The mass axis's bound, and the F2 note beyond a TOF axis's span

One function, `levels.axis.axis_at(summary_or_axis, mz)`, says where a
position sits against the batch's mass axis and how far a mass may be off
there. The F2 note, `tables/axis_bound.csv` and the merged ledger's note all
read it, so they cannot disagree. It changes no level.

**TOF** (the axis the levels read, a same-air registration included):

| state | where | d | bound B |
|---|---|---|---|
| `in_span` | `TofAxis.extrapolated` is False (the levels' own test, with its EDGE_K slack at the span's ends) | 0 | 3 σ_in (the levels' window) |
| `margin` | 0 < d ≤ `margin_da` | > 0 | as `beyond` |
| `beyond`, side `above` / `below` | past the fitted span | Da past the nearer end | sqrt((3 σ_in)² + E(d)²) |
| `beyond`, side `self_only` | extrapolated inside the fitted span: a self-calibrated stretch whose self-calibrants' leave-one-out σ is above 2.5 ppm | 0 | 3 σ_in |
| `no_axis` | a TOF batch with no fitted axis | null | null |

- σ_in is `TofAxis.sigma_at` clipped into the span (2.0 ppm, the floor, on
  the runs measured so far).
- E(d) is the measured extrapolation term. The axis record carries it as
  `mass_axis.tof_axis.extrap` (`batch.tofaxis.attach_extrap`); a run made
  before that reads the module default (`tofaxis.extrap_record`), and the
  row's `bound_source` says which. E(d) is the maximum absolute held-out
  calibrant error per distance bin past the span, measured on the axis peaky
  applies, on a chamber nitrate TOF bench (4 days, 435 held-out instances):
  8.01 / 9.10 / 13.42 / 15.19 / 15.82 / 16.04 ppm for d in (0, 25], (25, 50],
  (50, 75], (75, 100], (100, 150] and (150, 250] Da. Beyond 250 Da the last
  value is held (`bound_source` `held beyond measured d`). B is therefore
  10.0-17.1 ppm beyond the span. It is a lower bound: the calibrants were
  selected inside the ladder's own window, and none sits above m/z ~414.
- `margin_da` is null until it is measured, so trusted = `in_span` only.
  It names a state; it never removes a reading.
- **Past the trusted axis a reading stays assigned.** It carries the F2 note
  (below: "no trusted axis here: mass bound unknown", B as a measured lower
  bound, and the nearest readings) and is never removed: no code path moves a
  committed reading to the unassigned record because of the axis. Truth check
  result: removing the readings past span + 50 Da broke 30 and fixed 7 on
  the surest truth.
- Past the span the levels set no 5a ceiling on either side (`tof_below_span`
  / `tof_above_span`, §1.3); the position is `beyond`, side `below` / `above`,
  and gets the F2 note. Only the `self_only` side keeps the ceiling
  (`tof_extrapolated`). E(d) was measured past the span's upper end only;
  below the span the same curve is used and `bound_source` says it is
  unmeasured there.

**Orbitrap** (read-only, no level effect): `in_span` (inside the applied lock
domain with its holes excluded, or the `axis_ok` span when nothing was
applied), `carried` (within `edge_carry.reach_da` past a domain end the carry
records), `beyond`, and `no_window` (no file calibrated, bound null). The
bound is the run window's 3 σ, which does not depend on m/z. No extrapolation
term is measured on an Orbitrap. `axis_trusted` is true in span, false beyond
and without a window, and null on `carried`: there the levels are to judge on
the carried centre where the carry passes its own check, a level rule not built
yet. A file whose stats lack the `degeneracy_cal` key gets its window fitted by
the levels from its ledger; the table, which reads the batch summary only,
counts such files (`files_without_recorded_window`) and, with no recorded
window, says `run window not recorded ...` rather than `no run window`.

**`tables/axis_bound.csv`.** One row per 1 Da over the batch time series' m/z
range (batch-corrected frame), with the columns `mz`, `axis_state`,
`axis_side`, `axis_trusted`, `d_beyond_da`, `centre_ppm`, `sigma_in_ppm`,
`extrap_ppm`, `bound_ppm`, `bound_source`, `nearest_anchor_mz` /
`nearest_anchor_kind` / `anchor_gap_da` (a TOF's kept reference ions and
self-calibrants, an Orbitrap's locks) and `applied_ppm` (the correction applied
at that m/z: a TOF's applied axis, an Orbitrap's lock or carry value; null where
the batch's correction is per item, a band-step frame, or nothing reaches).
`batch_summary['axis_bound']` is its header: version, table, frame, grid step,
k_sigma, the span (and reference span, scope, self σ), `margin_da` with its
source, the `extrap` record and where it was read from, the top anchor and the
anchors within 25 Da of it, the state counts, `gate` (a pointer to
`gate.tof_error`, the scorer's mass-error model: a separate σ, not this bound)
and `reach_stop` (the first listed reference ion above the top anchor that the
fit did not keep, with why; self-calibrants the ladder rejected are not
recorded); on an Orbitrap the lock span, holes, edge carry, run window and the
trust rule. A records assembler looks a record's own m/z
up in this table and copies the numbers; it never re-derives the axis.

**The F2 note** (a TOF batch with a fitted axis). Beyond the calibrated span
a wrong reading can sit next to the true one, and the gate does not see the
axis error there. The note discloses this instead of refusing the reading.
For every pooled pair the levels mark `tof_above_span` (above the last
anchor) or `tof_below_span` (below the first anchor), neither with a 5a
ceiling, whose pooled pair m/z
lies d > 0 Da beyond the span, every other ion the run's level space proposes
on the level channels within ±B of the axis centre at that m/z (the pair's own
ion composition excluded) is named. This runs after the decision and the
record, so no level reads it (`levels.axis.level_columns`). The `self_only`
stretch (d = 0) keeps its 5a ceiling and gets no note.

- `tables/evidence_levels.csv` gains three trailing columns, filled on those
  pairs only: `axis_d_beyond_da`, `axis_bound_ppm` and `axis_readings`. The
  last is a JSON list, nearest first, with `neutral`, `adduct`, `ppm`,
  `levels` (the levels' own status of that reading: `left` for a counted
  competitor, `uncounted` for a reading named only in a not-counted segment
  of `competitors_left`, `excluded`, or `none` when the levels' window did
  not hold it) and `scored` (its best
  per-file pass score where a file's `alternatives` JSON holds the same ion,
  else null).
- The merged ledger copies them for the pair, at the pair's m/z
  (`levels.axis.stamp_merged`). Merged rows that share the pair's
  (neutral, adduct) at other m/z carry the same note: the text names the
  `pooled pair m/z` it was computed at, and its ppm are against that m/z
  (`mz_source` in the JSON). `axis_ambiguity` is a text with the span,
  the side and d, `no trusted axis here: mass bound unknown, at least +-B ppm`
  (B with its σ_in and E parts and E's source), the count of readings
  inside ±B (of the axis centre, when that is not 0) and the nearest five, and
  the committed reading's ppm. `axis_alternatives` is
  JSON with the same numbers and every reading. The nearest five are appended
  to `alternatives` as `axis: <neutral> <adduct> ±x.x ppm`, after the vote's
  own text, which stays an exact prefix (`lock_known_species` skips these
  entries: their third token is no `xN`). The text gives the count
  (`N other readings ... fit inside +-B ppm; nearest 5: ...`) and never claims
  the reading unique; a pair with no reading inside ±B reads "no other
  reading of the run's level space was found inside +-B ppm; the bound is a
  measured lower bound, so this does not make the reading unique". A ledger
  stamped again (a post-hoc re-level) gets its `axis:` entries replaced, not
  repeated.
- A TOF batch with no fitted axis flags every merged row `axis_ambiguity` =
  `no fitted TOF axis: mass bound unknown` and names no reading.
- Orbitrap batches get no new column, and the per-file ledgers are never
  written (the levels read their `alternatives`).
- Reading, tier, level, claim and every other cell stay as they were: the
  reading stays assigned and is never moved to the unassigned record, however
  far past the span it lies. If the level columns fail, the levels go on
  without them (a warning) and the header records `merged_error`.

## 2. The columns and the evidence string

### 2.1 The columns

Every committed M0 row of a per-file ledger and every merged row carries the
seventeen columns of `evidence.COLUMNS` (the eight of 0.10.0, `test_set` since
the one scale (0.11.0), with the five 5b reason fields, since the level
gradient (0.12.0) `ion_only_why` and `fact_kind`, and since the fact families
(2026-11-17) `fact_family`, before `claim`); every other per-file row carries
them empty. A ledger written before `fact_family` simply lacks it (readers
take it as empty; no level reads it).

| column | value |
|---|---|
| `evidence_level` | `2c` `3b` `3c` `4a` `4b` `4c` `5a` `5b`, or a bucket `reagent` / `NA` (§1); empty when the row has no level |
| `evidence` | the evidence string (§2.3): the level, the decisive facts and the tags, in one line |
| `would_lift` | what the pair lacks for the next level up (§2.4) |
| `competitors_left` | the competitor ions left in the calibrated window after the isotope and series exclusions, `"; "`-joined, full list; an isotope-line competitor reads `<label> line of <neutral> <adduct>`; then, after ` \|\| ` (or alone), `not counted (element family not open on evidence): <every one>`, `"; "`-joined -- the ions only the shadow space proposes (§5.2), listed for transparency, never a competitor; every reader of this column (MS2 precedence, the episode rivals, the axis readings' `levels` status) takes the counted segment only (`decide.counted_competitors_text`), so a row whose only readings are not counted has no competitor there; empty when none |
| `tags` | the tag texts (§9), `" \| "`-joined; empty when none |
| `context` | the context-list entries that match the neutral (§7), named and class, `"; "`-joined: `reflist:<id> = <name>`, `registry:<family> = <label>` (named) or `reflist:<id>`, `registry:<family>` (class); empty when none |
| `context_source` | how the lists that matched were activated; when nothing matched, how the run's lists were (§2.5) |
| `test_set` | the truth check the row's level was validated on (`scale.test_set_of` of the source's instrument class): `orbitrap` on an Orbitrap-class row, `tof-provisional` on a TOF-class row (provisional until the TOF test set passes the same truth check as the Orbitrap's); empty on `NA` and a row with no level. It rides the stamp onto the per-file and merged ledgers and a re-read row |
| `rejected_by` | on a 5b: what argued against the reading, `\|`-joined why_code tokens of groups 1-2 (§2.7); empty off 5b |
| `rejected_note` | the note of each `rejected_by` token, in order, `" \|\| "`-joined |
| `untested` | on a 5b: what could not be run, `\|`-joined tokens of groups 3, 4, 6 (§2.7); empty off 5b |
| `untested_why` | the note of each `untested` token, in order, `" \|\| "`-joined |
| `ceilings` | the 5a ceilings in force, `\|`-joined tokens of group 5 (§2.7): on a 5a row only (a ceiling token on a 5a row is in force), never a rejection; empty on every other level (a 5b with a ceiling beneath its rejection names it in `tag_kinds` as `ceiling under 5b: <token>` instead), the reagent bucket, `NA` and a row with no level |
| `ion_only_why` | on a 4c: why the row reads the ion formula only -- `<kind>: <detail>`, the kind one of `ion-only channel` (an ion-only adduct such as `[M]-.`), `acid cluster` (Y's cluster and the organonitrate Y + HNO3 are the same ion), `record-made row` (`levels.records`), `batch-level re-read` (§10.2) or `split open` (the detail is the split text); empty off 4c |
| `fact_kind` | on a 4a / 3c / 2c / 3b: the kinds of the positive facts behind the 4a rung, each family before its kinds (`scale.fact_kind_text`: `ion: 13C, 34S \| split: 15N label`; kinds in `scale.FACT_KINDS` order) -- ion facts: an own isotope line per element of the neutral (`13C`, `34S`, `37Cl`, `81Br`, `Si`, `18O`, `15N line`, `2H`; a 13C fact whose reading does not resolve the carbon count reads `13C line in band (count not resolved)`, §5.3.1); split facts: `15N label`, `tracking` (NH4), `route`, `same-air`, `MS2 release` (`other adduct` is defined and not built); empty below 4a. `scale.fact_kinds_of` reads it back, and reads the family-free `13C\|34S` cell of earlier ledgers |
| `fact_family` | on a 4a / 3c / 2c / 3b: the families of its facts, `ion`, `split` or `ion\|split` (§2.1.1); empty below 4a. Words only: no level and no claim reads it |
| `c13_c_range` | where the positive fact holds a 13C fact that reads a carbon range (the series line test's, §5.3.1, or rule C's batch fact, §8): the carbon counts nC' the observed reading admits, e.g. `11-16` (`13` for one count, `8-10,12` with a gap); empty where it holds none, or only the per-file 13C gate's (which reads no range). The pair column `committed_c13_c_range` is the series test's range on the committed reading |
| `c13_c_resolved` | kept for compatibility, derived from `c13_c_range`: True where the range is exactly {nC} (the fact reads `13C`), False where it admits another count (the fact reads `13C line in band (count not resolved)`); empty where `c13_c_range` is. The pair column `committed_c13_c_resolved` likewise |
| `claim` | `claim_class(evidence_level)` (§1.1) |

The columns of earlier development builds — `evidence_axes`, `level_reason`,
`n_plausible_structures` — are not written by any output.

#### 2.1.1 The fact families

A positive fact is one of two families (`scale.FACT_FAMILY`):

| family | fact kinds | what it can show |
|---|---|---|
| **ion** | own isotope lines: `13C` (and `13C line in band (count not resolved)`), `34S`, `37Cl`, `81Br`, `Si`, `18O`, `15N line`, `2H`, `other line` | the ion contains that element in about that amount; the peak is a real monoisotopic ion, not another ion's isotope peak or an artefact. Nothing about the split: every split of one ion has the same isotope pattern |
| **split** | `15N label` (the reagent's own atom is in the ion: a cluster), `route` (the same neutral on a second adduct, co-varying), `same-air`, `MS2 release`, `other adduct` (not built); `tracking` (NH4) defined and never emitted since scale 0.12.1 (a tag only, §6.5; `scale.FACT_KINDS_RETIRED`: an older ledger's cell still reads) | that this neutral, on this adduct, made the ion |

The family changes words only. A 4a / 3c / 2c row whose facts are all ion facts
opens its evidence with `4a (ion confirmed by a measured line, split by
exclusion)` (3c: `3c (ion confirmed by a measured line, split by exclusion +
one compound for the formula in the universe, named by a lifting source)`; 2c:
`2c (4a: ion confirmed ... + the formula permits one structure, by
enumeration)`) and its `would_lift` ends with "the split stands
by exclusion: a split fact (...) would measure it (the level would not change)"
(`decide.LIFT_SPLIT_FACT`); one with a split fact opens `4a (split measured)`
(`scale.level_text`). The level, the claim (`neutral` for 4a and 4b), the tier
and the competitors do not move: re-levelling 17 runs before and after gave the
same `evidence_level`, `claim`, tier, competitors and facts on every row (the
CHANGELOG has the counts). `positive_fact` prints each fact's family before it
(`ion: own in-band isotope line(s) 13C (C of the neutral); split: 15N label`;
`decide.with_family`); its parsers read past the prefix. Judge each family on
what it can show: ion facts on ion-right, split facts on split-right; an
isotope fact is not expected to lift split-right.

#### 2.1.2 The universe columns (scale 0.13.0)

The 3c-by-name step (`levels/naming.py`, §7) writes thirteen more columns
(`naming.UNIVERSE_COLUMNS`) on every row of `tables/evidence_levels.csv`,
whatever its level; `evidence.stamp_merged` stamps them onto the merged ledger
by `(neutral_formula, adduct)`. A frame levelled before the universe carries
none and gains none.

| column | value |
|---|---|
| `universe_version` | the version of the universe the row was named with (a provisional build carries a `p`: `2026.11.p1`, or the version with `p` appended); empty with no universe |
| `universe_evaluable` | True when the rule could be evaluated for the neutral formula (§7.0) |
| `universe_n` | the number of compounds counted for the formula (the R2 extra included); empty when the rule was not evaluated |
| `universe_lift` | True when exactly one compound is counted and a lifting source gives it a showable name |
| `rule_3c_why` | on a pinned 4b / 4a / 3c row, the rule's verdict: `single named compound: <name> (<lifting sources>; name from <dsstox \| registry \| source id>)`, `<n> compounds for this formula`, `no compound known for the formula`, `single compound named only by counting sources: ...`, `single compound with no showable name from a lifting source`, `R2: on <source>: one further compound counted`, `not evaluated: <why>` (`no universe installed` among them), or the guard that held it (`3c withheld (the list that rescued the reading may not certify it)`, §7.3; `3c on TOF needs a positive fact (tof_3c_base=4a)`); on any other row why the rule does not apply: `not pinned: the split is open` (4c), `ion not established` (5a, 5b), `2c: one structure (above 3c)`, `3b: a class from the data`; `pre-universe rule (reproduction)` under `rule = legacy` (§7.0). A row `levels.ms2` moves carries the verdict for its new level (§7.4) |
| `universe_name`, `universe_name_from` | when `universe_lift`: the single compound's showable name and where it comes from (`dsstox`, `registry`, or the id of the source whose own text is shown) |
| `universe_candidates` | every compound known for the formula, `" \| "`-joined: `<name> (<sources>)`, then `<k> without a showable name (<sources>)` and the R2 extra; with no universe, the run's own named list hits (`named_list`) |
| `universe_r2` | the `r2_extra` source(s) that counted one further, unnamed compound |
| `universe_lists` | every integrated list holding the formula (record and reserved sources included), in source order, `;`-joined |
| `universe_coverage` | `full`, or `gap:<sources>` when a partial-coverage counting source did not query the formula |
| `rung_base` | `4a` on every pinned 4a and on a 3c, 2c or 3b that stands on a positive fact; `4b` on a 3c without one; empty elsewhere (a 4b, 4c, 5a, 5b, a bucket). `levels.ms2` writes it the same way on the rows it moves |
| `element_opened` | the elements the run's own HC0 table opened for this row (`levels/hc0.py`, `peaky relevel --hc0-table`; [HALOGEN_CLUSTERS.md](HALOGEN_CLUSTERS.md)): the set text (`Br2Cl2`) under the `/2` logic; with the level option `hc0_routes = on` on an `hc0-level/3` table, `<set> via <route>[/<reading>]` (`Br2Cl2 via SP2`, `Cl2 via V4`, `Cl1 via weak/a_class`); `Cl<k> via own line` where the row's own 37Cl line opened chlorine (level option `own_line_open`, §7.0), `Br<k>[Cl<k>] via own line` where its merged 81Br / 37Cl lines opened bromine (`br_own_line_open`); empty without a table and on a row that did not open |

`peaky relevel` (full or `--names-only`) writes `tables/list_membership.csv`;
a batch or pool run does not. It holds one row per ledger row (the merged
ledger when there is one) keyed `line_mz`, `ion`, `neutral_formula`, `adduct`,
one 0/1 column per universe source in the build's source order, then
`universe_version`; a labelled neutral's cells are blank. With no universe it
is not written.

### 2.2 The `NA` token

`NA` is written literally. **pandas reads the string `NA` as NaN by default**,
so a reader that must tell "not assessed" from "no level" either reads the
`claim` column (`not assessed` vs `tentative`) or reads the CSV with
`keep_default_na=False`; reading `evidence_level` alone with the default
parser folds `NA` into "no level".

A ledger levelled on a scale older than this one (it carries `evidence_axes` /
`level_reason`, a letter this scale does not define, or a 4c without
`ion_only_why` -- the pre-0.10.0 trunk letter, §1.0) is read with **every**
letter as no level -- the letters both scales share (4a, 4b, 5a, 5b) too: an
old 4a is not a 4a of this scale. The report, the PDF, `publish` and
`scripts/ab_compare.py` show such rows as "no level (pre-<release> scale)",
re-read their claims (tentative) and say so in one sentence.

### 2.3 The evidence string

Segments are separated by `" · "` (U+00B7 with a space on each side).

- **2c / 3c / 4a / 4b / 4c:**
  `<level text> · ion: <ion text> · split: <PINNED|open> -- <how> · positive fact: <fact|none> · named list: <entries|none> · context source: <context_source> · tags: <tags|none>`
  - level text (`scale.level_text`, falling back to `scale.LEVEL_TEXT`): `3c (split pinned + one compound for
    the formula in the universe, named by a lifting source)` (on 4a the facts' family words replace "split
    pinned", §2.1.1; a 3c on 4b reads `3c (split pinned by exclusion, no positive fact + one compound for the
    formula in the universe, named by a lifting source)`, `scale.LEVEL_TEXT_3C_ON_4B`),
    `4a (split pinned + positive fact)`, `4b (split pinned, no positive fact)` or
    `4c (ion formula only)`. A ledger made by the pre-universe rule opens its 3c with
    `3c (split pinned + positive fact + named context-list entry)` (`scale.LEVEL_TEXT_3C_LEGACY`). A 3c the
    decision's pre-universe pass also made, with every named entry mode-flagged (§7.3), keeps
    ` [FLAG: every named entry's source mode contradicts this run (MODE CONTRADICTS); flag only, not a block]`.
  - a row whose level the 3c-by-name step changes, and every 3c, ends with ` · universe: <rule_3c_why>`
    (§2.1.2); a row whose level the step leaves alone keeps the decision's evidence string, but the tags its
    ` · tags: ` segment quotes are cleaned as the `tags` column is (§7: the legacy `listed candidate (not 3c ...)`
    and `named list (not used: ...)` tags go; `none` when nothing is left), and on a re-name a ` · universe: `
    segment an earlier naming wrote reads the new `rule_3c_why`.
  - a row `levels.ms2` moves (§7.4) opens `<level text> · MS2: <facts> · MS1 <MS1 level>: <the MS1 evidence>`;
    an MS2-made 3c then ends with ` · universe: <rule_3c_why>`. A row MS2 touches without moving it appends
    ` · MS2: <facts>`.
- **5a / 5b / reagent:**
  `<5a|5b|reagent bucket> · <decision> · ion: <ion text> · split: <how> · context source: <...> · tags: <...>`
  (the ion segment is left out when there is no ion text). The decision is
  `reagent identity (<molecules>)`, `rejected: <reasons>`, `untestable` or
  `competitors left (<n>)`.
- **NA:** §1.2.
- **No level:** a per-file row the stage could not level reads
  `no level · the run's reagent profile is unknown (...)` or
  `no level · the file is uncalibrated (...) ... no calibrated window to enumerate competitors in`
  (§10.1); a pooled pair of a batch none of whose files is calibrated reads
  `no level · no file of the source is calibrated (...): no run window to enumerate competitors in`
  (§10.2); a merged row no pooled pair holds reads
  `no pooled pair: a batch-level re-read` (§10.2), unless it is a re-read
  levelled from the pooled pair it replaced (§10.2: `split: open --
  batch-level re-read of the pooled pair <neutral> <adduct>, the same ion
  (that pair's split: <its split text>)`).

The **ion text** is `unique in the calibrated window`, or
`<n> competitor(s); isotopes exclude <k>; series excludes <s>; <m> left` (or
`none left`), then `; <u> not counted (element family not open on evidence)`
when the shadow space proposes more (§5.2), then `; own lines in band: <lines>` when the committed reading
has matched lines, then ` [committed contradicted]` when its own lines refute
it; or `untestable (no ion composition / outside the enumerable space)`.

The **split text** (`how`) is one of the §6 outcomes: `label (the ion carries
the reagent's ^N)`, `only decomposition`, `halogen count`, `<k>
decompositions: <readings>`, `committed neutral not plausible (<why>); <k>
plausible: <readings>`, `ion-only channel (process open)`, `no ion
composition`, `label points to the cluster reading: <readings>`, `the ion
carries ^N but no plausible cluster reading`, or an amine-gate outcome
(§6.5). Bracketed suffixes disclose what decided it:
`[X+reagent isobar admitted over the context window: ...]`,
`[pinned only by the context window: ...]`,
`[NH4 admissibility rule: Y's uronium adduct ion is present under another reading: ...]`,
`[NH4 reading not kept by the amine gate: ...]`; a pinned split that a locked
side channel would open ends
`; side channels locked (<channels> would open it: <channel>: <neutral> <adduct>; ...)`.

### 2.4 `would_lift`

| level | text |
|---|---|
| 2c | `level 1 needs an authentic standard on the same instrument and reagent ion, plus an orthogonal method (not automatic)` |
| 3b | `level 2 needs a library spectrum match (2a) or MS2 diagnostics that leave one structure (2b): not automatic` (`levels.ms2.LIFT_3B`, §7.4) |
| 3c | on 4a: `level 2 (MS2 / standards) is not automatic`; on 4b (no positive fact): the 4a fact list (as on a 4b) + `; a positive fact puts the 3c on 4a (the level does not change); level 2 (MS2 / standards) is not automatic`. An MS2-made 3c on 4b names the MS2 fact list (`levels.ms2.LIFT_4B_MS2`: the 4a facts with the MS2 reagent release among them) first |
| 4a | the 3c segment of the universe rule (`naming.would_lift_3c`): `3c needs exactly one compound for the formula, named by a lifting source: <rule_3c_why>` (+ ` (candidates: <up to 8>)`); with no universe `3c needs a universe build (none installed: peaky universe build / install)`; a universe that cannot evaluate the formula `3c not evaluated (<why>)`; a labelled neutral `3c is not evaluated for a labelled neutral`; 3c withheld (§7.3): `3c withheld: a list rescued this reading -- what moves it: MS2 / standards, or a run in which no list rescues the lead (--list-roles off, the CLI default)` (`decide.LIFT_3C_WITHHELD`). An MS2-made 4a reads the same 3c segment, then `; 3b needs an MS2 neutral loss above its own mass decoys` (`levels.ms2.LIFT_3B_MS2`) |
| 4b | `decide.ORBI_4A_LIFT`: `4a needs a positive fact (an own in-band isotope line of the neutral's elements -- 13C only where predicted at S/N >= 10 and inside the run's own 13C band, or the fixed 0.5-2x band where the run has none, or rule C's batch reading within max(1, 10 %) of the carbon count over >= 8 spectra at predicted S/N >= 10 --, the 15N label, its two routes co-varying above the run's calibrated bar, or the same neutral through the other reagent co-varying above the calibrated same-air bar)` (a TOF: the TOF list), + `; ` + the 3c segment of the 4a row above; a TOF row held by `tof_3c_base = 4a`: `; 3c on TOF needs a positive fact (tof_3c_base=4a)`. A 4b or 4c that MS2 precedence made: `levels.ms2.LIFT_4B_MS2` (+ `; the MS2 neutral loss waits for 4a (level 3 builds on 4a)` when the facts carry a loss) |
| 4c, split open | `split not pinned: <split text>` |
| 4c, ion-only | `ion-only channel: the neutral and the process stay open` |
| 5a | `competitors left: <first six>` (+ ` (+<n> more)`); the lowconf ceiling (§4): `engine confidence Low/Suspect in every file: not established (5a ceiling; a file at Good or High lifts it), not refuted`; the fluorine ceiling (§4): `fluorine count unconfirmable in MS1 (19F has no isotope line): not established (5a ceiling), not refuted` |
| 5b | `refuted: <reasons>`, or `nothing could be enumerated or tested` |
| reagent | `reagent ion / reagent cluster (not levelled)` |
| no level: no file calibrated | a pooled source none of whose files is calibrated and whose batch-pooled core fell short: `no file of this source calibrated (needs ≥ 20 isotope-backed core rows in a file, or a batch-pooled core of ≥ 15 distinct carbon-bearing ions isotope-backed in ≥ 2 files)`; an uncalibrated file levelled alone (§10.1): `the file is not calibrated (needs ≥ 20 isotope-backed core rows)` -- the 20 is the tier engine's `CAL_MIN_N` |
| no level: batch-level re-read | a merged row no pooled pair holds (§10.2): `batch-level re-read: the re-read pair is not levelled` |

### 2.5 `context_source`

One entry per list, `"; "`-joined:

- `reflist:<id>: always active`
- `reflist:<id>: keyword '<kw>' in the <batch|dataset|reagent label> name` (a
  list activated by a context tag: which keyword in which name unlocked it)
- `reflist:<id>: explicit (--lists)` (a list activated by id: `--lists` /
  `$PEAKY_LISTS`; the pinned snapshot it was read from is in the manifest's
  `lists` block, [LISTS.md](LISTS.md))
- `registry:<family>: pass-0 registry (<polarity>)`
- `reflist:<id>: activation not recorded` (a run made before the activation
  record existed)

When nothing matched the neutral, the field lists how the run's active lists
were activated, then `registry: pass-0 registry (<polarity>)`. The run's
record is `batch_summary["reflists_context"] = {tags, matched: {tag: [[field,
keyword], ...]}, active: [[id, version, how], ...]}`. Which lists activate is
unchanged by the record (`reflists.activate`).

### 2.6 `tables/evidence_levels.csv`

One row per pooled pair of a batch: `neutral_formula`, `adduct`, the eight
columns, then the step facts and the pair facts:

- the step facts: `tag_kinds` (the tag kinds, sorted, `|`-joined, §9),
  `split_pinned`, `split_how`, `positive_fact`, `named_list`,
  `named_mode_flag`, `window_only`, `window_isobar`, `chloride_open`,
  `nh4_gate`, `nh4_admissible`, `nh4_inadmissible`, `nh4_gate_detail`,
  `side_aliases`, `route_alias`, `anchor_kind` / `anchor_why` (what anchored
  the pair in the internal pass of §5.4, in the words an other-source partner
  prints: `two routes`, `ladder`, `listed` or `none`; the why adds `+ listed`
  when a context list also names a route / ladder anchor, and is the pass's
  own reason -- `split open`, `competitors left (2)`, ... -- when it is no
  anchor. The pass's raw labels are internal and never written),
  `n_left_inpass`, `n_series_excl`, `iterations`; also
  `named_citation` (§7.1), `formula_structures` (§7.2) and `rung_facts` (§7);
  since scale 0.13.0 the thirteen universe columns (§2.1.2);
- step 1's facts: `n_competitors`, `n_excl_iso`, the committed reading's
  `committed_*` facts (contradicted, matched elements and lines, plausible as
  its own decomposition), `no_comp_info`, the space notes,
  `committed_c13_test` (the 13C fact's verdict and the run band, §8);
- `route_fact` (§8) on every source; on a TOF also `tof_route_fact`;
- the pair facts of §3.2 (`iso_veto`, `label_veto`, `lowconf`, `below`,
  `lead`, `tied`, `ion_only`, `n_files`, ...);
- on a TOF batch with a fitted axis, the F2 note's trailing columns
  `axis_d_beyond_da`, `axis_bound_ppm`, `axis_readings` (§1.4).

On a batch the scale does not assess (a TOF-class or class-less width model,
every pair `NA`) the table keeps the pair facts of §3.2 after the eight
columns; the step facts and step 1's facts are absent (nothing is enumerated,
gated or tested on such a run). A batch that committed nothing writes the
header alone.

`scripts/level_ledger.py --out` writes the same levels post hoc (§10.4), not
this table: one row per pair with the level, `claim`, `would_lift`,
`competitors_left` and its own decision facts (`n_left`, `rejected_by`,
`split_pinned`, `split_rule`, `positive_fact`, `named_entry`, `anchor_kind`,
`n_series_excl`, ...). It equals the table on those columns; it writes no
`evidence`, `tags`, `context` / `context_source` and none of the pair facts.

### 2.7 The 5b reason fields

One 5b, and the row records why. The five fields hold tokens
of the closed why_code list (`levels/vocab.py`), each field only the groups
`vocab.FIELD_GROUPS` gives it; a token outside them is an error. Tokens state
what happened, never a level. `decide.why_codes_of` reads the facts the
internal pass builds its rejection list from (§4) and `decide.reason_fields`
writes the fields by the level. The `evidence` and `would_lift` texts are
unchanged.

| today's reason (§4) | field | token | note |
|---|---|---|---|
| `iso_veto`: rule C / REQ / HIGH / the isotopologue gate's SAT / the isotope-line withdrawal WD (`iso_checks.veto_checks` splits the note) | `rejected_by` | `contradicted_carbon_count` / `contradicted_required_line_absent` / `contradicted_line_too_high` / `contradicted_isotopologue_of_other` (SAT and WD) | the check's own note |
| `label_veto` (rule K) | `rejected_by` | `contradicted_label_twin` | `label_note` |
| own isotopes: the committed reading's line tests a / b / c (pass B `committed_tests`) | `rejected_by` | `contradicted_own_line_a` / `_b` / `_c` | each test's note, kept apart (`committed_test_notes`) |
| below: a setter of `BELOW_SETTERS` | `rejected_by` | `chemistry_rule` (group 2: a declared rule, never counted as "contradicted" until it is ruled on) | the setters, `" & "`-joined |
| below: no setter names the flag | `untested` | `setter_not_found` | |
| below: O>=11 alone | none (a degeneracy statement, a tag) | | |
| below: unconfirmed fluorine (alone or beside a rule) | `ceilings` | `fluorine_ladder_incomplete` | |
| `f_ladder_lift` (the CF2 ladder not full) | `ceilings` | `fluorine_ladder_incomplete` (once) | |
| `lowconf` | `ceilings` | `low_confidence` | |
| TOF: extrapolated / silicon / off-window | `ceilings` | `axis_extrapolated` / `silicon_unresolved` / `off_axis_window` | |
| untestable: `no_comp_info` (pass B `no_comp_why`, the first cause that holds) | `untested` | `nothing_enumerable` (no ion composition) / `no_counts` / `outside_enumerable_space` | `outside_space` / `space_note` |

On the two Orbitrap level fixtures (§10.4) every 5b row carries a
`rejected_by` or an `untested` token and no level moved (1,850 + 1,161 pairs):
labelled nitrate 476 5b rows -- `contradicted_label_twin` 236,
`contradicted_required_line_absent` 153, `chemistry_rule` 123 (73 on the rule
alone), own-line a / b / c 29 / 28 / 13, `contradicted_carbon_count` 19,
`contradicted_line_too_high` 11, `outside_enumerable_space` 16; uronium 16 5b
rows -- `chemistry_rule` 11 (10 alone), REQ 3, rule C 2, own-line c / b 2 / 1.

Known limits: the own-line refutations are recorded as group 1, but on an MS2
bench the "own isotopes" reason rejected a right ion in 79 of 81 rows -- they
are re-validated before any count calls them "contradicted" in
public. Publish (`io/publish.py`) does not carry the fields yet.

## 3. The facts the scale reads

### 3.1 The rows

The isotope probes need **every** per-file ledger row with height > 0
(unexplained, artifact and reagent rows included): a line is "present" when a
peak is there, whatever the engine called it -- except an `artifact` row (a
side lobe the per-file guard marked, cleanup's ringing), which is no line: the
probe reads the tallest OTHER peak in the window, and a position only
artifacts hold is untestable (`shadowed`), never absent (§5.3). A batch reads its per-file
ledgers from the `per_file/<sid>_ledger.csv` files it has just written, with
pandas' default CSV parser, in sorted sample-id order, so the batch and a
post-hoc re-level of its run directory see byte-identical inputs. Text cells
treat `pd.NA`, NaN, `"nan"` and `"<NA>"` as empty.

### 3.2 The pair facts

Pooled over the source's files (a batch: `tied` and `lowconf` need ALL rows,
`below` and `lead` ANY):

| fact | from | what the scale does with it |
|---|---|---|
| `iso_veto` | the isotope checks, `tables/iso_checks.csv` (batch only; rules C / REQ / HIGH on the stamped time series, and the merged-ledger isotopologue gate's `SAT` rows) | step 0: rejected (5b). Two vetoes also take the reading out of the merged ledger, so the merged ledger and the pooled level agree: a `SAT` row (the line is another merged ion's isotopologue at its expected ratio; [MERGE.md](MERGE.md) §3 step 4c) and, on an Orbitrap-class batch, a `REQ` veto whose absent line is an element-signature line (⁸¹Br / ³⁷Cl / ³⁴S / ²⁹Si / ³⁰Si; step 6a) on a reading no curated list names and no known-species decision holds. The isotope-line withdrawals are handed in the same way: batch/r3.py `after_merge` withdraws a merged reading that is another trace's isotope line and records it in `tables/r3_withdrawals.csv` (action `withdraw`); `iso_checks.withdrawal_veto_rows` turns each into a `WD` veto row (note `isotope line of another trace (...)`) that the batch's level step adds beside the `SAT` rows, so the pooled pair -- still fed by its per-file rows -- reads 5b, `rejected_by` `contradicted_isotopologue_of_other`, and lends no row to its neutral's other channels. The per-file ledgers record both decisions (the rows on a stripped line as the parent's isotopologue or unexplained; every row of a removed reading that left the merged ledger released to unexplained), so those rows no longer feed the pooled pair; a file that commits the stripped reading away from the line still levels it, at 5b through its `SAT` veto. The veto rows stay in `tables/iso_checks.csv` |
| `label_veto` | the 15N-twin facts of a labelled-nitrate batch, `tables/label_twins.csv` (batch only): a 14N line above its cluster share (`excess`), without its 15N partner (`absent`) or, on an Orbitrap-class batch, the 13C shadow of the committed ion 8.1 mDa above it (`shadow`: a fixed fraction of that ion's 13C line, tighter than its own 15N twin; `batch/label_twins.py`), and a 15N reading without its 14N twin | step 0: rejected (5b); its `alien` set (a 14N line the label shows is another ion) also stops a label pin. A `shadow` line's Assigned merged readings are also Candidate ([MERGE.md](MERGE.md) §3 step 6c): otherwise the veto reaches the merged tier only through `label_twins.demote_vetoed` ([MERGE.md](MERGE.md) §3 step 5): a refutation naming another ion (the `shadow` line, a 15N reading without its 14N twin) caps an Assigned reading Candidate, an `excess` / `absent` line (the same ion as the organonitrate) leaves the vote's tier with a note |
| `lowconf` | every row's confidence `Low` / `Suspect` | step 0: the 5a ceiling (§4) |
| `below` | `below_assignability` (the assignment argues with itself) on any row | step 0: rejected (5b) by an implausible-chemistry setter; O≥11 on a mass-saturated window alone is a tag (§4) |
| `lead` / `lead_by` | `tentative_lead` (the proposal is unsupported, not contradicted) and its setter | **no level effect**: printed as the `lead` tag on every level |
| `tied` | the arbiter's near-tie | a `tie` tag on 5a; no level effect |
| `ion_only` | an ion-only channel (`[M]-.`), an acid-cluster row (`[M+HNO3+NO3]-`, `evidence.ACID_CLUSTER_ADDUCTS`; [REAGENTS.md](REAGENTS.md) §3b), or a record-made row (`levels.records`) | 4c at best (§8), `ion_only_why` names which; out of the per-neutral pools both ways (never a second channel, acid branch or anchor) |
| `label_untie`, `upair`, `lead_lift` | rule K's untie, rule U's neutral pair (`tables/neutral_pairs.csv`), rule H's halogen lock | recorded in the facts table; read by no step of the scale |

The facts table also records, pooled, the facts the merge vote's private
class is computed from (§13; the vote reads them per file): `iso`,
`multiline` / `multiline_elements`, `carbon_ev`, `chan2`, `anchor`, `branch`,
`reagent_only_iso`, `res_ok` / `resolvability`, `saturated`, `known_fam`,
`corroborated`, `neutral_backed`. No step of the scale reads them.

On a single file there are no batch checks: `iso_veto` and `label_veto` are
False per file.

### 3.3 The run inputs

What a source needs beyond its ledgers (`RunInputs`): the reagent profile
name, the context (with the run-level switches of its context profile,
`context_flags`: the NOx-skeleton readings of a nitrate Orbitrap run, the strict
small-acid band of a negative-mode TOF or unknown-class run), the
polarity, the active reference lists and their activation record, the width model, the per-file stats (height gates and the
degeneracy stage's calibration), and for a batch the stamped time series, the
merged ledger, the protected neutrals, the batch-check tables and the run's
`amine_r_min`.

### 3.4 The reagent halogen

The pair facts (§3.2: `reagent_halogen`, `reagent_only_iso`, rule H's lock
lift) and the merge vote's class (§13) read the reagent's halogen. It is the
halogen the run's **declared analyte channels** name (`evidence.channel_halogen`):
Br for a channel set holding `[M+Br]-` or `[M+HBr+Br]-` (a bromide or mixed
nitrate/bromide reagent), likewise Cl / I, none for a halogen-free set.
Declared, not opened: a side channel a nitrate run opens (`[M+Br2]-` asked for
with `--side-channels`; [REAGENTS.md](REAGENTS.md) §3b) makes it no bromide
reagent.

- **Per file:** `assign.run` takes it from the channels before the
  side channels join, hands it to the file's pair facts and records it in
  the file's stats (`per_file[i].reagent_halogen` in `batch_summary.json`); a
  batch's parent computes the file's vote class with that same halogen.
- **Pooled:** the batch's reagent profile's channels, recorded as
  `batch_summary["reagent_halogen"]`.
- **Post-hoc** (`evidence.source_from_run_dir`, `scripts/level_ledger.py`, a
  decoy arm in its main run's context): the run's recorded `reagent_halogen`,
  else the declared channels of the run's reagent profile (`reagent`, a run
  made before the record).

Where no channels are known it falls back to the halogen of the source's
**commonest cluster adduct** (`evidence.detect_reagent_halogen`,
`evidence.DETECT_HALOGEN`): a ledger CSV levelled alone without `--reagent`
(with it, the profile's channels, §10.4), a `--corroborate`
source re-levelled for the vote's cross set (`vote_cross_neutrals`), a
per-file stats record without the key. `[M+Br]-` → Br, `[M+NO3]-` → none: a
nitrate channel with two stray `[M+Br]-` rows against 346 `[M+NO3]-` is a
nitrate channel. The count is a guess on a mixed reagent: on the mixed
Br-/NO3- TOF it flipped to none when per-file `[M+NO3]-` M0 rows came to
outnumber `[M+Br]-` 3907 : 3847, and the reagent-81Br rule went off for the
whole run.

## 4. Step 0 — sort out

- **The reagent bucket.** The neutral is made only of the reagent's own
  molecules (at least one that is not water; water alone only on a cluster
  adduct) and is read on a reagent adduct:
  - nitrate (negative runs): HNO3, H^NO3, HBr, H2O on `[M-H]-`, `[M+NO3]-`,
    `[M+^NO3]-`, `[M+Br]-`;
  - uronium (positive runs): urea, NH3, H2O on `[M+H]+`,
    `[M+(CH4N2O)H]+`, `[M+NH4]+`;
  - PAm (the propylamine profile, keyed by the profile, not the polarity:
    `REAGENT_MOL_BY_PROFILE`, `REAGENT_ADDUCTS_BY_PROFILE`): X `[M+C3H7NH3]+`
    and X+C3H9N `[M+H]+` are the same ion, so the bucket reads the ION on either
    channel -- [(C3H9N)k(H2O)w+H]+ with k >= 1 (`propylamine`, `2 propylamine`,
    `propylamine + H2O`; `H2O` alone on the cluster) and every shipped PAm
    reference ion (`reference_ions.propylamine`: C3H5+, C3H7+, dipropylamine
    H+ C6H16N+, and C6H18N3O+ = C3H8N2O · C3H10N+, read as C3H8N2O
    `[M+C3H7NH3]+` or as C6H17N3O `[M+H]+`). Urea and NH3 are no PAm reagent.

  Evidence: `reagent bucket · reagent identity (urea + H2O) · ...`; on PAm e.g.
  `reagent identity (reference ion C6H18N3O+ (C3H8N2O . C3H10N+))`.
- **5b.** Any one of these rejects the pair:
  - `iso_veto` or `label_veto`;
  - the committed reading is contradicted by its own isotope lines (§5.3);
  - a `below_assignability` setter of implausible chemistry: the O-monster,
    the carbon cluster, an implausibly carbon-rich skeleton, an implausible
    ionization, an off-calibration residual fit, a refuted fluorine ladder. The
    setter is read from the row's `tier_reason` / `commentary` text; a below
    flag no setter text explains is rejected too (`below: setter not found`).
    Unconfirmed fluorine is no rejection on its own: see the ceilings below.
  - "O≥11 on a mass-saturated window" alone is not a rejection: it is a tag
    (`O>=11 on a mass-saturated window (degeneracy statement, not a rejection)`).
- **Untestable (5b).** An ion with no composition, or a committed neutral
  outside the enumerable space that no widening admits: nothing could be
  enumerated or tested.
- **The lowconf ceiling (5a).** `lowconf` alone (every row Low / Suspect and no
  other rejection) does not reject: the pair is levelled on
  its facts — untestable stays 5b, competitors left stay 5a — and reads at most
  **5a**, `engine confidence Low/Suspect in every file: not established (5a
  ceiling; a file at Good or High lifts it), not refuted` (tag kind `lowconf 5a
  ceiling`). It still anchors nothing: no member of the series exclusion, no
  route, no ladder. The flag tracked the calibration centre more than the
  chemistry (the mass-dependent recentring alone moved 40 pairs out of it and 13 in); on
  the two Orbitrap runs the scale was validated on it was the only reason of
  86 (labelled nitrate) and 174 (uronium) 5b pairs.
- **The fluorine ceiling (5a).** Unconfirmed fluorine alone
  (`cleanup.demote_unconfirmed_fluorine`'s below flag, F ≥ 4 with no confirming
  heavy line; with or without `lowconf`) is the same ceiling: ¹⁹F is
  monoisotopic, so MS1 can never confirm the F count, and nothing refutes it.
  The pair reads at most **5a**, `fluorine count unconfirmable in MS1 (19F has no
  isotope line): not established (5a ceiling), not refuted` (tag kind `fluorine
  5a ceiling`), and anchors nothing. With any other rejection (a veto, own
  isotopes, another setter) it stays 5b. On a 2026 chamber campaign's
  labelled-nitrate batch this flag alone held 43 of the 49 MS2-confirmed
  readings at 5b. A reading its CF2 ladder lifts (>= 2 ladder lines, one a
  +/-1 neighbour, none refuting it) is not flagged at all, so neither the
  ceiling nor a rejection applies to it (`assignment/fluorine.py`,
  ASSIGNMENT_DETAIL §4.2 / §5.6). A ladder its own 13C line (on an Orbitrap-class
  file only at a predicted 13C S/N >= audit_min_snr13, the audit clamp's gate) or
  the 14N twin of its 15N alias refutes keeps the flag, and its refusal note (`does not lift the
  refusal: ...`) is a second setter, `refuted fluorine ladder`: the reading is
  refuted, not only unconfirmed, so it is 5b. A ladder that lifts the refusal
  but is not full (fewer than three committed members, or an untested 15N
  alias: the reading stays Candidate, `... not refused, but Candidate ...`)
  leaves the F count unconfirmed too: the pair fact `f_ladder_lift` (any file)
  adds the ceiling reason `fluorine ladder incomplete`, so such a pair reads at
  most 5a with the fluorine ceiling's text, and anchors nothing.

## 5. Step 1 — the ion formula → else 5a

### 5.1 The calibrated window

Each file's window is **mu ± 3 sigma** (`K_SIGMA`) of its mass calibration.
The calibration is the degeneracy audit's own (`stats["degeneracy_cal"] =
{mu, sigma}`, persisted per file since the scale exists). A run made before
that refits it: the (mu, sigma) that reproduces the stored
`degeneracy_density` values on a grid around the recomputed calibration
(kept when it reproduces ≥ 99 % of them). A file the batch calibrated on its
pooled core (`tier_calibration: pooled` in its stats, assignment/calpool.py;
MERGE.md §3 step 1a) has its lent window -- its own centre; the run sigma when
any file calibrated alone, else the pooled sigma -- as its `degeneracy_cal` and
takes it as its window; the run window is read off the files that calibrated
alone, and off the pooled windows only when none did. A file lent a calibration
file's window (`--tier-calibration`, assignment/calfile.py; MERGE.md §3 step 1b:
`tier_calibration: campaign` -- a json pooled over runs of the same reagent,
polarity and scan range -- or `lent` -- another scan range, or another reagent on
the same polarity over the same days when `--tier-calibration-lent` allows it,
or another scan range of the same reagent whose transfer check refused when
`--tier-calibration-force` overrides it) is read the same way: its lent window is its window, and the run window comes off
the files that calibrated alone first. The windows' sources are, in order of
preference: `per_file` (the file's own core), `pooled` (the batch's pooled core),
`campaign`, `lent`, `none`; `batch_summary['levels_calibration']` names the
batch's weakest, and `peaky relevel` re-levels a finished run with a json. An uncalibrated file in a
batch takes (median of `ppm_error - ppm_error_cal`, the run sigma), the run
sigma being the median of the per-file sigmas. The run window is the median of
the per-file windows. A source none of whose files is calibrated, alone or
pooled, has no run sigma and no window: its pairs get no level (§2.3, "No
level"), and the enumeration refuses a non-finite window.

#### 5.1.1 Beyond the lock model's reach (Orbitrap)

A batch lock model (`batch/axislock.py`; a frame model's inner lock model)
corrects peak m/z only inside its scope: its segments' domains, holes
excluded. A peak outside the scope keeps its measured m/z, but each file's
centre is fitted on the corrected peaks. A sub-ppm model therefore carries its
correction at its first and last lock into the scorer's centre of every line up
to `reach_da` (30 Da) beyond it. This is the **edge carry**
(`masscal.edge_carry_at` / `carried_centre`). The levels judge each pair in
that same frame (`levels/lockreach.py`). The pair is placed by its pooled m/z,
which is on the served axis like the per-file ledgers:

| state (`orbi_axis_state`) | where | window | level |
|---|---|---|---|
| `in_span` | the served image of the lock span, a hole or a gap between segments included (the model interpolates there) | as before | as before |
| `carried` | the scorer carried the line (`edge_carry_at` ≠ 0) and that side's carry passes its check, or the check is not run | centre = the carried centre: the run centre + the carry at the pooled m/z; each file's centre + the carry at that file's m/z (`RunContext.window_at` / `file_window`: the per-file competitor probes, the engine alternatives' file windows, the committed reading's z and the order the candidates are tested in) | from its facts |
| `outside` | past the lock span and not carried: past `reach_da`, under a model the batch granted no carry, on a frame batch, or carried by a side whose carry fails its check | as before | as before |

The state is a record. It moves the window centre where the line is
`carried` and nowhere else: no state caps a level, and an `outside` pair is
judged exactly as it was before the edge carry was read. An earlier version
of this rule capped every `outside` pair (and a hole) at 5a. On graded truth
that cap broke more right levels than it fixed and caught no wrong ion, so
it was dropped, together with its `axis_ok` variant.

**The carry is the scorer's.** The levels take the record the scorer reads
(`lockreach.scorer_carry`, as `io_mascope.axis_edge_carry`): the per-item
fit's own `edge_carry`. A frame batch serves each item its frame map
(`FrameSet.for_item`), which carries no edge, so on a frame batch nothing is
carried and a pair past the inner model's span is `outside`, even where the
inner model's stats or `mass_axis.edge_carry` (the raw model's) hold a record.

`orbi_carry_ppm` is the carry the window centre took.

**The carry's check** (`lockreach.carry_check`). The carry is measured to be
the axis to about 0.1 ppm within its reach (`assign_batch.EDGE_CARRY_DA`). The
committed Assigned readings it carried are its test, taken per side. For each
pair, take the median per-file error from its carried centre (the file's level
window centre plus the carry at that file's m/z). The decision is the median
over pairs and its standard error (SE = `SE_MEDIAN` x `MAD_SIGMA` x MAD /
sqrt(n), the MAD over the pairs' medians). A side **fails** only when that
median lies further than `CARRY_CHECK_PPM` (0.1 ppm) **and** further than
`CARRY_CHECK_SE` (2) standard errors from the carried centre; a disagreement
within 0.1 ppm, or within the carry's own uncertainty, passes. The check runs
from 3 pairs, so its SE is always defined; an SE of 0 (every pair's median the
same) leaves the 0.1 ppm condition alone to decide. With fewer than
`CARRY_CHECK_MIN_PAIRS` (3) carried Assigned pairs on a side, the check is not
run and the carry stands, as the scorer used it. The side's result (passes,
fails or not run, with the number of pairs and rows, the median's standard
error, the median over rows and the mean of the pair medians) is written in
`orbi_carry_check` on every row the scorer carried, so a run records how its
check came out on both sides. A side that fails its check takes no carried
centre: its pairs are `outside` and read as before.

**The batch's own levels** read the lock model through
`assign_batch._levels_mass_axis`, which passes the batch's mass-axis record
(`lockreach.SUMMARY_KEYS`) when there is no TOF axis. A post-hoc re-level reads
the same keys from `batch_summary.json`, so the two agree.

Out of scope, and nothing changes:
- a TOF batch, which has its own axis rules (§1.3);
- a lock model the batch did not apply (`axis_ok`: nothing was corrected, so
  there is one frame and nothing is carried);
- a reference wave;
- a batch without a mass axis;
- a lock-model record this build cannot read (logged as a warning).

The `orbi_*` columns appear only on an Orbitrap source with a lock reach.

### 5.2 The space and the competitors

The **space** is the run's element space as the degeneracy audit builds it,
narrowed to the families with real evidence and without cross-family
mixtures: the context profile plus the contaminant families at least
`FAMILY_MIN_FILES` (2) of its files hold real evidence for
(`context.level_families`; every such family on a one-file source), plus the
curated formulas (the pass-0 registry of the polarity and the active
reference lists), over the reagent profile's adducts and the pair's own
adduct.

- **Real evidence** (`context.family_evidence`). The context's declared
  pass-3 families and the reagent's own family are the context's space and
  are kept. A family that committed rows opened (`contaminant:<family>` M0
  rows, whatever their tier or GKA suffix) counts for a file only when a row
  of it is Assigned, or the file committed that row's own diagnostic isotope
  line (34S; 29Si / 30Si; 37Cl; 81Br: an isotope child or an `isotopologues`
  record, the tier engine's bookkeeping, in any of the ledger's spellings:
  `37Cl2`, `2x37Cl`, `37Cl(pair)`, `81Br37Cl(pair)`) -- a line of an element the row's
  neutral carries and its adduct adds none of (the 81Br line of an [M+Br]-
  reagent cluster is the adduct's). Fluorine has no minor isotope and a
  fluorinated row's Assigned tier rests on mass alone, so `fluorinated` needs
  a CF2-step chain of at least `FAMILY_F_CHAIN_MIN` (3) Assigned F-bearing
  neutrals in the file (distinct neutrals one CF2 apart, on any adduct and by
  any route: a perfluoroacid series from the pass-0 registry counts, also when
  the file commits some members as [M-H]- and others as a nitrate cluster; a
  neutral read on two adducts counts once). A family at least two
  files opened but fewer hold evidence for is kept on
  `RunContext.families_unevidenced`; a family one file alone opened, on
  `families_dropped`. Before, Candidate junk rows in two files opened
  `fluorinated` for every pair of a uronium run, and its C2H-6N2O2 == FPSi
  alias (0.064 mDa) parked the CHO urea adducts at 5a.
- **No cross-family mixtures** (`space.level_profiles`). A family's profile
  raises the caps the context sets to zero to the family's ceiling, as in the
  degeneracy audit; it keeps another heteroatom of the context's budget only
  when an open family brings that element too (N, the CHO(N) core, always).
  With `fluorinated` open on a uronium run, a fluorine formula may carry Si
  (siloxane / pdms are declared) but not P or S; on ambient air, not Cl or Br.
  The context profile itself is unchanged.
- **The shadow space** (`RunContext.space_shadow`): the space of every family
  at least two files opened, with mixtures -- the space before this rule. The ions
  only it proposes are not competitors: they are listed in
  `competitors_left` after `not counted (element family not open on
  evidence)` and counted in the ion text, and they still vouch for their own
  in-band lines in test (b) (§5.3), so a line only such a reading explains
  refutes the committed reading as it did before. An engine alternative only
  the shadow space admits is not counted either. None when the two spaces
  enumerate the same profiles.
- **A reading the level space does not admit** (`space.space_of`). A
  committed neutral the level space drops (a fluorine reading on a run whose
  fluorine has no evidence, a cross-family mixture, or a neutral outside both
  spaces, then D5-widened from the shadow) is levelled in the shadow space
  exactly as before: its own family's competitors count, and its
  decompositions, the split and the route aliases read the shadow too. A
  curated formula passes every profile, so it is judged by its heteroatoms:
  one whose elements no level profile carries together and a shadow profile
  does (a perfluoroacid from the pass-0 registry on a run whose fluorine has
  no evidence) is levelled in the shadow as well. The narrower level space
  only takes competitors away from the readings it admits.
- **A reading whose own heteroatom is unconfirmed**
  (`competitors.unconfirmed_heteroatoms`). A committed neutral the level space
  admits that carries a heteroatom (S, P, Si, F, Cl, Br, I) none of its own
  in-band isotope lines confirms (the committed reading's matched elements,
  §5.3: a line in band in at least half of its testable files, >= 3 on a
  batch; a line of an element its adduct adds is the adduct's, as for a
  family's evidence: the 81Br line of a Br reading as [M+Br]- confirms
  nothing) takes no competitor away: the ions
  only the shadow space proposes count for it, as before. F, P and I have no
  minor line, so a reading carrying them never qualifies. Without this, an
  Si2 reading of a CHO urea adduct (Si2H4 == CO3, 0.41 mDa; the CHO reading
  outside the calibrated window) whose only competitor was an unevidenced
  fluorine reading read 4b 'ion: unique in the calibrated window' -- its
  silicon no better evidenced than that fluorine. A CHO(N) reading, or one
  whose every heteroatom an own line confirms, keeps the narrower space.

A committed neutral the space drops is
enumerated in the space widened to admit its class, so same-class competitors
are still counted instead of the pair reading "unique" vacuously. On a run
whose context profile reads NOx skeletons (`context_flags`, a nitrate-reagent
Orbitrap-class run; [ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md) §8.3) the space
uses that profile: its filter admits an organonitrate through its carbon
skeleton, and the widening reads the Van Krevelen reading that needs the least
of it. On a negative-mode TOF or unknown-class run the space carries the strict
small-acid band (C3-C4 CHO acids only), so those acids count as competitors there
too. A per-file level reads the file's own switches, the batch level the
batch's record (`batch_summary.json['context_flags']`).

The **competitors** of a pair are every ion of that space inside the window,
probed at the pooled m/z in the run window and at each file's m/z in that
file's window (the union), plus the engine's own alternatives (a tied
alternative always; an untied one inside a window). The committed ion and any
reading with the same element counts (the same ion read another way) are not
competitors. A committed reading's isotope line that predicts ≥ 1/2 of the
observed height in ≥ 1 file is a competitor too (an isotope-line competitor,
`<label> line of <neutral> <adduct>`).

**Rule 2 (level option `hc0_step1`, off by default).** On a row its own HC0
pattern opened ([HALOGEN_CLUSTERS.md](HALOGEN_CLUSTERS.md) §5) whose line pins
a separable halogen set (`Opened.ion_hal`), every competitor left whose ion
carries another (Br, Cl) is excluded; a competitor with no composition
(an isoline) and a same-set one stay. The ion text adds `HC0 set (<set>, route
<route>) excludes N`; `competitors_left` lists what remains. An unopened row,
and every row with the option off, is byte-identical. A row opened with
`hc0_vk = on` is enumerated in an opened space whose (H+X)/C upper bound does
not apply to its own (Br, Cl) set; the base space is never changed.

### 5.3 The isotope line model and the tests

Each candidate's observable lines are predicted count-aware (fine structure
merged within the width model's FWHM) and probed in every file the pair was
seen in:

- a line is **testable** at ≥ 3× the file's height gate (`DET_X`); ≥ 5× for
  the light 15N / 18O lines and composite lines (`DET_X_MINOR`); where the
  file's row carries the server S/N, also at a predicted line S/N ≥ 10
  (`DET_SNR`): the gate is one number per file, and a composite file's windows
  report down to floors 2-14× apart. The S/N condition binds the
  contradictions only: the matched elements below count every file at `DET_X`,
  where a file under `DET_SNR` whose line is missing counts against the match
  and one whose line is in band counts for it -- except a C-only line (13C,
  2x13C) on an Orbitrap (the 13C clamp's gate
  extended to the vote): its miss counts only at a predicted S/N ≥ `DET_SNR`,
  a file under it is untested, not a miss; its hits still count at `DET_X`.
  The 13C gate (§8) supersedes this vote for C on an Orbitrap (it reads only files at
  predicted S/N ≥ 10, hits and misses alike), so the vote's gate keeps the two
  consistent and moves no level: on the smoke runs re-levelled (a urea and a
  15N-nitrate 40-600 batch, two TOF days) every column is identical;
- it is **present (in band)** at 0.5–2× its predicted height (`BAND`); a line
  within 0.5 Da of the file's first / last peak is untestable (`SCAN_MARGIN`);
  a 37Cl-bearing line is probed at its exact position, the resolution taken
  into account (`CL37_NEIGHBOUR_FWHM`);
- an `artifact` row is never the line: the probe skips it (also in the 25 ppm
  reach for a displaced line, and when an isotope-line competitor's position is
  read), and a line whose window only artifacts hold is untestable
  (`shadowed`), so an artifact neither occupies a line nor empties it -- the
  rule the element-evidence predicate and REQ follow on an Orbitrap;
- a reading whose ion carries the label (`^N`) predicts the labelled
  reagent's 14N impurity line, n(15N) × (1 − purity) / purity of M0 at
  −0.997 Da (`14N (reagent impurity)`): only the engine's own twin or child
  (or the M0 of a reading the levels already refuted) there at ≥ 0.5× matches
  it; any other peak at ≥ 0.5× — an unrefuted reading's M0 or an ion the
  engine left unexplained (the same neutral's 14N cluster sits at exactly that
  m/z and can sit far above the impurity level) — leaves the line present
  (tested, neither bad nor matched); below 0.5× it is too low (there is no
  upper bound);
- the line efficiency of each element is measured on the run (the median
  seen/theory height of the committed readings' single-element lines,
  clipped to [0.25, 1]).

The tests, per candidate:

- **(a)** a line absent, too high or too low in ≥ 80 % (`ABSENT_FRAC`) of ≥ 3
  testable files (`NMIN_FILES`; 1 on a single-file source);
- **(b)** another candidate's observed in-band line this one predicts nothing
  comparable at (> 4× what it predicts there, `B_FACTOR`); a reading only the
  shadow space proposes (§5.2) is such a candidate too, never itself a
  competitor. Where the line is in band for the **committed** reading, a
  competitor already predicts nothing comparable at > 2× (`B_FACTOR_COMMITTED`,
  the band's upper edge `BAND[1]`; truth-checked): the line the
  committed reading explains sits above the competitor's band. Only the upper
  side counts (a line < 0.5× a competitor's prediction is not), and the
  committed reading itself is refuted on `B_FACTOR` alone, so this rule only
  removes competitors (it raises levels, never lowers them). The competitor's
  text reads `... (in band for <committed>, > 2x what <competitor> predicts in
  n), predicts ...`, n the files only this rule counted. On the 12 truth-set runs
  re-levelled (an ambient campaign's 15N-nitrate, urea and NO+ batches) it excludes 94 competitors of 19 pairs and moves 4
  rows of 3 truth lines up (5a -> 3c twice for a urea cluster of a chlorinated
  phosphate whose Cl3 37Cl line a Si4/S competitor predicted at 0.25×; 5a -> 4a
  for two Cl7 nitrate clusters), all to their truth level (grades A/B); none
  moves away from it, and no grade C level moves. The campaign's 3 larger runs
  add 224 exclusions on 41 pairs and 4 more rows up (2 to the truth level, 1
  unverifiable, 1 still under it); none breaks. A two-sided variant (also
  < 0.5×) moved the same 4 rows but made over 300 more exclusions, some protecting
  wrong committed readings, and was not built;
- **(c)** the observed carbon count (the batch's rule-C reading where it is
  testable, else the per-file 13C line, counted in the files where rule C would
  count the spectrum: a 13C line ≥ 5× the edge and, with the server S/N, a
  predicted 13C S/N ≥ 10) differs from the candidate's by more than
  max(1.5, 0.25 nC, 3 se) (`C_TOL_*`);
- **(k)** on a labelled-nitrate run, a reading that can only be a 14N
  `[M+NO3]-` cluster implies its 15N twin at +0.99703 Da (`D15N_TWIN`) at the
  file's twin ratio; absent or too low in ≥ 80 % of the testable files.

A candidate is **contradicted** when (a), (b), (c) or (k) holds. A
contradicted competitor is excluded. A competitor is an ION (the alias rule,
`competitors.alias_rule`): one ion formula met as several readings of the same
element counts -- a nitrate cluster X `[M+NO3]-` and the covalent X+HNO3
`[M-H]-` -- is one competitor, named by the reading that sorts first, and it is
excluded only when EVERY reading is. (a), (b) and (c) read the ion alone and
hold for every reading at once; (k) reads the adduct as well and is run on each
reading, so a twin that rules out the cluster reading says nothing about the
covalent one and the ion stays while that reading stands. The rule can only
keep a competitor, never drop one. The competitor row's `alias_readings` lists
each reading with its outcome (`<reading>: stands`, `<reading>: excluded
(label twin)`, `<reading>: excluded` for an ion-only test; empty for an ion met
as one reading), and a kept row whose named reading the twin excludes says in
its `why` which reading keeps it (`the ion stays as <reading> (the label twin
excludes <name> only: ...)`); `scripts/level_ledger.py` reads the competitor
left from `alias_readings` (`alias_status`). A contradicted committed reading is a
step-0 rejection. A line **matched in band** in ≥ 50 % (`MATCH_FRAC`) of ≥ 3
testable files (at `DET_X`, with no S/N condition but on a C-only line's
miss, above) gives its element as a matched element — the positive fact of §8 when the neutral contains it.
On an Orbitrap batch with a stamped time series that vote is replaced, for the
facts only, by the series line test below.

#### 5.3.1 The series line test (the level gradient step 3, "M10"; Orbitrap)

By design, a line is judged on
the files where it is bright, never by pooling sub-threshold spectra, and it is
read from the stamped batch time series, not only from the files the batch
assigned (`levels/isoseries.py`):

- **files:** every file of `per_file/_batch_ts.parquet` where the pair's
  committed M0 is stamped; the parent in each is that stamped row. The file
  where the ion's trace peaks is among the assigned files for only 0-61 % of
  ions on the measured batches;
- **pool:** the files where the predicted line S/N -- the parent's server S/N x
  the raw line ratio -- is ≥ 10 (`isoseries.SNR` = `DET_SNR`), with **no
  minimum file count**. A line under ~S/N 7 is lost before peak picking, so
  pooling every file reads the line low (13C 0.79 of its prediction at S/N
  10-20, 0.08 at 5-10) and lets wrong carbon counts through;
- **reading:** in each pooled file the tallest non-artifact peak within the
  isotope position window of the line span. A file is untestable when the line
  is off its scan (`SCAN_MARGIN`), when only artifacts sit there, or when the
  peak is an unrefuted other reading's M0, a reagent row or another ion's
  iso_child (occupied); with no peak the height is 0. R = Σ h / Σ (H_parent x
  ratio); R_main the same against the line's main component;
- **band:** per run and per (line label, bin of s_max -- the highest predicted
  S/N among the testable files -- [10, 15), [15, 30), [30, ∞)): median ± 4
  robust sd (1.4826 MAD, floored at 0.02) of log R over the run's committed
  readings that `refuted_readings` does not refute, R > 0, ≥ 15 points
  (`isoseries.calibrate`, in `prepare_context`; `ctx.m10`). A line's bias
  depends on its S/N (13C reads ~0.90 at S/N 10-12, ~0.94 from 15), and one
  0.5 %-quantile band per run put the lower edge near 0.65. Fallbacks: the
  label's all-bin band, then the fixed 0.5-2x band of the efficiency-corrected
  prediction (`BAND`). Never fitted on truth;
- **fact:** R or R_main in band: the line's elements join the matched elements
  and its label the matched lines, for every full line (13C, 2x13C, 34S, 37Cl,
  81Br, 29Si, 30Si, 18O, 15N and their composites). C comes only from the line
  labelled `13C`; 2x13C and composite lines never give C, and the C-only labels
  are listed only when 13C passes. This replaces the vote above and the 13C
  gate (§8) for the facts; `committed_c13_test` carries the test's note and
  `c13_band_source` `m10-own-bin` / `m10-own-label` / `m10-fixed`. The 14N
  reagent line keeps the vote;
- **the 13C fact's carbon range:** a 13C fact keeps
  its level (4a) and says which carbon counts its reading admits
  (`isoseries.c13_c_range`, record column `c13_c_range`). A single 13C
  substitution's ratio to the all-12C ion is exactly linear in the carbon
  count, so a formula of nC' carbons predicts (nC'/nC) x the line nC predicts,
  and the same observed line reads R x nC/nC' as nC'. nC' is **admitted** when
  that reading (R, or R_main, as the fact itself is judged) lies in the band
  that judged the line, OR in the band nC''s own line would have been judged
  by: nC''s predicted S/N is s_max x nC'/nC, which can fall in another
  predicted-S/N bin with a wider band (a formula with two carbons fewer predicts
  a weaker line and is judged by the wider [10, 15) band; where that bin has no
  own band, its fallback, as the pipeline would use it). A count whose line
  would be predicted below S/N 10 is read only against the judging band (no
  band would judge it). The pool of files stays the one nC pooled, and the
  line's small non-carbon components are scaled with it. Because the range is
  read off the observed reading, a reading that sits off the band's centre is
  handled exactly; the old flag (`isoseries.c13_resolved`, kept as a function,
  deciding nothing) assumed the reading at the band's centre and used only the
  right formula's band, which is why 24 % of ±2 C decoys passed it at s_max
  15-30. The word **resolved** is used only where
  the range is exactly {nC}: the fact then reads `13C` and `c13_c_resolved`
  (kept for compatibility, derived from the range) is True. Otherwise the fact
  reads `13C line in band (count not resolved)` (`scale.FACT_C13_OPEN`; the
  label of scale 0.9.1, `13C (+-2 C not excluded)`, reads as it in
  `scale.fact_kinds_of`) in `committed_c13_test` (which ends with
  `; carbon range admitted 11-16 (formula 13)`), in `positive_fact` (the `13C`
  label of the own lines; `committed_matched_lines` keeps the plain label) and
  in `fact_kind`; `c13_c_resolved` is False. The label says only that a 13C
  line of about the right size is there -- an ion fact (§2.1.1), never a
  carbon count and never a split. No level depends on the range or the label;
- **not a contradiction:** the series test never refutes. Test (a) stays the
  vote above (token `contradicted_own_line_a`); (b), (c), (k), the isotope-line
  competitors, the efficiencies and the carbon counts are unchanged. Built as a
  contradiction too (the pre-specified form), it fixed 0 and broke 7 truth
  lines and sent 38 readings truth calls 4a/4b to 5b (mostly urea / NH4 adduct
  13C and 2x13C lines);
- **where:** an Orbitrap batch whose series carries the server S/N. A one-file
  source, a decoy arm, a series without `signal_to_noise` (the level fixtures'
  cut) and a TOF (`tof_lines`) keep the vote and the 13C gate.

Truth check (the surest truth set, grade A/B lines, each once; 15 Orbitrap runs and
5 TOF runs, pre-specified, with this fact-only form
disclosed as a post-hoc split): 186 moves, 118 fixed / 6 broken (exact McNemar
p = 4.4e-28), 3 grade-C moves; 13C carries it (117 / 5). TOF: 0 moves. Decoys on
the run bands: a hypothetical +S or +Cl formula passes 0 % of the time; a carbon
count ± 2 still passes 68-77 % at s_max 10-15 (14 / 8 % from S/N 30), so a 13C
fact from that bin says "a 13C line of about the right size", not "this carbon
count".

#### 5.3.2 The single-spectrum form (switch `PEAKY_ISO_SINGLE`, default off)

The batch checks and the tests above need several spectra or files: rule C 8 spectra (`C_NMIN`), REQ 3
(`REQ_NMIN`), test (a) and the matched elements 3 files (`NMIN_FILES`). A run of one file, or a pair seen in one
or two, therefore gets no isotope evidence however bright its lines (a one-file ambient Orbitrap run: 630 of 631
rule-C rows and every REQ row untestable, no competitor excluded by its lines, while 174 13C lines cleared the
S/N gate in the one spectrum). `batch/isosingle.py` adds the single-spectrum form of the same checks, used only
where the several-spectra form cannot run; a row that form tests keeps exactly its result, and with the switch
off nothing changes. It acts per row: any row with very few usable spectra takes it, also inside a large pool,
not only in a batch of few spectra.

- **Rule C**: in each spectrum at rule C's own gate (`C_KDL` x the edge, predicted 13C S/N >= `C_MIN_SNR13`),
  the per-file 13C rule (`iso_response.contradicts`: raw AND response-corrected, same direction) at a tolerance
  max(2.5, 0.35 nC, 3 sigma_C), sigma_C = nC x hypot(1 / the line's S/N, sigma_resp); sigma_resp is the spread of
  the file's iso_response fit at the line's S/N (ln(median / lower quantile) over the normal quantile of its
  `Q_LO`, floored at 0.05; 0.10 without a fit). A spectrum with no peak at the 13C position counts only where the
  line is predicted at S/N >= `LINE_SNR_MIN`. All the spectra must agree (agree, or contradict in one
  direction), else untestable. A single-form `agree` is a batch 13C fact (§8) under the same strict tolerance,
  and its count is test (c)'s observed count for a pair nothing else reads (`context._single_counts`): it can
  exclude competitors, never the committed reading (that is the rule-C verdict's job, at its own tolerance); a
  single-form `contradict` count enters test (c) only with the lowering sub-option. Test (c) judges a competitor
  on such a count at the single form's own tolerance (`isosingle.c13_tol`, max(2.5, 0.35 nC, 3 se)), never at
  its own tighter max(1.5, 0.25 nC, 3 se): a 12-C competitor against a count of 8.1 (|3.9| < 4.2) stays.
- **REQ**: a row with no line testable at `REQ_NMIN` is judged in the spectra where a required line is predicted
  at S/N >= `LINE_SNR_MIN` and >= `REQ_DET_X` x the floor: absent from every one -> `absent`; present in every
  one -> `present`.
- **Test (a), single-substitution heavy lines** (37Cl, 81Br, 34S, 29Si, 30Si; `lines.single_spectrum_a`): a line
  testable in fewer than nmin files is judged in the files where it is predicted at S/N >= `LINE_SNR_MIN` and
  >= its `det_x` x the gate, outside the scan edge and not shadowed: no peak in its position window in every
  such file -> refuted (a competitor is excluded: `iso(a): single-spectrum form: ...`, counted in
  `isotopes exclude`); in band in every such file -> the competitor stays and its why says so. A peak there that
  is too low, too high or another reading's makes no claim.

`LINE_SNR_MIN` = 100: an Orbitrap peak list keeps lines down to S/N ~3, and a line near the scans' floor reads
low in the summed list (the iso_response clip, 0.3 of its natural share); a line predicted at S/N 100 reads at
>= 30 even then, ten times the listing floor, so its absence is not a dim line lost.

Measured on a one-file ambient Orbitrap run (replayed, switch on, lowering off): 7 rows move, all raises, all
5a (3 to 4a, 1 to 4b, 3 to 4c), each by a chlorinated / silicon competitor whose 37Cl (29Si) line is missing at
predicted S/N 159-13,602; 13 rows gain a single-form batch 13C fact. Of the 141 rows still at 5a, 63 keep a
competitor whose heavy line is predicted under S/N 100 (at a gate of 50: 8 moves; at 20: 19). On a 4-file
batch (re-levelled from its finished folder): 21 raises (15 by a missing heavy line, 6 by the single-form
carbon count; measured while test (c) still judged that count at its own tighter tolerance, so the carbon-count
raises are an upper bound -- on a large field pool two such raises, competitors 3.9 and 3.0 C off a count with
single-form tolerances 4.2 and 3.5, were the ones the tolerance fix removes). With the lowering sub-option: 19 / 22 rows to 5b by a single-form rule-C contradiction; on the
one-file run many of them are common CHO acids whose 13C line reads 0.1-0.2x even raw -- the summed spectrum
censors dim 13C lines beyond what the file's response corrects, so the lowering stays off until an A/B.

Raises and lowerings: an excluded competitor and a 13C fact can only raise a level. A single-form contradiction
(rule C `contradict`, REQ `absent`, the committed reading's own line absent) is written whenever the switch is on
(its note ends `not applied (PEAKY_ISO_SINGLE=lower is off)`) and acts -- the `veto` column (5b; an element-
signature REQ line also takes the reading out of the merged ledger), the committed reading's contradiction --
only with `PEAKY_ISO_SINGLE=lower`, kept apart until an A/B against a truth set. Orbitrap class only (a TOF's
rule C does not run, its REQ and lines take their own forms).

### 5.4 Series exclusion and the outcome

**Series exclusion** (CH2 and CF2 only). When the pair sits in an ANCHORED
homologous series — a chain of committed pairs on the same adduct, neutral ± k
units, with ≥ 2 members at the right spacing that an internal pass reads as
route-anchored (seen through two of the reagent's own routes) — a competitor
is excluded when the competitor shifted by the same k units, on its own
adduct, is a committed ion at none of the anchors' spacings. An
other-source partner (§10.3) counts as a route for the anchoring. Isotope-line
competitors are never series-testable. It is iterated with the ladder to a
fixed point (≤ 20 passes). It stays in step 1
although its anchors are route tags: it is not a level-3 unlock, and without
it established ions fall to 5a (measured when the scale was built: 30 pairs,
0.41 % of the committed height, on a labelled-nitrate Orbitrap run; 8 pairs,
0.04 %, on a uronium Orbitrap run).

**Any competitor left: 5a.**

## 6. Step 2 — the split → pinned or open

An established ion can still be several neutrals: X on adduct a is the same
ion as X' on adduct a'. Step 2 asks whether the committed neutral / adduct
split is the only plausible one.

### 6.1 The grid and the side-channel lock

The **grid** is the run's adducts: the reagent profile's, every non-ion-only
adduct the run committed, `[M+NH4]+` beside `[M+H]+`, and the pair's own
adduct — minus the **locked side channels**.

- **Side channels are locked.** `evidence.SIDE_CHANNELS_LOCKED = True` is the
  single switch: formate, acetate, CO3-, O2-, O3-, NH4+ (except the uronium
  run's own channel, below), Na+ and chloride never enter the grid or the route
  classes (the uronium run's `[M+NH4]+` is in the grid but is not a route
  class). `evidence.UNLOCKED` (empty) is the hook for a side-channel sweep: a
  channel name there (e.g. `"formate"`) is unlocked alone. The batch records
  both (`batch_summary.evidence_levels.side_channels_locked`, `.unlocked`).
- **Chloride is locked too.** No run scored it, and the data do not show the
  channel (X − HCl partner presence LR 0.86 against formula neighbours).
- **Not side channels, so they stay in the grid:** unlabelled `[M+NO3]-` on a
  labelled-nitrate run; `[M+NH4]+` on a positive run, which is the uronium
  profile's own channel (the amine gate decides it, §6.5).
- **The locked-channel note.** Where a locked channel WOULD open a pinned
  split, the split text says so — e.g. `side channels locked (acetate, formate
  would open it: formate: C9H14O [M+CHO2]-; ...)`, or for chloride (the split
  re-run with `[M+Cl]-` added) `side channels locked (chloride would open it:
  C10H16O4 [M+Cl]-)` — with the tag `side channels locked` and the fact column
  `side_aliases` / `chloride_open`.

### 6.2 A plausible decomposition

The neutral of a decomposition must pass all of these: counts ≥ 0, not
empty; integer DBE ≥ 0 under Senior's rule and the O cap (a curated formula
is not exempt); inside the run's element space; no labelled reagent atom.

### 6.3 The context window and the reagent-isobar window rule

A decomposition can also fail ONLY the run's context window (the reagent
profile's H/C, O/C, N/C ... ranges, `context filter: ...`) while it passes
everything in §6.2. One rule decides such a window-only reading:

- **The context window does not exclude the X+reagent isobar.** When the
  committed ion is a reagent cluster of X (its adduct carries a reagent
  molecule R) and the window-only reading is X + R on the adduct without R,
  i.e. `adduct_delta(a) − adduct_delta(d) = R`, the reading stays live and the
  split is OPEN:
  - uronium: urea CH4N2O (X·urea·H+ = `[M+(CH4N2O)H]+` of X vs `[M+H]+` of
    X+urea);
  - nitrate: HNO3 (X·NO3- vs `[M-H]-` of X+HNO3), H^NO3, HBr;
  - PAm (keyed by the profile, `REAGENT_MOLS_BY_PROFILE`): propylamine C3H9N
    (X·C3H10N+ = `[M+C3H7NH3]+` of X vs `[M+H]+` of X+C3H9N): the split stays
    open unless another rule pins it.

  Split text `[X+reagent isobar admitted over the context window: ...]`, tag
  `X+reagent isobar admitted over the window`, column `window_isobar`.
- **The reverse direction is not this isobar.** When the window-only reading
  is X − R on the cluster (e.g. nitrophenol C6H5NO3 `[M-H]-` against
  C6H4·NO3-, a benzyne-type neutral), the window keeps pinning the split and
  the pin is disclosed: `[pinned only by the context window: ...]`, tag
  `pinned only by the context window`, column `window_only`.
- An NH4 reading the amine gate does not keep, or that the NH4 admissibility
  rule removes, is not a window-only reading: the gate or the rule removes it,
  not the window.

### 6.4 Pinned by

The rules in order; the first that decides wins.

1. **No ion composition** → open. **An ion-only channel** → open (`ion-only
   channel (process open)`).
2. **The 15N label** (a labelled-nitrate run): the ion carries the reagent's
   ^N on a ^N adduct, with no `label_veto` and not marked alien by the 15N-twin
   facts → PINNED (`label (...)`), and the label is a positive fact. An ^N ion on an
   unlabelled adduct → open (`label points to the cluster reading: ...`).
   One guard, G2 (`split.label_pins`): the committed neutral must carry no ^N
   itself (a reading of the labelled pool never pins, whatever space later
   admits ^N neutrals). Where G2 fails, the rules below decide, the split text
   adds `[15N label not counted: ...]`, and the label is no positive fact. The
   label pins a committed neutral the space calls not plausible: a plausibility
   guard (the label never overriding "committed neutral not plausible") moved 13
   pairs on the 15N runs and, on the graded truth, broke 2 and fixed 0 (truth
   check), so it was dropped.
3. **The PAm N-free rule** (a DECLARED chemistry rule, the PAm profile only):
   a committed `[M+H]+` whose neutral carries no N →
   open, `an N-free neutral cannot take a proton from propylaminium`, so the
   pair reads 4c with `ion_only_why` `split open: an N-free neutral cannot take
   a proton from propylaminium`. Propylaminium protonates only bases stronger
   than propylamine; an N-free neutral is none. No PAm truth set stands behind
   the rule: it is the chemistry declared, not a measured gate
   (`split.PAM_NFREE_RULE`). It never lifts a pair: 5a / 5b / the reagent
   bucket are decided before it, and on any other profile nothing changes.
4. **The amine gate** decides on a positive run with `[M+NH4]+` in the grid
   (§6.5).
5. **Only decomposition**: exactly one plausible decomposition, and it is the
   committed one (after the amine gate, the NH4 admissibility rule and the
   window rule have decided which readings stay) → PINNED.
6. **Halogen count**: a Br / Cl count no grid adduct can supply, whose line is
   matched in band → PINNED. As coded this rule is subsumed by rule 5 (every
   decomposition then carries the element, so "only decomposition" has
   already decided); it is kept for the record.
7. **Committed neutral not plausible** → open.
8. **k decompositions** → open (`<k> decompositions: <readings>`).

### 6.5 The amine gate and the NH4 admissibility rule

On a uronium run `[M+NH4]+` is the reagent's own channel: X `[M+H]+` and Y =
X − NH3 `[M+NH4]+` are the same ion. **The engine's rule**: NH4+ is assigned
only when there is a uronium parent (`cleanup.prefer_amine_over_ammonium`,
applied by the batch at merge). The scale calls the gate's own decision on
every `[M+NH4]+` reading in the grid, in the engine's order:

1. **Si in Y**: kept.
2. **Y protected** (a reflist-rescue, `known:` or `certified:` method in any
   per-file ledger): kept.
3. **The verdict.** The `[M+NH4]+` trace tracks the best of Y's own `[M+H]+` /
   urea-cluster parent traces with r ≥ 0.6 (`amine_r_min`; the run's own value
   when it set one) over ≥ 12 two-hour bins: kept, and the row carries the TAG
   **NH4 adduct tracks its parent** -- for a multifunctional Y, and for a weak Y
   (≤ 1 O or ≤ 4 C) with ≥ 7 C and at least one O. **Since scale 0.12.1
   tracking is a tag only: it neither pins the split nor counts as a 4a fact**
   (`split.AmineGate`: `pin=False`; the NH4 tracking truth check below).
   A tracking weak Y with ≤ 6 C
   (`cleanup.AMINE_WEAK_TRACKED_MAX_C`), or a hydrocarbon, is kept but the split
   stays open, and the engine notes it with its tier kept (`cleanup.nh4_weak_tracked`): the
   source makes the amide / imine Y + NH3 from a small carbonyl, and that amide
   tracks the carbonyl by construction (MS2, 2026 chamber campaign: the tracked
   weak Y were NH4+ adducts 10:13 at ≤ 6 C and 9:1 at ≥ 7 C, the one wrong a
   hydrocarbon).
4. **Otherwise** a multifunctional Y (≥ 2 O on ≥ 5 C) keeps its NH4 reading,
   open (`adduct-default`): NH4+ adducts of such oxygenates are the rule (MS2:
   117:4 in NH4+ CIMS, 35:8 on the Ur+ side channel). Where `[M+NH4]+` is a
   side channel (a uronium run), Y's parent channels absent from the time
   series still refute it (a real Y shows its urea cluster); on an NH4+ run
   (the profile's own adduct, `nh4_main`) many oxygenates show no other
   channel, so that absence says nothing. A weak Y, and a refuted one, is
   re-read as the amine Y + NH3 `[M+H]+`, unless that amine is
   valence-impossible: the NH4 reading is then kept, unconfirmed.

Without a time series (a single file, a decoy arm) the gate takes its
no-time-series path: steps 1, 2 and the valence exception only.

**The NH4 admissibility rule.** For a committed `[M+H]+` (an amine reading X),
an NH4 reading Y `[M+NH4]+` is admissible only if Y has a uronium adduct: the
**ion** of Y `[M+H]+` or of Y's urea cluster `[Y+(CH4N2O)H]+` is present in the
run — by ion composition, whatever neutral name it was committed under, on an
M0 row of any per-file ledger or a row of the merged ledger. Only an ion inside
the run's scan (the first / last peak over the per-file ledgers) counts as
missing; when both uronium ions of Y lie outside the scan, the reading stays
admissible. An inadmissible reading leaves the decomposition set before the
gate (columns `nh4_inadmissible`, tag `NH4 reading inadmissible`). An
uncommitted peak at Y's ion m/z, or a committed ion of another composition a
few ppm away, is not presence. When Y is admissible only through its ion under
another reading (typically Y·urea committed as `[M+H]+` of Y+urea), the split
text and the tag `NH4 reading admissible via Y's ion under another reading`
say where the ion was found; the gate's own parent lookup is by name, so its
verdict there can still be "parent channels absent", and the split is open.
On the PAm profile Y's parents are Y `[M+H]+` and its propylaminium cluster
`[M+C3H7NH3]+` (`split.PARENTS_BY_PROFILE`; the gate's co-variation verdict
tracks the same two), and every text says "propylaminium adduct ion" /
"propylaminium cluster" where a uronium run says "uronium adduct ion" / "urea
cluster".

How the gate's result sets the split:

| committed reading | NH4 reading | split |
|---|---|---|
| X `[M+NH4]+` | kept: tracks its parent (multifunctional X) | open: `NH4 adduct reading kept, split open (tracks its own [M+H]+/urea parent, r, bins)`; the tag `NH4 adduct tracks its parent`, no positive fact (4c; scale 0.12.1) |
| X `[M+NH4]+` | kept: tracks, but X weak / multifunctional X unconfirmed | open: `NH4 adduct reading kept, split open (<how>)`; no positive fact |
| X `[M+NH4]+` | kept by an exception (Si, protected, amine impossible) | PINNED, the exception named; no positive fact |
| X `[M+NH4]+` | not kept (a weak X) | open: `amine default (NH4 reading unconfirmed: <why>; ...)` |
| X `[M+H]+` | Y inadmissible | Y leaves the set; the usual rules decide (typically `NH4 reading inadmissible: no uronium adduct of Y (...); only decomposition`) |
| X `[M+H]+` | Y admissible, not kept | open: `amine default (NH4 reading unconfirmed: Y -- <why>)` |
| X `[M+H]+` | Y admissible, kept | open: `NH4 reading kept by the amine gate: Y ... -- the committed [M+H]+ (amine) reading is contested` |
| any other ion | not kept | the NH4 reading leaves the set (noted in the split text); the usual rules decide |

**NH4 tracking is a tag only (scale 0.12.1; truth check).** Until 0.12.0 a committed
X `[M+NH4]+` the gate kept because it tracks its parent was PINNED by the gate and counted as a 4a fact ("NH4
adduct tracks its parent", rung kind `NH4 tracking`). The check cut both and compared each cut against the
surest truth set (grade A/B decides; partly circular: that truth reads 13C and pairs adducts on principles close
to peaky's, and its NH4 vs amine calls lean on the same co-variation idea). That cut moved 237 pairs, all on urea runs
(235 4a -> 4c, 2 3c -> 4c), none elsewhere; on A/B truth lines 84 fixed / 40 broken (a pinned wrong neutral
counted as wrong; exact McNemar p 1e-4), urea 4a split-right .978 against 4b .942. Cutting only the fact
(4a -> 4b) did not separate (21 fixed / 15 broken). Tracking is now a TAG: the gate keeps the reading and its tier,
the split stays open (`NH4 kept, open`, 4c, `ion_only_why` `split open: NH4 adduct reading kept, split open (...)`),
`positive_fact` / `fact_kind` never name it, and the tag kind `NH4 adduct tracks its parent` (with `NH4 reading kept
by the gate`) records it. A post-hoc observation (not a rule): tracked rows that also hold their own 13C line broke
more than they fixed; a 13C line says nothing about NH4 vs amine, so no rule rests on it.
| any other ion | kept | the NH4 reading stays a live decomposition |

The amine default stays OPEN: the gate's fall-back to the amine is a default,
not a confirmation. It is the same ion, so the engine keeps the tier the merge
vote gave the ion (until 0.10 it capped the re-read at Candidate); the open
split is the only verdict on it.

## 7. Step 3 — level 3 (3c by name; 3b from MS2); level 2c

**3c** (scale 0.13.0; `levels/naming.py`) =
ion established (step 1) AND split pinned (step 2: the row reads 4b or 4a) AND
the installed name universe holds **exactly one compound** for the neutral
formula across all its integrated lists AND that compound has a **showable
name from a lifting source** (§7.0) AND the rescue guard does not withhold it
(§7.3). On a TOF under the level option `tof_3c_base = 4a` (the default) a
positive fact is needed too. Otherwise the row keeps the 4a / 4b its positive
fact gives, and every known name is a candidate (`universe_candidates`).

- **How it runs.** The decision (`decide.records`) levels every pair first,
  its pre-universe 3c included (a citable named entry on a 4a, §7.1); then
  `naming.apply` re-decides every pinned row at 4b, 4a or 3c by the rule above.
  2c, 3b, 4c, 5a, 5b and the buckets keep their level; every row gets the
  universe columns (§2.1.2). The step moves no ion, split or fact. It reads
  only record columns, so `peaky relevel --names-only` re-names a finished run
  from its `tables/evidence_levels.csv` alone (§7.0). On a source with MS2
  facts `levels.ms2.apply` runs after it (§7.4); a row MS2 moves takes the
  rule's texts for its new level there.
- **3c on 4b.** A 3c without a positive fact has `rung_base` 4b and the single
  rung `3c: single named compound`; its evidence opens `3c (split pinned by
  exclusion, no positive fact + one compound for the formula in the universe,
  named by a lifting source)` and its would-lift says a positive fact puts the
  3c on 4a (the level does not change). A 3c with a positive fact has
  `rung_base` 4a and the rungs `4a: <kinds> | 3c: single named compound`.
  Up to scale 0.12.1 every 3c needed a positive fact
  and a pinned pair with a named entry and no fact read 4b
  with the tag `listed candidate (not 3c: no positive fact -- level 3 builds on
  4a): ...`. Scale 0.13.0 replaces that rule on an Orbitrap; a TOF keeps the
  fact through `tof_3c_base`.
- **The 4b and 4a texts.** On every pinned 4b / 4a / 3c row the step drops the
  pre-universe `listed candidate (not 3c: ...)` and `named list (not used: ...)`
  tags from the `tags` column, their kinds from `tag_kinds` and the same tags
  from the ones the evidence's ` · tags: ` segment quotes; a row that reaches
  3c also drops an uncited name's `name without a citable, versioned list (a
  tag, not 3c): ...` tag (kind `named, not citable`, §7.1) from all three. It
  writes the would-lift's 3c segment by the rule (§2.4): a 4b or 4a names the
  universe's verdict (`3c needs exactly one compound for the formula, named by
  a lifting source: 3 compounds for this formula (candidates: ...)`), never a
  context-list entry. A TOF row that the rule would lift but `tof_3c_base = 4a`
  holds reads 4b with the tag `3c on TOF needs a positive fact
  (tof_3c_base=4a)` (kind `TOF 3c needs a fact`), once. A row whose level the
  step changes, and every 3c, ends its evidence with ` · universe:
  <rule_3c_why>` and, with a universe installed, gets the tag `universe:
  <verdict>` (kind `universe name`); a row whose level it leaves alone keeps
  every other column the decision wrote. The `named list (not used: split
  open | ion not established)` tag stays on rows that are not pinned (4c, 5a,
  5b), where it is true.
- **A re-name** (`peaky relevel --names-only`: the step run again on rows a
  naming already wrote) replaces the texts the earlier naming wrote the same
  way, on a row whose level stays: the would-lift's 3c segment reads this
  universe's verdict, a ` · universe: ` segment the earlier naming wrote reads
  the new `rule_3c_why`, its `universe:` tag the new verdict (the tag goes
  with no universe installed, and on a labelled neutral), and the TOF tag
  stands once while the hold holds and goes when it no longer does.
- **A citable, versioned list** made the pre-universe 3c (§7.1). It
  still names the neutral in `context`, `named_list` and `named_citation`, and
  `rule = legacy` keeps its 3c (§7.0); under the universe rule it lifts nothing
  by itself.
- **One fact, one rung.** The rungs above the ion are 4a (a positive
  fact), 3c (the single named compound; `citable list` on a pre-universe
  ledger) and 2c (the structure by enumeration); no fact lifts two of them
  (`decide.used_once`; `records` and `naming.apply` refuse a row whose rungs
  form no chain of its level, `decide.chain_ok`). Each row names the fact of
  each rung in `rung_facts`, e.g. `4a: own isotope line | 3c: single named
  compound`. The ion's own step (competitors excluded by
  mass, isotope lines or a series) is no rung of this rule. In MS1 the facts
  are disjoint by construction; the rule guards the MS2 rungs (§7.4): the MS2
  reagent release is a 4a kind, the MS2 neutral loss the 3b kind, never both.
- **No 3a.** No source emits 3a; `decide.records` refuses any level
  outside `scale.LEVELS` and the buckets.

### 7.0 The name universe (scale 0.13.0)

`peaky/assignment/levels/universe.py` reads it; `peaky/lists/universe/`
builds it; `peaky/data/universe/README.md` is the operator's page.

- **What it is.** A local bundle of list memberships joined to structure keys
  and names, built from the sources `peaky/data/universe/sources.toml` declares
  (`peaky universe build --overlay FILE --out DIR --version V`, then `peaky
  universe verify DIR` and `peaky universe install DIR`, into
  `$PEAKY_UNIVERSE_DIR/<version>/`, else
  `$XDG_DATA_HOME/peaky/universe/<version>/`). The repository ships the roles
  file only, never list content. Roles in which a source's `redistribute` is
  not `omit` while its `licence` or `licence_evidence` is empty are refused
  (`schema.check_redistribution`) wherever they reach a universe: by a build
  and an install before they write anything, by `peaky universe verify`, by a
  bundle given as `--universe PATH` (its recorded roles, as an install checks
  them), by `--universe-roles` at `assign`, `batch`, `pool` and `relevel`
  before the run starts, and by every load of a universe (a batch worker's
  inherited roles too). A build writes a `.gitignore` of `*` into its bundle
  dir when the dir has none; an existing one is kept as it is, and when it
  does not ignore the list-derived files (`members.csv.gz`, `compounds.csv.gz`,
  `coverage.csv.gz`) the build warns on stderr and names them. A run never
  fetches a universe.
  `peaky universe show FORMULA` prints the verdict for one formula, `peaky
  universe roles` the merged roles and their sha256, `peaky universe diff OLD
  NEW` the formulas whose count, lift or name differ between two builds.
- **Which universe a run reads.** `--universe V|PATH|none` (`peaky assign`,
  `batch`, `pool`, `relevel`), else the newest installed build; a relevel reads
  the run's recorded version, when it recorded one, and refuses when that
  version is not installed (give `--universe`). The CLI hands the flags to
  its batch workers through `$PEAKY_UNIVERSE`, `$PEAKY_UNIVERSE_ROLES` and
  `$PEAKY_LEVEL_OPTIONS`; an absent flag clears its variable. Level options
  are checked as a whole before any work on every route: the CLI, a library
  call (`universe.configure`) and `$PEAKY_LEVEL_OPTIONS` (read at import; a
  batch run and each of its workers stop at their start) refuse an item that
  is not k=v, an option given twice with different values, an unknown key, a
  retired option and a value outside the one table of allowed values
  (`naming.LEVEL_OPTION_VALUES`, every option; a word is read without
  surrounding blanks and in lower case, and recorded so; a row may be a range
  of numbers instead, `naming.OptionRange`: `cluster_partner_min_r` an ASCII
  number in (0, 1], recorded as its shortest form, `cluster_partner_min_points`
  an integer from 3 to 1000000), with ONE message
  naming every problem (`naming.option_problems`, `universe.check_options`,
  `universe.text_problems`). A relevel (full or `--names-only`) checks the
  run's recorded `level_options` and its override together, before any roles
  or universe read or any write (`calfile._recorded_level_options`): a
  recorded key the levels do not know, a recorded value not as the record
  writes it (unless the override replaces that option) and every override
  problem are refused in one message (`CalibrationError`, printed as
  `[relevel] ...`); the recorded retired options are handled as under
  `cluster_split` below.
  The run records `batch_summary.json
  ["universe"]` (version, the lock's sha256, provisional, complete, the absent
  and unknown sources, `gap_policy`, path, the partial coverage, the roles TOML
  and its sha256, how it was resolved) and `["level_options"]`; `universe` is
  `null` with none.
- **Roles are applied at load, never frozen at build time.** `--universe-roles
  FILE` merges `[source.<id>]` / `[rule]` keys over `sources.toml` (recorded in
  the run; no rebuild); a file with `[meta] merge = false` is a complete roles
  set, used as written and not merged over `sources.toml` (`[rule]` keys it
  leaves out take `schema.RULE_DEFAULTS`). A source's `role` is `lift` (may
  supply the single name, and counts), `count` (counts against a single name,
  never lifts), `record` (membership only; counts only through `r2_extra`),
  `none` (an assign-only declaration of an imported list) or `names` (supplies
  names and structure keys, no members: the DSSTox source); `status =
  "reserved"` is never counted and never required. NORMAN SusDat (`susdat`)
  counts as a name source: `active`, role `count`,
  no `r2_extra`, `assign = never`, `redistribute = omit`. A second compound it
  holds keeps a formula from lifting, a compound only it holds is counted but
  never lifts, and a build must hold its input for the committed roles to be
  complete (the universe README).
- **Evaluable.** The rule is evaluated for a formula only when the universe is
  complete for the roles in force -- every required source (active, and role
  `lift` or `count`, or `r2_extra`) is in the build and no member belongs to a
  source the roles do not know -- and no partial-coverage counting source left
  the formula unqueried (`rule.gap_policy = "not_evaluated"`, the default).
  Otherwise `rule_3c_why` reads `not evaluated: <why>` and the row keeps 4a /
  4b. A labelled neutral (a `^` in the formula) is never evaluated. Every
  lookup goes through the formula's Hill order (`universe.formula_key`), so a
  ledger's `H2SO4` finds the members of `H2O4S`.
- **Counting.** A compound is one structure key (`cid`) across all lists. It
  is counted from the members of the counting sources (active, role `lift` or
  `count`) whose entry scope is in `rule.counted_scopes` (compound, generic,
  expert, formula_level); a `formula_only` entry never counts. **R2:** a source
  with `r2_extra` that holds the formula counts one further, unnamed compound
  (one in all, however many such sources hold it), unless every such source
  holds the one counted compound itself (`universe_r2`; `universe.py` `hit`).
- **Lifting.** Exactly one compound is counted, AND a member of a `lift`
  source at a lift scope (`rule.lift_scopes`: compound; expert only with
  `rule.expert_lifts`) carries a showable name: its DSSTox preferred name, else
  peaky's registry label, else the source's own text only under
  `rule.show_source_names` or the source's `redistribute = "names"`. A DSSTox
  name outranks a registry label, then the source order decides. A single
  compound that only counting sources name, or whose lifting members carry no
  showable name, does not lift, and `rule_3c_why` says which.
- **No universe installed.** With no build installed (or `--universe none`)
  nothing reaches 3c by name (the level option `rule = legacy` alone keeps the
  pre-universe 3c). Every pinned 4b / 4a / 3c row reads the 4a / 4b
  its positive fact gives -- a pre-universe 3c through an active list or the
  pass-0 registry included -- with `rule_3c_why = not evaluated: no universe
  installed` and the
  would-lift `3c needs a universe build (none installed: peaky universe build /
  install)`; `universe_candidates` holds the run's own named list hits,
  `universe_version` is empty, `batch_summary.json["universe"]` is `null` and a
  relevel writes no `tables/list_membership.csv`. The ions, the splits and
  the facts are the same with or without a universe, and so are 2c, 4c, 5a
  and 5b. On a source with MS2 facts (§7.4) an MS2-made 4a still reads 2c by
  enumeration or 3b by a class loss; it reads no 3c.
- **Level options** (`--level-options k=v,...`; recorded; a relevel reapplies
  the recorded ones with the flag's over them, each override recorded):
  `tof_3c_base` `4a` (default: a TOF 3c needs a positive fact) | `4b` (as on an
  Orbitrap); `inpass_listed` `active` (default: the internal pass's `listed`
  anchor, §5.4 and §10.3, counts only a named hit of an active list whose
  universe source has role `lift`, or a registry hit while the registry is an
  active lift source) | `all` (every active-list hit, the pre-universe reading);
  `row_open` `on` | `off` and `hc0_g6` `require` | `ignore` (the per-row element
  opening from the run's own HC0 table, `levels/hc0.py`: Orbitrap only, and
  nothing opens without a table keyed to the run); the HC0 options of an
  `hc0-level/3` table ([HALOGEN_CLUSTERS.md](HALOGEN_CLUSTERS.md) §3, §5),
  each at its default in this release: `hc0_routes` `off` (default) | `on`
  (the routes SP2 / V4 / weak; off reads a `/3` table by the `/2` logic),
  `hc0_rownull` `a_class` (default, `levels.hc0.ROW_NULL_READING_DEFAULT`) |
  `r_class` | `r_tw` (the weak route's reading; read only with
  `hc0_routes = on`), `hc0_vk` `off` (default) | `on` (the (H+X)/C upper
  bound of an opened row's own (Br, Cl) set is not applied in its opened
  space), `hc0_step1` `off` (default) | `on` (rule 2: step 1
  excludes the competitors of an opened row whose ion carries another (Br, Cl)
  than its line pins, §5.2); `own_line_open` `on` (default) | `off` (on a
  urea (uronium) or an EasyIC run, Orbitrap only: chlorine, which those
  contexts budget at zero, opens for ONE row on the ion's own in-band 37Cl
  line, up to the 37Cl-gated organochlorine family's ceiling, where the run's
  HC0 table is absent or refused as a whole; one count rule: every count line
  of the row (2x37Cl for Cl >= 2, 3x37Cl for Cl3) that was testable and is not
  in band keeps the row closed, whatever the count, and an untestable one is
  noted (`Cl count not verified`, `Cl3 count verified to Cl2 only`); a pair
  committed on a peak 0.3 Da or more from its mono ion (its +2 line) stays
  closed, its own lines being labelled off that peak (the anchor-shift guard,
  `levels.split.anchor_shift_closed`, shared by every own-line route);
  `element_opened` reads `Cl<k> via own line`, a considered row that stays
  closed says why in `split_how`. Chlorine
  only (bromine by `br_own_line_open`): no 34S; nitrate (15N nitrate
  included), bromide, iodide
  and NH4 runs never open this way. A composed reagent profile is in scope
  when one of its components is the urea or EasyIC profile running on its own
  context (the scope follows the run's context): urea + NH4 (14N or 15N) on
  uronium and EasyIC + NH4 on easyic are, EasyIC + urea on the mixed context is
  not; the scope reads the profile's name, so a profile registered under
  another name is out even with the urea adducts; `row_open = off` turns it
  off too); `br_own_line_open` `on` (default) | `off` (inside
  `own_line_open`, on exactly its runs: bromine, budgeted at zero there, opens
  for ONE row, Br <= 2, by the level-only organobromine family of uronium and
  easyic (never a pass-3 family: the grid stays closed); an ion carrying Br
  is judged on its merged 81Br / 37Cl lines at M+2 / M+4 / M+6 against their
  merged heights, its Br and Cl opening together: M+2 in band, M+4 / M+6 its
  count lines under the chlorine count rule (any testable and out of band:
  closed, whatever the count; the count read up to the unbroken run in band,
  the next line not testable noted: `Br count not verified`, `... count
  verified to 2 halogen atoms only`); a pair committed on a non-mono line is
  closed by the shared anchor-shift guard with its reason, as chlorine is; the
  same 81Br line that opens the row is, through the vote's matched lines, its
  4a fact (without that vote match the row is 4b), as for chlorine;
  `element_opened` reads `Br<k>[Cl<k>] via own line`, and that
  set is the option's mark: no record field names the option, an opened set
  containing Br is `br_own_line_open`'s and a Cl-only set `own_line_open`'s
  (`levels.split.own_line_option`); the scope is the same in the engine and
  `scripts/level_ledger.py`, so a Br row on a run outside it opens nothing and
  gets no note in either; `off` gives the chlorine-only record; the option has
  no truth case yet: it acts only once a bromine-bearing reading is committed,
  which the assignment grid does not do on these profiles today);
  `series_name_hold` `on` (default) |
  `off` (a member of a CH2 homologue series of >= 4 members, the record's
  `ch2_series`, takes no 3c from one named compound); `label_alone_4b` `off`
  (default) | `on` (a
  pinned reading whose only 4a fact is the 15N label -- the ion carries the
  labelled reagent's ^N on the labelled channel -- reads 4b: the label still pins
  the split, it is no positive fact, and the row reaches 3c by name only as
  any 4b does, §7 (2c and decide's own 3c build on 4a, so a label-alone row
  reads 4b there too); the row's evidence reads `positive fact: none
  (15N label alone: the label pins the split; no other positive fact)` and its
  tags `15N label alone: no 4a fact (...)` (tag kind `15N label alone`) -- no
  level in either text, since such a row can still be named to 3c on its 4b
  base; its would-lift on an Orbitrap (`decide.ORBI_4A_LIFT_LABEL_ALONE`)
  offers the 4a facts without the label, which counts only beside another
  fact; a reading with any other 4a fact -- an own in-band isotope line of the
  neutral's elements, a route, the same-air partner -- is unchanged, as is every
  reading whose label does not pin (an unlabelled channel, a vetoed label, a
  14N twin that argues): the rule reads the ion's label pin, not the adduct's
  text. One level definition per run: the internal pass's 4a and the TOF
  `listed` anchor read the facts the level reads, so a label-alone pair is no
  in-pass 4a and no TOF `listed` anchor (the label still pins its split
  everywhere); route, ladder and Orbitrap `listed` anchors read no positive
  fact and are unchanged, so such a pair still makes partner tokens for other
  sources through them. An O isotope line of a labelled adduct whose
  reagent brings O to the ion (`[M+^NO3]-` brings three) is no other 4a fact
  under the option: label + such a line reads as the label alone, the
  evidence naming the line as not counted (`positive fact: none (15N label
  alone: ...; the O line(s) 18O not counted: ...)`, tag kind `reagent O line
  not counted`; its would-lift offers an own in-band isotope line "other
  than an O line the labelled reagent brings to the ion"). The MS2 step
  honours the option alike: an MS2 reagent
  release is another 4a fact (the decision reads it first, so a label +
  release reading is unchanged in every column), and MS2 precedence over a
  5a whose only 4a fact is the label does not count it (4b, the label-alone
  tag, a would-lift without the label). The option moves levels, so `relevel --names-only`
  refuses a value other than the run's (relevel without `--names-only` to
  change it); a bad value is refused, as for every option); `cluster_split` is
  retired (`naming.RETIRED_OPTIONS`: no rule read or checked it, so no value
  ever changed a level; a new run and a relevel no longer record it; the CLI,
  `$PEAKY_LEVEL_OPTIONS`, a library call and a relevel override refuse it; a
  relevel of a run that recorded it drops it WHATEVER the recorded value and
  records the drop in `relevel.level_options_retired` (recorded, how; the
  relevel record, `batch_summary.json` and the manifest) with a log line; a
  stored review's `seen.level_options` is compared without it, so a review
  stays live across the change); `rule`
  `universe` (default) | `legacy` (the decision's pre-universe levels stand --
  3c by a citable named entry on a 4a, §7.1 -- the universe columns are written
  empty and `rule_3c_why` reads `pre-universe rule (reproduction)`).
- **The urea-cluster partner rule** (`levels/clusterpartner.py`; level
  option `cluster_partner` `off` (default) | `on`, with
  `cluster_partner_min_r` (default `0.9`, an ASCII number in (0, 1]) and
  `cluster_partner_min_points` (default `30`, an integer from 3 to 1000000;
  30 is the minimum the batch's own neutral-pair co-variation uses) and
  `cluster_partner_r` (`cm` (default) | `raw`: which correlation (b) reads);
  all four are rows of the one option table `naming.LEVEL_OPTION_VALUES` (the
  two numbers as ranges, `naming.OptionRange`), so a bad value is refused with
  every other problem in one message, and the four are recorded with the
  other level options). Not `cluster_split`, a retired key no rule reads. On the plain urea profile of an Orbitrap-class run only, a
  committed urea cluster M [M+(CH4N2O)H]+ whose split is open ONLY between the
  cluster of M and the covalent reading Y = M+CH4N2O [M+H]+ (the X+urea isobar,
  admitted over the context window or plausible on its own; split text `2
  decompositions: ...`) is settled as the cluster -- its split PINNED -- when
  all hold: (a) the [M+H]+ row of M is a committed pair whose level WITHOUT
  this pair -- as the scale gives it with the rule off and with the route fact
  of this pair taken off the [M+H]+ row (one reduced rule-off decision on the
  same prepared source first) -- is 4b or better with its split pinned, and
  does not rest on this pair otherwise (no fact or split text naming this
  pair's ion M [M+(CH4N2O)H]+ or its route clause -- another neutral's
  urea-cluster ion is no rest --, no series exclusion while it or the cluster
  row is a two-routes anchor, no MS2 precedence over an in-pass 5a / 5b /
  reagent); (b) the two time series correlate: Pearson r >=
  `cluster_partner_min_r` over >= `cluster_partner_min_points` spectra both
  share in the batch time series -- with `cluster_partner_r=cm` (the default)
  the r with each spectrum's common trend removed (`routes.covary_cm`, as the
  route facts read it), with `raw` the r of log heights (`routes.covary`; a
  pair that only shares the run's common trend reads correlated by it -- raw r
  0.97 where the common-trend-removed r is 0.07 -- so it is kept for comparison
  only); the cell names which r; presence in the same files alone never
  settles and a source without a time series never settles; (c) the cluster
  reading passes its own tests: M is a plausible decomposition (with an element
  the own-line rule opened, where it did), neither the batch isotope check
  (`iso_veto`) nor the label check (`label_veto`) vetoes it, its own lines do
  not contradict it and no own line that was testable
  (`committed_tested_lines`) is missing from band
  (`committed_matched_lines`); (d) no third plausible decomposition is left
  (an NH4 reading the amine gate keeps is one); (e) the covalent reading has no
  evidence of its own: no committed row Y [M+H]+ (the same ion committed as the
  covalent molecule) and no committed row of Y on another adduct whose series
  correlates with this ion by (b)'s r, bar and points (evidence on both sides
  leaves the split open). (e) is conservative: a covalent row counts even
  where it is itself rejected (a Candidate level, an isotope veto), so it can
  only withhold a settle.

  The settle is an OVERLAY on the converged internal pass: the split rule only
  records a candidate, the source is levelled as with the rule off, and a
  candidate is applied after the pass. Nothing upstream reads a settled
  cluster -- no route or ladder anchor, no series exclusion, no other-source
  partner token, no vote -- so every row the rule does not settle equals the
  rule-off record in every column. A candidate is applied only when the open
  split is the row's only hold in that pass; a row the pass holds otherwise
  (competitors left, rejected -- a Candidate-level `below` row among them --,
  untestable, the engine-confidence ceiling, a reagent identity, an ion-only
  reading) keeps its rule-off record and its cell reads `not settled (held by
  <the pass's reason>): ...`. A settled split is a pin, not a new fact kind:
  a settled cluster is levelled as any pinned split -- 4b; 4a with an own
  in-band line or another positive fact; 3c by the name rule; 2c by the
  one-structure rule. So a formula with one structure can read 2c: the urea
  cluster of CH2O2 (or CH4O) with its own 13C line and a correlated [M+H]+
  partner goes 4c -> 2c. An opened row is no exception: it reads as any pinned
  split, 3c by the name rule and 2c by the one-structure rule. That is the
  scale as it stands: the co-variation of the two channels is already a split
  fact, and a settled split is a pinned split; its in-pass why, where it read
  `split open`, reads the pinned split (`split pinned + positive fact` /
  `split pinned, no positive fact`, an opened row's own why) and is never an
  anchor token. The correlation that
  settled the split counts once: a route fact of the settled row through the
  same pair (cluster + [M+H]+ of M) is no positive fact of that row -- it stays
  in `tags` as `route fact not counted (the same pair settled the split): ...`
  (tag kind `route fact not counted`) and `cluster_partner` says so; a route
  fact through another partner still counts. Its `split_how` opens with
  `settled as the cluster by its [M+H]+ partner (<M> [M+H]+ at <level>, r <r>
  (<common trend removed | raw>) over <points> points): 2 decompositions: ...`
  and discloses readings only the context window removed (`[pinned only by
  the context window: ...]`, as `only decomposition` does). An r is printed at
  3 decimals, or with as many more as it takes for the printed number to stand
  on the same side of the bar as r itself (r 0.8996 against 0.9 reads `r
  0.8996 below 0.9`, never `r 0.900 below 0.9`). With the option on, the
  record gains the column `cluster_partner` (after `split_how`) on every row:
  on each urea-cluster row `settled: ...`, `not settled (<reason>): ...` or
  `not reached (the split is pinned / open before the rule: ...)`, with the
  partner ion, its level without this pair, r and which r, points and co-files
  (files in which both route ions are committed M0 rows; never a gate); on a
  urea-cluster row out of scope `out of scope (a TOF run: ...)` or `out of
  scope (profile <name>: ...)`; empty elsewhere. Out of scope: TOF runs (the
  rule's bar and readings are set on Orbitrap-class urea data; a TOF run's
  route facts calibrate their own bar), composite profiles (urea with a second
  reagent, e.g. urea + ammonium: their isobars and partner adducts differ),
  [M+NH4]+ (the amine gate decides it; NH4 tracking is a tag only) and every
  other reagent's cluster (nitrate, bromide, ...) even where the X+reagent
  isobar reaches it (a run without urea-cluster rows has empty cells). A full
  relevel applies the option; `relevel --names-only` keeps the run's splits:
  it refuses `cluster_partner=on` and any partner option given that differs
  from what the run recorded (the rule turned off on a run recorded with it
  on, another r or threshold). Off, the scale is the one before the rule, byte
  for byte. `scripts/level_ledger.py` restates the rule (its own rule-off
  decision, the same overlay) and must agree.

  Scope and limits of the rule. On positive Orbitrap runs the route fact of
  the pair is written on BOTH rows (`positive_route_facts`): the partner is
  judged without it (its level in the reduced rule-off decision), and on the
  settled cluster row it is the once-only guard's case above (4b without an
  own in-band line, 4a with one). A route fact pins no split, so a partner
  whose pinned level stands only on this pair's route fact cannot occur; a pin
  through a series exclusion anchored on the pair is refused. A settled row
  whose cluster reading had no testable own line says `no own line of the
  cluster was testable` in `cluster_partner` (condition (c) then holds with
  nothing to test); a settled 4b row whose pair route fact was not counted
  says in `would_lift` that this route fact cannot lift it. A settled row
  whose other-source route the pass refused (its split was open there) keeps
  that tag with `(in the internal pass; the split was settled by its [M+H]+
  partner after it)`.

  The rests test in (a) reads a text as naming this pair's ion (M
  [M+(CH4N2O)H]+) or its route clause only on a token boundary -- at the start
  or after a blank, `;`, `:`, `,`, `(`, `=` or `/` -- so a formula that merely
  ends in M (CH2O2 for H2O2) is not this pair. Two of its rests are
  conservative by design: the series-exclusion rest refuses whenever the
  partner or the cluster is a two-routes anchor, whichever anchor the
  exclusion came from, and the ion rest also refuses a same-air or cross fact
  naming the same M's urea cluster on another source. Both err towards not
  settling. With `cluster_partner_r=cm` the common trend must be taken over at
  least `CM_MIN_IONS` = 10 ions of the source's time series: below that the
  trend is mostly the pair itself (with the two route ions alone it is their
  mean and r is -1 for any pair), so r reads `n/a (too few ions for the common
  trend: <k>, fewer than 10)` and the row does not settle. A row the rule did
  not settle whose split the MS2 reagent release pins afterwards (§ the MS2
  facts) gets `[pinned later by the MS2 release]` in `cluster_partner`; the
  script levels without MS2 facts, so this suffix is the engine's alone.
- **Relevel.** `peaky relevel <run> --out DIR` with `--universe`,
  `--universe-roles`, `--level-options` and `--hc0-table` re-levels a finished
  run. `--names-only` re-names it from its `tables/evidence_levels.csv` alone
  (no pass B, no per-file ledger, no time series: memory-light): only the
  3c-by-name step and the universe columns move, and the merged ledger is
  re-stamped; its table has the full re-level's header. Either writes
  `tables/list_membership.csv` (§2.1.2) when a
  universe is in force. A relevel reads the run's recorded roles (the universe
  record's `roles_toml`, else `list_roles.universe_roles`; a damaged record, or
  a sha256 without its content, is refused unless `--universe-roles` is given),
  copies `run_identity.json` and writes into a new dir, never the run dir. A
  run recorded before a level option existed carries no value for it: the
  relevel takes the option's default and lists every such option with the
  default it took in `level_options_defaulted` (batch_summary `relevel`, the
  manifest's `relevel` block) and in its log line (`[relevel] level option(s)
  the run did not record, read at the default: ...`).

### 7.1 Citable, versioned lists

`peaky/assignment/levels/citations.py`. Every context-list hit carries a
`citation`; `lists.citable_hits` (named entries with a citation) made the
pre-universe 3c, which the decision still computes and `rule = legacy` keeps
(§7.0). Under the universe rule a citable entry names the neutral in
`context`, `named_list` and `named_citation` and lifts nothing by itself; 3c
by name comes from the universe, whose `registry` source carries the pass-0
registry's compound entries.

- **A reference-list snapshot** is citable at its version with a source
  citation: the lock's `source_doi`, else the first DOI its own `references`
  give, else an ISBN (`reflist_citation`). `catalog.lock` records them
  (`peaky/lists/lock.py` 0.2.0: a v1 snapshot's DOI from its references,
  `source_isbn` when there is no DOI): contaminants_keller2008
  10.1016/j.aca.2008.04.043, isoprene_ox_wennberg2018 10.1021/acs.chemrev.7b00439,
  monoterpene_hom_kang2024 ISBN 978-3-95806-596-3 (no DOI), norman_sle_s22_epacons
  10.5281/zenodo.2648759. Every bundled snapshot is citable.
- **A pass-0 registry entry** (versioned by `REGISTRY_VERSION`) of a
  compound-scope family always names its compound (the registry keeps 3c,
  as before the build, with citations added; since
  scale 0.13.0 the registry reaches 3c as the universe's `registry` lifting
  source, §7.0). Its
  citation (`registry_cite`, in order): a hand entry in `REGISTRY_CITATIONS`
  ({(family, formula): text, or {"status": "cited" | "pending", "citation":
  text}}: tests and overrides); a filled row of the data file
  `peaky/data/registry_citations.csv` (`name, formula, status, citation,
  doi_or_url, note`; matched by formula and an agreeing name; citations are
  supplied by the maintainer from a checked source, never written from memory, and are added there without a
  code edit; a row with status `expert` makes the entry an expert-only name,
  below); a
  citable snapshot that names the same compound: the same formula under a name
  that agrees (`names_agree`: a name or abbreviation equal, letters only, or
  one name containing the other at >= 5 letters) -- the citation then names
  the snapshot, its version and DOI and the name it gives (e.g. malathion:
  `S22 ... names C10H19O6PS2 as 'Malathion'`; the snapshot need not be active
  in the run); else the citation is **pending**: the hit's `citation` reads
  `<REGISTRY_VERSION>; citation pending` and its `citation_status` `pending`.
  A pending entry still names the neutral at 3c; the row says so with the tag
  `citation pending (registry entry; the citation is to be supplied): <id> =
  <name>` (kind `citation pending`) when every citable name of the pair is
  pending. `citations.registry_citations(polarity, context)` lists every entry
  with its status, `pending_registry` the pending ones (2026-11-16: 57 of 75
  compound entries that can name a neutral, radicals excluded; e.g. H2SO4,
  HIO3, the nitroaromatics, malaoxon, the benzothiazoles; the list with where
  each entry lives in the code is kept beside the build notes). 2026-11-17: the
  data file is filled from a checked proposal the maintainer accepted -- 51 entries
  cited (peer-reviewed papers whose DOI was looked up, or a PubChem record whose
  formula was checked, with its access date) -- and none is pending. Eight entries
  whose name fixes no single compound (two malathion homologues, a malathion
  transformation product, an unnamed C16 organothiophosphate, and the
  isomer-unspecified methylthiazole, methylthiophene, '-type' dithiocarbamate
  ester and dinitrocresol) are rows with status `expert`: expert-only names, a
  tag, never 3c.
- **An expert-only name** -- one no registry entry and no citable snapshot
  carries (a named entry of a snapshot with no version or no source citation;
  e.g. naled, atrazine, PCP as an expert names them) -- is a tag, `name without
  a citable, versioned list (a tag, not 3c): <id> = <name>` (kind `named, not
  citable`). The decision keeps the pair at its 4a / 4b with the would-lift
  `3c needs a citable, versioned list naming the neutral (the name here has no
  citation: a tag)` (`decide.LIFT_3C_CITABLE`); `rule = legacy` keeps that
  text. Under the universe rule the name lifts nothing by itself: on a pinned
  row `naming.apply` replaces that segment with the rule's own
  (`naming.would_lift_3c`, §2.4), and a row the universe lifts to 3c drops the
  tag, its kind and its quote in the evidence (§7); a row the rule leaves at
  4a / 4b keeps the tag. The record column `named_citation` lists the
  citations of a pair's citable named entries (a pending one included).

### 7.2 Level 2c — the formula permits one structure

**2c** = 4a (split pinned AND a positive fact) AND the neutral formula permits a
single structure **by enumeration** (`peaky/assignment/levels/structures.py`).
Never by judgement: a formula with two or more structures stays at its level.
The enumeration is the 2c fact; the 4a fact stays the 4a fact (§7, one fact one
rung). 2c ranks above 3c; claim `identified`; would-lift `level 1 needs an
authentic standard on the same instrument and reagent ion, plus an orthogonal
method (not automatic)` (`scale.LIFT_LEVEL_1`). The record column
`formula_structures` (2c / 3c / 4a rows) gives the count text.

The rules (`ENUM_RULES`, a closed list; every structure that passes counts):
closed-shell neutral, standard valences (C 4, N 3/5, O 2, S 2/4/6, P 3/5, Si 4,
B 3, Cl/Br/I 1/3/5/7; H and F end atoms), connected, bond orders 1-3; a
hypervalent halogen bonds only O and F; no O-O bond unless the formula permits
no structure without one; counted up to isomorphism (stereoisomers and
conformers are one structure). More than 6 non-terminal atoms, an element
outside the list or more than 50 structures: not enumerated, never 2c. N, P and
S take their higher valences with any neighbours: over-counting can only
withhold 2c.

Single: H2SO4, HIO3, HIO2, HOI, HNO3, formic acid, NH3, H2O2 (a peroxide: none
without O-O). Not single: TFA (C2HF3O2, 15 structures: CF3COOH, trifluoromethyl
formate, difluoromethyl fluoroformate, ...; TFA was checked
before being called 2c: it is not 2c), MSA (CH4O3S, 41), HONO (2: HONO and the
nitro form), INO3 (3), acetic acid (C2H4O2, 7). The no-O-O rule is what makes
the listed examples single (HOOS(O)OH is a valence-correct isomer of H2SO4).

### 7.3 The rescue rule and the named entries

**The list that rescued the reading cannot certify it**: a pair that is
a tentative lead with setter `reflist_dim` in any file — a reference list
rescued the dim reading — does not reach 3c by name, even when the universe
names one compound for its formula. It takes the level its positive fact
gives (4a / 4b) with `rule_3c_why = 3c withheld (the list that rescued
the reading may not certify it)` and the would-lift `3c withheld: a list
rescued this reading -- what moves it: MS2 / standards, or a run in
which no list rescues the lead (--list-roles off, the CLI default)`
(`decide.LIFT_3C_WITHHELD`). The guard does not ask which list names the
neutral: once a list rescued the lead, no universe lift reaches 3c, so no
other named list moves the row. Where the decision matched a citable named
entry the row also carries the tag `3c withheld: the named entry is on the
list that rescued this reading (lead: reflist_dim) ...`. The tag kind `3c
withheld (list rescued the lead)` reaches further: `decide` writes it into
`tag_kinds` on every row below 3c whose lead a list rescued (`lead_reflist`),
split open, 5a and 5b included, whatever the hits -- a cited hit, an uncited
list or none -- and adds no tag text for it. The decision hands the guard its leads directly; a
re-name (`relevel --names-only`) and `levels.ms2` read it off the row as
`naming._withheld` does -- that tag kind, or a `lead: ... reflist_dim` tag --
so neither an MS2-made 4a nor an MS2 precedence lifts such a row to 3c
(§7.4). Whenever the guard holds on a pinned 4b / 4a / 3c row, `naming`
also writes that tag kind (on a first naming and on a re-name, `naming` 1.0.4;
a re-name of an older ledger that carries the `lead:` tag without the kind
adds it). So a lead that leaves no `lead: ... reflist_dim` tag (its
`lead_fact` false: `decide` writes the `lead:` tag only on a lead fact) and no
cited hit is still read as withheld, pinned or not: a re-name with the same
universe, an MS2 precedence over a 5a and an MS2 reagent release that takes a
4c to 4a all keep it below 3c. The named entry is still printed in `named_list` and `context`.
Only a run whose lists rescued readings carries
such a lead: `--list-roles on` (or `rescue=1`), a library call that sets no
list roles (it reads `on`), or a run made before the switch; under the CLI
default `off` the rescue does not run ([LISTS.md](LISTS.md)).

A run's context lists are its active reference lists and the pass-0 registry
of its polarity and context.

- **Named** (printed in `named_list`; made the pre-universe 3c, and makes the
  internal pass's `listed` anchor when its list's universe source has role
  `lift`, §7.0): a reference-list entry with a `name` (on a list
  that has names at all, its `origin` where the name is empty, e.g.
  "Trifluoroacetic acid, TFA (anion)"); a pass-0 registry entry of a
  compound-scope family (e.g. nitroaromatic: nitrophenol; organophosphate:
  TEP; cyclosiloxane: D3).
- **Class** (a tag only): a formula-only list (no names), and a class-scope
  registry family (a formula loop, e.g. perfluoroacid, chlorinated paraffin).

**The mode / ion-form flag — printed, never blocking.** A named entry whose
recorded source mode or ion form contradicts or differs from the pair is
flagged (`named_mode_flag`); a mode contradiction is a flag, and 3c stands:

- `MODE CONTRADICTS: entry recorded in ESI±, this run is ESI∓` when the entry's
  `modes` lack the run's ESI polarity;
- `MODE CONTRADICTS: list is <polarity> (...)` only when the entry has no
  `modes` and the list's polarity differs;
- `ion form: the entry is an anion` on a positive run, `... a cation` on a
  negative run;
- `ion form differs: entry = the anion [M-H]-, this pair = <adduct>` when an
  anion entry is read on any other adduct on a negative run (it fires on
  TFA·NO3-, which is correct chemistry);
- pass-0 registry hits are never flagged (the registry is read per polarity).

A 3c with a mode contradiction carries the tag `FLAG, named entry's source
mode contradicts this run: <name> (...) -- flag only, does not block 3c` and
the tag kind `3c name: mode contradicts`; when EVERY named entry is so
flagged, the level text carries the FLAG suffix of §2.3.

### 7.4 MS2 on the scale

A source levels with MS2 only where it carries **MS2 facts**: the
`ms2_level_facts.csv` of one or more `peaky ms2 analyze` folders
(`peaky/ms2/levelfacts.py`, written when the analyze run reads adducts),
passed as `RunInputs.ms2_facts` or `source_from_run_dir(path, ms2_facts=...)`
(`levels.ms2.read_facts`). There is no CLI switch yet. Without them every
level is MS1's, as before. `levels.ms2.apply` runs after the decision and the
record (the 3c-by-name step included), on the pair rows whose ION (element
counts of neutral + adduct) and ADDUCT an MS2 window TARGET ion matches; every
other row is left exactly as it was.

The facts, per target ion (`peaky.ms2.levelfacts`):

- **the ion** — the SUPPORTED rival of its window's arbitration (`peaky ms2
  analyze --rival` / an ions CSV `group`), the rivals it beat named
  (`beaten_rivals`). Nothing else in the MS2 module tests an ion against an
  alternative formula: no arbitration, no MS2 ion.
- **the split** — the reagent's **release**: the reagent ion, the reagent
  neutral's loss and that loss with small losses hold >= 50 %
  (`channels.DOMINANT`) of the ion's own attributed products, on an ion that
  fragments (`frag` >= `channels.FRAG_MIN`), whose form adds a reagent group,
  and whose binding class reads **adduct** (`channels.classify`: it falls to half
  by 1.1 eV E_cm). A covalent ion that releases its reagent's neutral only past
  that energy (a protonated primary amide losing NH3, the ammonium adduct's
  formula twin) gives no release.
- **a class loss** — a product at precursor - L attributed to the target
  alone (`ms2_fragments.call` = the ion), only for a (loss, ion form) pair in
  `levelfacts.LOSS_PAIRS` = {-CO2 from `[M-H]-`, -H2O2 from `[M+NH4]+`}: the
  pairs a 2026 chamber campaign's MS2 mass-shift decoy test passed (-CO2 57-992x; -H2O2 on
  the ammonium runs 50-101x). Every other pair gives nothing: no decoy test
  exists for it as a class loss (-NH3, -H2O, -C2H2O, ...) or it failed (-H2O2 on
  nitrate O-lo 1.0x, O-hi 5.3x; on UrH+ 4.6-10x). The pair must ALSO pass the
  same test on the run's own spectra (`levelfacts.loss_decoys`,
  `ms2_loss_decoys.csv`): for every spectrum and window ion of that form read as
  its precursor at rank 1, a peak at precursor - L (within max(tol_ppm * m,
  tol_mda)) against the mean over the decoy shifts ±7/11/15/19 mDa
  (`arbitrate.DECOY_SHIFTS_MDA`) at precursor - (L + d); it passes with >= 5
  real hits (`LOSS_DECOY_HITS_MIN`) and a real share >= 10x the decoys'
  (`LOSS_DECOY_RATIO_MIN`; the decoy share floored at half a decoy hit). An
  **adduct loss** (the form's reagent neutral, e.g. -NH3 off `[M+NH4]+`) never
  counts, whatever the list. The row names the loss (`-CO2 from [M-H]-`); no
  class name is written (mass specificity is not class specificity).

The steps (`levels.ms2.apply`):

1. **Precedence over 5a / 5b, never over a ceiling.** A 5a held by a 5a
   ceiling (`ceilings`), or a 5b with a ceiling beneath its rejection (tag kind
   `ceiling under 5b: <token>`), stands, and `ms2_precedence` says so: MS2
   lifts a 5a only where a competitor was all that held it. Otherwise a 5a / 5b
   pair whose ion MS2 establishes,
   having beaten every competitor its MS1 row still lists
   (`competitors_left`), becomes 4b. A competitor the arbitration did not test
   leaves the 5a / 5b standing; `ms2_precedence` names it. Over a 5a (only a
   competitor held the pair) the MS1 split and positive facts stand: pinned
   with a fact it is 4a. Over a 5b (an MS1 check rejected the reading) only MS2
   facts count from there; the 5b reason fields (and any ceiling a legacy row
   carries) are cleared and their tokens kept in `ms2_precedence`.
2. **The split.** The release pins the split and is a 4a fact (rung kind
   `MS2 reagent release`; the scale lists MS2 release of the reagent ion
   among the 4a facts, beside the 15N label): a 4b becomes 4a; a 4a, 3c or 2c
   gains the fact in `rung_facts`. Never on an ion-only channel.
3. **An MS2-made 4a takes the rungs above it:** 2c when the formula permits
   one structure (§7.2), else 3c when the universe names one compound for the
   formula (`universe_lift` and `universe_evaluable`) and the list-rescue guard does not
   withhold it, read as `levels.naming` reads it (`naming._withheld`: the
   withheld tag kind, or a `lead: ... reflist_dim` tag; §7.3). A 5a that MS2
   precedence lifts onto a pinned split with no positive fact reads 3c (on 4b)
   under the same condition, except on a TOF under `tof_3c_base = 4a`.
4. **The loss.** A 4a with a loss the facts carry becomes **3b** (rung
   kind `MS2 neutral loss`; never a 4a fact). Below 4a the loss waits:
   `would_lift` adds `the MS2 neutral loss waits for 4a (level 3 builds on
   4a)`. At 3c or 2c it is recorded and lifts nothing (level 3 letters are
   kinds, not ranks; 2c ranks above).

3b: claim `neutral` (placeholder ruling: a class names no compound);
evidence `3b (4a + an MS2 neutral loss above its own mass decoys) · MS2: ... ·
MS1 4a: <the MS1 evidence>`; would-lift `level 2 needs a library spectrum match
(2a) or MS2 diagnostics that leave one structure (2b): not automatic`. Columns
added on every row of a source with MS2 facts: `ms2_facts` (the facts read),
`ms2_loss` (the loss named), `ms2_precedence`.

`levels.naming` ran on the MS1 levels, so a row MS2 moves takes the universe
rule's texts for its new level (`ms2._naming_texts`): its `rule_3c_why`
(§2.1.2; `not pinned: the split is open` on a 4c, `3b: a class from the data`,
`2c: one structure (above 3c)`); on an MS2-made 4a the would-lift opens with
the rule's 3c segment (§2.4); an MS2-made 3c gets the `universe: <verdict>`
tag (the tags the rule makes untrue on a 3c go, as `naming` drops them), the
` · universe: <rule_3c_why>` evidence segment and, on 4b, the would-lift of a
3c on 4b with the MS2 fact list first. The cleaning reaches the `tags` and `tag_kinds` only: the quoted `MS1 <level>: <the MS1 evidence>` segment of an MS2-moved row is the MS1 evidence verbatim (`ms2.apply`), so it can still carry a text the rule makes untrue on a 3c; it records what MS1 read, not what holds now. No row changes level by this.

No MS2 step writes 2a, 2b or 3a (no library module, diagnostic rule or MS2
class source exists). On that campaign's first-round runs (re-analysed offline with the
adducts their names give) -CO2 from `[M-H]-` passes at 69x and 111x;
-H2O2 from `[M+NH4]+` passes on N-lo (26x, 32 of 322 spectra) and fails on N-hi
(3 hits, 6x) and on both urea runs (0 hits). No round-1 window was arbitrated,
so no precedence fires there.

### 7.5 Reviews — lifting or lowering the reported level

`peaky review add|show|export|packet <run dir>` (`peaky/reporting/reviews.py`).
A review lifts or lowers the **reported** level of one row, with provenance and
a justification. It never edits the run: the rule's `evidence_level` stays in
every file of the run dir and is shown beside the review as `rule_level`. A
level a reviewer doubts is lowered by a review that names who lowered it and
why; the run keeps the rule's level.

- **The store.** One append-only JSON-lines file per run, addressed by the
  run's `run_key` (`peaky run-key`), outside every run dir:
  `$PEAKY_REVIEW_STORE`, else `$XDG_DATA_HOME/peaky/reviews/<run_key>.jsonl`
  (`--review-store DIR` overrides it). A relevelled copy shares the run_key and
  reads the same file. `add` refuses a store that lies inside the run dir;
  `export` writes `review_log.csv` and `reviewed_summary.json` (the store path
  and the sha256 of the review file it read) to `--out`, never inside the run
  dir.
- **A review** names one row of the run's `tables/evidence_levels.csv`
  (`line_mz`, `ion`, `neutral_formula`, `adduct`), the reviewer
  (`reviewer_kind` `agent` | `human`, `reviewer_id`), the `decision`
  (`confirm`, `lift`, `lower`, `reject_5b`, `defer`), the `reviewed_level` (any
  code of the scale, `scale.LEVEL_ORDER`) and a `justification`. `add` fills
  what the reviewer saw (`seen`: the rule level, the universe version, the
  roles sha256, the level options) from the run where the review does not give
  it, and stamps a `review_id` and a UTC time.
- **Evidence** (§1.0.1). A review may carry `evidence`. A citation is a
  mapping with a `kind` of the evidence-kinds table, that kind's `needs`
  fields (`ref` and any other) non-empty and an optional `note`. The
  `reviewed_level` is a string code. A code no automatic rule assigns (1, 2a,
  2b, 3a, 3d) MUST carry a list of citations whose kinds cover at least one
  of the code's sets; otherwise `add` refuses it, naming the code, the sets
  it accepts and what was cited. For a code the rules assign the evidence is
  optional and may be free-form, as before (a list of notes, a text, a
  mapping): only its citations (mapping items with a `kind`) are checked, and
  everything else is stored as given. An exact repeat of a citation is
  stored once. The table is read only for a review that needs it (a
  review-only code, or a citation); `add` then stores `evidence_kinds_sha256`
  and, when an override was used, its path as given
  (`evidence_kinds_override`), never its text. Both fields are set by `add`
  alone: a value given in a review is dropped. A broken override therefore
  fails only the commands that must read it; `export` records the table's
  sha256, or null and `evidence_kinds_error` when it cannot be read. `peaky
  review add --file F` takes the citations from the file's `evidence`, from
  `--evidence-json FILE` (a JSON list) and from repeatable `--evidence
  KIND:REF[:FIELD=VALUE...][:note=TEXT]` (a ref may hold ':'; a ref holding
  '=' goes in the JSON); `--evidence-kinds FILE` (else `$PEAKY_EVIDENCE_KINDS`)
  names the study's override on every review command. The decisions stay the
  five above: a review naming a code above the rule's level is a `lift`.
- **Which review applies.** A review whose `seen` no longer matches the row as
  it stands -- the rule level, the universe, the roles or the options moved, or
  a key is missing -- is stale and never applied. Of a row's accepted reviews
  the stale ones are set aside first, then the newest of the rest (by UTC time;
  on equal times the last appended) gives the `reported_level`: a newer stale
  review never hides an older one that still matches. When every review of the
  row is stale, the newest is shown as `stale (rule level now <level>)` and the
  reported level is the rule's. An accepted review that `supersedes` another
  withdraws it. A review whose time does not parse is never applied and
  withdraws nothing. **Admissibility.** A stored record is admissible when
  its `reviewed_level` is a string code of the scale and, for a code no rule
  assigns, the evidence-kinds table read now admits its evidence; a review of
  a code the rules assign is never re-read against the table. Only an
  accepted, admissible record whose time parses withdraws the review it
  `supersedes`: a record that can never apply never withdraws a good one. A
  record that is not admissible is never applied and shows one of two
  reasons: `stale (evidence kinds changed)` when it was stamped with another
  table's sha256 and the current sets no longer admit it (a study's override
  replaced the sets, or dropped a kind it cited); `inadmissible record:
  <reason>` when it never was admissible (written by hand: a level-1 record
  without its evidence, a bucket, a code outside the scale, no level).
- **What `show` and `export` print.** One row per reviewed row
  (`--all-rows`: every row of the run's evidence levels): `rule_level`,
  `reviewed_level`, `reported_level`, `review`, `review_why`, `stale`,
  `review_id`, then `level_source` (`review` where a review applies, else
  `rule`), `review_evidence` (the cited kinds with their refs, in a fixed
  order: `authentic_standard[ref] + single_structure_formula[ref]`),
  `reviewer_kind` and `reviewer_id`. `reviewed_summary.json` adds the
  evidence-kinds sha256 it read. With `--all-rows` the rows keep the run's
  own order. `review_evidence` shows free-form evidence as `free-form (<n>
  items)` after the citations. A run with no reviews reports exactly the
  rule's levels.
- **Packets.** `peaky review packet <run dir> --rows CSV --out DIR` writes one
  JSON per row: the row's level record with its universe and HC0 columns, the
  run key, what a review must say it saw, the answer schema
  (`peaky/data/universe/review.schema.json`) and the review route's
  requirements (`review_route`: the evidence sets of each code no rule
  assigns, the kinds with label / shows / needs, the table's sha256 and the
  override in use). A packet holds no handle that can edit anything.

## 8. Step 4 — 4a / 4b / 4c

- **4a:** split pinned AND a positive fact:
  - an own in-band isotope line of an element the NEUTRAL contains (matched in
    ≥ 50 % of ≥ 3 testable files, §5.3) — a line of an element only the
    reagent brings (the 81Br of a Br-free neutral's bromide cluster) does not
    count;
  - on an Orbitrap batch with a stamped series the matched elements come from
    the series line test (§5.3.1; the level gradient step 3), which replaces
    the vote and the 13C gate below for every full line; the 13C gate below
    still judges a one-file source and a series without the server S/N;
  - **the 13C gate (C only from a 13C line at predicted S/N >= 10 in the run's own band):** C is a matched element
    only when the 13C line is tested in >= nmin files at a predicted S/N >= 10
    (`lines.DET_SNR`, the per-file 13C clamp gate's `audit_min_snr13`) where
    it is free or absent, and in >= half of them its raw measured / predicted
    ratio lies in the **run's own band** (`lines.c13_line_test`, `c13_gate`).
    The band (`lines.c13_band`, `ctx.c13_band`, built in `prepare_context`; a
    one-file arm takes its main run's) is log(measured / predicted) over the
    run's committed, unrefuted readings (one point each: the median over its
    files at that S/N where the line is there): median ± 5 robust sd at 15-99
    points, the 0.5-99.5 % joined with median ± 4 robust sd from 100 points,
    robust sd floored at 0.02. Under 15 points (or no band measured) the run
    has no own band and the line is judged against today's fixed band instead
    -- measured within 0.5-2x the
    efficiency-corrected prediction (`lines.BAND`), still at predicted S/N >=
    10 (`lines.c13_line_judge`). The run's own band is used only where it
    exists. A composite line carrying 13C gives its other element, never C. The
    pass-B column `committed_c13_test` gives the verdict and the band used, and
    `c13_band_source` which band judged it (`own` / `fixed`; empty when the
    reading has no 13C line or on a TOF). On
    a TOF the 13C line is never fact-grade (unchanged);
  - **rule C's batch 13C reading (the level gradient step 2a):**
    on an Orbitrap-class run, a pinned pair whose rule-C row
    (`tables/iso_checks.csv`: the stamped batch spectra where the 13C line is
    predicted at S/N >= 10, >= 8 of them) reads `agree` AND whose area and
    height readings both lie within max(1, 0.10 nC) of the ion's carbon count
    (13C >= half of the +1 line) has a 13C fact (`source.batch_c13_facts`,
    pair column `batch_c13_fact`; printed `own in-band isotope line 13C (batch
    rule C, <n> spectra at predicted S/N >= 10) (C of the neutral)`, kind
    `13C`). A count nC ± 2 reads nC ± 2 carbons, so it passes the tolerance
    once max(1, 0.10 nC) reaches 2 (nC ≥ 20): there the text and the kind read
    `13C line in band (count not resolved)` unless the two readings admit nC
    alone: the carbon range (`source.batch_c13_range`, record column
    `c13_c_range`) is every count n' with both the area and the height reading
    within max(1, 0.10 n') of n' -- the test a formula of n' carbons would have
    faced (§5.3.1; the level is unchanged; `source.batch_c13_resolved`, the old
    band-only +-2 C check, decides nothing). On the measured runs 29 rule-C facts carry
    the label, none of them the fact of a level (the series test gives those
    pairs their own 13C fact). Rule C's own `agree` bar (max(1.5, 0.25 nC, 3 se)) is a veto bar
    and never a fact: on the measured runs a claimed count shifted by ±1 still
    "agreed" 99.7 % of the time (±2: 69-91 %), against 57-65 % (±2: 4-10 %,
    ±3: ~1 %) under the strict tolerance. The fact is read after pass B, so it
    excludes no competitor, and it lifts one rung. It applies only
    where the pair's own lines do not already confirm C, never on a TOF (no
    rule C) and never on a one-file source. Truth check (the surest truth set, 15
    runs): 9 pairs move, 4b -> 4a 6 and 4b -> 3c 3; A/B lines 5 fixed, 0
    broken (exact McNemar p = 0.0625). The series line test (gradient step 3,
    §5.3.1) now gives the pair's own 13C fact on an Orbitrap batch; this
    reading still applies only where that fact is missing (unchanged in step 3,
    and measured with it in place). Folding the two into one 13C source is
    open;
  - the 15N label;
  - ~~"NH4 adduct tracks its parent"~~ -- a tag only since scale 0.12.1 (§6.5:
    the NH4 tracking truth check replaced the earlier "it stays a 4a
    fact"); it no longer pins the split either;
  - **two routes co-varying above the run's calibrated bar, on every
    instrument:** the TOF rule (§1.3), now read on an
    Orbitrap too (`source.route_facts`, pair column `route_fact`; a TOF keeps
    `tof_route_fact` as its alias). Negative runs whose reagent clusters as
    [M+NO3]- or [M+Br]- (a labelled-nitrate profile does not qualify);
    never for an N / Br neutral or with a committed formate alias; it pins
    nothing. **Positive Orbitrap runs (the level gradient step 5;
    `source.positive_route_facts`; a positive TOF reads no route fact):**
    every unordered pair of the run's traced
    positive adducts with distinct route classes calibrates its own bar, both
    ways (`routes.route_calibration` with each adduct as the base: the CHO
    neutrals on it, own = the same neutral on the other adduct, decoys = its
    formula neighbours there; the lowest r on 0.50..0.95 with >= 5 own and LR
    >= 10), and the lower qualifying bar is used. The fact needs the other
    route ion traced and r >= that bar, a neutral without N (an N neutral's
    [M+H]+ is also (M - NH3).NH4+ or the urea twin), and neither route ion
    the ion of another levelled neutral. A route pair that does not calibrate
    gives nothing (on the measured runs only {[M+H]+, [M+(CH4N2O)H]+} did, bar
    0.90-0.95; no NH4 route and no EasyIC route). Truth check (prespecified
    rule): 32 pairs 4b -> 4a / 3c on the five positive Orbitrap batch runs that
    check levelled (four urea, one EasyIC; a smoke re-run of one urea run was
    counted apart); A/B lines 28 fixed, 1
    broken (exact McNemar p = 1.1e-7) -- with the caveat that this truth set itself
    counts an adduct pair as a 4a fact (independent of peaky: the reviewers'
    own partner tags);
  - on a TOF, the same neutral through the other reagent co-varying above the
    calibrated same-air bar (§1.3);
  - with MS2 facts (§7.4), the MS2 reagent release of an ion whose class reads
    adduct (it also pins the split).
- **4b** (the neutral formula by exclusion): split pinned, no positive
  fact. Its known names are candidates in `universe_candidates`; a formula with
  exactly one compound in the universe, named by a lifting source, reads 3c
  instead (on a TOF only under `tof_3c_base = 4b`; §7).
- **4c** (the ion formula only): the split open, or an ion-only channel
  (an ion-only adduct, an acid cluster, a record-made row). `ion_only_why`
  gives the kind and the detail (the split text for an open split).

The `positive_fact` column names the fact with its family before it, e.g.
`ion: own in-band isotope line(s) 13C|18O (C,O of the neutral); split: 15N
label`, and `fact_kind` its kinds by family (`ion: 13C, 18O | split: 15N
label`; a 13C line reaches 4a like a heteroatom line, and the row says
which kind did), `fact_family` the families (`ion|split`). An ion fact
confirms the ion formula and cannot tell the split; an isotope-only 4a reads
"ion confirmed by a measured line, split by exclusion", one with a split fact
"split measured" (§2.1.1; words only, the level is the same). Step 1 of the gradient read every one of these from the facts the earlier
decision already used; it moved no fact rule. The fact rules that follow
(steps 2a and 5 above) each landed after a truth check that fixed more than it
broke on the surest truth.

## 9. Tags — printed, never a level unlock

Each tag is a tag because its measured information content is at or near
chance. No tag unlocks a level; the route, ladder and partner tags can still
move one indirectly, as anchors of the step-1 series exclusion (§5.4: an
excluded competitor no longer keeps the pair at 5a). The base rates below were measured when the scale was built on a
labelled-nitrate Orbitrap run and a uronium Orbitrap run (CHO neutrals X on
the base route; the null is formula neighbours X ± Δ, Δ = ±CH2, ±O, ±H2,
±C2H4, ±CO, ±H2O, ±O2, +CH2O). The route and partner tags print the run's own
base rate, recomputed per run: `base rate <x> % vs <y> % for formula neighbours
X±delta (LR <lr>, <n> CHO neutrals)`.

| tag (tag kind) | as computed | measured base rate | what would make it a level |
|---|---|---|---|
| `two routes` (routes) | the reagent's own route pair (`[M-H]-` + nitrate cluster; `[M+H]+` + urea cluster) seen in the same file in ≥ 2 files; not rejected, not alias-vetoed, not another ion's isotope line; printed with the route co-variation r | 16.1 % vs 15.2 % (LR 1.06, 409 X) labelled nitrate; 73.8 % vs 57.5 % (LR 1.28, 367 X) uronium | a formula-specific test at LR ≥ ~10 against this null, replicated on an independent batch |
| `other-source partner` (other source) | the same neutral levelled through a route class this run lacks, in another Orbitrap-class run (§10.3); counted only when this ion's split is pinned, else `other-source route (...) not counted: this ion's own split is open` | 28.6 % vs 24.8 % (LR 1.15, 455 X); 22.9 % vs 20.6 % (LR 1.11, 345 X) | as for two routes, and the partner must tell X from the receiving run's side-channel alias |
| `ladder` (ladder) | a CH2 / CF2 chain on the same adduct with ≥ 2 route-tagged anchors, pinned split, ≥ 2 files; else `chain: ... (not anchored / split open / seen in < 2 files)` | its anchors are route tags, so it inherits LR ~1 | anchors that are themselves validated levels (3c), plus a measured ladder null |
| `class list` (class list) | a formula-only or class-scope list match | not measured: a formula-only entry restates the formula | an enrichment test of list members vs list-neighbour formulas, or MS2 / standards |
| `named list (not used: ...)` (named list, not 3c) | a named entry on a pair whose split is open or whose ion is not established (4c, 5a, 5b); dropped from a pinned 4b / 4a / 3c row, from its `tags`, `tag_kinds` and the tags its evidence quotes (§7) | — | — |
| `name without a citable, versioned list (a tag, not 3c): ...` (named, not citable) | an expert-only name (§7.1); dropped from a row that reaches 3c (§7) | — | under `rule = legacy`, a citable, versioned list; under the universe rule, the universe's verdict (§7.0) |
| `universe: <verdict>` (universe name) | with a universe installed, on a row whose level the 3c-by-name step changes, on every 3c (an MS2-made 3c included, §7.4: its tags are cleaned, its quoted `MS1 <level>:` evidence is not), and refreshed by a re-name on a row an earlier naming wrote: the single compound (`single compound in universe <version>: <name> (<sources>; name from <from>)`), the count and candidates, or `rule not evaluated: <why>` (§7) | n/a: the universe's verdict | — |
| `3c on TOF needs a positive fact (tof_3c_base=4a)` (TOF 3c needs a fact) | a TOF row the universe would lift, held at 4b by `tof_3c_base = 4a` (§7.0) | n/a: an option | a positive fact, or `tof_3c_base = 4b` |
| `15N label alone: no 4a fact (the label pins the split; no other positive fact)` (15N label alone) | a pinned row whose only 4a fact is the 15N label, held off 4a by `label_alone_4b = on` (§7.0): it reads 4b, or 3c on its 4b base where the universe names it on an Orbitrap | n/a: an option | another positive fact (an own in-band isotope line of the neutral, a route, the same-air partner), or `label_alone_4b = off` |
| `reagent O line not counted: the labelled reagent brings O to the ion (label_alone_4b = on)` (reagent O line not counted) | beside `15N label alone`: the row's only own in-band line is an O line of a labelled adduct whose reagent brings O ([M+^NO3]-), no fact under `label_alone_4b = on` (§7.0) | n/a: an option | another positive fact, or `label_alone_4b = off` |
| `side channels locked` (side channels locked (split)) | a locked channel would have opened this pinned split (§6.1) | n/a: a statement about the lock | a side-channel sweep that unlocks a channel the data show |
| (chloride would open the split (locked)) | the chloride subset of the above | chloride partner presence LR 0.86 | as for side channels |
| `pinned only by the context window` | only a context-window exclusion keeps the split pinned (§6.3) | n/a: a window, not a measurement | — |
| `X+reagent isobar admitted over the window` | the reagent-isobar window rule kept the X+R reading live (§6.3) | n/a: a rule | — |
| `FLAG, named entry's source mode contradicts this run` (3c name: mode contradicts) | §7 | n/a: a flag | — |
| `NH4 reading inadmissible` | the NH4 admissibility rule removed Y (§6.5) | n/a: a rule | — |
| `NH4 reading admissible (NH4 admissibility rule): ... under another reading` | §6.5 | n/a: a rule | — |
| `amine default` / `NH4 reading kept by the amine gate` (and the kind `NH4 reading dropped by the gate`) | the gate's decision on the admissible NH4 readings | gate tracking: 73.8 % of 191 Y track their parent vs 59.0 % for neighbours' parents (LR 1.25) | a brightness-matched tracking null at LR ≥ ~8, or a reagent-NH3 modulation test |
| `two routes alias-vetoed` (routes alias-vetoed) | positive runs: the NH4+ alias Y = X − NH3 is a committed, plausible neutral and the gate keeps its NH4 reading | — | — |
| formate alias text (route alias locked) | negative runs: `formate alias Y (X - CH2O2) would explain both route ions (side channel locked: not applied)` | — | — |
| `lead: <setter> (a tentative lead: not answered by an own isotope line)` | the pair carries `tentative_lead` in any file; printed on every level | — | a `reflist_dim` lead withholds 3c by name (§7.3) |
| `3c withheld: ...` (3c withheld (list rescued the lead)) | a pair below 3c with a citable named entry whose reading a list rescued (§7.3); the guard also reads the `lead` tag and the tag kind, which `decide` writes on every row below 3c whose lead a list rescued, cited hit or not, so the guard holds without this tag | n/a: a rule | MS2 / standards, or a run in which no list rescues the lead (`--list-roles off`, the CLI default); no other named list moves it (§7.3) |
| `engine confidence Low/Suspect in every file: 5a ceiling ...` (lowconf 5a ceiling) | `lowconf` alone (§4) | n/a: a rule | a file at Good or High |
| `tie`, `suspect match: <reading> [<list>]` | on 5a: the arbiter's near-tie; exactly one candidate in the window is on a list | — | — |
| `series exclusion xN`, `O>=11 on a mass-saturated window (...)`, `list favours <X>` | step-1 notes; `list favours` on an open split where exactly one plausible decomposition is listed | — | — |

Co-variation everywhere else (route r, possible in-source fragments) is
printed only where the tag says so; it never moves a level.

## 10. Where it runs

One pipeline, three callers (`evidence.level_source` on a `Source`). Each
names 3c with the process's universe, roles and level options (§7.0); a
decoy arm takes its main run's universe and level options.

### 10.1 Per file — the `evidence` stage of `assign.run`

`_Stage("evidence", …)` runs after every tier and demote stage, the reflist
rescue, the ion-only stage and the final envelope sweep, before `timeseries`.
`evidence.apply_levels` levels the file **alone**, in "adapted" mode: every
file-count minimum 1, no time series (the amine gate's no-time-series path),
no merged ledger (the file's own ledger is the NH4 rule's ion index and the
protected set), no batch checks, no partners. The window is the degeneracy
stage's calibration of that file (else the refit of §5.1); the height gate is
the run's resolved gate (else the noise edge).

- The instrument class comes from the run's width model: `peaky assign`
  measures one from the sample's raw profile by default (`--resolving-power
  auto`) or takes a declared R; a batch passes its own. With no width model
  (`--resolving-power none`, a failed measurement, the MCP `assign_sample`
  tool) the file reads `NA`.
- A file whose reagent profile is unknown (its adducts match no registered
  profile) gets no level: evidence `no level · the run's reagent profile is
  unknown ...`.
- An uncalibrated file levelled alone has no window (no run sigma to borrow):
  no level, evidence `no level · the file is uncalibrated ...`, would_lift
  `the file is not calibrated (needs ≥ 20 isotope-backed core rows)`, claim
  tentative.
- The stage summary is `{levels, claims, n_levelled, n_pairs, instrument}`;
  the run's log line and `peaky assign` print the claim tally.
- `--corroborate` on single-sample `peaky assign` is accepted, logged and
  ignored: a single sample has no merge vote and no partners.

### 10.2 Batch — the pooled levels, stamped on the merged ledger

After the batch checks (`neutral_pairs`, `label_twins`, `iso_checks`),
`assign_batch.run` levels the per-file ledgers of the assigned files (cover and
residual stages) as ONE source with every file-count minimum 3
(`evidence.level_batch`), with the stamped time series, the merged ledger, the
protected neutrals, the per-file gates and calibrations, the batch checks and
the `--corroborate` partners (§10.3). `evidence.stamp_merged` joins the result
onto the merged ledger by `(neutral_formula, adduct)` (one-to-one). A merged
row no pooled pair holds is a batch-level re-read (the hydrocarbon-on-N-cluster
re-read or the amine gate, MERGE.md step 5): no file committed its reading,
but its note names the reading it replaced (`cleanup.reread_source`), the same
ion, and that reading's pooled pair carries the ion's level. Where that pair
established the ion (2c, 3b, 3c, 4a, 4b or 4c) the re-read row is **4c** (the
old 4b; `ion_only_why` `batch-level re-read: ...`) with its split
open (`split: open -- batch-level re-read of the pooled pair <neutral>
<adduct>, the same ion (that pair's split: ...)`, `would_lift` `split not
pinned: ...`, no positive fact, no named list, `context` empty: the pair's list
matches name its own neutral); where the pair left a competitor (5a) the row is
5a with the pair's competitors and `would_lift`. A rejected pair (5b) is not
carried -- its reasons belong to the replaced reading, e.g. a hydrocarbon on an
N-cluster -- and neither is a bucket: such a row, or a re-read whose pair is
missing, gets no level, claim tentative, the evidence `no pooled pair: a
batch-level re-read` and the would_lift `batch-level re-read: the re-read pair
is not levelled`. A merged row a RECORD made (`levels.records.record_origin`:
`admitted_by` starting `r3:`, a `record:` method, or a non-empty
`evidence_record_id`) takes no level here: neither a re-read level nor the
level of a pooled pair of its own ion (the evidence `record-made row: no level
(its ion's pooled pair was measured on other rows)`; without such a pair the
row reads `no pooled pair: a batch-level re-read` as before). In the per-file ledgers such
a row is levelled ion-only (4c at best, `ion formula only`, `ion_only_why`
`record-made row`) and kept out of the per-neutral pools in both directions
(`evidence._measure`). The per-file ledgers keep their own per-file levels
(§10.1), so a merged row can read 4a where its per-file rows read 4b or 4c, and
the other way round. A batch
none of whose Orbitrap-class files is calibrated (a one-file batch of an
uncalibrated file included) and no pooled core (MERGE.md §3 step 1a) has no
run window: every pooled pair gets no level, claim tentative, the evidence
`no level · no file of the source is calibrated ...` and the would_lift `no
file of this source calibrated (needs ≥ 20 isotope-backed core rows in a file,
or a batch-pooled core of ≥ 15 distinct carbon-bearing ions isotope-backed in
≥ 2 files)`; one calibrated file is enough to lend the others its sigma.

`batch_summary.json` records:

- `evidence_levels`: `scale` (`"peaky <release>"`), `instrument` {class,
  r200}, `pooled` (one count per pair over LEVELS + BUCKETS), `merged` (per
  merged row), `per_stage` (merged rows by `cover` / `residual`), `n_pairs`,
  `n_unstamped`, `side_channels_locked`, `unlocked`, `n_corroborate` and
  `cross_source` (the merge vote's cross set, §13), `partners` ({source: n
  neutrals}), `amine_r_min`, and the batch checks' funnels `neutral_pairs`,
  `label_twins`, `iso_checks`;
- `claims`: `merged`, `pooled`, `per_stage`, `by_tier` (ion-only rows under
  their own `ion-only` key) — each over the six `CLAIM_KEYS`, zeros kept — and
  `n_unlevelled`;
- `reflists_context` (§2.5), `amine_r_min`, `reagent_halogen` (§3.4) and
  `context_flags` (§5.2) at the top level; `ion_only.merged_levels`;
- `axis_bound`: the header of `tables/axis_bound.csv` (§1.4).

`tables/evidence_levels.csv` is §2.6. Last before `merged_ledger.csv` is saved,
`levels.axis.batch_outputs` writes `tables/axis_bound.csv` and, on a TOF batch,
puts the F2 note on the merged rows (§1.4).

### 10.3 Other-source partners and `--corroborate`

`peaky batch ... --corroborate <source>` (repeatable) feeds two things:

- **the merge vote's evidence class** (§13), exactly as before the scale;
- **the other-source partner tag**, only from a source that is an
  Orbitrap-class batch run directory: it is levelled once by the scale with no
  partners of its own, and `evidence.partners_from` takes its pairs whose
  internal pass reads them through two routes, a ladder or a listed pin (not
  ion-only, on a route class, minus the locked side-channel classes). The
  partner text names the source by its run directory name.

A TOF-class or class-less run directory, a ledger CSV or a merged-only source
gives no partners (logged), and neither does an Orbitrap-class run directory
none of whose files is calibrated: it has no run window, so its pairs carry no
level (§10.2) and none can anchor a partner (logged with that reason, by the
batch and by `scripts/level_ledger.py` alike). Nor does a run directory whose
batch summary names a reagent profile or context this process does not know
(a run made under a `--reagent-config` profile, say), or none: it cannot be
levelled here, so it is logged and skipped, never a stop of the batch. A partner
is a tag and never unlocks a level, but in the internal pass it counts as a
route: it can anchor a series exclusion (§5.4), and so lift a pair out of 5a
(one partner pair can anchor a whole CF2 ladder of an acid series).

### 10.4 The post-hoc script and decoy arms

`scripts/level_ledger.py <run dir>... [--corroborate <run dir>...] [--mode
run|adapted|strict] [--main <run dir>] [--resolving-power R --reagent NAME
[--context NAME] [--window MU,SIGMA]] [--out levels.csv] [--vector]`
re-levels any run directory after the fact — old runs included (the window
refit of §5.1) — with the shared fact layer (`evidence.source_from_run_dir`)
and its own, independently written decision layer (step 0 order, step 1
outcome, the split outcome table, the level, the `would_lift` texts). The
in-core decision must equal it row for row. `--vector` prints the pair count
per level and bucket and each level's share of the committed M0 height.

A single ledger CSV is a one-file "adapted" source with no width model (`NA`)
unless `--resolving-power` (R at m/z 200) and `--reagent` (the profile) are
given. It is then levelled as the per-file stage of a single-sample `peaky
assign` would level it: the profile's context (`--context` overrides it), the
reference lists that context and the profile label activate (the
always-active lists included), the halogen of the profile's declared
channels, and the window `--window` gives (the file's `degeneracy_cal`), else
refitted from its degeneracy counts. What a lone CSV cannot know stays at the
stage's own fallback: the height gate (with no gate or noise edge recorded,
the 1st-percentile height of the file's peaks) and any list a batch or
dataset NAME activated by keyword. A file of a batch whose lists were
activated by such a name can therefore differ from its stored per-file level
by those lists' entries.
`--main <run dir>` levels the CSV in that run's context instead, as a decoy
arm (below) — the pooled run's window, gate and models, not the per-file
stage's.

A **decoy arm** — one ledger levelled inside a main run's context (its window,
gate, line efficiency, carbon-count model, 15N twin ratio, grid, lists and
scan) — is `source_from_run_dir(path, main=<run>, mode="adapted"|"strict")`:
"adapted" sets every file-count minimum to 1, "strict" keeps the main run's.
Arms have no time series and no partners.

## 11. Constants

All named, one place each (`peaky/assignment/levels/*`; the switch and the
release in `evidence.py`).

| constant | value | where |
|---|---|---|
| `ORBITRAP_R200` | 50 000 (R at m/z 200) | the instrument class (§1.2) |
| `K_SIGMA` | 3 | the calibrated half-window, in sigma |
| `NMIN_FILES` / `NMIN_FILES_ARM` | 3 / 1 | testable files for an isotope test (batch / one file) |
| `DET_X` / `DET_X_MINOR` | 3 / 5 × the height gate | a line is testable |
| `DET_SNR` | 10 | ... and, with the row's server S/N, a predicted line S/N at least this for the contradictions (the per-file 13C audit's `audit_min_snr13`, which gates its completeness check and its carbon clamp, rule C's `C_MIN_SNR13`); the matched elements count at `DET_X` alone, but an Orbitrap C-only line's miss only at `DET_SNR` |
| `BAND` | 0.5–2 × predicted | a line is present |
| `isoseries.SNR`, `BINS` | 10; [10, 15), [15, 30), [30, ∞) | the series line test (§5.3.1): pooled files at predicted line S/N ≥ 10; the band's s_max bins |
| `isoseries.BAND_K`, `BAND_MIN_RSD`, `BAND_MIN_N` | 4, 0.02, 15 | the series band: median ± 4 robust sd (log R, floor 0.02), ≥ 15 committed unrefuted readings per (label, bin) |
| `isoseries.PEAK_CAP` | 50 | peaks scanned in one line window |
| `ABSENT_FRAC` | 0.8 | tests (a), (b), (k) |
| `MATCH_FRAC` | 0.5 | a line matched in band |
| `C_TOL_ABS`, `C_TOL_REL`, `C_TOL_SE` | 1.5, 0.25, 3 | test (c) |
| `B_FACTOR`, `B_MIN_RATIO` | 4, 0.04 | test (b) |
| `B_FACTOR_COMMITTED` | 2 (`BAND[1]`) | test (b) on a line in band for the committed reading (upper side only) |
| `D15N_TWIN` | 0.99703 Da | test (k) |
| `SCAN_MARGIN` | 0.5 Da | a line at the scan edge is untestable |
| `CL37_NEIGHBOUR_FWHM` | 1 FWHM | the exact 37Cl probe |
| `ISOLINE_LIST_X` | 2 | an isotope-line competitor (≥ 1/2 of the observed height) |
| `ORBI_MIN_PPM`, `ORBI_K` | 1 ppm, 4 | the isotope position window without a fit |
| `TWIN_Q`, `TWIN_MIN_PAIRS`, `TWIN_BRIGHT_X` | 0.10, 3, 10 | a file's 15N twin ratio |
| `ROUTE_COFILES` | 2 (1 on one file) | two routes: co-seen in ≥ 2 files |
| `LADDER_MIN_FILES`, `CROSS_MIN_FILES`, `HOMO_MIN_ANCHORS` | 2, 2, 2 | ladder, partner, anchored chain |
| `FAMILY_MIN_FILES` | 2 (1 on one file) | a contaminant family opens the run's space (§5.2): files that opened it, and files holding real evidence for it |
| `FAMILY_DIAG_LINES`, `FAMILY_F_CHAIN_MIN` | 34S, 29Si / 30Si, 37Cl, 81Br; 3 | a family's real evidence: its own diagnostic line; for `fluorinated`, a CF2-step chain of Assigned readings (§5.2) |
| `LOWCONF_REASON`, `LOWCONF_CEILING_WHY`, `FLUORINE_REASON`, `FLUORINE_CEILING_WHY`, `CEILING_REASONS`, `LEAD_RESCUE_SETTER`, `LIFT_3C_WITHHELD` | §4, §7 | the 5a ceilings; 3c withheld |
| `CARRY_CHECK_PPM`, `CARRY_CHECK_SE`, `CARRY_CHECK_MIN_PAIRS` | 0.1 ppm, 2 SE, 3 pairs | the edge carry's check per side: fails past 0.1 ppm and past 2 SE (§5.1.1; `levels/lockreach.py`) |
| `SE_MEDIAN`, `MAD_SIGMA` | 1.2533, 1.4826 | the carry check's standard error of the median (§5.1.1) |
| `LADDER_UNITS` | CH2, CF2 | ladders and series exclusion |
| `MAX_PASSES` | 20 | series exclusion / ladder iteration |
| `AMINE_R_MIN`, `AMINE_R_REJECT`, `AMINE_MIN_OVERLAP` | 0.6 (the run's `amine_r_min` when set), 0.2, 12 two-hour bins | the amine gate |
| `SIDE_CHANNELS_LOCKED`, `UNLOCKED` | True, empty | the side-channel lock and its sweep hook |
| `REAGENT_MOL`, `REAGENT_ADDUCTS`, `CLUSTER_ADDUCTS` | §4 | the reagent bucket |
| `REAGENT_MOL_BY_PROFILE`, `REAGENT_ADDUCTS_BY_PROFILE` | PAm: C3H9N, H2O on `[M+H]+`, `[M+C3H7NH3]+` (+ the PAm reference ions) | the PAm reagent bucket (§4) |
| `REAGENT_MOLS` | urea; HNO3, H^NO3, HBr | the reagent-isobar window rule |
| `REAGENT_MOLS_BY_PROFILE` | PAm: propylamine | the PAm reagent-isobar window rule (§6.3) |
| `PARENTS_BY_PROFILE`, `PARENT_WORD_BY_PROFILE` | PAm: `[M+H]+`, `[M+C3H7NH3]+`; "propylaminium" | the NH4 admissibility rule on PAm (§6.5) |
| `PAM_NFREE_HOW`, `PAM_NFREE_RULE` | §6.4 | the PAm N-free rule (declared, no truth set) |
| `OWN_REAGENT_CHANNEL` | `[M+NH4]+` on positive runs | §6.1 |
| `BELOW_SETTERS`, `O11_SETTER` | §4 | step 0 |
| `naming.LEVEL_OPTIONS_DEFAULT` | `tof_3c_base=4a`, `inpass_listed=active`, `row_open=on`, `hc0_g6=require`, `rule=universe`, `hc0_routes=off`, `hc0_vk=off`, `hc0_step1=off`, `hc0_rownull=a_class`, `own_line_open=on`, `series_name_hold=on`, `br_own_line_open=on`, `label_alone_4b=off`, `cluster_partner=off`, `cluster_partner_min_r=0.9`, `cluster_partner_min_points=30`, `cluster_partner_r=cm` | the level options (§7.0) |
| `naming.LEVEL_OPTION_VALUES` | `tof_3c_base` 4a, 4b; `inpass_listed` active, all; `hc0_g6` require, ignore; `rule` universe, legacy; `hc0_rownull` a_class, r_class, r_tw; `cluster_partner_r` cm, raw; `cluster_partner_min_r` a number in (0, 1]; `cluster_partner_min_points` an integer from 3 to 1000000; `row_open`, `hc0_routes`, `hc0_vk`, `hc0_step1`, `own_line_open`, `series_name_hold`, `br_own_line_open`, `label_alone_4b`, `cluster_partner` on, off | the one table of allowed level option values, every option (§7.0); a row is a list of words or a range (`naming.OptionRange`) |
| `naming.RETIRED_OPTIONS` | `cluster_split` | retired options: never recorded, refused on every route, dropped from a recorded run by a relevel (§7.0) |
| `hc0.ROW_UB95_MAX`, `hc0.ROUTE_UB95_MAX` | 0.01; 1e-3 | the weak-route bar; the SP2 / V4 bar ([HALOGEN_CLUSTERS.md](HALOGEN_CLUSTERS.md) §3) |
| `naming.RUNG_3C_KIND`, `naming.RUNG_3C_LEGACY_KIND` | `single named compound`, `citable list` | the 3c rung (§7) |
| `universe.NOT_INSTALLED` | `no universe installed` | `rule_3c_why` with no universe (§7.0) |
| `[rule]` of `peaky/data/universe/sources.toml` | `counted_scopes` compound, generic, expert, formula_level; `lift_scopes` compound; `expert_lifts` false; `gap_policy` not_evaluated (`tag` evaluates the formula and leaves the gap in `universe_coverage`); `show_source_names` false; `r2_one_extra` true -- read by no code: R2 counts at most one further compound per formula, whatever the key says (none when every R2 source holding the formula holds the one counted compound) | the universe rule's data, merged with `--universe-roles` (a `[meta] merge = false` file replaces it; keys it leaves out take `schema.RULE_DEFAULTS`, §7.0) |

## 12. Known limits

- **The lock holds most of the 4a height on a labelled-nitrate run.** When the
  scale was built, 4a held 81 % of a labelled-nitrate Orbitrap run's committed
  M0 height, and 76 % of the height is 4a only because the side channels are
  locked: a formate, acetate or chloride reading would open the split. This
  includes the C11 `[M-H]-` family, which is known to track formate/acetate.
  The locked-channel note says so on every such row. A side-channel sweep
  (unlock one channel the data show, through `UNLOCKED`) decides how much of
  it is real.
- **4b on a uronium run is the urea isobar.** For most urea-cluster ions, the
  cluster reading X and the protonated X+urea reading are the same ion, and
  nothing in the scale can choose between them (the reagent-isobar window rule
  keeps the split open uniformly for every X). About 70 % of a uronium
  Orbitrap run's committed height sat at 4b for this reason. The engine's own
  "reagent-N split open" note says the same (it no longer caps the tier). Two
  routes could split it once validated; today they are a tag (LR 1.28).
- **The lead / list circularity, half closed.** A reading a reference list
  rescued (`reflist_dim`) takes no 3c by name (§7.3), and under the CLI
  default `--list-roles off` no list rescues a reading at all. A `known:`
  registry commit (pass 0, which keeps its roles under `off`) can still reach
  3c by name: the universe's `registry` source has role `lift`, so a registry
  compound whose formula holds no other compound in the universe names its
  own commit. A tentative lead has no level effect; the `lead` tag is printed
  on every level so the reader sees it.
- **3c counts known compounds.** A formula with one compound in the universe
  can have isomers no integrated list holds: 3c says one compound is known
  for the formula, named by a lifting source. The count follows the build and
  the roles in force (`peaky universe diff OLD NEW` lists the formulas a new
  build changes), and the run records both, so a relevel with another build
  or roles is a recorded, separate verdict.
- **The run-level family union needs two files with real evidence** (§5.2).
  A family one file alone opened is recorded (`families_dropped`) and is
  neither a competitor nor listed; one that two files opened but fewer than
  two hold evidence for is recorded (`families_unevidenced`) and its ions are
  listed as not counted. A batch of one file keeps every family it holds
  evidence for. A declared family (the context's pass-3 list and the
  reagent's own family) needs no evidence. No context's pass-3 list raises a
  cap the built-in contexts set to zero; the reagent's own family can: on a
  halide reagent (Br-, Cl-) over the uronium / EasyIC / 15N-ammonium
  contexts, `bromo_organic` / `chloro_organic` raises Br / Cl from 0, and its
  profile follows the mixture rule like any family's (Br + Si where siloxane
  is open, no Br + S / P), so the level space there differs from the
  degeneracy audit's even with no row-opened family; no batch the scale was
  measured on used such a reagent. Otherwise only row-opened families
  (fluorine everywhere; halogens on those contexts) widen the space. Mixtures inside
  the context's own budget (P + S + Si on uronium, Cl + S on ambient air) are
  the context's space and stay. A committed neutral the level space's caps or
  filter drop is enumerated in the space widened to its own counts (§5.2, the
  D5 widening), which can admit a mixture of its own heteroatoms again.
- **NH4 tracking is no positive fact** (since scale 0.12.1): its measured LR
  is 1.25 (two-hour tracking is mostly family-wide co-variation), and the truth
  check of 2026-11-17 (§6.5) found that as a pin and a 4a fact it broke more
  than it fixed on truth-open lines. It is a tag.
- **No informative decoy test of 3c / 4a on a uronium run.** Its wrong-adduct
  decoys are `[M+NH4]+` readings, which take the gate's no-time-series path
  and so cannot reach 4a or 3c by construction. On a labelled-nitrate run no
  shift or wrong-adduct decoy reached 3c or 4a. Measured scope: these decoy
  runs tested the pre-universe 3c (a citable named entry on a 4a); a 3c on 4b
  under the universe rule (scale 0.13.0) was not part of them.
- **Keyed by polarity, not by the reagent profile.** The reagent bucket, the
  reagent-isobar molecules, the own `[M+NH4]+` channel and the amine gate are
  written for nitrate (negative) and uronium (positive) runs. A run with
  another reagent of the same polarity is levelled with those rules.
- **The edge carry's check sits near its tolerance on some batches, and with
  few pairs the statistic decides the side** (§5.1.1). On a labelled-nitrate
  batch the upper carry's readings sit -0.114 ppm off the carried centre (39
  pairs, standard error 0.028; the median over rows -0.134, the mean of pair
  medians -0.154). That is past 0.1 ppm and past 2 standard errors (0.056), so
  the side fails, takes no carried centre and its pairs read as before; at
  0.15 ppm the side would pass. On a uronium zero-air batch the upper carry
  reads -0.145 ppm on 5 pairs, past 0.1 ppm but within 2 standard errors
  (0.337), so it passes and its pairs take the carried centre (the median
  over rows +0.060 and the mean -0.081 lie within 0.1 ppm too). The 0.1 ppm is
  the carry's own measured accuracy, not a value fitted to these batches. The tested readings were committed inside the carried
  window, which leans the check toward passing. `orbi_carry_check` records
  all three statistics on every carried row.
- **Below setters are parsed from free text** (`tier_reason` / `commentary`).
  A tier-text edit can turn a setter into `below: setter not found`, which
  rejects.
- **Smaller as-built choices,** kept for parity with the reference the scale
  was validated against: the halogen-count pin is subsumed by "only
  decomposition" (§6.4); the chloride lock blocks only an addition (a grid that
  already holds `[M+Cl]-` keeps it); a committed `[M+NH4]+` is decided by the
  gate alone (the admissibility rule applies to `[M+H]+` readings); the level
  text's mode FLAG needs EVERY named entry flagged while the tag needs ANY; the
  mode flags are substring tests on name and origin.
- **A sparse peak table levels nothing.** The run window comes from the files'
  degeneracy calibration, which needs at least `tiers.CAL_MIN_N` (20) High/Good
  organic M0 rows with an isotope line. A table of a few hundred peaks may give
  no file that many (2-9 per file on the iodide and NO+ Orbitrap tables it was
  measured on). A batch then pools its files' cores (MERGE.md §3 step 1a: >= 15
  distinct carbon-bearing ions isotope-backed in >= 2 files, spread over the
  committed m/z range) and levels on that; on a 15N-nitrate 65-120 window it
  reaches 15-20 ions, on the 40-600 window and an NO+ 40-160 window 0-10
  (their 13C lines sit under the edge). Where the pool falls short too, no pair
  is levelled (`NO_RUN_WINDOW_TEXT`) and every claim reads tentative. A batch
  run says so once: the `batch_summary.json` key `levels_not_assessed_reason`
  (which then also says why the pool was not used), a console WARNING and the
  PDF cover and Evidence levels page (whose no-level rows name the same
  reason); a single-sample workbook says it on its Summary sheet.
- **One file alone** cannot be levelled without a calibration, and a
  single-sample run without a width model reads `NA` (§10.1).

## 13. The merge vote's class

The batch merge ranks a cluster's ions by the **class** of their per-file
readings before the file count (`assign_batch._vote`, [MERGE.md](MERGE.md)
§3 step 4). That class is NOT the evidence level and is never printed as one.

- It is computed privately in `evidence.py`, by the decision peaky used before
  the scale (`evidence.vote_classes` over `EV.trim(ledger)`, the
  `--corroborate` cross set, the width model and the reagent halogen the
  file's own run read, §3.4), from per-file facts. The vote
  is the only path from evidence to assignments, so the scale moves no
  assignment.
- **2 = neutral backed** (the formula is confirmed and the neutral backed by
  two axes or a corroborating source), **1 = formula confirmed**, **0 =
  unconfirmed** (`VOTE_CLASS_TEXT`, `VOTE_CLASS_MEANING`).
- The vote note in the merged `tier_reason` prints the class:
  `evidence outranks the count: kept X (formula confirmed in 2 of 11 files)
  over the 5-file Y (unconfirmed)`. `tables/jitter.csv` carries each file's
  reading's `vote_class` (0 / 1 / 2).
- A series step the tier stage did not count is no `anchor` axis, for the
  class or the level: on a 15N-nitrate ledger a row whose C8S or C2F3 count
  has an untested 15N alias (C8S -> H^NO7, 0.27 mDa; C2F3 -> H2^NO4, 0.21 mDa)
  takes the same series steps as that alias, and its tier_reason carries
  `fluorine.SERIES_ALIAS_MARK` (`evidence.series_held`; `trim` carries it as
  the `series_held` flag). Without it one file's gap-filled organosulfur alias
  was "formula confirmed" and outvoted the truth's [M+^NO3]- reading in 3-5
  files ([ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md), the series hold).
- `--corroborate` feeds the class's cross set as it always did: the neutrals a
  source pins on its own (`vote_cross_neutrals`; a source with per-file ledgers
  is re-levelled by the vote's decision with no cross set). A merged-only
  source written on the scale (it has `evidence_level` but no per-file facts)
  is refused: name its run directory.
- Measured when the scale was wired in: the class equals the class the
  pre-scale code stored, on every M0 row of three regression runs (26 278
  rows, 0 mismatches).
- **4c / 4d retired.** The private decision no longer emits them: a
  unique formula on a resolved peak with no axis (was 4c) and an ion-only
  channel with its own ¹³C line or the reagent's satellite alone (was 4d) read
  **4b** with the private hold `vote_cross_hold` = `exact_mass_only` /
  `ion_pinned_only`. The class is unchanged (all three were class 1), and the
  `--corroborate` gate still refuses them: a held 4b ranks half a rung below 4b
  (`evidence._cross_offered`), where 4c / 4d ranked. A pre-0.10 merged ledger
  that stored 4c / 4d is read as that held 4b (`scale.legacy_trunk`). The
  golden fact and vote vectors of `tests/test_evidence.py` did not move; the
  reference file `tests/fixtures/levels/expected_levels.csv` keeps its 4c (531)
  / 4d (93) rows, read by the legacy reader.
- **The public 4c (the level gradient, 0.12.0) is not the trunk 4c.** The vote
  never reads a public level: its class comes from its own private decision,
  whose codes (`TRUNK_ORDER`) hold no 4c, and a stored trunk 4c still reads as
  the held 4b it became (`legacy_trunk`). Splitting the public 4b into 4b / 4c
  moved no vote class (`tests/test_level_gradient.py`).
- **On a TOF-class width model** the class reads only what a TOF resolves
  (`evidence._tof_vote_class_of`): **2** a curated identity (2b / 3a) or the
  `--corroborate` source's agreement, **1** an in-band ³⁷Cl / ⁸¹Br line (the
  reagent's ⁸¹Br satellite included; `TOF_VOTE_ELEMENTS`, the lines §1.3
  counts), **0** everything else -- a ¹³C, ³⁴S or ¹⁸O line, a ladder anchor, a
  second channel or the acid branch found by exact mass in one file -- and a
  refuted reading. At R ≈ 10⁴ a weak line finds those by chance, and a
  high-carbon reading's large M+1 is found where a small cluster's is not: on a
  field nitrate TOF, aromatic CHOS [M−H]⁻ readings "confirmed" in 2–3 files
  out-voted the organonitrate NO₃⁻ cluster 5–17 files read, on 22 of the dev
  truth's gold / silver lines (all wrong; by the count all but a few turn
  right). A TOF source hands the cross set only the neutrals its own TOF class
  holds (`_source_neutrals`).
