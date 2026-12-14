# Changelog

All notable changes to Peaky are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **The isotope-led search (`batch/isoled.py` 0.3.1; `$PEAKY_ISOTOPE_LED`, off by default).** A line the batch
  left unassigned whose own heavy-isotope partner (37Cl, 81Br or 34S) the stamped series holds -- line and partner
  in >= 3 spectra, the partner in >= 60 % of the line's spectra, r >= 0.8 from 8 spectra, median per-spectrum
  partner S/N >= 10 -- is searched in a small inorganic / halogen ion space (C<=3 H<=4 N<=3 O<=8 S<=2 Cl<=4 Br<=3
  I<=2, even-electron) with the count of that element fixed by the measured ratio, inside the run's calibrated
  mass window (tables/axis_bound.csv), and every candidate's own fine structure must reproduce every measured
  partner. One partner peak is one element: the measured spacing decides it where the run's mass accuracy
  separates 37Cl / 81Br / 34S, else every remaining element is searched and the outcome is at most `several`.  The
  count is fixed by likelihood: sigma = sqrt(sigma_line^2 + sigma_resp^2) (the line's own scatter, and the run's
  isotope-line accuracy at the partner's S/N from its iso_response fits or ratio calibration, else 0.10); the best
  count must lie within 3 sigma and beat the runner-up by a likelihood ratio >= 20, else `count_not_fixed`; `several` is built only from individually fixed counts, and a run whose response
  sigma exceeds 0.283 (no count can be fixed) says so once and reads no ratios. The
  run's committed Cl / Br / S ion readings are recorded as information only. Per run, decoy searches (m/z shifted outside the record's window, 24 per
  record) measure the chance of a single-formula fit; one formula is graded `single_formula` only at a chance
  <= 1 % over >= 100 trials, otherwise `candidate` with its chance level. The outcome is an ion formula by
  isotope-led search, NOT an evidence level and not a ledger row: new `iso_led_*` columns of
  tables/unassigned_record.csv (every existing field's text unchanged), tables/isotope_led.csv,
  tables/isotope_led_decoys.csv and tables/isotope_led.json. merged_ledger.csv, evidence_levels.csv and
  batch_summary.json are untouched with the switch on or off; off, nothing runs and every output is unchanged.
  `python -m peaky.batch.isoled RUN_DIR OUT_DIR` applies it to a finished run folder (polarity from the run's
  summary) without a rerun or a server call. On two urban nitrate-CIMS Orbitrap batches it reads m/z 196.8427 as
  ICl2- (37Cl partner at 0.645 / 0.649 against 0.640 for two Cl). Why token `isotope_led_no_fit` (group 4,
  `levels.vocab` 1.1.0). The interhalogen ions ICl2-, IBr2-, IBrCl- (and the ICl / IBr radical anions) are named
  in the reading text (`isoled.INTERHALOGEN_IONS`); the pass-0 reactive-iodine registry is unchanged.
- **The single-spectrum form of the isotope checks (switch `PEAKY_ISO_SINGLE`, default off; `batch/isosingle.py`
  0.1.0).** Rule C needs 8 spectra, REQ 3 and the level stage's line test (a) 3 files, so a run of one file (or a
  pair seen in one or two) got no isotope evidence however bright its lines. With the switch on, the same checks
  run on each spectrum where the line is bright, and every such spectrum must agree: rule C compares the 13C
  carbon count with the formula's by the per-file 13C rule (`iso_response.contradicts`) at
  max(2.5, 0.35 nC, 3 sigma_C), sigma_C from the line's own S/N and the file's iso_response spread; REQ, and a
  competitor's (or the committed reading's) 37Cl / 81Br / 34S / 29Si / 30Si line in the level stage, count as
  absent only where the line is predicted at S/N >= 100 (`LINE_SNR_MIN`: 10x the listing floor at the response's
  0.3 clip) and no peak is in its window. A competitor so refuted is excluded ('isotopes exclude', the text says
  `single-spectrum form`); a single-form 13C agreement is a batch 13C fact under the same strict tolerance and
  test (c)'s observed count (`levels.context` 0.3.5), which can exclude competitors. A
  single-form contradiction (rule C contradict, REQ absent, the committed reading's own line absent) is written
  but acts only with `PEAKY_ISO_SINGLE=lower`. Rows the several-spectra form tests keep exactly their result;
  off, every output is unchanged (`levels.lines` 0.4.8, `levels.competitors` 0.7.7, `levels.source` 0.10.6;
  `iso_checks.measure(responses=)`). The form acts per row (any row with very few usable spectra, also inside a
  large pool). Test (c) excludes a competitor on a single-form count only at the single form's own tolerance
  max(2.5, 0.35 nC, 3 se) (`isosingle.c13_tol`, 0.1.1; `levels.lines` 0.4.9, `levels.context` 0.3.6), not at its
  own max(1.5, 0.25 nC, 3 se): on a large field pool two 5a -> 4a raises came from competitors 3.9 and 3.0 C off
  such a count, inside the single form's 4.2 and 3.5.

## [0.11.0b1] — 2026-12-11 (pre-release: evidence scale 0.13, the unassigned record, the TOF axis and TOF levels, own-line element openings, list roles and the name universe, record and replay)

### Changed

- **A competitor is an ion: it is excluded only when every reading of it is excluded (the alias rule,
  `levels.competitors` 0.7.6).** One ion formula met as several readings of the same element counts (a nitrate
  cluster X [M+NO3]- and the covalent X+HNO3 [M-H]-) is one competitor, named by the reading that sorts first
  (`competitors.alt_order`). The isotope tests that read the ion alone ((a) lines, (b) a line another reading
  explains, (c) carbon) hold for every reading; the label twin (k) reads the adduct as well and is now run on each
  reading (`competitors.alias_rule`). A twin that rules out the cluster reading says nothing about the covalent
  one, so the ion stays a competitor while one reading stands; which spelling names the ion no longer decides
  whether it is excluded. The rule can only keep a competitor, never drop one, so it can hold a level and never
  raise one. The competitor rows gain the column `alias_readings` (each reading and its outcome: `stands`,
  `excluded (label twin)`, or `excluded` for an ion-only test; empty for an ion met as one reading), and a kept row
  whose named reading the twin excludes says in `why` which reading keeps it. `scripts/level_ledger.py` reads the
  competitors left from `alias_readings` (`alias_status`). Tests: `tests/test_levels_competitor_alias.py` (the
  pinned fixture's two 5b alias ions and the other spelling order, every order of three files, engine and script
  alike).
  Pinned level fixture `expected_levels_v1.csv.gz` re-cut with the documented cutter (`--expected-only`): 117
  cells on 25 labelled-nitrate rows (21 at 5a, 4 at 5b) keep 26 competitors the twin had excluded under their
  cluster name (`competitors_left`, `n_excl_iso`, the counts in `evidence`, and on the 5a rows `inpass_why` and
  `would_lift`); no level, claim or vector moves.
- **Chlorine opens per row on its own 37Cl line on urea and EasyIC runs (level option `own_line_open`, default
  on).** On an Orbitrap-class run of the urea (uronium) or the EasyIC profile, a committed neutral the level space
  refuses only for its chlorine (both contexts budget Cl at zero) opens for its row on the ion's own in-band 37Cl
  line, up to the 37Cl-gated organochlorine family's ceiling, where the run has no HC0 table or its table is refused
  as a whole (`levels.split.own_line_open`; `scripts/level_ledger.py` restates it). One count rule for every
  count: a count line of the row (2x37Cl for Cl >= 2, 3x37Cl for Cl3) that was testable and is not in band keeps the
  row closed, so a Cl3 whose 3x37Cl line was testable and absent stays closed as a Cl2 whose 2x37Cl line was; an
  untestable count line is noted in the opening (`Cl count not verified (2x37Cl not testable)`, `Cl3 count
  verified to Cl2 only (2x37Cl seen, 3x37Cl not testable)`). A pair committed on a peak 0.3 Da or more from its
  mono ion (its +2 line) has its own lines labelled off that peak and stays closed with the note `committed peak is
  not the mono line (...)` (`levels.split.anchor_shift_closed`, a guard shared by every own-line route).
  `element_opened` reads `Cl<k> via own line` and a considered row that stays closed says why in `split_how`
  (`[own line: ...]`). Chlorine only (bromine by its own option, below): sulfur on its 34S line never opens this
  way, and nitrate (15N nitrate included), bromide, iodide and NH4 runs are out of scope. A composed
  reagent profile is in scope when one of its components is the urea or the EasyIC profile running on its own
  context: the scope follows the run's context, so an ammonium component on a urea or an
  EasyIC run is in scope (urea + NH4, 14N or 15N, on uronium; EasyIC + NH4 on easyic), the opening still needing the
  ion's own 37Cl line, while an ammonium profile alone stays out; EasyIC + urea composes to the mixed context and is
  not. The scope reads the
  profile's NAME (`Ur`, `EasyIC`, or a `+` composition naming one of them), not its adducts: a reagent profile
  registered under another name (`--reagent-config`) is out of scope even when it carries the urea adducts. The search grid and
  the degeneracy count are unchanged. `--level-options own_line_open=off` (or `row_open=off`) gives the record
  without the opening. On a row a usable HC0 table refused, the script's split text leaves out the engine's note
  (documented in the script). On the pinned level fixture (`expected_levels_v1.csv.gz`) the opening touches 8
  uronium rows, no level among them: 7 Cl rows stay closed and gain the close note (`[own line: Cl: own 37Cl line
  not in band]`, on `evidence` and `split_how`), and C7H11ClO2 [M+(CH4N2O)H]+ opens on its own 37Cl line and stays
  at 4c (its split is open between two decompositions, and an ammonium reading is dropped by the amine gate:
  `evidence`, `would_lift`, `ion_only_why`, `split_how`, `nh4_gate`, `tag_kinds` move). The command line now exits
  with a message on an unknown `--level-options` key (and on an item that is not `k=v`) before any run starts;
  before, an unknown key was accepted and read by nothing. A relevel of a run recorded before a level option
  existed takes that option's default and lists every such option with the default it took
  (`level_options_defaulted` in batch_summary `relevel` and the manifest's `relevel` block, and a log line).
  Tests: `tests/test_levels_own_line_open.py` (the composed scopes: urea + NH4 14N / 15N on uronium and EasyIC + NH4
  on easyic in, NH4 alone out; the count rule on Cl1 / Cl2 / Cl3; the anchor-shift guard),
  `tests/test_level_ledger.py` (engine and script alike, and end to end from pass B's real
  `committed_tested_lines`), `tests/test_relevel_universe.py`.
- **Bromine opens per row on its own merged 81Br / 37Cl lines on the same runs (level option `br_own_line_open`,
  default on; it acts only inside `own_line_open` / `row_open`).** On exactly the runs where chlorine opens by its
  own line (the urea profile on uronium, the EasyIC profile on easyic, composed profiles as above), a committed
  neutral the level space refuses only for its bromine (and maybe chlorine) opens for its row, Br <= 2. The route is a
  level-only family (`contexts.LEVEL_OWN_LINE_FAMILIES`: organobromine on uronium and easyic, never a pass-3 family:
  the search grid, every pass and the degeneracy count stay closed to Br). 81Br and 37Cl are 0.9 mDa apart, one peak
  on an Orbitrap, so an ion carrying Br is judged on its merged M+2 / M+4 / M+6 lines against their merged heights
  from the full formula (`levels.lines.halo_joint`, pass B's in-memory column `committed_halo_lines`, never written
  to a table): M+2 in band; M+4 (>= 2 halogen atoms) and M+6 (>= 3) are its count lines, read by the chlorine count
  rule: any of them testable and out of band keeps the row closed, whatever the count; the count is read up to the
  unbroken run of lines in band and the next one, not testable, is noted (`Br count not verified (M+4 not
  testable)`, `Br/Cl` for a Br + Cl ion; `Br2Cl1 count verified to 2 halogen atoms only (M+4 seen, M+6 not
  testable)`). Pass A writes the merged-line facts only on a run in the own-line scope. A pair committed on a
  non-mono line (its peak >= 0.3 Da from the mono ion) has its lines read off that peak: the anchor-shift guard
  chlorine has (`levels.split.anchor_shift_closed`; the script's `anchor_shifted`) closes it at the same point, after
  the HC0 row-class check and before the contradiction check, with the same note (`committed peak is not the mono
  line (...)`). As for chlorine, the same 81Br line that opens the row is, through the vote's matched lines, its 4a
  fact; without that vote match the row is 4b. `element_opened` reads `Br<k>[Cl<k>] via own line`; an opened set
  containing Br is this option's (`levels.split.own_line_option`), a Cl-only set `own_line_open`'s. F stays closed
  beside Br; no level is lowered. `--level-options br_own_line_open=off` gives the chlorine-only record. The option
  has no truth case yet: it acts only once a bromine-bearing reading is committed, which the assignment grid does
  not do on these profiles today, so on the runs at hand on and off give the same tables. Tests:
  `tests/test_levels_br_own_line_open.py`, `tests/test_level_ledger.py`.
- **A competitor's written ppm no longer depends on the order of the files** (`levels.competitors` 0.7.3). An
  engine alternative ('alt' / 'tie') writes the ppm of its best-scoring alternative when that one is tied or in
  window, else of the first tied or in-window alternative in the file whose id sorts first (which need not be the
  score file: a score file whose best alternative is outside the window and not tied gives way to the sorted
  fallback even when it holds another in-window alternative of the same ion); `ppm_file` names that file. The rule
  applies with every level option (it is not gated). No level reads the ppm, but the ppm is the key the competitors
  are ordered by, so the ORDER of the record's competitor text moves where the old file-order ppm differed:
  `competitors_left`, `competitors_scored`, `competitors_excluded` and the `competitors left:` head of
  `would_lift` (the same competitors and counts, another order; the head shows the first six, so one name can swap
  in or out of it). The pinned level fixtures are re-cut for this on those text columns only
  (`expected_levels_v1.csv.gz`: `competitors_left` on 75 and `would_lift` on 23 labelled-nitrate rows,
  `competitors_left` on 1 uronium row); no level, claim or golden vector moves (the same re-cut carries the 8
  uronium rows of the own-line route, entry above). The competitor text is independent of the files' order in two
  more ways (`levels.competitors` 0.7.4): the engine's alternatives are read in one fixed order (formula, adduct,
  file id: `competitors.alt_order`), so an ion met as two alias readings (a cluster and its covalent reading, say)
  takes ONE name, that of the reading that sorts first, and its kind (`alt` / `tie` / `+tie` ...) is the same in
  every file order (levels read only whether `tie` is in it; `levels.ms2` matches a rival by its ion composition,
  so either alias name gives it the same key); and counted competitors with equal sort keys (two tied readings
  without a ppm, or two at the window centre +x and -x) are ordered by ion key, as the uncounted ones are. On the
  pinned level fixture this renames one competitor on 6 labelled-nitrate rows (a nitrate cluster X [M+NO3]- and its
  covalent reading X+HNO3 [M-H]-, one ion, in the same place of `competitors_left`), and on 2 5b rows the renamed
  reading is no longer excluded by the isotope tests, which read a reading's adduct as well as its ion: one more
  competitor left (`competitors_left`, `n_excl_iso` - 1, the counts in `evidence`); no level, claim or vector moves.
  Which alias name a competitor takes can thus decide whether an isotope test excludes it; the name is now fixed,
  the test itself is unchanged. The
  uncounted readings (those only the shadow
  space proposes, listed after `not counted (...)` in `competitors_left`) follow the same rule: an engine reading
  among them writes the ppm and `ppm_file` the rule gives (a mass reading keeps its ppm at the pooled m/z and no
  file), they are ordered by that ppm and then by ion key, so the `not counted` tail has one order whatever the
  files' order, and a reading promoted to a competitor (a committed reading whose own heteroatom no line confirms)
  carries that ppm and `ppm_file`. An uncounted competitor row's `kind` is its source (`mass`, `alt`, `tie`, as a
  counted competitor's), where it read `mass` for every one; no level reads it. Tests: every order of three files
  gives one record, for counted and uncounted readings, equal sort keys and alias readings
  (`tests/test_levels_competitor_scores.py`); `tests/test_levels_fixtures.py`. The stage-off top-up golden
  (`tests/fixtures/topup/golden_off/`) records the two new level options in `batch_summary.golden.json`; its
  `evidence_levels.csv` is a PARTIAL re-cut: it has the new columns `competitors_scored` and
  `committed_tested_lines` but not `ch2_series`, so the two tests that compare it with the documented cutter's
  output stay red until it is re-cut in full.

- **NORMAN SusDat counts in the name universe.** `[source.susdat]` in
  `peaky/data/universe/sources.toml` goes from status `reserved` to `active`; it keeps role `count` (counts against a
  single name, never lifts), `r2_extra = false`, `assign = "never"` and `redistribute = "omit"`, and its `licence`
  (`CC-BY-4.0`), `licence_evidence` and `citation` are filled from its Zenodo record (DOI 10.5281/zenodo.15741861,
  version NORMAN-SLE-S0.0.6.1). A formula for which SusDat holds a second compound beside a lifting source's single
  one no longer reaches 3c by name: the row keeps its 4a / 4b and the compound joins `universe_candidates`. A compound
  only SusDat holds is counted and never lifts. SusDat is now a required source: a build without its input reads
  `universe <version> lacks susdat` and evaluates no row under the committed roles, while a build that held the input
  as a reserved source serves the new role at load (roles are applied at load, no rebuild). Data only, no code
  change: the committed roles' sha256 changes, so a run records the new roles and a review whose `seen` record names
  the old roles is shown as stale and not applied (`reviews.SEEN_KEYS`); `--universe-roles` with `[source.susdat]
  status = "reserved"` restores the earlier counting. An existing run keeps the roles it recorded: `peaky relevel`
  reapplies them by default (`calfile.universe_for_relevel`), so it applies the new counting only when given
  `--universe-roles` with the committed `sources.toml`, or in a fresh run. A run relevelled under the new roles
  makes every accepted review on it stale, on rows SusDat does not touch too, until the review is recorded again;
  a fresh run has a new run key, and reviews of the old run do not attach to it. Tests: the committed-roles data test pins the new state and
  the licence guard; under the committed roles a second SusDat compound blocks the name, the same compound does
  not, and a SusDat-only compound never lifts (`tests/test_universe_rule.py`); the rule test that a reserved source
  never counts stands.

- **`peaky pool` runs without the pooled episode stage by default; `peaky batch` keeps its stage on.** The pool's
  `--episodes` switch now defaults OFF (`sampling.EPISODE_POOL_DEFAULT = False`, `sampling` 0.13.1;
  `pipeline.run_pooled_batches(episodes=)` reads it, `pipeline` 0.7.1); `peaky pool --episodes` opts back in and
  reproduces the stage-on pool, and `--no-episodes` stays valid (it is now the default run). Measured on a campaign
  pool with the evidence top-up on, the stage added files but none of the level gains, broke one level and switched
  on the solvent-cluster relabel. `peaky batch`, `assign_batch.run`, assign and trace-first are unchanged
  (`EPISODE_DEFAULT = True`; the batch's own comparison is open). The `--episodes` help text states each subcommand's
  default. The run record already carries the effective switch (`batch_summary.json['selection']['episodes']` is
  present only when the stage ran); a pool is not recorded for replay, and a batch replay reads its recorded
  arguments, so no record changes meaning. Tests: a pool without the switch is the stage-off golden byte for byte
  and equals `episodes=False` file for file; every stage-on pool test passes `episodes=True`; the batch default
  and the help text are pinned (`tests/test_pool_episodes.py`; `tests/test_pool_tail_memory.py` pins the stage on).

- **3c by the name universe.** A row reads 3c when its split is pinned
  (4b or better) and the local name universe holds exactly ONE compound for its neutral formula across all
  integrated lists, named by a lifting source; no positive fact is needed (a 3c on 4b reads `rung_base` 4b and the
  single rung `3c: single named compound`; on a TOF the level option `tof_3c_base = 4a`, the default, still asks
  for a positive fact, so a TOF 3c stands on 4a only). Otherwise
  the row keeps its 4a / 4b and every known name is listed in `universe_candidates`. Rows whose level the rule leaves
  alone keep every byte the decision wrote but the texts that explained the pre-universe 3c: the would_lift's 3c
  segment reads the rule's own and the `listed candidate (not 3c: ...)` / `named list (not used: ...)` tags go, from the
  tags column and from the tags the evidence quotes; a row that reaches 3c also drops an uncited name's `(a tag, not
  3c)` tag; a TOF row held by `tof_3c_base` carries its tag once; a re-name (`relevel --names-only`) replaces the texts
  an earlier naming wrote (its 3c segment, `universe:` tag and ` · universe: ` segment) (`naming` 1.0.3). A row
  `levels.ms2` moves takes the rule's texts for its new level, and an MS2 lift reads the list-rescue withholding as `naming` does (a lead a
  list rescued; `ms2` 0.4.4). The withheld row's would-lift says what moves the row: MS2 / standards, or a run in which no list
  rescues the lead. The withholding leaves its tag kind (`3c withheld (list rescued the lead)`)
  in `tag_kinds` on every row below 3c whose lead a list rescued: `decide` writes it on every `lead_reflist` row below
  3c, split open, 5a and 5b included, whatever the hits (a cited hit, an uncited list or none; the kind adds no tag text of its own, and a cited hit still writes the `3c withheld: ...` tag), and
  `naming` writes it whenever the withholding holds a pinned 4a / 4b / 3c row, a re-name of an older ledger that carries the
  `lead:` tag without the kind included (`naming` 1.0.4). A lead that left no `lead: ... reflist_dim` tag therefore
  stays below 3c on a re-name, an MS2 precedence over a 5a and an MS2 reagent release that takes a 4c to 4a. The
  workbook Read me names 2c the best assigned level (`report` 0.6.3), and the scorecard labels name the level sets
  they count (`identified (2c, 3c)`, `neutral established (2c, 3b, 3c, 4a, 4b)`; `scorecard` 0.2.3); the delta
  metric, the HTML tile, the best-evidence heading, the md and HTML decoy-table headers and the section-0 acceptance
  line say `levels 2c, 3c`, not `level 3c` (`scorecard` 0.2.4), and so does the HTML acceptance paragraph, whose neutral class
  reads 3b, 4a, 4b (`scorecard` 0.2.5). The PDF levels page names `rule = legacy` as the one
  way to a 3c by name with no universe installed (`pdf_report` 0.1.11). The `peaky/assignment/evidence.py` docstring
  says level 1 and the level-2 codes other than 2c are never assigned, and 2c is. A test pins that `universe build`
  reads a leading `**/` in a kept `.gitignore` as matching the bundle files and a `!**/` as re-including them. The scale release is
  **0.13.0** (`scale` 0.12.0; same code set and claims schema): a board row of 0.12.x and one of 0.13.0 are never
  diffed, and the PDF and scoreboard texts explain 3c by the rule. **With no universe installed nothing reaches 3c by
  name** (the level option `rule = legacy` alone keeps the pre-universe 3c): rows that read
  3c through an active list or the pass-0 registry (iodine nitrate among them) read 4a / 4b with
  `rule_3c_why = not evaluated: no universe installed` until `peaky universe build` + `peaky universe install`.
  `levels/naming.py`, `levels/universe.py`; `decide.chain_ok`; `levels.ms2` reads `universe_lift`.
- **In-pass "listed"** counts only a hit of a list whose universe source has role `lift` (or the registry's): a
  count-role list (S22), the record list (Kang) or an unmapped list makes no anchor token (level option
  `inpass_listed=all` restores every hit).
- **Lists at assignment are one switch: `--list-roles on|off|none|parts`** (`peaky assign`, `peaky batch`, `peaky
  pool`; a new CLI run without the flag runs `off`, "names only": the lists name a pinned
  formula and never steer assignment -- no prior, exemption, rescue or re-arbitration; the pass-0 registry keeps its
  roles; `on` restores the lists' assignment roles. The preset is recorded in the run. A library caller with no
  `cfg.list_roles` and no `$PEAKY_LIST_ROLES` reads `on`, as before. `peaky pool` now takes `--list-roles`,
  `--universe`, `--universe-roles` and `--level-options` like `peaky batch`; runs started through `peaky mcp`,
  assign_sample and run_batch, run `off` too; under `PEAKY_REPLAY_DIR=<record> peaky batch` without the flag the
  record's own value applies). Sources with `assign = never` in `sources.toml` (the big inventories, CPDat, MCM,
  Kang) do not act at assignment under any preset but `legacy`: a run that activates the Kang list no longer gets its
  prior, exemption or rescue. An
  active catalog list that maps to no source (or to two) refuses the run; a user-imported list is declared in a
  `--universe-roles` file with `role = "none"`. `legacy` reproduces an old run only, with `--reproduce RUN`
  (`--reproduce` without `--list-roles legacy` is refused).
- **Roles that let a source redistribute without its licence and licence evidence are refused wherever they reach a
  universe** (`schema.check_redistribution`): a build and an install before they write, `peaky universe verify`, a
  bundle given as `--universe PATH`, `--universe-roles` at `assign`, `batch`, `pool` and `relevel`, and every universe
  load (`universe` 1.0.3, `universe.build` 1.0.3). A build writes a `.gitignore` of `*` into its bundle dir when the
  dir has none (`universe.build` 1.0.4); a kept `.gitignore` that does not ignore the list-derived files
  (`members.csv.gz`, `compounds.csv.gz`, `coverage.csv.gz`) draws a stderr warning naming them, and is never rewritten
  (`universe.build` 1.0.5).

### Fixed

- **A replay's cache guard sees parquet reads and writes with any pandas / pyarrow (`io.replay` 0.6.8).** The guard
  that keeps a replay off the global disk cache is an audit hook on Python-level file events. pyarrow may open a
  parquet path in its own file layer, which raises no such event, and newer pandas hands the path over as it is:
  a read or a write of the cache through `pandas.read_parquet` / `DataFrame.to_parquet` then passed unseen. The
  parquet entry points are now checked themselves (`pandas.read_parquet`, `DataFrame.to_parquet`, and
  pyarrow.parquet's `read_table`, `write_table`, `read_schema`, `read_metadata`, `ParquetFile`), with the same
  refusal (`ReplayCacheAccess`); a single path is checked, a list of paths or a dataset is not. Outside a replay
  nothing changes.
- **`peaky relevel` re-attaches the run's partner, and says when it does not.** A batch hands its levels the
  `--corroborate` run dir it was given: a TOF's same-air partner (the same-air cross fact, and the axis span
  registered on the partner's anchors) or an Orbitrap-class run's other-source partners. A relevel did not, said
  nothing, and copied the run's `evidence_levels` block with `same_air`, `cross_source` and `n_corroborate` as if
  they had been applied. Now a relevel re-attaches the partner its run's levels read (`calfile.recorded_partner`:
  batch_summary `evidence_levels.cross_source` with the `partners` / `same_air` record, matched on the run dir each
  source resolves to, else `replay/run_args.json`; a ledger CSV is never a partner). The recorded sources are rebuilt
  exactly as the batch rebuilds them (`assign_batch._corroborate_partners`, the whole list in the run's order), and
  the levels are handed the other-source partners, the same-air partner and the run's `tables/tof_axis.csv` (read
  exactly; no other table of the run dir, where the batch never looked), the registration living in the levels' private
  copy of the summary as in the batch. The rebuilt record (`partner`, `reagent`, the registration's `n_anchors`,
  `n_used`, `last_before`, `last_after`, `anchors`, and each source's partner count) is compared with the run's: a
  difference is logged, warned on stderr and recorded (`relevel.partner.mismatch`,
  `evidence_levels.same_air.matches_run`); the run's own record is kept as `same_air.run_record`, and
  `cross_source` stays the list the run's merge vote read. A recorded partner that is absent, or a dir that holds no
  run, refuses the relevel, naming it. `relevel --partner RUN_DIR` (also spelled `--corroborate`) names where a
  moved partner is (recorded under `evidence_levels.partner_sources`; on a run whose levels read no partner it warns
  that it adds one), and `relevel --without-partner` relevels without it. A relevel that does not re-attach the
  partner (`--without-partner`, or a rebuilt partner that gives the levels nothing) prints one warning on stderr
  naming the partner and what the run's record says it gave, writes the note to `evidence_levels.same_air` and
  `relevel.partner` (`re_attached: false`, why, the recorded partner, what is not applied), and moves the run's
  `cross_source`, `partners` and `same_air` under `evidence_levels.partner_record_of_run`; `n_corroborate` and
  `cross_set_strict`, which describe the merge vote the dir keeps, stay at the top level. A run without a partner
  relevels exactly as before, and `relevel --names-only` is unchanged (it re-derives no level). Tests:
  `tests/test_relevel_partner.py` (`calfile` 0.3.13 to 0.3.15).

- **The evidence table and the stamped series carry the final tier.** `tables/evidence_levels.csv` is written beside
  `merged_ledger.csv`, after the last step that can change a tier (the merged isotope guard's demote mode, the episode
  evidence), and gains `merged_tier` next to `tier`: the final tier of the reading's principal merged row (a row
  the known-species lock decided, else the best tier, then more files, higher ion score, lower m/z -- not the row
  seen in the most files), while `tier` stays the pooled per-file tier. The table the levels made is still written
  first, without the column, so a run that stops in a later step keeps one; the column is in every table (empty
  where it cannot be read). `peaky relevel` writes it too, `--names-only` included. A tier changed after the last stamp
  reaches the stamped series' `tier`, stamp by stamp from the merged row it was stamped from; identities whose rows
  stamp from one position are left alone and counted (`merge_gates.tier_refresh`). No level changes. Tests:
  `tests/test_batch_write_order.py`.
- **`relevel --names-only` writes the full re-level's header.** Its `tables/evidence_levels.csv` put the universe
  columns last (the naming step appends them) and kept `merged_tier` where the run's own table had it; it now puts
  the universe columns right after the record and `merged_tier` beside `tier`, as `peaky relevel` and the batch do,
  also when re-naming an earlier re-name. Only the column order moves; no value changes. Tests:
  `tests/test_relevel_merge_view.py`.
- **Merged rows that share an identity are marked.** When the merge window cuts one ion's readings in two, or a
  batch-level re-read lands on another row's identity, the final merged rows of that identity carry
  `dup_identity_of`, `dup_identity_gap_ppm` and `dup_identity_kind` (`same line` within half the width model's FWHM,
  `resolved` beyond it, `unknown width` without a model); the principal row is chosen by evidence (known-species
  lock, tier, files, score, m/z). Nothing is joined and no other column changes; the columns appear only when an
  identity is duplicated; `merge_gates.dup_identity` counts them ([docs/OUTPUTS.md](docs/OUTPUTS.md)). Tests:
  `tests/test_dup_identity_mark.py`.
- **The evidence top-up's memory guard judges memory the kernel cannot reclaim.** It read the cgroup's
  `memory.current`, which counts the page cache, so it could trip on cache and a run's extra files depended on the
  machine. It now sums memory.stat `anon`, `shmem`, `slab_unreclaimable`, `kernel_stack` and `pagetables`, falls
  back to `memory.current` minus `inactive_file`, then to `memory.current`, and records the figure used
  (`memory_basis`) in its record and its stop line. The stop rule is unchanged. Tests:
  `tests/test_topup_memory_basis.py`.
- **The trace-label order can follow the merge's vote.** Where several merged rows land on one trace,
  `collapse_trace_labels` ranks the merged row's file count first, which is not the vote's order (the `_vote`
  docstring said it was; it no longer does). `--trace-label-order vote` (`peaky batch`, `peaky pool`;
  `assign_batch.run(trace_label_order=)`) ranks by the vote's own ion keys, written on the merged row as `win_*`
  columns; `files` stays the default and leaves the merged ledger unchanged. `batch_summary.json` records the order
  asked for (`trace_label_order`) and the one that ran (`traces.trace_label_order`). Tests:
  `tests/test_trace_label_order.py`.
  When `vote` ran, `traces` also records where the `files` order would have kept another label:
  `n_label_differs`, `label_differs` (at most 200 `{trace_id, mz_trace, kept, files_order}`, ascending m/z) and
  `label_differs_truncated`; under `files` the record is unchanged.

The stage-off golden (`tests/fixtures/topup/golden_off/`) is re-cut by its cutter: the summary gains the keys above
and `evidence_levels.csv` the `merged_tier` column; `merged.golden.csv` is unchanged.

### Added

- **The level map, and reviews opened to the whole scale with structured evidence** (`levels/levelmap.py`, new;
  `data/levels/evidence_kinds.toml`, new; `reporting/reviews` 1.1.0; the review commands; the answer schema
  `data/universe/review.schema.json`; docs/EVIDENCE_LEVELS.md §1.0.1 and §7.5). One map says, for every code of the
  scale, how a row reaches it: by which automatic rule (the short name, its section and the level options that
  change it, `levelmap.AUTOMATIC`) and by a review citing which kinds of evidence (`peaky levels map [--format
  md|json] [--evidence-kinds FILE]`). The evidence kinds are data: twelve shipped kinds (an authentic standard, a
  single structure by enumeration, an introduced compound, an orthogonal property, own and public reference spectra,
  diagnostic fragments, a class neutral loss, a labile-hydrogen count, a curated list name, a homologue series,
  `other`), each with what it shows and the fields a citation must carry (always `ref`), and for each of the five
  codes no automatic rule assigns (1, 2a, 2b, 3a, 3d) the evidence sets a review must cover. A study's override file
  (`--evidence-kinds FILE` or `$PEAKY_EVIDENCE_KINDS`) may add kinds and sets and replace a level's sets, never the
  meaning of a shipped kind; a bad table is refused with one message naming every problem; the merged table is
  recorded by its canonical text and sha256. A review may now give any code of the scale: a code no rule assigns
  needs `evidence` covering one of its sets, an emitted code takes optional evidence checked the same way; every new
  review stores `evidence_kinds_sha256`. `peaky review add` gains repeatable `--evidence
  KIND:REF[:FIELD=VALUE...][:note=TEXT]` and `--evidence-json FILE`; `show` / `export` gain `--all-rows` and the
  columns `level_source`, `review_evidence`, `reviewer_kind`, `reviewer_id`. A review the current table no longer
  admits shows as `stale (evidence kinds changed)` and is not applied. No automatic rule, run output or emitted code
  changes; a run without reviews reports what it reported before, and every stored review applies as before. Tests:
  `tests/test_level_map.py`, `tests/test_review_log.py`.
  The table is refused with one message for any wrong type, a missing, directory, non-UTF-8 or non-TOML file, a
  label with a control character, a set already present, an empty set or `any_of`, or a shipped kind's `needs`
  reduced; every command exits with that message. Its canonical text sorts kinds, needs and sets (file order never
  moves the sha256); a blank `$PEAKY_EVIDENCE_KINDS` is ignored. The table is read only for a review that needs it
  (a review-only code, or a citation), so a broken override fails only those commands; `export` records the sha256,
  or null and `evidence_kinds_error`. `reviewed_level` must be a string; the two stamp fields are set by `add`
  alone; free-form evidence on an emitted code is accepted and stored as given (shown as `free-form (<n> items)`);
  a repeated citation is stored once; `--all-rows` keeps the run's row order. Only an admissible record supersedes
  another; a record that is not admissible reads `stale (evidence kinds changed)` (stamped with another table) or
  `inadmissible record: <reason>`. `review packet` carries `review_route` (the evidence sets, the kinds, the
  table's sha256 and override). The level map names the automatic rules completely: every rule of a code with the
  sections that define it (checked by number and heading text), the options acting on the code's own rule, and the
  pinning options (`row_open`, `own_line_open`, `br_own_line_open`, `hc0_g6`, `hc0_routes`, `hc0_rownull`,
  `hc0_vk`, `hc0_step1`) once for every code from 2c to 4c and 5a. The answer schema is titled plainly, takes a
  string level and free-form evidence on the emitted codes.

- **Optional merge of the predicted isotope lines one picked peak holds, OFF by default** (`io.local_scoring`
  `unresolved_groups` / `merge_lines`, `io_mascope.set_iso_merge`, `PassConfig.iso_merge`, CLI `--iso-merge` on
  assign, batch and pool). Sub-lines of one nominal mass offset that the run's width model cannot separate (81Br /
  37Cl, 13C2 / 18O, 13C / 15N) are scored as one line at the apex of their summed profile (apex m/z, apex height as
  the share; for an area read a stated approximation) instead of each being matched alone to the one merged peak and
  charged as absent. Without a width model the merge reads an Orbitrap at R 240 000 at m/z 200. The merge acts only
  with the local scorer: with `PEAKY_LOCAL_SCORING=0` the run warns and nothing is merged. The scorer's rows carry
  `iso_merged_labels`; the per-file stats record `iso_merge`. Off, every predicted line is matched on its own, as
  before. Recommended setting: on for Orbitrap-class runs; off for TOF-class runs, where in a field comparison the
  merge did not improve how the isotope lines attached to their peaks.

- **Two optional readings of an absent predicted isotope line, each OFF by default** (`io.local_scoring`,
  `io_mascope`, `assign`, `PassConfig.iso_absence_pdet` / `PassConfig.iso_absence_reagent_line`, CLI
  `--iso-absence-pdet on` / `--iso-absence-reagent-line on` on assign, batch and pool). (a) On an Orbitrap-class run a
  line the fit charges as absent (pr x S/N0 >= 3) keeps its 0.3 but weighs pr x p_det(S), S = natural share x the
  M0's S/N, p_det = 1 / (1 + (5.9 / S)^8.1), an Orbitrap detection curve measured on isolated lines; a weight can only
  fall and is unchanged to 1e-5 at S >= 24. (b) On a TOF-class run with a width model, the reagent's own
  heavy-halogen line (81Br of [M+Br]- on a Br-free neutral, 37Cl of [M+Cl]- likewise; the label alone, never a
  composite) with no matched peak is left out of the score when the fit charges it and a picked peak no line of the
  envelope matched (an over-tall one in the line's own window included), at least as tall as the line's predicted
  height, lies within 1 FWHM; under `--iso-merge` a merged line counts only when that heavy-isotope member carries
  >= 0.90 of its members' share. A neutral's own halogen line is never left out. The scorer's rows carry
  `iso_pdet_weight` / `iso_reagent_line_left_out`, `iso_reagent_line_peak_id` and `iso_reagent_line_share`; the
  per-file stats record `iso_absence_pdet` / `iso_absence_reagent_line` when on ("not applied" on the other class, with every
  reason that applies, e.g. "the run has no width model"), with per-file counts of the distinct lines each touched
  (`n_applied`, `n_below_half`; `n_examined`, `n_relieved`). Both act on the base's final reading: a TOF floor
  decision is taken at the base's weights, so neither changes which peak any line matches; (b) examines that matching
  and the merged-line share reads the members' natural shares as predicted. Off, the scorer and the run output are
  byte-identical to before. Neither reading reports a line or an element as confirmed. Recommended setting: the
  reagent-line reading on for TOF-class runs; the detection-weighted reading off.

- **A urea cluster settled by its [M+H]+ partner; level option `cluster_partner`, OFF by default**
  (`levels/clusterpartner.py`, new; `naming` 1.0.16; `levels/split`, `levels/decide`, `levels/source`, `calfile`, the
  CLI help and `scripts/level_ledger.py`). On the plain urea profile of an Orbitrap-class run a committed urea cluster
  M [M+(CH4N2O)H]+ whose split is open only between the cluster and the covalent Y = M+CH4N2O [M+H]+ reading is
  settled (its split pinned) when the [M+H]+ row of M reads 4b or better without this pair (rule off, the pair's
  route fact taken off the [M+H]+ row) and does not rest on this pair otherwise, the two time series correlate (r >=
  `cluster_partner_min_r`, default 0.9, over >= `cluster_partner_min_points`, default 30, shared spectra;
  `cluster_partner_r` = `cm` (default: the common trend removed, as the route facts read it) or `raw` (log heights,
  kept for comparison: it reads a pair that only shares the run's common trend as correlated); the cell names which
  r), the cluster passes its own tests (no batch isotope or label veto, no contradicting or missing testable own
  line), no third decomposition is left, and the covalent reading has no evidence of its own (no committed Y [M+H]+
  row, no committed row of Y on another adduct correlating with this ion; conservative: a covalent row counts even
  where it is itself rejected, so it only withholds a settle). Presence in the same files alone never settles. THE SETTLE IS AN OVERLAY: the source is levelled as with the rule off and a candidate is applied after
  the internal pass has converged, so nothing upstream reads a settled cluster (no anchor, series exclusion,
  other-source partner token or vote) and every row the rule does not settle equals the rule-off record in every
  column. A candidate settles only where the open split is the row's only hold in the pass; a row held otherwise
  (competitors left, rejected -- `below` among them --, untestable, the engine-confidence ceiling, a reagent
  identity, an ion-only reading) keeps its record and reads `not settled (held by <the pass's reason>): ...`. The
  settled cluster is levelled as any pinned split (no new fact kind): 4b; 4a with a fact of its own; 3c by the name
  rule; 2c by the one-structure rule, so a one-structure formula can read 2c (the urea cluster of CH2O2 with its own
  13C line and a correlated partner: 4c -> 2c); its `split_how` names the partner. The correlation that
  settled the split counts once: a route fact of the settled row through the same pair is no positive fact of that
  row (kept as the tag `route fact not counted ...`), so without an own in-band line or another fact the row is 4b,
  not 4a. An r is printed with as many decimals as it takes to stand on the same side of the bar as r (never `r
  0.900 below 0.9`). With the option on the record gains the column `cluster_partner` (after `split_how`): the
  verdict, the reason, the partner ion, its level, r, points and co-files on every urea-cluster row ('not reached
  (...)' where the split was decided before the rule; on a TOF run or a composite profile `out of scope (...)` with
  why), empty elsewhere. The partner level comes from one reduced rule-off decision on the same prepared source
  (about twice the decision time when on; nothing extra when off), so neither a settled cluster nor the pair's own
  correlation feeds its partner. [M+NH4]+ and every other reagent's cluster (nitrate, bromide) stay out of scope.
  Bad option values are refused by the one option table (`naming.LEVEL_OPTION_VALUES`, whose rows may now be ranges,
  `naming.OptionRange`: `cluster_partner_min_r` an ASCII number in (0, 1], `cluster_partner_min_points` an integer
  from 3 to 1000000), every problem named in one message (`naming.options`, the CLI exits `[level-options] ...`,
  `relevel --names-only` raises); the four keys are recorded with the other level options (the stage-off top-up golden summary gains
  exactly them). `relevel --names-only` keeps the run's splits: it refuses `cluster_partner=on` and any partner
  option that differs from the run's recorded one. Off, the evidence table and the level ledger are byte for byte
  the ones before. Not the retired `cluster_split` key, which no rule reads. Tests:
  `tests/test_levels_cluster_partner.py` (settle; low r; too few points; partner at 4c; a partner resting on the
  pair; a third decomposition; a Cl2 cluster missing its testable 2x37Cl line; a pinned ion-only partner at 4c; a
  nitrate X.NO3- / X+HNO3 [M-H]- pair untouched; off == base on synthetic and fixture runs; refused values,
  non-ASCII digits included; engine and script agree; the pair route fact split; a settled row with only its pair
  route fact at 4b, with an own 13C or 37Cl line at 4a, with a route fact through another partner at 4a; a route
  fact on an unsettled row unchanged; the route fact on both rows of the pair; a vetoed cluster is not settled; the
  common-trend-removed r and its default; settling two clusters with other-source partners moves no other row (a
  CH2 neighbour keeps its competitor at 5a); on a mixed source and on the urea fixture every unsettled row equals
  the rule-off record in every column; held by below / untestable / a competitor / the ceiling / an ion-only reading
  is not settled; the printed r against the bar, r just below and exactly at the bar; a covalent reading committed
  as its own row or with a correlated partner of its own is not settled; a TOF run and a composite profile say they
  are out of scope; a names-only relevel refuses to change a recorded partner option; the numeric options refused and accepted by
  the one table; a cluster the rule refused whose split the MS2 release pins, through `levels.source.level_source`). The rests test matches this
  pair's ion and route clause on a token boundary only (H2O2's partner does not rest on CH2O2's cluster ion); its
  series-exclusion rest and its ion rest are conservative (any anchor of the exclusion; a fact naming the same M's
  urea cluster on another source). With `cluster_partner_r=cm` the common trend must be taken over at least 10 ions
  (`CM_MIN_IONS`), else r reads `n/a (too few ions for the common trend: ...)` and the row does not settle (with two
  ions the trend is their mean and r is -1 for any pair). A settled row with no testable own line says so in
  `cluster_partner`; a 4b row whose pair route fact was not counted says in `would_lift` that it cannot lift it; a
  row the rule did not settle whose split the MS2 reagent release pins afterwards gets `[pinned later by the MS2
  release]`.

- **Level option `label_alone_4b`: the 15N label alone reads 4b** (`levels/naming` 1.0.14; default `off`). With
  `--level-options label_alone_4b=on` a pinned reading whose only 4a fact is the 15N label (the ion carries the
  labelled reagent's ^N on the labelled channel) reads 4b: the label still pins the neutral / adduct split
  (`split_how` unchanged) and is no positive fact. `positive_fact` is empty, the evidence reads `positive fact: none
  (15N label alone: the label pins the split; no other positive fact)` and the tags carry `15N label alone: no 4a fact
  (...)` (tag kind `15N label alone`); neither text names a level, since on an Orbitrap with a universe such a row
  can still be named to 3c on its 4b base. Its would-lift on an Orbitrap (`decide.ORBI_4A_LIFT_LABEL_ALONE`,
  `decide.orbi_4a_lift`) offers the 4a facts without the label, which counts only beside another fact. A reading
  with any other 4a fact (an own in-band isotope line of the neutral's elements, a route, the same-air partner) is
  unchanged, as is every reading whose label does not pin (the rule reads the ion's label pin, not the adduct's
  text). 2c and decide's own 3c build on 4a, so a label-alone row reads 4b there too. One level definition per run:
  the internal pass's 4a and the TOF `listed` anchor read the same facts as the final level (`posfact_level`), so a
  label-alone pair is no in-pass 4a and no TOF `listed` anchor (the label still pins its split); route, ladder and
  Orbitrap `listed` anchors read no positive fact and are unchanged, so such a pair still makes partner tokens for
  other sources through them. An O
  isotope line of a labelled adduct whose reagent brings O to the ion (`[M+^NO3]-`: three O;
  `decide.reagent_brings_o`) is no other 4a fact under the option: label + such a line reads as the label alone, its
  evidence naming the line as not counted (`decide.LABEL_ALONE_FACT_O`; tag kind `reagent O line not counted`; its would-lift
  offers an own in-band isotope line other than such an O line, `decide.ORBI_4A_LIFT_LABEL_ALONE_O`). The
  MS2 step (`levels.ms2` 0.4.7) honours the option: an MS2 reagent release is another 4a fact (`ms2.release_pairs`,
  read by the decision first, so a label + release reading is unchanged in every column), and MS2 precedence over a
  5a whose only 4a fact is the label does not count it (the row reads 4b with the label-alone tag and a would-lift
  without the label, `ms2.LIFT_4B_MS2_LABEL_ALONE`).
  Like the other level options the value is recorded in `batch_summary.json["level_options"]` (the stage-off top-up
  golden gains the key at its default) and a value other than `off` / `on` is refused by its row of the one table
  (`naming.LEVEL_OPTION_VALUES`); `relevel --names-only` refuses a value other than the run's, since the option moves
  levels, not names (`calfile` 0.3.12). `levels.decide` (`inpass`, `relevel`, `records`), `levels.naming.apply` (the
  would-lift of a re-named label-alone row) and `scripts/level_ledger.py` apply it alike. Off is byte-identical to no
  option. Tests: `tests/test_levels_label_alone.py` (synthetic sources: label alone, label + own 13C line, label +
  route, no label, a mixed source, a ^N adduct whose label does not pin, a single-structure 2c and a cited 3c
  label-alone row, the would-lift, a label-alone row named to 3c, the names-only refusal, off == default, bad
  values, a label-alone 5a alike in every column, label + an O line, the in-pass level and the TOF listed anchor,
  and the MS2 step: precedence, release, both, a cited row under rule=legacy, also through the real `levels.source.level_source`; the would-lift of a row whose reagent O line was not counted; the level fixtures: off == default, on moves label-alone rows of the labelled fixture and only those, and
  the script agrees). `ms2.apply` called without `label_alone` (a record levelled without it) reads the same rule off
  the row's positive fact, the O-line exception included (`ms2._label_alone_of_record`); the not-counted text names
  the O line(s) only (`decide.reagent_o_lines`: `18O|37Cl` -> `18O`); a bad value is refused by `relevel` (also
  `--names-only`) with the one option table's message (`CalibrationError`, `naming.LEVEL_OPTION_VALUES`), and the
  value is recorded normalised (`ON`, ` on ` ->
  `on`; `naming.options`).

- **Two commit-stage switches, both OFF by default (off: the ledger is unchanged).** The run's records do change:
  `run_manifest.json`'s `config` block (`peaky/reporting/provenance.py`, `asdict(cfg)`) and the legacy `L1:` run
  key derived from it (`peaky/reporting/run_identity.py`, `legacy_key`) gain `iso_child_owner` and `stable_ties`
  (both false) in a run with the switches off too, so a byte compare of an off run against the earlier code has to
  drop these two keys.
  `PassConfig.iso_child_owner` (`--iso-child-owner` on assign, batch and pool): commit_winners attaches an
  arbitration winner's isotope lines only where the parent peak holds that winner's ion formula (compared by parsed
  element counts, a caret isotope kept as its own element, and the charge sign, so one ion spelt two ways matches; a
  children table without the winner's ion reads it from the winners); a line attached in one commit_winners call
  keeps its first parent, and lines are taken best parent eff_score first. Off, any M0 on the parent peak takes
  them, so a winner the commit gates refused could hand its lines, and a displacement, to another formula on that
  peak. Limits: it guards commit_winners' children loop only, and the kept-line set lives for one call, not one
  pass: pass 3 calls commit_winners once per family and once per halogen set, and the ledger moves an already
  attached line to a new parent without a word, so a line can still move between families within pass 3 and
  between passes; within a call, a line that keeps its own M0 against a parent with the lower ion_score is not
  marked kept, so a parent with a lower eff_score but a higher ion_score can still displace it (as before the
  switch); the other attaching routes (the residual isotope-pair pass, the director routes, siloxane, acid
  clusters, cleanup, postprocess) are not covered; a parent's own `isotopologues` list still names every line
  scored for it.
  `PassConfig.stable_ties` (`--stable-ties`): the eff_score sorts of arbitration (and its 13C-alias re-sort) and of
  commit_winners are stable, so exactly tied readings keep their input order. Off, the order among exact ties is the
  installed pandas / numpy quicksort's, which can reorder exactly tied rows even in small groups, so two
  environments can label a tied peak differently. Limits: it covers those three eff_score sorts in
  `passes/core.py` only; two ion_score sorts keep the default sort: the candidate order of
  `cleanup.recover_isotope_gated` and the base-line pick of `reflists.rescue_unexplained_by_reflist`. Both switches
  are recorded in the run manifest's config block, and in a single-file run's stats only when on. Tests:
  `tests/test_iso_child_owner.py` (with the whole-cluster halogen route's commit: a refused winner's lines go to no
  other ion on the switch), `tests/test_arbitrate_ties.py`; the sweep, 37Cl-route and displacement cases also run
  with `iso_child_owner` on.
  Each switch, when on, also leaves counts in the single-file run's stats (no key with the switch off):
  `iso_child_owner_counts` (the isotope children commit_winners did not attach, by first reason:
  `already_taken`, `parent_not_m0`, `not_own_ion`, `no_ion_parent_not_committed`; summed over the file's calls,
  and per call in commit_winners' summary) and `stable_ties_counts` (rows in an exact eff_score tie, per sort:
  `arbitrate` and `arbitrate_c13_resort` within one peak, `commit_order` over a call's winners, and their sum
  `tied_rows`); the counting reads the sorted frames and decides nothing.

- **An S1 `[M-H]-` route on a nitrate run (reduced sulfur first), admitted on its own 34S line** (`contexts` 0.9.0,
  `passes` 0.14.7). `ambient-air` declares a new isotope-gated pass-3 family, `organosulfur_34s_anion`: S1 at any O
  (the grid's O box, O0-30, N as the grid's), enumerated on `[M-H]-` alone (scoring still reads every run channel, so the same
  neutral can win as its `[M+NO3]-` cluster at a second partnered peak, on that ion's own 34S line). Pass 1 grids
  CHO(N) only, `organosulfate` admits S1 at O3-6 and `organosulfur` takes positive channels only, so a deprotonated reduced-S neutral (S1 at O0-2)
  had no route but a series step from an S anchor. The box is not reduced sulfur only: S1 at O >= 7 also
  reads nitrooxy-organosulfates (with N) and organosulfates beyond `organosulfate`'s O6, on what `organosulfate` and the
  other families left. The family reads only target peaks with a picked partner at the
  34S offset and commits a winner only where the ion's own 34S line is seen at its S1 count (`satellites.own_line`,
  as for the positive sources' gated families); it has no untestable hold, so a reading whose 34S line is predicted
  under the testable level is refused. The two gates read different bands: a partner at 7 % of the parent passes
  the target gate (0.5-2x the S1 prediction) and fails the winner gate (it fits S2 better than S1). It runs only where the run's own analyte channels (`cfg.run_adducts`) hold
  `[M+NO3]-` or `[M+^NO3]-` and the own line can be read (Orbitrap-class, not the trace sample; new
  `contexts.family_run_channels`, `directors._gated_family_runs`); off such a run it is neither held nor claimed, so
  a bromide or iodide run of the context and every TOF run read as before, and `degeneracy.opened_families` (0.2.3)
  names a declared family with run channels only through a committed row of it. It claims last, after `organosulfate`
  and every other family, and only unexplained peaks: that covers the winner's peak, not its 34S partner. A partner
  line base had committed as an M0 of its own (at +1.995796 within the own-line window, at the 34S ratio) is taken
  over as the winner's 34S isotopologue through the shared child-displacement rule (`core.commit_winners`) when its
  own reading is Good or Low, unlocked, with an ion score not above the winner's; it stays an M0 when it is High,
  locked or scores above the winner. Known degeneracy, beside the 37Cl one of the positive sources: C5 - N3O
  (+1.995863 Da) is 0.067 mDa from the 34S offset, inside the 1 ppm window above m/z 67, so the C5-for-N3O analogue of an
  ion carrying >= 3 N and >= 1 O sits at that ion's 34S position (ambient air budgets N <= 3); the ratio band and the
  count test refuse most such pairs, the rest is a known limit. It opens no element space and leaves the pass-1
  grid and the context budget unchanged. Tests: `tests/test_reduced_s_nitrate.py`.

- **Whole-cluster halogen read (HC0), its routes and the rules that read it; every new rule ships OFF**
  (`halclusters` 1.2.2, new; `levels/hc0` 2.0.2; `assign_batch` 0.20.12, `pipeline` 0.7.4, `tiers` 0.12.0,
  `plausibility` 0.7.1, `contexts` 0.8.0, `degeneracy` 0.2.2, `replay` 0.6.6, `timeseries` 0.5.4, `naming` 1.0.5,
  `source` 0.10.3, `levels/context` 0.3.4, `calfile` 0.3.6, `topup` 0.3.3;
  [docs/HALOGEN_CLUSTERS.md](docs/HALOGEN_CLUSTERS.md)).
  This is step 1 of the build: every rule is in place at its commit default. A default flips only after the rule's
  own truth check passes, and each flip cites that report's sha256. Orbitrap-class batches only; on a TOF and a
  trace-first sample nothing new runs or is written.
  - **HC0** (`batch/halclusters.py`, stage S1). Every bright line of a batch is read on its whole blended M+2 / M+4 / M+6
    cluster against 162 halogen / S / Si hypotheses in three states. The clusters are blended from the pre-registered
    model's fine structure, ported into halclusters (`MODEL_ISO`: its isotope masses, pruning 1e-10 per element path and
    1e-11 per component), not from `iso_checks.fine_structure`, whose 1e-5 per-component cut empties whole M+6 clusters
    so the M+6 term was never read (writer 1.1.0, `hc0_version`; code equivalence with the pre-registered writer: the
    14 lines of the writer trace reproduce its decoy calls; `iso_checks` unchanged). From 1.2.0 the ion mass is summed
    as the model sums it and every blend equals the model's bit for bit. The read gives per-line element calls, inline
    decoy nulls by offset class (`n_null`), the pre-registered classes SP2 and V4 (the latter only on a profile with a
    `neutral_pair`), and the Br+Cl whole-cluster targets dispatched to every worker.
  - **Interface `hc0-level/3`** (a superset of `/2`; S3b writes it before the levels with a `run_token`, and S6 stamps
    the run key after the run is recorded). New fields: `route_null`, `row_null` (the A-class map, the R-class map and
    R-tw per element), `row_null_reading`, `row_null_basis`, `reference`, `switches`; the per-line `n_null`, `sp2`,
    `v4_partner`, `associated_with`; and the row evidence's `routes`. New records: `tables/hc0_detail.csv`,
    `hc0_row_detail.csv`, `hc0_pairs.csv`, `hc0_null_detail.csv`, `envelope_record.csv`, and the
    `batch_summary.json["halclusters"]` key.
  - **In-run levels.** The levels read the run's own in-run table (`levels.hc0.load_in_run`), and `peaky relevel`
    records the sha256 of a run-dir table too. `halclusters.G6_PASSED` is empty, so an in-run sidecar reads `g6 = not
    run` and, under `hc0_g6 = require`, opens nothing.
    An in-run table in the run's own `tables/` that cannot be keyed to its run (no `run_manifest.json` and no
    `run_identity.json`, so S6 left it unstamped) or that was never stamped loads refused with that reason and opens
    nothing, so `peaky relevel` of such a run levels it as without a table; a table keyed to another run is still an
    error, and so is an unstamped in-run sidecar handed by `--hc0-table` from another directory. The relevel record
    `relevel.hc0` carries `path`, the sidecar's own `builder`, `from` (`--hc0-table` | `run dir`), `sha256` and
    `refused`: the load refusal of the table the levels loaded (its reason; `null` when it loaded; the table is loaded
    once, by the levels); `"not read (names-only)"` from `relevel --names-only`, which loads no HC0 table, and
    `"not read (the levels stopped before the HC0 step)"` when the levels never reached it.
    `g6 = passed` also needs a route basis that holds a carried reference set: a run whose SP2 / V4 / A-class nulls
    stand on its own trials only (no `PEAKY_HC0_REFERENCE`, basis `own`) writes `g6 = refused: no reference set` once
    its `(version, switches)` entry exists, and opens nothing.
  - **The `python -m peaky.batch.halclusters` entry points.** `retro` writes the tables of a finished run; it
    builds and stamps them in the run's recorded switch state (`batch_summary.halclusters.switches`; `--declared` for a
    run that recorded none) and refuses when the live state differs, and it refuses a run with time slices (any of
    `selection.rule` / `selection.brightness` `n_virtual_samples`, `selection.slices` `n_slices` / `n_files_sliced`
    above zero, or the top-level `selection.n_virtual_samples`; from 1.2.1 a slice record that is not an object, or
    a count that is not a non-negative integer, is refused as garbled: a count is an int >= 0, a string of ASCII
    digits after strip or an integral float >= 0, and a bool, `''`, 0.5, -1, inf, nan, other text or a non-ASCII
    digit is not one). The recorded, declared (`--declared` or `declared=`) and live (`live=`) states follow one
    rule: the four switch keys, each `'0'` / `'1'` (ints normalised, bools refused), else `HC0Error`, also for a state
    that is not a mapping (from 1.2.2 a list or tuple of (name, value) pairs too) and, from 1.2.1, a recorded `{}` or
    `null`; from 1.2.2 a `halclusters` block that is neither absent, null nor an object is refused as garbled. The
    tables are stamped from the run's state. `reference` builds REF from written tables and REF2 from run ledgers,
    refusing a set whose recorded switch state differs from the declared one; every reference carries
    `model_generation`, and a reference without it (every 1.0.0 build) or of another generation is refused at load;
    from 1.2.2 so is a file that is not valid JSON, not an object or whose `sets` is not a list of objects. From 1.2.1
    every batch (TOF and trace-first included) refuses such a `PEAKY_HC0_REFERENCE` at its start
    (`halclusters.check_reference`, called by `check_switches`), so a stale exported `PEAKY_HC0_REFERENCE` stops any
    run; from 1.2.2 the run-start check refuses with `HC0Error` a file that cannot be read, is not JSON, is not an
    object, has a `sets` that is not a list of objects or another or no model generation, and any `OSError`,
    `ValueError`, `KeyError` or `TypeError` raised while reading a set (for example a set without a name). Content
    read without one of those errors is not validated further: a malformed set may be read as given or fail later
    with another error; references are written by the reference builder. A file nested too deep for the JSON reader
    raises `RecursionError`.
  - **R1, routes** (level option `hc0_routes`, default `off`). SP2 (Cl or Br) and V4 (Cl only) open at a route null
    ub95 <= 1e-3. Otherwise the weak route opens Cl, S or Si at the selected reading's bound <= 0.01. Br never opens on
    the weak route. Off, a `/3` table is read by the `/2` logic.
    The associated-line refusal applies with routes off too: a line with `associated_with` opens nothing on any table
    that carries the column.
  - **The weak route's reading** (level option `hc0_rownull` = `a_class` | `r_class` | `r_tw`; default `a_class`,
    `levels.hc0.ROW_NULL_READING_DEFAULT`). `a_class` counts all lines' line-level decoy rate by offset class, from
    the pattern alone. `r_class` and `r_tw` count carrying lines, by class and trial-weighted, and are refused on a
    switch mismatch with a carried reference set. `a_class` was named after the `r_class` and `r_tw` values had been
    seen. The reading decides only a monochlorinated `[M+H]+` line, a dichlorinated `[M+^NO3]-` cluster and a
    dichlorinated urea cluster in a urea zero-air run. No S-carrying or Si-carrying row changes level under any
    reading, and a test (`levels.hc0.ladder_s_si_changes`) asserts it.
  - **VK, the Van Krevelen exemption** (env `PEAKY_HC0_VK`, default `0`; level option `hc0_vk`, default `off`). The
    (H+X)/C upper bound of the context filter is not applied to a formula whose own HC0 set opens its (Br, Cl). The
    set is fixed at the construction of a fresh `EnumerationSpace` and is never set on a shared space.
  - **R2, step 1 reads the HC0 set** (level option `hc0_step1`, default `off`). On an opened row whose line pins a
    separable halogen set, step 1 excludes every competitor whose ion carries another (Br, Cl). Isoline and same-set
    competitors stay.
  - **The whole-cluster route.** The `halogen_cluster` family is inserted at run time for dispatched targets only and
    commits an ordinary row. Its `alternatives` carry `hc0_status`. Its twin, gated and own-line reads take the
    batch's HC0 target pass, and the mixed Br/Cl blanket is skipped for this family only.
  - **F3.** A reading refused by the heteroatom-type rule stays listed and is noted "removed by the heteroatom-type
    rule, not by data". It is never tied.
  - **R3** (env `PEAKY_HC0_TIER`, default `0`). Only the mono-isotopic P / I tier rule yields to a whole-cluster target
    pass with no alternative left, and the rule fails closed. No other gate changes.
  - **R4, the associated-line test** (env `PEAKY_HC0_ASSOC`, default `0`). On, a target is associated with a kept
    parent at +HBr / +HCl / +Br2 when r(log h) >= 0.9 and the height ratio's IQR lies within +-25 % of its median.
    These thresholds were set after seeing the data, not pre-registered. An associated target is recorded and not
    dispatched. Off, any target with a co-present parent at those losses is held, with no row.
  - **The replay state** records the HC0 worker state when a target existed before the associated-line test.
  - **P, the pool isotopologue gate** (env `PEAKY_POOL_GATE_AREA`, default `1`). A pooled run keeps a float32 area
    store for the merged-ledger isotopologue gate, guarded by length and fingerprint. The store is taken whenever the
    series has areas: the loader reads no roster column (a pooled series carries no `instrument_type`, so the first
    build never made it on a real pool). The run keeps it when `cfg.instrument_class` is Orbitrap (the width model's
    measured class; a TOF roster wins; the roster is the fallback when no width model is measured), taking the
    fingerprint then, and releases it at its class step for any other class, or when no series is handed with it (a
    direct `assign_batch.run` caller): no fingerprint, no gate, outputs byte-identical.
    a4 judges a candidate on an M+4 blend's main component. a5 limits the 15N-label exemption to N lines.
  - **The stamp rule.** Every selection-feeding merge (cover, residual, every top-up round) stamps the pre-strip
    ledger, and one post-strip stamp follows the last selection stage, so P changes no selection.
  - **New level options** in `naming.LEVEL_OPTIONS_DEFAULT` and the `--level-options` help: `hc0_routes`, `hc0_vk`,
    `hc0_step1`, `hc0_rownull`. The top-up golden is re-cut for the added keys only, and its summary for the writer
    version string only (1.1.0, then 1.2.0, then 1.2.1, then 1.2.2).
    Every run and every relevel now writes `level_options` with ten keys, so a relevel of a run written before them
    makes every stored review of it stale (`reviews.SEEN_KEYS` includes `level_options`) although no level moved,
    until the review is recorded again: the same effect as the `rule` key.
  - **The env switch values.** `PEAKY_HC0_VK`, `PEAKY_HC0_TIER`, `PEAKY_HC0_ASSOC` and `PEAKY_POOL_GATE_AREA` take
    `0` or `1`; unset or empty is the module default. Any other value is refused once at run start, before any work,
    with one message naming the variable and the allowed values (`halclusters.check_switches`, first in
    `assign_batch.run`, `pipeline.run_batch` and `pipeline.run_pooled_batches`). S1's skip and error records never raise on such a value.
  - **Memory.** S1's extraction streams: one counting pass, then one pass per block of lines holding at most
    `halclusters.PARTNER_BLOCK` band partner peaks, each spectrum read over the block's reach only, over a spectrum
    order built by a counting sort (one row position per row is the only per-row array). `build_table` keeps full
    reads only for the lines a later stage reads (the `slim()` set); every other line keeps its own heights for the
    child map and the associated lines. `unit_lines` sums in row steps, and `Parent.stat` / `comp` read only the
    spectra holding a partner. The pool's area store is released right after the post-strip stamp, for the run and
    its caller alike, and the gate's `_Series` holds a column its frame does not carry as one broadcast constant.
    Each top-up round records every guard reading, follow-ups included, and where the guard stopped it. No output
    changes: tables, reads, strips and picks are byte-identical.
    `tables/evidence_topup.csv` keeps `n_files_obs_after` an integer column (blank, not `1.0`, beside a row the
    levels left without a level).

- **The evidence top-up stage: each merged line gets the files its evidence-level test needs** (`topup` 0.2.0,
  `assign_batch` 0.20.1, `pipeline` 0.7.0; `peaky pool --evidence-topup` (on by default), `peaky batch
  --evidence-topup` (off by default), `--evidence-topup-tof`). A pool's presence cover can read a line in two files
  while the pool series holds it in a hundred; the targeted residual and episode picks search only their own units, so
  such a line keeps a competitor no isotope test can remove (the per-file tests need `levels.context.NMIN_FILES`
  testable files) and sits at 5a. After the residual stage, a line whose test is short of files is searched,
  targeted, in the pool files where THAT line is brightest, in descending order of its own stamped S/N, until the
  test has its files or no further pool file holds it (no file budget); rounds of plan, assign and re-merge until no
  short line has a file left. "Short" is the frozen level test run before the levels: the levels' own run context
  (`build_run_context` + `efficiency` on the current merge views), the committed reading and the competitors
  `competitors.build_candidates` enumerates, each file judged by `lines.eval_candidate` (read files on their merge
  view, unread files on their series peak list); the differences (isoline competitors, the batch checks' vetoes, roles
  in an unread file) are listed in `batch/topup.py`. Picks are grouped per file (one targeted run serves every line
  that picked it); a targeted file already run is re-run on its new targets only and spliced (its old merge-scope
  rows stand). A crash guard projects the run's peak at the levels (the cgroup's memory.current, the held per-file
  frames and the levels' per-file and series parts) and stops the stage with a WARNING above 0.92 x the tightest
  cgroup limit. Records: `tables/evidence_topup.csv` (per line: state before, files added `sid:S/N:new|rerun:round`,
  state after, stop `reached` / `exhausted` / `unmerged` / `memory_guard`, and the post-level audit `level_after`,
  `competitors_left_after`), `batch_summary.json['selection']['evidence_topup']`, `n_files_by_stage['topup']`,
  `tables/selected_samples.csv` role `topup` with `topup_lines` (a re-run file keeps its row and gains its lines),
  the run log. Skipped (and recorded) on a trace-first run, without the residual stage, a stamped series or a width
  model, and on a TOF unless `--evidence-topup-tof` and a fitted axis. `--no-evidence-topup` gives the pool before
  the stage byte for byte (`tests/test_pool_evidence_topup.py`, golden `tests/fixtures/topup/golden_off/` cut on the
  parent commit); a TOF pool under the default differs from it only by the skip record and two log lines.
  A pick that does not read its line (or reads it untestable) is followed up inside its round: the pair is re-counted
  on the files that read it and its next candidates run before the round's one re-merge (`rounds[].n_followups`,
  `n_failed_reads`; per-round wall times under `wall`). The stage holds one series stamp at a time, checks the guard
  before each plan (the level context and the unread files' peak arrays) as well as before its files, and never
  fails a finished run: an error is logged as a WARNING, recorded as `stop_reason: error`, and the run goes on with
  the files folded so far. `tables/evidence_topup.csv` has a row for every line that was ever short (`round_short`);
  every re-run splice is recorded (`reruns`, per-file `topup_rerun`); top-up rows in `selected_samples.csv` carry
  `n_peaks`, `tic`, `datetime_utc` and `n_topup_lines`.

- **The pooled episode stage: `peaky pool` picks each group's short bright episodes as `peaky batch` does**
  (`sampling` 0.13.0, `assign_batch` 0.19.0, `pipeline` 0.6.0; docs/SAMPLING.md, "The pooled episode stage"). A
  pool assigned its presence cover and the residual stage's targeted picks only, so a short plume of one group was
  read in one or two files of the pool where the group's own batch, with its episode stage, picked the plume's peak
  file and neighbours. The stage now runs right after the pool's cover, before the first assignment: each group's
  rows get the batch's episode universe (`sampling.pool_episode_universe`, `--episode-scope group`, the default;
  `pool` / `both` add one universe over the whole pool, for an episode that crosses groups), and the picks follow the
  batch's rounds over every group's episodes (`select_episode_samples(group_of=, k_group_max=)`). `--episodes` /
  `--no-episodes`, `--k-episode-max` (the pool's total cap), `--k-episode-group-max` (per group), `--episode-scope`,
  `--episode-evidence` and `--episode-full-search` reach `peaky pool`; no cap by default (each group as its batch).
  The picks are listed in `tables/selected_samples.csv` (role `episode`, with their group), flagged `episode` on
  their per-file rows (by unit membership: the pool's trimmed series carries no peak ids), targeted as a batch's
  episode picks are (the units each newly holds plus its episodes' units; `--episode-full-search` runs them in full),
  and recorded in `batch_summary.json['selection']['episodes']` (`by_group`, `k_group_max`; each episode's `group`
  and `scope`, also columns of `tables/episodes.csv`) and the run log. `--no-episodes` gives the pool before the
  stage byte for byte (`tests/test_pool_episodes.py`, golden `tests/fixtures/episodes/golden_pool_base/` cut on the
  parent commit); `peaky batch` is unchanged (its goldens hold).
- **The local name universe** (`peaky universe build|verify|install|show|roles|diff`; `peaky/lists/universe/`). Source
  roles, `r2_extra`, `assign`, scopes and the licence fields are data in `peaky/data/universe/sources.toml`
  (reclassified with `--universe-roles FILE`, no rebuild; a file with `[meta] merge = false` is a complete roles set,
  used as written; `[rule] r2_one_extra` is read by no code: R2 counts at most one further compound per formula, whatever
  the key says); the built
  universe (CompTox list memberships joined to DSSTox, CPDat, MCM, NORMAN lists, the bundled snapshots, the registry,
  Mascope ports) lives only in the user data dir and is never committed. Completeness is recomputed at load from the
  roles in force.
- **Membership on every row**: `universe_version`, `universe_evaluable`, `universe_n`, `universe_lift`,
  `rule_3c_why`, `universe_name(_from)`, `universe_candidates`, `universe_r2`, `universe_lists`, `universe_coverage`,
  `rung_base`, `element_opened` in `tables/evidence_levels.csv` and the merged ledger; `peaky relevel` (not a batch or
  pool run) also writes `tables/list_membership.csv` (one 0/1 column per source).
- **Per-row element opening** from the run's own HC0 table (interface `hc0-level/2`, `levels/hc0.py`):
  nothing opens without a table keyed to the run; an opened row anchors nothing.
- **Reviews** (`peaky review add|show|export|packet`): one append-only store per `run_key` outside every run dir; a
  review may lift or lower the reported level; `rule_level` stays visible; stale reviews are never applied, and the
  newest review whose `seen` still matches applies (a newer stale one hides none; `reviews` 1.0.3).
- **`peaky run-key`**, `peaky relevel --universe / --universe-roles / --level-options / --hc0-table`, and `peaky relevel
  --names-only` (re-names a finished run from its `tables/evidence_levels.csv` alone; memory-light). A relevel
  reapplies the run's recorded roles and level options, copies `run_identity.json` and keeps `relevel_chain`.

- **The forced same-reagent lend of a calibration json: `--tier-calibration-force`** (`peaky relevel`, `peaky batch`,
  `peaky pool`; `calfile` 0.3.1, `assign_batch` 0.18.5, `pipeline` 0.5.2, `provenance` 0.1.7). A batch whose files
  cannot calibrate on their own core or on the batch's pooled core is lent a calibration json of another scan range
  of its own reagent only when the transfer check accepts the batch's own core scatter. A batch at another scan range
  of the same reagent can hold too few receiving core rows for the check to measure (fewer than its minimum rows and
  ions) while those rows sit inside the lent window; it then levels nothing. The flag lends the json's window all the
  same. It is explicit and recorded: `levels_calibration.file` reads `read_as: lent` with `forced: true`; its
  `transfer` record keeps the check's numbers beside `overridden: true`, the refusal's text (`verdict`), the conditions
  it failed (`failed`), `ratio_measured` and the content guard's record (`content_check`); the manifest records
  `force_flag: true` under `input.tier_calibration` and in the fingerprinted config (and under `relevel`). No default
  gate changes. The force applies to the same-reagent lent branch only (another scan range, or a json pooled over
  mixed scan ranges): a campaign json, a file that calibrates alone or on the batch's pool, a reagent / polarity /
  instrument-class mismatch and an unusable json are as without it, and a json of another reagent
  (`--tier-calibration-lent`) is never forced (its refusal says so). When no file needs the json the force is not
  applied: the record reads as without the flag apart from `force_flag`, and no FORCED line is logged.
  - The content guard (forced path only; it never runs without the flag). The force overrides the precision test,
    never the json's identity: a forced lend first checks the json's own core against its header
    (`calfile.content_failures` / `content_check`): (a) every core ion's charge sign is the json's polarity; (b) every
    core adduct is one its reagent profile forms (its channels, declared side and ion-only channels, and the
    unlabelled twin of a labelled channel); (d) every core row's ion is its neutral combined with its adduct, in
    elements and charge (peaky's own adduct grammar, `tiers._ion_counts` / `chemistry.ADDUCT_GROUPS`); (e) under an
    isotope-labelled reagent at least one core row sits on a labelled channel. A json of another reagent whose header,
    or whose core rows' signs and adduct labels, were rewritten is refused, and so is an unlabelled-reagent core (or a
    deprotonation-only core) relabelled as the labelled reagent. Check (e) also refuses a genuine labelled-reagent
    json whose core holds no labelled row (a low scan range where the labelled cluster channel is out of reach): the
    content cannot tell it from a relabelled one, so it is not forced. The record (`content_check`) holds the verdict,
    the checks failed, the core size, the formula-consistent rows, the labelled rows and their fraction, and (c) the
    receiver overlap: the json's core (neutral, adduct) rows found among the receiving files' Assigned readings, out of
    the core size -- recorded only, never a gate.
  - The flatness WARNING (`calfile.flatness`; forced path only, it moves no level). The receiving files' Assigned M0
    rows about their own centres, per m/z bin: a bin of >= 30 rows whose median deviation exceeds the lent sigma is a
    WARNING (bin, median, n); each read bin also records its robust scatter (MAD x 1.4826) and its fraction outside
    +-3 sigma, and a bin whose scatter exceeds the transfer check's ratio (1.5) times the lent sigma is a SCATTER
    WARNING -- rows wider than the lent window, which a median cannot see. The lent files the reading does not read
    (fewer than the centring minimum of Assigned M0 rows) are listed with their row counts; the lend centres them on
    the json's mu. Both kinds of warning are logged and stored in `levels_calibration.file.flatness`. Its limits: a
    pooled reading, blind to a defect of some files only and to a step under about 2 sigma. On the batch path the
    transfer check, the content overlap and the flatness see the cover files only (the files that need the json when
    the batch decides); a relevel sees every uncalibrated file, so the two can differ.
  - Without the flag every output is byte-identical. Basis: a comparison on truth batches, the forced lend against no level
    at all, where most re-levelled lines are right at the truth's resolution and few break, and the lent width does not
    move the result. The truth checks the mass at a few ppm and cannot say which transfer rule is right at sub-ppm;
    hence a recorded override rather than a new default.

- **Propylamine CIMS: the `PAm` profile on the integration tip** (ported from the October adduct-label branch). A built-in
  positive-mode profile for protonated n-propylamine (aliases `propylamine`, `pam`, `propylaminium`, ...): channels
  `[M+H]+` and the `[M+C3H7NH3]+` cluster (+60.0808), registered in `chemistry.ADDUCT_SHIFTS` / `ADDUCT_GROUPS`,
  `io_mascope.ADDUCT_TO_MECH`, `tiers.N_DONOR_ADDUCTS` and `cleanup._REAGENT_N_CLUSTERS`; a new `aminium` context
  (uronium's windows with H/C up to 3.0); the `propylamine` reagent-cluster library ([(C3H9N)n+H]+). PROVISIONAL.
  The level layer's per-adduct tables name the cluster channel since the PAm level tables (below).
- **A provisional propylamine reference-ion table** (`reference_ions` 0.2.0, `propylamine`, key `PAm` with the
  profile's aliases). A PAm TOF batch measured "no reference-ion table for reagent 'PAm'", fitted no TOF axis and
  every pair read "not assessed". Six cations: C3H5+, C3H7+, the reagent ion C3H10N+, dipropylamine H+, the dimer
  (C3H9N)2H+ and C6H18N3O+ 148.144; NH4+ / H3O+ are left out (the axis curves below m/z 40). **Measured** on a
  9-day propylamine TOF batch (1262 spectra, offline from its stored time series): 6/6 usable, the TOF axis a
  constant +1.18 ppm, sigma 8.48 ppm, m/z 41-148, held from the m/z (sigma > 4 ppm); the
  self-calibration does not run (the `aminium` context opens P). With that axis injected, an offline re-level of the batch's
  older per-file ledgers (3986 pairs) reads 5a 3542, 5b 300, 4c 94, 4b 50 (test set `tof-provisional`), where it read
  none. PROVISIONAL: one batch, one instrument. The +1.18 ppm constant is the reagent ion C3H10N+'s own offset (see
  Changed: the axis wording), and the leave-one-out figure first given here (5.38 ppm) is the fitter's weighted one.
- **PAm level tables: the reagent bucket, the parents and the route names** (`levels.decide` / `split` / `routes`).
  The level layer read every positive run with the uronium tables,
  keyed by polarity: on the PAm run the reagent cluster C6H18N3O+ (C3H8N2O . C3H10N+) read as a 4b neutral,
  C6H17N3O `[M+H]+`, and 274 tags / 298 split texts said "uronium adduct ion" or "urea cluster". Now keyed by the
  PROFILE (the run's level space): `REAGENT_MOL_BY_PROFILE` / `REAGENT_ADDUCTS_BY_PROFILE` put the propylamine ions
  in the reagent bucket by ION on either channel ([(C3H9N)k(H2O)w+H]+, k >= 1, and every shipped PAm reference ion:
  C3H5+, C3H7+, dipropylamine H+, C6H18N3O+); urea and NH3 are no PAm reagent. `REAGENT_MOLS_BY_PROFILE` admits the
  X+propylamine isobar over the context window (X `[M+C3H7NH3]+` and X+C3H9N `[M+H]+` are the same ion: the split
  stays open unless another rule pins it). `PARENTS_BY_PROFILE` gives the NH4 admissibility rule and the amine gate's
  co-variation verdict Y's `[M+H]+` and propylaminium cluster (`cleanup._covariation_verdict` takes `parents=`, its
  default as built), and the texts say "propylaminium adduct ion" / "propylaminium cluster". Route class
  `propylaminium cluster`, its route label and its own base-rate pair.
- **The PAm N-free rule, a DECLARED chemistry rule** (`split.PAM_NFREE_RULE`; PAm profile only). Propylaminium
  protonates only bases stronger than propylamine, so an N-free neutral read as `[M+H]+` keeps its split open: 4c,
  `ion_only_why` `split open: an N-free neutral cannot take a proton from propylaminium`. No PAm truth set stands
  behind it; it never lifts a pair (the reagent bucket, 5b and 5a are decided first). **Measured** (offline re-level
  of the same October PAm TOF run, the same shadow axis, one capped unit; test set `tof-provisional` on all 3986
  pairs): 5a 3542 (88.9 %), 5b 300 (7.5 %), 4c 134 (3.4 %), 4b 8 (0.2 %), reagent 2 (0.05 %); before 5a 3542, 5b 300,
  4c 94, 4b 50. C6H17N3O `[M+H]+` and dipropylamine H+ (C6H15N `[M+H]+`) read the reagent bucket; the 29 N-free
  `[M+H]+` pairs at 4b read 4c with the rule's reason (595 stay 5a, 36 5b; none above 4c); 14 more 4b -> 4c and 2
  4c -> 4b come from the PAm parents and the propylamine isobar (an NH4 reading admitted / refused on Y's own PAm
  ions instead of its "urea cluster"); no uronium / urea word is left in a tag or split text. No 5a / 5b pair moves.
  Non-PAm: both level fixtures (v1 nitrate, v1 uronium), a nitrate TOF run and a uronium Orbitrap run re-level
  byte-identical to the previous tip.

### Changed

- **The PAm axis wording** (`docs/MASS_AXIS.md`, `reference_ions`; the fit is unchanged). `tofaxis.fit`'s constant is
  a 1/sigma²-weighted median, and C3H10N+ (trace sigma 0.50 ppm) carries about half the weight, so the +1.18 ppm
  constant is the reagent ion's own offset, not a consensus: the six ions' unweighted median is about -2.7 ppm, their
  standard deviation about 8.3 ppm. Leave-one-out RMS re-derived: over the eight ions with NH4+ / H3O+ constant 21.2,
  line 14.2, tof2 7.9, tof3 8.5 ppm; over the six 9.1 / 6.2 / 6.8 / 9.4 ppm (the doc said 5.4, and 6-12 for tof3 over
  eight). NH4+ / H3O+ read their re-derived day medians (-54 to -42 / -46 to -28 ppm). A test pins the constant to
  the reagent ion's offset.

### Fixed

- **A not-counted segment of `competitors_left` names no competitor; DEFAULT OUTPUT CHANGES on the rows it touches**
  (`levels.ms2` 0.4.6, `episode_evidence` 0.3.2, `levels.axis` 0.1.6; new `decide.counted_competitors_text`). A row
  whose only readings in the window are not counted (the shadow-only ones, `not counted (element family not open on
  evidence)`) writes them alone in `competitors_left` (`not counted (<why>): A; B`, no ` || ` before them). Three
  readers took that segment as competitors; all three now read only the counted segment, and their output changes
  on such rows under the default level options:
  - **MS2 precedence** (`levels.ms2`): it read A under a garbled name and B as itself, so it always refused
    precedence on such a 5a / 5b row. With an MS2 arbitration fact the row now takes MS2 precedence where it was
    refused (a 5b row moves to 4c; `ms2_precedence` is written). Rows without an MS2 fact are unchanged.
  - **Episode rivals** (`episode_evidence`, pooled levels row): the second and later not-counted readings were
    named rivals; now none of them is.
  - **TOF axis readings record** (`axis_readings` `levels` status, TOF rows past the axis span): the second and
    later not-counted readings were marked `left` and the first `none`, alone or after counted competitors (this
    reader joined every segment); all are `uncounted` now (a new status value), the counted ones stay `left`. No
    level reads `axis_readings`; `batch_summary.json` records `axis_bound.version` 0.1.6.
  MS2 precedence and the episode rivals read a row with at least one counted competitor as before. Tests:
  `tests/test_levels_ms2.py` (5b -> 4c with one and with two not-counted readings), `tests/test_episode_evidence.py`,
  `tests/test_levels_axis_f2.py`; the stage-off top-up summary golden records the axis version 0.1.6.

- **The unassigned record reads the per-file ledgers on a pooled run, as the batch reads them** (`unassigned_record`
  0.3.0, the version its record stores). The record joined ledger rows to a trace's peaks only on (sample, peak_id),
  and a pooled run's stamped series has no peak_id: the join was skipped without a word, and every row read formula
  search `not testable` / `never_searched` with no ledger file and no rejected candidate, although the ledgers held
  both. A ledger without a usable peak_id is now joined on (sample, m/z within 0.1 ppm of one stamped peak): the
  ledger row and the stamped peak are the same centroid on the same corrected axis, so a true match is exact to float
  precision and the tolerance sits far below the spacing of resolved peaks. A ledger row within the tolerance of two stamped peaks, or a stamped peak within the tolerance of two
  ledger lines, joins nothing and is counted. A ledger on another mass axis is refused whole and gives no false
  join: over 10 % of its rows just off a stamped peak (none within 0.1 ppm, one within 5 ppm), or fewer than half of
  its rows matching a stamped peak at all; rows with no stamped peak near (a window the stamp lacks) are counted
  and do not refuse a ledger whose other rows match. Every ledger is read through `targeted.merge_view`, as the
  batch and `peaky relevel` read it: a targeted file's rows outside its merge scope are no evidence (they made rows
  read "failed", and once "passed", on readings the batch never took); the files where a trace was read only there
  are counted in the new column `n_files_outside_merge_scope` (header: the (trace, file) pairs
  `n_trace_files_outside_merge_scope_not_evidence` and `n_distinct_files_outside_merge_scope`).
  The header says how the join was made (`join.ledger`: method, rows joined, unmatched and ambiguous, each ledger not
  joined with its reason); a trace that cannot be joined reads `not joined ...` in the new `formula_search_join`
  column and in `not_held_reason` (formula search `not run`), never `never_searched`. A trace whose joined rows are
  all role `unsearched` says why where the ledger records it ("targeted file: outside its search windows", "...
  read outside its merge scope"), else "not searched: no reason recorded"; new column `n_files_unsearched`, header
  `n_rows_unsearched_only`. The exact peak_id join gives the same record as the m/z join on the same series. A
  finished run's record can be rebuilt from its own files into another folder without re-running the assignment:
  `python -m peaky.batch.unassigned_record RUN_DIR OUT_DIR` (`unassigned_record.rebuild`); it refuses a folder
  whose tables/ lacks the sources the run's own record was built from, unless given `--allow-missing-tables`. Diagnostic only: no
  ledger, level, tier or other table changes.

- **An offline re-level reads the per-file ledgers through `targeted.merge_view`, as the batch does** (`levels.context` 0.3.2,
  `calfile` 0.3.2, `assign_batch` 0.20.4). In a batch the evidence levels read a targeted file only on its merge scope; `peaky relevel`,
  `scripts/level_ledger.py` (and `--corroborate` partner runs) read the raw per-file CSVs and also levelled the readings
  outside it. On a nitrate campaign pool that inflated per-pair file counts (one pair 40 files where the batch read 19),
  added pairs read only out of scope and moved a few levels (4 moves and 4 extra pairs in the pool table). The run-dir reader
  (`context.source_inputs_from_run_dir`) now applies the view (`context.level_view`); the offline table then equals the
  in-run `tables/evidence_levels.csv` (tests/test_relevel_merge_view.py, a pooled run with a targeted pick whose
  out-of-scope reading of one line would lift it from 5a). `level_ledger.py --vector` weighs the same views. **Also changed,
  by the same reader:** a live `peaky batch --corroborate` with an Orbitrap partner run that has targeted picks now takes
  that run's partner set from what its own batch levelled (`assign_batch._corroborate_partners`), so the partner set, and
  the levels it supports, can move; and a lone ledger CSV levelled in a main run's context (`level_ledger --main`, the
  scorecard's decoy arms) keeps its own ledger raw but is levelled in the main run's context as its batch read it.
  Unchanged: a full file's ledger and a run made before the `merge_scope` column (the view is the ledger itself), the
  relevel's calibration lend (it reads a receiving file's full ledger, as the batch's calpool does), a lone ledger CSV
  levelled alone, and the merge vote's cross set from a `--corroborate` run dir (`evidence.vote_cross_neutrals` still
  reads the raw per-file ledgers: a vote input, not a level input; a separate decision).

- **The evidence top-up stops when its follow-ups stop shrinking the short set** (`topup` 0.3.1, `assign_batch` 0.20.3).
  On a campaign pool (uronium 40-600, one list active) the in-round follow-up loop never ended: from the fourth follow-up the same 9
  lines stayed short while each follow-up added ~22 files (401 per-file ledgers against the 100 of the run without the
  stage, stopped at 2 h 50 min). Now the first follow-up always runs (the retry of the plan's failed reads) and
  follow-up j+1 runs only when follow-up j's reads left fewer lines short than there were when j was planned; when a
  follow-up does not shrink the set, the lines it would have fed STALL (stop `no_progress` in
  `tables/evidence_topup.csv`) and no later round gives them a file. A loop backstop (`topup.MAX_FOLLOWUPS`,
  `MAX_ROUNDS`, 8 each; stop `cap`) bounds the walk whatever the data; it is a loop guard, not a file budget.
  Recorded per round (`rounds[].followup_stop`, `rounds[].short_trace`), per line, as `n_no_progress` / `n_cap` and
  as `stop_reason` (`no_progress` when only stalled lines are left short, `cap` when the backstop stalled any) in
  `batch_summary.json['selection']['evidence_topup']` and the run log. `Planner.follow_up` also returns the pairs
  still short (`short`), with or without a candidate left; `Planner.plan(stalled=)` counts a stalled line and
  gives it no file.

- **The name universe is looked up by the Hill formula** (`levels.universe` 1.0.1, `formula_key`): the bundle is keyed
  so, the ledger is not (H2SO4 vs H2O4S, ICl vs ClI, IBr, CNI). Every lookup (`Universe.hit`, `lists`, a bundle read
  for some formulas, `from_members`) normalises, so such a pinned row can reach 3c and its membership cells fill.
- **MS2 precedence obeys `tof_3c_base`** (`levels.ms2` 0.4.2): on a TOF under the default 4a, a lifted row with no
  positive fact stays 4b, as `levels.naming` decides; a names-only relevel no longer moves it.
- **The universe flags have one source per run**: with no `--universe` / `--universe-roles` / `--level-options` the CLI
  clears the matching variable, so spawned batch workers run on the same settings as the parent (-j1 equals -jN).
- **Reviews** (`reporting.reviews` 1.0.1): only an accepted review supersedes; the newest review is chosen by its
  parsed UTC time (an unparseable `timestamp_utc` is refused); an export through a symlink into the run dir is
  refused; `seen.roles_sha256` falls back to `list_roles.universe_roles` when the run had no universe.
- **Recorded roles**: a relevel of a run with no universe reads `list_roles.universe_roles`; an offline re-judge that
  finds only a roles sha256 refuses (as relevel does). A class-scope registry label makes no in-pass listed token.
- **Review ordering** (`reporting.reviews` 1.0.2): on equal UTC times the last appended review wins; `add()` stamps a
  missing or None `timestamp_utc` (it was stored and never applied); a stored record whose time does not parse is
  neither applied nor allowed to supersede a good review.
- **In-pass listed token**: a class (unnamed) entry of a lift reflist makes none, as for the registry.
  `Universe.from_members(coverage=)` is Hill-keyed (`levels.universe` 1.0.2).
- **A batch's tail on a large stamp: the post-merge rules read text columns without a string per row, and the per-file ledger
  dicts are dropped after their last reader** (`colcodes` 0.2.1, `r3` 0.1.4, `solvent_trace` 0.3.1, `pool15n` 0.1.2,
  `nonanalyte` 0.3.3, `budget_ts` 0.1.1, `ratiotest` 0.1.1, `assign_batch` 0.18.9, `pipeline` 0.5.5; `isotrace` and
  `unassigned_record` keep their versions on purpose: `r3_trace_isotope_lines.csv` and `unassigned_record.json`
  store them, so a bump would change stored bytes, and the run manifest's module hashes record the change; outputs,
  record keys and stored bytes unchanged). With the coverage rule's record moved (below), the same pooled batch of 12 M peak rows peaked at
  12.0 GB in its tail: the post-merge merged-ledger rules (11.8 GB) and finish (12.0 GB), and the evidence levels
  (11.1 GB). On a string column of the stamp, `astype(object)` makes one new Python string per row (~50 B), and
  the post-merge rules did that a few dozen times per run. Now:
  - `colcodes.object_array(col)` is `col.astype(object).to_numpy()` element by element (the same strings, the same
    missing value); a pyarrow-backed string column (pandas' default) is factorized, each distinct string converted
    once and shared: 8 B per row. A python-backed string column already holds Python strings and converts as before
    (pandas' object hashtable compares C strings and would join values that differ only after a NUL). The post-merge readers (`r3`, `isotrace`,
    `solvent_trace`, `pool15n`, `nonanalyte`, `budget_ts`, `ratiotest.c13_pairs`, `unassigned_record`) read the
    stamp's text columns through it. `colcodes.pair_keys` gives the (neutral, adduct) key of each M0 row as
    `list(zip(...))` does, one tuple per distinct pair (exact on text with NUL characters: a value its code does not
    read back is factorized through a dict).
  - `ratiotest.spectrum_index` numbers the distinct sample ids (factorized) and reads each id's first time on the
    datetime column itself; it built an id string and a Timestamp object per row (~+0.6 GB per call at 3.9 M rows,
    six calls per run). The same numbers and hours; a series with a missing id, or no rows, takes the row path.
  - `budget_ts.neighbours` reads the identity of each trace's tallest peak only (`_ident(ts, rows)`).
  - `r3.after_merge` drops the per-row neutral / adduct arrays once the withdrawn keys are indexed, and the post-merge step hands
    freed memory back to the system between its steps (`assign_batch._release_heap`; no object changes).
  - `assign_batch.run` drops the full per-file ledgers and the pooled tier calibration's references to them after the
    merged-ledger gates' rewrite, the levels' frames after the TOF flag, and the merge's views after the
    unidentified-lines table: none is read later, and the references kept every per-file ledger alive to the end.
  - `pipeline.run_pooled_batches` holds the pooled series' group and name columns (when they are not TS columns and
    are string columns) as categories (`_compact_labels`); their readers (the per-group report slices, the residual
    picks' group and name) read the same text from them.
  On that batch, served from the per-file ledgers of the run that died, the run peaks at 10.0 GB (the evidence
  levels, 11.1 GB before): the post-merge merged-ledger step at 7.2 GB and its finish at 6.6 GB (11.8 and 12.0 GB before),
  the isotope checks at 7.9 GB (8.9). Every output is the one before, byte for byte, apart from wall-clock fields,
  code versions and hashes, run ids and the PDFs' timestamps.

- **A pooled batch's tail: the selection state, the cover's stamp and the loader's unread columns are not held to
  the end** (`assign_batch` 0.18.8, `sampling` 0.12.5, `pipeline` 0.5.4; outputs, record keys and stored bytes
  unchanged). A pooled batch of 12 M peak rows over 198 files at `--jobs 1` ran out of a 14 GB cap in the coverage
  rule's units table, with 10.6 GB live entering it. Now:
  - `sampling.rule_units_table` compares sample ids as int codes (factorized once, in chunks) and keeps the stray
    test's (unit, sample) presence as a sorted int64 key array: ~80 B per row at its peak instead of ~300 (synthetic
    100 k-400 k rows; +0.7 GB at the full size instead of +4.2 GB), the same table byte for byte.
  - `assign_batch.run` takes THE COVERAGE RULE's record (selection['rule'], rule_not_held.csv, rule_units.csv)
    right after the residual selection, before the residual files run, then drops the rule, its per-row arrays and
    the cover's stamp; the record is filed and its line logged where they always were (a run without residual picks
    takes it at the old place).
  - `pipeline.run_pooled_batches` cuts the pooled table to the columns read after the selection
    (`pool_series_columns`: the TS columns, the group column, the sample names) before the assignment: the loader's
    other columns held 3.0 of its 3.6 GB at the full size.
  On that batch (its per-file ledgers served from the run that died) the run now completes every stage and report
  at a 12.0 GB peak (the post-merge finish); the record is taken at 5.5 GB instead of 10.6 GB.

- **The batch's memory on a large series: no stage copies, sorts or keeps the whole series it does not need**
  (`assign_batch` 0.18.6, `timeseries` 0.5.3, `nonanalyte` 0.3.2, `r3` 0.1.3, `pipeline` 0.5.2, `replay` 0.6.4,
  `pdf_report` 0.1.8, `clustering` 0.3.2, `analyte_viz` 0.1.1, `iso_checks`, `neutral_pairs`, new `colcodes`;
  outputs, record keys and stored bytes unchanged). After the attrs fix below, a batch of millions of peak rows
  still ran out of memory at `--jobs 1`: full-table copies that scale with the rows. On a large batch of stitched
  spectra (6.3 M rows) the serial run peaked near 14 GB in the isotope checks. Now:
  - `iso_checks._Series` and `neutral_pairs._Series` build from the columns they read: numeric arrays, text columns
    as codes into their distinct strings (`colcodes`), one stable lexsort (the order the mergesort on
    [spectrum, m/z] gave) or a sort of four columns; no kept copy of the series, M0 groups of six columns.
  - `assign_batch.run` holds one stamped series at a time (the cover's stamp, the merge result's stamp and the
    stamp a re-stamp replaces are dropped first; `r3.after_merge`, which is not the peak, keeps the stamp it
    replaces until the new one is built, so a failed post-merge step still leaves the run a stamp), drops the selection state at
    '# ---- write the run' and the levels' series once read; `annotate_peaks` and `nonanalyte.label` stamp a
    shallow copy (they set whole columns only; Copy-on-Write).
  - `collapse_peak_matches` sorts its rank columns and de-duplicates its key columns only.
  - The serial per-file loop, the `--jobs` worker (after its read and after each file), the pipeline (after the
    series read) and the report (between its phases) hand freed memory back to the system.
  - The PDF's `load_context` reads five series columns; `cluster_batch`, `van_krevelen_batch` and the trace
    helpers work on a shallow, attrs-free copy; recording a run checks its stored parquet one column at a time.
  Measured on real subsets (offline serial runs, the same subset in both trees): at 195 k rows the run's peak
  inside the batch checks fell by 220 MB (1.25 kB per row of slope), the end of the run by 135 MB; the recording
  step's transient fell from about 760 to 470 B per row. Projected serial parent peaks: 6.3 M rows about 7.3 GB
  (was about 14 GB), 8.1 M rows about 9.2 GB (was 14-18 GB), 4.7 M rows about 5.6-5.9 GB (was about 10 GB);
  about 1.1 GB per million rows (was about 2.2). All outputs byte-identical to the previous code on synthetic
  batches and on real subsets; `tests/test_rowterm_memory.py`.

- **The batch's memory on a series that carries a large attrs record** (`assign_batch` 0.18.5, `assign` 0.8.3,
  `sampling` 0.12.4, `timeseries` 0.5.2, `axislock`, `iso_checks`, `local_scoring`; outputs unchanged). A loader can
  hand the batch series over with a run record in `DataFrame.attrs` (per-item segments, warnings, provenance:
  megabytes on a large batch of stitched spectra), and pandas deep-copies a frame's attrs into every frame derived
  from it. Stages that keep one derived frame per spectrum or per pair kept one copy each: on a large batch
  (about 3800 spectra, 6.3 M peaks, a 3.8 MB copy) the mass-axis stage's `axislock.bins_from_ts` (one sorted frame per
  spectrum) would hold about 15 GB and spend about an hour copying, then `sampling.brightness` (one frame per spectrum
  to `local_scoring.assess_snr_batch`, about 16 GB transient) and the isotope checks' stamped series
  (`iso_checks._Series.m0`, one frame per pair, 7-9 GB), and every per-spectrum groupby paid one copy per group.
  Nothing reads the record. Now:
  - `assign_batch.run` works on a shallow copy without it (`_series_without_attrs`, right after the match collapse;
    a per-peak `peaks` the same way; the caller's frame is never stripped in place) and puts it back only where it
    reaches bytes (`_series_with_attrs`, in front of any key a stage set): the final and the `--jobs` transfer
    `per_file/_batch_ts.parquet` (its PANDAS_ATTRS unchanged), the series each per-file `assign.run` is handed (its
    replay key digests the attrs: merge-only keys are unchanged) and the `ts_peaks` the run returns (the pipeline's
    corrected-series parquets). `assign.run` drops it on the first line of its body.
  - `axislock.bins_from_ts` reads each spectrum as numpy slices of one stable argsort of int32 sample codes instead
    of a dict of per-spectrum frames, with no attrs and no full copy of its working columns (about 400 -> 250 B per
    peak row); an exact (spectrum, m/z) tie keeps the order the per-spectrum sort gave it. The bins table is the old
    one byte for byte.
  - `_apply_axis` corrects a shallow copy (the two changed columns are new arrays; the series is no longer copied
    whole) and reuses the correction it predicted for the in-scope peaks (the same expression as
    `massqc.apply_correction` on the same numbers: the same bits).
  - `sampling.brightness`, `local_scoring.assess_snr_batch` (frame input), `iso_checks._Series` and
    `timeseries.flag_sidelobe_channels` drop the attrs on their private working frame, for callers that hand them such
    a series.
  The levels code is untouched (it already reads the series without attrs). Tests: `tests/test_axis_attrs_memory.py`
  (reference copies of the old `bins_from_ts` / `_apply_axis`, deep-copy counts, a whole offline batch).

- **A crash in the candidate isotope lines** (`levels.lines` 0.4.4). A merged isotope line none of whose components carries
  SPAN_SHARE (10 %) of it -- seen on the M+6 line of a silicon- and sulfur-rich candidate, 33 components, the largest
  9.7 % -- left its span selection empty and `cand_lines` raised ("zero-size array to reduction operation minimum"),
  stopping the level stage of an Orbitrap field run. Such a line now spans its largest component: the limit of the
  same rule as the largest component falls below the share (just above it, the selection is that component alone),
  so the span does not jump; the full component range would widen the window at exactly that point. The span is a
  position window (always unioned with the line's centroid); such lines are rare (2 in 3000 random CHONSSi
  formulas at Orbitrap width, none testable; none at TOF width). The threshold is unchanged whenever any component
  reaches the share, so every run that did not crash levels byte-identically.

- **The level stage's memory on large batch time series** (`levels.context` 0.3.1, `levels.source` 0.10.1,
  `levels.isoseries` 0.3.1, `levels.lines` 0.4.3, `levels.sameair`; no level rule changes, every level output
  byte-identical). The offline re-level of the 6.3 M- and 8.1 M-row Orbitrap composites ran out of memory at 4 and
  8 GB. Measured causes and fixes:
  - a batch writes its run record (server segments, warnings, provenance; 0.25 MB of JSON on a 1.1 M-row series,
    2.5 MB on the 6.3 M-row one) into the series parquet's pandas attrs, and pandas deep-copies a frame's attrs into
    every frame derived from it; `routes.ts_groups` keeps one small frame per pair, each with its own copy (+661 MB
    and 30 s on the 1.1 M-row composite). The levels never read the attrs: `context.series_frame` drops them (a
    shallow copy; the caller's frame keeps them), applied by `source_inputs_from_run_dir`, `RunInputs` (the batch's
    own level stage and the re-level) and the same-air partner series;
  - the competitor pass's `cand_lines` / fine-structure memos were capped at 400000 / 100000 entries (~7 / ~11 KB
    each) and grew past 4 GB on the 15N-nitrate composite: now LRU-bounded at 10000 / 5000 (a memo returns the value
    computed for its key: only what is recomputed changes; on a 2200-pair run +529 -> +231 MB, 73 -> 88 s);
  - `TS_COLUMNS` no longer reads `peak_id` / `iso_label`, which no level reader takes (a quarter of the frame); the
    series parquet is read on one thread with the arrow pool's freed buffers handed back;
  - `isoseries.StampedSeries` builds its arrays column by column instead of copying the whole masked frame
    (`_codes_kept` gives the same codes and categories).
  On the 1.1 M-row composite: peak 1612 -> 975 MB, re-level 89 -> 44 s. Byte-identical level table, full level
  frame and stamped merged ledger on that composite, three Orbitrap field runs, a TOF chamber day and the level
  fixtures (`build_fixtures.py --expected-only`: 0 changed cells). Test: `tests/test_levels_series_memory.py`.
- **A dropped connection no longer ends a batch** (`io.netwait` 0.2.0, `assign_batch` 0.18.4, `io.replay` 0.6.3,
  `io_mascope` 0.10.3).
  When one file's assignment fails on a transient network error (a DNS failure, a refused or reset connection, a
  timeout, a gateway 502/503/504), the file waits for the server -- a DNS lookup and a TCP connect, no request and
  no credential sent -- for up to `$PEAKY_NET_WAIT_S` seconds (default 1800; `0` turns the retry off) and is then
  re-run once from fresh inputs: its own copy of the run's settings, and the sample's per-sample module state (cached
  scoring and snapshot, trend, isotope scoring, self-centre, TOF error model) put back as it was before the first
  attempt (`io_mascope.sample_state_restorer`). The second attempt runs as a run without the retry does: a guarded
  stage that fails on the network again is skipped and logged, an unguarded failure, or a server that never came
  back, ends the run as before. Every per-file stage goes through it (serial loop, pool worker, time slices, trace
  sample), and the batch detection edge re-reads a file's peak table once the same way. Inside that retry the
  per-file stage guards (`assign._safe`, a pass-3 family) let such an error through instead of finishing the file
  without the stage (`assign` 0.8.2, `passes` 0.14.5), and so does the read of the sample's record for its scoring
  (`io_mascope.scoring_for_sample`, which otherwise scores the file at the unknown-instrument window); outside a batch (a single-sample run) they behave as before. Authentication, not-found,
  validation and HTTP 500 errors are not retried, nor is an error raised while handling one of them or one whose
  context was suppressed (`raise ... from None`); the reachability probe goes through a configured HTTP(S) proxy. `$PEAKY_NET_WAIT_S` is an operational switch (`OPS_ENV`): a
  record does not depend on it. Runs without a network error are unchanged.
- **Adduct labels are keyed on every registered adduct** (`passes.core._mech_to_adduct`). The hand-written diff table
  with its `[M-H]-` default is replaced by one built from `chemistry.ADDUCT_SHIFTS` (a built-in form keyed on its
  `ADDUCT_GROUPS` formula, a run-time label on `chemistry.adduct_delta`, now shared with `tiers._ion_counts`), per
  charge sign, a labelled reagent read on the ion's `^` marker. A diff no registered adduct of the row's sign
  explains raises `UnknownAdductError`; `run_pass_certified`'s per-channel ion lookup skips such a row. Checked
  against every built-in profile's channels (and side channels): on a signed ion of the channel's own sign every
  label is the one the old table gave, except `[M+C3H7NH3]+` (was `[M-H]-`) and the labelled acid cluster
  `[M+H^NO3+^NO3]-` (was `[M+HNO3+NO3]-`, 2 Da off; no scorer produces it). **Measured:** the two level fixtures
  re-level byte-identical to the base tip; the episode and unidentified goldens are unchanged.

### Fixed

- **Replay: `$PEAKY_LEVEL_JOBS` is a worker count, not a steering switch** (`io.replay` 0.6.2, `OPS_ENV`). Like `$PEAKY_JOBS` it sets how many processes do the level work, not what they find, so a record made with it replays without it. The full suite on an integration tip failed 6 replay tests because its runner sets it.
### Changed

- **NH4 tracking is a tag only: evidence scale 0.12.1.** A committed
  `[M+NH4]+` that the amine gate keeps because its trace tracks its own `[M+H]+` / urea parent no longer pins the
  neutral / adduct split and no longer counts as a 4a fact: the gate keeps the reading and its tier, the row reads
  4c (`ion_only_why` `split open: NH4 adduct reading kept, split open (tracks its own [M+H]+/urea parent, r .. over
  .. 2-h bins)`) and carries the tag kinds `NH4 adduct tracks its parent` and `NH4 reading kept by the gate`.
  `split.AmineGate` returns `pin=False` on the plain keep verdict (Si, protected identities and an impossible amine
  still pin); `decide.relevel` reads `posfact` only; `positive_fact`, the 4a rung (`RUNG_4A_KINDS`), `_PF_FACT`,
  `ms2._PF_KIND`, the 4b would-lift (`ORBI_4A_SPLIT_FACTS`) and `LIFT_SPLIT_FACT` no longer name it. `tracking`
  stays a defined split fact kind so an older ledger's `fact_kind` cell still reads, and no row emits it
  (`scale.FACT_KINDS_RETIRED`). `SCALE_RELEASE` 0.12.1: the code set, the columns and claims schema 4 are 0.12.0's,
  so a 0.12.0 ledger is no old-scale ledger (its levels read as written) and a board row's `scale` key keeps 0.12.0
  and 0.12.1 rows apart (no delta across). `scripts/level_ledger.py` follows the gate's pin (any keep without one is
  open) and drops tracking as a fact; `evidence._reread_level` writes empty `ion_only_why` / `fact_kind` /
  `fact_family` on a carried 5a re-read. **Measured** (tip vs 77818a96, the 5 urea runs incl. the smoke repeat and
  13 other runs: 15N-nitrate, EasyIC, TOF nitrate; 13,382 pairs): exactly the check's 237 pairs move, 235 4a -> 4c and 2
  3c -> 4c, all tracked urea pairs (51 of them also hold an own 13C line: still 4c); 13 tracked 5a rows lose only
  the fact text; 0 moves on any other pair or run, and on every untracked row every column equals the base once the
  split-fact lists drop `NH4 tracking`. Truth (grade A/B, each line once): 84 fixed / 40 broken under the
  corrected rule (a pinned wrong neutral counts as wrong; exact McNemar p 1e-4; 84 / 50 as first pre-specified).
  Urea split-right (Wilson 95 %): 4a .978 [.950, .991] vs 4b .942 [.921, .957] (point; was 4a .719, failing), 4b vs
  4c .942 vs .326 (intervals); on truth-decided lines 4a 226/226. Goldens: the level fixtures move no level (the
  uronium set commits no `[M+NH4]+` pair) and change only 697 would-lift cells, the unidentified golden one; the
  wording fixes ride along (docs/OUTPUTS.md: 4a = a positive fact, the ion confirmed by a measured line or
  the split measured; the level_ledger and test_level_gradient docstrings). scale 0.11.0, ms2 0.4.1, pdf_report
  0.1.7. docs/EVIDENCE_LEVELS.md §6.5, §2.1.1, §8.
- **Fact families: the 4a words say what the facts show; the 13C fact reads its carbon range.**
  An isotope line belongs to the ion: it confirms the ion formula and
  cannot tell the neutral / adduct split. Every fact kind has a family (`scale.FACT_FAMILY`): **ion** facts are the
  own isotope lines (13C, 34S, 37Cl, 81Br, Si, 18O, 15N line, 2H), **split** facts the 15N label, NH4 tracking, a
  route, the same-air partner and the MS2 reagent release. `fact_kind` prints each family before its kinds
  (`ion: 13C, 34S | split: 15N label`; `scale.fact_kinds_of` reads it back and reads the old `13C|34S` cell), the new
  level column `fact_family` gives `ion` / `split` / `ion|split`, and `positive_fact` prints each fact's family
  (`ion: own in-band ...; split: 15N label`). A 4a / 3c / 2c whose facts are all ion facts opens its evidence with
  `4a (ion confirmed by a measured line, split by exclusion)` and its `would_lift` adds that a split fact would
  measure the split (`decide.LIFT_SPLIT_FACT`); one with a split fact reads `4a (split measured)`
  (`scale.level_text`). `LEVEL_MEANING` / `LEVEL_SAY` (4a, 3c), `CLAIM_MEANING['neutral']`, the 4b would-lift
  (`4a needs a positive fact: an ion fact (...) or a split fact (...)`), the report Read me and the claims page no
  longer say "neutral measured" without a split fact; the claim stays `neutral` for 4a / 4b. The weak 13C label reads
  `13C line in band (count not resolved)` (was `13C (+-2 C not excluded)`). 'Resolved' is replaced by the carbon
  range the reading admits: `c13_c_range` (record) and `committed_c13_c_range` (pass B), e.g. `11-16` -- read as
  nC' carbons, the observed line reads R x nC/nC'; nC' is admitted when that lies in the band that judged the line
  or in the band nC''s own predicted S/N (s_max x nC'/nC) falls in, so both the off-centre reading and the
  other-bin band behind the old flag's 24 % decoy pass are handled; rule C: both readings within
  max(1, 0.10 nC') of nC'. The label and `c13_c_resolved` (kept for compatibility, derived from the range) say
  'resolved' only where the range is exactly {nC}. **No level moves**: the 17 small runs re-levelled at the tip
  against the shared a895e84d base (10,845 rows) have identical `evidence_level`, `claim`, tier, competitors, split,
  rung facts, tags and matched lines on every row, and every changed wording cell normalises back to its base
  cell. Rows at 4a / 3c / 2c by family (the 17 runs, the two smoke repeats included): 4a ion-only 232 / split-only
  354 / both 87; 3c 51 / 6 / 7; 2c 0 / 1 / 0. 13C ranges: 357 at 4a / 3c / 2c, 51 of them resolved (the old +-2 C
  flag said resolved on 430 13C facts over all levels; the range says it on 84). Goldens (level fixtures, episodes,
  unidentified) regenerated: only `evidence`, `would_lift`, `fact_kind`, `positive_fact` and the new column change.
  scale 0.10.0, isoseries 0.3.0, competitors 0.6.0, source 0.10.0, ms2 0.4.0, lines 0.4.2, report 0.6.2,
  pdf_report 0.1.6. docs/EVIDENCE_LEVELS.md §2.1.1, §5.3.1, §8; docs/OUTPUTS.md.
- **The 13C fact says whether it can tell the carbon count from +-2 C.** The series line
  test's 13C fact (step 3, M10) and rule C's batch 13C fact (step 2a) keep their level (4a), but where the band that
  judged them does not exclude nC +- 2 they read `13C (+-2 C not excluded)` (`scale.FACT_C13_OPEN`, a new
  `FACT_KINDS` entry) in `committed_c13_test`, `positive_fact`, `fact_kind` and the evidence text
  (`committed_matched_lines` keeps the plain `13C`). M10: a reading of nC' carbons sits at (nC'/nC) x the reading of
  nC, so nC +- 2 would read at the band centre + log((nC +- 2)/nC); +-2 C is excluded only when both fall outside the
  own-bin / own-label / fixed band (`isoseries.c13_resolved`; the fixed 0.5-2x band never excludes it from 2 C up).
  Rule C: |c - nC| <= max(1, 0.10 nC) admits nC +- 2 from nC >= 20 (`source.batch_c13_resolved`). New columns:
  pass B's `committed_c13_c_resolved` and the record's `c13_c_resolved` (True / False; empty without such a fact or
  with only the per-file 13C gate's). On the measured runs 627 13C facts sit at 4a or above, 333 excluding +-2 C; 23
  of step 3's 118 fixed truth lines rest on one that does, and counting only those (the strict variant, measured,
  not built) gives 24 fixed / 4 broken. Tests: 7 isoseries mutants that survived the earlier tests (own twin, s_max, BAND_K,
  the >= 10 pool, the tolerance, R > 0 in calibration, the tallest peak) now fail; an end-to-end test levels a
  synthetic stamped series with the server S/N through `level_source`. No golden cell moves. isoseries 0.2.0,
  lines 0.4.1, competitors 0.5.0, source 0.9.1, scale 0.9.1, report 0.6.1. docs/EVIDENCE_LEVELS.md §5.3.1.
- **The level gradient, step 3: the isotope-line fact read off the stamped batch time series ("M10").**
  On an Orbitrap batch a candidate's full isotope lines (13C, 2x13C,
  34S, 37Cl, 81Br, 29Si, 30Si, 18O, 15N and their composites) are judged on every file of `_batch_ts.parquet` where
  the pair's M0 is stamped, not only on the assigned files, pooling only the files where the line is predicted at
  S/N >= 10 (server S/N x the raw line ratio), with no minimum file count; the pooled ratio is judged against the
  run's own band per line label and predicted-S/N bin ([10, 15), [15, 30), [30, inf): median +- 4 robust sd of log R
  over the committed, unrefuted readings, >= 15 points; else the label's all-bin band; else the fixed 0.5-2x band).
  An in-band line is a positive fact (its elements join the matched elements; C only from the `13C` line). It
  replaces the 3-file vote of `lines.matched_elements` and the Q4 13C gate for the facts (`committed_c13_test` is the
  test's note, `c13_band_source` `m10-own-bin` / `m10-own-label` / `m10-fixed`). It never contradicts: test (a), (b),
  (c), (k), the isotope-line competitors and the 14N reagent line are unchanged, and so are a TOF, a one-file source,
  a decoy arm and a series without the server S/N (the level fixtures: no golden cell moves). New module
  `levels/isoseries.py` 0.1.0; `TS_COLUMNS` reads `signal_to_noise`; lines.py 0.4.0, context.py 0.3.0. Truth check
  (the truth set, grade A/B lines, each once): 118 fixed / 6 broken (exact McNemar p = 4.4e-28), 13C carrying it
  (117 / 5); TOF 0 moves. The contradiction half of the pre-specified rule fixed 0 and broke 7 lines and was not
  built. A 13C fact at s_max 10-15 does not discriminate a carbon count +- 2 (decoys pass 68-77 %).
  docs/EVIDENCE_LEVELS.md §5.3.1.
- **The level gradient: step 4 (the carry-over of a sibling adduct's fact) withdrawn; step 5 hardened and
  scoped to Orbitrap.** A review found that the co-variation link cannot tell the same neutral from a
  chemical relative (formula neighbours co-vary about as strongly as the same neutral's own adducts), that the 15N
  label does not transfer through the link, and that the adduct pair behind the reading is counted twice. No further
  truth was left to test a narrower version. `decide.carry_over` / `carry_links` / `apply_carry_over`, the reference
  script's restatement and the 'other adduct' text in the 4b `would_lift` are removed. 'other adduct' stays a defined,
  unbuilt fact kind (`scale.FACT_KINDS`). `routes.LazyCM` stays (the route facts share the common-mode series).
  Step 5's positive route fact now runs on positive Orbitrap sources only; a positive TOF reads none, as before step 5.
  Step 2a's batch 13C text goes into `positive_fact` only where it is a fact of the 4a rung (on a pinned 5a row under
  the fluorine ceiling it decides nothing; the reading stays in `batch_c13_fact`; no level changes). New tests pin
  step 5's calibration: both directions, the lower qualifying bar, the decoy routes, LR >= 10 and >= 5 own neutrals,
  distinct route classes, positive adducts only, no fact for 15N-labelled neutrals, Orbitrap only, and the carbon
  guard of 2a. Re-measured on the build's runs against the step-1 relabel: 2a, 9 moves (grade A/B lines 5 fixed / 0 broken);
  5, 27 moves + 9 on a smoke run (lines 24 fixed / 1 broken, exact McNemar p = 1.5e-6; grade A 13 / 0). The run bars do
  not change (0.90-0.95, urea route pair only). The level fixtures are back to the step-2a table (486 4b `would_lift`
  texts lose the step-4 clause). source.py 0.9.0.
- **The level gradient, step 5: the route fact on positive runs, with a run-calibrated bar per route pair.** On a
  positive source every unordered pair of traced positive adducts with distinct route classes calibrates its own bar
  in both directions (`routes.route_calibration`: CHO neutrals, formula-neighbour decoy routes, the lowest r with >= 5
  own and LR >= 10; the lower qualifying bar), and a pair whose other route ion co-varies at r >= the bar is a route
  fact (`source.positive_route_facts`; fact kind `route`), never for an N neutral (the NH3 / urea twin) or where a
  route ion is another levelled neutral's ion. It pins no split; a route pair that does not calibrate (NH4, EasyIC on
  the measured runs) gives nothing. The negative rule is unchanged; the common-mode series is built once per source (`routes.LazyCM`). Truth
  check: grade A/B lines 28 fixed / 1 broken (p = 1.1e-7; the truth set itself counts an adduct pair as a 4a fact). No
  level fixture moves. source.py 0.8.0. docs/EVIDENCE_LEVELS.md §8.
- **The level gradient, step 2a: rule C's batch 13C reading as a 13C fact.** A
  pinned Orbitrap pair whose rule-C row reads `agree` over >= 8 stamped spectra at predicted 13C S/N >= 10, with BOTH
  the area and the height reading within max(1, 0.10 nC) of the ion's carbon count (13C >= half of the +1 line),
  gains a 13C fact (`source.batch_c13_facts`, new pair column `batch_c13_fact`; `positive_fact` `own in-band isotope
  line 13C (batch rule C, <n> spectra at predicted S/N >= 10) (C of the neutral)`; `fact_kind` `13C`; rung kind `own
  isotope line`). Rule C's wide `agree` bar is not used as a fact (a +-1 wrong carbon count passes it 99.7 % of the
  time). Read after pass B: no competitor exclusion moves; one rung; never on a TOF or a one-file source. The Orbitrap
  4b `would_lift` names it. Truth check (the truth set, 15 runs, the strict carbon variant): 9 pairs move (4b -> 4a 6,
  4b -> 3c 3), grade A/B lines 5 fixed / 0 broken (p = 0.0625). Level fixtures: uronium C9H12O [M+H]+ 4b -> 4a; every
  Orbitrap 4b row's `would_lift` gains the new fact. The reference script restates it. source.py 0.6.0.
  docs/EVIDENCE_LEVELS.md §8.
- **The level gradient, step 1: grade 4c (scale release 0.12.0). A relabel: no
  evidence rule moves.** The old 4b held three states; it is split by what the evidence pins.
  - **4a** = the neutral formula *measured* (ion unique, split pinned, >= 1 positive fact; unchanged). **4b** = the
    neutral formula *by exclusion* (ion unique, split pinned, no fact testable); its claim is now `neutral`.
    **4c** = the *ion* formula only (the split open, or an ion-only channel: an
    ion-only adduct, an acid cluster, a record-made row, a batch-level re-read); claim `ion`. `decide.relevel` reads
    4c off `split_pinned` and the ion-only flag; the reference script (`scripts/level_ledger.py`) restates it; MS2
    precedence lifts to 4b on a pinned split and 4c on an open one, and the release lifts a 4b or an open 4c to 4a
    as it lifted the old 4b (`levels/ms2.py` 0.3.0). The readers listing the ion-established levels know 4c
    (evidence `REREAD_ION_LEVELS`, sameair `ANCHOR_LEVELS`, source `WINDOW_LEVELS`, the report's chips).
  - New columns in `scale.COLUMNS` (`GRADIENT_COLUMNS`): `ion_only_why` (on a 4c: `ion-only channel`, `acid
    cluster`, `record-made row`, `batch-level re-read` or `split open`, then the detail) and `fact_kind` (on a
    4a / 3c / 2c / 3b, the kinds of its positive facts -- `13C`, `34S`, `37Cl`, `81Br`, `Si`, `18O`, `15N line`,
    `15N label`, `tracking`, `route`, `same-air`, `MS2 release`; read from the same facts as `rung_facts`).
  - Wording: 3c says "named candidate"; a citable name on a 4b is a "listed candidate" (tag `listed
    candidate (not 3c: no positive fact -- level 3 builds on 4a): ...`, tag kind `listed candidate`); the evidence
    string opens `4b (split pinned, no positive fact)` / `4c (ion formula only)` / `3c (split pinned + positive fact +
    named context-list entry)`. 3a and 3d stay defined and off (never emitted, in no output vector).
  - The vocabulary trap: 4c was a pre-0.10.0 trunk letter. The old-scale test moves to `scale.levelled_before_scale`
    (an old column, an unknown letter, or a reused code without its release's column: a 4c without `ion_only_why`),
    read by `publish`, `report.scale_view` and `scripts/ab_compare.py`; a 0.12.0 4c is never blanked, a pre-0.10
    ledger is still detected. The legacy maps read the trunk 4c / 4d and the MS2 review table's 4c as this scale's
    4c (the `ion` claim they carried). The merge vote's private classes do not move (its own decision; a stored trunk
    4c is still the held 4b), tested in `tests/test_level_gradient.py`.
  - `SCALE_RELEASE` 0.12.0 (`PREVIOUS_SCALE_RELEASE` 0.11.0, `FIRST_SCALE_RELEASE` 0.10.0); scorecard `CLAIMS_SCHEMA`
    4 (schema-3 rows render with `BOARD_LEVELS_0110`; M3 reads level <= 4c, the old <= 4b); scale.py 0.9.0,
    report.py 0.6.0, scorecard 0.2.0. Level fixtures: 305 nitrate 4b -> 189 4b + 116 4c, 925 uronium 4b -> 298 4b +
    627 4c; no other level moves; 487 rows' claim `ion` -> `neutral`; 16 rows' named-list tag reads "listed
    candidate". The episode goldens' 4b rows with an open split read 4c (golden regenerated, every changed cell read).
    docs/EVIDENCE_LEVELS.md §1, §2, §7, §8, §10.2, §13; docs/OUTPUTS.md.

- **Registry citations filled.** `peaky/data/registry_citations.csv` now cites 51 compound registry entries (peer-reviewed papers with looked-up DOIs, or PubChem records with checked formulas and an access date); no entry is pending. A new `status` column marks 8 entries whose name fixes no single compound (homologues, a transformation product, an unnamed ion, isomer-unspecified names) as `expert`: an expert-only name, a tag at the level its facts give, never 3c (`levels.citations` 0.3.0, `STATUS_EXPERT`; REGISTRY_VERSION 2026.11.17). On the level fixtures no level moves; 4 rows lose the `citation pending` tag.
- **MS2 on the evidence scale.** Levels move only on
  a source that carries MS2 facts; a batch run carries none (no CLI switch yet), so no batch level moves.
  - `peaky ms2 analyze` with adducts writes `ms2_level_facts.csv` and `ms2_loss_decoys.csv` (new `peaky/ms2/levelfacts.py`;
    analyze.py 0.5.0): per window target ion, the ion (the supported rival of its arbitration), the split (the
    reagent's release on an ion whose class reads adduct) and a class loss (only -CO2 from `[M-H]-` and -H2O2
    from `[M+NH4]+`, the pairs a 2026 chamber campaign's decoy work passed, and only where the run's own mass-decoy test passes again:
    >= 5 hits, >= 10x the decoys at ±7/11/15/19 mDa; an adduct loss never counts).
  - `levels/ms2.py` applies them after the decision (`RunInputs.ms2_facts`, `source_from_run_dir(ms2_facts=)`,
    source.py 0.4.0): precedence over 5a / 5b where the arbitration beat every competitor the row lists; the
    release is a 4a fact (rung kind `MS2 reagent release`) and pins the split; an MS2-made 4a takes 2c / 3c as any
    4a; a 4a with a qualifying loss is **3b** (rung kind `MS2 neutral loss`, never a 4a fact). New columns
    `ms2_facts`, `ms2_loss`, `ms2_precedence`.
  - `scale.LEVELS` gains 3b (scale.py 0.6.0, `LEVEL_TEXT['3b']`); the readers listing the ion-established levels
    know it (evidence `REREAD_ION_LEVELS`, sameair `ANCHOR_LEVELS`, source `WINDOW_LEVELS`, the report's chip, the
    scorecard's claim table, the reference script's vector). No MS2 step writes 2a, 2b or 3a.
  - Measured offline on that campaign's first-round MS2 folders applied to its composite runs' level tables (older-code
    levels: an estimate): labelled nitrate 18 pairs 4a -> 3b (-CO2 acids); ammonium 7 pairs 4b -> 4a (release),
    1 4b -> 3b, 1 4a -> 3b (-H2O2); uronium 57 pairs 4b -> 4a (release). No precedence fires (no round-1 window was
    arbitrated). docs/EVIDENCE_LEVELS.md §7.4, docs/MS2.md §11.7, docs/OUTPUTS.md.

- **The decision rules of the one scale. Levels move.**
  - *Level 3 builds on 4a on every instrument:* an Orbitrap 3c now needs a positive fact, as a TOF's did; a
    pinned, named pair without one reads 4b, with the tag `named list (not used: no positive fact -- level 3 builds on
    4a)` and the would-lift `...; 3c needs a positive fact (4a) beside the named entry`.
  - *3c needs a citable, versioned list* (`levels/citations.py`): a snapshot cites its DOI / ISBN at its version
    (`catalog.lock` now records the keller and wennberg DOIs and kang's ISBN; `peaky/lists/lock.py` 0.2.0 reads a v1
    snapshot's DOI from its references); a pass-0 registry entry cites a hand citation (`REGISTRY_CITATIONS`, empty
    until citations are supplied) or a citable snapshot naming the same compound. A name without a citation is a tag
    (`named, not citable`); new column `named_citation`.
  - *NH4 tracking* stays a 4a fact (no change).
  - *The second ion route is one rule on both instruments:* the TOF's run-calibrated route fact is read on an
    Orbitrap too (`source.route_facts`, column `route_fact`; TOF keeps `tof_route_fact`). A 4a fact; it pins nothing.
  - *Q4, the 13C carbon count:* a 4a fact only where the 13C line is predicted at S/N >= 10 (the 13C clamp gate's
    floor) and its measured / predicted ratio lies in the run's own band (`lines.c13_band`, calibrated on the run's
    committed readings; under 15 points no band, no 13C fact). New pass-B column `committed_c13_test`.
  - *Level 2c:* a 4a whose formula permits a single structure by enumeration (`levels/structures.py`, closed rule
    list `ENUM_RULES`); H2SO4 and HIO3 are single, TFA permits 15 structures and is not 2c. `scale.LEVELS` gains 2c
    (scale.py 0.5.0); new column `formula_structures`.
  - *One fact lifts one rung:* `decide.used_once`; new column `rung_facts`.
  - *No 3a:* no 3a is ever written; `decide.records` refuses a level outside `scale.LEVELS` and the buckets.
  - Level fixtures: 16 pairs 3c -> 4b (level 3 on 4a), 2 pairs 4a -> 4b (Q4); vectors gain the 2c count. The readers listing
    the ion-established levels know 2c (evidence `REREAD_ION_LEVELS`, the report's chip, the scorecard's claim table).
    docs/EVIDENCE_LEVELS.md §7, §7.1, §7.2, §8.

- **The trunk codes 4c / 4d retire (vote classes and the --corroborate gate unchanged).** The merge
  vote's private decision (evidence.py, scripts/level_ledger.py) reads those readings 4b with a private hold
  `vote_cross_hold` (`exact_mass_only`: a unique formula on a resolved peak, no axis; `ion_pinned_only`: an ion-only
  channel with its own 13C line, or the reagent's satellite alone). The vote class is the same (class 1), and a held
  4b is not offered to the `--corroborate` gate at 4b, as 4c / 4d were not (`evidence._cross_offered`). A pre-0.10
  merged ledger that stored 4c / 4d is read as that held 4b (`scale.legacy_trunk`); scripts/scorecard.py (0.1.1)
  reads its pre-0.10.0 board vector from the scale (`LEGACY_BOARD_LEVELS`). scale.py 0.4.0.
- **The 5b reason fields (one 5b, the row records why; no level moves).** Five new level columns before
  `claim` (`scale.REASON_COLUMNS`), on `tables/evidence_levels.csv`, the per-file and merged ledgers and the report's
  level columns: `rejected_by` / `rejected_note` and `untested` / `untested_why` (on a 5b only) and `ceilings` (the
  5a ceilings in force, any levelled row, never a rejection), each a `|`-joined list of why_code tokens with ` || `-
  joined notes. Today's reasons map to the tokens (the isotope checks C / REQ / HIGH / SAT, rule K, the own-line tests
  a / b / c, each below setter as `chemistry_rule`, `setter_not_found`, the three enumeration causes, the ceilings);
  docs/EVIDENCE_LEVELS.md §2.7 has the table. New pass-B facts: `no_comp_why`, `committed_tests`,
  `committed_test_notes` (competitors.py 0.2.0); `iso_checks.veto_checks` reads a veto note back into its checks.
  The `evidence` / `would_lift` texts are unchanged; publish does not carry the fields yet. report.py 0.5.2.
- **One level vocabulary (no level moves).** `peaky/assignment/levels/scale.py` (0.2.0) is the only place
  a level code is defined: the one scale `1, 2a, 2b, 2c, 3a, 3b, 3c, 3d, 4a, 4b, 5a, 5b` (`LEVEL_ORDER`; level 2 has
  grades only, so the old never-assigned `2` is gone), which source may emit which code (`SOURCE_CODES`; no source
  emits 3a or 3d), the meaning / how-to-say / role texts (2a, 2b, 2c, 3a, 3b and 3d carry
  `[placeholder wording]` until the claim words are settled), a claim entry for every code (`CLAIM_OF`: 1, 2a-2c, 3a,
  3c identified; 3b, 3d neutral as a placeholder ruling; nothing falls through to "tentative"), the test sets
  `orbitrap` / `tof-provisional`, the legacy maps (trunk 4c / 4d -> 4b; the external MS2 review table's 4c -> 4b), the merge
  vote's private trunk codes and classes (unchanged), the internal pass's tokens and the colours. The pipeline still
  assigns only 3c, 4a, 4b, 5a, 5b (`LEVELS`). Readers now take a 2a-2c / 3a / 3b / 3d letter as a level of this
  scale instead of blanking the run as old-scale, so the vocabulary lands before any emitter. evidence.py,
  decide.py (`LEVEL_TEXT`), routes.py, iso_checks.py (`_READING_COLUMNS`), report.py (0.5.1), pdf_report.py (0.1.5),
  scripts/level_ledger.py and scripts/ab_compare.py (a pinned fallback copy for use without peaky) import it.
  Visible text: the claim tables' "levels" column reads `1 2a 2b 2c 3a 3c` for identified and `3b 3d 4a` for
  neutral, and the Read-me legend lists the new codes.
- **The why_code list lives with the level code**: `peaky/assignment/levels/vocab.py` (1.0.0) holds the closed list
  (with `below_consideration`; no `beyond_lock_reach`), plus `GROUP_MEANING`
  and `FIELD_GROUPS` (rejected_by: groups 1-2; untested: 3, 4, 6; ceilings: 5). `peaky/batch/why_codes.py` is a
  re-export under the same names.
- **The internal pass's tokens are renamed** before any public 3a / 3b / 3d exists: `routes`, `routes+listed`,
  `ladder`, `ladder+listed` (were 3b, 3a, 3d, 3a). They stay in memory (`inpass_level`); `anchor_kind` /
  `anchor_why` read as before. The golden fixture `tests/fixtures/levels/expected_levels_v1.csv.gz` carries the new
  tokens (838 rows, that column only).

### Fixed

- **A record-made merged row whose ion no pooled pair holds says so** (`levels.records.RECORD_NOPAIR_TEXT`, `held_rows`; `reporting.pdf_report` 0.1.4). Before, such a row (admitted_by `r3:`, a `record:` method or an `evidence_record_id`) read `no pooled pair: a batch-level re-read`, which it is not. Its evidence now reads `record-made row: no level (a record is no measurement of its own ion; no pooled pair holds it)` and its would_lift the record text. The level stays empty, as before. The report counts these rows on their own line.
- **The replay keys see the integration line's batch S/N verdict and slice axis** (merge of the replay layer
  on the integration line; `io_mascope` 0.10.2). A merge-only `assign.run` key now holds the batch's banded S/N
  verdict registered for the sample (`io_mascope.batch_snr_verdict`) and the one a stand-in inherits with its
  measured sample's snapshot, which the admission brightness and the scoring S/N path read: the same file under
  another verdict is a miss (a key with no verdict is unchanged). `fetch_slice_peaks`' key holds the axis correction
  registered for each sliced sample, which its `mz` carries: another axis model is a miss. An input either key
  cannot read makes the call a miss. `docs/REPLAY.md`: the status / ensure first-answer limit.

- **A targeted pick speaks for the batch only on its target units** (`docs/SAMPLING.md`
  §3h; `assignment/targeted.py` 0.2.0). The search windows are wide (partner steps, isotope bands both ways), so a
  targeted run also read many lines it was not picked for, with a restricted search; those readings reached the merge,
  the evidence levels, the gates, the unidentified and unexplained-blocked tables and the absence counts (on five real
  residual picks: a phantom merged row, a reader taken from a row ten other files hold, a line in the unidentified
  table). `targeted.merge_scope` (stamped by `assign.run` as the ledger column `merge_scope`): the searched rows on a
  target's unit span (± 6 ppm, never past halfway to the neighbouring unit; `sampling.pick_targets` now carries
  `mz_lo_lim` / `mz_hi_lim`), closed over the same neutral's M0 rows and the row links. `assign_batch` reads every
  targeted file through `targeted.merge_view` (out-of-scope rows `unsearched`, no reading) in its merge-side consumers;
  `n_files_searched` counts a targeted file only around its scope rows (`targeted.scope_intervals`). The per-file
  ledger keeps the other readings. On a real setup (16 full ledgers + 5 targeted picks) the merged ledger
  now equals the merge of the same picks' FULL ledgers under the same scope on every row, and its non-target rows
  equal the 16 files' own merge. New wiring tests (episode picks, episodic spans, trace-first full runs, the
  parallel worker, slice picks, the CLI / pipeline flag, the tolerance-widened searched span, `finalize` keeping
  `admitted_by`, two mutants a review found). The progress panel row reads "in all files that searched it".
  **The series neighbourhood**: the search windows also hold each target's homologous neighbours (every sum of up
  to `cfg.series_max_iter` signed steps of pass 2's units, under every partner step; `targeted.series_units`,
  `series_shifts`, `search_windows(series=, series_depth=)`, `SERIES_DEPTH`). On 10 real targets that passes 2-7
  committed in the full run, 7 read the same with the target windows alone (both pass-2 targets fell to Candidate and one
  pass-4 target was re-read: their full-run chain neighbours sat outside every window) and 10 of 10 with the
  neighbourhood; on the final code the five real Orbitrap picks take 0.42 of their full runs' wall time summed
  (0.23-0.74 per pick; the three-target pick 0.74), two TOF picks 0.42-0.51 (target windows alone: 0.20 / 0.28).
  `docs/SAMPLING.md` notes the TOF floor (cleanup ~23 s of a ~68 s targeted run).
- **The readers after the batch see a targeted pick as the batch does** (`batch/clustering.py`
  0.3.1, `reporting/pdf_report.py` 0.1.3). The clustering's unassigned bins counted every per-file row not
  `unexplained` as explained, so a bin every full file leaves unexplained left the unassigned set as soon as a
  targeted pick held a peak there (an `unsearched` row, or a reading outside its merge scope);
  `clustering.explained_mz` now reads each ledger through `targeted.merge_view` and drops `unsearched` rows. The PDF's
  pooled role tables read the view and leave unsearched rows out, and its mass-defect QC figure takes the brightest
  full file's ledger when the batch has one. The pooled tier calibration and the vote's evidence class keep reading
  the full targeted ledger, on purpose (`docs/SAMPLING.md` §3h); a post-hoc re-level from disk
  (`levels/context.source_inputs_from_run_dir`) still reads the per-file CSVs as written and must apply
  `targeted.merge_view` (noted, not changed here). New tests: the merge scope's fixed point, the sideband hold, the
  episode evidence and the merged isotope guard reading the view, the view rebuilt after the per-file rewrite.

- **The coverage rule, repaired: one admissibility rule for the file and the selection; a file and its slices are
  one file** (`docs/SAMPLING.md` §3g). (A) Admission is additive in brightness:
  a peak is eligible for formula search when `height >= the file's gate` OR `brightness_sn >= admit_bright_sn` (5,
  `PassConfig.admit_bright_sn`, the batch's bright bar) OR it persists (`admission.admit_labels`, ONE function for
  `admissible` / `stamp_admission` and the batch selection's `sampling.admissible_rows`); `assign.run` stamps
  `brightness_sn` with `sampling.ledger_brightness` (the selection's S/N policy: the file's verdict, the batch's
  banded verdict where the file cannot judge its column; a time slice carries the brightness the selection read);
  `admitted_by` gains `brightness`, the per-file stats `admitted.brightness`; a single-sample run admits by its
  own S/N verdict too (`PassConfig(admit_bright_sn=None)` switches the path off, in a batch as well). (B) HELD = bright AND admissible in
  ONE row of a selected spectrum (`bright_rule(admissible=)`); the residual targets, the cover of them (S/N,
  frac_of_max, admissibility and min_height off the same row -- before, a sample's best S/N and best height were read
  apart) and the not-held reasons use it, so `no_bright_spectrum_assignable` now accounts for the persistence path.
  (C, D) The rule counts FILES: a slice adds brightness evidence to its parent (`sampling.file_ids`; n_bright,
  classes, `n_spectra`; `n_virtual_samples` beside), and the merge keeps one reading per file (the one from the
  spectrum where the ion is brightest, `slice_readings` on the merged row; a slice never adds a file or a vote; the
  vote's pooled evidence counts the parent). (E) Without the local scorer (`PEAKY_LOCAL_SCORING=0`) a slice is never
  picked and a unit bright only in such slices is named `slice_needs_local_scoring` (the batch no longer crashes). (F) Per-file
  ledger rows on a single-spectrum unit carry `single_spectrum`; the merged ledger and `tables/unidentified.csv`
  carry it. (G) Slices are read only when the residual stage runs, after the cover and the episode stage, for the
  long files where a slice could hold a unit the picks do not (`assign_batch._slice_candidates`: S/N_file x
  sqrt(L / l_min) >= 5 on a peak of no held unit; every long file whose column is not the server's), with an
  estimate (files, peaks whose time series may need computing, server time at 2-7 s per peak) logged and recorded in
  `selection.slices` before any read, no cap; a failed read sets `rule.slices_incomplete` and `rule_holds` False.
  (H) One definition of a single-spectrum-only pick (`sampling.single_spectrum_only`) for the record and the residual
  stage's attrs. (I) Stale docs (OUTPUTS, ASSIGNMENT_DETAIL, the sampling module note); `REASON_NOT_SELECTED` (dead)
  removed. (J) Tests catch seven mutants earlier tests left uncaught and 28 of 28 mutants of this
  repair (`tests/test_coverage_rule_repair.py`). Measured on a 60-spectrum slice of the TOF campaign table (the
  run's 20x gate): the brightness path admits a median 67 more peaks per spectrum (q10-q90 39-91, mostly m/z
  400-800) and `no_bright_spectrum_assignable` falls 547 -> 0 (nostamp); on an Orbitrap S/N 5 is ~1.6x the edge
  and the gate 1x, so the path admits ~nothing there.

- **The batch S/N verdict never outlives its run; a decoy arm is judged as its real arm.**
  `assign_batch.run` registers the batch's banded S/N verdict inside a try/finally
  (`_clears_batch_snr_verdict`, `_register_batch_snr`): the ids it registered are cleared on any exit, returned or
  raised (before, only a return cleared them, and only the axis ids -- none when the run had no time series); a
  stale verdict on the run's samples is cleared when it starts. A stand-in registered with a measured sample's
  snapshot (a decoy arm) now reads the batch verdict that sample was judged by (`snr_decided_by` 'batch'), or one
  registered under its own id (`io_mascope._inherited_batch_verdict`); before, it read none. Tests now catch each of
  the mutants earlier tests left uncaught: the pipeline's and the pooled path's `finally`, the start clear,
  the registered-ids clear, the batch view judging a < 30-peak file again and the decoy arm.
  Notes: the registry's thread behaviour (MCP jobs in one process; `io_mascope` module note); two claims corrected
  -- the TOF clump cuts' 2 HWHM separation holds per pair, not per group (21 of 1,347 cut adjacent pieces sit a
  median < 1.7 HWHM apart, e.g. m/z 324.066), and the 0.65 bar's margin at the bottom is thin (lowest real TOF
  file 0.664, 9 of 1,611 below 0.70).

### Changed

- **THE COVERAGE RULE: every unit that reaches S/N 5 in any spectrum is held -- bright in an assigned spectrum -- or
  named with its reason** (`docs/SAMPLING.md` §3g). `sampling.bright_rule`
  builds the universe (every observable, else 6 ppm bin, with a row at `BRIGHT_SN` = 5 in some spectrum: prevalence
  >= 1, a unit bright in one spectrum is tagged `single_spectrum`; classes persistent / episode / single as the rule
  scorer reads them). The episode stage keeps its structure and reads brightness: detected at S/N >=
  `EPISODE_BRIGHT_SN` 3 (the 3-sigma detection limit; was 3x edge), qualifying at `BRIGHT_SN` (was
  `EPISODE_MIN_X_EDGE` 5x edge). The residual stage targets every universe unit not held after the cover and the
  episode stage (present below S/N 5 in an assigned file no longer counts), unexplained by the stamp and not a
  confirmed sidelobe, each covered where it is bright (S/N >= 5, >= 50 % of its maximum S/N, above that file's
  admission gate); `RESIDUAL_K_MAX` is None (a cap that binds is flagged, `residual_cap_warning`), `K_MAX` stays the
  cover's gain-stop companion only. `batch_summary.selection.rule` (`coverage_rule_record`) records the universe by
  class, held after each stage, spectra added and single-spectrum-only picks per stage, the not-held units with ONE
  reason each (`tables/rule_not_held.csv`: cap_bound, sidelobe, explained_by_stamp, below_min_cps,
  no_bright_spectrum_assignable, residual_stage_off, no_time_series) and an estimate of the extra spectra and wall
  time holding them would take. **Knobs**: `--bright-sn` (batch and pool; `bright_sn=` on `pipeline.run_batch` /
  `run_pooled_batches` / `assign_batch.run`) replaces `--residual-min-x-edge` and `--episode-min-x-edge`, which now
  stop with what replaced them; `--residual-k-max` defaults to none. Brightness and units are computed once per
  run, before the cover (`select_cover_samples(units=)`). Trace-first keeps the former residual cap
  of 10 files (`TRACE_FIRST_RESIDUAL_K_MAX`). Measured on stored tables (selection functions only, the
  reference runs' admission gate, no stamp): an Orbitrap campaign (1,991 spectra) has 3,527 bright units (3,047 /
  293 / 187 persistent / episode / single), held 84.1 % after its 13 cover files, 87.1 % after +16 episode files and
  100 % after +189 residual files (64 single-spectrum-only); a TOF campaign (1,611) has 3,477 (2,090 / 216 / 1,171),
  held 47.3 % / 61.2 % / 73.8 % after 30 / +124 / +178 files -- its batch-derived admission gate (20x the noise
  edge) refuses 1,105 of the 1,348 targets in every spectrum where they are bright, so 910 units are named
  `no_bright_spectrum_assignable` (without the gate: +762 residual files, every unit held). The residual blocks and
  `residual_bins.csv` gain `n_held`, `n_present_only`, `by_class`, `n_unassignable`, `n_left_by_cap`,
  `n_single_spectrum_only_picks`, `max_sn` / `klass` / `single_spectrum` (`max_x_edge` gone); the floor record is
  `min_sn`.
- **Long files' time slices are wired into the selection** (`docs/SAMPLING.md` §3f). With the roster's
  file lengths, `assign_batch.run` (defaults `--slice-above` 60 / `--slice-min` 30, now its own defaults too) reads
  every longer file's slices (`io_mascope.fetch_slice_peaks`) into the coverage rule's table as virtual samples
  beside the file averages (the cover and the episode stage read the averages only). A slice's brightness follows
  its file's S/N verdict (`sampling.brightness`: a server file -> the file-scaled slice S/N; a fallback file -> the
  counting S/N of the slice's heights; slices never enter the batch verdict). A slice the residual stage selects is
  assigned from its own peak table (`assign.run(peaks=, scoring=` the file's snapshot`)`, serially, offline), with
  `signal_to_noise` = the brightness the selection read, and its per-file ledger rows carry
  `parent_sample_item_id`, `slice_t0`, `slice_t1`. `selection.slices` records the plan and the fetch (a failed read
  is a WARNING and the rule reads the averages only); `extra.slicing.wired_into_selection` is now true.

- **Brightness and observables repaired: clump cuts need ions 2 HWHM apart; a sparse file is
  judged by its batch, never its file-wide rho; the banded bar is 0.65** (`docs/SAMPLING.md` §3d, §3e).
  - *Two resolved picks are >= 2 model HWHM apart* (`timeseries.CLUMP_MIN_SEP_HWHM`; `split_same_sample_clumps`
    and the merge's cut in `align`). The clump split counted same-spectrum pairs from the 0.4 HWHM fit floor, and on
    an Orbitrap campaign 39 of its 60 cut pairs sat < 1.7 HWHM apart (median 1.44, near-equal heights, in every
    spectrum, clustered at m/z 250-280 and 400-410): one ion read twice, since the picker gives one maximum for two
    equal peaks closer than ~1.7 HWHM. A pick now pairs with the nearest pick of its spectrum >= 2 HWHM above it (a
    close pick between two ions does not hide them). Measured (0.4 floor -> 2 HWHM bar): Orbitrap campaign 4,172 ->
    4,132 observables (4,112 with no split), bins cut 54 -> 15, cut pairs 2.0-3.7 HWHM apart (q10-q90); its cover
    keeps k 13 with 10 of 13 files in common with no split (8 before), episodes 8 files, residual 8 targets on 6
    files (5 in common). TOF campaign 15,670 -> 15,694 observables; 372 of the 381 multi-ion clumps cut (9 left, each
    in every spectrum with 1.5-2.0 picks 1.1-1.7 HWHM apart); rows sharing their unit with another pick of their
    spectrum 4.2 % -> 6.7 % (63.0 % with no split); cover k 30 at 48.3 % either way. The merge (offline on the TOF
    run's 40 ledgers): clusters holding two readings of one file 98 -> 78 (10 at the 0.4 floor), merged rows 4,587 ->
    4,656 (4,691); the Orbitrap run's merge is as before the split (2,280 rows). The module notes no longer say
    the Orbitrap pairs are two ions ("not ringing sidelobes" stands, but they are one ion read twice) nor that split
    ions never share an admission / trace window: true on a TOF for the pairs that justified each cut (114-213 ppm
    apart; per pair, not per group: 21 of 1,347 cut adjacent pieces sit a median < 1.7 HWHM apart), not on an Orbitrap (cut pairs
    5.0-11.2 ppm apart, 21 % under 6 ppm).
  - *Too few bands: the batch verdict, never the file-wide rho* (`local_scoring.assess_snr(batch_verdict=)`,
    `batch_verdict_of`, `SNR_BATCH_MIN_FILES` 3, `decided_by` 'batch' / 'too_few_bands'). The file-wide rho is the
    statistic the m/z confound breaks: TOF files thinned to 60-200 peaks were refused by it in 116-130 of 162 and
    read at a counting S/N of 0.12 (median). `assess_snr_batch` forms the batch verdict from the median band rho of
    the files the bands decided (>= 3 of them) and every file that cannot judge itself (< 3 qualifying bands or
    < 30 peaks) takes it; without one it keeps its server column unjudged. Measured on the same thinned files: 162 of
    162 'batch/server' (alone: 'too_few_bands/server'). The per-file scorer reads the same verdict:
    `assign_batch.run` registers the brightness record's `batch_verdict` (`io_mascope.set_batch_snr_verdict`, handed
    to spawned workers, cleared when the run returns), so selection and scoring cannot disagree on a sparse file.
    `assess_snr(table)` alone is unchanged for a file the bands decide; a table without m/z is no longer judged
    file-wide (unjudged, or the batch verdict). The brightness record gains `batch_verdict`, `band_min_spearman`.
  - *The banded bar is its own constant, `SNR_BAND_MIN_SPEARMAN` = 0.65* (the file-wide `SNR_MIN_SPEARMAN` 0.5 is
    recorded and decides nothing). Real columns clear it: the TOF campaign's 1,611 files read >= 0.7106 at the 1st
    percentile (min 0.664; 9 files below 0.70, so the margin at the bottom is thin), an Orbitrap campaign ~1.0, a TOF bench file 0.99; all 1,611 stay 'server'. A column
    tracking height only in the top 30 % of each band is now refused in 61 of 162 thinned TOF files and 42 of 166
    Orbitrap files (0 of either at 0.5), top 20 % in all. The module note states what the banded test cannot see --
    a scale factor between bands (S/N x a random 10^+-2 per band passes in 162 / 162 and 166 / 166) -- and why that
    is acceptable for brightness; across the TOF campaign's 25 Th band edges the implied noise (height / S/N) steps
    a median 0.17 dex between adjacent 5 Th sub-bins against 0.15 dex inside a band.
  - *The width guard's blind zone, documented*: a model up to ~1.75x too wide passes, and at 1.5x on the TOF
    campaign it merges units (15,694 -> 12,998), raises the cover's coverage 48.3 % -> 53.9 % and counts fewer
    bright units apart (3,477 -> 3,186; at the 0.4 floor 3,500 -> 3,413).
  - *A note on the merge*: single linkage can still re-join a split residual target with a neighbour no file reads
    together with it (no same-file pair to cut on) where split units sit within the merge window -- an Orbitrap
    matter; not counted, no code acts on it.
  - New tests pin four mutants earlier tests left uncaught: the valley read against the smaller side's mode, the
    residual territory read against every unit, the band spread read on height, and the verdict as the banded rho
    alone (never max(band, file)).

- **Minor fixes to the brightness/observables work.** `batch_summary.selection.brightness` is
  written on every selection path (trace-first, a pooled run's and a caller's own `sample_ids`), not on the cover
  branch only. New tests pin the trace-first residual scope's 1.5 mDa floor (`traces.MZ_FLOOR_DA`) and the width cap
  read at a group's centre. The module notes and `docs/SAMPLING.md` describe their measurements instead of naming
  private audit scripts, and the widest single-bin unit before the clump split reads 9.4 FWHM (was "up to 8").

- **Multi-ion clumps are split into ions; selection units no longer nest 6 ppm bins**
  (`timeseries.split_same_sample_clumps`, `observable_ids(split_clumps=True)`;
  `docs/SAMPLING.md` §3e). On a TOF campaign 381 single 6 ppm bins merged ions the picker resolves in every spectrum
  (a median 2.84 picks per spectrum, 6.5 FWHM wide) and held 62 % of the rows, so no ion inside could become a
  residual target. With the width model trusted, an observable may hold two resolved picks (>= 0.4 HWHM apart) of
  one spectrum in at most 2 % of its spectra (`CLUMP_MAX_SHARE`); above that it is cut at the step separating the
  most such pairs, among those the one whose sides co-occur best, and only where the cut divides two ions (sides
  co-occurring >= 0.5 of independent presence, or a density valley; `CLUMP_MIN_COOCCUR`, `CLUMP_VALLEY_*`) -- never
  through one drifting ion. Measured: TOF campaign 14,347 -> 15,670 observables, the 381 clumps gone, rows sharing
  their unit with another pick of their spectrum 63.0 % -> 4.2 %; 769 observables keep a minority second pick
  (2-12 % of their spectra) inside the range a persistent ion drifts over, which no m/z cut separates (a time-aware
  split would). Orbitrap campaign: 4,112 -> 4,172 observables (54 bins cut: co-occurring doublets a median 1.4 HWHM
  apart); its cover keeps k 13 with 8 of 13 files in common, the residual stage covers its 7 targets with 5 files
  instead of 6.
  Consumers audited for non-nesting units: the merge (`align(resolution=)`, passed by `run`) cuts a merged cluster
  holding two resolved readings of one file by the same rule (offline on a TOF run's 40 ledgers: such clusters
  98 -> 10, merged rows 4,587 -> 4,691); membership widening stops halfway to the neighbouring unit
  (`sampling.unit_territory`; `residual_bins.csv` gains `mz_lo_lim` / `mz_hi_lim`, the episodic spans carry the
  same limits) for the trace-first residual scope and the episode row flag; the admission occurrence and the trace
  index are per-pick windows and take no unit (unaffected); `covered_by` stays keyed on the observable, and
  `residual_bins.csv`'s `bin` can now repeat across rows.

- **The width-model guard catches a model 2x too wide** (`sampling.width_model_check`;
  `docs/SAMPLING.md` §3e). The R(200) range and the 0.3-HWHM closest-pick bar passed models up to 4x too wide on a
  TOF campaign, 2.5x on a TOF file table and 6x on an Orbitrap batch. New third check, tied to what the model does on
  the batch itself: a picker does not report two maxima much closer than the true HWHM, so over the peaks where the
  model sets the observable gap, the peaks whose nearest same-spectrum neighbour sits < 1 model HWHM away, per peak
  at 1-2 HWHM, must be <= 1/8 (`WIDTH_HOLE_MAX`; read with >= 50 reference peaks and >= 5 % of the peaks within 2
  HWHM). Measured: true models 0.029 (TOF campaign) and 0.068 (TOF file); 2x models 0.249 and 0.496 (refused);
  detectable from ~1.75x; on the Orbitrap a wider model changes no unit up to 3x (not judged there) and is refused
  from 4x. `selection.width_model` records the hole ratio and its bar beside the spacing and its bar.

- **The scorer's signal-to-noise test is read within m/z bands** (`local_scoring.assess_snr`;
  `docs/SAMPLING.md` §3d). A S/N is height over the local noise, and on a TOF that noise falls ~55x across
  the m/z range, so the file-wide rank test (Spearman of S/N against height >= 0.5) refused a real S/N column in
  1,360 of 1,611 files of a TOF campaign (file-wide 0.40-0.53) and the counting-statistics fallback it fell to read
  the median picked peak at S/N 0.12 (heights that are not counts). The column is now judged by the median
  within-band Spearman over 25 Th bands with >= 20 peaks and >= 0.5 decades of height spread (`SNR_BAND_TH`,
  `SNR_BAND_MIN_PEAKS`, `SNR_BAND_MIN_DECADES`); with fewer than 3 such bands (`SNR_MIN_BANDS`) the file-wide rho
  decides as before. The verdict records both readings and which one decided (`spearman_file`, `spearman_band`,
  `n_bands`, `decided_by`; the scoring snapshot carries them as `snr_decided_by`, `snr_spearman_file`,
  `snr_spearman_band`). New `assess_snr_batch(peaks_by_sample)`: per-sample verdicts plus a batch summary (the median
  deciding rho, the sources, how each file was decided) -- the one function the selection's brightness reads and the
  TOF error model's gate is to call. Measured: the TOF campaign goes from 251 server / 1,360 fallback files to 1,611
  server (banded 0.75-0.82), its bright rows (S/N >= 5) from 5.8 % to 34.4 %; an Orbitrap campaign stays server in all
  1,991 files with the same S/N values; a TOF bench file stays server (file-wide 0.71, banded 0.99). **This changes
  TOF line scoring**: a TOF file whose column passes only within bands is now scored at the server S/N, not the
  counting S/N. Its effect on the scorer's sigma and on the TOF stack's error-model gate is verified when that stack
  is merged, not here. `sampling.brightness` reads the verdicts through `assess_snr_batch`; its private
  within-band diagnostic and `BRIGHT_BAND_*` constants are gone.

### Added

- **`tables/rule_units.csv`: the coverage rule's whole universe** (`docs/SAMPLING.md` §3g, `docs/OUTPUTS.md`;
  `sampling.rule_units_table`, `RULE_UNITS_COLS`, `STRAY_HWHM`; `batch/sampling.py` 0.12.3). One row per unit
  bright (S/N ≥ 5) in some spectrum, held or not: the universe columns, `held`, `held_by` (every selected
  spectrum that holds it, stage then pick order; a slice keeps its own id), `held_stage` (cover / episode /
  residual / slice / trace-first), `targeted` (only targeted picks hold it), `not_held_reason` (the
  `rule_not_held.csv` code) and `stray_of` (a single within 1.5 model HWHM of a persistent unit absent from its
  spectrum: the audit scorer's stray single, named only with a trusted width model). A targeted pick is named a
  holder only through a row on its target spans (its merge scope's first step); `held` is unchanged. The join
  key between the selection's units and the traces for the unassigned record. `rule_not_held.csv` is
  unchanged; its rows are the new table's not-held rows.
- **Targeted assignment of the extra picks** (`docs/SAMPLING.md` §3h; `assignment/targeted.py`).
  `assign.run(target_windows=)`: the target spans widen into search windows (span ± the isotope envelope both
  ways ± the partners under the run's channels); pass 0 and the pass-1 grid still search the whole file (the
  calibration backbone), every admission-gated proposer after the calibration admits only the windows
  (`admission.admissible` ANDs `in_target`; pass 1 asks `targeted=False`), pass 7 scores only certificates
  with a member in a window; scorer windows and sigma are untouched. The ledger keeps every peak: rows outside
  the searched set are role `unsearched` (`ledger.ROLE_UNSEARCHED`) with no reading; `targeted` / `in_target`
  columns; `stats.targeted`. `assign_batch`: episode, residual and slice picks run targeted on the units they
  newly hold (`sampling.pick_targets`; a residual pick also its `covered_by` targets, an episode file its
  episode's units), cover files unchanged; merged rows gain `n_files_searched` / `n_files_targeted` and
  `n_in_all_files` divides by the files that searched (a targeted file's silence is no evidence);
  `batch_summary.selection.targeted`; `--targeted / --no-targeted` (`batch`, `pool`).

- **The selection counts observables, not 6 ppm bins, when the batch's peak-width model is known and plausible**
  (`timeseries.observable_ids`, `sampling.unit_ids`, `sampling.width_model_check`; `docs/SAMPLING.md` §3e). An
  observable is the gap rule at max(6 ppm, 0.4 x HWHM(m)) from the measured width model (FWHM in Th = coef *
  m^exponent), and no observable is wider than one FWHM (`timeseries.OBSERVABLE_MAX_FWHM`): the pairwise gap chains
  (on a TOF batch the gap rule alone made units up to 21.6 Th wide, 813 wider than 2 FWHM), so a wider group is split
  at its largest internal 6 ppm bin boundary, recursively; a single 6 ppm bin is never split (observables nest bins).
  On an Orbitrap the observables are the 6 ppm bins (a 1,991-spectrum batch: identical ids, the same cover, episode
  and residual picks); on a TOF (R ~ 7,700) one ion is no longer 4-6 bins (a 1,611-spectrum batch: 25,514 bins ->
  14,347 observables; the cover still hits k_max 30, at 42.6 % instead of 29.5 %). Before the universe is grouped, a
  width-model guard checks R(200) against the instrument class's plausible range and the spectra's own
  nearest-neighbour spacing against 0.3 model HWHM (the trace-first sanity band); an implausible model (e.g. a TOF
  read at R(200) = 323) is not used by the selection (bins, `selection.width_model_untrusted` with the reason).
  `assign_batch.run` hands the guarded model to the cover, the episode stage and the residual stage; without one
  every stage picks exactly as before. Downstream, "on this unit" is membership in the unit's m/z span over the
  batch (`sampling.in_unit_spans`), not a distance to its centroid: the trace-first residual scope and the episode
  row flag for a row without a peak id. Outputs: `batch_summary['selection']` records `unit` (also in its `episodes`
  and `residual` blocks), `units` per stage, `width_model`; `tables/residual_bins.csv` gains `observable` (its `bin`
  stays a 6 ppm bin number) and `mz_lo` / `mz_hi`; the episode universe records `episodic_spans` (was
  `episodic_mz`). `observable_ids` / `observable_gap_ppm` take `tol_ppm` explicitly. The batch time series is
  unchanged; the merge and the admission table still bin at 6 ppm.

- **A peak's brightness is the S/N the line scorer judges it at** (`sampling.brightness`, `BRIGHT_SN = 5.0`;
  `docs/SAMPLING.md` §3d). "x noise edge" is not S/N and differs ~30x between instruments. Per spectrum,
  `local_scoring.assess_snr` (imported, with `SNR_MIN_SPEARMAN` and `poisson_snr`) decides the column: a server S/N
  that tracks height is used as is (a row without a value is not bright: the scorer has none either); a refused
  column is replaced by the counting S/N `poisson_snr(height, edge)` exactly as the scorer scores the file; a spectrum
  with no S/N falls back to the labelled edge multiple. The JSON-ready record lands in
  `batch_summary['selection']['brightness']`. On a TOF campaign batch the scorer refuses the server column in 1,360
  of 1,611 spectra, and the counting S/N there is not a S/N (heights are not counts: median picked peak at S/N 0.13);
  the record flags it (`poisson_units_suspect`) and keeps the within-m/z-band S/N-height correlation (0.75-0.84) that
  says the server column is a S/N with an m/z-dependent noise. The selection stages do not read brightness yet. The
  pooled run's trimmed time series now keeps `signal_to_noise` (`pipeline.TS_COLS`); it was dropped before the
  assignment.

- **Long files cut into time slices (virtual samples; recorded, not yet wired into the selection).** A file
  (sample item) longer than `--slice-above` minutes (default 60) is planned as `--slice-min`-minute slices (default
  30; 0 turns either off), each a virtual sample `<sample_item_id>@<t0>-<t1>` (seconds) dated the file's start + t0;
  a tail under half a slice joins the last one (`batch/slices.py`, `plan_slices`). `io_mascope.fetch_slice_peaks`
  reads every slice with the server's time-ranged peaks read and returns a table with a batch peak table's columns
  (plus `parent_sample_item_id`, `slice_t0`, `slice_t1`, `height_file`, `signal_to_noise_file`, `sn_source`). A
  ranged read leaves out the peaks whose per-scan time series is not computed yet; `ensure_peak_timeseries` lists
  them, tries the SDK's `compute_peak_timeseries` and, when it fails (HTTP 400 on a server that refuses its
  listing read), computes them one `get_peak_timeseries` request at a time with a resumable ledger
  (`<cache>/<sample>/timeseries_ledger.v1.jsonl`; a peak the server refuses -- HTTP 400 / 404 / 409 / 422 -- is
  recorded and skipped, an HTTP 500 that outlasts the retries is recorded `failed-transient` and asked again next
  run, and the API's own 403 stops the run with nothing recorded, `SlicePermissionError`). The server's
  `signal_to_noise` in a ranged read is the whole file's by design (measured: all 41,040 peak-window values of an
  18.2-h file bit-equal to the file read's, while the window heights had a median of 0.33x the file's, a 90th
  percentile of 2.6x and 26 % zeros), so a slice's S/N is the file's x (slice height / file height) x
  sqrt(slice / file length), decided PER PEAK (`slices.sn_sources`): `file_scaled` by default, `window` only
  where the peak's file S/N is known and the window's differs from it, NaN for a peak missing from the file read
  (`unmatched`) or without a file S/N (`none`); the counts per path are in the result. The slice caches are keyed
  on the server's current peak list (count + hash of the sorted peak ids, `peak_list_fingerprint`, read every
  call): a re-pick discards the cached slice reads and the ledger lines of vanished peaks and computes what is
  missing; `--refresh-slice-cache` discards them on demand. Cache writes are atomic (temporary file +
  `os.replace`; an unreadable cache file is read again), one run at a time works on a sample (`slices.lock`,
  `fcntl.flock`; a second run waits, up to 2 h), and slice rows carry the parent sample's axis correction like
  `fetch_peaks` (`mz`; the server's value in `mz_server`). The flags are
  recorded in `run_manifest.json` (`extra.slicing`, `wired_into_selection: false`). Measured on an 18.2-h Orbitrap file (1,140 peaks): 77
  (6.8 %) reach S/N 5 only in some 30-min slice; its 690 missing time series took 38 min (3.1 s per peak), once.
  docs/SAMPLING.md §3f.

- **The mass axis's bound per m/z, and the F2 note on TOF rows beyond the calibrated span** (`peaky.assignment.levels.axis`;
  batch.tofaxis 0.5.2; assign_batch 0.13.8; `docs/EVIDENCE_LEVELS.md` §1.4). One function, `axis_at(summary_or_axis, mz)`,
  gives a position's state against the batch's axis and its mass bound. On a TOF the state is `in_span`, `margin`
  (none yet: the margin is not measured, so trusted = in_span), `beyond` (side above / below, or `self_only` for an
  untrusted self-calibrated stretch with d = 0) or `no_axis`. The bound is B = 3 sigma_in in the span and
  sqrt((3 sigma_in)^2 + E(d)^2) past it. E(d) is the measured maximum held-out calibrant error by distance past the
  span: 8.01 / 9.10 / 13.42 / 15.19 / 15.82 / 16.04 ppm for 0-25 / 25-50 / 50-75 / 75-100 / 100-150 / 150-250 Da,
  held beyond 250 Da. It is recorded on the axis as `mass_axis.tof_axis.extrap`, a lower bound with its source. On
  an Orbitrap the lock-domain states (`in_span` / `carried` / `beyond` / `no_window`) are written read-only, with no
  level effect. `tables/axis_bound.csv` holds one row per Da over the batch time series' m/z range, and
  `batch_summary['axis_bound']` is its header. On a TOF batch with a fitted axis, every pair the levels mark
  `tof_above_span` or `tof_below_span` with d > 0 names every other reading of the run's level space within +-B of its pooled pair
  m/z, after the decision. `tables/evidence_levels.csv` gains the trailing columns `axis_d_beyond_da`,
  `axis_bound_ppm` and `axis_readings`. The merged ledger copies them as `axis_ambiguity` (the count and the
  nearest five; never a claim of uniqueness) and `axis_alternatives` (JSON), and appends the nearest five to
  `alternatives` as `axis: <neutral> <adduct> +x.x ppm`, keeping the old text as an exact prefix. A TOF batch with
  no fitted axis flags every merged row "no fitted TOF axis: mass bound unknown". The text names the side of the
  span; below it E(d) is the curve measured above, and `bound_source` says it is unmeasured there. A second stamp
  of the same ledger replaces its own entries. On an Orbitrap `axis_trusted` is null on `carried` rows until the
  level rule on the edge carry is built. The header points to the scorer's mass-error model (`gate`) and names
  the first listed reference ion above the top anchor the fit did not keep (`reach_stop`). Reading, tier, level
  and claim do not change; Orbitrap ledgers are unchanged.

- **The nitrate acid cluster `[M+HNO3+NO3]-` as an evidence-gated side channel** (`peaky.assignment.acid_clusters`;
  `chemistry.ACID_CLUSTER_CHANNELS`; `docs/REAGENTS.md` §3b). The NO3 profile declares the cluster Y.HNO3.NO3- as a
  side channel. It is the same ion as the organonitrate reading (Y + HNO3) `[M+NO3]-`, so it is a decomposition
  alias with no server mechanism: `assign.run` routes it past the mechanism check, never into `mechanism_ids`
  (`PassConfig.acid_cluster_channels`). Declaring it opens nothing. Each file runs a gate at pass 3 on the anchors
  passes 0-2 committed on `[M+NO3]-`, leaving out chained anchors (Y where Y - HNO3 is also an anchor). The gate
  counts self-referenced +HNO3 pairs against 14 symmetric decoys that start beyond the file's own picker spacing.
  A decoy in a partner's shadow is not counted, and the decoy rate has a floor. The gate also needs the pairs to
  be specific against the nitrogen sibling offsets HNO2, NO2-H, NO3-H and NO-H. It opens at obs >= 4,
  p <= 1e-3, obs >= 2x the decoy expectation and spec >= 1.5. The channel acts only in an open file on a
  TOF-class run, and there the file prints one reading per ion. An anchor's unexplained partner is committed as
  Y `[M+HNO3+NO3]-` (`cluster:HNO3`, pass 3). A committed same-ion organonitrate at a partner position is
  relabelled the same way, whichever pass committed it (the new `acid_clusters` stage after `element_evidence`).
  Ion, scores and ppm are unchanged, and the organonitrate stays in `alternatives`. A partner committed to
  another ion is never displaced. On Orbitrap and unknown-class runs the gate is recorded with `acted: false` and
  the ledgers do not change. A cluster row is never a second channel, route or anchor of Y, in the tier pass or
  on the evidence scale, and it reads at most `ion` (4b); nor does it borrow Y's channels for its own tier (a tied
  cluster row stays Candidate where Y has `[M+NO3]-` and `[M-H]-`, as the organonitrate reading would). A relabel
  restamps the row's isotope children (`ledger.restamp_children`), and committed cluster rows never enter the
  run-wide levels grid (only the TOF same-ion twin rule adds the channel there). Measured at pass-3 time on stored ledgers:
  - chamber alpha-pinene + O3 nitrate TOF bench: 12 of 18 files open on the four days from +25 to -25 C, 1 of 6
    at -50 C;
  - ambient nitrate TOF: 0 of 40 (spec at most 1.32, where the plain pair test opened 31);
  - ambient Orbitrap nitrate batch: 0 of 8.

  Records: per-file `acid_clusters` in the file's stats and `per_file[]`, which includes obs, decoys, siblings,
  spec, open, acted, committed / relabelled / conflicts and the readings, plus `final` (the channel's rows left after
  the later stages; a reading the mass gate cleared is marked `kept: false`). An acting file also lists the channel in
  its `side_channels`. `batch_summary['acid_clusters']` holds the run's pool, and the merged ledger has an
  `n_files_cluster` column where some file read the ion as a cluster. `--side-channels none` closes the channel.
  Not reached: a cluster whose anchor the file never committed (the -50 C pinonic-acid cluster at m/z 309.09).

- **The TOF coverage work integrated: one reading of a TOF M+1 line and one formula space at each seam.** The TOF
  error model's 13C-line guard (`passes.core.iso_line_of_committed`, the one that keeps the wider band from
  restoring a parent's M+1 as an M0) reads a TOF M+1 as the TOF isotope scoring does -- the parent's whole nominal
  +1 share, explained up to the run's M+1 ceiling at its height (`tof_m1`), never under the classic 3.5x -- so a dim
  TOF M+1 at 3-9x its share stays the parent's line. The local scorer composes both records: the error model's
  per-line sigma widens the mass terms still read (the ion's own line, resolved heavy lines; the line-absent rescore
  too), a minor line's mass term stays 0. The TOF self-calibration enumerates the run profile a TOF file judges on
  (`assign_batch._axis_context`: the strict small-acid band on a negative-mode run) and counts the band's acids among
  its competitors, never its calibrants (batch.tofselfcal 0.1.2). Orbitrap and unknown-class runs are unchanged.

- **A TOF error model: one S/N-aware sigma for the gate, the scorer and the grid** (`peaky.assignment.tof_error`;
  `docs/MASS_AXIS.md`, `docs/ASSIGNMENT_DETAIL.md`). On a TOF-class batch with an applied axis every mass-gate band
  is judged per reading at max(the calibrated sigma, min(2 ppm, sqrt(s_ion^2 + g(m)^2 + k^2/SNR))) at the sample
  peak's own S/N: k measured without truth on the batch's isolated repeat readings (bootstrap spread, fixed seed),
  s_ion the applied axis's calibrants' leave-one-out sigma (self-calibrants, else reference ions), g the growth past
  the span; below the floor (k / (z_accept x cap))^2 the calibrated sigma stands. One sigma for the in-pass gate,
  the arbitration penalty (the ledger's S/N), the audit, pass 4, the pre-pass-4 demotion, the residual-tier
  demotion, the halogen-isotope recovery, the ion-only check, the reference-list rescue and the siloxane pin; the
  local scorer judges each matched line at max(its sigma, the model's) (not on a Poisson-fallback S/N) and the TOF
  grid reaches z_pattern x cap. The cap keeps the +-2-sigma band inside 4 ppm and the 4-sigma band inside the TOF
  grid. A committed M0's 13C / 13C2 line is never restored by it, and with the model a chain proposal (series /
  GKA / completion, pass 4's deep series) buys the 2..4 sigma band only where it grades High / Good -- the rows the
  end audit keeps.
  No model (fewer than 3 spectra / 100 readings, no applied axis, an S/N column that does not track height -- a
  field TOF's) or not a TOF: byte for byte as before. Recorded as `batch_summary.gate.tof_error`. The cap and the
  floor come from sweeps on a chamber nitrate TOF bench's mass-gate refusals with a field TOF checked (MASS_AXIS.md).

- **A self-calibrated TOF axis** (`peaky.batch.tofselfcal`; batch.tofaxis 0.5.0; `docs/MASS_AXIS.md`,
  `docs/EVIDENCE_LEVELS.md` §1.3). A TOF batch's axis is extended by its own persistent peaks: a ladder admits a peak
  only where exactly one ion composition of a competitor set (widened windows, radicals, the carry-over channel,
  81Br / 37Cl isotopologues, the reference list) lies inside a window as wide as the axis is uncertain there, that
  one a C >= 3 candidate of the run's context under the reagent profile's analyte channels (fail closed on a channel
  without an ion composition), its own M+1 sane and not an M-1 neighbour's 13C line. TOF-physics forms chosen by a
  median-absolute leave-one-out error (A + B/sqrt(m), and + C sqrt(m), which keeps rising above m/z 400); beyond the
  span a capped continuation (0.1 ppm/Da, 60 Da, then held), the 30 ppm cap judged over the batch's whole range.
  Adopted only under a guard (with a reference axis: >= 5 calibrants reaching >= 30 Da beyond it and agreeing with
  its ions; with none: >= 8 over >= 100 Da, leave-one-out sigma <= 2 ppm, a sparse context); otherwise the
  reference record stands byte for byte. Recorded as `mass_axis.tof_selfcal` and `tables/tof_selfcal.csv`. The
  levels get a `self-calibrated` scope (leave-one-out sigma <= 2.5 ppm or the 5a ceiling; a self-calibrant read at
  its leave-one-out error). On a chamber nitrate TOF bench it is adopted on 4 of 5 days with no calibrant against
  the reviewed lines; a field TOF (ambient air) abstains. Bounded (tofselfcal 0.1.1): a dense context (the density
  read on its m/z 300 window first) is not self-calibrated at all, and the formula space of a sparse one is
  enumerated to m/z 700 at most whatever the batch's peaks reach (a chamber bench day: 0.9 M strict compositions and
  ~1 GB down to 30 k and 0.2 GB, the same axis); the reference ions are judged at their leave-one-out prediction;
  the levels' leave-one-out sigma counts the clipped calibrants too; `a` is the axis's representative centre (it was
  the form's intercept, -42 ppm for a +4..+13 ppm axis, which a held axis's run window read); a same-air
  registration never replaces a self-calibrated axis.

- **The same air on a TOF** (`peaky.assignment.levels.sameair`; `docs/MASS_AXIS.md`, `docs/EVIDENCE_LEVELS.md`
  §1.3). A TOF-class `--corroborate` run dir on a TOF batch (or `level_source(..., same_air=)`) is the same
  instrument's other reagent channel. It registers the TOF axis -- a neutral the partner established on its own
  cluster, a committed trace here in >= 3 files, its heavy twin balanced by height, co-varying at the calibrated bar,
  joins the axis fit as an anchor near and beyond the last reference ion; the refit stands only when it extends the
  span (the `registered` record) -- and the same neutral through it, co-varying beyond
  each run's common trend at a bar the source calibrates against formula neighbours, is a positive fact
  (`tof_cross_fact`). `batch_summary.evidence_levels.same_air` records it (assign_batch 0.12.4). A TOF axis's
  `extrapolated` now allows the window's half-width beyond the span's end ions (an end ion's own peak sits at its m/z
  plus the axis offset; batch.tofaxis 0.1.1). On a TOF the acid twin of a cluster opens its split whatever rule of
  the space keeps the twin out (a minimum-carbon rule too), unless the twin is no closed-shell molecule.
- **Evidence levels on a TOF: the TOF test set** (`docs/EVIDENCE_LEVELS.md` §1.3). A TOF-class source whose batch
  fitted a TOF mass axis (`mass_axis.tof_axis`) is levelled instead of reading `NA` (merged levels; per-file TOF
  ledgers stay `NA`). Windows follow the axis at each pair's pooled m/z, widened by the pair's own position
  uncertainty; only heavy-dominated nominal lines test and only ³⁷Cl / ⁸¹Br lines confirm an element; silicon opens
  only on a siloxane-step chain, in the shadow space too; the HNO₃ twins join the split. Ceilings at 5a: m/z outside
  the axis's span, a committed reading outside its own window, a silicon reading off any chain. Positive facts: an
  own ³⁷Cl / ⁸¹Br line, or two routes co-varying beyond the run's common trend at a bar the run calibrates against
  formula neighbours (`tof_route_fact`); 3c needs one. A level resting on the context window says so
  (`window_outside`, a tag). A batch hands its fitted axis to its own levels (the level summary's `mass_axis`;
  assign_batch 0.12.3). Orbitrap output is unchanged.
- **Pass A of the levels in parallel** (`PEAKY_LEVEL_JOBS`, `competitors.q1_pass(jobs=)`): forked workers over chunks
  of pairs, the same result. `levels.lines.cand_lines` indexes arrays instead of the frame and memoises the fine
  structure (identical lines, ~3.7x faster in a benchmark of random formulas).

- **Pinned reference-list snapshots** (`peaky.lists`, `docs/LISTS.md`). A list imported from an external source is
  a schema-v2 snapshot with its provenance (DOI, record, file, the publisher's md5, retrieval time, licence) and a
  content hash; `peaky/data/peaklists/catalog.lock` pins every list's hash and `reflists.load_catalog` refuses a
  mismatch by name (`SnapshotIntegrityError`). A run never fetches a list: `peaky lists import <source>` does, offline,
  verifying the publisher's checksum and the exact header; `peaky lists lock | verify | show` manage the catalog.
  `--lists ID[,ID]` (`$PEAKY_LISTS`) on `peaky assign` / `peaky batch` activates a list by id; the run manifest,
  `batch_summary.json` and the single-sample manifest carry a `lists` block (id, version, sha256, roles, pinned,
  how activated). A user directory (`$PEAKY_LISTS_DIR`, default `~/.cache/peaky/lists`) holds non-bundled snapshots.
  First snapshot: `norman_sle_s22_epacons` (NORMAN-SLE S22, US EPA consumer-product suspects, Phillips et al. 2018,
  CC-BY-4.0; 1664 compounds). Each named context-list hit of a v2 list carries a *list specificity* tag (formula
  neighbours the list also names). A `both`-polarity list no longer flags MODE CONTRADICTS. The activation record
  gains `explicit` (the ids asked for by name).

- **Second pinned snapshot: EU biocidal active substances** (`norman_sle_s28_eubiocides`, NORMAN-SLE S28 EUBIOCIDES,
  Rüdel 2018, CC-BY-4.0; 160 substances, 141 with one structure). Its importer (`peaky.lists.importers.eubiocides`)
  keeps the list's EU Biocidal Products Regulation columns per species as display-only keys outside the content hash
  (`acronym`, `product_types.approved` / `in_review` with their Annex V labels, `phase_out`, `n_products_2018`), so a
  named hit can say what the substance is registered for. It names the isothiazolinone preservatives (MIT, CMIT, BIT,
  OIT, DCOIT), the antifoulants, repellents (DEET, p-menthane-3,8-diol) and material preservatives (IPBC, carbendazim,
  propiconazole) that the consumer-product list does not. Not active unless asked for (`--lists`).

- **Bright lines no output explains are listed, with the reason; an isotope contradiction is recorded (and, on
  request, keeps a reading off Assigned).** A batch writes `tables/unidentified.csv`: one row per m/z bin of the per-file rows bright in their
  file (>= 5x its noise edge) that end unexplained, are an isotope child / artifact of a parent the merged ledger
  does not hold Assigned, or are an M0 row the merge dropped -- with the files, heights, the own 13C carbon count,
  the 34S / 37Cl line states, the readings tried, a partner line, `why` and first / last spectrum
  (`batch/unidentified.py`; `batch_summary.json["unidentified_bright"]`, a PDF page "Unidentified bright lines",
  and the sheet of that name in the single-sample workbook). The merge records every per-file M0 row left with no
  merged row at its m/z and the gate that removed it (`tables/vote_drops.csv`). The new stage `isotope_guard` (and
  the same rule on the merged ledger, on the pooled facts) notes `isotope contradiction: <fact>` on an Assigned
  reading where the evidence levels' own isotope facts contradict it, and lists it in its record -- by default
  (`--isotope-guard note`) moving no tier; `--isotope-guard demote` makes it Candidate: its 13C carbon
  count outside the levels' band, an absent own 34S / 37Cl line predicted at S/N >= 10, or a 34S / 37Cl line it
  cannot explain while carrying no S / Cl (`assignment/isoguard.py`; docs/ASSIGNMENT_DETAIL.md §5.9); a file
  re-levelled on the batch's pooled calibration or on a calibration file's window (`--tier-calibration`) is
  guarded on that level's facts (`calpool.apply_pool`; the record's `source` is the file's `tier_calibration`:
  `pooled` / `campaign` / `lent`). `peaky relevel` runs no tier stage and so no guard. A line a merged row
  of another ion absorbed is a row of its own (`why = absorbed_by_merge`) where some file holds it as a separate pick
  at least 1 HWHM (the batch's width model) from the merged row's own pick. The guard binds only in a file (a
  batch) whose own 13C counts agree with their formulas on >= 90 % of >= 10 reference rows (High / Good Assigned
  rows with a tested count); elsewhere it records `facts_unreliable` and nothing binds (`isoguard.reliability`). A
  13C count does not bind where a pick 3-10 ppm off the 13C position carries >= 0.5x the predicted line (a blend),
  nor where no line is within 3 ppm at a predicted 13C S/N under 30 (untested). The record has one shape at every
  call site (docs/OUTPUTS.md: `mode`, `would_demote`, `held`, ...).

- **Every unexplained row says why: `blocked_reading` / `blocked_by` on the per-file ledgers,
  `tables/unexplained_blocked.csv` on a batch, and a `would_lift` on every row with no level.**
  Every exit between enumeration and commit used to drop its candidate without a trace -- the
  context filter discarded its reason, `commit_winners` skipped a sub-threshold winner with its
  arbitration frame, the labelled rescue's gates and the pass-0 ppm gate only logged, and a
  peak the grid box could not reach had no candidate at all -- so a bright line could sit as a
  bare 'unexplained' row (on one field campaign's 15N-nitrate and uronium batches, 140 missed
  truth lines at up to 80 kcps), and only an offline replay of every gate said why. The new
  `assignment/blocked.py` keeps those exits during a run (the context filter of passes 1-4, the
  commit gates of passes 1, 2, 3 and 5, pass 4's acceptance rule, the pass-0 mass gate and every
  refused known-species claim, the labelled rescue's gates, every clear and the isotope lines it
  releases, the pass-1 grid box, admission) and stamps two columns at the end of the run on every
  unexplained row: the best reading a gate stopped (`<neutral> <adduct> (<ion>), score <s>, ppm
  <+p>`; context-blocked readings are scored once at the stamp, local scorer only) and the gate
  (`context:O/C 1.60>1.50`, `score<min_raw 0.62<0.70 (pass 1)`, `labeled:sibling`, `pass0:ppm
  3.0>2.0`, `cleared:<reason>`, `no candidate in box (...)`, `not admitted (...)`). A batch
  pools them per m/z cluster (file count, heights, the most frequent reading, gate counts). A
  pair with no level now says what would lift it: `no file of this source calibrated (needs ≥ 20
  isotope-backed core rows in a file, or a batch-pooled core of ≥ 15 distinct carbon-bearing ions
  isotope-backed in ≥ 2 files)` (and per file `the file is not calibrated ...`) and `batch-level
  re-read: the re-read pair is not levelled`. Diagnostics only: no assignment, tier, level,
  claim or other column moves (an offline run with the recorder off is byte-identical minus the
  two columns); only `would_lift` on those no-level rows changes.

- **Every short bright episode line is assigned where it peaks: the episode stage of the sample selection**
  (`batch/sampling.py`, docs/SAMPLING.md §3c). The presence cover counts an episode's bins once, so a plume over a
  few spectra was assigned from whichever single spectrum the cover took (often its flank) and a plume whose bins
  another file covered got none. Right after the cover, a bin present in 3 to max(19, 1 % of the samples) samples
  whose maximum is >= 5x its baseline (the median over every sample of its height, the sample's noise edge where
  it is absent: on a batch of more than 38 samples, the batch's edge level) and >= 3x that sample's noise edge is
  episodic; bins whose runs in time overlap (one gap allowed) form an episode. THE COVERAGE RULE: every episodic
  bin whose peak reaches 5x that sample's noise edge (`--episode-min-x-edge X`) has its own peak spectrum
  assigned, and its episode its peak sample and up to 2 neighbours holding >= 50 % of its bins at >= 3x edge.
  There is no budget: the stage guarantees that coverage, not a cost bound (fainter bins may be lost);
  `--k-episode-max N` is an optional safety cap, flagged when it binds. The files are outside the cover's
  `k_max` / `min_gain` and are assigned with the cover's (`selected_samples.csv` role `episode`); the record is
  `tables/episodes.csv` and `batch_summary.json["selection"]["episodes"]` (the threshold, the qualifying bins,
  the files added and, for information, the estimated extra wall time), the stage's files are counted apart in
  `batch_summary.json["n_files_by_stage"]["episode"]`, and every per-file ledger of a batch with an episode file
  carries `episode` (True on an episode file's rows on an episodic bin; the merge carries it to the merged row, where the episode evidence below reads it). On
  by default; `--no-episodes` (`episodes=False`) and a batch without an episode reproduce the previous selection
  and merged ledger byte for byte.

- **A short episode's readings are judged on the episode's own spectra** (`batch/episode_evidence.py`, docs/MERGE.md
  step 6g). The episode stage's row flag now reaches the merged ledger (`episode`, any file's row of the bin
  flagged). A merged reading of an episodic bin in <= 3 files is Assigned from its episode only when, in the
  episode files' own spectra, (a) its error sits in each file's calibrated window, (b) its own 13C line reads its
  carbon count within the levels' band wherever testable (predicted S/N >= 10; at least one file) and each S / Cl /
  Br shows its own line, (c) no exact-alias rival is left that those isotope facts cannot exclude (the four
  15N-label classes, and the exotic rivals within 0.5 mDa the files and the levels left open), (d) no low-file
  hold or isotope-contradiction fact holds it, and (e) an adduct partner of the same neutral sits in the same
  spectra or a second episode file reads the ion. Co-occurrence with other episode lines is never evidence.
  A Candidate that passes is promoted; otherwise a Candidate stays one, and a reading the vote made Assigned keeps
  its tier with the note (`--episode-evidence promote-only`, the default, recorded in the run manifest: the step
  promotes, it never demotes). `--episode-evidence measured` makes it Candidate only on a contradicting MEASUREMENT read through the isotope guard's gated verdict (a file whose 13C counts fail the guard's reliability gate, or a 13C line the guard holds as a blend / untested, is no measurement)
  -- (b) an isotope line read and contradicting, (c) a rival that a measured isotope fact favours, (d) a hold; (a)
  the mass window, (e), an untestable line or rival and a closed promotion never demote --, `strict` on any failed
  clause; a curated neutral -- the pass-0 registry plus the active reference lists'
  priors, one set shared by the batch and a replay -- keeps its tier; the `measurement` column names what
  contradicted it); with no testable isotope
  line the new
  `episode_claim` column reads `single episode, isotopes untestable`. Promotion is closed to ions carrying F, Si,
  P or I and to radical / ion-only readings. `tables/episode_evidence.csv`, `merge_gates["episode_evidence"]`. A batch without an episode file is
  unchanged byte for byte but for the recorded mode (`batch_summary.json["episode_evidence_mode"]`, the manifest's
  `episode_evidence` switch).

- **A persistent ion's cluster with a plume solvent is read as that ion's cluster** (docs/MERGE.md step 4 bis).
  NMP (C5H9NO) and DMSO (C2H6OS) join the solvent catalog as plume solvents (`solvent_clusters.episode_solvents`;
  no context lists them as source solvents, so no per-file ladder changes). In a batch with episode files, a
  merged row at a persistent Assigned ion + the solvent's neutral mass, confined to the spectra where the
  solvent's own ion stands out (an episode, read against the solvent's own background), takes the parent's neutral
  and a solvent-naming adduct (`[M+(C5H9NO)H]+`; `solvent_cluster_of`), the covalent reading moving to
  `alternatives`, when the three lines share >= 4 of the episode's spectra. That reading rests on the composition
  and on co-occurrence, so its tier is capped at Candidate ("solvent cluster of <X>: co-occurs with the solvent")
  unless the track is specific -- r(line, parent x solvent) >= 0.7 and >= r(line, solvent alone) + 0.2, the parent
  varying over the episode (CV >= 0.3), on >= 6 spectra -- then the parent's tier; the reagent-cluster strip spares
  it.
  `chemistry.ion_mz` resolves such cluster labels (and the solvent-ladder labels) in a process that never
  registered them (`chemistry.cluster_shift`). `tables/solvent_clusters.csv`.

- **A line beside a brighter one that the brighter line explains is held as its artefact** (the per-spectrum
  satellite test, `assignment/satellites.satellite_verdict`; docs/MERGE.md step 4d). The low-file hold's
  satellite clause stays a note, except where the test calls the reading an artefact: over the batch's spectra
  holding both lines its height is the partner's times one number (slope through the origin; R^2 of that fit over
  the centred variance >= 0.9 on >= 5 spectra) and it has no 13C line of its own there; then it is Candidate
  (`satellite artefact`, `sideband_holds.csv` action `satellite_held` with the fit and the log-log exponent). The
  test shows proportional parent-following only: a sub-linear or ion-load-driven artefact fails it the same way. The test reads any partner within +-4 mDa at >= 2x
  the row, not only the 10x satellites of the note. The function reads arrays only, so tools outside the package
  can apply the same test.

- **A file with no Mascope anchors is scored at a measured centre, not an assumed zero: the batch's
  axis correction where it reaches, else the file's own self-centre; and the lock model corrects
  sub-ppm axes.** Below five anchors every candidate was judged at 0 ppm whatever the file's offset:
  at the Orbitrap class width (0.58 ppm) a correct ion 0.6 ppm off misses the pass-1 floor, and the
  pass-1 calibration, which only sees what that score let through, cannot find the offset. (1) The
  lock model is applied once its largest correction reaches `LOCK_APPLY_PPM` (0.4 ppm, about 0.7x
  the score width) instead of 1 ppm; a correction under 1 ppm only when its held-out locks sit
  within half of it (`LOCK_SMALL_CV_SHARE`). On a field campaign's labelled-nitrate batches the
  whole correction had hung on one lock reading 1.08 ppm against the old bar, and NO+ batches
  sitting 0.5-0.6 ppm off (0.62-0.74 ppm at the largest correction, held-out locks 0.01-0.02 ppm)
  were left uncorrected. Outside the model's scope every file's peaks stay as measured, as before.
  An anchored file of a batch the lower bar newly corrects is then judged at its anchors' centre on
  the corrected axis, which can sit off the peaks the model did not reach: on those NO+ batches,
  whose locks stop near m/z 129, the anchored files' C9-C12 hydrocarbons above it score under Good
  (nothing measured the axis there; a shift sized on the model's in-scope correction fixed them but
  moved a curved axis's peaks away from their file's centre; the edge carry under Fixed now judges
  them at the model's edge without moving them). (2) An Orbitrap-class file scored
  locally whose snapshot still reads `assumed_zero` measures its centre before pass 0
  (`assignment/selfcentre.py`, `PassConfig.self_centre`): its bright unexplained peaks are
  enumerated as pass 1 enumerates them and judged by the pattern-only score; the median raw error
  of the unique, pattern-Good, 13C-confirmed CHO/CHON readings (at least 8, scaled MAD at most
  0.6 ppm, inside the search window, at least 0.1 ppm from zero) is the centre every pass judges
  against, the isotope-response re-run included, until a mass trend the file's calibration accepts
  takes over. With
  the anchors stripped from 121 anchored Orbitrap files it stated a centre on 70, a median
  0.04 ppm (at most 0.22 ppm) from the anchors' own; sparse files state none.
  `pattern_scoring.mu_source` now reads `fitted`, `axis` (the batch's correction reached the
  file; `axis_scope_share`), `self` (the measurement under `self_centre`), `trend`, `inherited`
  or `assumed_zero`; every `per_file` row records `mu_source`, `mu_ppm` and `self_centre`, and
  `batch_summary.json['scoring_centres']` counts the files per source. A file with its own
  anchors, a stand-in judged at an inherited snapshot (a decoy arm), the trace-first sample and a
  TOF keep their centre; an anchored file runs byte-identically wherever the batch's axis verdict
  is the one the 1 ppm bar gave.

- **A batch calibrates the tier engine on a core pooled over its files when a file cannot calibrate
  alone (`assignment/calpool.py`).** The per-file core needs `tiers.CAL_MIN_N` = 20 isotope-backed
  High/Good organic rows; small scan windows never reach it (on a 15N-nitrate field campaign: 0 of
  183 files on the 40-600 and 65-120 windows, 0 of 84 on an NO+ 40-160 window), so their degeneracy
  audit and z-tail gate were skipped and the evidence scale levelled nothing. After each per-file
  stage the batch now pools, for the files that fell short: the rows the file core takes, with a
  carbon-bearing neutral and no reagent identity (and, for a reagent with a cluster library --
  halide, urea, ammonium, NO+ -- no line within 12 ppm of a library ion; a nitrate set has none),
  one row per distinct ion (the tallest), an ion only where it is isotope-backed in >= 2 files -- a
  pool of the per-file cores as they stood collapsed onto the carbon-free HNO3 lines. With >= 15
  distinct ions spanning >= 0.25 of the committed m/z range it calibrates (median / scaled MAD /
  0.15-ppm floor, no mass trend); a TOF-class batch is not pooled. Each such file is lent a window
  about its own centre (the median ppm error of the rows its tier stage made Assigned; files of one
  batch sit a few tenths of a ppm apart) whose width is the run sigma of the files that calibrated
  alone when any did, else the pooled sigma, and is re-tiered without a re-run: the degeneracy
  audit and the tier stage again on the ledger as its degeneracy stage found it (a batch's
  per-file run keeps that copy, `assign.run(keep_pool_inputs=True)`, dropped right after the
  pooled step; a single-sample run keeps none and its result has no such key), the verdicts
  carried onto every finished row a later stage did not rewrite, the O >= 11 and oxygen-monster
  flags, and its own evidence level, all in that window; the pooled levels take it as the file's
  window and the merge vote reads the re-tiered ledger. The reasons name the "batch-pooled
  calibrated window". Replayed offline on the stored field runs, merge vote included: the 65-120
  batches calibrate (15-20 ions) and every merged row gets a level (557 rows over 8 batches; on
  the two current-code batches 46 of 80 truth lines at the truth claim, 19 above, 10 below); no
  merged reading changes there and 2 single-file rows leave Assigned on the z-tail; the 40-600 and
  NO+ batches stay unlevelled (0-10 ions) and now say why (a WARNING, the pool's reason). Where only
  some files fell short (an older 128-600 run: 16 of 103 files; on the current code every file of
  the two such batches checked calibrates alone) the pooled files now apply the degeneracy cap
  their batch-mates already applied: of 10,665 merged rows 151 leave Assigned and 38 change
  reading; truth-checked, 61 correct A/B and 22 correct grade-C (line, zone) pairs leave
  Assigned, 17 wrong Assigned rows go and 1 comes (a single-file reading that now wins the
  evidence-first vote). Recorded as `tier_calibration` on the per-file M0 rows the tier stage
  judged and on the merged rows (`per_file` / `pooled` / `none`; a merged row the source of the
  row that donated its tier; reset on a cleared or displaced row), on each `per_file` stats row,
  and in batch_summary (`tier_calibration`: the batch's weakest `source`, the files per source and
  the pool, with the width lent). Not re-run: the off-calibration re-arbitration (it picks
  winners) and the pass engine's scoring (a Low / Suspect confidence stays).

- **Heteroatom routes and exemptions: an element enters by its own evidence.** (1) The
  element-budget demote (`plausibility.demote_off_budget`) keeps a commit whose every
  over-budget Cl / Br / S shows its own 37Cl / 81Br / 34S line in the file, on an
  Orbitrap-class run (`satellites.own_line`: within 1 ppm of the exact offset, at 0.5-2x the
  first-order prediction, fitting the ion's count better than one atom fewer and one atom more);
  the kept row names the line, the stage counts it
  (`budget_iso_kept`). Before, only a committed CF2 step exempted anything, so pass-7
  certificates of chlorinated thiazolinone-like ions on a positive source sat at Candidate with a
  clean 37Cl line (replayed on a field campaign's stored uronium ledgers: their per-file rows keep
  their tier in every zone; a Cl1 reading under a Cl2 line does not). (2) Uronium and EasyIC open
  two isotope-gated families (`iso_gate`), claimed LAST -- in pass 3's late series phase, after
  passes 4/5/7 and every other family -- on Orbitrap-class runs only, opening no element space
  for the degeneracy count or the evidence level: `organochlorine` (Cl1-3, `iso_gate: "Cl"`)
  reads only peaks with a picked 37Cl-offset partner, lifts the context's Cl cap (0) for its own
  filter only and commits a winner only on the ion's own 37Cl line; `organosulfur_34s` (S1-2,
  `iso_gate: "S"`) refuses a winner whose 34S line is predicted at >= 2x the file's floor and not
  seen, and commits one whose line is predicted under that -- which the tier engine then holds
  at Candidate whatever 13C child, second channel or series step it has (`tiers.GATED_HOLD`).
  The labelled-ammonium source keeps its ungated `organosulfur` family where it was. (3) DMMP (C3H9O3P) and TCPP (C9H18Cl3O4P) join the
  positive organophosphate list behind its unchanged gate (>= 2 channels or a 37Cl / 34S / 81Br
  envelope). (4) The carbon-cluster rule spares a formula whose O / N carry its unsaturation
  (`hetero_unsaturated`: no F / Si, H/C >= 0.35, (O+N)/C >= 0.3, `skeleton_dbe` -- the DBE less the
  most C=O / N=O its oxygen can form -- under 1.0 per carbon): oxalic acid, glyoxal,
  nitrooxyacetic acid, croconic acid, a pyrimidinone and dinitrophenol are no longer demoted on
  any run, while C24H2, C12HF, C15HFO2, C2O, C4H2O and the Si-N fits still are. (5) A reagent
  profile's `ranges` string is documented as what it is -- documentation; enumeration reads
  `build_ranges` and the families (a test pins it). Two NOx-skeleton test fixtures moved to
  H-poor nitro fits, the only clusters the skeleton alone can still spare.

- **A reading Assigned in at most two files is held at Candidate when, in each of them, it sits on the
  isotopologue line of a brighter Assigned row; beside a tracking satellite partner it is noted only**
  (`batch/sideband.py`, merge step 4d, `tables/sideband_holds.csv`, `merge_gates.sideband`). The tier
  reads the ion, so one or two files can carry a reading to Assigned on its own pattern and mass. Held
  (`isotopologue risk`): in every such file a brighter Assigned M0 row puts its 13C / 15N / 18O / 34S /
  37Cl line on the row (1.5 ppm plus the file's sigma) and the row reads <= 1.5x that line's predicted
  height. Noted (`satellite risk`, tier kept): on an Orbitrap-class batch a line >= 10x brighter within
  +-4.0 mDa that the row's height follows (within 2x of the median ratio in >= 80 % of the batch spectra
  holding both). On uronium field batches such partners sit at a constant +3.9 mDa, a formula spacing
  (C5 vs N2O2), so whether they are side bands is left open. A row with its own 13C line at its own
  carbon count's share in every such file is neither held nor noted.

- **The tier calibration as a file input: `peaky calibration pool | show | compare`, `--tier-calibration
  CAL.JSON` on `peaky batch` / `peaky pool`, and `peaky relevel`** (`assignment/calfile.py`, MERGE.md §3
  step 1b, EVIDENCE_LEVELS §5.1). A small scan window whose files neither calibrate alone nor on the batch's
  pooled core (a 15N-nitrate 40-600 window, an NO+ 40-160 window) levelled nothing; pooling across batches
  inside a run would make a batch depend on other batches. Now `peaky calibration pool <run dirs> --out
  cal.json` pools the per-file ledgers of finished runs of one reagent and polarity (refused across reagents
  unless `--allow-mixed`) with the batch pool's rules -- distinct ions isotope-backed in >= 2 files, >= 15 of
  them over >= 0.25 of the committed range -- plus inorganic ions with their own 34S / 37Cl / 81Br line, and
  never a reagent identity, a reagent-library line, an alias-series-held row or a 13C-shadow line; the json
  (schema 1) records the reagent, polarity, scan range and days read off the runs' series, the source runs
  (dir, commit, files), the core and the width (the run sigma of the files that calibrated alone, else the
  pooled sigma; the lending files' unfloored core scatter); runs of different scan ranges are refused unless
  `--allow-mixed` (the json then records their union and `scan_mixed`, and a batch reads it as `lent` at
  most, never as its own `campaign`). `--tier-calibration` lends it ONLY to a file neither calibration
  reached, as `campaign` (reagent, polarity and scan range match) or `lent` (another scan range; another
  reagent of the same polarity and class over the same days only with `--tier-calibration-lent`). A lent
  window passes a mass-accuracy transfer check -- the batch's own unfloored core scatter (>= 40 rows of >= 8
  distinct ions in >= 2 files, about each file's centre) at most 1.5x the lending files' median -- or the
  file stays `none`, the reason logged (and in `levels_not_assessed_reason` when nothing was levelled). The
  check asks whether the lender's accuracy transfers; it does not control over-grading, which does not move
  with the window's width. A campaign or lent window's mass-error test takes the 0.03 mDa absolute floor,
  and its z-tail reason quotes the floored sigma. Files that calibrate per file or on the batch pool are
  byte-identical with the flag. New: per-file `tier_calibration` values `campaign` / `lent` (stats, M0 rows,
  merged rows; the reasons name the "campaign-pooled" / "lent" window), `batch_summary['levels_calibration']`,
  the json's sha256 in `run_manifest.json` (`input.tier_calibration`; its descriptor in the fingerprinted config;
  PassConfig `tier_calibration`, `tier_calibration_lent`). `peaky relevel <run dir> --tier-calibration
  cal.json --out DIR` re-levels a finished run offline with the same choice (levels only: no re-tier, no
  isotope-contradiction guard; a re-levelled dir's tiers are the source run's).

- **Record / replay reaches the time-slice fetchers** (merge of the replay layer onto the integration line;
  `io_mascope` 0.10.1). `fetch_slice_peaks` is recorded whole, keyed by the plan's sliced rows and `compute`;
  `fetch_window_peaks`, `ensure_peak_timeseries` and `timeseries_status` are recorded on their own. A replay
  serves them and never reads, reconciles or deletes the slice cache under the global cache root.

- **Record / replay of a batch run's server traffic** (`peaky/io/replay.py`, `docs/REPLAY.md`). `peaky batch
  --record [DIR]` (or `$PEAKY_RECORD_DIR=auto|DIR`; OFF by default) writes every answer the run reads into
  `<run dir>/replay/` (or DIR): the batch listing, the roster, the raw time series as fetched, each sample's
  record, peak table (past the disk cache), profile windows (the width measurement now reads them through
  `io_mascope.fetch_spectrum`) and axis fingerprint (with the reason none was served), the ionization table,
  each file's assignment result (keyed by the sample and a digest of the call's arguments), the run's own
  arguments, the `PEAKY_*` switches that steer it, a copy of the user reference-list directory and the content
  hash of every file its arguments name by path; each answer keyed by its call and normalised arguments, every
  file hash-checked, everything written from a failure or a log scrubbed of URLs, hosts and credentials. A
  file's merge-only result is keyed by a path-free digest of what the call is handed (reference lists by their
  whole content, tables by an exact digest of their dtypes -- nullable ones and attrs as parquet keeps them
  too --, index and values that a worker's parquet re-read does not change, computed on every call; every
  other argument with its number and key types; only a path argument's value blanked; the batch state it
  reads), so a record replays from another checkout. The per-file code is not in that key: the record names
  the code that made it (peaky version, a sha256 of the package's files) and a replay on other code says so. A
  `PEAKY_*` switch whose name holds a secret word anywhere, or whose value the scrub would change, is recorded
  by its presence only. A record is written by one run: `--record DIR` refuses a DIR that already holds one
  (or record files with no `RECORD.json`), and a process records at most one run -- any later attempt to
  record in it, after the first run finished, failed or was stopped, raises `RecordExists` ("a process records
  one run; start a new process"; the CLI starts one process per run); every recording client is tied to its
  run, and once that run ends nothing it reads is written anywhere; an ended run's `RECORD.json` says
  `ended` (under its hash) and every write into a record re-checks it at write time, so a child process
  started after the run ended, or a call in flight when it ended, adds nothing (dropped, said once on
  stderr); a recording `connect()` made before `run_batch` is adopted into `run_batch`'s record; a process
  replays at most one run on every route, a bare `connect()` replay included (`ReplayRefused`); a process
  that recorded never replays and one that replayed never records; a replay starts with io_mascope's
  per-sample caches empty, and while it runs an entry it did not put there raises `ReplayCacheAccess`; `RECORD.json` carries its own hash and a header rewritten as an older format
  than its answers is refused; every record dir holds a `.gitignore` of `*`. `peaky replay <run dir> [--samples ID ...] [--jobs N] [--lenient] [--merge-only]` reruns the
  batch with no server and no credentials into a new run folder, with the recorded switches and lists in
  force: `$PEAKY_REPLAY_DIR` makes `io_mascope.connect` return a replay client (spawned workers get it from the
  environment; the CLI then reads no `.env`), a call the record does not hold -- or a client attribute the
  run never read -- raises `ReplayMiss`, a BaseException, so no `except Exception` on the server-call path
  turns it into a fallback, and stops the run (`--lenient`: counted where a handler takes it); a changed
  record raises `ReplayCorrupt`; any access to the global disk cache under a replay raises
  `ReplayCacheAccess`. A subset replay presets the batch noise edge from `batch_summary.json` and turns the
  residual stage off; `--merge-only` serves each file's recorded assignment and reruns only the batch stages.
  A replay's run says so on every route: `batch_summary.json["replay"]` = {role, mode, merge_only,
  record_dir, source_run, n_served, n_miss, misses, samples, notes, lists_match}, and the same marker in
  `run_manifest.json` and its `index.jsonl` row; a recorded run's manifest carries {role: record, record_dir}.
  The reference lists are compared with the source run's by their full content (the lists record gains
  `content_sha256`). Records of an older format replay too; their merge-only results only under `--lenient`
  (by sample id, said in the notes and the marker; strict refuses them, a record without a recorded
  environment, and recorded arguments the code no longer takes, with `ReplayRefused`). `PEAKY_REPLAY_DIR=<record>
  peaky batch ...` compares the call's arguments with the recorded run's (a difference is a miss; a file-input
  argument by its form: a path by the content of what it names, a `corroborate` set of formulas by its
  formulas). A run that fails before its run folder exists leaves no answers a later run of the process
  records or is served (`auto` drops its buffer; a DIR's `RECORD.json` says `failed`, refused by a later run
  and by any replay). A merge-only key input that cannot be read makes the call a miss (never left out); an
  object column of ints with None digests as the float64 a worker reads back. A replay stopped by SIGTERM or
  SIGHUP marks its folder and stops its pool workers; a batch pool worker dies with its parent
  (`PR_SET_PDEATHSIG` on Linux, a parent-pid watch elsewhere); one killed by SIGKILL is found and marked by
  the next replay to start, which also kills the pool workers its state dir names that still run; a replay whose outcome (summary, manifest, registry row) cannot be written is
  marked and exits non-zero. Module versions: replay 0.5.0 (new; record format 5), io_mascope 0.10.0,
  pipeline 0.5.0, assign 0.8.0, batch/tracefirst 0.2.0, reporting/provenance 0.1.6.

### Changed

- **The Orbitrap 13C carbon clamp judges a line only at a predicted S/N >= `PassConfig.audit_min_snr13`**
  (`postprocess.audit_isotopes`, step 3; `docs/ASSIGNMENT_DETAIL.md`, Post-Run Audits). The per-file clamp cleared a
  reading whenever its committed 13C line read a carbon count outside max(2.5, 0.35 n_c) and stood above the height
  gate, with no S/N condition, while the completeness check beside it already needed the line's predicted S/N >= 10
  on Orbitrap-class spectra. A line near the scans' floor is kept by the summed list only where it clears the floor,
  so it reads low: on a 2026 urea field batch 1 in 5 committed 13C lines at predicted S/N 5-10 read under 0.65x their
  share (1.5 % at 10-20), enough to fire the clamp at C >= 8. Noise or a weak unresolved neighbour is also a large
  share of so small a line, so it can read high too. On an Orbitrap-class spectrum (not a trace sample) the clamp
  now also needs the line's predicted S/N (the M0's server S/N x the expected line / M0 height, the completeness
  check's measure) >= `audit_min_snr13` (10). Below it the line is not testable: the reading stays, its 13C line
  stays attached (as under the height floor), and the row's commentary records `13C clamp not testable
  (line_below_noise): predicted 13C S/N <s> < 10; the line reads ~C<c>, formula C<n>`
  (`postprocess.C13_CLAMP_NOT_TESTABLE`, `WHY_LINE_BELOW_NOISE`). The audit's in-memory summary
  (`c13_clamp_untestable`) and its log line count these rows; stage summaries are not written to the run's outputs,
  so the commentary is the lasting record. The gate reads the line's predicted S/N, not the direction of the
  reading. TOF-class runs keep their one-sided clamp ungated, as do unknown-class runs, trace samples, rows without
  an S/N and `audit_min_snr13=None`. The pre-pass-4 clamp (`demote_carbon_inconsistent`) is not gated. Measured
  offline by re-running the audit (old and new code) on the saved per-file ledgers with each clamp clear put back
  as it stood (the end-to-end per-file assignment was not re-run; levels and the merged ledger are not measured):
  - 12 Orbitrap batches of a 2026 field campaign: 507 of 586 clamp clears restorable, all 507 reproduced by the old
    code; the new code keeps 429 (predicted S/N 1.0-9.9, median 6.5; 86 files of 7 batches) and clears 78. The
    kept rows differ from the old output only on the reading and its 13C line. Against the campaign's truth set
    (grades A/B) the kept rows are 344 right and 10 wrong. All 10 wrong rows are grade B, on the 15N-nitrate
    batches, where truth has a fluorinated 15N ion (8 of the 10 read as CHO). 230 of the 238 right readings and 5
    of the 9 wrong ones are kept in every file; the 78 still cleared are 9 right and 6 wrong. Two limits of these
    counts: the three zero-air batches have no truth table of their own and are scored by m/z against the table of
    the same reagent's ambient batch (132 of the 429 rows: 99 right, 7 wrong; the batches with their own table: 245
    right, 3 wrong), and the truth grades count the 13C carbon count among their supports (239 of the 344 right
    rows cite it, 6 of them with no support besides the mass).
  - The tier engine counts the kept 13C line as isotope corroboration. Re-tiered with and without it (each file's
    own config and calibration; a restored reading has lost its alternatives, anchors and other isotope children,
    so this is an upper bound), the line decides the per-file tier of 27 of the 431 kept rows: Assigned instead of
    Candidate (truth: 5 right and 0 wrong at A/B, 12 grade C, 10 without a truth line).
  - Of the study count behind the change (readings whose clamp events all sit below S/N 10: 226 of 246 truth-right
    and 6 of 12 truth-wrong), this branch carries 220 and 5; the other 6 and 1 are pre-pass-4 clamp clears.
  - One cost the plain restore cannot show: 10 clears of one wrong reading (truth: the 18O line, grade A, of a
    bright urea-cluster ion two masses below) whose peak the envelope sweep later took as that ion's 18O line. It
    reads high (its 13C position holds a line of the bright ion) at predicted S/N 5.4-8.1. Replayed through the
    audit and the sweep (8 of the 10 restorable, all 8 reproduced by the old code), the reading now stays committed
    in all 8 files: the sweep displaces a committed M0 only from 0.45x its predicted line, and this one reads 0.32x.
  - an Orbitrap nitrate guard batch (6 files): its final ledgers hold no clamp-cleared row, so re-auditing them
    gives the old output; with its 2 clamp clears put back, both are kept (predicted S/N 7.2 and 8.1).
  - 7 TOF batches (104 per-file ledgers): the audit's output is byte-identical with the old code, the 35 restored
    TOF clamp clears included.
  `passes` 0.14.3 -> 0.14.4.

- **The 13C veto on the fluorinated-ladder lift reads the same S/N gate** (`fluorine._c13_test`, `Ladder.c13_open`;
  `docs/ASSIGNMENT_DETAIL.md` §4.2, `docs/EVIDENCE_LEVELS.md`). A fluorinated reading's CF2 ladder lifts its
  refusal unless a line refutes it; one refuting line is the row's own 13C line, above the detection floor, whose
  carbon count contradicts the formula's (the carbon clamp's test). That veto had no S/N condition. On an
  Orbitrap-class file (not a trace sample) it now refutes only at a predicted 13C S/N >= `audit_min_snr13` (10),
  measured as the audit measures it (the M0's server S/N x the natural share x the file's response at that S/N).
  Below it the veto is not testable: the ladder decides as if no line were there, and the lift note ends with the
  audit's record words, `13C clamp not testable (line_below_noise): predicted 13C S/N <s> < 10; the line reads
  ~C<c>, formula C<n>`. TOF-class and unknown-class files, trace samples, rows without an S/N and
  `audit_min_snr13=None` keep the veto ungated; the 14N-twin veto is unchanged. Measured on the stored final per-file
  ledgers of a 2026 field campaign's 12 Orbitrap batches (truth set, grades A/B; grade C apart): 14 ladders were
  vetoed by their 13C line, all on the 15N-nitrate 128-600 window. The 9 under S/N 10 (1.1-6.1) are 3 truth-right
  readings at grade B, 5 right at grade C and 1 another ion at grade C; seven read too few carbons, the two at S/N
  1.1 far too many. The 5 at 11.6-18.3 keep their veto (1 grade-B and 3 grade-C other ions, 1 ungraded). Replayed
  offline with the old and new code (the ladder verdict, the tier engine and the F >= 4 demote on the final ledgers;
  the end-to-end assignment, the levels grid and the merged ledger were not re-run), exactly those 9 rows change:
  each stays Candidate, loses the below flag and reads the held-ladder reason instead of the refusal, so the
  evidence scale reads it at the ladder's 5a ceiling, not `refuted fluorine ladder` (5b). No grade-A/B wrong reading
  is lifted. An Orbitrap nitrate guard batch and 7 TOF batches: no row changes. `fluorine` 0.1.0 -> 0.2.0.
  Re-measured on a later smoke run of the 15N-nitrate 128-600 batch (119 files; the verdict, the tier engine and the
  F >= 4 demote replayed on its final per-file ledgers, then the below-assignability setters read per pair): 98
  per-file ladders were vetoed by their 13C line; the 96 predicted at S/N 1.1-9.3 are no longer vetoed. 92 of them
  carried the refusal in the stored ledgers: 90 now lift and lose the below flag, 2 non-lifting ladders (no +/-1
  neighbour) keep it as `unconfirmed fluorine`; the other 4 were not flagged in the stored state. The 2 at S/N >= 10
  keep their veto, and no per-file tier moves (all stay Candidate). 25 pairs lose the `refuted fluorine ladder` setter: 20 have no other
  rejection and read 5b -> 5a at the ladder / fluorine ceiling, 5 keep 5b on test (b). On the truth set (grades A/B)
  2 truth-right readings move 5b -> 5a (truth level 5a) and none moves away from it; 2 more A/B lines (1 right at
  truth 4a, 1 another ion) stay 5b on test (b). Grade C apart: 11 move 5b -> 5a, 5 of them the truth's ion and 6
  another ion. These levels are read off the base re-level's rejection fields, not a full re-level of the run.
  The urea and 15N-nitrate 40-600 batches and two TOF days: no ladder verdict changes.

- **The 13C own-line vote reads the clamp's gate on a miss** (`levels.lines.eval_candidate`, `matched_elements`;
  lines 0.2.0; `docs/EVIDENCE_LEVELS.md` §5.3). On an Orbitrap a C-only line (13C,
  2x13C) missing from a file counts against the 50 % match only where it is predicted at S/N >= `DET_SNR` (10, the
  13C clamp's `audit_min_snr13`); a file under it is untested, not a miss. Hits count as before (at `DET_X`), and
  every other line keeps its count. Q4's 13C fact (`c13_line_judge`) already reads only files at predicted
  S/N >= 10, hits and misses alike, and `c13_gate` decides C and the C-only labels from it, so the vote and Q4 now
  agree on a miss and no level moves: re-levelled offline with and without the change, a urea and a 15N-nitrate
  40-600 smoke batch and two TOF days are identical in every level column, as are the level fixtures.

- **Test (b): the committed reading's in-band line excludes a competitor at > 2x its prediction**
  (`levels.lines.q1_isotopes`, new `B_FACTOR_COMMITTED` = `BAND[1]`; lines 0.3.0; `docs/EVIDENCE_LEVELS.md` §5.3).
  Where an isotope line is in band for the committed reading, a competitor that predicts
  less than half of it there (observed > 2x its prediction, efficiency included) counts as "over" in that file, as
  the 4x `B_FACTOR` rule counts every other line; the same exclusion count applies (>= 80 % of >= `NMIN_FILES`
  testable files). Only the upper side counts, and the committed reading is still refuted on 4x alone, so the rule
  only removes competitors. The competitor's text adds `, > 2x what <competitor> predicts in n` (n: the files only
  this rule counted). Before, a chlorinated phosphate's urea cluster whose Cl3 37Cl line reads 0.89x kept a Cl-free
  Si4/S competitor that predicts 0.245x there (3.6x: under 4x in 10 of 14 files) and sat at 5a.
  Re-levelled offline with and without the rule on 12 truth-set runs of an ambient campaign (15N-nitrate, urea and
  NO+ batches): 94 competitor exclusions on 19 pairs (4 of them the 4x rule made anyway), 4 level changes on 3 truth
  lines, all up and all to the truth level (grades A/B: 2 rows 5a -> 3c, the urea cluster, on a smoke and a zero-air
  run; 2 rows 5a -> 4a, two Cl7 nitrate clusters); none moves away from the truth level, and no grade C level moves
  (1 excluded competitor's committed reading is grade C and stays 5a). The 3 larger runs of the same campaign
  (15N-nitrate 128-600 twice, urea 122-600; counted afterwards under a memory cap): 224 more exclusions on 41 pairs
  (10 the 4x rule made anyway), every committed reading among them the truth's ion where graded (A/B 30, the rest
  unverifiable or unread), and 4 more level changes, all up: the same Cl7 cluster 5a -> 4a twice (truth 4a), an
  unverifiable Cl7 cluster 5a -> 4a, and a chlorinated urea cluster 5a -> 4b (truth 3c, still under it). Over the 15
  runs: 0 broken, 6 rows fixed. A two-sided
  variant (also < 0.5x a competitor's prediction) moved the same 4 rows but made over 300 more exclusions, some
  protecting wrong committed readings; it was not built. The v1 nitrate level fixture moves 1 pair 5a -> 4b (its one
  competitor excluded) and excludes 2 more competitors of a 5b pair; the uronium fixture is unchanged.

- **Evidence levels, Orbitrap: the level window takes the edge carry's centre beyond the lock model's reach**
  (`peaky.assignment.levels.lockreach`, new; `levels/context.py`, `competitors.py`, `source.py`;
  `peaky.batch.assign_batch._levels_mass_axis`, a few lines; `docs/EVIDENCE_LEVELS.md` §5.1.1). Before, the level
  window ignored the edge carry: a sub-ppm lock model's scorer judges a line up to `reach_da` (30 Da) past its first
  or last lock at the file's centre plus the axis value there, but the levels judged it at the bare file centre.
  Lines just past the last lock of an EasyIC batch, 0.7 ppm off on the measured axis, therefore read
  `off_own_window` and were enumerated in the wrong window. The level code now records where each pair sits, by its
  pooled m/z (`orbi_axis_state`):
  - `in_span` (a hole or a gap between segments included): nothing changes, the pair's level included.
  - `carried`: the run window's centre plus the carry at the pooled m/z, and each file's centre plus the carry at
    its own m/z (`RunContext.window_at` / `file_window`, as `masscal.carried_centre`).
  - `outside`: past `reach_da`, under a model with no carry, on a frame batch (the scorer's per-item frame map
    carries no edge), or on a side whose carry fails its check. The pair is judged exactly as before: no cap and
    no level rule.

  The carry is the record the scorer reads (the per-item fit's own `edge_carry`), never `mass_axis.edge_carry`.
  The carry's check reads the committed Assigned readings the carry moved, per side: the median over pairs of
  each pair's median error from its carried centre is the decision, and a side fails only when it lies further than
  `CARRY_CHECK_PPM` (0.1 ppm, the carry's own measured accuracy) AND further than `CARRY_CHECK_SE` (2) standard
  errors of that median: a disagreement within the carry's own uncertainty passes. A side that fails takes no
  carried centre. With fewer than 3 such pairs the check is not run
  and the carry stands. Every carried row records its side's result in `orbi_carry_check` (n, the median's standard
  error, two other statistics). A batch's own in-run levels get the lock model through `_levels_mass_axis`, so they
  equal a re-level of the run dir. TOF batches, unapplied (`axis_ok`) lock models, reference waves and batches
  without a mass axis have no lock reach and are unchanged.

  A draft of this change also capped every `outside` pair (and a hole) at 5a, with an `axis_ok` variant. On graded
  truth the cap broke 36 right levels and fixed 10, the `axis_ok` variant broke 12 and fixed 0, and neither caught
  a wrong ion, so both were dropped before release: the levels follow the evidence, not the position alone.

  Measured by offline re-levels of this rule against the base, compared as text: an EasyIC batch keeps every level
  (51 carried pairs, both carries pass; only window texts change). A uronium zero-air batch keeps every level: its
  upper carry sits -0.145 ppm off on 5 pairs, past 0.1 ppm but within 2 standard errors (0.337 ppm), so it passes;
  its 13 carried pairs (12 above, 1 below where the check is not run) are the only rows that change (window and
  competitor texts), and its 35 pairs past the reach do not change. Three `axis_ok` batches re-level with no change
  in any column. A uronium batch whose lock model has no carry (24 pairs past its lock span) was re-levelled with
  the carried-centre rule before the 2-SE condition was added: no level change and no change outside its state
  columns. The condition cannot reach it, since it carries no line.

- **The 15N label never pins a split whose committed neutral carries ^N itself** (G2; `levels.split.label_pins`;
  `docs/EVIDENCE_LEVELS.md` §6.4). Where G2 fails, the later rules decide, the split text adds
  `[15N label not counted: ...]`, and the label is no positive fact. A plausibility half of this guard (the label
  never overriding "committed neutral not plausible") was built and truth-checked before release: it moved 13 pairs
  on the labelled-nitrate runs (11 on the campaign's Orbitrap runs, 2 on a chamber Orbitrap run; 4a -> 4b and
  3c -> 4b) and, on the graded truth (grades A / B), broke 2 and fixed 0. It is dropped: the label pins a committed
  neutral the space calls implausible, as before the guards, and those 13 pairs keep their earlier levels. The guard's
  other clauses stay.
- **The TOF 5a span ceiling holds on an untrusted self-calibrated stretch only** (`levels.source.tof_span_flags`,
  `TofAxis.below_span` / `TofAxis.above_span`, batch.tofaxis 0.5.4, levels.axis 0.1.4; `docs/EVIDENCE_LEVELS.md`
  §1.3 / §1.4). A TOF pair whose pooled m/z lies on a self-calibrated stretch the levels do not trust still reads
  at most 5a (`tof_extrapolated`; its text is now `m/z on a self-calibrated stretch of the TOF mass axis the levels
  do not trust`). Past the fitted span there is no ceiling on either side. Below the first anchor the pair is
  flagged `tof_below_span`: on the TOF truth set the ceiling there broke 11 levels and fixed 1 (McNemar
  p = 0.006). Above the last anchor it is flagged `tof_above_span` (a new column of `evidence_levels.csv`): on the
  truth set the ceiling there broke 6 and fixed 4. Such a pair keeps its own off-window test (`tof_off_window`)
  and the F2 note; a same-air registration still takes no anchor from a partner pair flagged any of the three
  ways. The side is split at the span's midpoint (batch.tofaxis 0.5.5, levels.axis 0.1.5): a position between an
  end's EDGE_K window and the end itself (an end offset beyond EDGE_K sigma) reads that side with d = 0, never the
  self-calibrated stretch's ceiling.
- **Past the trusted axis a reading stays assigned** (levels.axis 0.1.3; `docs/EVIDENCE_LEVELS.md` §1.4). The F2
  note's text now says `no trusted axis here: mass bound unknown, at least +-B ppm` (B is a measured lower bound)
  and names the nearest readings; no code path moves a committed reading to the unassigned record because of the
  axis, and `margin_da` only names a state. Removing the readings past span + 50 Da was truth-checked: on the
  truth set it broke 30 and fixed 7.
- **Rows a record made are levelled ion-only** (`peaky.assignment.levels.records`). A row is record-made when
  `admitted_by` starts with `r3:`, `method` starts with `record:`, or `evidence_record_id` is set. Such a row reads
  at most 4b ("ion formula only") and stays out of the per-neutral pools (`evidence._measure`). A merged row of this
  kind takes no level in `evidence.stamp_merged`: neither a batch-level re-read level nor the level of a pooled
  pair of the same ion (its evidence then reads "record-made row: no level ..."). The labelled acid cluster
  `[M+H^NO3+^NO3]-` is levelled ion-only like `[M+HNO3+NO3]-`. On current runs no per-file row is record-made;
  the record-made merged rows that exist (a labelled pool's batch-level re-reads) had no level before and have
  none now.

- **TOF merge vote: a heavy-line class must be replicated, and the reagent halogen's line is the peak's**
  (`peaky.batch.assign_batch._tof_line_classes`; `docs/MERGE.md` §3). On a TOF-class batch an ion's vote class 1 (an
  in-band 37Cl / 81Br line) counts only where >= 2 files of the cluster carry it (1 in a 1- or 2-file cluster), and
  the reagent halogen's own line does not separate two readings that both carry the reagent halogen: pooled over
  the cluster, a replicated line credits every reagent-carrying ion alike, an unreplicated one none; a halogen in
  the neutral only is credited by its own replicated line, and the pool never lifts an aromatic-heteroatom dimer-mass
  reading the vote holds at class 0. Class 2 (curated, `--corroborate`) is unchanged. Re-voted
  offline on two field TOF batches: nitrate +1 silver, +1 bronze truth line, bromide +1 gold, none lost. Orbitrap
  and unknown-class batches vote as before.

- **TOF same-ion nitrate labelling: the cluster reading first, the reference-list prior keyed on the ion**
  (`peaky.assignment.passes.core`; `docs/ASSIGNMENT_DETAIL.md` §2.5, §8.3). On a TOF-class run X `[M+NO3]-` and
  (X + HNO3) `[M-H]-` -- one ion -- are reported as the cluster reading: in arbitration an `[M-H]-` winner yields to
  its scored twin, at commit (passes 1, 2, the pass-6 ladder) an `[M-H]-` winner is relabelled when `[M+NO3]-` (or
  `[M+^NO3]-`) is a run channel (`PassConfig.run_adducts`, runtime; the arbitration twin needs the same), in both
  cases only where X passes the run's filter and can hold an anion (the acid exception keeps a nitroaromatic acid on
  `[M-H]-`, and never re-reads it as a hydrocarbon or N-only X `[M+NO3]-`: C14H15NO3, not C14H14); the arbitration
  flip carries the same same-ion commentary note. The reference-list prior follows the ion, so a
  listed organonitrate no longer wins its own cluster reading's tie (a chamber nitrate TOF bench: 2-3 ions). A
  labelling convention, not an identification: ion, score and ppm are unchanged. Orbitrap (the NOx-skeleton rule)
  and unknown-class runs are unchanged.

- **TOF isotope scoring: a one-sided 13C clamp against a height-dependent M+1 model, and neutral minor lines**
  (`peaky.assignment.tof_m1`; `docs/ASSIGNMENT_DETAIL.md` §2.5, Pre-Pass-4 Demotions, Post-Run Audits). On a
  TOF-class run the M+1 line is predicted at the formula's whole nominal +1 share (13C + 2H + 15N + 17O + 33S), and
  the run fits an M+1 model once, after pass 3 and before any clamp or attach cap, from every committed M0 with a
  peak at +1.00336 (median and 0.75-quantile observed / predicted by expected height in detection edges, made
  non-increasing; under 12 points the curves pooled over three TOF benches, from populations as the stage sees
  them, the clamp's clears put back). The pre-pass-4 and audit 13C clamps
  (and the fluorine 13C check) are one-sided against it: a deficit refutes as before, an excess only above the
  model's ceiling at the line's height, so a bright C11 claim whose M+1 says C16 is still cleared and a dim line 2x
  high is not; the sweeper attaches up to that ceiling, and pass 4's halogen-pair carbon bracket reads its lower
  end at it (an over-tall M+1 no longer takes the true carbon count out of the search). The local scorer reads a minor carbon / oxygen line as
  neutral where it is no evidence -- over-tall within its allowance (the M+1 up to the ceiling, another line beside
  an unresolved +H2 neighbour), merged beside an unresolved neighbour, or hidden by the picker's residual rule --
  charges a deficit on a resolvable line, and never lets a minor line's centroid into the mass term. Inside the
  ratio test's band an excess within the allowance costs nothing and one beyond it is charged on the excess over
  the allowance only, never more than the line absent, so the score never rises with the M+1 excess; the 13C
  prediction leaves out the +1 isotopes IsoSpec lists as lines of their own (29Si, 33S from S2). Pass 3's sub-mDa
  fluorinated-alias 13C term reads each alias against the full +1 share and is one-sided against the same model
  (a deficit beyond the comparative gap, or an excess the model contradicts). A stand-in (decoy arm) reads its minor lines on
  the measured sample's schedule -- the prior in passes 1-3, the measured sample's model from the `tof_m1` stage
  on, for its clamps too -- and fits none of its own. The clear commentary and per-file stats carry the model
  (`batch_summary.tof_m1`). Orbitrap and unknown-class runs are unchanged.

- **The C3-C4 small-acid band, strict, on negative-mode TOF and unknown-class runs** (`docs/ASSIGNMENT_DETAIL.md`
  §8.3; chem.contexts 0.7.0). `run_profile` now switches the band on for any negative-mode run on a TOF-class or
  unknown-class axis, the trace sample included, with the new `ContextProfile.small_acid_band_strict`: only a C, H,
  O neutral with a real C of 3-4 (no N, S, Si, P, halogen), since a TOF cannot test an S / Si line and the band read
  on Ceff = C + Si would admit C3H2O4S, C2H2O4Si and C2H4O5Si on an air context. It adds 19 neutrals in
  `clean-chamber` and 22 in `ambient-air`, all C3-C4 CHO -- C4H4O4-O7 (DBE/C 0.75) and C3H2O4 (H/C 0.67) among them,
  refused until now on a chamber nitrate TOF bench whose peaks sat within a few ppm. No NOx-skeleton readings on a
  TOF. `context_flags` records `small_acid_band` + `small_acid_band_strict`, so the evidence levels' space and the
  PDF read the same profile. Orbitrap runs are unchanged: nitrate keeps the skeleton readings and the loose band,
  bromide / iodide / other reagents and the trace sample keep the named context; positive-mode runs are unchanged
  everywhere. Negative mode is the run's own polarity, read from its analyte channels as `assign.run` reads it
  (`assign.adduct_polarity`: a cation form ends "+"), then the reagent profile's, then the context's: a single-sample
  run whose channels match no registered profile (`--adducts "[M+H]+"`, an auto-detected `[M+H3O]+`) would otherwise
  have taken the context's default, negative.
- **On a TOF, a pass-1 commit keeps its pass-1 record through a later clear** (`docs/ASSIGNMENT_DETAIL.md` §1.8).
  `pass1_outcome` now also reads `pass1 committed: <neutral> <adduct> raw <s>` on a TOF-class run, so a peak the
  carbon clamp, the mass gate or the element-evidence gate clears later still says what pass 1 read there, beside the
  `blocked_by` that names the clear; such rows had no pass-1 record. Orbitrap and unknown-class ledgers are unchanged.

- **A hard element budget, series anchors inside the budget, and pass 7's reagent-acid pair gate on a TOF**
  (`docs/ASSIGNMENT_DETAIL.md` §3.6b, `docs/CERTIFIED_NEUTRAL.md`). A context that declares what its gas supply can
  make (`ContextProfile.hard_element_budget`, on `clean-chamber`) binds every proposer to its element spaces
  (`degeneracy.run_budget_check`: the context plus its declared families; a curated formula is kept): pass 7 never
  enumerates a candidate outside them, pass 6 never proposes such a rung, and the element-evidence stage clears what
  any other route stored (`plausibility.clear_off_hard_budget`). `batch_summary.json` and the manifest's switch record
  carry `hard_element_budget`. On a hard budget and on a TOF-class run an off-budget anchor that no curated list
  names seeds neither pass 4's deep series nor pass 6's ladder (`passes.anchor_budget_check`; ladders 0.3.1, residual
  0.4.1). On a TOF-class batch a two-channel `[M-H]-` / `[M+X]-` pair commits no non-curated S / Cl / Br / Si winner
  in pass 7 (the batch's class, kept on its trace-first sample); three-channel certificates, curated acids, unknown
  class and Orbitrap runs are unchanged. On a chamber nitrate TOF bench every one of 169 per-file pass-7 commits and
  12 pass-6 rungs walked from them was an S / Cl reading outside the clean-chamber budget sitting on a CHO
  product's peak; on a field TOF none of the pass-7 pair commits on a reviewed line carried its formula.

- **TOF axis model selection** (batch.tofaxis 0.5.0): the hinge is also taken when its weighted median absolute
  leave-one-out error is <= 0.8x the constant's (`selected_by: robust LOO`), so one blended reference ion no longer
  hides a rise the others agree on (with >= 6 ions only: not in the 4-5-ion straight-line branch). An applied m/z-dependent TOF axis owns the m/z trend: no file fits masscal's
  1/mz trend on top of it (`PassConfig.axis_trend_owner`, a runtime field).

- **A TOF axis from few reference ions** (`peaky.batch.tofaxis` 0.4.2). With 4-5 usable ions the axis is a constant or
  a straight line from the first ion (whichever predicts held-out ions better), with 3 a constant; before, fewer
  than 6 left the raw axis. A cold chamber run sees few small acids: on one, five ions rose from +4.9 ppm at m/z
  108 to +14 ppm at m/z 292.

- **A TOF batch of a few spectra fits its axis** (`peaky.batch.tofaxis` 0.4.1). A reference ion whose trace spread
  the probe could not measure (a batch of five spectra) read as a noisy trace, so a chamber batch lost every
  reference ion and kept the instrument's raw axis; it is now offered at the weight of a 4 ppm trace.

- **Three TOF gates and the reagent-side lines** (`postprocess.audit_isotopes`, `PassConfig.tof_search_ppm`,
  `peaky.batch.source_ions`; assign_batch 0.13.4; `docs/ASSIGNMENT_DETAIL.md`, `docs/MERGE.md`). On a TOF-class run
  the 13C completeness check counts an absent satellite only where the picker would have reported it (no line
  within half a FWHM, above the file's local floor and the picker's 10 % residual): on four field TOF batches
  96-98 % of its clears failed that, among them truth-set analytes such as glycolic acid.NO3-. The pass-1 grid
  reaches 8 ppm on a TOF (a weak line's centroid moves 6-9 ppm from file to file in 80 % of files). The ion
  source's own anions (O2-.(H2O), CO3-., HCO3- ...), the carried-over nitrate dimer and the isotope lines of
  every reagent row are stamped as reagent rows, and the clusters' unassigned table honours the stamp.

- **Two guards on a TOF batch's axis** (`peaky.batch.tofaxis` 0.4.0, assign_batch 0.13.3; `docs/MASS_AXIS.md`).
  A reagent's own ion (NO3-, NO2-, NO3-.H2O, NO3-.HNO3, NO3-.(HNO3)2, Br-, Br-.H2O, HBr.Br- and their
  isotopologues: `tofaxis.REAGENT_IONS`) never anchors the axis, however faint -- on one nitrate TOF a +27 ppm
  NO2- line, the cleanest trace in the batch, beat the hinge the analyte ions agreed on and put a constant
  16 ppm on the m/z, moving its small acids out of the ledger. An axis whose sigma is above
  `MAX_APPLY_SIGMA_PPM` (4 ppm) is recorded but not applied to the m/z: its reference ions agree on no axis.

- **A TOF batch's merge vote reads only what a TOF resolves** (`evidence.vote_classes`, `docs/EVIDENCE_LEVELS.md`
  §13; assign_batch 0.13.1). On a TOF-class width model a per-file reading's vote class is 2 for a curated identity
  or the `--corroborate` source's agreement, 1 for an in-band ³⁷Cl / ⁸¹Br line, else 0: a ¹³C / ³⁴S line, a ladder
  anchor, a second channel or the acid branch found in one file no longer lets 2-3 files out-vote the many that read
  the line otherwise (on a field nitrate TOF, aromatic CHOS [M-H]- readings over organonitrate NO3- clusters). A TOF
  `--corroborate` source offers only the neutrals its own TOF class holds. Orbitrap votes are unchanged.
- **A TOF batch reads the clusters of a reagent it finds in its own spectra** (`PassConfig.carried_channels` /
  `carried_readings`, `passes.run_pass0_known`; batch.tofaxis 0.3.1, assign_batch 0.13.2). When the axis probe finds
  NO3- and >= 3 nitrate clusters in a bromide or iodide batch (a second reagent or ambient HNO3), every file's pass 0
  scores the located clusters on [M+NO3]- (family `carried_over`); no organic pass and no other known species opens
  the channel, and a located-only formula is never committed on the run's own channels. A TFA.NO3- or oxalic acid.NO3-
  line in a bromide spectrum is read as such instead of as an amine.Br- or aromatic CHOS ion.
- **A bromide TOF that carries nitrate over counts [M+NO3]- among an ion's mass competitors**
  (`batch.tofaxis.carryover`, batch.tofaxis 0.3.0; `levels.context.build_run_context`). The axis probe's nitrate
  core decides it (NO3- in >= 90 % of the spectra and >= 3 located nitrate clusters); it is recorded as
  `mass_axis.tof_axis.carryover` (read off `tables/tof_axis.csv` for a run made before the record). The channel is
  enumerated only: never an engine channel, never a decomposition.

- **A TOF batch's m/z is corrected by its fitted TOF axis** (`docs/MASS_AXIS.md`; assign_batch 0.13.0,
  batch.tofaxis 0.2.0). A TOF used to be measured and never corrected, so a TOF whose calibration sat +16 ppm off
  (one field nitrate TOF) was assigned against a 6 ppm tolerance it could not meet, and a nitrate TOF's axis rising
  +0.075 ppm/Da above m/z 215 read organic NO3- clusters as carbon-rich ions. The axis batch.tofaxis fits on every
  usable reference ion now corrects the time series and every scored sample's peaks (`TofAxis` is a correction model:
  `massqc.fit_from_record` reads `kind: tof_axis`), at every m/z (beyond the fitted span at the span's end value);
  held under 0.4 ppm or above 30 ppm, or when the
  caller holds the axis. The evidence windows then read the residual axis (centre 0; the applied one under
  `tof_axis.applied`).

- **Unconfirmed fluorine is a 5a ceiling, not a 5b rejection.** 19F is monoisotopic, so MS1 can never confirm
  the F count of a reading `demote_unconfirmed_fluorine` flags; the evidence scale read that flag as a rejection.
  Alone (with or without lowconf) it now caps the pair at 5a, "not established, not refuted", like the lowconf
  ceiling (`levels.decide.CEILING_REASONS`); beside any other rejection the pair stays 5b. On a 2026 chamber
  campaign's labelled-nitrate batch the flag alone held 43 of the 49 MS2-confirmed 5b readings.
- **A tracking [M+NH4]+ of a mono-oxygenate with >= 7 C is confirmed.** The amine gate capped every tracking weak
  X (<= 1 O or <= 4 C) at Candidate with its split open; against MS2 the tracked weak X were adducts 10:13 at
  <= 6 C and 9:1 at >= 7 C (the one wrong a hydrocarbon). The cap now keeps X with <= 6 C
  (`cleanup.AMINE_WEAK_TRACKED_MAX_C`) or no O (`cleanup.nh4_weak_tracked`), in the merge gate and the levels' gate.
- **The batch releases ringing flags that sit on a reading's isotope line** (`iso_checks.release_ringing_lines`,
  merge-gate key `ringing_lines`). cleanup's ringing rule is geometric (a weak peak within 12 mDa of a
  >= 100x brighter one), so it also marks real M+2 lines that sit under a +H2 homologue's M0. Over the batch
  series a lobe keeps a constant ratio to its ringing parent and a line to its own ion: a flagged row on a
  predicted line of a committed reading that follows that reading (ratio cv <= 0.30 and <= 0.7x its cv against
  the parent, 0.5-2x the predicted share, >= 20 spectra) becomes its iso_child in the per-file ledger. On an
  NH4+ composite of a 2026 chamber campaign 202 of 544 such rows were released, 0 of 243 with the predicted
  positions shifted 5 mDa; the levels change little (three readings gain a matched line, no level moves),
  because a line in the ringing zone already reads untestable rather than absent.
- **Test (c)'s per-file carbon count takes rule C's S/N condition.** Where rule C cannot test a pair the
  evidence scale reads the carbon count from the per-file 13C lines; that fallback kept the 5x-edge test alone,
  so with rule C gated on predicted 13C S/N >= 10 (below) the pairs rule C now leaves untestable fell to the
  fallback and read the hidden lines as 0 C: on an NH4+ composite of a 2026 chamber campaign 371 pairs were
  rejected (5b) by "13C reads -0.2 C for 10 (per-file 13C, ...)" against 63 before, 79 of them readings MS2
  confirms. A file now counts there only at a predicted 13C S/N >= `iso_checks.C_MIN_SNR13`; 5b fell to 7
  pairs of the MS2 set (3 right), 4a rose to 120 (118 right).
- **A missing isotope line in a bright peak's ringing zone is untestable, not absent.** cleanup's ringing
  rule marks an unexplained peak within `RING_DMZ` (12 mDa) of a peak >= `MIN_RING_PARENT` cps and
  >= `RING_FACTOR` x brighter as an artifact, and the levels' line probe already read such an artifact as no
  line; a line the picker did not keep at all there still counted as absent. Pinonic acid's `[M+NH4]+`
  (C10H20NO3+, MS2-confirmed) was rejected on "2x13C absent in 6/6 files": its 2x13C and 18O lines sit 9-12
  mDa under the C10H18O3 `[M+NH4]+` M0 (0.4-2.3 M cps), were flagged as ringing in 19 of 26 files (the 18O
  line tracks pinonic acid, slope 0.93 +- 0.04, not the neighbour) and not picked in the other 7. The probe
  now reads a missing line there as 'shadowed'. `cleanup.RING_DMZ` names the zone for both.
- **The 13C completeness check reads a missing line by its predicted S/N on Orbitrap-class
  spectra.** The clear needed the predicted 13C height >= 1.5x the per-file height gate, one
  number per file; a composite file's windows report down to floors 2-14x apart (a 2026 chamber campaign's
  NH4+ composite: its 131-436 window nothing below ~510 cps against a ~43 cps file edge), so the audit
  cleared ~330 readings per NH4+ file on lines no spectrum could show, 46 MS2-confirmed ions among
  them. It now also needs the line's predicted S/N >= `PassConfig.audit_min_snr13` (10; a
  CHO/CHON 13C line is present 94-99 % of the time from 7-10, 0-5 % below 3). TOF runs, trace
  samples and rows without an S/N keep the height gate only. The batch's rule C (`iso_checks`,
  `C_MIN_SNR13`) and the evidence scale's line test (`levels.lines.DET_SNR`) count a spectrum / file
  the same way: without it the restored readings, their 13C lines under their window's floor, read
  0 C and pulled rule C's pooled bias to -0.84, so every reading's carbon count came out x6 and 790
  of the NH4+ composite's pairs were refuted (5b) against 221 before. The line test's S/N condition
  binds its contradictions only: the positive fact (an own in-band isotope line, `matched_elements`)
  still counts every file at 3x the gate, so a line seen under its window's S/N 10 confirms as before
  (with the condition on both, 14 MS2-right Ur+ readings fell from 4a to 4b).
- **The amine gate keeps a multifunctional oxygenate's `[M+NH4]+` reading.** It re-read every
  unconfirmed `[M+NH4]+` of X as `[M+H]+` of the amine X+NH3. Against MS2 on a 2026 chamber campaign, X
  with >= 2 O were NH4+ adducts 117:4 (NH4+ CIMS) and 35:8 (Ur+ side channel), X with <= 1 O
  amines/amides as often or more. Now only a weak X (<= 1 O or <= 4 C, `cleanup.nh4_weak_neutral`)
  is re-read (and, on a side channel such as uronium's, an X whose parent channels are absent from
  the time series; not on an NH4+ run, `nh4_main`); a weak X that tracks its parent keeps the reading (with the
  ion-level tiers below, its tier too, and a note that the split is open) and no longer earns 4a (its source-made amide tracks the carbonyl too: the 15 tracked readings MS2 refuted were
  all weak), and the evidence scale's `AmineGate` mirrors both (split open).
- **The merge vote gives an aromatic-heteroatom neutral at the dimer mass no evidence class**
  (`plausibility.aromatic_heteroatom`: C >= 20, DBE/C >= 0.5, N/S/P). Its isotope "confirmation"
  in a few files outvoted an oxygenated dimer read in more: C28H30O7S `[M-H]-` sits 0.27 mDa from
  C20H30O11 `[M+^NO3]-` (C8 S = H ^N O7), and MS2 read the dimer.
- **A reading the label twins refute is capped Candidate** (`label_twins.demote_vetoed`,
  `merge_gates.label_veto`), not only rejected at 5b: 5 of the 6 14N organonitrates MS2 read as
  `[X'-H]-` sat Assigned as `[X+NO3]-` clusters. With the ion-level tiers this holds for a refutation
  that names another ion (the 13C shadow, a `[Y+^NO3]-` reading with no 14N twin); an `[X+NO3]-` line
  that is "cluster or organonitrate undecided" is the organonitrate's ion too, so it keeps its tier
  and says so (`merge_gates.label_veto.noted`); on a 15N-nitrate field campaign that cap kept 4 truth
  A/B lines off Assigned and caught no wrong ion.
- **Urea adducts of hydrocarbons and N-rich neutrals are noted** (`cleanup.note_implausible_urea_adducts`,
  `merge_gates.urea.noted`): the same ion as protonated X+urea, so the split is open. (First built as a
  Candidate cap; with the ion-level tiers below it is a note and the tier stands.)

- **The tier answers "is the ion right?"; a doubt about the neutral / adduct split goes to
  the claim.** Three positive-mode rules capped the tier at Candidate although the ion was
  established and only its split was open: the reagent-N isobar (an N-free neutral on
  `[M+NH4]+` / urea is the same ion as a protonated N-richer neutral, `tiers._reagent_n_isobar`,
  from either side), the merge's amine gate (`cleanup.prefer_amine_over_ammonium`: an
  unconfirmed `[M+NH4]+` re-read as the `[M+H]+` amine, and the amine-impossible keep) and the
  merge's hydrocarbon-on-N-cluster re-read (`cleanup.relabel_reagent_n_adducts`, which also
  set the confidence to "Low (reagent-N re-read)" and a tentative lead). None of them moves
  the tier now. An isobar row is tiered on its ion's own evidence: its isotope lines count
  again, and a row with no isotope line, second channel or series anchor is no longer capped
  -- it reads Assigned wherever no other rule holds it, on mass uniqueness alone (nine in ten
  of the per-file rows that move on a uronium field campaign). One ion-level bar stays on
  these rows: an ion that carries at least three analyte nitrogens in every stored reading
  and has nothing but its mass is Candidate (`nitrogen-rich ion on mass alone`,
  `tiers.REAGENT_N_RICH_MIN`, the speculative-residual demote's N >= 3 bar). The row says
  `reagent-N split open: ...` (`tiers.REAGENT_N_OPEN_MARK`) where the split-aware verdict --
  the rules as the cap read them -- differs; a resolved count keeps its `nitrogen count fixed
  by ...` wording, and a row another rule holds keeps its reason. The re-reads change the
  label only and keep the tier the vote gave the ion; the labels they write are unchanged.
  The merge vote ranks by a private `vote_tier` (Candidate where a file's reagent-N split is
  open), so the label of a same-ion pair is still decided by the files that could fix the
  nitrogen count and the best-row pick is the one it was; the merged tier is the winning
  ion's best per-file tier, whichever label a file read it with, and the losers' description
  prints their tier. A batch-level re-read row is now levelled from the pooled pair it
  replaced (the same ion): 4b with its split open where that pair established the ion, 5a
  where it left a competitor, still no level from a 5b pair (`evidence.stamp_merged`,
  `cleanup.reread_source`). Negative-mode runs are byte-identical. Replayed offline on the
  stored ledgers of a uronium Orbitrap field campaign (12 batches), against its synthetic
  truth set (ion-level): truth A/B ions Assigned in some batch 2186 -> 2593 of 2671, per
  batch 10 642 -> 14 688 of 15 711 pairs, none lost; Assigned readings 2825 -> 3860 at
  precision 0.984 -> 0.984 (0 wrong ions, wrong role 1.4 -> 1.4 %); unlevelled merged rows
  3592 -> 67. On the release acceptance set the uronium run gains 4 true readings (34 -> 38
  of 42) and 0 of its 8 known-false ones; the negative-mode runs do not move. Known limits:
  Assigned no longer implies that the neutral is identified (read `claim`: Assigned + `ion`
  is an established ion whose split is open). At the reading level (the neutral / adduct
  written) the amine gate's default re-reads ("only weak tracking", "parent flat") write the
  amine where the truth set decides the split for the ammonium adduct in 412 of the 558 such
  readings that move to Assigned on a decided line; over all three rules the truth A/B lines
  whose Assigned reading writes a split the truth decides otherwise go 43 -> 167. On a
  uronium decoy file (its mass axis shifted by +9 and by -9 ppm, every Assigned reading
  wrong) the two shifted arms together Assign 18 -> 28 readings against 461 -> 621 on the
  unshifted file before the post-tier demotes, 12 -> 17 against 460 -> 616 after them
  (without the nitrogen bar 18 -> 44 and 12 -> 23).
  Merged with the amine gate by oxygen count (a multifunctional X keeps its `[M+NH4]+` reading
  by default, so fewer readings are re-read at all). Its two same-ion caps follow the same rule
  and became notes: a tracking weak X kept as `[M+NH4]+` (`cleanup.nh4_weak_tracked`) and a urea
  adduct of a hydrocarbon or an N-rich X (`cleanup.note_implausible_urea_adducts`) keep their tier
  and say the split is open. Kept as caps they would have taken 33 truth A/B lines of a uronium
  field campaign off Assigned for one wrong-ion line. The numbers above were measured before that gate.

- **Fluorine by evidence: a CF2 ladder lifts the fluorine refusals, its 15N alias's 14N twin
  and its own 13C line refute it, the fluorinated family reaches F25, and the family's sub-mDa
  aliases answer to their 13C line (`assignment/fluorine.py`).** 19F has no minor isotope, so a
  partially fluorinated reading (F < 2H) was capped at Candidate and an F >= 4 reading flagged
  below assignability ("unconfirmed fluorine", hard 5b) whatever the spectrum showed -- on a
  15N-nitrate field batch's 128-600 window 52 truth lines sitting on CF2 ladders were refused
  that way. A reading whose ion +/- k CF2 (k <= 3, every member still fluorinated) shows as >= 2
  picked lines of its file, one of them a +/-1 neighbour (at the row's own m/z +/- k x 49.99681,
  inside the exact-offset window on a calibrated Orbitrap, at 1/30-30x its height), is no longer
  refused: it is Candidate, without the flag, until >= 3 members of its ladder are committed, and
  then takes the tier the normal rules give it; the element-budget demote keeps such a full
  ladder member as it keeps a committed CF2 step. Two lines refute a ladder and the refusal then
  stands, saying why: on a 15N-nitrate ledger the 14N twin of the reading's C2F3 -> H2^NO4 alias
  (0.21 mDa; a line 0.99703 Da below at 0.5-5x the reagent's 14N share f, tested only on a
  reading that carries no ^N: a labelled reading's own twin cannot be told from its alias's, it
  read up to 5x f on that batch), and the row's own 13C line when it contradicts the carbon
  count. The 13C line cannot split that alias (the swap moves two carbons), so on a 15N-nitrate
  ledger a ladder whose alias no line tested -- the reading carries ^N, or the alias's twin would
  read under the floor -- stays Candidate however many members are committed
  (`ALIAS_UNTESTED_HOLDS`); an alias that cannot exist (the swap lowers the DBE by one: a DBE-0
  reading has none) is not held. The `fluorinated` family's F ceiling is 25 (was 17: the chain
  propagation stopped at the first F18 member, whose C+8 H+1 F-5 alias then took the line) and
  the degeneracy / level space's F ceiling follows it where the family opened; a context that
  leaves max_F uncapped (food, none) is still enumerated to F17 until it does. In pass 3's
  fluorinated arbitration the readings within 1 mDa of the top one are aliases; where the peak's
  13C line (unexplained or an earlier pass's M0, never another row's isotope) is testable and its
  carbon count sits clearly nearer one alias -- by >= max(2, 2 sigma) carbons, sigma 12 % of the
  count plus the line's S/N -- each farther one pays 0.30 effective score (C12H9F15 against
  C20H8F10 had been settled by a 0.3-ppm mass term; the comparison reaches C15 against C23, where
  the audit's 0.35 n tolerance cannot). Replayed offline on that batch's stored per-file ledgers
  (the tier stages, the merge vote and the stored pass-3 alternatives; no re-scoring, so the F18
  members are not in it): 17,270 per-file F rows lose the below flag and 41 become Assigned; the
  merged Assigned rows went 4184 -> 4195 (+21, all 13 verifiable ones the truth's reading; -10,
  where the vote now picks the unflagged F reading of a line at Candidate), the verifiable
  precision 92.66 -> 92.76 %, and 4 of the 52 refused truth lines are Assigned in at least one
  zone (13 line-zone pairs) -- without the hold 30 (73), at 15 new merged rows against the
  truth's reading compared with the code before (16 more than with the hold), 8 of them exactly
  the alias. The 13C term moved 262 per-file winners onto the truth reading and none off it;
  only pass 3's fluorinated arbitration reads it (pass 2's GKA and pass 4's deep-series
  proposals settle the same aliases on the mass term). On the finish-line runs no row's verdict
  moves (H1, H2 and H3 unchanged in the replay); the 15N-nitrate run's merged Assigned goes
  641 -> 645 and the TOF run's 785 -> 787 (F readings with full ladders: C2F5-, C3F7-, C4F9-),
  and the F25 ceiling rewrites the degeneracy count and note of a labelled-nitrate run's heavier
  rows. The labelled rescue (`labeled.rescue_labeled`) still re-reads a partially fluorinated
  fit as a 15N product whatever its ladder. The GKA figure (`reporting/gka_figure.py`) still
  drops an unanchored F >= 4 neutral by formula, but now draws one the ledger did not refuse (no
  below flag, or Assigned). A reading the ladder does not lift keeps the flag, which the
  evidence scale reads alone as the fluorine 5a ceiling, not a rejection (see "Unconfirmed
  fluorine is a 5a ceiling" above); a reading whose ladder a line refutes is refuted, not only
  unconfirmed: its refusal note is a second below-assignability setter (`refuted fluorine
  ladder`), so it stays 5b; a reading whose ladder lifts the refusal but is not full (fewer than 3
  committed members, or an untested 15N alias; Candidate) takes the same 5a ceiling (`fluorine ladder
  incomplete`, the pair fact `f_ladder_lift`).

### Added

- **The calibration's band steps come off an Orbitrap's axis before the lock model
  (`--axis-fingerprints auto`, the default; `refresh` reads every document from the server
  again, past the cached copy, and caches the final, readable documents it gets; `off`
  reproduces the previous behaviour; `--axis-fingerprint-dir DIR` reads the documents from
  disk).** Mascope now serves, per sample item, the **axis fingerprint** of a raw Orbitrap file
  (schema `mascope.axis_fingerprint` version 1; `mascope-sdk >= 2026.10.28`, now the minimum,
  has `samples.get_axis_fingerprint`; an older SDK reads the same route): per acquisition mode
  the grid of ~16.28-kHz frequency bands and each band's spacing anomaly, from which the m/z
  correction the mass calibration wrote into the band follows exactly. Those per-band
  corrections leave steps of the m/z error at the band edges (0.3 ppm to tens of ppm) that a
  lock mass cannot remove and the lock model can only leave as gaps or stop at.
  `batch/axisframe.py` reads every item's document, pools the items of one calibration into one
  table and grid (documents of one calibration agree on every band to a few hundredths of a
  ppm; different calibrations differ by 2 ppm or more), takes a robust local trend out and
  applies only the band-wise residual (`m_W = m (1 - d e-6)`). The trend is a local quadratic
  over 13 bands whose robust scale is floored at 0.1 ppm, so on a served table a band more than
  0.47 ppm off its trend is a step; it reads a band only from its support (the band itself,
  bands on both sides of it that carry a trend of their own, or one beside it), and a band its
  trend reaches from one side only, two or more bands past the bands carrying it, gets no step
  beyond that cut-off: it is counted as extrapolated and left to the lock model. A member
  contributes to the pooled table only the bands that carry a trend in its own table. The lock
  model is then fitted on that step-free series unchanged, with its cap, and the composite is
  applied per item only when a truth-free gate passes: no step left within a band of a grid
  edge, no residual lock step above 0.5 ppm across one, a predictive verdict, no shorter reach
  than the plain lock model and no worse held-out error than 1.5x its own. Under the W fit's
  verdict `axis_ok` (nothing smooth left to correct) the band steps are applied alone, and only
  inside the W fit's lock domains. The plain lock fit is made first and stands whenever the
  gate holds. All or nothing per batch: every item needs a usable document of one calibration
  (status `ok`, a measured grid, no stitched sample, >= 8 measured bands, no band step above 60
  ppm), else no frame is applied. With `off`, on a TOF, under a hold or when the first item
  asked is served no document, the summary (its wall clock aside), the ledgers and every table
  are byte-identical to a run of the code without the feature (main before this change) and
  nothing is recorded (an opt-in test, `PEAKY_MAIN_WORKTREE`, compares an `off` run with a
  checkout of main; CI runs the off / 404 / TOF / no-document arms against the run without the
  feature); once a document is served and no frame is applied, the run adds only
  `batch_summary['mass_axis']['frame']` (`held` says why),
  `run_manifest.json['input']['axis_fingerprints']` and that record summarised in the
  manifest's counts. Recorded when applied: `batch_summary['mass_axis']['frame']` (the
  documents' sha1 and status, the calibration group, both lock fits, the gate, per item its
  grid, bands and counts), `tables/mass_axis_frame.csv`, `frame` = `W` on
  `tables/mass_axis_locks.csv`, and `run_manifest.json['input']['axis_fingerprints']`; the
  manifest's counts and the run registry carry the frame record summarised. A document of an
  unexpected shape is refused with its reason and never cached, a reader or frame path that
  raises holds the frame with the plain fit standing, and the fetch stops at the first item
  served no document (the frame needs them all), its reason without the server's address.
  `peaky publish-batch` puts a frame run's merged rows back on the server's axis per source
  item (`srcs`, the median) and warns when a row's sources disagree by more than half the match
  tolerance; the PDF's coverage and batch-max tables read the corrected series
  (`data/<tag>_ts_corrected.parquet`, and a pool's per-group reports their group's slice of it)
  when the frame's correction passes 4 ppm anywhere, the run's recorded input staying the raw
  one. In comparison runs on Orbitrap batches against the same code run with
  `--axis-fingerprints off`: where the frame was applied, the lock walk on the step-free series
  reported none of the band-edge steps the plain walk had left as gaps and, where the plain
  walk stopped short, reached past one more band edge; more of an independent assignment's ions
  were Assigned and fewer were missed off the axis, with small changes either way on the part
  of those ions held out from tuning. Where the gate (a residual step at a band edge) or files
  mixing calibrations held the frame, the run matched the plain one. docs/MASS_AXIS.md
  describes the stage.
- **`NH4_14N`, the unlabelled ammonium profile** (`[M+NH4]+` / `[M+H]+`, TIC, the uronium
  context), until now a `--reagent-config` JSON of a 2026 chamber campaign.
- **`pass1_outcome`**: pass 1 records on each target peak it left unexplained why (no grid
  formula / context refusal with its reason / unscored / best reading under tau_low /
  not committed), and logs the counts.

- **mascope-sdk >= 2026.10.20 (Mascope 1.13).** The earlier SDKs cannot read a stitched sample's
  peaks from a server of Mascope 1.12 or later: the peak listing names the sample's scan ranges
  (`segments`) beside its peaks, and every `samples.get_peaks` / `load_peaks` of such a sample
  raised `ValueError: All arrays must be of the same length`. The new SDK puts each peak's scan
  range in a `segment` column and the ranges (label, scans, microscans) in
  `df.attrs['segments']`; peaky's fetchers return both as the SDK gives them (the cached peak table
  keeps the column and, in its parquet, the attrs), and nothing downstream reads them yet. Read
  against raw per-scan centroids of stitched four-range files, `get_peaks` and the default
  (`average=True`) `load_peaks` heights agree with the per-scan means within 6 %;
  `average=False` is the sum, the mean times the scans of the peak's range.
- **A batch time-series load is whole or refused.** The SDK reads a batch's samples concurrently
  (8 at a time by default) and, when some of those reads fail, returns the others; the earlier SDKs said so
  only in a log line, so a burst refused by a proxy left samples silently missing from the time
  series. The SDK now marks such a frame (`attrs['complete']`, `attrs['failures']`), and
  `fetch_batch_peaks` / `fetch_pooled_peaks` re-read the samples whose failure was transient (a
  proxy's block page, a gateway 5xx, a timeout) up to three times with back-off, and raise
  `IncompleteLoad` naming the samples still missing, or at once for any other failure.
  `$PEAKY_LOAD_WORKERS` sets the concurrency (unset: the SDK's 8).
- **`peaky curate` writes with the API token where Mascope allows it.** Mascope 1.13 opened
  dataset create / rename / move / delete, batch rename / copy / delete, sample copy / move /
  update and raw-file delete to API tokens (`curate.TOKEN_WRITES`); those no longer need a session
  cookie. Workspace writes, batch create and import, rematch, sample delete and file reprocess
  still do, and are refused without one before anything is sent; a token write that an older
  server refuses (401) says to pass a cookie.

### Added

- **A TOF batch records the axis its evidence windows will read** (`batch.tofaxis`, `batch_summary['mass_axis']['tof_axis']`,
  `tables/tof_axis.csv`). The reference-ion probe the batch is measured with also fits a constant or a hinge
  a + s·max(0, m − m0) over every usable reference ion (not only the anchors), weighted by trace cleanliness, with
  outliers clipped, a 2 ppm sigma floor, sigma growth outside the fitted span and an `extrapolated` scope; a bromide
  batch also probes the carried-over nitrate core. On a nitrate TOF whose anchor-tier verdict read "clean", the fit
  followed a rise from ~+0.5 ppm below m/z 215 to +5 ppm near m/z 290, and every reviewed line inside the fitted span
  fell within 3 sigma of it. Nothing reads it yet and no m/z moves (assign_batch 0.12.2).

### Fixed

- **`tables/selected_samples.csv` is byte-stable across pandas versions.** The sample table's `tic` (the sum of a
  file's peak heights) kept the summation's last bits, which differ between pandas 3.0 and 3.1, so the golden
  comparisons of the selection failed on one of the two; the sum is now rounded to 1e-3 (`sampling` 0.4.1).
- **A measured width model whose exponent is clipped stays on the measured peaks.** `tracefirst.measure_resolution` held a fitted exponent outside 0.5-2.5 at the bound but kept the intercept of the
  unclipped fit, so the model passed far from every peak it was fitted to: on an undersampled TOF profile (fitted slope
  below 0.5) R(200) read 323 against a per-peak R of about 4 100, and the instrument-class and FWHM-sized windows used
  that number. The scale is now refitted at the clipped slope and the clip is logged; an unclipped fit is unchanged.

- **The repo-root `.env` is found from any directory.** `io_mascope._REPO_ENV` sat one level too deep (inside the
  package), so the clone-root `.env` was never searched and a run started outside the clone reported "No Mascope
  credentials found"; the test asserted the same wrong path. The search now follows the documented order
  (`--env` / `$MASCOPE_ENV` > repo-root `.env` > `./.env` > `~/.mascope/.env`). Note for editable installs: the clone's
  `.env` now takes precedence over a `.env` in the working directory; pass `--env` to use another one.
- **`peaky setup` writes an active `PEAKY_OUTPUT_DIR` line.** The copied `.env.example` carries a commented
  `# PEAKY_OUTPUT_DIR=`, which the substring check took for a setting, so the line was never written and run
  outputs fell back to `~/peaky-output` instead of the workspace's `output/`. Only an uncommented assignment counts now.
- **Renaming a batch keeps its target collections.** The batch PATCH requires
  `target_collection_ids` and replaces the batch's collections with them; `update_batch` sent
  none, so the server refused the rename. It now reads the batch's current collections and sends
  them back, unless `target_collection_ids=` is given.

- **The evidence scale opens a contaminant family only on real evidence, without cross-family
  mixtures.** A family opened the level space (its competitors for every pair) from committed
  `contaminant:<family>` rows in two files, Candidate junk included, and any competitor left
  forces 5a: on a uronium batch a few Candidate fluorinated rows opened `fluorinated`, and the
  C2H-6N2O2 == FPSi alias (0.064 mDa) of every CHO urea adduct (C15H32FPSi [M+H]+ beside
  C16H22O·urea H+) parked hundreds of ions at 5a 'tentative'. A row-opened family now counts for
  a file only when a row of it is Assigned or its own diagnostic line (34S, 29Si / 30Si, 37Cl,
  81Br in any of the ledger's spellings, of an element the row's neutral carries and its adduct
  does not) is committed;
  `fluorinated`, whose rows no isotope can confirm, needs a CF2-step chain of
  3 Assigned F neutrals on any adduct (a perfluoroacid series counts, also split between [M-H]- and
  a nitrate cluster); it must hold in two files,
  as before (`context.level_families`, `family_evidence`). The context's declared pass-3 families
  stay. A family's profile keeps another heteroatom of the context's budget only when an open
  family brings it (`space.level_profiles`): no F+P / F+S on a uronium run, no F+Cl / F+Br on
  ambient air. The ions only the former space proposes are listed in `competitors_left` as `not
  counted (element family not open on evidence)` (every one) and counted in the evidence text,
  never a competitor; they still vouch for their own isotope lines in test (b), so a refutation
  through one stands. A committed reading the narrower space does not admit (it needs such a
  family, or is such a mixture; a curated formula is judged by its heteroatoms, so a registry
  perfluoroacid on a run whose fluorine has no evidence counts) is levelled in the former space
  exactly as before (`space.space_of`), so a fluorine reading meets its own family's
  competitors. A committed reading carrying a heteroatom (S, P, Si, F, Cl, Br, I) none of its own
  in-band lines confirms (a line of an element its adduct adds is not its own) takes no competitor
  away either (`competitors.unconfirmed_heteroatoms`):
  an Si2 reading of a CHO urea adduct (Si2H4 == CO3) beside an unevidenced fluorine reading stays
  5a. The former space is enumerated only where its profiles differ. `scripts/level_ledger.py`
  restates the record. The degeneracy audit and every tier are
  unchanged. The labelled-nitrate level fixture's expected table and vector are re-pinned
  (`tests/fixtures/levels/README.md` lists the diff); the uronium fixture does not move.

- **One commit contract for the heteroatom routes: a reading shows its own isotope line, or it is
  not committed.** The per-peak grid proposes C / H / N / O only, so an S, Cl, Br or Si reading
  comes from a widened route, and those routes committed with weaker evidence than pass 1. On a
  15N-nitrate field batch, pass-7 certificates committed P / S / Cl readings of fluorinated lines
  whose 34S / 37Cl line was predicted at 2-4x the noise edge and absent in every file; contaminant
  families committed at `tau_suspect` 0.50 (a siloxane Si3 reading took a bright S line whose 29Si
  line no file showed); the isotope-gated recovery took another ion's M0 5.6 mDa off as a 37Cl line;
  the envelope sweep, the final satellite reclaim and the scorer's lines of a certificate attached
  neighbour ions 2.6-4.8 ppm off a predicted 34S / 18O / 37Cl / 29Si position, or at 2-3.7x the
  ratio. Now, on an Orbitrap-class run: (1) `satellites.own_line_verdict`: a reading whose neutral
  carries S / Cl / Br / Si must show its own 34S / 37Cl / 81Br / 29Si / 30Si line at the exact
  offset (the twin window floored at 2 ppm) where the line is predicted at 2x the resolved height
  gate or more; absent there (and no neighbour within one FWHM of the run's own width model,
  `cfg.width_model`, could hold it as a blend) the commit is refused and the peak's row says why
  (`REFUSED (own_line: ...)`). Untestable lines (dim, masked by the reagent's halogen, held by a
  taller line) keep today's outcome; a route that declares `line_gate='strict'` commits them at Low
  at most. Applied in `commit_winners` (passes 1-3, 5), pass 7 (pooled over the certificate's
  members: one member showing the line is enough), the residual's iso-pair and series stages, pass
  6's ladder gap-fill, the reference-list and labelled rescues, the off-cal re-arbitration's
  alternatives, and pass 0 (a refused known species leaves a `deferred` lead under 4x the gate,
  `refuted` from 4x). (2) The pass-3 contaminant families commit at `tau_low` (0.70), pass 1's bar.
  (3) The isotope-gated recovery reads each candidate's M+2 at its own offset within max(2 ppm, 3
  sigma) at 0.5-2x its prediction; the envelope sweep, `cleanup.reclaim_satellites` and the
  scorer's lines a commit attaches after calibration (passes 2, 3, 5 and 7) take a heteroatom M+1 /
  M+2 line as the parent's own only there (0.3-2x where the line is predicted under 4x the gate);
  the 2-ppm floor is the satellite's own scatter (a weak line on the shoulder of a taller
  fine-structure line is picked up to ~1.7 ppm toward it). (4) The batch's known-species cap is
  monotone: the neutral's own 13C line counts toward the two lines, and where the vote reads the
  species, one whose pass-0 rule demands corroboration (now with the silanediols, whose Si M+1 gate
  is such a rule) is capped on exact mass alone too, while a family whose rule is exact mass is
  never capped; a species that locks over the vote's reading needs two lines whatever its family.
  Off an Orbitrap (TOF, unknown class, the trace sample) items 1 and 3 are inert. Offline replay on
  the stored ledgers of that campaign: 1,280 per-file heteroatom rows refused (6 Assigned, each still
  Assigned in other files), 6,961 per-file contaminant-family rows under 0.70 no longer committed
  (all Candidate), 841 of 7,692 heteroatom M+1 / M+2 lines left as their own peaks (694 sweep, 108
  reclaim, 39 scorer lines; the reclaim re-attaches none of them); the known-species cap
  lifts five truth lines to Assigned (2-(methylthio)benzothiazole x2, tetramethylthiourea, dimethyl
  sulfoxide, a malathion transformation product) and drops one (sulfuric acid, Assigned only where no
  file showed its 34S line). The release acceptance rows touched by the contract (a chlorinated
  product, the D5 siloxane) show their lines.

- **A sub-ppm lock model is applied without the locks that disagree with their neighbours.** A
  smoothing spline (GCV) drawn through every lock bends towards a few co-located locks that read
  0.6-0.9 ppm off their neighbours (a lock on a line blended with a brighter ion's 13C line, a
  labelled alias): on a labelled-nitrate batch the sub-ppm branch applied a model that rose
  +0.10..+0.15 ppm over m/z 261-269 and corrected a true cluster line by +0.23 ppm, out of Good in
  all 7 files it was Good in before the branch existed. On that branch only, after the verdict
  (which stays the as-built model's), each spline segment is refitted on its non-bright locks less
  the ones more than `LOCK_REFIT_PPM` (0.5) off a Theil-Sen line through their 6 nearest, dropped
  one at a time, the worst first (`axislock.AxisModel.refit`); line segments, domains and the grid
  stay as built, a model that drops nothing is applied as built, and the edge carry is read off
  the kept locks. Replayed with the built code on the stored as-built models: the labelled-nitrate
  batch drops 12 of 297 locks (its correction at the line +0.227 -> +0.056 ppm), a positive
  benchmark batch 26 of 634, a field campaign's five sub-ppm batches 0, 0, 0, 1 and 47 (the last a
  uronium batch whose lower edge carry moves -0.277 -> -0.205 ppm toward an independent axis,
  -0.199); held-out error on all segment locks 0.094 -> 0.090, 0.072 -> 0.064, 0.0705 -> 0.0623
  ppm. `mass_axis.refit` records the dropped locks.

- **A line just outside the batch axis model's scope is judged at the model's edge, not at a centre
  read off the corrected axis.** The lock model corrects peak m/z only inside its scope, but a
  file's centres -- the scorer's `mu` (the anchors' median, or zero for an `axis` file) and
  calibrate's `cal_mu` -- are fitted on the mostly corrected peaks, so a peak beyond the model's
  first or last lock, still on the measured axis, was judged against a centre from the other axis:
  on an EasyIC batch the sub-ppm bar newly corrects (locks up to m/z 129, -0.73 ppm there) the
  C9-C12 hydrocarbons above it fell from 373 to 35 Assigned per-file rows. A model applied through
  the sub-ppm branch (largest correction and the locks' raw median under 1 ppm) now CARRIES the
  axis at its first and its last lock into the scoring centre of every line up to
  `assign_batch.EDGE_CARRY_DA` (30 Da) beyond it, each end's value read off its end locks (the
  model there plus the median residual of the end segment's non-bright locks within
  `axislock.EDGE_LOCK_DA`, 5 Da, at least three, else the model's own end value: a spline's end
  knot can leave its own locks) (`AxisModel.edge_carry_record`,
  `masscal.edge_carry_at`, `PassConfig.axis_edge_carry`): the local scorer judges each matched line
  at the file's centre plus that value (`score_candidates_local(centre_offset=)`, per line), and
  every calibrated centre at a line's m/z adds it -- `cal_center` / `z_of`, the isotope-gated
  recovery, the speculative-residual demote, the labelled and reference-list rescues, the tier
  calibration (`_calibrate`, `_cal_z`, `ppm_error_cal`), the off-calibration re-arbitration and the
  degeneracy window -- while every centre fitted on the file's own rows reads a row past the edge
  on the carried scale: calibrate's backbone and mass-trend rows, the tier calibration, a `fitted`
  file's anchors (`sample_mass_errors(carry=)`), an uncalibrated file's display centre (the
  Assigned rows' median) and a batch's pooled tier calibration (its core, `pool_calibration(carry=)`,
  and the file's own centre it lends a window about; the lent window takes the file's carry). No
  m/z moves. In
  scope, in gaps and holes (a step there is unseen), past the reach (a curved labelled-nitrate axis
  bends 0.2-0.4 ppm away from its edge value further out), and on every batch whose model is
  applied at 1 ppm or more or by the reference ions, nothing changes: those batches run
  byte-identically, their out-of-scope lines still judged against the in-scope centre. Past the
  reach a line is judged at the file's centre as calibrate and the tier calibration now fit it,
  on the carried scale: a few hundredths of a ppm off where it was. Records:
  `mass_axis.edge_carry` (also on the model, `wave.stats.edge_carry`; each end `{mz, ppm,
  model_ppm, n_locks}`), `pattern_scoring.axis_edge_carry` (with `share` and `anchors`),
  `per_file.axis_edge_carry` (`reach_da`, `m0_carried`); a stand-in inherits it with the snapshot.
  Replayed offline through the built code on a field campaign's stored runs (truth A/B M0 lines
  outside the scope, file x line rows passing score >= 0.70 and the mass gate; at score >= 0.80,
  the Assigned-level reading, in brackets): on the five batches the carry reaches 2,570 -> 3,606
  rows (2,157 -> 3,326; main 1,816 / 1,566), 408 of the 447 rows lost against main recovered (all
  370 on the EasyIC field batch: 61 -> 437, main 404). Newly lost against main: 4 (6): 3 marginal z
  flips past the reach through calibrate's refit (z 1.94-1.99 -> 2.00-2.01, score < 0.80), a line 0.04
  Da below a uronium model's first lock in one file (score 0.91 -> 0.74; its edge value -0.28 ppm, the model's
  end knot -0.41, an independent axis -0.20), and at 0.80 three uronium lines above the model's
  last lock in four files (one lock within 5 Da: the model's end value, -0.33 ppm, carried; score
  0.83-0.98 -> 0.74-0.78) and an EasyIC C11H18+ line reading 0.45 ppm off its axis (score 0.95 ->
  0.78). Of those batches' in-scope rows none loses status and 1 (7 at 0.80) gains (an isotope
  line outside the scope). Batches with no carry (axis not applied, applied at 1 ppm or more, the
  stepped sentinel axes) replay byte-identically: scored frames, calibration and tiers.

- **A 14N line that is the 13C shadow of a brighter ion is no reading's own ion (rule K, labelled
  nitrate, Orbitrap-class).** A 14N line CxHyNOz- sits 8.106 mDa (13C + H - N) below the 13C line of
  P = C(x+1)H(y+1)Oz-. On a 15N-labelled nitrate benchmark batch (R ~125k at m/z 200) the
  `[M+NO3]-` reading C10H18NO7- was Assigned although the line is a fixed 0.11x of the 13C line of
  C11H19O7- above it (sd(log) 0.10, r 0.96 over 209 spectra) and its 15N cluster is read elsewhere;
  rule K's cluster-k test read it as tracking its 15N twin (sd 0.14-0.17). `label_twins.measure`
  now runs a 13C-shadow test on every 14N line whose P ion is committed (Orbitrap-class batches,
  `klass`): over >= 50 spectra holding both lines, median ratio <= 1/3, sd(log) <= 0.15, r(log) >=
  0.9, the +8.1 mDa line confirmed as P's 13C line by its ratio to P's 12C line (0.5-1.6x the
  natural share), and a tighter fit to that 13C line than to its own 15N twin (the cluster-k sd,
  else the raw sd of log(14N / 15N)). Such a line reads `line_verdict` `shadow`, which outranks
  every other verdict: refuted (5b, `label_veto`) and alien, never untied, and out of the cluster-k
  reference pool (the test is re-run without it). A veto alone leaves the merged tier, which is the
  vote's, so a new merged-ledger gate (`label_twins.shadow_gate`, MERGE.md §3 step 6c) makes every
  Assigned merged reading within the merge window of a shadow line Candidate, with no re-vote and a
  `tier_reason` that names the parent. `tables/label_twins.csv` gains `shadow_parent`, `shadow_mz`,
  `shadow_n`, `shadow_ratio`, `shadow_sd`, `shadow_r`, `shadow_c13`, `shadow_twin_sd` and `shadow`;
  the summary gains `lines_shadow`; `batch_summary.json["merge_gates"]["label_shadow"]` records
  `ran`, `lines`, `demoted` and `demoted_rows`. Replayed on the stored runs: on the benchmark
  batch 2 lines are shadows (the reading above, now Candidate, and the uncommitted 14N line of a
  C10H18O6 15N cluster, out of the reference pool: one other line goes consistent -> tracks), 1
  merged row changes; on six labelled-nitrate field batches (R ~175k) no line is a shadow and the
  table is unchanged; unlabelled and TOF batches are out of scope.

- **A series step no longer corroborates an organosulfur or fluorinated reading that its 15N
  alias could be standing in for (`fluorine.series_alias_holds`).** On a 15N-nitrate run C8S and
  H ^N O7 differ by 0.27 mDa (as C2F3 and H2 ^N O4 do by 0.21 mDa), so every organosulfur reading
  with C >= 8 has a same-ion reading with one more ^N -- the [M+^NO3]- cluster of its neutral
  minus C8S plus O4 -- and the swap keeps every CH2 / O / H2O step. A pass-6 gap-fill or pass-4
  series step off a pass-3 organosulfate Candidate made such a reading Assigned on the series
  credit alone (its 34S line under the floor), and the merge vote's private class counted the
  same step ("formula confirmed"), so one file's alias outvoted the truth's [M+^NO3]- reading in
  3-5 files. On a 15N-nitrate ledger a row with series credit (`anchor_peak_id` / `series_unit`)
  whose ion carries C8S -- its S count untested: no line at the 34S position within 2.5x the 34S
  line's prediction (`fluorine.S_LINE_HIGH_X`, the envelope predicate's own bound
  `satellites.EE_RATIO_HIGH`: the 34S verdict takes any line picked there as support, and a
  line 10-300x its prediction is another ion's), none refuted -- or C2F3, and whose alias can
  exist and is untested, or has its 14N twin seen, by the ladder's own test, now takes no series
  credit: the tier engine drops it and says why ("series step not counted for the S count: its
  15N alias (C8S -> H^NO7, 0.27 mDa) takes the same series steps and is untested -- ..."), reads
  another ion's line at the 34S position as no S envelope line (`fluorine.s_line_read`), and the
  evidence scale's `anchor` axis reads that mark (a `trim` frame carries it as `series_held`),
  so neither the level nor the vote class counts the step. The
  C8S alias joins the alias table (`fluorine.LABEL_ALIASES`; `alias_admissible` and the twin
  test take the alias); `ALIAS_SERIES_HOLDS` is the switch. Off a 15N-nitrate ledger nothing
  changes. Replayed offline on the stored per-file ledgers of a 15N-nitrate field campaign (the
  held rows' tier verdicts, then the merge vote as the batch casts it; the base replay gives
  1390 of the 1392 stored merged rows of a 128-600 batch): there 28 per-file rows
  lose their series credit (5 of them only once another ion's line at the 34S position no
  longer counts as the S count's) and 10 merged rows leave Assigned (649 -> 639), every one of
  them wrong-ion or unverifiable -- the seven C8S aliases of the truth's readings among them. The
  wrong-ion Assigned rows go 13 -> 5 (organosulfur 11 -> 3, C8S aliases 7 -> 0); three truth
  lines take back the truth's reading (at Candidate, as its own files read it) and no line
  Assigned before is lost. Either half alone falls short: the tier half leaves those three
  lines to the alias (as Candidate), the evidence half leaves four alias rows Assigned. The
  batch's zero-air run (3 per-file rows held), its 40-600 and 65-120 windows, the uronium and
  NO+ batches and seven 14N sentinel runs move no merged row. On the finish-line runs no
  truth-set row moves (H1 and H2 as before); the two builds of the 15N-nitrate run hold 5
  per-file rows each, and 3 merged rows outside the truth set (a gap-filled C12H6OS / C12H8OS
  [M-H]-, a gap-filled C15H6N2O4S [M-H]-, a series-step C14H10ClNO5S [M+NO3]-) go Assigned ->
  Candidate.

### Added

- **AI Agent tokens.** `$MASCOPE_SERVICE_NAME` (e.g. `ai-agent`, the service of a Mascope 1.13
  AI Agent token) is the `X-Service-Name` every request presents: the SDK client, the raw reads,
  the publish uploads and the curation client. Unset, it stays `mascope_sdk`.

- **`peaky --version`** prints the package version (`peaky 0.10.0b1`) and exits 0; it used to fail with "the
  following arguments are required: cmd".

- **The 401 hint names both causes.** `MASCOPE_SERVICE_NAME` is bound per token: a valid token minted for one
  service (e.g. `ai-agent`) is refused under another (e.g. `mascope_sdk`), and that 401 looks the same as an
  expired token. The hint, which blamed expiry only, now says to check the token and `MASCOPE_SERVICE_NAME`.

- **MS2 fragment assignment core (`peaky.ms2`): every MS2 peak is read as a sub-formula of every ion
  in the isolation window, and kept only when the neutral loss it implies splits into molecules
  (`assign_fragments`, `fragment_candidates`, `decompose_loss`, `mass_offset` / `apply_offset`;
  `chemistry.ion_mass` for an ion from its own formula).** Pure arithmetic, no Mascope I/O. A
  fragment of a singly-charged precursor is an element-wise sub-formula of the precursor ion; the
  difference L is a loss only when it splits into at most `k_max` (3) closed-shell molecules --
  library neutrals (43, `CLOSED_SHELL_LOSSES`) plus at most one unnamed remainder with integer
  DBE >= 0 that passes Senior's second rule and carries an H or halogen (so the iodide reagent's
  I3- -> I- reads as one unnamed I2) -- or, when the fragment's electron parity differs from the
  parent's (`allow_radical`, default on), into exactly one radical piece (`RADICAL_LOSSES` or an
  unnamed radical remainder) plus closed-shell ones. DBE(L) = DBE(parent) - DBE(fragment) + 1, so
  k >= 1 - DBE(L) is checked before any search (H8 needs four H2 and is refused at 3). Why a
  decomposition and not one neutral: MS2 fragments are often second-generation -- on the 2026-09-10
  exploratory 15N-ammonium file the labelled-ammonium adducts decluster and then dehydrate
  (C12H22^NO2+ -> C12H15+, loss H7^NO2 = H2O + H2O + H3^N, DBE -2). Why the H-or-halogen clause: on
  the same file 88.0215 = C3H6NS+ fits C7H6NS+ minus C4 at -0.5 ppm, and is the co-isolated
  C4H10NS2+ (13 % of the window signal) minus CH4S. The window is max(5 ppm, 0.3 mDa): that file's
  sub-80 MS1 ions sat at -0.12 mDa, its C2H3O+ fragment read -3.8 / -4.1 ppm (-0.16 / -0.18 mDa)
  after the precursor recalibration, and 5 ppm at m/z 43 is 0.21 mDa. Readings rank per (peak,
  parent) -- closed-shell loss before radical, then fewer pieces, fewer unnamed pieces, smaller
  |ppm| -- and never across parents: a peak two window ions can make keeps both readings
  (`n_parents` 2). Loss names are formula decompositions in library order ('H2O + H3^N'), never
  trivial names; a loss valid as one unnamed molecule is never split into named ones. The long table
  has fixed dtypes and every input peak (an unexplained one as a single row). Re-reading that file's
  seven precursors reproduces all 31 readings its exploratory script committed (same fragment and
  loss formula) and reads nothing from the precursor at the 54 peaks it left unread; two monoterpene
  standards measured on 2026-09-11 give C10H17+ -> C6H9+ (C4H8), C7H11+ (C3H6), C5H7+, C4H9+, C5H9+,
  C9H11+ (H2 + CH4), and C10H20^N+ -> C10H17+ (H3^N). The decomposition is a search by size over the
  library multisets that fit inside the loss, pruned by the same bound (tested to give exactly what
  an unpruned enumeration gives), so `k_max` goes to 6 (`K_MAX_LIMIT`): a hexose's [M+^NH4]+ losing
  ^NH3 and four waters (H11^NO4, DBE -4) needs five molecules and reads at `k_max=5`. Inputs are
  checked rather than coerced: ion and loss strings parse strictly ('H2O-H2' raises, where
  chemistry.parse_formula reads H4O), parents are ion formula strings, peaks are a DataFrame or a
  1-D array (an (mz, intensity) array raises instead of being flattened into extra peaks), and an
  oversize parent grid is refused before any peak. Known limits: singly charged ions only; one
  constant-ppm offset; a fragment below ion DBE -0.5 (an ammonium or hydronium cluster of a
  saturated molecule) is never read, though a parent is never gated. `docs/MS2.md`,
  `tests/test_ms2_subformula.py`.
- **MS2 from Mascope, energy-resolved: `peaky ms2 list` (one inventory row per sample) and
  `peaky ms2 extract` (per sample `ms2_spectra.parquet`/`.csv`, `ms2_parents.csv`,
  `ms2_window.csv`, `ms2_manifest.json`), built by `peaky.ms2.sources` on new io_mascope fetchers
  (`fetch_ms2_summary`, `fetch_ms2_spectra`, `fetch_ms2_ms1`, `fetch_sample_record`).** Mascope 1.8
  averages each (parent, activation) group into its own centroid spectrum; the spectra table pairs
  each with its NCE (from the activation string, 'hcd40.00' = NCE 40) and its volts (from the
  summary's group) and never converts one into the other -- NCE 1 is 4.05 V at m/z 136 and 4.28 V
  at m/z 315 on the 2026-09-10 exploratory 15N-ammonium file, which reads as 29 spectra over 7
  parents; a 2026-09-11 monoterpene standard reads as 12 over 3. One spectrum is a peak list
  `assign_fragments` takes as it is: that file's C11H18^NO2+ at its highest NCE reads C11H15O2+
  (loss H3^N) and C11H13O+ (H2O + H3^N). The server's own defects are worked around and said: an
  MS1-only sample answers a full scaffold, so "no MS2" is the summary's `ms2_scan_count` 0, never
  the response's shape; `get_summary` answers HTTP 400 "Multiple isolation widths found for MS2
  scans" on some files while the centroids still serve every spectrum, so the second 2026-09-11
  standard is built from the centroid keys (six activations of its one parent) with scan counts,
  times, volts and isolation width left NaN and the reason recorded (`MS2SummaryRefused`, never
  retried, the URL dropped); a server older than 1.8 ignores `by_activation`, and its spectra are
  labelled energy-averaged, its summary's per-parent volt read as what it is -- the mean over every
  scan of the parent (5.16 V for a parent measured at 4.05-7.41 V), reported as `hcd_v` with a note,
  never as the volts spanned; a sample row whose `length` runs past `t1` (210.5 s on that standard)
  may hide MS2 scans an old ingest stopped short of, and is reported with the remedy (reprocess the
  sample on the server), never as "no MS2". The parent stays the server's key -- the method's
  isolation centre, 137.13 there, 2.3 mDa below the C10H17+ precursor -- and the precursor is
  located once per parent (the nearest peak to the key among those holding >= 10 % of the strongest
  within max(10 ppm, 5 mDa)) and followed across the energies within max(5 ppm, 0.5 mDa): nearest
  alone picks a < 1 % satellite there, strongest alone picks a co-isolate that outgrows the
  precursor at NCE 5 in the exploratory file's 137.057 window. The window inventory lists every MS1
  centroid within +-(width/2 + 5 mDa) of each parent with its share (`--iso-width` supplies a
  width the server refused). `ms2 list` sends one summary request per sample, sequentially (plus
  the record with `--sample-id` and the centroids of a refused summary), and refuses more than
  `--max-samples` (100). `ms2 extract` asks the server for S/N >= 3 (`--noise-threshold`,
  `DEFAULT_NOISE_THRESHOLD`), not the SDK's 10: on that monoterpene standard's [M+H]+ window the
  spectra hold 25-30 peaks at S/N 3 against 19-21 at 10, and ions the raw-file breakdown tracked
  at 300+ counts per scan (C4H9+ at NCE 5, C6H7+ at NCE 20) are only in the S/N 3 ones. An
  MS1-only sample with no summary to count on answers `ms2 extract`'s centroid call HTTP 400 "No
  scans found": that reads `no MS2` (`MS2 may be hidden` when the file runs past `t1`), and the
  same 400 after a refused summary or a summary that counts MS2 scans is still an error. A TOF
  sample is skipped on its instrument type. An error is retried by its
  HTTP status, never by its text (whose URL quotes the sample id): a sample's own failure -- an HTTP
  400 / 404 / 500, the API's own 403 for an unknown or stale id, the MS2 endpoints' 504 compute
  timeout -- gets no retry of peaky's own (the SDK's transport has already re-sent a 504 up to four
  times, so a compute timeout costs the server about four 120-s computations) and an `error:
  <type>` row without the server's address (the URL, and the host urllib3 names bare in a DNS
  failure or connect timeout), with a console hint chosen by the status, never by the message's
  digits, while the others go on; a 401, a proxy's WAF 403, a gateway error or a server that cannot
  be reached (the SDK's connection errors, after its own retries) stops the loop rather than extend
  it; either way the command writes what it read and exits 1. A failed MS1 call fails only the
  window: the sample's MS2 tables are kept and written, and `--no-window` skips that request. A
  summary that counts MS2 scans but groups none of them by parent (the server could not read their
  scan events) reads `MS2 unreadable`, never `ok`. Needs `mascope-sdk>=2026.9.15` (raised from
  2026.8.12: the first release with `by_activation` and the summary's groups). `docs/MS2.md` §10,
  `tests/test_ms2_sources.py`.
- **MS2 across collision energies, offline: `peaky ms2 analyze --run-dir DIR --ion MZ=FORMULA` reads
  one `ms2 extract` folder into fragment readings per energy, precursor breakdown curves and E50s,
  fragment onsets and attributions (`ms2_readings.csv`, `ms2_breakdown.csv`, `ms2_e50.csv`,
  `ms2_fragments.csv`, `ms2_branching.csv`, `breakdown_<parent>.png`, `ms2_analyze_manifest.json`;
  `peaky.ms2.readings`, `attribute`, `breakdown`, `analyze`).** No Mascope call and no credentials.
  Window ions are named, never guessed: a parent's ions are the named ions inside its isolation
  window, its target the one at the precursor `ms2 extract` located (within 10 ppm; the located
  precursors of our own files sit within 1.8 ppm of their formulas), and a window with no named
  target is skipped with a note; `--ion` and `--ions` add up, and a CSV row's m/z is checked as
  `--ion`'s is. Two named ions within the reading tolerance of each other (the CHO / N^N or CO3 /
  ^NO3 alias of a tied ledger row) are never both window ions: one peak reads as both, and keeping
  both left a phantom ion with I = 0 that took a share of every fragment (on the 2026-09-10 file
  C11H15O2+'s E50 read 29.6 instead of 21.1); the target, or the co-isolate named first, is kept and
  the other is listed in the manifest's `left_out`. One constant-ppm offset per window from the
  target's precursor at its lowest energy (never an energy-averaged spectrum's). One activation kind
  per breakdown (an NCE of CID is not an NCE of HCD): the kind with the most spectra, the others
  read and said. A loss of FOUR pieces is read only on a ladder (default; `--no-ladder-k4` = the
  strict 3, an explicit `--k-max` = ungated, said in the manifest -- as stricter than the default
  for K < 3): the window is read at `k_max` 4 and a four-piece reading is kept only when the same
  window ion's previous step -- this loss minus ONE named closed-shell library molecule, printed
  among its pieces or not -- is read at rank 1 among the <= 3-piece candidates at some energy
  (`ladder_support`); the rest is re-ranked within each window ion. The printed decomposition is one
  of several and need not hold the piece the ladder took (CH11NO5 prints H3N + CH4O + H2O2 + H2O2
  while the step one H2O back is read: by its printed pieces alone the reading was dropped whatever
  the data showed); nor is a printed unnamed remainder or radical a step (taken as one, a hexose
  [M+NH4]+ kept C6H8O3+ on a step one OH* back because its loss printed HO, while a loss printed
  with HO2 was refused the same step, and kept C5H5+ by an unnamed CH5NO3). The steps are compared as
  count vectors, so a loss holding both N and ^N finds
  its step whatever the interpreter's hash seed (as strings, ^N could be written before N and a
  third of runs dropped a supported step). That is the ammonium adduct of a polyol losing NH3 and
  then water step by step (a hexose [M+NH4]+ -> C6H7O3+, NH3 + 3 H2O, read when C6H9O4+ is), while a
  blanket `k_max` 4 would let more chance compositions read at every peak; on our own 2026-09-10 and
  2026-09-11 files no peak needs a fourth piece (gated, strict and ungated read the same tables).
  Survival F = I / (I + weighted fragments) is a ratio within one spectrum, valid whatever the
  precursor supply did between energies; F_lo gives every fragment the ion can make to it whole (the
  band), and S = I(E) / I(E_min) (column `s`) compares spectra recorded at different times, so it is
  said to need a steady precursor supply -- not a fixed injection time: Orbitrap intensities are per
  unit injection time. F, F_lo and every TIC fraction see only the products the spectrum holds; a
  product outside the observed m/z range (below the scan's low-mass limit, as the reagent ion an
  adduct releases) makes F read high and the TIC fall, which the docs, the S note and the branching
  note say. At an energy where an ion is unobserved (no precursor, no fragment it can make) F, F_lo
  and S are NaN alike -- S's 0 there read as a crossing through a hole F called a `gap` -- and its
  branching, gain and loss are NaN, not a loss of everything it held. E50 at the first downward
  crossing of 0.5, on NCE and on volts, with E_cm on N2 (`--gas-mass`, an assumption) and a flag
  (`interpolated`, `below_range`, `above_range`, `single_energy`, `gap` -- never a line across
  energies where the ion is unobserved -- or `no_data`; non-monotonic curves flagged). A fragment is
  one peak across the energies: its peaks are linked by calibrated m/z within the reading tolerance,
  or by a shared rank-1 formula, and named by every formula read there -- in 15N data a sub-ppm
  jitter can change a peak's rank-1 formula between energies (N + ^N against C + O + H, 0.44 mDa, at
  the edge of 5 ppm near m/z 85), and keyed per spectrum one fragment became two rows, one with a
  late onset, and a synthetic organonitrate's E50 read 17.6 instead of 16.7 -- but two peaks of one
  spectrum more than the tolerance apart are never one fragment (a cannot-link: a 5-count centroid
  midway between two resolved fragments at m/z 57 once chained them into one, split with the
  co-isolate, both E50s moved by 1-2 NCE; a peak that reaches two such fragments joins neither
  link); its candidates are the window ions that read it as a formula within the reading tolerance
  of where it sits -- its signal-weighted m/z, each peak weighted by its share of its spectrum's TIC
  -- so a sub-ppm jitter in a weak spectrum neither makes a candidate nor, asked of every spectrum,
  vetoes one (a synthetic stray centroid of 5 counts that only the target could read gave the target
  a co-isolate's fragment: its F fell to 0.53, flagged, and the co-isolate lost its E50 of 16.67);
  an ion left out is said -- and so is one that can read it only as a carbon-poor polyoxy H/N/O
  composition (<= 1 C, >= 4 O) when another reads it as an organic ion: in 15N data C2F3 = H2^NO4
  within 0.21 mDa, so a fluorinated co-isolate's CF3COO- reads as H2^NO6-, a sub-formula of every
  [M+^NO3]- cluster, and was shared with an intact one -- but only for an organic reader the sample
  holds (an absent one named by a shared ion list took a cluster's fragment with weight 1 and moved
  its E50 from 16.67 to 21.8 while the window note said it weighs 0). A fragment every peak of which
  sits within 5 line widths of a peak >= 50x brighter in the same spectrum (the width from that
  line's reported resolution; the MS1 side-lobe guard's ratio and band) is a side lobe: set aside,
  its peaks unexplained, said -- read by composition, a synthetic intact organonitrate took one as
  its fragment, its F 0.991 and its branching flagged; on our own files no fragment is one. A
  fragment one window ion can make (or one the sample holds) is that ion's; several: the intact test
  (a candidate still >= 98 % of its TIC fraction at the LOWEST energy -- not the step before the
  onset -- where the fragment appears did not make it; its onset is the first energy at which every
  candidate reads the fragment when what some read before it is a stray, <= 5 % of the fragment's
  TIC fraction there -- a larger presence is the fragment's own onset: an in-source fragment that
  only its maker read at the lowest energy, by a sub-ppm jitter, was handed by 'intact test' to a
  falling co-isolate, its E50 11.67 instead of 14.17 and the maker's F flat at 1), guarded by mass
  balance at every energy -- in the 2026-09-10 file's 179.107 window C9H11+ appears where only the
  0.55 % co-isolate C11H16^NO+ lost signal, but grows to 17x all it ever held, so the onset call is
  withdrawn; what the called ion held counts its precursor AND the fragments only it can make, at
  the lowest energy (not its largest share: as the TIC falls a minor ion's share rises without it
  holding more), so a fragile adduct that is mostly its in-source products keeps the
  second-generation fragment they make (a bound of the precursor alone gave it to an intact
  co-isolate, with a false E50) -- else ambiguous, split by share weights chosen per candidate: its
  lowest-energy MS2 survivor; with none, its MS1 window share put on the survivors' scale (`ms2
  survivors + ms1 window`, said); 0 when it is in neither (an MS1 share of 0 is measured -- one
  centroid to one ion -- but only inside the span `ms2 extract` inventoried: beyond it, as with an
  `--iso-width` wider than the extract's, the share is unknown, said); an equal split only where a
  survivor is missing and no MS1 share is known (over the candidates not absent). So an ion list
  naming an ion this sample lacks moves no other ion's weight and decides nothing: it is set aside
  before the intact test and the guard, said (kept in, it was never excluded, the guard -- which
  reads a single call -- was skipped, and a 1 % co-isolate took all of a fragment that grew to 21x
  what it held), and the test's onset does not wait for it to read the fragment (an absent CHO ion
  reading a synthetic organonitrate's fragment only where it sat at C5H9O+, not at its C4H8N^N+
  onset, moved the onset one energy later and turned an intact-test call into an ambiguous split,
  or a split into a call); one candidate without a survivor once switched every candidate to MS1
  shares, and
  on standard A's adduct window naming C11H23+ too (in no MS2 spectrum) moved the E50s from 8.61 /
  6.77 to 10.81 / 3.38. A fragment only absent ions can make goes to no ion (`absent only`,
  weight 0): an absent ion shows no curve rather than an F of 0. No least-squares deconvolution. Every quantity of the attribution is a TIC
  fraction and F a ratio within one spectrum, so a spectrum scaled as a whole (a supply drift, space
  charge) changes no call, weight, F or E50 -- only S. Branching per ion sums its fragments'
  weighted TIC-fraction gains over its own loss (NaN where the ion lost nothing or grew) and a sum >
  1.05 is flagged, never clipped -- as is any growth of its products where it lost nothing and the
  ratio is NaN (on the 2026-09-10 file C11H13O+ at NCE 11 and C7H6NS+ at NCE 61, larger excesses
  than a flagged 1.059) -- with, for each step named and labelled with its NCE, how much the
  unexplained share of the TIC moved and the TIC against the lowest energy's (ions not named, the
  precursor's own side lobes, and products outside the observed m/z range inflate every TIC
  fraction). The E50 note says 'volts unknown' only when no spectrum has volts, and otherwise for
  how many it has them (an E50 on volts needs only its two brackets). A window with no fragment at
  all reads F = 1, above range. In the figure one colour names one ion across both panels (panel B's
  fragments never wear a co-isolate's colour). Exit 0 when a window is analysed, or when
  energy-averaged spectra (Mascope < 1.8) could only be read -- a folder mixing such windows with
  windows skipped for want of a named target names which is which and gives the --ion hint, never
  claiming that no window has an energy axis; exit 1 when nothing was read, with the cause (no MS2
  parent, no named target, no precursor located); each window's status and reason are in the
  manifest. A spectrum returned without peaks is left out of its window's breakdown, said. Known
  answers on the two 2026-09-11 monoterpene standards: A's [M+H]+ E50 NCE 13.89 (6.33 V) against
  13.8 (6.32 V) from that day's raw-file breakdown; B's 15.82 against 16.3 (no volts: its summary
  was refused) -- the same definition on the API spectra reads 15.821, and the 0.5 NCE is the
  spectra's (2-4 % more fragment per precursor at NCE 10-15); and A's ammonium adduct 8.61 (F_lo
  6.14) where the raw-file 1.6 put the co-isolate and every shared fragment against it -- that
  definition, rebuilt from the same API spectra, reads 1.92. `docs/MS2.md` §11,
  `tests/test_ms2_breakdown.py`.
- **MS2 per scan: `peaky ms2 extract --file FILE_ID` rebuilds a raw file's MS2 from its per-scan
  metadata, `peaky ms2 extract --sample-id ID --per-scan` reads the scans behind the server's
  spectra, and `peaky ms2 files --instrument NAME --since ISO [--check]` lists an instrument's raw
  files (`peaky.ms2.scans`; `sources.extract_file`, `extract_sample(per_scan=True)`,
  `needs_check` / `check_file`; io_mascope `fetch_file_metadata`, `fetch_sample_files`,
  `fetch_ms2_timeseries`).** Why: on an Orbitrap Exploris file recorded with an inclusion-list
  (tMS2) method the server's raw reader garbles the scan filters (random analyzers and polarities,
  MS2 scans read as `Full ms` with no precursor), so the file lists as polarity `+-` /
  `needs_chemistry` and never becomes a sample; its `/metadata` still holds every scan's centroids
  and a correct instrument trailer. Each scan is read off the TRAILER, never the filter (a filter
  is used only where it agrees with it); the events map to experiments (one shared list of n rows
  over K experiments = events 1..n, n+1..2n, ..., the Full Scan K*n+1) and to precursors from a readable filter, else the inclusion list
  (`--inclusion-list`, one shared or one per experiment), else the scan-range rule HighMass =
  1.02 x (precursor + width/2) + 20 (to a few hundredths of a mDa),
  judged per experiment: nothing is derived in an experiment whose events all read one HighMass
  (a fixed range); a data-dependent event (readable filters naming a new precursor per cycle)
  maps scan by scan on a fixed range and is refused where its range follows each precursor. A
  list is checked against the method -- the Full Scan event (the refusal says
  how many MS2 events the method has and which list would fit), one NCE per experiment, the rule
  within 0.5 mDa where it holds (a misfit where it cannot be judged is noted) -- and a shared list
  whose row count only divides the method's is refused when its experiments carry one NCE in
  pairs and their known scans overlap in time (two experiments of one NCE run one after the
  other, in either order, are valid). Scans with no trailer row are placed by walking the scan
  cycle only where one walk of their length fits and their centroids lie in the event's scan
  range (an event never seen with a trailer: its experiment's fixed range, or the HighMass the
  checked rule predicts from its list row -- a check, never a range the scan keeps); across a
  block switch, or leading or trailing, only on a layout the method's list and the Full Scan
  event pin, with every block seen -- without a list never (two adjacent experiments at one NCE
  read as one NCE run, and the Full Scan event would split them 'evenly' into one experiment the
  method does not have) -- otherwise only straight runs inside one block (seeded fuzzes of random
  methods -- shared NCEs, an event skipped once, a short block hidden inside another (but not one
  whose length completes the cycle it interrupts, which no file can tell apart) -- place no scan
  on another event). Every other scan is counted and noted. Spectra average a group's scans the way
  the server does (1-ppm seed bins merged below half a FWHM; absence counts 0; S/N = mean per-scan
  S/N x n / sqrt(N)): on our own three files 892 of the server's 893 S/N-3 peaks, m/z and
  resolution identical, S/N 1.005 x, intensity 1.020 x on the median peak (the server reads
  heights off an averaged profile; reported, not corrected); a payload without per-centroid
  resolutions takes the nominal resolving power of the scans averaged (a Full Scan and its tMS2
  scans may differ), else says it has none. A parent whose energies recorded
  different scan ranges (an automatic first mass) has every spectrum cut to the range all of them
  recorded, said. A raw file's m/z axis is the instrument's own and can sit tens of ppm off (enough
  for the heavier parents' precursors to fall outside the search window and a side lobe to be
  taken for them): the offset is read off the file's own precursors against
  the method's typed ones, from keys typed finely enough only (a key's rounding within 2 ppm: a
  list typed with two decimals measures its typing -- +15.3 ppm on an on-axis file, after which
  `ms2 analyze` skipped every window -- and reads no offset, said), the precursor search and the
  MS1 window are centred on it, the manifest records it (`ms2_axis_offset`) and `ms2 analyze`
  matches its named ions through it (`--mass-offset-ppm` replaces it) -- the precursors and E50s
  are then those of the same file with its axis corrected. Where no offset is measured, the
  precursor search refuses a candidate that is a side lobe of a line >= 50x brighter just outside
  the window (5 line widths, the `chem.sidelobes` rule) at that energy and tries the next; a
  precursor refused at every energy is ambiguous, not located. Never on the server's spectra: a
  weak precursor on its key beside a brighter co-isolate is located there as before. A garbled
  file's polarity is unknown: `--polarity` is required there (`--file` reads no file record;
  `ms2 files --check` writes the listing's sign into its command when the listing has one). Outputs: the four tables, `ms2_scans.csv` (one row per scan),
  `ms2_scan_peaks.parquet` (every kept peak in every scan), the manifest's `source` and `per_scan`
  report (mapping, rule fit, inference counts, tolerances); `--save-metadata` keeps the payload and
  `--metadata-json` re-reads it offline (named in the manifest; a re-run removes a kept payload it
  neither keeps nor reads). With `--per-scan` the spectra stay the server's: each
  spectrum's time-series times name its scans (< 1 ms on every MS2 scan: 78/78, 67/67, 213/213 on
  our own files), its peaks are read in every scan at their m/z over the record's calibration
  factor (the server serves a calibrated axis, the scans' centroids are raw: unmatched, 5 ppm
  left 163 of 230 peaks reading 0 in every scan; a peak that still reads 0 is counted and noted),
  and scans in no group are counted -- the first
  scan, and a hidden tail's after `t1` (scans 154-233 of the 2026-09-11 standard B); a payload
  with no per-scan centroids skips the per-scan tables, the MS2 tables kept. `ms2 files` asks the
  listing page by page (times in UTC; an empty `--instrument` refused, the page cap an error,
  fewer files than the server counts said); `--check` without ids reads `/metadata` only for
  files whose polarity is not one sign or whose processing status is set and not `done` (a file
  with no status is not flagged; the files the server built no sample from first, then the
  longest), `--check ID ...` reads the files it names whatever the listing says -- at most
  `--max-check` (5) either way, each read the whole raw file's (about 0.1 MB per MS1 scan:
  hundreds of MB for an hour of MS1 scans; `--per-scan` reads it once per sample) -- prints the
  extract command (none for a file no list can make
  extractable), and records an unreadable payload as that file's failure; a file named with
  `--check` outside the listed range is marked so; a raw file's failure points to `ms2 files`
  for its id. Standard A re-written as a
  garbled tMS2 file (semi-synthetic) gives the time-series mapping's spectra exactly and C10H17+ F
  E50 NCE 13.82 against 13.88 from the server's S/N-3 spectra. `ms2 analyze` reads a `--file`
  folder unchanged, each window at its own parent's isolation width when they differ. A
  trailer row that names no MS order (e.g. a tSIM experiment's) is kept as read -- in no
  spectrum, not in the MS1 average -- and the cycle walk never crosses it (the headerless scans
  of a gap holding one stay unassigned, counted), where it was walked over as an MS2 or Full
  Scan scan; such a row shows an experiment outside the layout, so runs across a block switch
  and leading or trailing runs are then not walked (a block of it that lost its rows would read
  as the next MS2 events, its centroids in their spectra; `runs_beside_outside_scans`, said).
  Two experiments of one NCE that run in parallel take one shared list where the scan-range
  rule checks every row of both (where it follows the precursor and the list misses it, the
  refusal names the events off the rule -- the rows are wrong; on a fixed range the refusal
  says to give the list once per experiment); a list given to a file with no MS2 trailer row is not used (the file
  reads `MS2 without trailer`, not a refusal counting -1 events), and a Full Scan numbered
  before the MS2 events is refused saying so. An axis-offset reading that a precursor candidate
  on its key contradicts (a co-isolate outshining the precursor: a one-parent file read -29 ppm
  off one, and `ms2 analyze` then took the co-isolate for its target) is dropped, said. The
  MS1 scans are averaged only where they are read (the window; the axis offset when the MS2
  precursors read too few), never for a file with no MS2 parent, with memory linear in the
  centroids (a dense clusters x scans matrix grew ~N^1.7); a payload where
  only some scans carry resolutions takes the nominal resolving power for the others, said (a
  seed bin with no resolution is joined to no neighbour) -- counted per average, the MS2
  spectra's scans and the MS1 scans apart (`averaging.ms1_resolution_source`), a fill recorded
  only where a scan of that average lacked them. `--iso-width` / `--noise-threshold`
  must be finite, checked before any request; the manifest's code identity names
  `scans_version`. A contested axis-offset reading is kept (`ms2_axis_offset.contested`: key ->
  ppm) and said on its parent's rows (on an off-axis file whose key holds an unrelated ion, that
  ion is the one located); with two or more readings too few to out-vote a co-isolate, a reading
  counts only where every other reading parent's window bears it out (`unconfirmed`, said) --
  two parents' readings were averaged into an offset wrong for both. With the offset measured,
  a finely typed key looks within the track tolerance of its corrected key first (a weak
  precursor beside a neighbouring list row's brighter ion in the same window was given that
  ion); the key-offset note is read against the corrected key; two parents that locate one ion
  are said on both rows; the MS1 window's `is_parent` is the ion the MS2 spectra located (none
  when the MS1 scans hold nothing there, said on the parent's rows, as is a window past the MS1
  scans' m/z range), and `per_scan` records the MS1 scans' m/z range and the MS1 / MS2 time
  spans (MS1 scans that all precede the MS2 scans are noted). The mapping report counts each
  experiment's `rows_scanned`, the `events_never_scanned` and the parents' `missing_energies`;
  an acquisition that stops inside an experiment is noted and said on the parents it leaves
  without that NCE; the isolation-width note counts only events seen through placed scans, and
  only where the trailers read several widths. A file whose readable filters carry both signs,
  with MS2 trailer rows, is refused (`DualPolarityError`; no `--polarity` splits it), never
  extracted with both polarities' scans under one sign. The manifest names each inclusion list
  by its sha1 and bytes. `ms2 analyze` sums up, beyond `MS2_ANALYZE_UNNAMED_SHOWN` (5), the
  windows skipped for want of a named target in one line (their notes in the manifest) -- those
  whose named ion misses by an axis offset apart, naming the median `--mass-offset-ppm` they
  need (`offset_hint_ppm`), and a run that analysed nothing says to pass it; the skip note's
  hint is offered within `sources.AXIS_SEARCH_PPM` only. `ms2 files --check` says once that no
  list pins the layout.
  `docs/MS2.md` §11.7, §12, `tests/test_ms2_scans.py`, `tests/test_ms2_scan_source.py`.
- **`peaky ms2 analyze` reads the per-scan tables: replicate statistics, an interval for every E50
  (`--bootstrap N`, default 1000, 0 = none, else at least 100), and Orbitrap harmonic ghosts never
  read (`peaky.ms2.replicates`; `breakdown.e50_many`; `readings.harmonic_ghosts`).** Why: the MS2
  spectra are averages of a few scans each, and an E50 read off them had no uncertainty; and a
  strong line's transient carries weak harmonics at 2f / 3f -- peaks at m/z / 4 and m/z / 9 that no
  ion made (on our own 2026-09-10 file the 179.107 precursor's 2f ghost at m/z 44.7766, 0.08-0.10 %
  of the line at NCE 1-15 in the server's S/N-3 spectra). With `ms2_scan_peaks.parquet`
  (`ms2 extract --file` or `--per-scan`) the breakdown, decided once on the averaged spectra, is
  re-read scan by scan with the same roles and share weights: `ms2_breakdown.csv` gains `n_scans`,
  the precursor's CV (`intensity_cv`) and the scan-to-scan sd / sem of F, F_lo and S;
  `ms2_replicates.csv` (new, only with the per-scan tables) every precursor's and fragment's
  presence, mean, sd and CV per spectrum (an item one of whose peaks is held, a split peak's too, is
  unmatched: `n_present` 0, presence / sd / CV NaN); `ms2_fragments.csv` the presence and CV at a fragment's
  largest fraction. Each peak's per-scan readings are put on its averaged height's scale (a factor
  of 1 on an `--file` folder; the server's heights on a `--per-scan` one), so F from the per-scan
  means is the analysis's F exactly -- a ratio of means, not the mean of the per-scan F. A peak
  whose factor lies outside 0.5-2 (`SCALE_BAND`; 0.85-1.14 on our own three files: one stray
  centroid in one of n scans reads at about n, rows off another m/z axis at several) is held at its
  averaged height, as one no scan reads, and named in a note; a curve only held peaks enter has no
  spread (NaN, not a measured 0). The bootstrap draws each energy's scans with replacement (a scan's
  precursor and fragments together; each resample's means from its scans' counts, so its memory is
  resamples x (scans + peaks)), reads the same E50 rule off every resample (`e50_many`, tested equal
  to `e50`) and reports the 16th / 84th percentiles of the resampled E50s on NCE, volts and E_cm
  (`e50_*_lo` / `_hi`) and the share that cross (`boot_cross`). Every resample with an answer is
  ranked as what it is known to be -- below the lowest energy, above the highest, or (crossing
  across an unobserved energy) somewhere between the two energies about the hole; one whose draws at
  the averaged curve's first (last) energy hold nothing of the ion does not observe it there, and
  its reading at the first (last) energy it does observe puts its E50 only at or below (above) that
  one: a hole at that end, `gap`, never an E50 beyond the energies; one its holes leave a single
  observed energy is ranked by the side of 0.5 it reads there (below / above every energy only at
  the averaged curve's own first / last energy, else such a hole), and one left none (S with no
  precursor drawn at its reference) is a hole about every energy -- no resample drops out of the
  ranking for its holes (tested on two-energy windows) -- and a bound that
  falls among those is NaN, its side in `e50_lo_censor` / `e50_hi_censor` (`below`, `above`, `gap`)
  and the note, whose shares add up to 100 %. The energies of fewer than two scans, or whose every
  precursor / fragment peak is held, add no spread (`n_one_scan`, with the per-scan tables whatever
  `--bootstrap`); where one of the two the averaged crossing lies between is such (or the curve has
  no spread there: for S, whose resampled means count empty scans as 0, its precursor's CV decides)
  -- or, for S, the lowest energy every resample's S is read against (one scan
  there: the S band holds the true E50 in 21.6 % of synthetic datasets, 59.0 % with five) -- the
  band holds none of its scatter -- too narrow, or of zero width with both (bounds equal to 1e-9 of
  their size: `replicates.zero_width`, held readings' bounds differ in their last bits):
  `one_scan_bracket` (0 with no band; the window note naming such energies stays), a note, and
  `ms2 analyze` prints it with the band. Fewer than 100 resamples (`BOOTSTRAP_MIN`) are
  refused: their percentiles rest on one or two of them. The band is a percentile bootstrap of a few
  scans: on synthetic windows it holds the true E50 in 51 % of them at 2 scans per energy, 59 % at 5
  and 66 % at 20 (not a 68 % band). Deterministic: each window has its own seed (`BOOTSTRAP_SEED`
  and the parent key), the same whatever else the folder holds (tested on windows that do not sort
  first) and under every hash seed. Known
  answer: standard A's [M+H]+ C10H17+ F E50 NCE 13.89 (unchanged) has the band 13.84-13.94 NCE
  (6.319-6.336 V) from its 5-9 scans per energy; two of its scans, averaged over the pairs, hold
  every fragment of the median S/N-3 spectrum (the worst pair 50 % in one spectrum), and F from two
  is within 0.0023 of F from all on the median spectrum; the worst pair moves a target's F by 0.009,
  a co-isolate's by up to 0.019. A harmonic ghost -- of any line of the spectrum, not only the
  precursor: within 40 ppm of m/z / 4 (2f, at most 0.5 % of the line) or m/z / 9 (3f, at most 8 %)
  -- is read as no formula (`ms2_readings.csv` `harmonic` names the line), is in no fragment and no
  survival sum, and is out of the TIC and `n_peaks` (counted in `n_harmonic` / `harmonic_intensity`,
  the window notes and the manifest); `--keep-harmonics` reads it as before. A place the window
  reads as an ion at some energy (`readings.harmonic_ions`: in no line's band there -- its line
  gone, a ppm of jitter out of the band -- or above the cap of every line whose band holds it, at an
  S/N of 10 or more, `HARMONIC_CLEAR_SN`: a ghost read near the floor reads high and clears nothing;
  a place matched within the reading tolerance, max(5 ppm, 0.3 mDa); both pinned by tests)
  is an ion's at every energy: a product in a harmonic band that is weak at its first energies is
  read at all of them, never half erased, and the line's true ghost beside it is the ghost (tested
  on a synthetic urea adduct whose protonated urea sits 14 ppm below m/z / 9, with the adduct beside
  it at every energy and gone from the third on). On our own three files the rule flags those four
  ghosts and nothing else; no ghost it flags was a reading before, so F and every E50 stay (the
  179.107 window's branching sum at NCE 15 moves from 1.0506 to 1.0488 with the ghost out of the
  TIC). Without per-scan tables, and where no peak is a ghost, every existing column and value is
  unchanged (tested on every committed fixture); the new columns read 0 / NaN / '' and the run says
  so. `ms2_readings.csv` gains `harmonic` after `ladder_support`. `docs/MS2.md` §11.11, §11.12,
  `tests/test_ms2_replicates.py`, fixture `ms2_nh4_exploratory_179_sn3.json`.
- **`peaky ms2 analyze` reads each product against the ion's adduct: product channels
  (`ms2_channels.csv`) and a heuristic binding class per ion -- adduct, cluster, covalent, mixed,
  unknown (`ms2_classes.csv`) -- (`peaky.ms2.channels`; `chemistry.ADDUCT_GROUPS`).** Why: a CIMS
  ion's MS2 says what holds it together -- a reagent adduct loses the reagent (its neutral by proton
  transfer, or the reagent ion with M whole), a loosely bound cluster of two neutrals sheds a whole
  neutral and keeps the reagent on the other, a covalent ion keeps its reagent (or has none) and
  fragments its skeleton -- and `ms2 analyze` read every product but never against the reagent. The
  adduct comes from the `--ions` CSV's new `adduct` column (an ion that cannot be its label is
  refused, its row named), else `--adduct LABEL`, else `--reagent PROFILE`: of the profile's forms
  the ion can be (its diagnostic adduct first -- each component's for a `+`-composed profile --,
  every form that adds a reagent group before `[M+H]+` / `[M-H]-` / a charge transfer), one that
  adds a group, then one whose M is closed-shell, then one whose M holds none of the reagent's own
  element (A-.I2 is `[M-H+I2]-`), then one whose M holds the fewer 15N-labelled atoms (the label is
  the reagent's: a 14N organonitrate . ^NO3- reads `[M+^NO3]-` under `NO3+NO3_15N` and
  `NO3_15N+NO3` alike); an ion read as a group-less form by elimination, or fitting two
  group forms equally, is said; a label or profile of the other charge than the named ions is
  refused; an ion with none is analysed, its products one `product` channel, its class `unknown`.
  `chemistry.ADDUCT_GROUPS` gives every label's group as signed element counts, tested against every
  built-in mass shift (`chemistry.BUILTIN_ADDUCTS`, the table before a solvent cluster's rungs are
  registered at run time; all but sodium and potassium, no element of the formula layer); an
  in-source form is read as its reagent's adduct of M less the loss (`[M+^NH4-H2O]+` loses ^NH3).
  Each product the ion is given (times its attribution weight) is `reagent ion` (the group's atoms,
  or the group with none of M's carbon -- which also keeps the C2F3 = H2^NO4 alias of CF3COO- off a
  nitrate cluster's skeleton --, or with whole reagent neutrals and none of M's carbon besides
  theirs: the urea dimer ion, HCOO-.HCOOH), `reagent loss` ([M+H]+ / [M-H]-, whatever the neutral:
  the radicals HO2 and HCO3 of superoxide and carbonate too; and M itself for a form whose group is
  a neutral molecule of its own, O2-.M -> M- + O2), `monomer shedding` (the group kept, both halves
  plausible closed-shell neutrals of >= 6 C and, when M holds O, an O each: named; read before the
  small losses), `reagent loss + small losses` (fewer than 6 C lost in all), `reagent loss + split`
  ([Y+H]+ / [Y-H]- of two such halves: a cluster's or a covalent dimer's, composition cannot tell;
  also a monomer . reagent ion that is as well a protonated / deprotonated half -- where a half of M
  holds the reagent neutral's atoms (a 14N amide or organonitrate, an organobromide) and the shed
  half could have given that neutral up: both readings named, said, no cluster decided on it, and a
  14N cluster of two such halves reads `unknown` whatever it sheds), `skeletal` (the group kept,
  and atoms M alone cannot supply: a product M's own atoms make holds a group of M's elements by
  count only, and is `unexplained`), `another ion's product` (unexplained for this ion, read in a
  channel of its own by another named ion given a share of it: left out of the class's reading --
  its window, its unexplained share, its population, the energy test (F read on the ion's own
  products, the class row's E50 that one's, no band) and a never-seen ion's products of its own
  --, said) or `unexplained`; an ion form with no
  reagent group ([M+H]+, [M-H]-) reads every product `skeletal`. Shares per ion and energy add to 1
  and the intensities to the breakdown's `frag_weighted`; with the per-scan tables each share's
  scan-to-scan sd (NaN where none of the ion's products there is read in a scan). The class is read
  off the lowest energies -- up to the first where its own products hold 0.1 of ion + own products, never
  past the last energy the precursor is seen at (a product goes on to fragment, and its channel with
  it: a cluster's monomer . reagent ion reads as reagent loss + split at higher energies) -- and the
  earlier of F's and S's E50, compared on NCE (the one axis both lie on), each a bracket where not
  interpolated (at or below the lowest energy, or a one-energy F's; across an unobserved energy),
  its E_cm read off the NCE axis where the volts are unknown (on the line through the spectra with
  volts at the ends of the ladder; with volts at one energy only, a bound off it, worded as one and
  said, for an ion with no adduct too): monomer shedding the majority and its products >= 0.4 of
  ion + own products at some energy
  the ion is seen at: `cluster` (else `mixed`); the reagent channels the
  majority: `adduct`, unless the ion holds half its signal past 1.1 eV (`covalent`: a protonated
  amide, the ammonium adduct's formula twin, loses NH3 too) -- read off the curves (a crossing, the
  highest energy a curve that never falls to half is seen at, a one-energy F of half or more, the
  last energy at half or more before a hole), never off a missing crossing; skeletal the majority:
  `covalent` only where the ion is known to hold half its signal to 0.75 eV (`unknown` where it
  falls to half below it -- an adduct whose products are another ion's? -- or is not known to reach
  it: a bound from above, a crossing across an unobserved energy, no volts); split halves the
  majority: `unknown`; no channel the majority: `mixed`; an ion that barely fragments: `covalent`
  when it survives past 1.1 eV, `adduct` when S falls below it with no non-reagent majority of
  products while the reagent ion lies below the scan range (the scans' recorded first mass, else m/z
  40, or a lower peak: an ammonium adduct's NH4+ -- not a uronium, nitrate or bromide ion, which a
  scan range holds), else `unknown`; mostly unexplained products, an ion absent from the sample or
  never seen as a precursor and given only slivers of another ion's fragments (an equal split,
  nothing known of its share -- at most half a fragment --, counts for none), or whose products
  mostly its own hold at most half of what it is given in its
  class window: `unknown`. Each class row carries its shares, the
  energy it read and that curve's band, an `evidence` sentence and its caveats -- and says when an
  MS1 centroid no named ion matches holds more of the isolation window than the ion (its m/z through
  the folder's axis offset), when the ion is not seen in the MS1 window, and when the window has no
  MS1 rows. Known answers, own data: standard A's C10H17+ covalent, C10H20^N+ an adduct (89.6 % ^NH3
  loss and 10.4 % ^NH3 + C4H8 at NCE 1, half gone by E_cm 0.855 eV), C10H19O+ covalent; all eight
  ^NH4 adducts of the 2026-09-10 file adducts (the latest half gone by 0.80 eV, C9H14^N+ read at one
  energy by 0.69 eV; the closest call C12H22^NO2+, 58 % reagent loss against 42 % of its in-source
  [M+^NH4-H2O]+), its [M+H]+ ions covalent. With no adduct given nothing of this runs: neither table
  is written (a stale one is removed) and every other table is unchanged (tested on the committed
  fixtures). The manifest records the constants, each ion's adduct and source, and the class counts;
  the console prints each window's classes. `analyze` 0.3.0. `docs/MS2.md` §11.13,
  `tests/test_ms2_channels.py`.
- **`peaky ms2 analyze` arbitrates between rival formulas of one precursor: which of two or more
  formulas MS1 cannot tell apart its MS2 products support (`ms2_arbitration.csv`,
  `peaky.ms2.arbitrate`; `--rival MZ=F1,F2`, the `--ions` CSV's `group` column, `--rival-ppm`,
  `--pick-supported`).** Why: MS1 often leaves several formulas within its tolerance for one ion --
  a cyclic-siloxane ion and an O-rich organic of one nominal mass a few ppm apart, an organosulfate
  and a nitrooxy organic, a 15N label and a 13C / CO3 reading, a fluorinated and a nitrate-cluster
  reading -- and `ms2 analyze` read one formula per named ion: which one the products support was
  decided by hand. Rivals come from `--rival MZ=F1,F2[,...]` (the m/z checked against the rivals'
  span as `--ion` checks one formula; a formula `--ion` / `--ions` already names is that ion, its
  CSV adduct cell kept, said) or the CSV (rows sharing a `group` cell, or with none an `mz` cell; a
  missing value -- R's NA, 'nan' -- is no cell, an `mz` cell that is no finite number no m/z); a
  group of one formula, a formula in two groups, two groups of one name (said: the rivals of one ion
  go in one group), both polarities and rivals farther apart than the reading tolerance are refused,
  said (the Python API too) -- unless `--rival-ppm` (at most 50 ppm, offered only up to that) states
  a wider window. The window whose located precursor has a group's rival as its nearest named ion is
  read once per rival -- the rival as its target (`analyze_window(..., target=)`), the other named
  ions fixed, recalibrated on that rival's own precursor, the same readings, ladder gate, harmonic
  rule and attribution --, every rival again, a whole read, on every other rival's calibration (its
  products moved where the other's recalibration puts them), each rival scored on the calibration it
  is credited with the most on (`read_on`: where the precursor sits between the rivals, an MS1
  matter, decides nothing -- read on its own calibration alone, a composition tie was supported for
  the rival the precursor sat on; tested), and the same on eight DECOYS (every product peak moved by
  +-7, 11, 15, 19 mDa -- scaled up for a product where that is under twice its reading tolerance,
  above m/z 700 at 5 ppm --, the precursors, harmonic ghosts and non-products kept: the ladder
  gate's decoy). The PRODUCTS are the peaks no read takes for a precursor or a ghost, less those no
  rival can have made: above the precursor less an H atom (an unnamed ion co-isolated in the window)
  or given wholly to named co-isolates by every rival's read (a rival that reads one only through an
  oxygen chain counts as none). A rival is credited with a product's intensity times its attribution
  weight where it reads it with a credible loss: an unnamed remainder that is a carbon-poor polyoxy
  composition no merge of real neutrals makes up (an oxygen chain, no molecule, through which an
  O-rich rival reads a co-isolated ion's organic products) is not credited, said
  (`uncredited_share`) -- the merge the decomposer prints as one piece undone first: the neutral of
  the ion's own polarity's reagent (^NH3, urea; HNO3) with up to three of H2O, CO2, H2O2, CO --
  every merge a carbon-poor remainder can print -- and one O2 (a nitrate cluster's [M-H-CO2]- as a
  loss of CH^NO5, an O-rich acid's CO2 + 2 H2O as CH4O4: at two, the true acid lost those products
  to its siloxane alias, which was supported) is credited. Per rival: the explained share of the
  products' intensity, its decoys' mean and largest (`chance`), its lead over the best other rival
  and the decoys' mean lead, its products, its DIAGNOSTIC products (its own, read credibly by no
  other rival on any rival's calibration -- so where the precursor sits between two rivals, an MS1
  matter, decides no product: count, share, the strongest named with their losses), the readings'
  quality (named closed-shell share, mean |ppm|), the precursor's error under it (MS2 on the
  folder's axis, and at the MS1 window centroid at the precursor: reported, never weighed), and, per
  element it holds that another rival lacks, its SIGNATURE: the share of what it reads with the
  element shown (in the product, or leaving whole in named library neutrals, or in a remainder the
  credit's merge undoes -- a nitrate cluster's H^NO3 + CO2 + H2O as one CH3^NO6 shows its ^N --; for
  a reagent's N or ^N also as one library neutral inside an unnamed remainder next to a skeletal
  piece: an ammonium adduct's ^NH3 lost with a skeletal alkene, printed as one piece; for O also all
  of it in one valid skeletal piece of two C or more, as an O4 adduct's high-energy hydrocarbon ions
  print it -- a skeleton's C-O neutrals, its N only in one reagent neutral of the ion's polarity, at
  most one O beyond its C (a whole N2O5 group or an oxygen chain shows none); a thiazole's S as CS,
  which the library lacks, next to one library neutral; a carbon-poor product -- a cluster's reagent
  ion, its skeleton shed whole -- that does not show it is not judged; judged on under 0.05 of the
  products, it is none). Verdicts: `contradicted` -- an element another rival lacks shown in at most
  0.3 of what it reads, where it reads at least 0.05 of the products (a siloxane formula reading
  organic products only as Si-free fragments of Si-bearing remainders); `supported` -- the leader
  beats every other rival: its lead less the decoys' mean lead (none when that is negative: the
  decoys raise the bar, never lower it) >= 0.10, on >= 2 products of its own (>= 0.01 each) the
  other cannot read, and its explained share >= 0.35 beyond its own chance (set with the
  non-products out of the products, which dilute no share); `outscored`; `undecided`, said why (the
  same products -- the Si2 / CO3H-4 alias, 0.41 mDa --, a lead the decoys reach, too few products of
  its own, shared with a named co-isolate, no better than chance -- or, its decoys far below it, too
  little of the products --, no energy axis). The constants are set on decoy windows read as real
  (each decoy against the other seven, where any support is false) and on known answers; read as
  real, none of the committed fixtures' 32 decoys is supported, 9 of the 72 of the synthetic windows
  the tests pin are (an alias-spacing shift; tested). Known answers, own data: the 2026-09-10 file's
  siloxane ^NH4 adduct C8H28^NO4Si4+ and C10H20^NO10+ (-2.6 ppm) read its one product, the ^NH3
  loss, alike (Si4 = C2O6H-8 twice): undecided; against C14H19O8+ (+4.5 ppm, reads nothing) the lead
  rests on one product: undecided; C7H6NS+ and C6H6NOSi+ read the same three products: undecided;
  standard A's C10H20^N+ against C9H19N2+ (-11.5 ppm): on C10H20^N+'s calibration the diamine reads
  its skeletal products too, both its N in an unnamed remainder (contradicted), and the rest the
  co-isolate C10H19O+ can make: undecided, said. The other tables read one rival per group -- the
  one named first, or with `--pick-supported` the supported one -- as the run with that rival alone
  named does (its target matched, never forced: a first rival beyond the target match leaves the
  window as that run does, said -- and where another rival matches its precursor, the note and the
  exit say what reads it, keyed on the verdict: `--pick-supported` where it supports that rival --
  unless the group's windows support different rivals, then said --, the axis offset only where it
  supports the first) and are that run (tested): recalibrated on the read rival's own precursor, so
  where its scores are read on another rival's calibration the tables may not show the products it
  is credited with -- said in the window's notes, its `note` and `--pick-supported`'s run note, with
  the share it is credited with on its own (`explained_own`; tested); with no rival nothing of this
  runs, `ms2_arbitration.csv` is not written (a stale one is removed) and every table is unchanged
  (tested on the committed fixtures). A CSV that repeats an `mz` cell now names rivals (the second
  row was left out as an alias before, or read as a second window ion). An `--ions` `mz` cell of R's
  NA, '#N/A', 'null' is no m/z, as 'nan' was (it stopped the run with a bare float error); one that
  is no number is refused, its row named; an `adduct` cell of R's NA is no adduct, as a blank one
  (it was refused as a label). A `--rival` group is named by its m/z as typed. The `note` column
  names an MS1 centroid no named ion matches (every rival named; S/N 3 or more, or none known)
  holding more of the isolation window than the precursor, or says MS1 does not see the precursor;
  with no MS1 window row, the lowest-energy MS2 spectrum's in-window peaks speak instead. The
  console prints each arbitrated window's verdicts and the rival the tables read (a group's window
  is never folded into the skipped summary); `read_on` names the rival whose calibration each
  rival's scores are read on; the manifest records the constants, the groups and the rival each
  table read, each ion's group, each window's verdict, and the counts. `analyze` 0.4.0.
  `docs/MS2.md` §11.14, `tests/test_ms2_arbitration.py`.
- **Orbitrap isotope lines are read by peak area, against the file's own minor-line response
  (`PassConfig.iso_response`, `--iso-response {auto,area,off}` on assign / batch / pool).** An
  Orbitrap scan keeps a line only where it clears that scan's detection floor, and the whole-file
  peak list sums the scans: a minor 13C / 18O line near the floor reads low -- by area about 0.3x
  its natural share where the line's expected S/N in the summed list is ~20 on 1-microscan files,
  0.9-1.0x once it clears every scan -- and by height lower still. Scored by height against the
  natural abundance, a true C10 product whose 13C line read 17 % low missed the pass-1 score
  floor, and a 13C carbon count read C3-C6 and the carbon clamps cleared the formula. On an
  Orbitrap-class run scored locally whose peaks carry areas (`auto`, the default), every line's
  ratio is now read by area, and once calibrate has run the file fits its own response
  (`assignment/iso_response.py`) on the 13C lines of its committed CHO / CHON rows: per bin of
  expected line S/N, the median and the 20th percentile of observed / expected, made
  non-decreasing and capped at 1.0. Where that response is material (lowest point under 0.9) the
  file re-runs once from pass 0 against it: the scorer matches a minor C / O line anywhere in
  [the 20th percentile at its expected S/N, its natural share] -- a reading inside costs nothing,
  one outside is charged from the nearer end, and an absent line is judged visible at the lower
  end; the 13C carbon clamps clear a formula only where the height reading and the
  response-corrected area reading contradict it in the same direction; the missing-13C clear and
  the 13C sweeper judge against the censored expectation; stage A's carbon bracket is the union
  of both readings. A decoy arm judged at a run's snapshot reads its lines as that run did (by
  height where the snapshot records no isotope-line scoring) and fits nothing; `stats
  ['iso_response']` records the mode, the response measured and the one applied, and why. End to
  end, against independently reported flow-reactor products (Assigned / Assigned + Candidate):
  10 -> 17 / 23 -> 35 of 60 on one file, 9 -> 17 / 21 -> 28 of 60 on a three-file pool, 4 -> 6 /
  6 -> 7 of 40; against an independent expert assignment of 934 ions on a nitrate batch's 1- and
  100-microscan files, 390 -> 421 / 463 -> 488 and 532 -> 546 / 759 -> 761, with Assigned ions
  off that list 12 -> 9 and 7 -> 7; on deuterium-labelled files Assigned N3+ formulas 14 -> 3.
  The release acceptance set holds at 107 of 117 true readings Assigned and 0 of 30 known-false
  ones (with the halogen re-read below; without it 106 and 1). Known limits: an over-claim on a
  DIM line is no longer cleared by its 13C line (where the response is 0.64, C9 at its natural
  share and C14 at 0.64 of its share read the same); on one Orbitrap, mid-S/N 13C lines read
  7-13 % above their natural share by area (a dim line's fitted width is 1.1-1.35x its M0's) and
  are charged as before; concurrent runs of one sample share the per-sample isotope-line state,
  as they share the mass trend.
- **A committed halogen-free reading whose 37Cl / 81Br twin sits unexplained is re-read by the
  halogen recovery.** In a 15N-nitrate run Cl and C2H-4 15N are 0.044 mDa apart, so every
  chlorinated [M-H]- ion is mass-identical to a [M+^NO3]- reading with two more carbons; only the
  13C line and the 37Cl line tell them apart. `cleanup.recover_isotope_gated` now also scores a
  committed, unlocked M0 whose ion carries no Cl / Br while an unexplained line sits at its exact
  37Cl or 81Br M+2 offset (within `HALOGEN_TWIN_PPM` 2 ppm; the nearer offset names the halogen)
  at the one-halogen ratio (`cleanup._halogen_twins`), and replaces the reading only with a CHO +
  halogen formula that passes every recovery gate. Not taken: a Cl twin of a Si-bearing ion (its
  30Si line sits 0.2 mDa from 37Cl), a line at an isotope offset of another committed M0, an
  incumbent with an attached label-copy / N / S / Si line. The recovered row's commentary names
  the reading it replaced; `stats['halogen_twin_swaps']`. On a 15N-nitrate acceptance batch it
  re-reads a C8-C10 chlorinated [M-H]- series (merged Assigned 498 -> 519); on the other
  reference batches it never fires. Known limit: it decides per file, and the merge's
  evidence-before-count vote can let one re-read file decide the batch's reading.
- **Precision gates keyed on the run's instrument class: Orbitrap side lobes, merged
  isotopologue rows, element evidence for widened heteroatoms, and the carbon skeleton of
  organonitrates (`--no-sidelobe-guard` and `--no-isotopologue-gate` turn the first two
  off).** Each gate keeps a reading off a line that is not the reading's own, or lets a real
  organonitrate through windows written for CHO skeletons. They read two new runtime fields
  of `PassConfig` (kept out of the config fingerprint): `instrument_class` (`orbitrap` /
  `tof` / `None` = unknown, every class-gated stage off) -- a batch resolves it once from
  its axis class, a TOF roster winning over a width model that reads Orbitrap-class, and
  hands it to every file and worker (the batch isotope checks, the merge-time removal and
  the TOF M+2 gates read the same class, no longer the width model's alone); a single-sample
  run takes the scoring snapshot's type, else a measured width model's class (a declared
  scalar R is a guess: `None`) -- and `trace_sample` (trace-first's synthetic sample, whose
  heights are batch means: no stage that compares lines of one spectrum runs there).
  - **Side lobes, per file before pass 0 (Orbitrap class only).** An Orbitrap peak list can
    hold weak entries 1-5 line widths beside a line at least 50x brighter that the raw
    profile does not have; their offset scales with the parent's width, not with mass (a
    negative lobe at -2.35 +/- 0.1 FWHM), and they are narrower than a line.
    `chem/sidelobes.py` finds them within ONE peak list, in units of the parent's own
    observed width (area / 1.0645 height) or the width model scaled by the file's median
    observed/model ratio; a candidate also needs an artifact signature (narrower than 0.7x a
    line, at the negative-lobe offset -2.6...-2.1 FWHM, or mirrored on the other side).
    `assignment/sidelobe_guard.py` marks those rows `artifact` and locks them. Exempt:
    isotope fine-structure lines (2H / 17O / 15N beside 13C, 13C15N <-> 18O) and a candidate
    at an isotopologue offset of any brighter line of the list (a neighbouring ion's 13C
    line is not a lobe), matched within the isotope tests' exact-offset window at its
    pre-calibration floor (1 ppm; the guard runs before the file is calibrated). A wider,
    width-scaled tolerance (0.3 FWHM, ~2 ppm at m/z 170-230) was measured on a positive-mode
    Orbitrap batch: the 8 peaks it spared over 1 ppm were lobes (a -2.7 mDa lobe population of
    a bright line whose real 13C line is a separate peak inside 1 ppm, a "13C" line at 3.4x its
    prediction, a "29Si" line of a Si-free ion, a lobe the batch's A/B judged a correct
    removal); a nitrate batch flagged the same peaks either way. Skipped on a TOF, an unknown class, the trace sample, without a
    width model or peak areas, and on a file whose widths cannot calibrate the model; a file
    with fewer than 10 bright peaks is tested on the geometric signatures only. Knobs
    `PassConfig.sidelobe_guard / sidelobe_ratio / sidelobe_band_fwhm / sidelobe_narrow`;
    per-file stats `sidelobe_guard`.
  - **Merged isotopologue rows (batch, Orbitrap class).** With a width model and peak areas
    in the time series, `iso_checks.satellite_rows` reads every merged row's line against
    the 13C / 18O / 15N / 34S / 37Cl / 81Br / Si lines of every merged ion below it (and of
    the reagent ions), spectrum by spectrum, within max(1 ppm, 4 sigma). A line whose area
    ratio to its expected share has a median of 0.4-1.4x over >= 3 spectra, with fewer than
    max(1, 10 %) of them above 2x, is the parent's isotopologue: the row leaves the merged
    ledger before the stamp, the stamp gives the line to the parent, and the pooled pair
    reads an isotope-check veto (check `SAT` in `tables/iso_checks.csv`, level 5b). A median
    of 1.4-4x, or an in-band one that fails the tail test, is a mixed line: a note only.
    Known-species decisions, curated readings (the pass-0 registry and the active reference
    lists), ion-only rows and isotope-labelled readings are exempt (a note). A stripped row
    whose parent the element-signature removal below takes out later is kept in the table,
    annotated `parent removed`. New table `tables/isotopologue_rows.csv`;
    `batch_summary.json['merge_gates']['isotopologue']`. The stripped line is a valid
    assignment of the parent's isotopologue, so it is recorded, not dropped: in every
    per-file ledger that committed the stripped reading as an M0 on the line, the row
    becomes the parent's `iso_child` under the gate's label where that file commits the
    parent (a reagent parent's: a reagent isotopologue), and is released to `unexplained`,
    with a note naming the parent and the line, where it does not or where the parent
    later left the merged ledger (`iso_checks.reconcile_per_file`). The rewritten ledgers
    are what `per_file/<sid>_ledger.csv`, the evidence levels and the file's role counts
    in `batch_summary.json` read, so per-file readers and a per-file publish agree with the
    merged ledger, and the rows on the line no longer feed the stripped pair's level. Each parent's merged row
    lists the lines it was given in the new column `isotopologue_lines` (one row per parent
    ion stays the merged ledger's contract; the batch publish is unchanged).
  - **Element evidence: a heteroatom from a widened search needs its own isotope line.** The
    per-peak grid proposes only C / H / N / O, so every S, Cl, Br, Si, P or I formula comes
    from a widened proposer, which proposes a neutral mass and never asks for the element's
    line. `satellites.element_evidence` looks for 81Br / 37Cl / 34S / 29Si / 30Si at the
    exact offset within max(1 ppm, 4 sigma), self-calibrated per file on the 13C / 18O lines
    of its committed CHON rows (a logistic detection curve and the file's own ratio
    percentiles; a file with fewer than 30 calibration lines contradicts nothing). On an
    Orbitrap, a peak that a per-file stage marked `artifact` (a side lobe, or cleanup's
    ringing) is no confirming line and sets no floor. It still leaves its position
    untestable, which is how REQ reads an artifact stamp in the series; the TOF M+2 test
    reads every peak. The new per-file stage
    `element_evidence` (after re-arbitration, before resolvability, degeneracy and tiers)
    CLEARS a non-curated, unlocked M0 whose Br / Cl / Si, S >= 2 or over-cap element is
    contradicted, and a monoisotopic P / I that a widened proposer other than pass 7 put in
    a profile that budgets it at 0 (every class); the cleared peak is locked as unexplained,
    so no later stage gives it a formula. A picked line inside the window under the share a
    sighting needs is reported `low (0.xx of prediction)`, not `absent`. On a TOF, Br / Cl
    are judged by the ion's own M+2 line (with a width model; none: no verdict), with no S /
    Si verdict; an unknown class and the trace sample keep the P / I rule only. Pass 7 on an
    Orbitrap reads the predicate instead of a scorer label, and on every class a two-channel
    `[M-H]-` / `[M+X]-` pair that differs by the reagent acid commits no off-budget P / I
    (nor, on an Orbitrap, an S / Cl / Br / Si winner the peak list does not confirm). The
    siloxane / pdms families take only the run channels siloxanes show (`run_adducts`),
    never an anion cluster such as `[M+NO3]-` or `[M+Br]-`, on which they fitted Si1
    "clusters" onto reagent-cluster lines. Once a file is calibrated, an Orbitrap-class run
    searches the twin test (was 15 ppm) and the residual iso-pair finder (was 8 ppm) within
    max(1 ppm, 4 sigma); before it (pass 0's known-species test) and in a file that never
    calibrates they keep 15 / 8 ppm, since a line can sit more than 1 ppm off there. At the
    merge, on a batch whose resolved class is Orbitrap, a batch REQ veto on an
    element-signature line removes the reading (curated and known-species readings stay):
    `batch_summary.json['merge_gates']['element_signature']`, and the series is re-stamped
    without it. Every per-file ledger that committed a reading that left the merged ledger
    releases the row, and its isotope lines, to `unexplained`, with a note naming the refuted
    line (`iso_checks.release_signature_removed`); a reading another merged row still holds
    (the one a known-species decision marks) reads `reading_left: false` and stays. Per-file
    readers and a per-file publish then agree with the merged ledger, and no pooled pair holds
    the removed reading. The re-stamp reads the rewritten per-file ledgers (after either merged
    gate rewrote one), so no spectrum names a released reading's ion on its isotope lines.
  - **Nitrate Orbitrap runs read the carbon skeleton of organonitrates.** An -ONO2 / -NO2
    group adds N, 2 O and one DBE, so dinitrates, trinitrates and nitroaromatics failed Van
    Krevelen windows written for CHO skeletons. With `ContextProfile.nox_skeleton` on, the
    context filter, the plausibility demotes (O-monster, heteroatom coincidence, carbon
    cluster), re-arbitration, the PDF scrutiny page and the evidence level's space also read
    up to three groups' skeletons (Ceff >= 3), and a formula passes when any reading fits;
    with `small_acid_band` on, C3-C4 polycarbonyl acids get wider windows.
    `contexts.run_profile` (through `assign.run_context_profile`, which the batch's own
    record calls too) switches both on only for the NO3 / NO3_15N reagents on an
    Orbitrap-class run in a context that opens organonitrates; never on a TOF, an unknown
    class or the trace sample. A skeleton-only `[M-H]-` reading yields to its same-ion
    `[M+NO3]-` twin. A row whose outcome the skeleton reading changed is Candidate, never
    Assigned: the reading presumes organonitrate chemistry that MS1 cannot confirm for one
    formula. On NOx-free deuterium-labelled flow-reactor files it had made Assigned N3
    formulas of deuterated products (C2 + D + O is N3 within 0.2 mDa) on peaks left
    unexplained without it. "Changed": a proposer that runs the context filter admitted it
    only on a skeleton reading, or the skeleton spared it the carbon-cluster demote or the
    oxygen-monster demote on a mass-degenerate row, or re-arbitration took it only on its
    skeleton, or it stands on such a row (a ladder fill's anchor, a completion row's
    sibling; pass-2 and residual series children are not followed). Rows from
    proposers that never read the windows (pass 6, completion, pass-7 certificates, a pass-3
    family a GKA series opened, which now commits as `contaminant:<family>:gka`) are judged
    by the demotes and their anchors alone. Curated readings keep their tier. `tier_reason` says how, per file and on the merged row;
    `stats['nox_skeleton_gate']` and `batch_summary.json['nox_skeleton_gate']` count it. On
    the NOx-chemistry nitrate batch below, 59 skeleton-reliant merged rows, all judged right,
    are Candidate instead of Assigned (same ions: recall and the expert comparison do not
    move; one merged row now reads its ion as the nitrate cluster its 1-microscan files hold,
    not as a deprotonated molecule); on the deuterium-labelled files, Assigned formulas with
    N >= 3 fall from 47 back to 31, the count before the skeleton readings. The switches
    are recorded in `batch_summary.json['context_flags']` and each file's stats
    (`context_flags`); a trace-first batch whose residual files ran with other switches says
    so under `batch_summary.json['warnings']`.
  - **The (HNO3)2.NO3- dimer core is a reagent row** (rung n = 0 of the reagent-water
    ladder) when it passes the rung presence test, on any instrument class; it has no
    analyte reading, so a merged reading on it leaves the merged ledger as on any rung.

  The run manifest's counts carry `context_flags` and the isotopologue gate's state (a run
  argument, not a config field). On a TOF the side-lobe guard, the isotopologue gate, the
  narrowed windows, the merge-time removal and the skeleton readings are off, but four
  pieces ARE active: the element gate's M+2 Br / Cl test, pass 7's two-channel P / I rule,
  the siloxane adduct restriction and the (HNO3)2.NO3- reagent core (and, as on every class,
  the element gate's off-budget P / I rule). End to end on a private nitrate Orbitrap batch
  checked against its raw profiles, with all four gates together: Assigned precision 97.5 ->
  99.3 % (539 rows; 598 before the skeleton tier cap), Candidate precision 80.4 -> 98.3 %
  (97.7 % before the cap), and the recall of ions the raw profiles judged
  real 82.3 -> 90.2 %; against an independent expert assignment of 935 ions the same formula
  rose from 693 to 759 and a different formula fell from 10 to 1, and on the batch's
  1-microscan files from 421 to 463 and from 8 to 0. In A/B runs on a positive-mode Orbitrap
  batch 12 merged rows left, each judged correct; on a TOF NO3/Br batch with a truth set the
  truth recall went from 32/34 to 33/34 with false readings staying at 0, and 166 merged
  rows left (163 of them Candidates), most of them exotic P, PS, Cl, Si or Br-bearing
  readings. These numbers were measured before the last review fixes above (the class source
  of the merge-time removal, the calibrated twin window, the lobe exemption at isotopologue
  offsets, side-lobe artifacts no longer confirming an element, the locked clear, the
  curated exemption of the isotopologue gate, and the artifact rule of the evidence scale
  and of the element-evidence test). Only the positive-mode batch was re-run with all of
  them; replayed with the 1 ppm exemption window it keeps all 12 removals, and the artifact
  rule moves no level there. The nitrate batch, re-run end to end with every fix and the
  skeleton tier cap, reproduces the numbers above exactly (both its 100- and 1-microscan files).
- **The lock model reaches the upper m/z range, and a one-spectrum batch.** The walk above the
  curve only climbed by one unit step (CH2, O, CO2 ...) from a lock within 60 Da, so it stopped
  wherever no unit joins two families -- [M-H]- and [M+NO3]- ions, monomers and dimers 40 Da
  apart -- and a batch of one spectrum was refused outright ('fewer than 2 spectra'): on
  flow-tube nitrate batches whose products all sit at m/z 290-620, 1-3.5 ppm off, nothing there
  was corrected (a 3-file pool's locks ended at m/z 342 and its gate read 'axis_ok'). Now:
  a one-spectrum batch is modelled with no recurrence test (the isotope strike and the curve's
  consistency are the guards); where the walk stalls it RESTARTS from SEEDS -- recurring peaks
  above with a measured 13C line whose +-5 ppm window, within 4 ppm of the axis below, holds
  one lockable formula with at most 2 N. A seed is provisional (off the segment's final line:
  dropped), and a segment from seeds is CONTESTED, not built, unless the seeds on its line
  outnumber the rivals off it two to one and it claims no jump from the axis below larger than
  2 ppm: no formula chain links it there, and a band of radicals puts its closed-shell aliases
  (N3 <-> C2H2O, 1.35 mDa: +3.4 ppm at m/z 400, three more N than the radical) on a
  self-consistent line of their own -- a larger step is the walk's to cross. A step the walk's
  line tilted across splits the segment into parts with one slope (each part at least 4
  locks); a gap wider than 30 Da up to a segment from seeds is not bridged (its axis is
  unseen); a walk segment whose line passes the 7 ppm cap at its far end has that stretch cut
  instead of the whole model held. Three independent refute passes (adversarial synthetic
  batches, mutation runs, the data claims re-scored) shaped the guards. On six single-file
  nitrate batches the share of reference ions within +-0.5 ppm after correction rose from
  25-46 % to 41-80 % (counting only ions that are not themselves locks: 14-35 % -> 29-70 %);
  on two pools from 26 % (the old gate applied nothing) to 64 % and from 29 % to 34 %. End to
  end, the independently reported products peaky assigns with the same ion formula rose from
  6 to 23 of 60 and from 11 to 21 of 60 (pool), 8 -> 11 of 45 and 5 -> 5 of 40 where the
  products above m/z 330 stay out of reach, the reference-grid ions from 5 to 23 and 7 to 28 on
  two more files (and 5 -> 4 on one the model barely reaches); a different formula on a
  reference ion rose with them (2 -> 6, 3 -> 4, 0 -> 1, 0 -> 1: mostly radicals read as
  aromatic N2S formulas, and aromatic aliases of dimers 1 ppm away -- choices of the scorer the
  corrected axis brings within reach). On the benchmark the lock model was built on, nothing
  moved: 693 / 10 and 421 / 8 (same formula / different) as before; its 17 files, each modelled
  alone, put 87-98 % of the reference ions within +-0.5 ppm with no wrong lock (they were
  refused before). Known limits: a real step larger than 2 ppm across a stretch no unit crosses
  is left uncorrected past it -- one such segment, correct (11 more benchmark ions agreed with
  it), is no longer built, and its jump is the size of the alias segments the cap refuses;
  radicals with 3+ N read as their N0-1 aliases after a positive step can still seed a wrong
  segment; a family outside the formula space (deuterium-labelled products, read as N3
  aliases) biases the locks by up to 0.8 ppm; in a peak list holding two axis states (every
  ion twice, 3-6 ppm apart) no segment is built from seeds, while the walk still follows the
  taller copy -- and where the model covers only the lower range, pass 1's window narrows
  around the ions it leaves uncorrected: on two such positive-mode files the reported products
  assigned fell from 12 to 2 of 71 and the reference-grid ions from 16 to 6.
- **The batch's m/z axis is modelled from its own peaks (`--mass-axis auto`; `locks`,
  `reference` and `off` force a path).** On an Orbitrap the correction below no longer rests on
  the reagent's ~25 reference ions: `batch/axislock.py` finds calibration-free LOCKS -- recurring
  peaks whose +-5 ppm window holds one closed-shell formula once the peak's own 13C / 34S /
  37Cl / 81Br lines strike the rivals, then peaks one exact unit step (CH2, O, CO2 ...) from two
  locks; isotopologues of a brighter peak and elements no isotope line confirms (F, a
  non-reagent I) never lock -- fits a smoothing spline through their main body, drops locks off
  it, adds +-1 ppm locks on the corrected axis, and walks up the range segment by segment to
  model the STEPS an Orbitrap's axis can take (measured in the instrument's own centroids:
  -2.6 ppm between two adjacent peaks, +2 ppm 30 Da higher). Between two segments across a
  step, and past the first and last lock, nothing is corrected: there the step's position is
  unknown. It is applied when it predicts held-out locks (5-fold) within 0.3 ppm or half the raw
  error and some lock reads 1 ppm off, up to 7 ppm; the reference-ion wave stays the fallback
  when the locks build no model, and a TOF is still only measured. On the nitrate Orbitrap batch below, ~480
  locks span m/z 57-423 and held-out locks sit 0.11 ppm from the model (1.6 ppm raw); against
  the independent assignment the same formula rose from 573 to 693 (m/z 365-423: from 0
  to 62), a different formula fell from 11 to 10 of 935, and the ions peaky alone
  holds fell from 40 to 26; on the batch's 1-microscan files, 387 -> 421 and
  9 -> 8. `tables/mass_axis_locks.csv` lists every lock and how it was found.
- **`peaky batch` / `pool` measure the batch's m/z axis and correct an Orbitrap's axis error
  before anything is assigned (`--mass-axis auto`, the default; `off` skips it).** The batch time
  series is probed against the reagent's formula-certain reference ions (the `peaky mass-qc`
  probe, judged by the instrument's own rules); on an Orbitrap whose verdict is an axis error
  the time series and every file's peak table are corrected, in the parent and in every spawned
  worker: a trend inside the reference ions' m/z range (left as is outside it, where its shape is
  unmeasured), a flat offset at every m/z. Pass 1's per-file self-calibration models only a
  constant plus a 1/(m/z) term, so an axis that rose and fell across the range left correct
  formulas several scoring widths off-centre: on a nitrate Orbitrap batch whose axis read 0 ppm
  at m/z 62, +2.4 ppm near m/z 200 and +0.2 ppm at m/z 308 (identically in every file), the
  uncorrected run held 307 ions and put P/S/Cl formulas on CHON(N) ions; with the correction it
  holds 641, and against an independent, hand-curated assignment of the same ions the same
  formula rose from 171 to 573 and a different formula fell from 57 to 11. Measured but not
  corrected: a TOF (its reference ions span m/z 62-220 and its offsets are mostly
  ion-specific; a batch the server lists as TOF stays one whatever resolving power it is
  given), a pool spanning several batches (one wave would correct each batch by the others'
  axis), server-side scoring (`PEAKY_LOCAL_SCORING=0` scores the server's own peaks) and a
  correction above 4 ppm anywhere (a calibration to fix at the instrument). `peaky publish
  --batch` puts a corrected run's merged m/z back on the server's axis before matching it to
  the batch peaks (within 5 ppm). A reagent without a reference-ion
  table (nitrate, labelled nitrate and bromide have one) is not measured, and the measurement
  never stops a batch. `batch_summary.json['mass_axis']` and the run manifest record the
  verdict, the wave, its scope, how far the peaks moved or why nothing was applied;
  `tables/mass_axis.csv` the reference ions. A corrected series carries the shift it removed
  (`mz_axis_ppm`), so a run's `per_file/_batch_ts.parquet` fed back with `--ts` is restored to
  the server's axis first (`peaky mass-qc --ts` restores it too). The cluster and Van Krevelen
  figures read the corrected series; the PDF's coverage tables and a pool's per-group reports
  read the run's recorded input (the series it was given) within their 8 ppm windows. The
  correction is held per sample: runs that share samples in one process (the MCP server's
  threads) share it. Trace-first keeps its own wave.

### Fixed

- **`peaky mcp` keeps stdout for JSON-RPC.** The server banner went to stdout, which on the stdio transport carries
  the MCP protocol frames only; with unbuffered output (`PYTHONUNBUFFERED`, a pty) it landed before the first frame
  and could break a stdio client. The banner goes to stderr now, and on stdio it no longer names a host and port.
- **`ms2 analyze` splits a shared fragment by absence at any energy, as the attribution sets ions
  aside.** `attribute.share_weights` read a candidate as absent when its precursor was missing
  from the window's LOWEST-energy spectrum and its MS1 share was 0, while `attribute_fragments`
  reads absence at any energy. So an ion first seen at a later energy with no MS1 centroid weighed
  0, unsaid, in a fragment it shares (a synthetic two-ion window: Y first seen at NCE 10 with 500
  counts took 0 of an in-source fragment beside X's 1000); and where no candidate was at the lowest
  energy, one in no MS2 spectrum at all but in the MS1 window took the fragment whole (`ms1
  window`, weight 1) while the ion the spectra do hold took nothing. Absence is now the one rule
  (no precursor at any energy AND a measured MS1 share of 0). A candidate missing at the lowest
  energy keeps its MS1 share on the survivors' scale where it has one with a scale (the MS1 window
  is read before any activation); else it is weighed by its precursor where first seen, as read
  -- a lower bound, said in `test_note` -- (`weight_source` gains `ms2 first seen`, its parts
  joined in the order `ms2 survivors + ms2 first seen + ms1 window`): Y = 0.333 in the first case.
  A candidate in no MS2 spectrum whose MS1 share is unknown or has no scale still forces an equal
  split, in `ms2 analyze` at most 1/2: 0.5 / 0.5 in the second case. Known limits, documented: a
  measured MS1 share of 0 cannot weigh and any share above 0 does, so a faint MS1 centroid for a
  later-seen ion weighs it by that share instead (a step at 0); with an MS1 share above 0 for
  every candidate and no survivor, the MS1 shares alone still decide, so the ion seen in no MS2
  spectrum can still take nearly all (as before); and an ion given a share of a fragment the
  lowest energy holds while its own precursor is not there reads F = 0 there, its curve rising
  after (E50 non-monotonic, branching flagged, said). The window notes for a co-isolate in no MS2
  spectrum with an unknown MS1 share (or no MS1 window table) promised 'split equally' whatever
  the split gave; they, a new one for such a co-isolate with an MS1 share above 0, and one for a
  window ion not in the lowest-energy spectrum now name the weight and `weight_source` each
  fragment it can make gave it. The split with only an MS1 window to go by now says so in
  `test_note`. The committed fixtures do not move (every split there is `ms2 survivors`):
  standard A's C10H17+ F E50 NCE 13.89 and the adduct C10H20^N+ F 8.61, every output table
  identical, one window note added. In a binding-class test where a never-seen ion of unknown
  share took a fragment whole by an 'equal' split of 1, it now takes 0.5 and the ion first seen
  at NCE 10 the other half -- that ion's class reads as with the never-seen one not named.

- **The lock model (`--mass-axis auto`) no longer steps a 15N-labelled batch's axis on its
  ions' unlabelled aliases.** Its formula space held no `^N`, so a [M+^NO3]- / [M+H^N2O6]-
  ion was invisible to the uniqueness tests while its 14N alias was not: ^N2 <-> N2 C3 H-2 O-2
  is 0.45 mDa (1.8 ppm at m/z 250), and every ^N2 cluster read as a unique, 13C-consistent
  CxHyN2Oz- seed. On a 15N-nitrate 128-600 batch the walk stalled at m/z ~250 (the [M+^NO3]-
  family above it out of the space), restarted from those seeds and built a segment 1.2-2.0 ppm
  under the axis (m/z 251-369, every lock a wrong formula), then a second one on a perfluoro
  [M+^NO3]- band's aliases (501-533): a reported -1.5 ppm STEP the instrument never took, and
  the window's true ions corrected ~1.5 ppm the wrong way. The run now hands the lock model the
  reagent's label (`assign_batch.axis_reagent_elements`: `^N` for a channel holding a `^N`
  adduct, beside the halogen), the space counts it as a nitrogen in every structural rule
  (0-2 per ion, as a reagent's Br / I), and a `^N` formula locks only with its carbon number
  measured (no line of its own confirms the label: unchecked, the bright reagent's satellites
  locked as C4^N- / ^NO2- and pulled a steep low end off the curve). Replayed on the stored
  15N-nitrate batches against an independent axis truth: 128-600 locks 184 -> 177 (45 wrong
  -> 0) and 169 -> 143 (41 -> 0), no step, the model within 0.16 ppm of the truth over m/z
  130-342 / 130-293 and uncorrected past it (its largest correction 0.5 / 0.65 ppm: `axis_ok`,
  nothing applied, where 2.0 ppm residuals were applied before); 40-600 and 65-120 unchanged in
  verdict and within 0.01 ppm in residual; unlabelled reagents bit-identical. Known limits: a
  labelled space is ~3x larger and more crowded, so fewer calibration-free locks and a shorter
  reach on a labelled batch (128-600: the model ends at m/z 342 / 293); with the false steps gone
  the largest correction on these batches stays under the 1.0 ppm `axis_ok` bar, so a correct
  0.3-0.65 ppm low-end correction is no longer applied either; a ^N3 ion family (trimer
  clusters) stays outside the space; a fluorinated family can still alias uniquely (F formulas
  are not walk rivals, and F > 13 is outside the space). Only a labelled anion reagent
  ([M+^NO3]-) gets the label: 15N-ammonium ([M+^NH4]+) is unchanged until its positive-mode
  family is validated against a measured axis.
- **The `blended` separability class was 1.39x too wide.** `chem.resolution.d_crit_hwhm`, the
  separation at which two Gaussians of a given height ratio turn bimodal, converted its sigma table
  to HWHM by multiplying by sqrt(2 ln 2) where it divides: equal heights read 2.36 HWHM instead of
  2 sigma = 1.70 HWHM, a 1:50 pair 2.29 FWHM instead of 1.65. Every pair between the two thresholds
  was stamped `blended` and, without isotope, second-channel or series corroboration, capped at
  Candidate; it is now `resolved`. The `resolvability` / `d_crit_hwhm` columns of a run made
  before the fix overstate the blended set by the same factor (`d_crit_hwhm` / 1.386 is the
  corrected threshold).
- **The evidence scale reads no isotope line off an artifact row.** The line probe used to
  take the tallest peak in a line's position window whatever its role, and it read an
  artifact there as an occupant. Its 25 ppm reach for a displaced line could also pick an
  artifact. So a side lobe beside a reading's 13C line, taller than the line, made the line
  "occupied" (present but never matched), and the reading lost its 13C positive fact. The
  probe now picks the tallest other peak, and the reach skips artifacts. A window only
  artifacts hold is untestable (`shadowed`), never absent. The exact 37Cl probe and the
  isotope-line competitors' position follow the same rule. It is the rule the
  element-evidence predicate and REQ follow: an artifact confirms no line and refutes none.
  On the two level fixtures no level moves; the evidence text of 4 pairs does (the expected
  table is re-pinned). A reading whose 13C line is an unresolved doublet with a lobe now
  has that file untestable rather than matched off the lobe, so it can fall short of the
  three testable files a positive fact needs.
- **`peaky mass-qc` measures batches of few spectra.** A reference ion needed 10 spectra to
  count, so every batch of fewer (a time series of one aggregated spectrum per file) read
  NO_REFERENCE although the ions sat in every file. The bar is now what half the batch is,
  at least 3 and at most 10: unchanged from 20 spectra up.
- **`peaky mass-qc --orbitrap` judges an Orbitrap by its own rules.** The calibrant ladder
  and thresholds were sized on TOF batches: the anchor tier (an ion clean at TOF resolution)
  stops at m/z 220, the reagent / lock-mass ions sit off the analyte axis, and a 4 ppm swing
  or 2 ppm offset is ~10 Orbitrap scoring widths. On the batch above it reported a flat
  +2.1 ppm offset. On an Orbitrap every usable reference ion now calibrates except those
  over 100x the median height, and a trend needs a 1 ppm swing that predicts held-out ions
  with half the constant's error (an offset: 1 ppm). A TOF is judged as before.
- **On the stdio transport nothing but JSON-RPC reaches stdout.** A tool's `print`, a `log=print` default left
  in a call path, a library's progress line or a batch worker process (which inherits fd 1) wrote straight onto
  the protocol stream and could break a stdio client. `peaky mcp --transport stdio` now runs inside
  `mcp_server.stdout_reserved_for_protocol()`: fd 1 points at stderr and the SDK writes its frames to a private
  copy of the real stdout. The HTTP transports are unchanged.

## [0.10.0b1] — 2026-10-07 (pre-release: the evidence scale, the isotope checks, the m/z-dependent mass centre, declared side channels, the TOF M+2 and mass-only gates)

### Changed

- **Side channels are declared per reagent and closed by default; `--side-channels` opens them.**
  `assign.run` opened [M+CO3]- and [M+Br2]- on every negative run and [M+Na]+ / [M+NH4]+ on every
  positive run whenever the server listed the mechanism (Mascope 1.10 lists them all), and nothing
  closed them: no flag, profile field or config knob, and a spawned worker re-resolved them on its
  own client. On the batches measured the polarity-wide set mostly re-read ions the run already
  held under another reading, or had no support of their own: on a labelled-nitrate Orbitrap batch
  72 of 77 Assigned [M+CO3]- readings were the ion the closed run holds as a radical-anion
  Candidate (the carbonate cluster of the C(n-1) neutral is the radical anion of the Cn neutral),
  and in the 45 of the 77 where the readings' neutrals had lines to test, the carbonate
  reading's neutral co-varied better than both the radical-anion and the superoxide reading's
  in 16, never at r >= 0.85, and less well than one of them in 29; on a bromide/nitrate TOF
  batch the CO3- ion was present in 2 of 230 spectra and 20 of the 22 [M+Br2]- readings with a
  testable M+2 line failed it; on a uronium batch none of 8 [M+Na]+ readings tracked a partner,
  while 54 of 78 [M+NH4]+ readings tracked their own [M+H]+ / urea parent at r >= 0.7.
  `ReagentProfile.side_channels` now declares them: the uronium profile [M+NH4]+, which the batch's
  amine gate keeps (it tracks its parent) or re-reads as the protonated amine at Candidate, every
  other built-in profile none; a `--reagent-config` profile declares its own and `compose` unions
  them. `--side-channels ADDUCT ...` on `peaky assign`, `batch` and `pool`
  (`PassConfig.side_channels`, `pipeline.run_batch(side_channels=)`) opens exactly the channels
  named instead, `--side-channels none` closes them all; a channel of the other polarity or
  without a server mechanism is skipped and logged, and a labelled-ammonium run keeps [M+NH4]+ and
  [M+Na]+ closed. The choice is a `PassConfig` field, so it reaches every spawned worker and the
  run manifest. Each file's stats record the channels it opened (`side_channels`), and
  `batch_summary.json` the union, the files per channel, the requested set and its source; an
  offline sample registers the side channels its run opens, so the scorecard's arms on the run's
  own channels open what the run recorded (the wrong-adducts arm reads its wrong set alone).
  Runs of every profile but uronium now run in the configuration the closed measurements used.
  Offline on a uronium Orbitrap batch, with a stand-in server listing every mechanism, the default
  opened [M+NH4]+ in all 10 files and nothing else; merged Assigned went 723 -> 648 (79 of them
  [M+NH4]+, the amine gate keeping 78 readings it confirmed by co-variation with their parent,
  2-h bins at r >= 0.6, and re-reading 67) and the batch's truth
  rows read 35 of 42 TRUE and 0 of 8 FALSE against 29 and 4 with `--side-channels none`, which
  reproduces the measured closed run reading for reading. A tier rule that would also follow the
  NH4 admissibility rule was measured and not built: it changes no Assigned reading on that batch
  and would cap 3 of 239 Assigned ammonium readings on a second uronium batch, among them the
  known-species adduct of a cyclic siloxane and a reading the amine gate found tracking its
  parent.
  docs/REAGENTS.md section 3b, README, SKILL.md, docs/OUTPUTS.md, docs/SCORECARD.md.
- **`--reagent auto` stops with an error instead of guessing a profile.** When none of the peak
  table's server matches is a reagent's diagnostic adduct (no matches at all, or only generic
  ones such as [M+H]+ / [M-H]-), `profiles.resolve` used to return the first registered profile
  of the guessed polarity -- bromide for every negative guess, uronium for every positive one.
  It now raises, naming the mechanisms it saw, their polarity, the signatures auto-detect reads
  and the known reagents, and asks for `--reagent`; `peaky batch`, `peaky pool` and
  `peaky assign` print that reason and exit 1 before any assignment runs, and an MCP job ends in
  an error carrying it. Detection reads the server's matches without `detect_adducts`' [M-H]-
  default (new `io_mascope.recognised_adducts`), so an unmatched table cannot select a profile
  that declares that channel. A table with a diagnostic adduct resolves exactly as before:
  offline on the time-series inputs of a labelled-nitrate Orbitrap batch, a uronium Orbitrap
  batch and a bromide/nitrate TOF batch, auto still gives NO3+NO3_15N, Ur and Br+NO3. From
  Python, `assign_batch.run(batch=NAME)` with its default `reagent='auto'` no longer resolves on
  the batch's sample roster, which carries a polarity but no server match (a positive roster
  gave Ur and a negative one Br, whatever the reagent): it reads the matches of `peaks=`, else
  of `ts_peaks=`, and with neither raises asking for `reagent=NAME` or the per-peak time series.
  `peaky batch` / `peaky pool` already pass the resolved name.
- **`peaky publish-batch` sends the merged rows peaky holds Assigned, not every row.** A batch
  import row carries the m/z, the neutral and ion formulas and the mechanism id but no verdict,
  so every merged Candidate landed in Mascope's batch ledger indistinguishable from an Assigned
  reading (a bromide/nitrate TOF batch: 2536 rows sent for 355 Assigned; two Orbitrap batches:
  1392 for 514 and 1083 for 723). `publish.build_batch_rows` now leaves the other rows out
  (counted by peaky's tier in `held_back`, and printed by the command) unless
  `--include-candidates` (`include_candidates=True`), which sends them with a warning; the run's
  config records the sent rows by peaky's tier (`published_tiers`), since the rows cannot say
  it. A merged ledger with no `tier` column is refused unless every row is asked for. When rows
  are held back from a ledger levelled before the evidence scale, the command says that its
  "older" count and the config's claims tally cover the whole merged ledger, not only the rows
  sent. The ledger, the tiers and the per-sample payload are unchanged. README and
  docs/PUBLISH.md.
- **README: the Validation section says how a release is validated, not an older engine's
  counts.** The merged M0 and tier counts it quoted came from two batch runs of an engine that
  has since changed its tiers and gates and gained the evidence scale. It now describes the
  yardsticks without numbers: a frozen per-run truth set of TRUE / FALSE readings checked
  against the raw spectra with evidence computed outside the engine; mass-shift and wrong-adduct
  decoy arms re-run offline on the run's brightest cover file(s), the shift arm estimating how
  often a mass with no true formula is still Assigned, reported below and above m/z 350 because
  a 0.35 Da shift reads near zero below ~350 by construction; and the scorecard's isotope checks
  (13C carbon count, heteroatom lines, satellite and partner co-variation), with a pointer to
  `scripts/scorecard.py`. This release's measured numbers follow its validation run.
- **The `neutral` claim is defined among the run's declared reagent channels.** A 4a reading is
  pinned with the side channels (formate, acetate, chloride, ...) locked, and on a
  labelled-nitrate batch a family of ten C11/C12 `[M-H]-` readings carrying a quarter of the
  committed M0 height is claimed neutral while the own 15NO3- cluster of its three brightest
  members is seen in 0, 0 and 6 of 305 spectra. `CLAIM_MEANING["neutral"]` (the workbook's By
  claim, Summary and Read me), the PDF Claims page legend and notes, the README,
  `docs/OUTPUTS.md`, `docs/ASSIGNMENT.md`, `docs/SCORECARD.md` and the claim table of
  `docs/EVIDENCE_LEVELS.md` now say that the neutral is established among the declared channels
  and that a side channel the run keeps locked (e.g. formate or acetate on a nitrate source)
  could re-read an `[M-H]-` ion as a cluster of a smaller neutral, which the row's evidence then
  names ("side channels locked"). No level changes.
- **The 15N-label stage no longer spends a minute per file copying one list.**
  `chemistry.candidates_for_peaks` rebuilt the memoised grid's mass column on every call; on the
  label stage's box (213,758 formulas) that cost 20-40 ms a call, ~3800 times on one
  labelled-nitrate Orbitrap file, so the stage took 73-113 s per file (31 % of the per-file
  stage time on that batch) while filling nothing. The grid cache now keeps the mass column with
  the grid (`_grid_and_masses`; `_grid_cached` still returns the grid). Measured offline with a
  stub scorer, the label stage's candidate enumeration drops from 63-79 s to 0.06 s per file
  with an identical scorer input (the stage's one scoring call remains and is not in that
  figure). No caller's candidate set changes (0 of 3816 label-stage calls, and 0 of 3603 calls
  over the residual, cleanup, siloxane and chain-head boxes on a labelled-nitrate, a uronium and
  a bromide/nitrate TOF batch). (`tests/test_chemistry_grid.py`.)
- **`scripts/scorecard.py`: a delta is taken only between two rows measured alike.** A metric
  that reads the evidence scale needs the same scale, a roster count the same presence test, a
  decoy rate the same arm calibration and scoring, the headline below m/z 350 the same headline
  arm (ppm or Da) and a ppm-arm rate the same shifts; otherwise the previous value is withheld
  and the card's delta table, the page's and the board's claims table say
  `not comparable: <why> (previous <value>)` -- 20 roster formulas identified on the pre-0.10.0
  scale and 2 on 0.10.0 is a change of scale, not a regression.
- **Three rule changes of the evidence scale (decided after
  the scale landed).** (1) `lowconf` alone -- every row of a pair Low / Suspect and no other
  rejection -- is a **5a ceiling, not a 5b rejection**: the pair is levelled on its facts
  (untestable stays 5b, competitors left stay 5a) and reads at most 5a, `engine confidence
  Low/Suspect in every file: not established (5a ceiling; a file at Good or High lifts it), not
  refuted` (tag kind `lowconf 5a ceiling`); it still anchors nothing (no member of the series
  exclusion, no route, no ladder). The flag tracked the calibration centre more than the
  chemistry (the mass-dependent recentring alone moved 40 pairs out of it and 13 in). (2) **A contaminant
  family opens the run's space only from >= 2 files** (`levels.context.FAMILY_MIN_FILES`,
  `family_union`; every family on a one-file source; the families one file alone opened are
  kept on `RunContext.families_dropped`), the scale's other 2-file minima: one Candidate row in
  one file of the uronium run had opened `fluorinated` for all of its 1196 pairs. (3) **A
  reference list that rescued a dim reading cannot also certify it at 3c**: a tentative lead
  whose setter is `reflist_dim` takes the level its other facts give (tag kind `3c withheld
  (list rescued the lead)`; at 4a `would_lift` says so). `scripts/level_ledger.py` carries the
  same three rules (parity with the core, row for row). Tiers and the merge vote are untouched,
  so no tier, claim-by-tier or truth-set number moves. Measured post hoc on two Orbitrap
  validation runs against their levels before the change: labelled nitrate 86 pairs 5b -> 5a and the two
  reflist-rescued 3c pairs (BHA C11H16O2 and dimethyl phthalate C10H10O4 [M-H]-) 3c -> 4b,
  nothing else (vector 1906 10/161/256/395/1084 -> 8/161/258/481/998); uronium 174 pairs 5b -> 5a, 128
  5a -> 4b, 2 5a -> 4a and C6H15O4P [M+H]+ 5a -> 3c (1196 16/55/701/239/185 -> 17/57/829/282/11:
  the 5b bucket is 11 pairs). The level fixtures move with it (`tests/fixtures/levels/
  expected_levels_v1.csv.gz`, re-cut: nitrate 1850 9/186/290/500/864/1/0, uronium 1161
  17/75/913/140/16/0/0) and so do the golden vectors kept outside the repository.
  docs/EVIDENCE_LEVELS.md sections 2.4, 3.2, 4, 5.2, 7, 9, 11 and 12.

### Fixed

- **A `--reagent-config` profile reaches the batch's parallel workers.** `peaky batch` / `pool`
  with `--reagent NAME --reagent-config FILE --jobs N` (N > 1) registered the profile in the
  parent only; the assign pool's workers are spawned interpreters whose registry holds the
  built-ins, so the per-file evidence stage's lookup of the run's reagent raised
  `KeyError: unknown reagent 'NAME'` in every worker (`--jobs 1` ran). The pool now hands each
  worker the profiles and aliases the parent added or replaced (`profiles.registry_extras`,
  registered by `assign_batch._worker_init`), however they were registered.

- **The tier pass survives nullable string columns.** `tiers` read its string columns as
  `str(v or "")`, which raises "boolean value of NA is ambiguous" on `pd.NA`, and a ledger
  carries `pd.NA` whenever rows were appended without a column or it was read back with
  nullable string dtypes; `compute_tiers` then stopped in its calibration step on the first
  row whose neutral formula was missing (0.9.0 died the same way on a `--reagent NO3_15N`
  batch, where the labelled-reagent rescue leaves `admitted_by` unset). `tiers._txt` is an
  NA/NaN/None-safe `str()`, and the module's ledger string reads go through it
  (`admitted_by` was already read null-safely).

- **The bromide machinery reads the declared channels, not an opted-in halogen side channel.**
  `has_halogen_adduct`, the switch of the halide reagents' even-shift composite stage, was
  computed after the side channels joined the run's adducts, so an [M+Br2]- side channel on a
  nitrate run turned the de-blend on: on a labelled-nitrate Orbitrap batch run with the
  polarity-wide channels open, 162 composite splits over its 12 files (none in the closed run)
  and 8 synthetic co-component rows Assigned in the per-file ledgers, while the merged list did
  not change. The reagent-cluster library key (and with it the reagent element) and pass 3's
  cluster key read the joined list too, so the same side channel loaded the Br library (in an
  offline probe its Br-, 81Br- and Br3- peaks became reagent rows), gave the arbitration and the
  cleanup's bromide-cluster stage a Br reagent element, and handed pass 3 the Br key, which runs
  its HBr-cluster resolution and opens the bromo-organic family; an opted-in [M+Cl]-, [M+I2]- or
  [M+I3]- did the same for its halide. All of them now read the declared analyte channels,
  the footing the reagent halogen already had; a bromide or iodide run, and every run with its
  side channels at the default, is unchanged.
- **A certified neutral whose ion score is under the engine's Suspect band edge is Candidate.**
  A pass-7 certified neutral earns its tier from the channels' convergent neutral mass, and pass 7
  labelled it 'Good (certified)' with no score floor. The scorecard's ppm decoy found wrong
  certified P formulas Assigned on spectra shifted a few ppm off their true formulas, at ion
  scores far under those of the certified commits the unshifted controls Assigned (all >= 0.74).
  A `certified:` commit whose `ion_score` is under `PassConfig.tau_suspect` (0.50, the engine's
  existing Suspect band edge) is now Candidate, with a reason naming the score and the edge
  (`tiers.LOCKED_SCORE_METHODS`, `tiers.lock_score_floor`). A certificate is multi-channel by
  construction, so its other channels spare no member; a ladder rung carries its weakest anchored
  member's score; a row with no recorded score is not judged. Pass-0 known species are not
  floored: the decoy also Assigned known-species locks at low scores, but real known species score
  in the same range (NO2- and HSO4- on an iodide batch, ethanol on an NO+ batch, cyclosiloxanes
  with their own 29Si/30Si lines: 0.03-0.48, against 0.001-0.49 for the decoy locks), so a floor
  there removes real readings as fast as decoys. A known species the batch locks or keeps while
  no confirming file holds it at Assigned now says so on the merged row. Offline (per-file
  ledgers re-tiered, decoy arms re-tiered): no real per-file Assigned reading of the checked
  batches is demoted; uronium +-6 ppm decoy Assigned 41 -> 35 (2.61 % -> 2.23 % of 2 x 784
  matched control readings), the uncalibrated uronium -6/+6 arms 47 -> 29; the labelled-nitrate
  decoy is unchanged (its low-score decoys are known-species locks). docs/ASSIGNMENT_DETAIL.md
  §1.6 and docs/CERTIFIED_NEUTRAL.md.
- **On a TOF the reagent-water ladder reads its high rungs as water clusters, not organics.** The
  ladder gate judged each rung against decoys at fixed Da offsets (+-0.02 / 0.035 / 0.05) and ended a
  ladder at its first weak rung. At m/z 450-700 a TOF line is 0.05-0.07 Da wide: the offsets sit
  inside it, on the weak satellites a TOF picker reports beside a bright line (about a tenth of its
  height, ~1-1.5 FWHM below and ~0.5-1 FWHM above), and in a humid stretch one weak rung ends the
  contiguous ladder. On a bromide/nitrate TOF batch eight Br-.(H2O)n rungs between n = 21 and 35,
  NO3-.(H2O)29-34 and HNO3.NO3-.(H2O)27/31 stayed Assigned as C18-C36 organics -- a "known"
  C30H58Cl4 [M+Br]- was Br-.(H2O)31, its M+1 line at 0.02x where C30 needs 0.33x. When the batch's
  width model is TOF-class (R < 50 000 at m/z 200) each rung now takes a TOF rung test per segment:
  present in half the spectra; at least 3x the mean presence of up to twelve decoys at +-2..5
  FWHM(m), skipping a decoy that sits on another declared core's ladder; on its ladder, which runs
  through every rung present in a quarter of the spectra and whose rungs beyond the contiguous part
  must co-vary with their present neighbours (median r of log height >= 0.8 over >= 8 shared
  spectra); and, where the rung is bright enough to show a C5 line's 13C, an M+1/M0 within the
  cluster's own plus five carbons (not asked where the M+1 line would blend with a rung of another
  declared core present in that segment). After the TOF test a merged row on a passing rung leaves
  the merged ledger only when a file carrying its winning reading lies in a segment where the rung
  passed; a reading carried only by files of other segments is another line at that m/z and stays,
  with a note on its `tier_reason`. An Orbitrap-class width model, or none, keeps the fixed-offset
  test and the batch-wide strip exactly. `batch_summary.json` records the TOF test under
  `merge_gates.reagent_water.rung_test`. Measured offline on the batch's own time series and
  per-file readings: 121 -> 181 passing rungs, every earlier rung kept; the 72 rows stripped before
  are stripped still and 54 more leave, 19 of them Assigned -- 18 of the batch's 19 Assigned organic
  readings at a water-cluster m/z (the 19th, at HBr.Br-.(H2O)15, has no declared core and no ladder
  in the data) and C4H11NO3S [M+Br]- on HNO3.Br-.(H2O)5, an ambiguous gap rung of weak lines.
  C14H15N3O5 [M+NO3]- stays: it sits on Br-.(H2O)16, a rung of the humid segment only, but its
  reading comes from dry-segment files, where the line has no 81Br twin. No truth reading of the
  batch is stripped; the nearest truth row sits 24 ppm (observed m/z) from a passing rung, against a
  9.2 ppm window. Two low-resolution nitrate TOF batches and both Orbitrap batches pass the same
  rungs as before.
  docs/MERGE.md step 4a, `tests/test_reagent_water.py`.
- **On a TOF an Assigned reading must show its ion's own M+2 line.** A `[M+Br]-` reading was
  never asked for its own 81Br line: the per-file twin test asks for the neutral's Br / Cl / S
  line, and on a bromide adduct the reagent's halogen masks that window, so the test stood down
  exactly where the ion's composition guarantees a line at ~0.97x the parent. A new primitive,
  `satellites.heavy_line_verdict`, predicts the ion's whole nominal M+2 cluster
  (`isotopes.nominal_cluster`: 81Br, 37Cl, 34S, 18O, 13C2 ..., one line at R ~10 000; the reagent
  adduct's halogen included), tests it where it reaches the counting-detector floor (3x the
  batch's detection edge), sees it at >= 0.6x within max(15 ppm, 3x the file's fitted sigma),
  and reads it untestable where another line within one FWHM is at least as tall or the lines
  within half a FWHM could be a split of it. The new assign stage `tof_m2`
  (`tiers.apply_tof_m2`), the last tier word on a TOF, makes an Assigned M0 whose line is absent
  Candidate and says which line, its predicted height and what the row was otherwise Assigned
  on; known species are tested like any row. It only demotes and sets no flag, so the merge
  vote's class is untouched; the run's stats record its counts (`tof_m2`). Offline on a
  bromide/nitrate TOF batch: 153 per-file Assigned readings demoted, merged Assigned 355 -> about
  306 on its own. Off a TOF, without a width model or without a detection edge it does nothing (two
  Orbitrap batches: no row moves).
- **The batch REQ check on a TOF reads the ion's own M+2 line with the same primitive.** Its TOF
  branch asked for halogen lines only where they were predicted at 3x each spectrum's height
  gate (15x its edge on the bromide/nitrate TOF batch: 2848 of 3273 Br / Cl pairs untestable),
  took any peak inside the stamp window or 20 ppm as the line, and had no blend guard. It now
  judges the ion's own M+2 line in every spectrum showing the pair with
  `satellites.heavy_line_verdict` -- floor 3x the batch's detection edge (`iso_checks.measure`
  takes it as `edge_cps`), window max(15 ppm, 3x the batch's per-ion scatter), both blend
  guards -- and refutes a pair over >= 10 testable spectra, at least as many as the blended
  ones, where the line is seen in < 30 % of them; `occupied` is the share of its spectra whose
  M+2 position is blended. On that batch REQ now refutes 993 of 3273 pairs (117 before); the
  Orbitrap branch and the Orbitrap batches' tables are unchanged byte for byte.
- **On a TOF a merged winner its own M+2 line refutes is Candidate -- a known species
  included -- and an 81Br doublet partner is no M0.** The batch REQ veto never reached a TOF's
  tier, `lock_known_species` (which runs before the batch's isotope checks) could keep a
  "known" reading Assigned that they contradict, and a merged line standing at ~1x the line one
  81Br spacing below it was Assigned as an M0 of its own. `iso_checks.tof_m2_gates` runs after
  the stamp on TOF-class batches only and demotes, with no re-vote: a winner whose pair REQ
  refutes -- a known-species decision included, and the row says so; a lock that displaced the
  vote's winner is demoted, not undone (the row keeps the known reading, now Candidate, and
  names the vote's reading at the head of `alternatives`) -- and a line at 0.58-1.56x the line
  1.99795 Da below it in >= 50 % of the spectra showing it (`iso_checks.doublets`), unless its
  reading's ion carries Br / Cl whose own M+2 REQ sees in >= 50 % of its stamped spectra.
  `batch_summary.json["merge_gates"]["tof_m2"]` records the counts. With the per-file test,
  offline on the bromide/nitrate TOF batch: merged Assigned 355 -> about 287 (133 -> 85 at m/z
  >= 350; on top of the per-file test REQ about 6 and the doublet 13, 11 halogen readings
  exempt); its three known-false Assigned readings out; a "known" C30 chlorinated paraffin
  `[M+Br]-` (one Br's M+2 line where BrCl4 predicts 2.3x, no 13C line: the reagent's water
  cluster at the same nominal mass) Candidate too, the per-file test already refuting it in
  every file that carried it; all 34 known-true readings kept; the roster's recall unchanged.
  A nitrate-only low-resolution TOF does not move (282 -> 282). docs/MERGE.md section 3 step
  6b, docs/ASSIGNMENT_DETAIL.md, docs/OUTPUTS.md.
- **`--reagent auto` no longer reads the polarity from the batch or sample name.** The polarity
  guess looked for a bare '+' or '-' in a `polarity` column, then in the batch name, and only
  then in the mechanisms, so a dated batch name ("<date> - <date>") read as negative: a positive
  uronium batch whose matches were blank, or only [M+H]+ / [M+Na]+, resolved to the bromide
  profile with no warning, and a name carrying '+' sent a negative batch to the uronium profile.
  Polarity now comes from the charge each server mechanism carries in the standard notation (the
  legacy '-H+' reads negative), then from a `polarity` column's words; names are never read. On
  the three real inputs above with only their (de)protonation matches kept, all three -- the
  positive uronium batch included -- resolved to Br before and now stop, naming [M+H]+ /
  positive and [M-H]- / negative.
- **`peaky pool` with its default `--reagent auto` works.** The pooled table was trimmed to its
  four time-series columns before the reagent was resolved, dropping the `ionization_mechanism`
  column auto-detect reads, so every default pool run raised "could not auto-detect reagent".
  The reagent is now resolved on the full table, as `peaky batch` does; the workers still get
  the trimmed table. On the three real inputs above the pool path now hands the assignment
  NO3+NO3_15N, Ur and Br+NO3 (before: an error on all three).
- **`peaky assign` and the MCP `assign_sample` tool no longer fall back to [M-H]- when
  auto-detect fails.** `peaky assign` caught the failure, printed a note and let `assign.run`
  read the channels per sample, which defaults to [M-H]- in negative mode when nothing is
  recognised; the MCP tool skipped auto-detect altogether and always took that per-sample path
  (bare matched channels, ambient-air context). Both now resolve the profile from the sample's
  own matches -- the MCP tool thereby takes the detected profile's channels, context, label and
  purity, as `peaky assign` does -- and stop with the resolver's reason when that fails. An
  explicit `--reagent` / `--adducts` is unchanged; `assign.run` called from Python without
  adducts keeps its per-sample default but now logs a WARNING when that default is a fallback.
- **README and SKILL.md: `--trace-first` is experimental, not "the TOF path".** The README
  presented it as the TOF path with a per-file scatter figure from one low-resolution TOF, and
  the skill offered it as an equal alternative to rolling the centres; both now use the CLI's
  own wording: EXPERIMENTAL, on its one A/B it recovered about half the ions a file cover found
  in two or more files and Assigned fewer of them (the isotope evidence that earns Assigned
  lives inside a spectrum, and a trace sample averages it away), for batch-level centred masses
  and not a replacement for the cover path.
- **The PDF calls the total signal a transient event only when the data show one.** The Findings
  page printed "peaks at hour X -- N x the late-run baseline -- then decays (a transient event)"
  on every run, whatever N was: on a labelled-nitrate Orbitrap batch, a uronium batch and a
  bromide/nitrate TOF batch the maximum was 1.10x, 1.31x and 1.08x the late-run baseline, all
  under the 1.7x burst bar the same report holds a varying trace to, and the TOF's maximum sat
  at sample 224 of 230. The sentence now says "a transient event" only when the maximum reaches
  `cluster.PEAK_RANGE` and does not sit in the last 10 % of the samples (a later one is said to
  sit too close to the end of the run to tell a transient from a rise); below the bar it says
  there is none and gives the band 90 % of the samples lie in relative to the baseline
  (0.66-1.09x on the nitrate batch, which dips well below its maximum).
- **The reference-list page measures its chance level instead of asserting it.** A hard-coded
  sentence said the near-0-ppm matches "far exceed chance (~single-digit random hits)". The page
  now re-runs the rescue's own mass match on the unexplained m/z set shifted by -40..+40 ppm
  (six shifts, never inside the match window) and prints the range of matches within 1 ppm
  beside the observed count, saying whether the observed count exceeds it (with the ratio to its
  median), falls within it, or falls below it (then a match is no evidence by itself). Measured:
  the labelled-nitrate batch 261 vs 44-103, the uronium batch 96 vs 1-22, the bromide/nitrate
  TOF 110 vs 238-296 (below chance). About 0.1 s per report.
- **Composition no longer counts reagent ions or inorganic carbon as organic chemistry, and
  weights Assigned readings only.** Every neutral was classed CHO / CHON / CHOS by its N and S
  and weighted over every tier, so on the bromide/nitrate TOF the nitrate reagent ion itself
  (HNO3 read as NO3-, HNO3.NO3- and HNO3.Br-: 41 % of all M0 height) made the batch "41% CHO /
  54% CHON", and "(a few bright CHO species carry most of the signal)" followed on every
  negative-mode run. An inorganic neutral is now its own class (`composition.composition_class`;
  `backbone()` is unchanged): a carbon-free one, or one whose single carbon is a carbon oxide /
  sulfide (CO, CO2, OCS, CS2) or a cyanide / cyanate with at most one H and one halogen (HCN,
  HNCO, ICN, INCO, ClCN; `composition.is_inorganic_carbon`); formic acid, urea, fluoroform and
  chloropicrin stay organic. The composition by signal covers the (neutral, adduct) readings
  held at tier Assigned only (`composition.assigned_composition`) and says so: the organic
  classes as shares of the Assigned organic signal, the inorganic ions as a share of all
  Assigned signal. The bright-CHO clause appears only when the five brightest CHO neutrals carry
  at least half of the Assigned organic signal, and says so with the number, before the
  inorganic line; the ammonium/amine count note only on a run with an NH4+ or urea channel (it
  printed on an NO+ batch with neither). "Top species" lists organic neutrals, with the
  inorganic ones on a separate "reagent and inorganic ions" line; the Composition page counts
  them in an `inorg.` row. The TOF now reads 94 / 3 / 3 % CHO / CHON / CHOS with inorganic ions
  at 67 % of the Assigned signal and its five brightest CHO neutrals at 78 % of the organic
  signal; an iodide Orbitrap batch 89 / 4 / 7 % with 89 % inorganic (it printed "15% CHO / 85%
  CHON ... a few bright CHO species carry most of the signal", that CHON being INO2, INCO, HNO3
  and ICN: 54, 16, 7 and 5 % of all M0 height); the labelled-nitrate batch loses the bright-CHO
  clause (its five brightest CHO neutrals carry 33 % of the organic signal). The ledgers are
  unchanged: a reagent-identity reading stays a correct reading.
- **The oligomer line lists Assigned neutrals only.** "Accretion / oligomer products" took every
  high-carbon, high-oxygen neutral of the merged ledger: 27 of 27 were Candidate readings on the
  labelled-nitrate batch, 12 of 13 on the uronium batch, 352 of 380 on the TOF.
  `composition.oligomer_flag` takes `tiers` (default Assigned; never an ion-only row), and the
  page says how many it shows of how many and how many more hold no Assigned reading (0, 1 and
  28 Assigned on those batches).
- **The PDF cover names the package version, and a git commit only when there is one.** It
  printed "peaky (assign v0.6.1) · git <sha>", the version of one module rather than of the
  package, and "git ?" on any install that is not a git checkout. It now prints "peaky
  <version>" and "· git <short sha>" (with "+modified" for uncommitted changes) only from a
  checkout; a run folder's `run_manifest.json` names the code that assigned the run, and a
  report regenerated by other code names both.
- **The Methods text reads the run's own settings.** "amine co-variation r>=0.7" now prints the
  run's `amine_r_min` (the code default is 0.6; a run that did not record it says it shows the
  default); "server isotope-scored matching" now names the scorer the run recorded in the new
  `batch_summary.json` key `scorer` (`local`, the in-process default, or `server` under
  `PEAKY_LOCAL_SCORING=0`), and a run without the key says scoring is in-process by default; the
  cover's trace line prints the stamping window to two decimals (it printed "±9.22777806538331
  ppm") and the median move and per-ion scatter to three significant figures.
- **`peaky report` regenerates a run's report with the run's own batch and dataset names.** It
  titled the report with the reagent label and passed no dataset name, so a report regenerated
  offline lost every reference list the dataset name had unlocked (on the TOF run folder: the
  terpene-oxidation list and its page section). The batch and dataset names now come from the
  run folder's `run_manifest.json`; `--batch` keeps precedence and a new `--dataset` flag
  overrides the dataset.
- **A run whose files never calibrated says once that its evidence levels were not assessed.**
  On sparse Orbitrap tables (an iodide and an NO+ batch: 2-9 isotope-backed core rows per file
  against the calibration's 20) no file calibrates the degeneracy window, so every pair reads
  "no level · no file of the source is calibrated" (190 of 190 and 169 of 169 pooled pairs) and
  every claim tentative, with no word of it above the row level.
  `evidence.levels_not_assessed_reason` recognises the state; `assign_batch` records it as
  `batch_summary.json['levels_not_assessed_reason']` (null otherwise) and logs one console
  WARNING; the PDF cover and Evidence levels page print the sentence (read off the merged rows
  for a run made before the key), and a single-sample workbook prints it on its Summary sheet.
  The Claims and Evidence levels pages now give each no-level row the reason its evidence names:
  on those batches they said all 188 and 165 rows were "a batch-level re-read" (a merged reading
  no pooled pair holds), which none was. No level or tier changes.
- **A foreign peak on a labelled reading's 14N impurity line is present, not 'too low'.** A
  reading whose ion carries the 15N label (`^N`) predicts the labelled reagent's 14N impurity
  line at -0.997 Da (~2 % of M0 per label). Only the engine's own twin or child (or the M0 of a
  reading the levels already refuted) matches it, and an occupied peak at >= half the impurity
  level counted as present, but a free peak the engine had left unexplained -- at that exact m/z
  sits the same neutral's 14N nitrate cluster, which can sit far above the impurity level -- was
  read as the line 'too low' whatever its height, so a correct 15N-nitrate cluster was refuted
  by its own isotope lines (5b). Any other peak there at >= half the impurity level now leaves
  the line present (tested, neither bad nor matched; no positive credit); below half it is still
  too low (`levels.lines.eval_candidate`; the reference `scripts/level_ledger.py` shares it).
  Re-levelled offline, a labelled-nitrate Orbitrap batch: at the pooled batch level
  (`tables/evidence_levels.csv`) exactly one pair moves, C10H18O4 [M+^NO3]- 5b -> 4a (tentative
  -> neutral; 1902 pairs 8/162/258/476/998 -> 8/163/258/476/997); levelled per file (the
  per-file ledgers, and the levels of a single-file `peaky assign`), 20 readings of five
  C10H18Ox [M+^NO3]- pairs (x = 2, 4-7) move 5b -> 5a in 11 of 12 files, their claim stays
  tentative, and 581 more readings change only their evidence/tag text. A uronium batch and the
  level fixtures do not move, and no tier moves. docs/EVIDENCE_LEVELS.md 5.3.
- **The time-series clustering floors follow a low batch noise edge down, so a TOF batch gets
  its families.** The cluster figures gated channels on absolute median floors -- 200 cps for an
  assigned ion channel, 50 cps for an unassigned bin -- and started every panel's log axis at 50
  cps. On a counting TOF (edge ~0.5-1 cps) few channels cleared them: on a bromide/nitrate TOF
  batch only 10 assigned channels and 16 unassigned bins, giving 3 families (2 of them reagent
  ions with their ringing satellites) and no unassigned cluster. The floors are now 3.33x
  (assigned) and 0.83x (unassigned) the batch's typical detection edge (`batch_summary.json`
  `noise_edge_batch_cps`), capped at the old 200 / 50 cps: the edge only lowers them, so an
  Orbitrap batch whose edge sits at or above ~60 cps keeps its floors and its figures, and a run
  directory without the key keeps 200 / 50 cps. With floors at a TOF's scale a fixed 50 cps axis
  bottom would draw few-cps families as empty panels, so the panel axes bottom out at the
  unassigned floor. Because an edge can sit far below the practical detection level (e.g. a
  batch exported in sub-unit heights), at most `top_n` (400) unassigned bins join the unified
  clustering and at most 400 varying leftover bins are clustered, the brightest by median;
  `clusters_summary.json` counts the qualifying bins moved to the leftover path
  (`n_union_over_cap`) and the varying bins not drawn (`n_varying_over_cap`, flagged `over_cap`
  in `tables/clusters_unassigned_<tag>.csv`) -- the two counts overlap. The summary's gates
  record both floors, the edge and their source (`floor_source`); the PDF prints sub-cps floors
  to 3 significant figures (they printed as "0 cps") and lists the bins the cap left out, so its
  unexplained funnel adds up; the cluster CSVs write `median_cps` to 3 significant figures below
  100 cps. New `cluster_batch` parameters: `unassigned_floor`, `noise_edge_batch_cps`,
  `floor_x_edge`, `unassigned_floor_x_edge`, `top_n` (`floor` still pins the assigned floor).
  Measured by replaying the clustering stage on copies of finished runs: five Orbitrap batches
  with edges of 61-758 cps give the same families, figures and tables as before (apart from the
  new `over_cap` column and the family names below); an EasyIC Orbitrap batch (edge 35 cps,
  floors 117 / 29 cps) gates 426 unassigned bins instead of 232, with the same 1 family and 5
  pages; the bromide/nitrate TOF 3 -> 64 families (16 -> 497 channels), 0 -> 9 unassigned
  clusters, 4 -> 33 pages at the edge the batch run now records (70 families, 546 channels, 35
  pages at the run's older recorded edge); a low-resolution nitrate TOF 0 -> 44 families, 0 ->
  14 unassigned clusters, 2 -> 33 pages (uncapped: 137 clusters, 109 pages).
- **A co-varying family is named by an Assigned member when it has one.** The `co-varies with X`
  label took the brightest member with a formula whatever its tier, so a family holding Assigned
  readings was often named by a Candidate one (labelled-nitrate Orbitrap batch: 16 of 39 labels
  named a non-Assigned member, 8 of them with an Assigned member in the family). Members now
  rank Assigned first, then by median (`clustering.family_label`); families and their members do
  not change. Labels on a non-Assigned member: labelled nitrate 16 -> 8 of 39, uronium 5 -> 1 of
  14, iodide 2 -> 0 of 13, bromide/nitrate TOF 31 -> 16 of 64 (41 -> 20 of 70 at the run's older
  recorded edge), a low-resolution nitrate TOF 27 -> 21 of 44 -- each one left in a family with
  no Assigned member.
- **`scripts/scorecard.py`: every decoy arm runs at its file's control calibration.** An arm
  calibrated on its own commits, which are wrong readings by construction; where that backbone
  was too small to calibrate (every wrong-adducts arm on a TOF batch, a -6 ppm shifted arm on
  the uronium Orbitrap batch: 16 rows, 20 needed) the arm ran with the mass z-test and the
  degeneracy audit off and kept every mass fit, bounding an engine no real file runs (that arm
  Assigned 32 rows, 21 of them certified formulas; at the control's calibration 13; the
  wrong-adducts arm of the bromide/nitrate TOF batch's brightest file Assigned 87 rows against
  the control's 58, at the control's calibration 42 -- still 72 % of the control, 39 of them new
  ions: an open engine finding on the TOF, not a resolved artefact). Now `passes.calibrate` and
  `tiers._calibrate` take the control arm's ledger for the length of each arm's engine run
  (`inherited_calibration`); `decoy.calibration`, the decoy manifest and the board row
  (`decoy_calibration`) say what the arms ran at.
- **`scripts/scorecard.py`: the wrong-adducts arm counts new ions beside readings, and never
  calls a run's own channel wrong.** Most of the arm's Assigned rows only re-split an ion the
  run already reads (X [M+NH4]+ is the ion of X+NH3 [M+H]+): on the uronium Orbitrap batch's
  brightest file the arm Assigns 343 rows, 85.1 % of the control's 403 Assigned; 334 of them
  carry the ion composition of the control's M0 reading on the same peak (any tier: for 119 of
  them the control holds that reading only below Assigned, and 218 of the 343 sit on a peak the
  control Assigned); 9 are new ions (2.2 %). On the labelled-nitrate batch's brightest file the
  arm Assigns 22 (6.6 %), 4 of them re-splits: 18 new ions = 5.4 %. `decoy.adducts` now carries
  `assigned_same_ion`, `assigned_new_ion`, `new_ion_rate` and `same_ion_share` beside the
  reading-level rate (board `decoy_adducts_new_ion_rate`). The wrong set leaves out every
  channel the run itself reads (its profile's adducts, every adduct its ledgers commit, a side
  channel it opened) -- an iodide run's `[M+I]-` was declared wrong -- and with nothing left the
  arm does not run.
- **`scripts/scorecard.py`: the roster block names its scale, counts neutral-or-better, and its
  presence test sees only the formula's own line.** M2 looked for a roster line within a flat 6
  ppm (25 sigma on an Orbitrap), took the nearest stamped line in any share of the spectra,
  counted another ion's isotope satellite or a reagent line as a sighting, and called another
  split of the same ion composition a misread. Now the window is 4 x the run's measured mass
  sigma (1 ppm at least, the tolerance at most), a line counts in >= 20 % of the spectra stamped
  or not, and of the lines that pass the best-read one stands for the formula; an isotope
  satellite of another ion, or a reagent line of another composition, is no sighting, while a
  reagent line of the expected ion's own composition is (the reagent's reference ions -- its
  ion, its water clusters -- are read as themselves there); a same-composition split is
  `same ion`. Measured on the labelled-nitrate and uronium Orbitrap batches and the
  bromide/nitrate TOF batch (59 roster formulas): present 33 / 34 / 35 -> 28 / 30 / 26, misread
  9 / 2 / 11 -> 1 / 0 / 2. The roster claims carry `neutral_or_better` (3c + 4a, per line read:
  the claim of the line M2 picked) beside `identified` (a class list never reaches 3c; board
  `roster_neutral_or_better`, a tracked metric and an acceptance criterion), the card counts
  every M2 status for every source, and the M2 block and the board row name their level scale
  (`scale`) and presence test (`roster_test`).
- **The signal-to-noise the score reads is judged before it is believed.** Three
  terms of the v2 fit are set by a peak's `signal_to_noise`: whether an ABSENT predicted
  line is charged (rel x SNR_base >= k_detect), the intensity tolerance of a matched line
  and the centroiding term of its mass width. The column the server sends was taken at its
  word, and on the bromide/nitrate TOF it is not a signal-to-noise at all: over a file's
  ~1500-2600 picked peaks it does not track height (Spearman -0.07..0.17 in 28/28 files; a
  478-count peak carries 1.1, a 2-count peak 12) where every Orbitrap file gives 0.99-1.00
  with an implied noise that is flat within a file (~19 cps on the uronium files). Read as an
  SNR it excused every missing line of a bright ion (no 81Br line of a bromide cluster was
  ever charged: 89 Assigned [M+Br]- rows had no 81Br child hung under them) and charged dim
  ions for lines they could never show. Now `scoring_for_sample` judges the
  column once per sample (`local_scoring.assess_snr`: Spearman of height vs the column over
  the file's peaks, >= 0.5 is a signal-to-noise; fewer than 30 peaks are not judged) and
  records the verdict in the scoring snapshot (`snr_source` server / none /
  poisson_fallback, `snr_spearman`, `snr_n`, `snr_edge`; a stand-in judges its own table);
  where the column fails, the local scorer reads the counting-statistics SNR of an
  ion-counting detector, h / sqrt(h + edge^2) (the peak's Poisson noise in quadrature with
  the picker's detection edge, the file's 1st-percentile height). The heights of a TOF file
  are per-file averages, so the true ion counts are higher and this SNR is a conservative
  lower bound: a matched line's ratio tolerance is at least its Poisson scatter, and an absent
  line is charged only where even this bound says it was within reach (an absent 81Br line
  from ~10 cps at a 0.74 cps edge; a 13C line only on bright ions). The run log and each
  file's stats say so (`snr_source`). Offline replica on a bromide/nitrate TOF validation run (28 files, 10 309
  readings; the server column reproduces the ledger scores: median and 95th-percentile
  difference 0, 50 rows differ by more than 0.01): 155 of 1622 per-file Assigned rows score
  under the Good bar with the fallback, 107 of them from above it (58 [M+Br]-, 30
  [M+HBr+Br]-, 16 [M+NO3]-: the 81Br line absent or off); the per-row median change is
  +0.0006; every TRUE reading of the run's frozen truth set keeps at least half of its files (one
  pair exactly half). The Orbitrap runs are untouched (their column passes). The reference-
  list rescue (pass 8), which stamps tiers after the tier pass, honours the floor below; the
  network scorer (`PEAKY_LOCAL_SCORING=0`) still reads the server column, whatever the
  snapshot says.
- **A counting-detector floor for the TOF tier.** On a TOF an M0 under 3x (the scorer's
  own `k_detect`) the batch's typical detection edge -- the median of its files' own
  1st-percentile heights, which `assign_batch` now measures once per batch
  (`PassConfig.noise_edge_batch_cps`, `batch_summary.noise_edge_batch_cps`) -- is Candidate
  whatever hangs under it (`tiers.tof_assign_floor`, `TOF_ASSIGN_FLOOR_X_EDGE`; the file's
  own edge on a single-sample run; `PassConfig.instrument_type` from the scoring snapshot
  keys it, so an Orbitrap never sees it). A handful-of-ions centroid has no testable mass and
  no testable isotope line, and the kid or series step that corroborated it is itself
  sub-edge. A file's own edge follows its total ion count: two files of the bromide/nitrate
  TOF batch with a 5x lower count had edges of 0.10-0.13 against the batch's 0.47-0.96; the
  batch carried 466 of its 1622 Assigned M0 rows under 3 counts, 136 of them in those two
  files (of their 188 Assigned rows), among them both silicon FALSE readings of the frozen
  truth set (C10H24N2Si and C11H11N3OSi [M+Br]- at 1.5 and 0.65 counts, 'Good' on a series
  anchor and a sub-count kid). At the batch's floor (2.22 cps on the cached peaks of all 28
  files; 1.70 on the live run's 18 cover files) 331 per-file Assigned rows are under it; every
  TRUE reading of the truth set keeps at least half of its files. The per-file stats carry the
  floor in force (`tof_assign_floor_cps`, None off a TOF) and the class (`instrument_type`);
  a decoy arm of the scorecard takes the run's batch edge (`batch_summary.
  noise_edge_batch_cps`), so it is tiered at the floor the run was. The edge is measured on
  the first per-file stage's files (the cover; on a trace-first run the residual picks); the
  trace sample itself (averaged traces, no class) never sees the floor.
- **The fit scores a mass at the sample's own m/z-dependent centre.** The v2 score
  judged every line against ONE offset per sample (its server matches' median), and the
  pass-1 calibration that could fit the instrument's 1/mz mass trend selected its backbone
  by that same score -- so it saw only rows already near the constant offset, and on the
  15N-nitrate Orbitrap rejected the trend in 12/12 files (all 12 pooled too), leaving the
  bright low-mass acids (C5H8O4 / C6H6O4 / C7H8O3 [M-H]-, +0.7-0.9 ppm at m/z 131-141
  where the instrument centre is +0.7-0.8) at v2 0.50-0.68: Candidate.
  Now (a) the local scorer also reports `ion_score_massfree` (the isotope pattern alone;
  a new ledger column) and takes a per-line `centre`; (b) `calibrate()` fits the trend on
  CHO-CHON rows whose pattern-only score is Good AND that carry an observed isotope line
  (an untested pattern -- a dim O-rich coincidence with every satellite below detection --
  scores ~1 and sat ~0.4 ppm off the trend above m/z 400); (c) once a trend is accepted
  `assign.run` re-runs the file from pass 0 with every line judged at the trend's centre
  at its own m/z (`PassConfig.score_at_trend`, default on) -- again while the re-run's
  own calibration moves the trend by more than 0.05 ppm anywhere (at most twice), so the
  file ends scored at the trend its gates use -- and records the trend in the sample's
  `pattern_scoring` snapshot (`mu_source: "trend"`; a batch carries it back from each
  worker), which a decoy arm inherits. The network scorer (`PEAKY_LOCAL_SCORING=0`)
  judges one offset: there nothing re-runs. Single-file check (passes 0-1, three
  labelled-nitrate files): the first fit (b 0.16-0.21 mDa, coverage from m/z 139-157)
  is refined by the re-run (b 0.207-0.218, coverage from m/z 131), within the pre-0.9.0
  engine's per-file fits (0.16-0.22).
- **"unique formula in the calibrated window" needs the degeneracy audit.** On an
  uncalibrated file the audit is skipped and stamps nothing, yet a row with no stored
  rival still read the unique-window text (the mixed TOF: 59 of 67 such per-file gains).
  It now reads "no rival formula in the search window (degeneracy not measured: file
  uncalibrated)". The tier is unchanged; the evidence levels never read the text.
- **The reagent halogen comes from the declared channels.** The pair facts and the merge
  vote's class named it from the commonest committed cluster adduct; on the mixed Br-/NO3- TOF
  that count flipped (3907 [M+NO3]- : 3847 [M+Br]- per-file M0) and switched the
  reagent-81Br rule (`reagent_only_iso`) off for the whole run. `evidence.channel_halogen` reads the run's
  declared channels (`assign.run`, before opportunistic ones) and the batch profile's
  (`assign_batch`); the count remains the fallback where no channels are known.

### Added

- **A TOF-class batch flags the readings that rest on mass alone (`mass_only`), and never demotes
  them.** On a TOF the formula grid saturates with m/z: a shifted-mass decoy of a bromide/nitrate
  TOF batch, pooled over seven files, was Assigned 21 times below m/z 350 against 292 for the real
  spectra, but 234 times at or above it against 122, and a lower-resolution nitrate TOF showed the
  decoy at the real level from m/z 350 up in one decoy arm and from about m/z 450 up in another;
  below that, too, most TOF readings show no isotope line of their own. The merged ledger now
  carries `mass_only` (bool) and `mass_only_reason` on every Assigned row of a TOF-class run
  (`assignment/mass_only.py`): `True` when no file that holds the reading at tier Assigned shows an
  attached isotope child of its M0 at its exact spacing and 0.5-2x its expected height that
  measures an element the neutral itself supplies (the 13C line of an organic neutral; 37Cl / 81Br
  / 34S / 29Si / 30Si of a neutral carrying the element -- the reagent's own 81Br twin never counts;
  the evidence scale's per-file line test), pass-0 known species exempt. On a run whose reagent
  channels carry a halogen, a line of that halogen counts only when the ion holds more of it than
  one reagent channel puts on an ion (two, by `[M+HBr+Br]-`): `C8H6BrNO4 [M+NO3]-` and
  `C8H6N2O7 [M+Br]-` are one ion, so their 81Br line keeps neither unflagged, whichever label the
  engine picked. Only attached lines count: a peak at the right spacing that the scorer did not
  attach is not seen. The reason says the reading rests on mass alone below `PassConfig.tof_flag_mz`
  (`--tof-flag-mz` on `peaky batch`, `pool` and `assign`, default 350) and that a TOF's formula
  space is saturated at or above it. `False` is not support at or above the threshold: there even a
  present line is weak (a shifted spectrum keeps real isotope spacings), and on the bromide/nitrate
  TOF's seven-file decoy arms the line test left 58 shifted-decoy readings at or above m/z 350
  unflagged against 12 real ones; below m/z 350 it flagged all 21 decoy readings. Candidate rows
  and every row of an Orbitrap-class run keep the columns empty. `batch_summary.json['tof_flag']`
  records the class, the threshold and the Assigned / flagged counts either side of it (also under
  the manifest's counts); the PDF Findings page says them in one sentence, adds that an unmarked
  reading at or above the threshold is not supported either, and marks flagged species with a
  dagger in its species lists and the appendix; a single-sample workbook shows the two columns on
  its Assigned sheet and a *TOF mass-only flag* Summary section; the scorecard's element census
  counts them (board keys `census_mass_only`, `census_mass_only_split`, appended). Tier, evidence
  level and claim are untouched: re-stamped offline on copies of a bromide/nitrate TOF batch and a
  low-resolution nitrate TOF batch, every original merged column stayed byte-identical while the
  flag marked 261 of 355 Assigned readings (164 of 222 below m/z 350, 97 of 133 at or above; 31
  known species exempt) and 250 of 282 (176 of 193, 74 of 89); two Orbitrap batches got empty
  columns. Of the bromide/nitrate TOF batch's 34 true readings 8 carry the flag (every true reading
  of that batch sits below m/z 350): four small bromide adducts whose only attached line is the
  reagent's 81Br (two of them show an in-band 13C peak the scorer did not attach), and four nitrate
  clusters of oxidation products without an attached in-band 13C line. The flag says what a reading
  rests on, not that it is wrong. README, docs/OUTPUTS.md, docs/MERGE.md, docs/QC_AND_REPORT.md and
  docs/SCORECARD.md.
- **`peaky publish` leads its summary with the rows peaky holds Candidate that Mascope will show
  as `assigned`.** Mascope's tier column, tier strip, tier filter and roll-ups read the tier it
  derives from fit x plausibility, not peaky's; the dry run printed only the total disagreement.
  `publish.build_rows` now counts `candidate_shown_assigned` (a Candidate that Mascope's banding
  calls `assigned`, not every disagreement), and the summary's first line gives that count and
  says where peaky's verdict is read (the `engine tier` column, the `tier_disagrees` filter).
  Summed over files: 4246, 2129 and 9166 such rows (against 5081, 2155 and 9560 disagreements)
  on a labelled-nitrate Orbitrap batch, a uronium Orbitrap batch and a bromide/nitrate TOF
  batch.
- **README: a TOF caveat.** On TOF data the evidence levels of 0.10.0 are not assessed (`NA`)
  and the tier rests on mass and isotope evidence. Where the formula space is crowded (at higher
  m/z, and at any m/z on a low-resolution TOF) mass alone cannot separate formulas, so an
  Assigned reading without isotope support is to be read as mass-only. Isotope support is the
  line the ion's formula demands (reagent atoms included) at the predicted ratio; an
  isotopologue row in the ledger is not support by itself, and at higher m/z on a TOF even a
  present line is weak evidence.
- **README: a known limit for very bright Orbitrap ions.** On a high-intensity Orbitrap the
  brightest ions can sit about +0.6 to +1.0 ppm off their formula's mass while their own isotope
  lines sit on centre; their pattern score then falls low enough that 0.10.0 commits no reading
  for them.
- **`scripts/scorecard.py`: a populated-defect ppm-shift decoy arm.** The 0.35 Da shift arm
  moves every line below ~m/z 350 into the empty mass-defect gap where no CHNOS formula sits, so
  on an Orbitrap the engine proposes nothing there, no tier gate is tested and the arm reads 0 %
  whatever the tiers do (on the uronium Orbitrap batch's brightest file: 2 M0 rows, none
  Assigned, against the control's 700 / 403 Assigned). The new arms scale every m/z by (1 + k x
  1e-6), default k = +9 and -9 ppm (`--decoy-ppm`; `none` for none): outside the file's match
  window, inside the populated band where the formula grid is dense, so wrong formulas are
  proposed and the mass, degeneracy and pattern gates are exercised (a shift keeps every isotope
  and label spacing, so no shift decoy tests the label / isotope vetoes). A shift inside the
  window (the wider of the grid's 3 ppm and the window the file is scored at: 5 ppm on an
  Orbitrap, 15 ppm on a TOF) is skipped and says why. Each arm is rated against its files'
  control; pooled, against the control counted once per arm. Every arm now reports its Assigned
  rate below and at or above m/z 350 and per 50-Da bin (`decoy.bins`); the card leads the decoy
  section with the headline below m/z 350 (`decoy.headline`: the ppm arms when they ran, else
  the 0.35 Da arm, labelled blind below ~350 on an Orbitrap and kept for continuity), naming the
  calibration the arms actually ran at and the M0 rows the arm committed below 350 against the
  control's; new board-row keys (`decoy_ppm_*`, `decoy_headline_lt_350_rate`,
  `decoy_headline_arm`, `decoy_orbitrap`) and two acceptance criteria (the ppm arms' identified
  rate beside their own Assigned rate; the headline, Assigned already, beside no older metric).
  The board's lead claims table reads its decoy column from the headline arm (the ppm arms named
  with their shifts), and an Orbitrap row's 0.35 Da number below 350 is marked blind there, on
  the board and in the acceptance block. `--decoy shift` runs both kinds of shift arm,
  `--decoy ppm` the ppm arms only, `--decoy both` every arm. On that file the control reproduces
  the run's per-file ledger (696 of 696 common M0 rows, same reading and tier) and the ppm arms
  Assign 6 (+9 ppm) and 9 (-9 ppm): 15 of 806 = 1.9 %, below m/z 350 12 of 790 = 1.5 %; over the
  batch's two brightest files 33 of 1568 = 2.1 % (below 350 1.7 %, at or above 7 of 34). On the
  labelled-nitrate Orbitrap batch's brightest file (control 331 Assigned, 790 of 809 common M0
  rows as the run read them) the ppm arms Assign 21 and 30: 51 of 662 = 7.7 %, below m/z 350 48
  of 660 = 7.3 %, where the 0.35 Da arm Assigns none below 350.
- **The evidence scale of peaky 0.10.0.** Every committed formula carries, beside its tier, an
  evidence level that says what the evidence behind it is worth (`docs/EVIDENCE_LEVELS.md`, the
  contract; `peaky/assignment/levels/`, the machinery; `peaky.assignment.evidence`, the entry
  points). A CIMS-adapted Schymanski scale built on one rule: a level-3 unlock must be evidence
  measured to carry formula-specific information, and everything else is a tag printed with its
  measured base rate.
  - **Levels:** `3c` (ion established, the neutral / adduct split pinned, and a NAMED context-list
    entry names the neutral), `4a` (pinned + a positive fact: an own in-band isotope line of an
    element the neutral contains, the 15N label, or an NH4 adduct tracking its parent), `4b` (the
    ion only: the split open, pinned without a positive fact, or an ion-only channel), `5a` (a
    competitor ion left in the calibrated window), `5b` (rejected, or nothing could be tested);
    the buckets `reagent` (reagent ions and clusters) and `NA` (not assessed); 1 and 2 defined and
    never assigned. Each pooled `(neutral_formula, adduct)` pair takes the first outcome that
    applies: reagent, 5b, 5a, 4b (ion-only), 3c, 4a, 4b.
  - **Claims:** `identified` (3c), `neutral` (4a), `ion` (4b), `tentative` (5a, 5b, no level), with
    the buckets `reagent` and `not assessed` reported beside them (`evidence.CLAIM_KEYS`).
  - **The steps:** step 0 sorts out reagent ions and rejections (`iso_veto`, `label_veto`,
    `lowconf`, an implausible-chemistry below-assignability setter, the reading's own isotope
    lines); step 1 enumerates every ion of the run's space in the mu ± 3 sigma window and excludes
    competitors by isotope-line tests (a), (b), (c), (k) and CH2 / CF2 series exclusion; step 2
    asks whether the split is pinned over the run's adducts with the side channels locked
    (`evidence.SIDE_CHANNELS_LOCKED`, the single switch; `evidence.UNLOCKED`, the sweep hook), by
    the 15N label or by being the only plausible decomposition, with the engine's amine gate and
    the NH4 admissibility rule deciding `[M+NH4]+` readings on a uronium run and the reagent-isobar
    window rule keeping the X+reagent isobar live; steps 3-4 read 3c / 4a / 4b off the facts.
  - **Tags, never levels:** two routes, other-source partners, CH2 / CF2 ladders, class lists, the
    locked side channels that would open a split, window-only pins, the amine gate's decisions, a
    tentative lead (on every level), ties and series exclusions.
  - **Instrument class:** assessed only with a width model resolving >= 50 000 at m/z 200; a
    TOF-class or class-less source reads `NA` before any fact work.
  - **Outputs:** eight columns on every committed M0 row of the per-file and merged ledgers --
    `evidence_level`, `evidence` (one line: the level, the decisive facts, the tags),
    `would_lift`, `competitors_left`, `tags`, `context`, `context_source`, `claim`.
    `tables/evidence_levels.csv` (one row per pooled pair, every step fact);
    `batch_summary.json` `evidence_levels` (`scale`, `instrument`, `pooled` / `merged` /
    `per_stage` over levels and buckets, `n_pairs` (pooled pairs), `n_unstamped` (merged rows
    without a pooled pair), `side_channels_locked`, `unlocked`, `n_corroborate` (the vote's
    cross-set size), `cross_source` (the `--corroborate` paths), `partners`, `amine_r_min`, the
    batch checks' funnels), `claims` over the six keys, `reflists_context`
    (which keyword in which name activated each reference list; `reflists.activate` records it)
    and `amine_r_min`. `NA` is a literal token: read `claim`, or pass `keep_default_na=False`.
    The single-sample workbook's **By evidence level** sheet and the PDF's **Evidence levels**
    page show the levels, and `publish` carries the eight columns in the engine provenance.
  - **Where it runs:** per file in the `evidence` stage of `assign.run` (the file alone, every
    file-count minimum 1, no time series; the degeneracy stage now persists its calibration as
    `stats["degeneracy_cal"]` for the window); pooled in `assign_batch.run` over the per-file
    ledgers re-read from disk in sorted order (every minimum 3, with the stamped time series, the
    merged ledger and the batch checks) and stamped on the merged ledger by pair; post hoc by
    `scripts/level_ledger.py` with its own independently written decision layer. A merged row no
    pooled pair holds reads `no pooled pair: a batch-level re-read`; an uncalibrated file
    levelled alone gets no level and says why, and so does every pooled pair of a batch none of
    whose files is calibrated (no run window). A lone ledger CSV levelled by the script with
    `--resolving-power` and `--reagent` is levelled as the per-file stage of a single-sample
    `peaky assign` (the profile's context and the reference lists it activates).
  - **`--corroborate SOURCE`** (new in this release, on `peaky assign` and `peaky batch`,
    repeatable): a run directory, an out directory holding one run, or a ledger CSV of the other
    reagent channel or the other instrument on the same air. It feeds the merge vote's class and,
    from an Orbitrap-class run directory, the other-source partner tag (a TOF-class or class-less
    run directory, or a ledger CSV, feeds the vote only, logged). A partner never unlocks a
    level, but as a route it can anchor the step-1 series exclusion, which can lift a pair out
    of 5a. A run directory none of whose files is calibrated, or whose reagent profile or
    context this process does not know (a run made under a `--reagent-config` profile), gives
    no partners (logged with the reason; the batch does not stop on it). On single-sample
    `peaky assign` it is accepted, logged and ignored.
  - **The merge vote keeps its own class.** The vote ranks a cluster's ions by a private class
    (`evidence.vote_classes`: neutral backed / formula confirmed / unconfirmed), computed by the
    decision the vote has always read (the pre-scale decision, kept frozen in `evidence.py` and in
    the new `scripts/level_ledger.py`, with the new `peaky/data/isomer_space.csv` and the
    decision's golden sets in the new `tests/fixtures/levels/`), so the scale moves no
    assignment. The vote note in `tier_reason` and `tables/jitter.csv` (`vote_class`, 0 / 1 /
    2) print the class, never a level.
    The class is computed in the batch's parent with the reagent halogen the file's own run read
    from its declared channels (carried back in the file's stats, `per_file[i].reagent_halogen`);
    the pooled pair facts read the batch profile's (`batch_summary["reagent_halogen"]`), which a
    post-hoc re-level reads back.
  - **Never written:** the development builds' `evidence_axes`, `level_reason` and
    `n_plausible_structures` columns; a ledger that carries them is read as levelled on an older
    scale (every letter no level, its claim tentative) and the outputs say so.
  - **Validated:** the in-core scale reproduces a reference implementation level for level and on
    every text field on a labelled-nitrate Orbitrap run (1 850 pairs) and a uronium Orbitrap run
    (1 161 pairs) and all twelve of their decoy tables; the in-run pooled levels equal a post-hoc
    re-level of the same run directory; the vote class equals the stored class on every M0 row of
    three regression runs (26 278 rows). Known limits (the lock holds most 4a height on a
    labelled-nitrate run, the urea isobar holds most 4b height on a uronium run, the lead / list
    circularity, the run-level family union) are listed in the spec's section 12. The per-file
    stage costs about 5-20 s per Orbitrap file.

- **A halogen lock answers a tentative lead (rule H).** A lead is unsupported,
  not contradicted -- a speculative residual fit, a reference-list match too dim to
  confirm, a commit outside the element budget. A fourth batch check,
  `H` in `batch/iso_checks.py`, now writes a POSITIVE fact per pooled pair whose ion
  carries Cl or Br: a `lock` where the stamped series shows the line at the exact
  37Cl - 35Cl / 81Br - 79Br spacing (1 ppm) in >= 60 % of >= 20 M0 spectra, co-varying
  (r(log area) >= 0.8), at 0.65-1.45 x the ion's count x 0.3198 / 0.9728, and the M0
  not itself the heavy line of a lighter one; from m/z ~206, where a 30Si line (0.206
  mDa below 37Cl) can sit inside the 1 ppm window, a Cl lock is refused (`si_rich`)
  where the ion's M+1 region shows the 29Si line a Si-rich ion making the partner from
  30Si must carry (the 2026-09-28 decision, "the 29Si line decides": n = ratio / 0.0335
  silicons, 29Si n x 0.0508 at +0.99957 Da; where the width model parts it from 13C the
  line itself at >= half its expected area, present and co-varying like the partner
  (where no such line is present, the +1 region decides: the peak picker may not have
  parted the two, `unparted`); else the +1 region -- every peak from 29Si to 13C --
  present and co-varying with the M0 like the partner (r(log region area, log M0 area)
  >= 0.8) and sitting, area-weighted and the median over the spectra, at least half-way
  from the reading's own +1 position toward the blend a Si reading implies -- the
  position decides, no height criterion (the 2026-09-29 decision) -- and a reading that
  itself carries 1-2 Si is also refused on reading >= half that 29Si area above its own
  +1 line, since its own 29Si pulls the half-way mark toward 29Si (the Si-reading
  guard); 81Br needs no test; the 30Si spacing is AME2020's 1.9968436, so the test
  starts at m/z 206.3). The position and not the height: a peak picker reporting a
  blend at its apex keeps its position toward 29Si while its area comes out short
  (72-84 % on the regression batches' siloxanes), and rule C, which a height test leans
  on for carbon-rich readings, reads no ion too dim for its 13C line -- the excess test
  built first (excess AND position) let dim siloxane misreads lock unrefuted at any m/z
  from 206.3 (48 of 52 dim readings of the uronium batch's real D8 / D9 urea clusters
  with the lock gates forced, up to 173 of 263 synthetic Si7-Si12 readings; the
  position test none, bar one Si2 reading the guard refuses). The price: ~1.0-1.4
  refusals per 1000 real Cl ions placed on real +1 regions (0.5-0.9 for the excess
  test), where another ion's line near 29Si merges into a dim ion's +1 region; on a
  TOF-class batch, whose peak list reads a +1 region ~1.3 mDa below the ion's own +1
  position, the position is no silicon signature -- harmless while no TOF Cl lock forms
  above m/z 206.3 (the batch's one TOF lock, C2H3ClO2 [M+NO3]- at m/z 156, sits below
  the silicon test's threshold). The Si-reading guard is an OR (a Si reading is refused
  on the position or its excess; as an AND it would reopen the Si2 corner: 393 of 852
  synthetic blended cases, the dim Si1 / Si2 readings among them, no longer refused),
  and it asks no position, so it can refuse a real Si1-2 Cl reading on any excess in its
  +1 region, a neighbour's line at the 13C position included (0 / 0 / 1 of the 30 / 12
  / 37 real Si1-2 ions of the regression batches, forced blended).
  Never on an ion with Si >= 3 or both halogens, and
  never on a halogen the batch's reagent could have put there: a line counts only where
  the ion carries more of it than one reagent ion supplies (the batch's reagent
  decides, not the adduct label: HBr [M+^NO3]- locks on the labelled-nitrate batch,
  HBr [M+NO3]- would not on a bromide one). On the pooled batch a locked pair whose
  lead rows were all set by a setter the lock answers -- the three speculative-residual
  reasons, the dim reference-list rescue, and the element budget only where the locked
  halogen is the neutral's sole violation (`budget_ok`, the CF2 exemption's
  construction) -- and none is below assignability is lifted: the pooled pair facts
  read its lead False and record the lift (`lead_lift`, `lock_note` in
  `tables/evidence_levels.csv`), so the evidence scale prints no `lead` tag on it; no
  step of the scale reads the lift, the isotope-check vetoes and rule K outrank it, and the
  per-file ledgers, the tier and the vote never see it. `tables/iso_checks.csv` gains
  the `H` rows and their columns
  (`lock`, `element`, `n_halogen`, `ratio_lo` / `ratio_hi`, `heavy_cl` / `heavy_br`,
  `budget_ok` / `budget_why`, and the silicon test's `si_n`, `si29_expected`,
  `si29_seen`, `si29_mode`), `batch_summary.json` the H funnel and `locked_pairs`. On
  the regression batches (one variable against the previous trunk run; the runs equal
  the offline replay row for row, their tables' C / REQ / HIGH rows byte for byte):
  the labelled-nitrate Orbitrap locks 16 pairs and lifts 4 -- three
  chlorinated acids (C6H9ClO3, C7H11ClO5, C6H10Cl2O4 [M-H]-, series gap-fills whose
  37Cl line and its count are the only evidence against their 15N-nitrate twins with
  one Cl fewer, 35Cl + 4 H - 2 C being 15N within 0.044 mDa) and HBr [M+^NO3]-; the
  uronium Orbitrap locks 1 and lifts it (C7H11ClO2 [M+(CH4N2O)H]+, Cl its only budget
  violation); the bromide / nitrate TOF locks 1 and lifts none
  (its bromide reagent could have put the Br in 659 of its ions; at 1 ppm rule H is
  Orbitrap-only in practice). The silicon test reads the four Cl locks above m/z
  206.3 (C7H11ClO5, C6H10Cl2O4, C10H19ClO3 [M-H]-, the uronium urea cluster) and finds no
  29Si line on any: their +1 region sits at their own 13C position, 1.5-1.8 mDa short of
  the half-way mark, and the tables are identical under the excess and the position
  test. No uronium siloxane can form a Cl lock at all (none passes the one-Cl gates at 1
  ppm). Handed their M+2 lines as Cl partners (taken within 3 ppm where 1 ppm finds them
  in < 60 % of the spectra: Si10 24 %, Si11 0 % at the 30Si spacing) and read as every
  CHNOS(+Si <= 2)+Cl formula within 1 ppm, the position test refuses 115 of 224 cases,
  rule C refutes 48 more, and the other 61 have a +1 region the gates cannot read (the
  excess test: 2 refused, 150 left to rule C, 72 through). Over the full series rule C
  refutes every one of the 37 Cl1 / Cl2 readings (23 one-Cl) of the D5, Si10 and Si11
  urea clusters within 1 ppm, and Si12's 19 (11); in the dim half it is untestable on
  the D5 urea cluster's 3, 2 of Si10's and all 19 of Si12's. The D7 urea cluster's
  readings are rule-C-untestable, and only the lock's 1 ppm gate stops that cluster. On
  the Orbitrap batches' real Si-free ions, forced blended with a one-Cl partner, the
  position test fires on 0 and 1 as the excess test did -- the co-variation gate's work
  (37 -> 1 from m/z 206.3 for the excess test, 23 -> 0 and 14 -> 1; the first count's
  38th fire left with the threshold move) -- and on the TOF on 24 (the excess test 17;
  the seven more Si-free ions whose +1 region sits 1.4-2.6 mDa below their own +1
  position, 1.2-2.1 mDa above 29Si). `tests/test_halogen_lock_*.py`.

- **Isotope checks test what a formula claims about its own isotope lines.**
  The per-file isotope test only asks whether a child it found sits in the band; three
  batch checks (`batch/iso_checks.py`, on the stamped batch series) ask what the
  formula claims and refute it -- the pair reads 5b (`iso_veto`) -- where the series
  says otherwise: **rule C**
  (Orbitrap-class batches: the 13C line's area and height both read a carbon count the
  formula misses by more than max(1.5, 0.25 C, 3 se); not read where 13C makes under
  half the +1 line, as on a Si-rich ion), **REQ** (a heavy line the formula requires
  -- 81Br, 37Cl, their Br2 / Cl2 patterns, 34S, 29Si / 30Si -- absent in >= 80 % of >=
  3 spectra where it would clear 3x the height gate, judged at the height this batch
  shows that element's lines; a TOF only when absent at the stamp window AND 20 ppm)
  and **HIGH** (a co-varying heavy line >= 3x the formula's count-aware M+2 and >=
  0.2x its M0, guarded against another pair's line, a plain 13C line, a non-isotopic
  +2 alias, a height no envelope reaches, and an element no ion at that mass can carry
  in the number the line implies). The instrument class is read off the batch's width
  model. `tables/iso_checks.csv` holds every test with its numbers and note,
  `batch_summary.json` the funnel (`evidence_levels.iso_checks`), and
  `scripts/level_ledger.py` reads the table from the run directory; rule C's carbon
  count is also the scale's carbon test (c) where it is testable. Batch only, never per
  file; a curated row is not exempt. On the regression batches (one variable against
  the previous trunk run; the runs equal the offline replay row for row; no ion or tier
  moves): the labelled-nitrate Orbitrap refutes 69 merged rows (REQ 63, rule C 7, HIGH
  5, six by both REQ and C): brominated and
  chlorinated readings whose 81Br / 37Cl line is absent in every spectrum where it
  must show, readings whose 13C line counts far fewer carbons than they carry (3.7 for
  10, 5.8 for 22), and aromatic labelled-nitrate readings whose 37Cl line says they
  are chloride adducts of monoterpene products; the uronium batch 3 (a
  C12H14N2O4Si [M+H]+ reading with no 29Si line in any of the 282 spectra
  where it would show, where C13H15N2O3S+ fits the mass at 0.1 ppm against 0.9 and the
  M+2 line sits at the 34S spacing, its urea cluster, and one urea cluster rule C
  refutes); the bromide / nitrate TOF 16 (REQ 11, HIGH 5). No roster species is
  refuted by rule C. `tests/test_iso_checks*.py`.

- **On a labelled-nitrate channel the reagent's two isotopologues arbitrate each
  other's reading (rule K).** A 15N-labelled nitrate reagent sees one neutral X's
  cluster twice, 0.997 Da apart: big as [X+^NO3]- and small as [X+NO3]- (the reagent's
  14N impurity plus ambient 14N nitrate). The batch now tests each line against the
  other on its own stamped time series (`batch/label_twins.py`, profiles labelled `^N`
  that cluster on `[M+^NO3]-`). A committed 14N line TRACKS X's cluster when its
  14N/15N ratio follows the batch's cluster ratio through the run (the per-spectrum
  median over the bright CHO acid clusters committed on `[M+^NO3]-`, the tested pair
  left out: ratio 0.5-2, sd(log) <= 0.25, r >= 0.8 over >= 50 of >= 100 co-detected
  spectra). A tracking line unties the arbiter's tie with the same-ion organonitrate
  [X'-H]- where every file's tie is with that alias alone (`label_untie`, recorded; it
  clears the pooled pair's `tied` fact, so it can remove the `tie` tag, never a level); a
  line tested but noisy,
  or below the cluster ratio (an organonitrate can only add 14N: trifluoroacetic
  acid's cluster runs at the reagent's own impurity, 0.12x), still counts as X's
  cluster; a line above twice the cluster ratio, or whose 15N partner is absent in
  >= 80 % of its spectra, is cluster or organonitrate undecided and reads 5b
  (`label_veto`). In the other direction a
  labelled [Y+^NO3]- reading is refuted (5b) when the 14N twin its reagent must carry,
  (1 - purity) / purity of its height (`ReagentProfile.purity`), is absent from the
  spectra where the batch's own 13C detection curve says it would be seen and the scan
  reached it. Facts of the pooled batch only, never per file (the per-file level, the
  tier and the vote keep the arbiter's tie).
  `tables/label_twins.csv` holds every line's verdict and every reading's test,
  `batch_summary.json` the funnel (`evidence_levels.label_twins`), and
  `scripts/level_ledger.py` reads the table from the run directory. On the labelled-nitrate
  regression batch (one variable against the previous trunk run; the run equals the
  offline replay row for row): of 291 committed 14N lines 14 track, 18 are consistent,
  13 excess, 220 have no 15N partner and 26 are untestable; 8 tied rows untie; 2
  labelled readings are refuted (0 of 42 / 53 expected twin sightings); no merged row
  changes its ion or tier. The uronium and TOF batches are out of scope and do not
  move. `tests/test_label_twins*.py`. The measured 37Cl lock on Cl-free labelled
  readings is left to the isotope checks (a too-high heavy line), not to this rule.

- **A uronium neutral pair, measured on the batch's own time series (rule U).** A
  uronium channel has no acid branch -- the pattern that lets the anion channels say
  "the same neutral, deprotonated and clustered". Its equivalent is the protonated
  and the urea-clustered ion of one neutral, 60.0324 Da apart. A reagent profile can
  now declare such a pair (`ReagentProfile.neutral_pair`; the bundled uronium profile
  declares `([M+H]+, [M+(CH4N2O)H]+)`, every other profile none), and the batch
  measures it on its own stamped time series (`batch/neutral_pairs.py`): the neutral is
  committed under both adducts, carries only C, H and O, both ions sit at exact mass
  (within 2 ppm in at least half the spectra, signed median within 1 ppm), their heights
  co-vary (r >= 0.5 on the log scale), the stamp gives both to this neutral, and
  neither ion's 13C line contradicts the carbon count. The fact (`upair`) is recorded
  per pooled pair; no step of the evidence scale reads it. Batch only, and
  profile-scoped: only a profile that declares a pair is measured.
  `tables/neutral_pairs.csv` records every clause per neutral, and
  `batch_summary.json` the funnel (`evidence_levels.neutral_pairs`). The round-3 design
  also held pairs whose two lines drift apart through the batch's steps, and a
  fragment of a brighter parent; both tests read hand-dated steady states of one
  batch, no batch-generic form reproduced them, and they are not built.
  `tests/test_neutral_pairs.py`. On the uronium regression batch 167 of the 344
  neutrals committed on both adducts hold the pair.

- **The reagent-ion water ladder, measured on the batch's own time series.** A soft-interface
  CIMS carries its reagent ions hydrated -- Br-.(H2O)n, NO3-.(H2O)n, HNO3.NO3-.(H2O)n --
  and how far a ladder reaches moves with the source and the humidity: on the five-day
  bromide/nitrate TOF regression batch it ends at n <= 8 (Br-) and n <= 5 (NO3-) before an
  instrument restart and runs past n = 15 after it, where the rungs were committed as
  C1-C37 organics (C13H12O8 [M-H]- = Br-.(H2O)12, C13H22N2O4 [M+NO3]- = NO3-.(H2O)15). The
  reagent library declared only the first halide rung and no nitrate rung at all. A new
  batch step (`peaky/batch/reagent_water.py`, run once after the vote) looks for
  core.(H2O)n, n = 1..45, of every core the profile declares (`ReagentProfile.water_cores`:
  Br- / Br2-. / Br3- / HNO3.Br- on the bromide profile, NO3- / HNO3.NO3- / (HNO3)2.NO3- /
  NO2- on the nitrate one, the labelled cores on 15N-nitrate, none on the positive
  profiles; `compose()` unions them; a config profile may declare its own) per
  acquisition segment (a gap longer than max(60 min, 5x the median spacing) cuts; a
  segment under 10 spectra joins its neighbour). A rung passes when, in some segment, the core and every
  lower rung are present in >= 50 % of the spectra within the stamping window and the
  rung is >= 3x the presence of its decoy offsets (its 0.02 floor never binds while the
  presence bar is 50 %). A merged analyte row on a passing rung
  leaves the merged ledger as the water cluster it is; the rung becomes a reagent row of
  the batch stamp. `tables/reagent_water.csv` lists the rungs and the readings each
  displaced, `batch_summary.json["merge_gates"]["reagent_water"]` the counts. The
  per-file ledgers are untouched; nothing is tiered or levelled by it. Measured offline
  before the build and reproduced by the run: 114 passing rungs and 70 displaced rows on
  the TOF batch (42 Assigned); the unexplained share of its time-series signal falls from
  16.95 % to 5.75 %, and nothing else in the merged ledger changes. 0 rungs on both
  Orbitrap batches, whose outputs are identical (the labelled-nitrate window starts at m/z 130, above five of its seven cores, and the two
  trimer cores inside it are absent; the uronium profile declares none). Known limits:
  the rungs are measured per segment but stamped and stripped batch-wide, so one Assigned
  row that is a real species before the restart and the water rung after it left with
  the rung; and a halogen rung passes for one isotopologue while its twin fails the decoy
  gate on neighbouring peaks, leaving about 60 merged rows on unstamped rungs.
  `tests/test_reagent_water.py`.

- **Claims in every output -- what a committed formula lets a reader say.** The evidence
  levels say how good the evidence is; a reader of a result table asks something coarser -- may
  this formula be reported as a compound? -- and the tier (print or offer) does not answer it.
  `evidence.claim_class(level)` reads a level as a claim (the scale's entry above), with
  `CLAIMS`, `CLAIM_IDENTIFIED`, `CLAIM_NEUTRAL`, `CLAIM_ION`, `CLAIM_MEANING` and
  `summarize_claims` beside it. `claim` is a column the `evidence` stage writes: on every
  committed M0 row per file (from the file's own level; empty on isotope children, reagent ions
  and unexplained peaks -- only a committed formula makes a claim), on every merged row (from the
  pooled level; a batch-level re-read with no level reads tentative) and in
  `tables/evidence_levels.csv`. The stage summary and its log line carry the tally (`claims`);
  `batch_summary.json['claims']` holds it per merged row, per pooled pair, per stage and per tier
  (an ion-only row under its own `ion-only` key) with `n_unlevelled`; `run_manifest.json` counts
  `merged_claims` beside `merged_tiers`; `peaky assign` and `peaky batch` print the tally; the MCP
  tools return it (`assign_sample` with each top species' claim); and `publish` carries `claim` in
  the engine provenance and `claims` in a batch run's config -- never in a tier field, where the
  `engine_tier` map reads the legacy spelling `Identified` as Assigned. The single-sample workbook
  opens on a **By claim** sheet (per claim: count, share, signal, the Assigned / Candidate /
  ion-only split and the level histogram; then the rows where tier and claim part, brightest
  first; then the twenty brightest rows of each claim), with `claim` directly before
  `evidence_level` on every sheet that shows the level, `best_claim` on Unique formulas, a Summary
  **Claims** section and a Read me that opens on the classes; the summary markdown gains a
  `Claims:` line; the PDF report leads its cover summary with the claims and follows the cover
  with a **Claims** page (merged rows and committed signal per claim, the tier x claim crosstab,
  the brightest rows where the two part), and the findings and the appendix carry the claim. A
  ledger levelled on an older scale shows its rows as no level (tentative) and says so; a run
  without levels renders unchanged. `scripts/scorecard.py` leads the card with the claim (§0:
  rows, the tier x claim crosstab with an ion-only row, signal per claim, the disagreeing rows),
  counts each decoy arm's pairs per claim on either side of m/z 350, reads the acceptance criteria
  on the scale beside the metric each was read on before, keeps each arm's engine ledger for a
  re-count at no engine cost (`--decoy-ledgers`), and puts a claims table first on the board and
  the page; `scripts/ab_compare.py` counts the tier, level and claim changes per shared ion and
  the claim histogram. Additive: nothing upstream reads the claim -- not the tiers, not the merge
  vote, not the cross set -- so no ion, tier or level moves. Tier and claim are separate verdicts
  and are not nested; the outputs show both side by side (the workbook, the PDF and the scorecard
  list where they part), and neither is corrected from the other. `tests/test_claims.py`,
  `tests/test_claims_outputs.py`, `tests/test_scorecard_claims.py` and the claim tests in
  `tests/test_ab_compare.py`.

- **Resolvability for every run, and two tier rules that read the spectrum's physics.** The
  nearest-neighbour separability flag was trace-first only, so every cover run -- every
  baseline -- rated `Assigned` without knowing whether the picked centroid was the ion's
  own. Now a batch measures ONE peak-width model from the raw profile of a middling spectrum
  (`batch.tracefirst.measure_resolution`; `--resolving-power R` declares one, `none` declines; the
  `assign` command takes the flag too and measures its own sample by default) and hands it to every
  per-file run, and the new **`resolvability`** stage (`assignment/resolvability.py`, before
  `degeneracy`) stamps `resolvability` / `sep_hwhm` / `d_crit_hwhm` on every M0 row from the
  sample's own picked peaks (synthetic sub-peaks excluded; skipped without a model, the columns
  stay NA). The width model itself moved to **`chem.resolution`** (`Resolution`, `classify_pair`,
  `nearest_neighbour_classes`; `batch.tracefirst` re-exports the names it used to own), the
  merged row carries the winner file's class, `batch_summary` records the model (`resolution`)
  and the summed class counts (`resolvability`), and the scorecard hands the recorded model to its
  offline decoy arms so they are rated by the same rule as the run they bound. **Tier rule 1,
  separability:** a `blended` / `unresolvable` M0 with no isotope / second-channel / series
  corroboration is Candidate -- the nearest picked peak sits inside the bimodality separation for
  the pair's height ratio, so the centroid is displaced and the mass the formula was fitted to is
  not the ion's own. **Tier rule 2, the satellite verdict:** the ledger-based twin test pass 0
  applies to a refused known-species claim -- now `assignment/satellites.py`, one implementation
  for both callers -- is applied to every committed row whose neutral carries Br, Cl or S: a
  diagnostic line predicted at >= 4x the file's noise edge that is absent within 15 ppm, or present
  under 0.6x its prediction, REFUTES the count whatever else corroborates the row (a series step
  or a second channel cannot put back a line that is not there); a line predicted under the
  multiple leaves the count untested, and an untested count with no other corroboration does not
  earn Assigned ("for want of evidence, not against it"); the ion's atom count predicts the line,
  the neutral's element is the one tested, and a reagent adduct's own Br / Cl sits in the same
  M+2 window and masks the test (untestable, never refuted). Si keeps its own rule (on a TOF its
  M+1 is unresolved from 13C). Measured before the change on two same-air batches (per-file
  Assigned M0 rows): a ~10k TOF has 51 % of its M0 peaks blended -- 126 Assigned rows blended with
  nothing else, 56 with an untestable heteroatom, 8 refuted (one organophosphate read as Assigned
  in every spectrum with no 37Cl line where 40x the floor was predicted); an Orbitrap (R ~120k at
  m/z 200) has 100 Br / Cl series and completion commits whose 81Br / 37Cl line is predicted at
  4x the floor and absent, and 45 blended uncorroborated rows.
  A predicted line height under 10 cps is written with one decimal in the verdict's reason (a TOF's
  34S line of a 5-cps parent is 0.2 cps, not "0 cps"); text only.

- **Known species decided once per batch, by pooled evidence — the vote's curated exemption is
  retired.** Pass 0 locks a known species where THAT file shows the corroboration its family
  demands (two ion channels, or a diagnostic 29Si/30Si / 34S / 37Cl / 81Br twin; exact mass alone
  for the monoisotopic families) and refuses it elsewhere, and on a batch the twin clears the
  picker's floor in one file of ten: the D7 cyclosiloxane urea adduct was `known:` in one file and
  grid-fit as an O14 formula the engine itself flags implausible in the nine others, and the merge
  vote kept it only through a rank exemption for "curated" labels. Now every refused on-cal claim
  leaves a **`known_lead`** on its peak (`passes.directors._record_known_lead`, a new ledger column:
  formula, family, label, adduct, ion, m/z, ppm, score, channel count, and a verdict judged on the
  LEDGER, never on the scorer's silence — `refuted` when a diagnostic line the file could show
  (predicted at 2x the resolved gate) is absent or under 0.6x its predicted height, or the
  own-81Br-twin ratio failed; `deferred` when nothing could be tested or every testable line is
  present and consistent though the scorer did not credit it; for Si the 29Si line ALONE and the
  30Si line, because an Orbitrap resolves 29Si from 13C above ~m/z 300 and a blended M+1
  prediction over-demands by the 13C share — the D5 urea adduct shows both lines at their predicted
  ratios in every file of the uronium reference batch and the scorer credited two; an absence, or a
  picked ratio, counts only for a line predicted at 4x the per-file noise edge — measured: the
  instrument labels a centroid above S/N 1.8 and the per-scan noise is 1.6x the per-file edge, so a
  weaker line reaches the per-file list in a fraction of the scans, censored low or not at all — two
  of the three "refutations" of the D7 cyclosiloxane were lines present in 3-6 of 23 scans), and the batch
  pools those with the `known:` commits
  (`assign_batch.known_evidence`; a commit's evidence is read off its own row — the commentary's
  "corroborated by", else the recorded satellites of an element the neutral contains, a paraffin's
  37Cl envelope, else exact mass) and decides each known ion ONCE on the merged ledger after the
  vote (`assign_batch.lock_known_species`): confirmed in at least one file and refuted in none →
  the cluster takes the known reading whatever the count (the confirmed files' tier / score /
  admission provenance; the vote's winner to the head of `alternatives`; the evidence and what it
  overrode in `tier_reason`); confirmed and refuted → left to the vote, the conflict on the row,
  and the merged tier capped at Candidate where the row's own reading is the conflicted species
  and the refutations outnumber the confirmations; never confirmed → a `known-species lead` note;
  a species of a corroborated family is Assigned only when some confirming file holds two independent
  lines beyond the exact mass (a second ion channel of the neutral, or two own-element diagnostic
  satellites, counted from the ledger), else capped at Candidate, locked or kept — the D7
  cyclosiloxane on the uronium reference batch (two files, one channel, the 29Si line alone; its 30Si
  line sits below the label threshold in every scan) reads D7 at Candidate, as the per-scan test of
  J12 supports;
  a family whose own rule is exact mass alone (the PFCAs, the nitroaromatics, the C0 acids) has
  nothing to pool beyond the count, so it never overrides the vote (a PFCA on-cal in 2 files of a
  ~4k TOF does not displace an 11-file 81Br-corroborated reading 6 ppm away; the row says so). The
  merged row a pooled reading belongs to is found by membership (the vote lists every losing reading
  in `alternatives`), the m/z window only for a lead no file committed — a minority reading's own
  m/z falls outside the merge window of a cluster the majority ion pulls 6-8 ppm away.
  The note counts files per reason (each lead carries the reason with the file's numbers, `why`,
  and without them, `summary`). Silence never votes against a species, a
  refutation does — sulfolane, 34S-confirmed in one file against fluorenone `[M+H]+` in nine bright
  files that show no 34S, stays fluorenone by evidence where it used to by count. `align(curated=)`,
  `_curated_neutrals` and `_CURATED_METHODS` are gone; `batch_summary["merge_gates"]["known"]`
  records the counts. `docs/MERGE.md` §3 step 4b, `docs/ASSIGNMENT_DETAIL.md` §3.0, `docs/OUTPUTS.md`.

- **Ion-only electron-attachment rows — the `ion_only` stage.** On a nitrate CIMS the bright O-rich
  acids show a second line +1.0078 Da (one H) above their `[M-H]-`: the acid's own composition as a
  radical anion, exact to 0.05 mDa and pinned by its own 13C, yet anti-correlated with the acid
  and switching 25x within an hour with the source — a source-state effect (a primary ion attaching
  to a high-electron-affinity compound), not chemistry of the air. A new post-tier stage
  (`cleanup.commit_ion_only_electron_attachment`, after `reflist_rescue`, before `iso_env_final`,
  not `safe`) commits, for every committed `[M-H]-` acid (any tier, not below assignability, at
  least one carbon), the UNEXPLAINED peak at the acid neutral's M-. mass inside the calibrated gate
  (|z| <= 2.6 via `z_of`; +-3 ppm uncalibrated) as a **Candidate `[M]-.`** carrying the acid's
  composition: `method ion_only:electron_attachment`, pass 9, `confidence "Good (ion only)"`, a new
  ledger column `ion_only_of` (the parent's peak id), the shift in mDa and the height ratio in the
  commentary; never an anchor or series tie, never locked; the parent row is not touched. Two
  separability guards keep a 13C line or an unresolved 13C/+H blend (4.47 mDa apart) out of the
  bucket: the gate's half-width at that mass must be under half the gap, and the file's own picked
  peaks must show at least three adjacent pairs at <= 1.25x the gap within +-50 Da of the parent
  (an Orbitrap below ~m/z 350 picks hundreds per file; a ~4k TOF none anywhere, so every parent is
  skipped and the log says so; an Orbitrap above ~m/z 400 skips too). Never a grid channel, and
  nothing existing moves: the final envelope sweep attaches only UNEXPLAINED satellites to an
  ion-only parent (never displacing a committed M0 -- the row's 13C sits 0.3 mDa from where a weak
  cluster reading of another neutral can be), and at the batch merge an ion-only reading ranks below
  every regular reading in its cluster however many files carry it (the radical anion of a C_n acid
  is 0.44 mDa from the labelled-nitrate cluster of the C_{n-1} organonitrate), going to
  `alternatives` with a `tier_reason` note. Opened
  by the reagent profile: `ReagentProfile.ion_only_channels` (the nitrate profiles `NO3` / `NO3_15N`
  declare `("[M]-.",)`; `compose` unions it; a `--reagent-config` entry may list it), copied onto
  `PassConfig.ion_only_channels` by `profiles.apply_ion_only_channels` at every entry point with the
  height-gate rule (a cfg that already carries a tuple, `()` included, outranks the profile; None =
  unset). The final envelope sweep then claims the new row's own 13C; the evidence scale reads an
  ion-only pair 4b at best (the channel reads the ion only: the neutral and the process stay open),
  and the merge vote's class gives the parent no second channel from it and never counts it in the
  `--corroborate` cross set; `tables/evidence_levels.csv` carries an `ion_only` flag. A batch carries
  `ion_only_of` onto the merged row (the winner file's parent) and writes
  `batch_summary.json['ion_only']` (`channels`, `merged`, `per_file_rows`, `n_files_with`,
  `merged_levels`). `scripts/scorecard.py` counts the bucket on its own (`ion_only`, a board column
  and a tile) and keeps it OUT of the Candidate count. `publish` sends a null mechanism for `[M]-.`
  (no server mechanism is mapped). `tests/test_ion_only.py`.

- **`--trace-first` (batch): assign the batch's persistent ions ONCE, from their centred
  traces.** Opt-in and EXPERIMENTAL — see the measured result at the end of this entry.
  `--resolving-power` defaults to measuring the width from the raw profile. `peaky.batch.tracefirst` builds
  the traces (`PeakIndex` seeds recurring in >= 5 % of spectra, brightest first, each
  consuming its 0.4-HWHM dedup cell — the Cubison & Jimenez fit floor, below which two
  positions are one observable), centres each one adaptively (`batch.centre`), measures
  the axis against the reference ions and applies the fitted wave inside its calibrant
  range (`batch.massqc` / `batch.wave`), sizes membership from the reference ions'
  per-spectrum noise (4 sigma, never below the validated 12 ppm, never above half the
  cell), rejects a seed whose members scatter as widely as a uniform fill of that window
  would (their robust sd against the 0.74 W a fill gives; a fill recurring in half the
  spectra is kept and flagged `fills_window`),
  probes the isotopologue positions of every persistent trace (20 members and 60 %
  co-occurrence with the parent, no width test — a dim satellite reads as a fill by
  nature), stamps each trace's separability from its nearest neighbour (`resolvability`:
  unresolvable / blended / resolved, a flag never a filter), and hands the engine ONE
  synthetic sample — one peak per trace, batch-mean height (absent = 0), the co-registered
  estimator the isotope ratios rest on. That sample goes through `assign.run` and then the
  same merge, trace reconciliation, stamp and residual stages as a cover file (`n_files`
  is 1; the residual stage still picks real files for what the trace stamp left
  unexplained). `tables/traces.csv` carries every trace's measurements, `per_file/`
  the trace ledger with them merged in, and `batch_summary.json['trace_first']` the
  build's numbers and the mass-qc verdict.

  **What it measures against a file cover, on a 4-day mixed-reagent TOF batch (230
  spectra), same reagent and same commit.** Trace-first: 1,443 merged rows, 258 Assigned,
  53 ion disagreements, 11 files. The cover: 2,645 rows, 618 Assigned, 802 disagreements,
  28 files. Of the 1,141 neutrals the cover found in >= 2 files, trace-first recovers 547
  (47.9 %). Split by peak brightness, the two meet on the brightest ions (57 % vs 61 %
  Assigned above 50x the noise edge) and diverge in the working range (12 % vs 29 % at
  5-10x). The cause is structural, not a gate: the isotope satellite that earns Assigned
  sits in the same SPECTRUM as its parent, and a trace sample averages the batch into one
  peak per ion — 22 % of Assigned traces carry a confirmed isotopologue against 10 % of
  Candidates, and the rate collapses below 20 % occurrence. Trace centres are genuinely
  precise (standard error 0.20-0.85 ppm against 0.83 ppm per file), so use this for
  batch-level centred masses and for mass-qc, not to replace the cover. Untested end to
  end: the 0.4-HWHM dedup cell (worth 4-9 points of offered positions on that batch) and
  the hard-coded 5 ppm engine commit tolerance in `TRACE_DEFAULTS`, which is ~14x the
  centre's own standard error here but is not derived from it.

- **`--trace-episodes` (batch, with `--trace-first`): seed a trace BELOW the occurrence
  floor for a short plume.** Off by default. The floor asks an ion to recur across the
  batch, which an episode never does — 41 of those 1,141 cover neutrals sit under a 5 %
  occurrence floor and never seeded at all. A second pass seeds when a candidate's
  detections are packed into <= 5 % of the campaign (a contiguous run of k spectra reads
  ~k/2n; scattered detections read 0.37-0.43) and it reaches 2x the batch noise edge.
  Contiguity does the discriminating: of the 24 reachable ions only 10 reach 3x the edge.
  It runs after the seeds, so an episode never takes a persistent ion's dedup cell. Off by
  default because it offers 322 more positions for 20 the cover confirms, and no
  end-to-end run has yet said what the other ~300 are.

- **`assign.run(..., peaks=frame)` runs the engine OFFLINE.** `io_mascope` serves a
  registered in-memory table as the sample (`register_offline_sample`), the mechanism
  lookups resolve to the names themselves for the channels the sample declares (the
  opportunistic extra channels stay closed, as on a server that does not list them), and
  the local scorer does the maths — no connection, no cache. The trace-first path and
  the tests use it; `tests/test_tracefirst.py` runs the whole engine on a synthetic trace
  sample and finds its acids and their 13C.

- **`--rolling-centre` (batch and pool): the adaptive centre in the trace reconciliation, a
  stamping window per trace, and a stamp that follows a moving centre.** Off by default;
  the default path is bit-identical to before (`tests/test_rolling_stamp.py` checks it). With
  the flag, `timeseries.recentre_ledger` hands every merged ion's trace to `batch.centre`:
  the per-spectrum noise `sigma_ppm`, the random-walk step `gamma_ppm` and the members'
  scatter about their own centre `resid_ppm` land on the merged ledger with
  `centre_scheme` / `centre_window` / `track_span_ppm`, and an ion whose drift is
  resolvable and worth following gets a rolling centre (its `mz_trace` becomes the track's
  median, the track itself goes to the stamp). `timeseries.stamp_tolerances` then sizes the
  stamping half-window PER TRACE from that residual — the same
  `max(tol, min(2 tol, 2.5 sigma))` rule as the batch window, applied row by row — instead of
  one batch quantile for every ion (`stamp_tol_ppm` on the merged ledger; the batch window
  stays the fallback). `annotate_peaks` reads `stamp_tol_ppm` per row and, given the tracks,
  collects a rolling ion's candidates within its window plus half its track span and keeps
  only those within the window of the centre interpolated at the peak's own timestamp — so
  the window MOVES with the ion, and the one-to-one contest measures distance from the
  moving centre. Without timestamps on the time series the rolling path is skipped and says
  so. `batch_summary.json['traces']` records `rolling` (how many rows rolled, median window
  and span) and `stamp_tol_per_trace`. Measured on synthetic batches: an ion wandering
  ±12 ppm over 400 spectra is stamped in all of them with the track and in under 70 %
  from its median; a static ion is untouched.

- **`peaky mass-qc` — the batch's mass axis measured against an EXTERNAL reference.**
  Pass 1 self-calibrates on the Assigned backbone, which is circular: an axis 30 ppm wrong
  yields a self-consistent calibration and a batch of confident wrong formulas, and nothing in
  the run log says the axis moved. The new command probes formula-certain reference ions
  (`peaky.chem.reference_ions`: the 30-ion nitrate-CIMS core shipped as
  `data/reference_ions/nitrate.csv` with grade / anchor / blend flags, its 15N-reagent variant
  computed through `chem.ion_mz`, and a provisional bromide ladder whose every Br adduct
  carries its 81Br twin) in a batch time series — live (`--batch`/`--dataset`) or offline
  (`--ts parquet`, no credentials) — and reports per ion the occurrence, offset from theory,
  per-spectrum noise, random-walk step and optimal window (`batch.centre`), then a verdict
  with the remedy it implies: `clean`, `axis_offset` (flat bias → a constant), `axis_trend`
  (a smooth wave → apply it), `blended` (ion-to-ion jumps, no smooth part → centre only,
  widen the tolerance, cap the tier), with `drifting` appended when the centres roll.
  `peaky.batch.wave` is the written model behind `axis_trend`: Chebyshev in `(m/z)^+1/2`
  (TOF, flight time) or `(m/z)^-1/2` (Orbitrap, frequency), the degree chosen by leave-one-out
  cross-validation over 0..5 — **0 included**, so a flat offset is expressible — under a
  one-standard-error rule with an L1 score (a MAD-based score let noise buy a degree on 25
  points), iteratively 3-sigma clipped about the median residual, and refusing to predict
  outside the calibrant range. Two procedural rules from a calibration session that got them
  wrong: every gate is absolute (a "below the batch median" gate deletes every persistent ion
  of a TOF batch whose median jitter is 0), and a calibrant rule that relaxes when the strict
  set is too small REPORTS WHICH TIER IT USED (`calibrant_tier`, `calibrant_tiers_tried`).
  The 81Br twin is a free internal check: a Br adduct whose light and heavy lines disagree in
  offset, height ratio or occurrence is withdrawn as a calibrant whatever the formula says.
  Writes `mass_qc.csv` / `mass_qc.json`. No assignment behaviour changes.

- **`peaky.batch.centre` — the adaptive trace-centre estimator.** A trace's per-spectrum
  positions carry white noise `sigma` and a slow random walk `gamma`; both come out of the
  trace's own structure function `S(k) = 0.5 · robust_var(x[i+k] − x[i]) = sigma² + 0.5 gamma² k`,
  with no user parameter and no assumption about batch length. A rolling median over `W`
  spectra has error `sigma²/W + gamma² W/24`, minimised at `W* = sqrt(24) · sigma / gamma`;
  `trace_centre` rolls only when the series is long enough (`min_n`), a walk is resolvable
  (`S(kmax)/S(1) >= min_rise`) and the predicted gain beats the batch median by `min_gain` —
  otherwise the centre is the batch median, bit for bit, so short batches behave exactly as
  before. A gap guard keeps a window from spanning a hole in the batch. `rolling_members`
  re-collects a drifting trace along its own track and `batch_centres` runs the estimator
  over a `PeakIndex`. Nothing calls it yet; `tests/test_centre.py` pins sigma/gamma recovery
  within 15 %, `W*` within 1.5× of the empirical optimum, never-roll on pure noise,
  always-roll on a walk, and the bit-identical median below `min_n`.

- **`PassConfig.audit_floor_cps`** — the detection floor the post-run isotope audit
  judges 13C satellites against (`postprocess.audit_isotopes`: "would the satellite be
  comfortably visible?" and "is this measured satellite reliable?"). Default `None`
  keeps the resolved height gate, which is right when the sample is a spectrum. Set it
  when the sample is a derived table on a different footing: a batch of trace-averaged
  heights (absent = 0) compresses every dim ion far below the per-spectrum floor its
  satellite must clear to be picked, so the gate — a multiple of the table's own 1st
  percentile — predicted "visible" satellites no spectrum could show and the audit
  cleared 178 of 258 otherwise-silent formulas on a 766-spectrum TOF trace sample
  (succinic acid among them).

- **`PassConfig.audit_sat_ppm`** — how far from parent + 1.00335 the isotope audit
  looks for the 13C satellite (sweeper, completeness check, halogen-twin fallback).
  Default 5.0 is the Orbitrap ruling. A ~4k-resolution TOF blends 13C with the +H
  isobar of a neighbouring homolog into one M+1 peak whose apex sits up to 4.5 mDa
  (25 ppm at m/z 180) from the 13C position: on the same TOF trace sample 108 of 131
  remaining missing-13C clears had a clean satellite trace 5–25 ppm away (succinic acid's
  at 16.9 ppm). Set it to the instrument's M+1 blend.

- **`PassConfig.pass0_ppm`** — the mass gate of the pass-0 known-species commit
  (`directors.run_pass0_known`), previously hard-coded at 2 ppm. Default 2.0 is
  unchanged. On a TOF whose weakly bound clusters sit 7–11 ppm high, the iodine acids
  (`reactive_iodine` family: HOI, HIO2, HIO3 …), H2SO4·NO3⁻ and MSA could never commit;
  raise it to the instrument's displacement. The nitrate profile now documents that
  iodine reaches it through this family on the [M−H]⁻ / [M+NO3]⁻ channels, and that
  iodine stays off the neutral grid on purpose.

- **`scripts/ab_compare.py` — an A/B between two `peaky batch` runs over one batch.**
  `scripts/diff_runs.py` asks "same peaks, same formula?" and keys on
  `(sample_item_id, peak_id)`; it cannot see a path change, because a cover of
  files and `--trace-first` (or a fixed centre and `--rolling-centre`) rebuild the
  peak set from scratch and share no peak ids at all. The new script keys on
  chemistry instead and reports, from `merged_ledger.csv`,
  `per_file/_batch_ts.parquet` and `batch_summary.json`: the tier and neutral
  headline; the merged rows that pair across the runs within a ppm window yet read
  a different `(neutral_formula, adduct)`; the per-ion share of samples carrying a
  series, with every move above a threshold; and the headline number for a path
  change — the share of the reference run's multi-file neutrals the challenger
  keeps, split by occurrence and median m/z. It reads an `evidence_level`
  histogram when the column is there and says so when it is not. A run dir may be
  named directly or by the `--out-dir` that holds it. The `--rolling-centre`
  block is read from both shapes it is written in — `traces.rolling` on the cover
  path and a flat `n_rolling` under `trace_first` — because reading only one of
  them described a batch that rolled 965 of its ions as a fixed-centre run. The
  headline also breaks the merged rows down by selection stage and refuses to
  compare two runs that did not run the same ones: a run with the residual stage
  on carries rows a run without it never looked for, so crediting the difference
  to whatever flag was under test reads a stage as an effect. A run dir that
  predates the stage field reports `n/a`, not zero.

  First use settled three open questions. `--rolling-centre` is inert on both
  instrument classes: same commit, same batch, flag on against flag off gives
  0 ion disagreements in 1148 rows on an Orbitrap and 0 in 7346 on a TOF, even
  though 434 and 965 ions roll and the TOF centres move by a median 1.4 ppm.
  `origin/main` against the five-PR stack on the same Orbitrap batch is
  likewise identical. And `--trace-first`, run on an Orbitrap for the first
  time, recovers 96.3 % of the cover path's neutrals against 47.9 % on a TOF,
  so the recorded "the deficit is structural" reads as instrument-dependent.

- **`scripts/scorecard.py`: M3 also counts by the other instrument's own evidence.** "Found by
  the other instrument, missing here" read the other run's merged in-core level, and on a same-air
  pair that level can owe a series anchor to the other run's own `--corroborate` partners -- the
  run being scored -- so the metric could hold this run's agreement against it. The card now counts
  M3 a second time with the other instrument's per-file ledgers levelled with no partners
  (`own_levels_for`): `m3_other_instrument_own_missing` on the board row beside the unchanged
  `m3_other_instrument_missing`, a line and a table in both card renderings.

- **`scripts/scorecard.py` — what a `peaky batch` run assigned, how good it is, what
  it missed, the same way every session.** One card per run (`SCORECARD.md` +
  `scorecard.json`), one row appended to a scoreboard (`scoreboard.jsonl`), and the
  board (`SCOREBOARD.md` + the page source `scoreboard.html`) regenerated over every
  channel's latest row with its delta to the row before. It reads a finished run dir
  only — the merged ledger, the per-file ledgers, `_batch_ts.parquet`,
  `batch_summary.json`, `run_manifest.json` — and never a server. Six sections: the
  headline with **stamp coverage** (merged rows the time series never carries — a
  stamping defect, not a chemistry question); the brightest 50 ions with reading,
  tier and evidence level, and the count of bright M0 rows that are not
  Assigned; the best-evidence 50 with the level vector;
  what was missed in three senses — **M1** the brightest unstamped tracks in >= 50 %
  of spectra, each joined to the nearest stamped ion, to `characterize_residual`'s
  tag and to the engine's own clearing reason, then **grouped into families by
  their shift from the nearest parent** so a comb is one row (+H, isotope lines,
  cluster lines, neutral losses, reagent-ladder lines, shoulders; a ±H tie between
  two acids that differ by H2 reads as +H), **M2** every roster / reference-ion /
  known-species neutral looked for on the run's own channels (assigned, candidate,
  read as something else, present but unstamped with the reason, absent), **M3**
  what the other path or the other instrument on the same air found at level <= 4b
  above the detection floor inside the overlap window and this run lacks; is it
  right — roster recall against cited rosters (`peaky/data/rosters/`, alpha-pinene
  products and the usual contaminants; unreviewed until signed off), the element
  census of Assigned neutrals, the **decoy false-discovery bound** (the engine run
  offline on the brightest cover file as it is, with every m/z shifted by 0.35 Da,
  and with the wrong polarity's adduct set — what is still Assigned is the error
  bound, split at m/z 350 where the mass-defect gap closes; an arm that crashes
  the engine is recorded, not fatal) and **falsification survival** (the 13C-implied carbon count against the
  formula, the 34S / 37Cl / 81Br / 29Si line where the formula demands one, the time
  covariance of satellites and adduct pairs with their parent); and the delta. The
  level column is the merged ledger's in-core `evidence_level` when the run wrote the
  scale's columns, else a `scripts/level_ledger.py --out` CSV given with `--levels`, else
  the run levelled post hoc by `scripts/level_ledger.py` in-process. Not built from
  `tables/residual_bins.csv`: it lists only bins absent from every cover file, and
  every headline miss of the first cut sat inside the cover files.

  `scripts/level_ledger.py`'s null-safe truthiness now also covers `pd.NA`, which an
  in-memory engine ledger carries where a CSV round-trip has NaN.

  First use, on the existing run dirs (Scoreboard v0): four channels of one same-air
  campaign, six run dirs, one card each, ~8-15 min per card with the decoy. A 15N-nitrate
  Orbitrap batch (305 spectra): 633 Assigned / 681 Candidate / 1,138 neutrals, 93.3 % of
  the signal stamped, 0 merged rows unstamped; the +4.5 mDa comb beside its bright acids is
  one M1 family row -- `+H` of the `[M-H]-` parent, the M-. electron-attachment family, 66
  tracks and 2.6 % of the signal -- and 535 of the 746 Assigned rows that demand a
  halogen or sulfur isotope line have none; the +0.35 Da decoy keeps 19 % of the
  brightest file's Assigned rows, every one an H-rich CHOS formula above m/z 450 where
  the shift is absorbable. A mixed-reagent TOF batch (230 spectra): 618 / 2,027 / 2,320,
  83.2 % stamped, the reagent's Br-.(H2O)n lines named; the decoy keeps 108 % of the
  control's Assigned rows on the shifted axis and 183 % on the wrong adduct set -- the
  TOF's Assigned tier is not mass-discriminating on that file -- and only 133 of 436
  13C carbon counts land within one carbon. A uronium Orbitrap batch (319 spectra):
  857 / 291 / 801, 97.7 % stamped, 7 merged rows unstamped and they are exactly the 7 rows
  the merge's reagent-N re-read relabelled; the shifted axis keeps 0.3 % of Assigned rows
  but the wrong adduct set keeps 74 %, because the adduct mass difference is absorbed into
  the neutral formula (C22H42O6 on the urea channel reads as C23H43NO7 on ammonium): the
  ion is pinned by mass, the neutral/adduct split is not. The same batch under
  `origin/main` and under the stack: zero delta on every metric. Its `--trace-first`
  run: 792 / 400 / 866, 35 of the cover's 744 multi-file neutrals absent, 11 of its own
  503 absent from the cover. One engine defect surfaced and is left for its own fix:
  `tiers.compute_tiers` reads `admitted_by` with a bare `or`, which raises on `pd.NA`
  when the wrong-adducts arm runs on a negative file; the card records the arm's error.

### Changed

- **An isotope child is evidence at its exact spacing from the committed line, in its
  count-aware band.** The scorer commits an ion's most ABUNDANT isotopologue (a Br2
  ion on 79Br81Br, a Cl4 ion on a 37Cl line) and labels its lines counted from the MONO line
  (`81Br2`, `M0`, `13C+81Br`); peaky's own passes label theirs from the PARENT line
  (`2x81Br`, `81Br(pair)`, `81Br+13C`, `M+5`). The pair facts read a child by the part of its
  label before the first `+`, against a single-atom expectation relative to the mono line,
  wherever the line sat; a non-empty isotopologues list alone gave `iso`. Now
  (`chem/isotopes.judge_source`, a standalone twin in `scripts/level_ledger.py` pinned
  text for text; the pair facts the merge vote's class reads, docs/EVIDENCE_LEVELS.md §3.2
  and §13): the committed configuration is read off the
  parent's m/z (the most probable Br / Cl / S / Si one within 5 ppm on an Orbitrap-class width
  model, 20 ppm on a TOF-class one or without one; none -> the mono line); each label is read
  both ways and whole ('+' parts summed, the joint probability; `13C2` its own C(n, 2) x
  0.0107^2; `M+n` the ion's lines within max(12 mDa, FWHM/2)); the expectation is the line's
  configuration's probability over the committed one's, multinomial over the ion's atoms; a
  line credits the elements it adds to the committed line (a scorer `13C+81Br` on a heavy
  parent is its 13C line); a child counts only within max(1 ppm, 4 sigma(h)) of its exact
  spacing, sigma(h)^2 = a^2 + b^2/h self-fitted on the source's own `13C` children (binned MAD,
  weighted least squares, a >= 0.02 ppm, >= 40 children or no test), rescued by the calibrated
  parent position or a >= 3x brighter neighbour pulling it, `M+n` exempt, and per file a
  TOF-class file whose fit sits on the intercept floor untested; a dropped child is dropped
  for every fact; `carbon_ev` is a placed line that adds 13C; `reagent_only_iso` needs every
  line naming a heavy atom to name only the reagent halogen's (`81Br`, `81Br2`, `2x81Br`; a pure
  `M0` line names what it differs in from the committed line) and no kept, in-band line that only
  the ion's full halogen count makes (D4's full-count line, a POSITION rule: its heavy index
  counted from the line the parent is committed on, j = k - k_P, outside [-k_c(s), s - k_c(s)],
  s the adduct's atoms of the halogen, k_c(m) the heavy atoms of an m-atom ion's most probable
  line -- such a line is the neutral's halogen, whatever the pair's other lines; a line where an
  s-atom ion puts one stays the reagent's whatever its height, a line that changes no atom of the
  halogen never counts, nor does any line of a neutral without the halogen; counted from k_c(n)
  instead, as first built, every index of a parent stamped off its most probable line shifted --
  a 13C line of a Br2 ion stamped on 79Br2 read as the neutral's Br -- moving no fact on
  the three batches or the fixtures; the Br-free reading keeps the reagent's flag on
  one pair of the full replay, a dim reagent Br2 triplet read as a ladder rung; a
  parent committed on a HEAVIER line than its most probable one would read one 2-Da step of a
  single Br as the neutral's halogen, where a one-Br reagent ion puts a line too -- latent, every
  off-line parent of the three batches is committed on a lighter one, and an open question); the
  isotopologues list holds `iso` only through an entry that passes the same test;
  `iso_labels` lists the kept lines' whole labels. The Br-free `reagent_only_iso` hold of
  the isotope checks is released with it (its line expects 0: no isotope support). The width model
  reaches every path that reads the facts (a `--corroborate` run dir and a script source read
  their own `batch_summary.json`), and the script reads isotopologues lists JSON first like the
  engine.
  LANDING numbers, measured offline (an online run was blocked then: Mascope had renamed its
  ionization mechanisms), one variable against the trunk's final runs, whose per-file A.run
  ledgers, merged ledger and tables the offline tools reproduce byte for byte (every time-series
  stamp too). On the three regression batches' STORED per-file ledgers the test reads
  dibromoacetic acid's 81Br2 and 79Br2 lines around its 79Br81Br-committed M0 and no longer
  credits the only "halogen" line of C18H15BrO3S and C13H15ClO8 `[M-H]-`, which sits at the
  F-for-OH / 34S spacing (the chlorinated paraffin C10H18Cl4 `[M+^NO3]-`, whose recovery labels
  every ladder line '37Cl', is a separate card); the full-count rule moves `reagent_only_iso` on
  five pooled TOF pairs (IBr, C13HBrO4 `[M+Br]-` and C27H27BrN2O2 `[M+HBr+Br]-` lose it on an
  in-band 79Br2 / 81Br3 line; the Br-free C10H12O4 and C8H14O5 `[M+HBr+Br]-` take it on their `M0`
  line), 18 per-file rows and six fixture rows. The landing itself, the FULL offline replay of the
  final engine (every file's A.run on the stored scorer responses and the batch half, with the
  engine items below): the labelled-nitrate Orbitrap pooled pairs 1848 -> 1850 (four dim pairs
  appearing or disappearing: pass 4 at the exact Br spacing, one pass-7 re-read), merged rows
  1419 -> 1420, Assigned 647 -> 647, 632 time-series peaks restamped (0.018 % of the signal;
  restamped: the stamped reading changed -- neutral, adduct, role, ion formula, isotope label,
  stamp source or duplicate flag --, an m/z-only shift not counted); the uronium Orbitrap pooled
  pairs 1161 -> 1161, merged rows 1148 -> 1148, 373 peaks restamped (0.013 %), and one tier:
  merged Assigned 836 -> 835, hexamethylcyclotrisiloxane (D3) C6H18O3Si3 `[M+H]+` capped
  Candidate once I7 frees the 29Si line the trunk hung under it in four files (its urea adduct's
  line, 61 Da up; that adduct is committed in one file of ten, so every confirming file has one
  ion channel); the bromide/nitrate TOF pooled pairs 4317 -> 4305, merged rows 2239 -> 2241,
  Assigned 449 -> 450, 10320 time-series peaks restamped (1.41 % of the signal; among them m/z
  331.024, the 81Br line of a Br doublet at 329.025, now stamped C11H11NO5S `[M+NO3]-` in 99
  spectra, where three files hung it as an 81Br line under a two-channel C11H22O2S2 `[M+Br]-`
  certificate member and now leave both peaks unexplained), and chloroacetic acid keeping its
  `81Br+37Cl` M+4 line (the 13 mislinked 37Cl children gone). Of the TOF pooled pairs that move
  beyond the stored-ledger reading above (appear, disappear or read differently; counted on the
  development builds' levelling), 58 come from the per-file items -- 21 on pairs held only by the
  one file whose mass-calibration core fell to 19, under the 20 it needs, once the pass-0
  mislinks left it (C4H6N2O6S `[M-H]-` no longer committed -- its bromide cluster now its own
  pair, its two-channel certificate Low under option B, too weak to displace the pass-3
  C4H5NO3S `[M+NO3]-` reading of the `[M-H]-` peak --; two dim pairs appearing or
  disappearing), 23 other dim pairs and two pairs appearing or disappearing, and 12 others --, 4
  from pass 7's gate keyed on the committed ions (one dim pair appearing, three disappearing) and
  25 net from its reagent line counted only on >= 3 channels (option B; see the I7 entry): 26
  pairs move that did not -- among them C16H19NO4S `[M-H]-` and C10H21ClN2O6S `[M+Br]-` no
  longer committed and 19 dim pairs appearing or disappearing -- and one dim pair no longer
  appears (C3H5NO10 `[M+Br]-`).
  `tests/test_isotope_children.py`, `tests/test_isotope_levels.py`; every synthetic child of the
  level tests now sits at its label's exact spacing from its parent.

- **The ledger records which setter made a row a tentative lead (`lead_by`).**
  Per-file ledgers gain a column beside `tentative_lead`: the setter's code
  (`reflist_dim`, `off_budget`, `spec_n3` / `spec_gapfill` / `spec_minor` for the three
  speculative-residual reasons, `radical_anion`, `reagent_n`; pipe-joined where two
  mark a row), empty on every other row, created and reset with the flags. The Below
  assignability sheet and the published engine provenance carry it. Rule H reads it on
  the pooled batch, where the commentary that also names the setter is not kept; a
  ledger written before it reads "any setter" (a lock lifts a lead only where the
  element budget holds too). The evidence scale's `lead` tag names the setter; no level
  moves with the column.

- **A reagent-halogen isotope line is the reagent's only where the reagent put the
  halogen there.** `reagent_only_iso` (the pair fact "the sole isotope support is
  the reagent's own halogen", which the merge vote's class reads) now clears where the
  ion's halogen is all the neutral's own: a brominated neutral's `[M-H]-` or `[M+NO3]-`
  carries its own 81Br line (hypobromous acid's nitrate cluster at m/z 157.909). An ion carrying none of
  the reagent halogen keeps the flag: a 1:1 +2 Da line on a Br-free ion says it
  carries a Br its formula lacks, and is no support for that formula (the flag held
  until a count-aware isotope band judges it per file; the batch's HIGH check
  refutes such a reading). On the bromide / nitrate TOF regression batch 23 per-file
  M0 rows (15 pairs; pooled 13, 8 merged) lose the flag, all brominated neutrals'
  nitrate clusters; the Orbitrap batches do not move.

- **A tentative lead is its own flag (`tentative_lead`), apart from `below_assignability`.**
  `below_assignability` said two things: the assignment argues with itself (O >= 11 on
  a saturated formula, an O-monster, a carbon cluster, an implausible ionization, an
  off-calibration residual, unconfirmed F >= 4), or the proposal is only unsupported.
  The second half is now a per-row column of its own, written by the reference-list
  dim rescue, the element-budget demote, the speculative-residual demote (N >= 3 with no
  isotope, a series gap-fill with no anchors, a sole minor channel), an uncorroborated
  radical anion and the reagent-N re-read; every other setter keeps
  `below_assignability`, and a row both flags mark stays hard. The evidence scale pools
  the lead over any row and prints it as the `lead` tag on every level, with no level
  effect; the ion-only parent choice and the Below assignability sheet read either flag;
  the tier engine reads neither. `scripts/level_ledger.py` reads it in lockstep (a
  ledger without the column reads False). A commit, a clear or a displacement now resets
  both flags (`below_assignability` was never reset before; on the regression runs that clears it
  on six displaced isotope-child rows and moves nothing). Publish carries the column.
  This is the split the isotope checks and the halogen lock build on: a lock
  can answer a lead; nothing answers a contradiction. On the three
  regression batches (one variable against the previous trunk run): 0 of 1419 / 1148 /
  2239 merged rows change ion or tier; the lead moves from
  `below_assignability` to `tentative_lead` on 1288 / 37 / 1319 per-file M0 rows (128 /
  13 / 645 pooled pairs). `tests/test_tentative_lead*.py`.

- **`multiline` counts two elements the neutral supplies, each by an in-band line.**
  `multiline`, a pair fact the merge vote's class reads, is the only term inside one
  channel that backs the neutral. It counted raw satellite tags, so a 13C line
  with its 13C2 line (one element twice), the urea's own 15N on a urea adduct, the
  bromide's own 81Br on a bromide adduct and a generic `M+n` child all made "two lines"
  (2026-09-26 output audit). It now needs lines of two distinct elements, each within
  0.5-2x of its natural abundance, each supplied mostly by the neutral: more than half
  of the ion's atoms of the element. The 18O line of an oxygen-rich neutral's urea
  adduct counts (4 of 5 O); the 18O line of formic acid's nitrate cluster does not (2 of
  5). 15N and 18O join the ratio band, per atom of the ion like 13C per carbon, so they
  also count toward the `iso` fact. The evidence table records the elements
  (`multiline_elements`). An ion carrying Br or Cl does not have its 18O line measured:
  the halogen's 81Br / 37Cl line owns the M+2 region (one peak with it on a TOF). On the
  regression runs it no longer counts two chlorine lines (labelled nitrate), the urea's
  15N, 13C with 13C2 or an out-of-band 18O line (uronium), or the bromide's 81Br or
  nitrate's 18O on formic acid (TOF). `tests/test_multiline_elements.py`.

- **The ionization check covers N-only neutrals.** `cleanup.demote_implausible_ionization`
  demoted only a pure hydrocarbon read through an anion channel (`[M-H]-` or a cluster;
  electron attachment exempt): any N or O skipped the test, although an aliphatic amine has
  no acidic proton either. It now also demotes an **N-only** neutral (`cleanup.anion_implausible`):
  C >= 1, N >= 1, no S / P / halogen / Si, and O = 0, or O = 1 with DBE <= 1, or O = 2 with
  DBE <= 0 -- formulas no carboxylic acid or phenol fits. Same channels, same demotion
  (Assigned -> Candidate + `below_assignability`, so the pair levels 5b), its own note, and a
  second count in the stage summary (`ionization_demoted_n_only`). A heavy-isotope label folds
  into its element, so a `^N`-only neutral is judged as an N-compound instead of passing as a
  hydrocarbon. Why: a uniform +0.35 Da shift keeps every inter-peak spacing, so the shifted
  labelled-nitrate spectrum rebuilt H-saturated N2 formulas (C21H46N2, C22H46N2O, C25H54N2O2 as
  `[M-H]-` and `[M+^NO3]-`) on two channels; the census of this rule (seven definitions on
  the three regression runs and all decoy arms) costs 0 Assigned rows on the
  labelled-nitrate run and 7 on the TOF run -- the aryl-amine C13H12N2 / C13H14N2 family,
  plausible chemistry a formula-only rule cannot exempt. `tests/test_ionization_plausibility.py`.
  Run on both anion regression batches (one variable against the previous trunk runs, same
  inputs): the labelled-nitrate run changes one Candidate row (C5H13NO2 `[M+NO3]-`, now
  below assignability: an amino-diol the formula rule cannot tell from junk); the TOF run
  demotes the predicted seven Assigned readings, Assigned 497 -> 491. Two TOF peaks are
  re-read once their reading drops: m/z 332.146 goes to a Candidate nitrate cluster, and m/z 511.175 to
  another Assigned reading, C35H28O2S `[M-H]-`, which the peak's own
  1:1 M+2 doublet contradicts -- an isotope check that never refutes a too-high line, left to
  the isotope-check card. On the labelled-nitrate shift decoy the Assigned rows at
  m/z >= 350 go 87 -> 44; the control and adduct arms keep their
  Assigned counts there, and no decoy arm gains a row.

- **Flatness labels a row; it no longer tiers it.** The general flat-background
  demote added above capped every flat `Assigned` commit at `Candidate` whenever the
  run varies. It was written for a certified-mixture run, where the EasyIC
  calibrant's PAH ladder and the air-plasma C/N/O family sat at `Assigned` in a
  cylinder that contains none of them. But a flat trace says where an ion comes from
  (a steady inlet, the source, the calibrant), not what it is. On a varying chamber
  batch the general demote capped rows that their isotope pattern and a second ion
  channel confirm, nitric acid `[M-H]-` among them, and it moved no decoy rate. The
  verdict now lives only in `ts_disposition` (`background:flat`,
  `background:inlet/instrument ...`), and the tier stays with the identity evidence
  for every row, mass-only rows included. The certified mixture's calibrant
  background is labelled `background`, which is what a reader has to see. The
  summary reports `varying_frac` and `flat_informative` (formerly
  `flat_demote_armed`), so a background label can be read against whether the run
  moves at all. The merged batch ledger now carries the donor row's `ts_disposition`
  and `ts_cv_norm`, so the label reaches a batch reader as well. The reagent-cluster
  channels follow the same rule: the older channel demote, which capped a flat
  di-bromide or `[M+CO3]-` commit at `Candidate` although its label
  (`background:di-bromide cluster`, `background:CO3-channel`) already said
  background, is removed too. On a bromide TOF that cap took IBr and rows confirmed
  by their isotope pattern or a second ion channel. So flatness lowers no tier any
  more: `apply_timeseries` loses its `demote` switch and its summary the `demoted`
  count. Unchanged: the reagent-normaliser guard (`MAX_NORMALISER_CV`), every
  disposition, and the checks that compare a trace with another trace to test
  identity (a sidelobe locked to a bright neighbour, an adduct tracking its parent).
  On the same-air working set (one variable per run): the general demote had cost
  merged Assigned 647 -> 566 (labelled nitrate), 836 -> 737 (uronium) and 493 -> 357
  (~10k TOF), roster winners 23 -> 22, 20 -> 15, 12 -> 11 and bright M0 not Assigned
  1 -> 17, 2 -> 33, 5 -> 7, with no decoy rate moved. Without it the two Orbitrap
  channels return to their earlier results exactly (647, 836). Without the channel
  rule as well, the TOF reads 497: 18 di-bromide rows go back to `Assigned`, 4 more
  than before the general demote, because the channel rule held 6 rows there too. An offline replay of the merge predicted every row. Roster
  winners, bright M0, both decoys and the cross-instrument metrics are unchanged.

- **The degeneracy audit counts what the run could have committed.** `degeneracy.py` feeds the
  tier's degeneracy cap, `below_assignability` (O >= 11 on a saturated window), the O-monster demote and
  the merge vote's class (the evidence scale enumerates its competitors in the same space), and it
  enumerated ONE space for every run: the Br-CIMS adducts (`[M+Br]-`, `[M-H]-`, `[M+CO3]-`, `[M+HBr+Br]-`, `[M+HBr+CO3]-` -- the stage passed
  none), a fixed box (C <= 20, O <= 12, H <= 36, F <= 17, Si <= 3, Cl / Br <= 2, S <= 1) and the
  Br-CIMS contaminant caps. So a uronium (+) channel tried only anions and 83 % of its M0 rows read
  density 0, "unique"; a nitrate channel never tried `[M+NO3]-` / `[M+^NO3]-`; 70-80 % of all
  competitor slots on three channels were cross-family mixtures no pass can commit (F+Si+N,
  F+Si+Cl, ...), on the uronium channel F / Cl / Br formulas its context rules out; and the
  committed formula itself lay outside the box on 6-45 % of the rows (C > 20, O > 12, P, S2 ...),
  where density 0 then read "unique" -- the quantity an earlier "degeneracy is the
  wrong discriminator" finding rested on. The count is now every ion the run could have committed inside
  the calibrated window: **its channels** (the adducts it scored -- the detected reagent channels
  and the opportunistic ones the server resolved; a row on any other adduct adds its own), **its
  element space** (the context's element budget and filter; a cap the context sets to zero raised
  to a contaminant family's ceiling only where the file opened that family -- the context's
  declared pass-3 families, the reagent's organohalogen family, the GKA evidence pass 3 carried --
  plus the curated formulas, the pass-0 registry and the active reference lists:
  `degeneracy.opened_families`, `space_profiles`), and **no box**: C to the context's
  `grid_c_max`, O to `grid_o_max`, H from an integer DBE under Senior's cap and the structural
  oxygen cap. The enumeration is analytic and per peak (for each heteroatom combination the
  neutral mass is linear in C and the DBE) and proposes exactly the grid enumerator's formulas,
  window by window (tested), so the 9.7 M-formula relaxed grid and its ~40 s build per worker are
  gone: the audit takes 0.3-1.7 s per file instead of ~37 s. A commit outside the space makes the
  count a **lower bound** (the others plus itself): at >= 3 it still decides "degenerate"; below,
  the density is NaN, "not measured" -- never degenerate, no tier cap. The stage
  summary records the `channels`, the opened `families`, `not_measured` and `lower_bound`.
  `DEFAULT_ADDUCTS`, `RELAXED_BOX`, `relaxed_profile` and `GRID_MASS_MAX` are gone;
  `measure_degeneracy` / `apply_degeneracy` take `adducts`, `families` and `curated`. Sized before
  coding on the same-air working set (the C9 runs replayed: the audit re-measured per file -- the
  old default set reproduced the stored density on 26,820 of 26,835 rows -- then the tier cap, the
  below flag, the O-monster demote, the per-file levels, the merge vote and the merged levels; the
  build reproduces the census on 25,834 of 25,835 rows, the other being a relabelled `[M]-.` row
  that now counts its own channel), and the regression runs equal that replay: the uronium
  Orbitrap's merged Assigned 838 -> 836; the labelled-nitrate Orbitrap's Assigned 631 -> 646;
  the ~10k TOF's Assigned 517 -> 492 -- heavy C24-C40 readings at m/z 490-960 whose windows are saturated once C > 20 and O > 12 are
  counted; the six test-set rows, every roster winner, the cross-instrument agreement and the shift
  decoy unchanged or better. The wrong-adduct decoy rises (labelled nitrate 20.8 -> 23.9 %, uronium
  73.1 -> 74.9 %): every extra decoy row had been capped by competitors no pass can commit (F+Si
  mixtures; anion readings of a cation peak), so the old rate was lowered by the defect itself.

- **A commit outside the run's element budget is Candidate unless a curated list names it.** The
  per-peak grid filters every candidate through the run context (`ambient-air` keeps P, F and I
  at zero -- monoisotopic, never isotope-confirmable -- and S at one), but the passes that widen
  the search on evidence of their own do not: the certified multi-channel core opens P / S / Cl,
  the ladder gap-fill, the residual series / isotope pairs and completion extend what they are
  given, and a CF2 chain opens the fluorinated family on `max_F=0`. The evidence that proposed
  such a formula -- two channels converging on one neutral mass, a series step -- was then read
  back as the second channel, the acid branch or the anchor that the tier counts as
  confirmation, so a certified `C40H66N3O2PS3` stood at Assigned on its own proposal.
  The `plausibility` stage now holds every commit to the context's **element budget**
  (`contexts.element_budget`: the structural gate, the carbon-free allowlist and the heteroatom
  caps -- `filter_by_profile`'s first three steps, factored out, its answers unchanged on 9,434
  formulas x 28 contexts): outside it, and on no curated list (`passes.known_formulas`, the pass-0
  registry for the run's polarity and context, plus the active reference lists), the row is
  Assigned -> Candidate + `below_assignability` with a note and an audit row
  (`plausibility.demote_off_budget`). **A CF2 series keeps its fluorine**:
  19F is monoisotopic, so no satellite can pin it, but two committed rows on one adduct whose
  neutrals differ by exactly CF2 carry two more fluorines between them; a formula whose only
  violation is fluorine is kept when the ledger commits its CF2 neighbour (`budget_cf2_kept` in the
  stage summary) -- peak pairs one CF2 apart were 20x chance on the labelled-nitrate Orbitrap and
  4x on the ~10k TOF. The budget is not the context's
  minimum-carbon rule for a halogen (a reagent-alias guard: bromoacetic acid on a nitrate channel
  is no alias) nor its Van Krevelen windows (grid priors: nitrobenzoic acid is DBE/C 0.86). Sized
  on the same-air working set before coding (the C8 runs replayed: per-file levels, the merge
  vote, the merged levels): the ~10k TOF's Assigned 556 -> 518, and every Assigned phosphorus and
  multi-sulfur neutral goes (P 15 -> 0, S>=2 13 -> 0, F 15 -> 9, Cl 22 -> 13); the labelled-nitrate
  Orbitrap 633 -> 631 (its two unlisted fluorinated rows); the uronium Orbitrap 842 -> 840 (two
  chlorinated rows in positive mode); the six test-set rows, every roster compound and the
  cross-instrument agreement did not move.

- **The `--corroborate` cross set counts only what the other source pins on its own.**
  `--corroborate` backed a neutral in the merge vote's class whenever the other source's ledgers
  committed the same formula on ANY evidence -- so two instruments whose grids both fit a
  mass-degenerate formula backed each other on nothing but their agreement, and since that
  agreement puts a reading in the vote's top class it also decided merge winners. The cross set
  (`evidence.vote_cross_neutrals`, docs/EVIDENCE_LEVELS.md §13) is now the neutrals each source
  pins on its own: its per-file ledgers are pooled as one source and decided with NO cross set, so
  a source that was itself run with `--corroborate` cannot hand a run back the agreement it got
  from it; ion-only pairs never count. A merged-only source written before 0.10.0 is read by its
  stored private level without its own `corroborated` axis: a neutral counts where that level
  passes the same cut a run directory's pooled ledgers are held to and an axis of its own
  remains (`evidence._source_neutrals`, `_stored_own_good`). A merged-only source written on
  the 0.10.0 scale carries no per-file facts and is refused, and so is one carrying no level:
  name its run directory.
  Measured on the same-air pair before the change: the labelled-nitrate Orbitrap offered the TOF
  1521 neutrals, 379 of them pinned on its own; the TOF offered the Orbitrap 3728, 435 pinned.
  Replaying the vote on the three regression runs: 36 winners change on the TOF (every test-set
  row and roster compound keeps its reading), 12 on the nitrate Orbitrap (all between implausible
  grid formulas), none on the uronium channel. The three runs then matched the replay row for row
  (but for the post-align gates): 36 / 12 / 0 ions changed, merged Assigned 538 → 555 / 630 → 633
  / 840 = 840, and no scorecard acceptance metric worse on any channel. Named cost: a curated
  perfluoroheptanoic acid on a mass-saturated window, which neither instrument pins on its own,
  backs neither, and its TOF peak returns to the count's reading.

- **The merge vote reads the per-file evidence.** With the merge window finally putting one TOF ion's
  readings in one row, the vote's keys — files, Assigned-file count, `ion_score`, text — handed the
  peak to the reading fitted in the most files whatever the files' evidence for it: on a 28-file TOF
  batch the Orbitrap-confirmed `C9H16O6 [M+NO3]-` (Assigned, neutral backed, 2 files) lost to
  `C14H21N [M+Br]-` (unconfirmed, 9 files), the HOMs `C10H16O9 [M+NO3]-` and `C10H18O9 [M+NO3]-` to
  bromide adducts of N-compounds read in 3–4 files, and the roster's pinic acid `C9H14O4` a 1-vs-1
  tie on `ion_score` to an organosilicon formula — and the batch's board lost 14 cross-instrument
  agreements and two roster compounds to duplicate rows leaving. `assign_batch.align` now carries
  each file's reading's class (`vote_class`, `_M0_COLS`), and `_vote` ranks a cluster's ions by the
  best evidence CLASS of their readings before the file count: neutral backed (the neutral
  established, or held by the `--corroborate` source) > formula confirmed (the formula or the ion
  pinned) > unconfirmed (exact mass alone, or self-contradicting) — then files, Assigned count,
  score, text; the count decides among equals; the ion-only-last rule and the label stage are
  unchanged; frames without a class vote by the count exactly as before. A per-file class measures
  that file's evidence for the reading, the file count measures persistence, and a reading no file
  could establish does not become right by being fitted in more of them. The row says when the
  class overrode a count (`tier_reason`: `evidence outranks the count: kept … (neutral backed in 2
  of 12 files) over the 9-file … (unconfirmed)`) and `tables/jitter.csv` carries each file's
  `vote_class`. Measured on the three regression channels' per-file ledgers before coding (the
  pure merge replayed): on the TOF 160 of 885 multi-ion clusters change their winner — every one a
  lower-class many-file reading yielding to a higher-class one, none the other way; the four cases
  above come back, the other instrument's neutrals missing here fall 193 → 170 by the scorecard's
  own rule, and the pinic acid and `C10H16O9` rows are no longer misread — on the ¹⁵N-nitrate
  Orbitrap 56 of 268 (unconfirmed fluorinated and organosilicon grid formulas in 5–10 files
  yielding to better-backed 1–4-file readings), on the uronium Orbitrap 5 of 10 (the D7
  cyclosiloxane urea adduct, neutral backed in 2 files, now won by the vote itself rather than by
  the known-species lock alone).

- **The batch merge window is sized from the batch's own mass scatter.** `assign_batch.align`
  clustered the per-file anchors at the flat `sampling.BATCH_TOL_PPM` (6 ppm) whatever the
  instrument, while one ion's anchors scatter 3–4 ppm across the files of a TOF batch: measured on
  a 28-file TOF batch, the 6 ppm window minted two rows for one ion 135 times (adjacent merged rows
  closer than the stamping window), the trace stage collapsed 125 of them afterwards, and the vote
  in each split row never saw its rival — a 1-file `C14H17NO4S [M-H]-` kept a row of its own
  6.5 ppm from the 7-file `C10H16O6 [M+NO3]-`. A batch run now measures ONE `traces.MassScale`
  before its first merge (`traces.measure_mass_scale`: the per-file anchors, offset-corrected,
  walked onto their trace by mean shift, one centre per trace, the third-quartile per-trace scatter
  σ — the estimator the stamp already used, measured once for both) and sizes both windows from it
  by the one rule `traces.window_ppm` = `max(tol, min(2·tol, k·σ))`: the stamping window at
  k = 2.5 as before, the merge window at k = 2.5·√2 (`MERGE_GAP_SIGMA`), because the gap between
  two anchors is the difference of two draws. Both are floored at the binning tolerance and capped
  at twice it, so a run without a time series is the flat-window run exactly; an Orbitrap
  (0.2–0.3 ppm) stays at 6 ppm on both (measured on two Orbitrap channels: the merge is inert from
  3 to 9.5 ppm, no 6 ppm cluster holds two picked peaks of one file, and a tighter window only cuts
  one ion's per-file cloud in two — 54 extra rows at 0.5 ppm); a TOF (3.7 ppm) merges at 12 ppm,
  where no adjacent merged rows remain inside the stamping window and no cluster holds two picked
  peaks of one file (that starts at 15 ppm). The same window decides the known-species match
  (`lock_known_species`) and the trace-label collapse (`collapse_trace_labels`); selection,
  admission and the trace index still bin at `BATCH_TOL_PPM`, which stays the one binning
  tolerance. `batch_summary['mass_scale']` records σ, the trace count and both windows (`tol_ppm`
  stays the binning tolerance; `traces.stamp_tol_ppm` / `sigma_ppm` are the same numbers as
  before), `run_manifest` carries it under `output.counts.mass_scale`, and the log says
  `[scale] …`. `timeseries.stamp_tolerance` is unchanged for a caller with only a merged ledger.

- **The reagent-N isobar flag fires from both sides of the pair.** `tiers._reagent_n_isobar`
  flagged a winner only when it sat on an N-donating reagent adduct (`[M+NH4]+` / uronium) with a
  same-ion N-richer alternative; the protonated N-richer neutral, with its same-ion N-poorer alias on
  the donor adduct, reached Assigned as "unique formula in the calibrated window" once the alias was
  dropped (C5H12N2S `[M+H]+` Assigned in two files against C5H9NS `[M+NH4]+` in ten) — and the
  batch vote's label stage, which trusts an Assigned label as a corroborated one, is only as honest
  as the flag. It now returns `("donor" | "amine", alias formula, alias adduct)`; on the amine side
  isotopes do not count either, and the winner is capped at Candidate unless a second channel of its
  own or a series anchor fixes the nitrogen count (`reagent-N isobar unresolved: … is the same ion
  as C5H9NS [M+NH4]+ (the N-poorer neutral on an N-donating reagent adduct) …`; resolved: `nitrogen
  count fixed by a second ionization channel of the protonated neutral`). ROADMAP session-6 item 3.

- **A same-ion tie in the reference-list rescue is decided by chemistry, and recorded.** Two
  entries of one list can name the same ion under two of the run's adducts — an acid's reagent
  cluster and the deprotonated organonitrate one HNO3 heavier (C5H6O6 `[M+NO3]-` ≡ C5H7NO9
  `[M-H]-`) — and neither the mass nor the isotopes can separate them; the winner was whichever
  entry the formula frozenset iterated first, i.e. hash order, and three TOF peaks flipped reading
  between byte-identical runs. `reflists._target_table` is now fully ordered (mass, then a cluster
  channel before a bare one, then the run's channel order, formula and list text), `match_by_mass`
  treats targets within 1e-6 ppm as one ion and keeps the cluster reading (the list's native
  detection, the decomposition-alias policy of the tier engine), returning the others as `aliases`,
  and the rescue writes the alias into the row's `alternatives` and commentary ("Same ion as C5H7NO9
  [M-H]- (…): the reagent-cluster reading is kept …"). Same answer whatever the channel order.

### Fixed

- **A decoy arm is scored at what its file was scored at, not at a TOF's width.** Under
  the v2 fit a sample's width, offset and window come from its server record and its own
  server matches (`io_mascope.scoring_for_sample`); an offline sample has neither, so it is
  scored at the more forgiving class -- a TOF's -- at zero offset. The scorecard's decoy arms
  are offline samples, so an Orbitrap run's arms were judged at a TOF's width while the run
  was judged at its own fitted one. `register_offline_sample(..., scoring=)` (and
  `assign.run(peaks=, scoring=)`, refused without `peaks=`) now takes a measured sample's
  `pattern_scoring` snapshot, a `PatternScoring` or an instrument class ('orbi' / 'tof');
  `scoring_for_sample` judges the sample at it and the snapshot says `inherited`. A class
  other than those, a width, offset, window or floor that is not a finite number (a
  `PatternScoring` may leave its width or offset unset: the library default / zero; a
  snapshot may omit its floor), a width or window not above zero, an abundance floor
  outside [0, 1), or any other type is refused at registration. Each decoy arm inherits its
  file's snapshot from the run's batch summary (`scorecard.decoy_scoring`, by the same
  check; a run from before 0.9.0, or a snapshot that fails it, leaves the arm at the class
  fallback) and keeps the per-peak `signal_to_noise` of its per-file ledger (it was dropped,
  so an arm was judged in the no-SNR mode its file was not). The card prints per file what
  the arms were scored at, with the inherited width, offset, window, floor and anchors
  (`decoy.scoring` / `decoy.scoring_detail`, kept in the decoy manifest for a re-count), and
  the board row appends `decoy_scoring`; nothing renders it yet, so a decoy delta across a
  change of scoring -- on the board, the page's run panels or the card's delta section -- is
  not marked. What an arm still does not
  inherit -- the run's opportunistic channels, height cutoff, prior offset, occurrence table,
  time series, reference lists and corroboration -- is listed on the card and in
  docs/SCORECARD.md. The trace-first synthetic sample stays at
  the class fallback (scored at an Orbitrap's width it lost a third of a batch's
  assignments, mostly for want of a signal-to-noise). Re-registering an offline
  sample forgets the scoring computed for its old table.

- **A labelled adduct keeps its 15N when the ion is read from neutral + adduct.** The
  isotope line test reads every line against the ion's mono m/z, from the stored ion string
  when it is signed, else neutral + adduct -- and that fallback (`tiers._ion_counts`) dropped a
  labelled reagent's caret, so an unsigned `[M+^NO3]-` / `[M+^NH4]+` row read 14N: its mass sat
  0.997 Da low and the committed line of a multi-halogen ion was lost (a Cl4 `[M+^NO3]-`
  committed on its 37Cl1 line read as mono, its 37Cl2 line out of band); a pass-7 ladder rung
  the oracle wrote no string for stored `C5H3F6N2O6-` for a labelled nitrate rung. The
  reference script mirrored the drop. `tiers._ion_counts(..., labelled=True)` keeps the label
  as `^N`, as `parse_formula` reads a signed labelled ion (the tier gates' default reading is
  unchanged); `evidence.ion_composition`, the rung's ion and the script read it so -- and with
  `evidence.ion_composition` the batch isotope checks' ion counts (`batch/iso_checks.ion_counts`):
  HIGH's expected M+2 on such a row now counts the ion's N without the labelled atom (its
  13C x 15N term), physically right, as the label is already 15N. Latent on
  the stored data: no M0 row on a caret adduct stores an unsigned ion string in the three
  regression runs or the fixtures, and every labelled rung of the replays carries the oracle's
  string -- the full offline replay of the three batches reproduces the replay before it in every
  per-file ledger column but the evidence columns the full-count rule moves (18 rows), and every
  batch table and time-series stamp. `tests/test_isotope_levels.py`,
  `tests/test_isotope_children.py`, `tests/test_known_ion_kids.py`.

- **A known or certified ion takes its own isotope lines.** The scorer returns
  the lines of every ion of a compound; pass 0 (known species) and pass 7 (certified neutral)
  hung all of them under whichever ion they committed -- HNO4's nitrate cluster carried the
  81Br line of HNO4.Br- 18.93 Da up, the PFCAs' nitrate clusters their bromide clusters'
  lines, TPPO's urea adduct its `[M+H]+` ion's 13C 59 Da below, chloroacetic acid's bromide
  cluster the 37Cl lines of its nitrate cluster 14.93 Da below. The lines are now keyed on
  (compound, ion): pass 0's attach loop, recorded isotopologues list, chlorinated-paraffin
  gate and confidence count the ion's own lines (the single-channel P / S / Si gates still read
  the compound), and each pass-7 member takes its committed ion's. A pass-7 ladder rung is
  committed with its real ion formula (the oracle's own string for its channel, else neutral +
  reagent units + adduct) where it stored the bare neutral, and takes its own lines. One
  commit path still stores an unsigned ion string: a re-arbitration commit
  (`rearb<-cheminfo+grid`: one M0 row of the 28,092 in the three batches' final replays, on the
  bromide/nitrate TOF); the levels
  read its composition from neutral + adduct, so no level or fact depends on it, and the
  reference script, which prints the composed string, shows another `ion` for that pair.
  The certificate's diagnostic-isotope gate (a 34S / 37Cl / 81Br line earns Good (certified) and
  the displacement strength) now reads the lines of the ions the certificate COMMITS -- each
  member's: an anchored member's oracle string, a rung's real ion (the user, 2026-10-01: "key it
  on the ion") -- not every line the scorer found for the compound. Measured before the decision
  on the three batches' offline replays, with the reagent's line counted on two channels as then
  built: 0 / 0 / 11 of 379 / 43 / 835 gate decisions flip, all two-channel `[M-H]-` + `[M+NO3]-`
  certificates of Br-free winners whose only line sat under their `[M+Br]-` ion, which they do
  not commit (the doublet already held by another reading): 8 Good -> Low, 3 tied ones lose the
  displacement strength (under the rule below those 11 read Low either way). A line whose only
  diagnostic isotope is the reagent halogen's heavy one (`81Br`, `13C+81Br`, a two-Br ion's
  `81Br2`; a 13C, 18O, 15N or 33S beside it adds none) under a committed ion of a winner that
  carries no Br counts only on a certificate of >= 3 channels (`cert.n_channels`), where two
  other ions confirm the mass: on two -- one file, two ions and the reagent's own line -- it is
  not enough, and such a certificate reads Low (certified) with no displacement
  strength (this supersedes an earlier rule that counted the line on two channels as on
  three). Lines of the winner's own elements (34S, 37Cl,
  alone or combined -- `13C+37Cl`, `81Br+37Cl` --; the 81Br of a winner that carries Br, which
  pass 7's P / S / Cl box never certifies on the
  pipeline's own runs) count on two channels as on three. The label is not without consequence,
  as the 2026-10-01 entry had it ("the merged ledger's vote decides"): a pair seen in one file
  has no vote, so that file's label sets the pair's merged tier. Measured on the
  full offline replay at the final engine against the same replay with the line counted on two
  channels: the two Orbitrap batches unchanged (every per-file A.run ledger, table and stamp
  byte-identical; neither has a bromide channel); on the TOF 65 of the 835 gate decisions flip
  (45 of them past the time-series check: 39 untied, 6 tied), every one a two-channel certificate
  of a Br-free winner on the reagent's line alone -- 49 Good
  -> Low (certified), 16 tied ones (Low either way) lose the displacement strength; 120 per-file
  rows in 22 of the 28 files change (34 certificate members Good -> Low (certified) and two
  ladder rows Good -> Low (ladder) on the same reading, 75 rows re-read or changing role, five
  isotope lines relabelled, four M0 rows only in their evidence columns); merged rows 2242 ->
  2241, Assigned 454 -> 450 -- C16H19NO4S `[M+Br]-` (m/z 400.022) Assigned -> Candidate and its
  `[M-H]-` pair gone (its one file's certificate no longer displaces the weak C12H23N3O2
  `[M+Br]-` series reading of m/z 320.097, which the end mass gate then clears), C25H36N2O8S
  `[M+NO3]-` Assigned -> Candidate (its `[M+Br]-` peak at m/z 603.134 now read as C23H28N2O17
  `[M-H]-`), 8 merged pairs gone (the two named above -- C16H19NO4S `[M-H]-`, C25H36N2O8S
  `[M+Br]-` -- and 6 dim ones) and 7 new, all dim; 1198 time-series stamp rows change their
  neutral or adduct (0.10 % of the signal; 2226, 0.25 %, by the landing count of the
  isotope-child entry under Changed, which also counts a changed role, ion formula, isotope
  label, stamp source or duplicate flag) and 3513 keep theirs at a shifted consensus m/z.
  Chloroacetic acid is untouched: m/z 172.901 (`[M+Br]-`) and 155.970 (`[M+NO3]-`) stay
  Assigned, read so in 13 of 17 and 14 of 15 files. On the TOF 68 of the 89 passing gate
  decisions rest on a reagent line alone, all on >= 3 channels: 54 get past the time-series check
  (50 at Good (certified), 20 winners) and 14 are skipped as anti-correlated in time (the check
  vetoes 21 % of these passes, 1 of the other 21, 5 %). One of them reads a dim bromide-reagent
  triplet at m/z 422.83 / 424.83 / 426.83, `reagent` at trunk, as a C10H4N2O5S `[M+HBr+Br]-`
  ladder rung at Good (certified), a Candidate in the batch. Pass 7 does not revisit the label:
  in 21 of the 74 committing certificates every member whose ion carried the counted line is
  later cleared or re-read (19 by the isotope audit's carbon count -- that triplet's `[M+Br]-`
  member among them --, 1 by the end mass gate, 1 by the ladder gap-fill), and four members of
  three of them keep Good (certified); three of the four (the anchored
  members) carry "diagnostic isotope envelope confirmed", the fourth, that ladder rung, does not
  (a rung's commentary never does). "Commits" means the certificate's intended members (each
  member's ion is fixed before the commit loop): every passing decision that gets past the
  time-series check commits all of them (74 of 89; the other 15 commit nothing). The pair facts
  keep the line apart from the neutral's own isotope support (`reagent_only_iso`, `chan2`). Pass 0's
  single-channel gates stay on the compound. `tests/test_known_ion_kids.py` (its pass-7 spectra
  built from the scorer's own envelope and scored by the local scorer: the reagent's line on two
  channels and on three, a '13C+81Br' line alone, a winner wanting no envelope, a two-Br ion's
  `81Br` / `81Br2` lines, the winner's own 34S / 37Cl -- alone or as `13C+37Cl` / `81Br+37Cl` --
  and a Br winner's 81Br (on its two-Br bromide cluster too) on two channels, a 34S or 37Cl line
  under an uncommitted ion, a tied certificate on two and on three channels and a tied one of a
  winner wanting no envelope, an order-1 rung's own line; a two-Br ion based on its all-light
  line, as the server bases it).
  ATTRIBUTION on the offline replays (each fix against the replay without it, before option B;
  the landing numbers are the isotope-child entry's under Changed): per-file ledger rows whose
  role, reading, parent, label, list or confidence change (attributed exactly by a replay without
  the residual fix below): the labelled-nitrate Orbitrap 23 (pass 0 18, pass 7 1, and 4 knock-on
  rows: two ions committed later in two files, with a line each), the uronium Orbitrap 30 (all
  pass 0: TPPO's urea adduct and D3's lines), the bromide/nitrate TOF 723 (pass 0 620 -- the
  PFCAs, HNO3 / HNO4 / HO2 and nitrophenol lose their bromide clusters' lines, 28 dim pass-0 rows
  turn Low, one file's calibration core falls under 20 --, pass 7 59, and 44 from the rungs' real
  ions: 32 rungs carry their ion instead of the bare neutral, 12 rows are later commits and lines
  that follow); the ladder rung C7H6N2OP2 `[M+Br]-` keeps its own 81Br line and its commit. The
  gate keyed on the committed ions, against the same replay with the compound-keyed gate: the two
  Orbitrap batches unchanged (every file, table and stamp byte-identical); the TOF 8 of 28 files,
  428 rows -- 8 certificate members Good -> Low (certified); 8 rows re-read, five members and
  three lines that follow them (a Low certificate's members are weak commits that later stages
  re-read: one C8H15ClN3PS3 `[M+NO3]-` member is now a C10H10BrN3O4 reading, one C5H15ClN2P2S2
  `[M-H]-` member a C5H12O7 `[M+Br]-` one, the others an isotope line or unexplained); 9 rows of
  tetrafluoropropionic acid C3H2F4O2 (five M0 rows and four of their lines) committed by pass 3's
  late fluorinated sweep in two files; 12 rows whose other columns alone change -- the commentary
  of six unexplained peaks (members the isotope audit clears anyway) and of the tied C9H9ClP2
  certificate's two members (Low (certified) before and after, now without "diagnostic isotope
  envelope confirmed"), the isotope match score of two lines, the evidence columns of two members
  --; and 391 rows whose displayed `ppm_error_cal` alone shifts by 0.01 ppm in one of those files
  (the offset re-fits on the changed commits; no decision reads the column); per file
  C6H9ClO3S `[M+NO3]-` takes a Low engine confidence in one file; pooled, one dim pair
  appearing (C10H10BrN3O4 `[M+NO3]-`) and three disappearing (C5H15ClN2P2S2 `[M-H]-`, C8H15ClN3PS3 `[M-H]-` / `[M+NO3]-`), 0 merged tier moves;
  1556 time-series stamp rows (0.28 % of the signal) change their stamped ion or its m/z. Pooled:
  see the entry above.

- **The Br doublet spacing of the residual pass is the exact 81Br - 79Br difference.**
  `residual.D_PAIR_BR` was 1.997795, 0.16 mDa below the exact 1.9979535 its +-8 ppm pair
  finder and +-6 ppm residual characterisation centre on; now exact, with a value pin. Only dim
  doublets at the window's rim appear or disappear (per file); the residual tags shift from
  'iso-partner 81Br' toward '37Cl' where a partner sat between the two spacings.
  `tests/test_residual.py`. ATTRIBUTION on the offline replays (this fix against the replay
  without it, before option B; the landing numbers are the isotope-child entry's under Changed):
  per-file rows change in pass 4's dim edge doublets and what re-reads the freed peaks (the
  labelled-nitrate Orbitrap 9, the bromide/nitrate TOF 36; the uronium batch's context caps every
  doublet, so nothing moves there); pooled, the labelled-nitrate Orbitrap 3 dim pairs appear
  or disappear, the TOF 11 (4 merged): ten dim pairs appearing or disappearing -- the ten the
  engine lane measured for this fix alone -- and C15H12N2O4S `[M+Br]-`, the one interaction
  with the line test above: the pair's new row (pass 4, one more file) carries an `81Br(pair)`
  child at 0.78x, which the earlier label reading could not read (expected 0) and the
  whole-label reading puts in band (0.9728 expected).

- **The isotope checks measure a batch whose committed pairs are all carbon-free.**
  Rule C (`batch/iso_checks.py`) raised `KeyError: 'mz'` when no stamped pair
  carried carbon, which stopped the batch run at its evidence stage; it now tests nothing
  there, and REQ, HIGH and rule H run as on any batch. Real batches always carry carbon
  pairs; rule H gives a carbon-free pair (HBr) a line to read.
  `tests/test_halogen_lock_check.py`.

- **The two isotopologues of a bromide water cluster stamped as one line between them.**
  `reagents.build_library` labelled `[Br1+1xH2O]-` (and every halide-core cluster) without
  the core's isotopologue tag, so its 79Br and 81Br lines shared (ion formula, no tag) in
  the batch stamp and were stamped once at their median m/z (97.93 for Br-.H2O), which
  matches neither peak: the TOF's largest water family (8 % of its signal) stayed
  unstamped. The label now carries the tag like the bare core's (`[Br1+1xH2O]- (81Br)`),
  and `timeseries.identified_rows` already reads it. `tests/test_reagent_water.py`.

- **The two O-rich rules read the window the way their reasons say.** `below_assignability`
  for O >= 11 (`tiers.flag_below_assignability`, reason "O>=11, mass-saturated") fired on any
  degenerate window (>= 3 ions), and the O-monster demote's second leg (`plausibility`) matched
  any `MASS-DEGENERATE` note -- two ions included. Once the degeneracy audit counts the commit
  itself, a small high-O/C acid with one competitor reads `MASS-DEGENERATE: 2`: malonic acid,
  C2H4O4 and C3H6O4 on the labelled-nitrate Orbitrap (`[M+^NO3]-`, beside a fluorinated `[M-H]-`)
  fell to Candidate + below assignability, and malonic acid on a TOF -- two channels in
  17-23 files -- stood below assignability because two of its files read density 2. Now the O >= 11 flag reads the audit's `MASS-SATURATED` flag only
  (`tiers._saturated`: more than `degeneracy.SATURATION_DENSITY` plausible formulas, a lower bound
  included), and the O-monster leg reads the tier engine's own "degenerate" window
  (`plausibility._mass_degenerate` = `tiers._degeneracy`: >= 3 plausible ions or saturated) -- a
  unique or two-ion window spares the small polyacids, a crowded one still demotes an O-rich fit
  whatever corroborates it. Reading "saturated" in the O-monster leg too was sized and set aside:
  it kept the same small-acid fixes but also released five O/C >= 1.4 formulas in 5-24-ion windows
  to Assigned (C6H14O9 `[M+Br]-` on 22 TOF files, C5H10ClNO7 `[M+NO3]-` on 10 Orbitrap files).
  Sized on the same-air working set before the change (the census replay of the audit's
  consumers) and the regression runs equal it row for row: labelled nitrate Assigned 646 -> 647,
  ~10k TOF 492 -> 493, uronium unchanged; the test set, every roster winner, the
  cross-instrument metrics and the shift decoy unchanged. The wrong-adduct decoy on the labelled-nitrate channel admits two O-rich
  `[M+Cl]-` fits in two-ion windows (110 -> 112 rows, 23.9 -> 24.3 %): sparing a two-ion window is
  the small-acid fix itself.

- **A batch-level re-read left its time-series stamp without an ion.** The stamping frame borrows
  each merged analyte's `ion_formula` from the per-file ledgers by its (neutral, adduct) key; a
  reading no per-file ledger holds — the reagent-N re-read on the merged frame (C8H14
  `[M+(CH4N2O)H]+` → C9H18N2O `[M+H]+`, the same ion), the amine re-read, now the known-species
  lock — found no key, stamped its peaks with a neutral and no ion, and everything that reads
  `ion_formula` as "identified" (the residual universe, the scorecard's stamp coverage, the
  predicted satellites) took the track for unexplained: every one of the 7 reagent-N re-read rows
  of a 10-file uronium batch, in all 319 spectra, and none of the other 1141. `stamping_frame` now
  derives the ion from the reading itself (`publish.ion_formula_for`) wherever the modal lookup
  finds nothing; a per-file ion still wins where one exists.

- **The tier engine's persistence read was not null-safe** (`tiers.py`, `persist_only`).
  `str(r.get("admitted_by") or "")` gave `"nan"` on a float-NaN cell (NaN is truthy) — False by
  accident on real runs, where the admission gate leaves 4 % of M0 rows unstamped — and raised
  `boolean value of NA is ambiguous` on a `pd.NA` cell, which is why the scorecard's wrong-adducts
  decoy arm had never completed on a negative channel. Now an explicit string test; result-identical
  on real runs (0 of 1314 / 1148 / 2645 ions moved on the three reference channels).

- `scripts/scorecard.py`: the decoy arms are rated by the engine's own `evidence_level` when the
  engine wrote it, so an arm is levelled by the same leveller as the run it bounds; an older
  engine's ledger is still levelled post hoc.

- **A mixed inlet got no calibrants at all.** `profiles.compose` names a
  two-reagent module `Br+NO3`; `reference_ions.get` matched only single-reagent aliases,
  raised, and the trace builder read that as "no reference list", skipping mass-qc and the
  wave entirely — so the mixed-reagent TOF, the case the wave exists for, was the one that
  silently got no mass-axis measurement. `get` now unions the parts: 53 ions and 20 anchors
  on `Br+NO3` against 30 and 11 from nitrate alone, the twelve 79/81Br twin pairs intact,
  an ion certain in both kept once at its stronger grading.

- **The mass wave was fitted in the wrong variable on an Orbitrap.** The mass-qc
  call inside the trace builder passed `tof=True` as a literal, so a trace-first Orbitrap
  run fitted its wave against flight time for an analyser that disperses in frequency.
  `Resolution.is_tof` now reads the basis off the measured width exponent.

- **A wave fit could stand on calibrants it had already discarded.** The clip loop
  recorded each fit against the mask the NEXT clip proposed, so the `min_n` guard the
  docstring promised never held: a real batch returned a degree-2 wave standing on 4
  surviving calibrants out of 7. And `share` divided the survivors' residual by EVERY
  calibrant's spread, two different sets, so any clip flattered it and an outlier in the
  denominator could make noise read as an explained wave — a degree-ZERO fit reported
  "explains 85 %". Both sides now come from the set the fit was judged on.

- **The trace fill gate had no power to do its job.** `ks_uniform` compared a
  trace's members against a uniform ON THEIR OWN RANGE, which divides out the width — the
  only thing separating an ion from a fill. The statistic stopped depending on sigma at all
  (a 1.35 ppm ion and a true fill both read ~0.21-0.25), so `KS * sqrt(n)` was a disguised
  member count: a real ion was called a fill 100 % of the time at 10 members and 94 % at 40,
  silently making the rule "keep an ion only if it occurs in ~37 % of spectra". It also read
  "cannot reject uniform" as "is a fill". The test is now the width, and on that TOF batch
  it takes the positions the trace layer offers from 65 % to 75 % of the cover's ions.

- **The formula search applied its ppm tolerance to the neutral mass, not the ion.**
  `chemistry.candidates_for_peaks` sized its window as `neutral_mass x search_ppm`,
  but every caller passes ion m/z and means the ion's window (the scorer, the z-gate
  and the commit tolerance are all on the ion). On a cluster adduct the neutral is
  lighter than the ion, so the enumeration net was narrower than the search tolerance
  by neutral/ion: 1.8x for H2SO4 . Br- (`search_ppm=12` reached 6.6 ppm on the ion),
  1.6x for H2SO4 . NO3-, 2.3x for acetic acid . Br-; on [M-H]- / [M+H]+ the ratio is ~1
  and nothing changes. Candidates the scorer would have accepted were never
  enumerated, and the peak sat unexplained. The window is now `ion_mz x search_ppm`
  for every adduct, and `tests/test_chemistry.py` probes a neutral at +9.5 / +10.5 ppm
  on the ion through four adducts. A/B measurements are in the pull request.

- **The heteroatom isotopologue gate charged peaks that could never have shown their
  satellite.** `passes.core`'s `_evidence_penalty` subtracts a gate penalty (0.30
  halogen / 0.12 S / 0.12 Si) from `eff_score` whenever a candidate's diagnostic
  satellite — 37Cl, 81Br, 34S, 29Si/30Si — is unconfirmed, and it had no
  observability test: a peak too dim for its satellite to clear the height gate was
  charged exactly like a bright peak whose satellite is genuinely missing. That turns
  "we could not have looked" into evidence against the formula, and because the
  penalty is subtracted before arbitration it hands the peak to a rival. The gate is
  now waived when the predicted satellite height (per-atom abundance × atom count ×
  parent height) falls below `cfg.height_cutoff`; the plain complexity prior still
  applies, because unobservable is not confirmation either — the same reading the
  reference-list rescue already took for a dim 13C ("tentative lead, not confirmed").
  That rescue now asks the shared predicate (`isotopes.satellite_observable`) instead
  of its own inline `0.011 × nC × height`: 13C is 1.07 % per carbon there, 2.7 % lower,
  so a rescue sitting exactly on the floor now lands tentative, and a missing floor
  reads as observable instead of raising.
  The reagent-element branch is deliberately NOT waived: it is about neutral-vs-ion
  ownership of a halogen the reagent also supplies, and the ion's twin is as bright as
  the ion, so brightness never made that question answerable. Measured on two
  trace-first ledgers of a 1057-spectrum TOF sample (nitrate and bromide channels):
  the gate was being charged against an unobservable satellite for 46 % / 34 % of the
  S-bearing winners and 57 % / 42 % of the Si-bearing ones — and for none of the Cl
  and almost none of the Br, whose twins are 32 % and 97 % of the parent and so are
  visible wherever the parent is. 10 % / 8 % of all M0 winners changed effective
  score (by up to 0.12).

- **The Si tier demote stated a refutation that could not have happened.** The rule in
  `tiers.compute_tiers` demotes an uncorroborated silicon formula because "silicon has
  a strong M+1/M+2 twin that must appear if real" — true only when the twin was within
  reach. The tier is unchanged (an uncorroborated formula has no evidence for its
  silicon either way and must not read as Assigned), but on a peak whose twin is
  predicted below the detection floor the reason now says the claim was untestable
  rather than refuted: 39 rows across the two ledgers above. The mono-isotopic P/I and
  partially-fluorinated rules need no such guard — those elements have no minor isotope
  at all, so no brightness could ever have made their count testable.

## [0.9.0] — 2026-09-30 (the v2 fit at the sample's own width, the standard adduct notation, the abstraction and solvent-cluster channels, the privacy scan)

### Changed

- **The local scorer judges a candidate at the sample's own measurement, not at a
  fixed Orbitrap's.** It scored with `score_pattern`, which scaled its mass term
  by a flat 5 ppm and averaged its terms over the lines a candidate *matched* - so
  an envelope that predicted three lines and found one cost nothing, and on a TOF,
  whose ordinary mass error is a whole Orbitrap window, every candidate scored near
  zero and a run committed almost nothing. It now scores with Mascope's
  `score_pattern_v2` and a `PatternScoring` built per sample
  (`io_mascope.scoring_for_sample`): the width and offset fitted from the sample's
  own targeted matches - the library's `fit_mass_accuracy`, falling back to the
  instrument class below eight anchors - and the line-matching window of that class
  (5 ppm Orbitrap, 15 TOF). The peaks frame carries each peak's `signal_to_noise`
  into the score, so a predicted line that is missing is charged where the noise
  says it should have been visible and excused where it says it could not.

  This is the same function, the same fit and the same widths Mascope's own
  assignment engine uses, so a peaky run and an in-app run of one sample can be
  compared as two sets of assignments rather than as two scorers.

  **The library it is built on is the one Mascope 1.10 publishes.** The v2
  scorer, the fit and the widths entered `mascope-tools` after 2026.6.25 and
  reached PyPI with 2026.9.30, which is now the dependency's floor; until that
  release this work lived on a branch pinned to the library by revision, the one
  the reference runs were scored with. The per-peak `signal_to_noise` the score
  reads is sent by a server of the same release; against an older server the
  score runs in its no-SNR mode and charges an absent line on predicted
  abundance alone.

- **A published run says what scored it.** Its config carries `score_version` and
  a `pattern_scoring` block - width, offset, whether the width was fitted or the
  instrument class's, the anchors behind it, the matching window, the envelope
  floor - in the same keys Mascope's engine stamps on its own runs. Two runs of
  one sample disagreeing is a different fact when they were judged at different
  widths, and neither said so before.

- **The predicted envelope is anchored on the ion's own line.** IsoSpec returns
  the most abundant configuration first, which for a dibromide is the mixed 79/81
  line two mass units above the peak the candidate was proposed for - and every
  index-0 reading downstream (the intensity the envelope is normalised to, the
  score's anchor, `is_base`) then described the wrong line. `anchor_on_monoisotopic`
  puts M0 first, which is also how the network path derives `is_base`, so the two
  backends now agree about which row is the ion's.

- **A run's manifest records the `mascope-tools` version.** The library is the
  scorer - the fit, the isotope prediction and the class widths all come from it -
  so a run's numbers are not reproducible without naming it.

### Added
- `PEAKY_MATCH_PPM` widened the local scorer's line-matching window per run, so a TOF
  reference run (5-15 ppm accuracy) was not emptied by the Orbitrap-sized 5 ppm default.
  **Removed again in the same release**: the window is now the instrument class's
  (`resolve_match_tolerance_ppm`), which is what an operator was saying by setting it.

- **A source-solvent cluster channel for positive-mode sources, kept off the covalent
  grid on purpose.** A low-pressure positive source running on solvent vapour does not
  only protonate single molecules — it builds proton- and hydride-bound CLUSTERS of the
  solvent, and on one EasyIC⁺ acquisition the ethanol dimer `(C2H5OH)2H+` at m/z 93.0911
  was **6.5 % of total signal and about half of everything the run left unexplained**,
  with its ¹³C satellite and the mixed `EtOH·H3O+` (65.0597) unexplained beside it. Peaky
  could not reach them, and must not be taught to: `[(C2H6O)2+H]+` implies the neutral
  C4H12O2, whose DBE is −1, and the grid's chemistry gate is right to refuse it. So the
  clusters get their own enumerated family — `assignment/solvent_clusters.py`, committed
  and locked in pass 0's slot, offline (no scorer is asked; none could be). It enumerates
  the `[Sₙ+H]⁺` and `[Sₙ−H]⁺` ladders and their `−H₂O` condensation rung over the source
  solvents a context declares (`ContextProfile.source_solvents`: water / methanol /
  ethanol / acetone for `easyic`, `uronium` and `ammonium-15n`; the hydride ladder only
  where the context actually has an `[M-H]+` channel). A rung commits only with its
  solvent's **own monomer ion present and ≥0.2 % of the spectrum**, the **rung below
  observed** at exact solvent-mass spacing, and the pass-0 mass gate; a rung that would
  displace a legal covalent reading must additionally be a major ion — and may never
  be a **water** rung at any intensity: every other unit is anchored by its own
  monomer ion and steps by a rare mass difference, while water is anchored by nothing
  and +18.0106 is the commonest difference in a spectrum (26 % of peaks on an
  orange-peel headspace run had such a partner, against 7.7 % for +C2H6O). A rung that
  does displace is tiered **Candidate** with the covalent reading stored in
  `alternatives`. Which readings
  compete is the SOURCE's property and it grows with the profile: `C4H11O2+` is
  protonated butanediol, and `C4H9O+` is protonated C4H8O, hydride-abstracted C4H10O
  *and* — since EasyIC gained `[M-CH3]+` — the methyl loss of pentanol, so the
  alternatives are worked out against the context's own `reagent_adducts` rather
  than a fixed pair. The neutral reported is the SOLVENT on a cluster adduct
  (`C2H6O [M+(C2H6O)H]+`), so the ¹³C satellite is picked up by the ordinary envelope
  sweep. On the acquisition above it explains 10.1 % of total signal and re-reads three
  ions that had been committed as covalent molecules at High confidence. Swept over 232
  other EasyIC and urea per-file ledgers it commits 9 rungs in total; on every urea
  batch measured, and on the orange-peel headspace batches, it commits nothing, because
  those windows start above ethanol's monomer ions and the family refuses a ladder whose
  monomer it cannot see.

- **A cluster-vs-covalent dual note in the EasyIC ambiguity layer.** A proton/hydride-bound
  cluster and its covalent isomer are the same ion with the same isotope pattern, so MS1
  cannot split them — exactly the carbonyl-vs-alcohol situation one ionisation step
  further out. `cleanup.annotate_easyic_ambiguity` gains a fourth case for it, built from
  the same library the commit layer uses so the two cannot describe the chemistry
  differently: an `C4H11O2+` or `C4H9O+` commit in a spectrum carrying a strong solvent
  monomer keeps its covalent reading and records the cluster reading beside it. Unlike the
  other cases it does not skip locked rows — a lock says no pass may *change* a reading,
  and the pass that locked a High grid winner never weighed a cluster reading at all.

- **The EasyIC source-ion library, and the reason its background was being read as
  sample.** On the certified-cylinder run the calibrant's own PAH ladder (C13H8,
  C14H10, C14H12, C15H8, C15H10, C15H12) and most of an air-plasma C/N/O family sat
  in the ledger as **Assigned analytes** in a cylinder that contains none of them.
  The first guess — that the library was simply short of entries — was wrong twice
  over, and the run says so:
  - **The time-series layer already classifies flat background, and it was getting
    the answer backwards.** Those bins are flat to cv_norm 0.06-0.08 against
    1.1-3.8 for every certified analyte, yet the batch run labelled them
    `ambient:variable` at cv_norm 0.53. Cause: the only EasyIC library ions inside
    the 50-200 window were the urea CROSSOVER masses from the other source module —
    0.013 % of TIC with an own cv of 0.93 — and dividing by a trace that moves does
    not remove a common-mode swing, it injects one. **A normaliser now has to clear
    the same bar it is used to judge** (`MAX_NORMALISER_CV` = `FLAT_CV`): if it
    moves more than a flat channel it is rejected, with its own cv reported, and the
    traces stay un-normalised. A real reagent beam clears it easily — fluoranthene
    holds ±5 % through a 12× load swing. With the guard in place those six bins read
    `background:flat` and the certified components keep `ambient:variable`.
  - **The flat-background demote is no longer specific to two channels.** It fired
    only for di-bromide and CO3 commits, so everything else stayed `Assigned` —
    which is where a reader looks. Any flat `Assigned` commit is now capped at
    `Candidate` with the cv in its `tier_reason`. It is armed only when the run
    itself varies (`MIN_VARYING_FRAC`): a steady-state batch is flat everywhere,
    and there flatness distinguishes nothing, so nothing is demoted. On the
    dilution series 54 % of bins vary, and the separation between the two
    populations is 9-65×, nowhere near the threshold.
  - **What is NOT in the library, deliberately.** Naming those PAH and C/N/O
    compositions as reagent ions was the obvious fix and is the wrong one: a
    reagent label is permanent, and anthracene/phenanthrene C14H10 is a primary
    target of any combustion or urban-air run. That is the HIO3 ruling — labelling
    the iodine oxides reagent would have locked away iodic acid. Behaviour
    identifies them, so behaviour tiers them, and in a run where anthracene really
    varies it keeps its tier.
  - Added instead are the ions that can **never** be an analyte: the calibrant's
    acetylene-loss fragments C14H8 / C12H6 (a fragment cannot gain hydrogen, which
    is what separates them from the H-richer ladder above; C14H8 is present and
    flat at cv_norm 0.13 and is now labelled `reagent` rather than committed),
    carbon-free N2+·/N4+·, and hydronium with its water-cluster series — in range
    now that acquisitions start at m/z 17.
  - Net on the 50-200 sample: `Assigned` 140 -> 96, nitrogen-bearing `Assigned`
    16 -> 8, rows carrying a background disposition 9 -> 87, and every certified
    component still `Assigned`. This also absorbs most of the nitrogen-phantom cost
    the abstraction channels added below.

- **The positive-mode abstraction channels `[M-H]+` and `[M-CH3]+` are reachable,
  and `[M-CH3]+` exists at all.** Audited against a certified 18-component
  calibration cylinder, EasyIC's charge-transfer channel was exact (8 of 8
  compounds, |ppm| <= 0.5) while every one of its other channels named a molecule
  that is not in the bottle. Cause: the mechanism plumbing is keyed on deployment
  mechanism ids, and no deployment registers one for a positive-mode abstraction —
  so `ADDUCT_TO_MECH` filtered `[M-H]+` out before the scorer saw it, even though
  the local scoring backend has computed `-H+` all along. The channel was
  *unreachable*, not unscorable. An abstraction ion is also mass- and
  envelope-identical to the protonated form of the neutral one H2 (or one CH4)
  lighter, so with only the `[M+H]+` reading offered, that reading won every time:
  acetone was read as propenal, isoprene as cyclopentadiene, hexanal as C6H10O, and
  the two brightest peaks of the window — the benzyl and methylbenzyl cations — as
  protonated C7H6 and C8H8.
  - Abstraction channels now travel inside `cfg.mechanism_ids` as tagged tokens
    (`io_mascope.LOCAL_MECH_PREFIX`), translated to a local mechanism name in the
    one place ids reach the scorer and stripped in the two places they reach the
    server. Fourteen call sites thread `mechanism_ids` already; a second parameter
    would have had to be added to each, and the one that got missed would lose the
    channel again in silence. They stay out of `ADDUCT_TO_MECH` on purpose: the
    server spells negative deprotonation `-H+` too, so keying `[M-H]+` there would
    make `MECH_TO_ADDUCT` ambiguous.
  - `[M-CH3]+` is new — in `ADDUCT_SHIFTS`, in `_DIFF_TO_ADDUCT` (a channel missing
    there is silently written to the ledger as a deprotonation), and in the EasyIC
    profile and context. It is the cyclic methylsiloxanes' quantifier channel: D4
    281.0511 and D5 355.0699 are 27 kcps and 107 kcps on the certified run, the
    brightest peak of the 210-500 window among them, against `[M+H]+` lines
    carrying 0.5 % of the same compound. Si deliberately stays out of the
    enumeration grid — the siloxanes reach the channel through the pass-0
    `cyclosiloxane` known list, where the commit is already gated on >= 2 channels
    or a confirmed 29Si/30Si envelope.
  - Both channels are MINOR channels, and are never enumerated from. The alias is
    exact, so a good score cannot choose between the readings: on the certified run
    isoprene's `[M-H]+` scores 0.900 against protonated cyclopentadiene's 0.902 on
    the same peak, and hexanal's 0.982 against C6H10O's 0.982. Three consequences,
    each measured on that run rather than argued:
    - Un-penalised, the winner is whatever sorts first. Toluene's protonated line
      93.0699 flipped from the correct `C7H8 [M+H]+` to `C7H10 [M-H]+`. The
      minor-channel ranking penalty sends an exact tie to the protonation reading
      and the flip is gone; a genuinely better abstraction fit can still win by more
      than the penalty.
    - Enumerating candidates FROM these channels turned 59 honestly-unexplained
      peaks into commits, 40 of them nitrogen-bearing neutrals in a
      nitrogen-free cylinder, and gained nothing. The channels are now scored for
      neutrals the run already has (pass 0's known species, pass 5's cross-channel
      search, a reference-list rescue) but never proposed from — the `[M+Br3]-`
      ruling.
    - The minor-channel commit gate's score and series exemptions do not apply to
      them, so cross-channel standing for the neutral is the only way in. A high
      score says the ion composition is right, not which molecule shed which
      radical.
  - Channel COUNT was tried as a tie-break and rejected on measurement: in a
    fragmenting source the spectrum has a peak at nearly every (nominal mass,
    defect) a small CHO formula needs, so C5H6 matches all four channels exactly
    like C5H8 and C6H10O like C6H12O. The count separates nothing and a prior keyed
    on it fires on both sides of every tie.
  - Net on the certified mixture, same two samples, same peaks: 9 of 15 components
    named correctly before, 11 of 15 after (D4 and D5 gained), no regression on any
    quantifier or secondary channel, and unexplained peaks down 291 -> 247 and
    108 -> 59. D4 and D5 also reclaim their own ²⁹Si/³⁰Si satellites, evicting five
    sodium-adduct commits that had been sitting on them, two of them `Assigned`.
    The three hydride components (acetone, isoprene, hexanal) are unchanged and
    still read as the neutral two hydrogens lighter: that degeneracy is not
    resolvable from one spectrum, and what stands between the reader and the wrong
    molecule is `cleanup.annotate_easyic_ambiguity`'s dual-reading note. **Known
    cost:** nitrogen-bearing neutrals rose from 62 to 89 in the 50-200 sample and 58
    to 72 in 210-500 — every one of them wrong in a nitrogen-free cylinder. They are
    the air-plasma CxNyOz+ source ions that `_EASYIC_SOURCE_IONS` does not label, so
    the peaks are open to any grid formula; the new channels widen the opening
    rather than create it.
  - With the network scorer forced on (`PEAKY_LOCAL_SCORING=0`) these channels
    cannot be scored at all; the run now says so once per sample instead of
    dropping a declared channel without a word.

- **A privacy scan that refuses internal identifiers, run by the suite and by CI.**
  Peaky is public; the servers, workspaces, datasets and batches a run touches are
  not. The rule was applied by hand three times and missed once, when a stacked pull
  request raced the scrub and put a server name, a workspace name and a batch id
  into a test comment. `scripts/privacy_scan.py` now matches the SHAPE of an
  internal identifier — a service hostname, a private network address, a
  16-character Mascope id, a date-ranged batch name, a workspace named after a
  person — and `tests/test_privacy.py` runs it over every tracked file, so it is
  part of the required suite, and it sees files that are only staged as well as
  tracked ones. A pull request's own title and body are not files, so no file check
  can see them — the same scanner reads them from stdin (`--stdin`), and wiring that
  into CI follows separately. The rules match shapes and never a list of real names — a denylist would have to live in
  this public repository to work, publishing exactly what it hides — so a
  deliberate stand-in that must keep the shape carries a `privacy-ok: <reason>`
  comment. The one finding the new scan turned up in the existing tree, a
  date-ranged batch name in `tests/test_reflists.py`, is neutralized; the assertions
  are unchanged.

### Changed

- **Mechanisms are spelled in the standard adduct notation, and `mascope-tools`
  moves to the release that reads it.** Mascope 1.10 stores and returns every
  ionization mechanism as chemists write the ion - `[M+H]+`, `[M-H]-`, `[M+Br]-`,
  `[M]+.` - and its `mascope-tools` (2026.9.30) reads the legacy
  `<operation><moiety><moiety charge>` spelling by its grammar, under which the
  strings peaky used to hand the scorer for a subtraction meant the opposite ion:
  `-H-` for `[M-H]-` is a hydride removed, a cation, and `-H+` for `[M-H]+` a
  proton removed, an anion. So peaky now speaks the standard notation wherever a
  mechanism is named. `adduct_to_mech` is the label's one spelling through the
  library's `standard_notation` (terms in the library's order: `[M+(CH4N2O)H]+`
  as `[M+CH4N2O+H]+`, `[M+HBr+Br]-` as `[M+Br+HBr]-`), `ADDUCT_TO_MECH` maps each
  label to that spelling, and the abstraction channels ride their tokens as
  `[M-H]+` / `[M-CH3]+`. What comes back from a server is read by the mechanism
  it names, whichever notation the row stores: `resolve_mechanism_ids`,
  `detect_adducts`, the mass-error anchors and `_mechanism_names` all go through
  the library's `mechanism_key`, so a server before 1.10 (`-H+`) and one from
  1.10 on (`[M-H]-`) both work, and the sign rewrite `_mechanism_names` used to
  do by the row's polarity is gone - it would now turn a deprotonation into a
  hydride abstraction. A row whose polarity column contradicts its spelling is
  scored as it reads, the way the server reads it, and logged. Nothing about
  what is scored changes: the same ions, the same envelopes. The ceiling that
  held `mascope-tools` below 2026.9.24 comes off with it; the floor is the
  library Mascope 1.10 publishes.

### Fixed

- **`peaky batch --help` and `peaky pool --help` crashed** with `TypeError: %o format:
  an integer is required, not dict`. argparse %-expands every help string, and the
  `--residual` help (shared by both subcommands) wrote its "50%" with an f-string
  `{...:.0%}`, so a bare `%` reached argparse's formatter; every other percent in
  `cli.py` was already `%%`. The literal is now escaped like its neighbours, and
  `tests/test_cli.py` renders the help of every parser — the top level, each subcommand
  and each nested `curate` verb — so a bare `%` in a help string fails the suite instead
  of the user's `--help`.

- **`tests/test_privacy.py` failed on Windows**, with 177 `mascope-id` findings in
  `tests/fixtures/match_tree.json`, the one file the privacy scan allowlists.
  `scan_file` compared `str()` of the repo-relative path with `ALLOWED_PATHS`; on
  Windows that string is `\`-separated, while the allowlist, like `git ls-files`,
  spells paths with `/`, so the fixture was scanned there and nowhere else, and CI,
  which runs on Linux, stayed green. The path is now compared, and reported, in its
  `/` form on every OS, whether the scan walks the tree or is handed a file, so a
  finding names a file the same way everywhere and in the spelling `ALLOWED_PATHS`
  takes. The suite pins it with a pure Windows path, which behaves the same on every
  OS, so a regression fails the Linux run too.

## [0.8.0] — 2026-09-13 (per-peak admission, batch-derived floor, trace-stamped time series, the merge vote, the residual stage)

### Added

- **The residual stage: a targeted second selection after the cover's merge.**
  The presence cover stops on marginal gain, so a tail of universe bins is never in
  any assigned file — 18 % of 4702 bins on a 6154-sample uronium campaign, almost all of it the noise-edge tail, but 36 of them reaching 1–3.4 kcps
  somewhere — and nothing in that tail can ever enter the ledger. `peaky batch` /
  `pool` now run a second, targeted selection once the cover is assigned, merged and
  stamped (`sampling.residual_universe` + `select_residual_cover`,
  `assign_batch.run(residual=...)`): a universe bin is a target when it is absent
  from every assigned file, unexplained by the whole-batch stamp (an isotope
  satellite or reagent line the stamp names is not re-targeted) and bright somewhere
  — at least `--residual-min-x-edge` (5) × *that* sample's own noise edge, never below
  the run's admission-gate multiple, or `--residual-min-cps` as an absolute floor. A
  sample counts for a bin only where the bin stands at ≥ 50 % of its maximum (and
  above that file's gate), the greedy cover over that relation stops at
  `--residual-k-max` (10) picks or when the next sample adds no bin, and the picks go
  through the same per-file path (serial or the pool, same cfg and offsets). `align()`
  then runs ONCE over every per-file ledger, cover and residual together, so the
  merged ledger, the trace reconciliation and the time-series stamp include them.
  Provenance: merged rows carry `stage` (`cover` if any cover file holds the ion,
  else `residual`), `tables/selected_samples.csv` gains the picks with role
  `residual` (numbered on), `tables/residual_bins.csv` lists the targets with the pick
  that carries each, `batch_summary.json['selection']['residual']` records the funnel
  (`n_uncovered` / `n_explained` / `n_below_floor` / `n_bins_residual`), the floor,
  `k`, `coverage_of_residual`, `stop_reason` and `sample_ids` (plus
  `n_files_by_stage`, `merged_by_stage`, a `stage` per `per_file` row), `n_files` and
  `sample_ids` count both stages, the report cover and Methods page describe the
  stage, and the progress window counts the extra files on (`[phase] residual`). ON
  by default; `--no-residual` reproduces the cover-only run exactly (no `stage`
  column, no residual block, no extra file), and serial vs pool output stays
  byte-identical either way. Measured on the campaign above (manual, 21 files at 50 %
  of the maximum): 6 Assigned + 10 Candidate + 8 isotope satellites of already-assigned
  parents + 1 sidelobe + 11 unexplained out of the 36 bright bins, ~4 min per file.
  `timeseries.bin_ids` (new) is the row-aligned bin rule `build_matrix` now pivots on,
  so the residual universe is read off the long table, bin by bin, at a fraction of
  the dense matrix's memory and can never bin differently from the cover.
  **Sidelobe guard.** A live run on a 1397-sample Ur+ batch of the same campaign spent one of
  its five residual files on a bin the per-file cleanup then labelled an FT ringing
  sidelobe (1 mDa from a 584 kcps peak). Residual candidates are now tiered against a
  saturating neighbour as `flag_sidelobe_channels` tiers a channel — except that a
  neighbour qualifies by its maximum, not the batch median: the live parent (700 kcps
  at most) has a 15.6 kcps median over the 1397 samples and rings only in the plume,
  1.5 mDa from its sidelobe: a candidate/neighbour height ratio locked across ≥ 20
  shared samples (cv < 0.08, the neighbour ≥ 50 kcps and ≥ 100× over them) is a
  confirmed sidelobe and is dropped
  (`n_sidelobe`, rows kept in `residual_bins.csv` with `tier = 'sidelobe'`); a
  candidate that only meets cleanup's static rule in the sample where it peaks, with
  too few shared samples to test the ratio, is a *suspect* (`n_suspect`) — kept,
  because a real ion near a bright peak does get assigned, but covered last: the
  residual cover's gain is lexicographic, one clean bin outranks any number of
  suspects. `residual_bins.csv` gains `tier`, `sidelobe_of`, `n_pairs`, `ratio_cv`.
  The report cover now says "15 files (10 cover + 5 residual)" and previews both
  stages (5 cover rows and 3 residual rows, each with an "and N more" line) instead of
  the first 8 picks, which never reached the residual ones; without a residual stage
  it reads as before.

### Changed

- **The progress window opens by default at an interactive terminal.** `--progress`
  is no longer an opt-in switch: `peaky assign` / `batch` / `pool` open the window
  whenever a person is at a tty, and the flag became `--progress` / `--no-progress`
  (tri-state, defaulting to unset) so a run can force it either way. `PEAKY_PROGRESS=0`
  is the env off switch, `PEAKY_PROGRESS=1` the env on switch, and an explicit flag
  beats the env. The default is deliberately interactive-only — a pipe, a CI job, an
  MCP or skill-driven run has nobody to read a window and its terminal fallback would
  write `[progress]` lines into captured output — so scripted runs are unchanged.
  Relatedly, the "no usable display, falling back to terminal status" note now prints
  only when the window was actually ASKED for; defaulted on, the one-line status
  speaks for itself instead of complaining on every run. The hold stays bounded by
  `PEAKY_PROGRESS_HOLD_S` seconds (default 600; `0` disables it) and Ctrl-C still
  closes it at once; when it applies is widened under *Fixed* below. macOS still goes
  straight to the terminal status.
- **The progress window's stats panel is live.** It was filled only by the returned
  summary at the very end — every row read `--` for the whole run — so a window that
  closed on finishing never showed a number at all. `progress.py` now also reads the
  two summary lines `assign.run` logs as each file finishes (`[run] tiers {...}` and
  `[run] stats {...}`, the M0 tier counts and `ledger.stats` + the admission counts)
  and shows running per-file totals while the files are assigned: samples done, M0
  (sum), tiers (sum), the unexplained-peak share, peaks admitted by persistence. The
  merge-level rows (merged M0, tiers, in all files, single-file, formula
  disagreements) read `pending merge` until the merge, take a provisional reading from
  the `DONE:` line through the cluster / Van Krevelen / report tail, and are replaced
  by the exact summary when the run finishes — the final numbers are still never
  parsed. A file counts once, when its stats line lands; a line that fails to parse is
  not counted. `peaky assign` gets its coverage rows as soon as its one stats line
  lands, ahead of the report writes. The terminal fallback is unchanged (one line per
  sample). `tests/test_progress.py` replays the log of a 15-file uronium run whose
  window sat on `--` for 74 minutes and checks the totals against an independent parse.

- **The admission table is per PEAK, and the lookup is the table's own rule.**
  `admission.bin_occurrence` no longer gap-clusters the batch into bins: it is built on
  the new `batch/traces.PeakIndex`, and every batch peak's `occurrence` is the fraction
  of spectra holding a peak within ±tolerance of *its* m/z (one O(n) sweep over the
  m/z-sorted batch, one peak per spectrum; the window is ±max(tol ppm, 1.5 mDa), the
  stamp's own floor). `lookup_occurrence` answers a ledger peak by exactly that rule, so
  construction and lookup cannot disagree. The persistence threshold (`auto`) is Otsu's
  split of that distribution weighted so each TRACE counts once (each peak by one over
  its spectrum count): it reproduces the former bin-table split to ±0.02 on four
  Orbitrap modes and reads 0.38 instead of 0.44 on a TOF batch; unweighted, the
  per-peak histogram is dominated by persistent ions and splits ~0.1 too high.
  `batch_summary.json['admission']` reports `n_peaks`, `n_persistent_peaks` and
  `n_persistent_traces` (the trace-weighted count, ≈ the number of persistent ions)
  in place of `n_bins` / `n_persistent_bins`, which counted bins under a rule the
  admission decision did not use.
- **The brightness floor is derived from the batch by default.** An unset
  `height_cutoff_x_edge` now resolves to the policy token `"auto"`
  (`passes.config.AUTO_HEIGHT_CUTOFF_X_EDGE`); `--height-cutoff-x-edge auto` asks for
  it explicitly and a reagent profile may carry it. On a batch, `assign_batch.run`
  resolves it to a number from the batch's own peaks
  (`admission.derive_height_cutoff_x_edge`), on two conditions: the picker must pick
  INTO the noise — more than 5 in 10 000 of the batch's peaks sit below 0.75× their
  sample's 1st-percentile edge; a hard-threshold picker leaves essentially nothing under
  its edge — and then the floor is the smallest of 1 / 1.5 / 2 / 3 / 5 / 8 / 12 / 20 at
  which the peaks it would admit are at most 20 % transient (occurrence below the
  persistence threshold). The number is stamped on the cfg every per-file run copies
  and recorded with its source, both statistics and the whole transient-share table
  (`batch_summary.json` `height_cutoff_x_edge`, `height_cutoff_x_edge_source`, `gate`).
  A single sample with no batch reads `"auto"` as 1.0 (`DEFAULT_HEIGHT_CUTOFF_X_EDGE`),
  and so does a batch too short for a persistence table (with a source saying why).
  Measured live on five batches of two instruments: every Orbitrap mode keeps exactly
  1.0 (tail share ≤ 1 in 10 000; three modes 8–16 % transient at 1×); the TOF (tail
  share 31 in 10 000, 34 % transient at 1×) lands at 5× (17 %; inside the recall
  plateau of the live sweep
  — 17 of 18 findable target ions from 5× up — though below its 8–12× precision
  optimum, which a site pins in its profile). The tail condition exists because the
  reagent-in-range Orbitrap mode is 50 % transient at 1× (the reagent ion's noise skirt
  plus a scan-edge pile-up) and the share alone raised it to 2×, which removed 45
  pile-up rows and 12 skirt rows but also 14 multi-file Assigned ions at 1–2× the edge
  (a C6H12O `[M+H]+` seen in 9 of 27 files among them) — there the edge is the picker's
  relative threshold under a huge reagent ion, not noise. The reproducibility manifest
  fingerprints the *token* for an unset multiple, never the derived number (which is
  run-derived, like the persistence threshold, and lives in `counts`).
- **The batch time series is stamped from each ion's TRACE, not from the merge
  anchor.** Between the merge and `annotate_peaks`, `timeseries.recentre_ledger`
  re-centres every merged row on its own trace (`PeakIndex.mean_shift` from the
  anchor, at most 10 ppm; an anchor covering < 10 % of the spectra that wants to move
  > 6 ppm must be seen in ≥ 2 files or be Assigned), `collapse_trace_labels` collapses
  rows whose trace centres fall within the merge tolerance onto one winner (the
  merge's own ordering: most assigned files, then tier, then `ion_score`, with
  proximity to the trace centre only as a deterministic tie-break — never
  `ion_score` first, which is per-file and blind to reproducibility, and never
  proximity before the score, which on theory-snapped TOF anchors carries no
  information and lost the known monomer C10H16O9 to a one-file competitor), and
  `stamp_tolerance` sizes the stamping window to the batch's own per-ion scatter (2.5 ×
  the third quartile of the per-trace robust scatter, between 1× and 2× the merge
  tolerance). The merged ledger gains `mz_anchor`, `mz_trace`, `trace_offset_ppm`,
  `trace_cov_anchor`, `trace_cov`, `trace_moved`, `trace_guarded`, `trace_id` and
  `trace_role` (`single` / `winner` / `collapsed`; nothing is dropped);
  `_batch_ts.parquet`'s `ion_mz` is now the trace centre; `batch_summary.json['traces']`
  records the counts, the scatter and the window. Why: on a TOF the assignment snaps
  the merge anchor to theory (a formula is only committed where a sample's draw lands
  near it) while the ion's trace sits several ppm away — 22.6 % of one 230-spectrum TOF
  batch's anchors were outside their own trace's window and 26.8 % of its well-populated
  rows shared a trace with a competing label. Measured on that batch's real runs
  (`scripts/eval_trace_stamping.py`): mean stamped coverage over all ions 0.422 → 0.488
  with 38 % of ions gaining more than 5 points and 3.7 % losing, the highly oxygenated
  monomer C10H16O9 0.135 → 0.857, window ±9.5 ppm; two Orbitrap batches moved by
  0.16–0.34 ppm and changed nothing (0.754 → 0.754, 0.542 → 0.542; window ±6 ppm) —
  the no-op that validates the diagnosis.
- **Reference-list context tags are resolved from the batch name, the DATASET name and
  the reagent label** (`assign_batch.run`, the pooled pipeline and the report all pass
  the dataset), and the phrase "AP oxidation" (also `ap-oxidation` / `ap_oxidation`)
  unlocks the alpha-pinene and monoterpene contexts. On a campaign whose batch names
  describe instrument and reagent the chemistry lives only in the dataset name, and the
  alpha-pinene HOM reference list had been silently inactive on alpha-pinene data.
- **The positive pass-0 `cyclosiloxane` and `indoor_sulfur` families apply to EVERY
  positive context**, not only to the labelled-ammonium runs they were seeded from:
  `directors._known_species("positive", …)` returns them regardless of context, so
  uronium and EasyIC runs now also get `known:` locks for D3–D7 / L2–L5 siloxanes and
  for the benzothiazole / DMSO / thiophene / sulfolane / NBBS set. The commit gates are
  unchanged (≥2 channels, or a confirmed ²⁹Si/³⁰Si envelope + the Si-count M+1 check,
  or a confirmed ³⁴S envelope), so this adds locks only where the evidence is already
  there — but a previously Candidate D4 or benzothiazole can now come out Assigned.
- **The pass-4 halogen cap applies in every context, not just positive ones.**
  `residual.stage_a_iso_pairs` drops a ~1.998-Da doublet whenever the context caps that
  halogen at zero (`max_Br` = `max_Cl` = 0) — the rule is written against the context
  profile, so any halogen-free context gets it.
- **The labelled-nitrogen ¹⁴N envelope line is emitted for every `^N`-bearing ion**, so
  it reaches the ¹⁵N-NITRATE profile as well as the ammonium one it was built for: a
  `[M+^NO3]⁻` cluster now predicts a −0.997 Da satellite at `(1 − purity)/purity` of M0
  and `complete_isotope_envelopes` will claim it. **Caveat, to be validated on a
  labelled-nitrate batch:** a labelled-nitrate source can carry a *real* `[X+¹⁴NO₃]⁻`
  analyte channel from the reagent's unlabelled fraction, and it sits at exactly that
  mass and at a comparable 0.6–7 % of the labelled cluster. Such a channel would now be
  attached as an isotope child of the labelled reading rather than standing as its own
  M0. Gating the line per profile is deliberately NOT done here (see the open items).
- `ReagentProfile.purity` is no longer inert. `assign.run` publishes it
  (`isotopes.set_label_purity`) and it now drives BOTH the local scorer's
  `predict_isotopes` call and peaky's own envelope predictor; `isotopes.LABEL_PURITY_15N`
  remains the default. Behaviour-neutral at 0.98, which is also mascope_tools' default.

- **Batch sample selection is one greedy presence set-cover** (`sampling.
  select_cover_samples`, `docs/SAMPLING.md`), replacing the 5-time-spaced+max-TIC
  rule and the brightest arg-max cover. Universe = the batch's m/z bins present
  in ≥ 2 samples — **no height floor**, because the peak picker's detection edge
  spans ~1000× between instruments and modes (0.8 cps on a TOF, ~800 cps on an
  Orbitrap mode with the reagent ion in range), so any absolute floor is a no-op
  on one and blinds the selector on another. Each pick is the sample holding the
  most not-yet-covered bins; the run stops when the next pick would add
  < `--min-gain` (0.5 %) after `--k-min` (6) picks, and `--k-max` (30) is a
  flagged budget rather than a target. The merge keeps whatever any assigned
  sample contained and nothing else, so this selection is what decides recall:
  on a pooled 5036-sample field-campaign table the cover lands at k = 15 and
  holds 94 % of the rare (< 5 % prevalence) ions of a dedicated sub-batch run,
  vs 54 % for the old default and 91 % for the old 12-sample arg-max cap.
  `pool` runs the same single cover over the pooled table (a loud group cannot
  hog a presence objective; per-group achieved coverage is recorded) instead of
  a per-group union. `batch_summary.json` / `run_manifest.json` gain a
  `selection` block (`k`, `n_bins`, `achieved_coverage`, `stop_reason`,
  `next_gain`, `tol_ppm`, `coverage_by_group`); `tables/selected_samples.csv` is
  now in pick order with `pick`, `role` (`cover` / `pad`), `bins_new`,
  `coverage`. `sampling.BATCH_TOL_PPM` (6 ppm) is the one m/z binning tolerance
  for every batch-level operation — the selector bins on it and
  `assign_batch.DEFAULT_TOL_PPM` *is* it, so selection and merge bin identically.
- **Height thresholds in the passes are multiples of the sample's own noise
  edge**, not absolute cps. `assign.run` computes `noise_edge_cps` (the 1st
  percentile of the sample's picked heights) once per sample; `PassConfig.
  height_cutoff` is now a read-only property = `height_cutoff_x_edge` (`None` =
  unset, resolving to 1.0) × that edge, with `height_cutoff_cps` as an override
  for offline callers. `peaky assign --height-cutoff` becomes that override
  (default none) and `--height-cutoff-x-edge` sets the multiple; the MCP
  `assign_sample(height_cutoff=)` likewise. Per-file `noise_edge_cps` and the
  resolved gate `height_gate_cps` are recorded in `batch_summary.json`
  (`height_cutoff_cps` in `run_manifest.json['config']` stays the knob).
- **Eight formula-hunting sites draw their candidates from the admission gate
  instead of brightness alone**: the pass-1 grid, pass-2 series growth, pass-3
  contaminant families and pass-3's two cluster resolvers (HX, acid·I₂) — those
  five share `directors._target_peaks`, so one gate call covers them all — plus
  the pass-6 ladder gap-fill, residual stage B and the siloxane ladder (its work
  set *and* its seed test — the lowest rung of a weak ladder is exactly a
  persistent sub-gate peak, and a brightness-only seed test left it a 2-member
  run). Still brightness-only, a documented follow-up: residual stage A, the
  reflist rescue, pass-3's series *detection* statistics (`series_detect`) and
  the isotope-satellite tests in `passes/postprocess`. Re-derive the gated set
  from the callers of `_target_peaks`, not from a grep for `admissible(`.
  The admission table joins selection and the merge on `sampling.BATCH_TOL_PPM`
  (above), so `batch` and `assign --ts-batch` bin a peak the same way.

### Removed

- `peaky batch --select / --coverage-target / --height-floor` and
  `peaky pool --coverage-target / --height-floor` (`--k-max` stays, default 30;
  `--k-min` / `--min-gain` added to both). `sampling.select_representative_samples`,
  `select_brightest_coverage_samples`, `select_pooled_union` and the `*_sample_ids`
  wrappers; `assign_batch.run(select=, coverage_target=, height_floor=, n_time=,
  include_max_tic=)`, `pipeline.run_batch(select=, …)`, `run_pooled_batches(
  coverage_target=, height_floor=)`; `PassConfig(height_cutoff=)` (use
  `height_cutoff_cps=`); the MCP `run_batch(select=)` (now `k_max=`).

### Fixed

- **The deep-series tie-break no longer depends on `PYTHONHASHSEED`** (#8). Residual
  stage B collected its anchors into a set and `series_gka.propose_for_peak` walked that
  set, so when two anchors reached the same candidate with identical support and mass
  error (C4H6O4 + CH2 and C6H10O4 − CH2 both give C5H8O4) the anchor named in the Pass-4
  commentary was whichever the set yielded first — a different one per process. The
  formula, score and tier never varied; the ledger bytes did, against the determinism
  contract in `ARCHITECTURE.md`. `propose_for_peak` now walks the anchors in sorted order
  and breaks a support / ppm tie by the fewest steps, then the anchor, unit and adduct
  text, so its result is a pure function of its arguments and the nearest anchor is the
  one recorded; pass 5 walks its anchors sorted too. `tests/test_determinism_assign.py`
  drives stage B in subprocesses under six different hash seeds and requires byte-identical
  ledgers (on the previous code the same six seeds named three different anchors).
- **`peaky batch --batch` settles the batch ONCE, and the time series can no longer
  pool sibling batches.** The SDK matches a plain string as a case-insensitive literal
  SUBSTRING and applied that rule differently on the two calls a batch run makes:
  `load_peaks` (the time series) kept *every* batch the string occurred in, while
  `samples.list` (the roster) demanded a unique match. On a dataset where one batch's
  name is a prefix of its siblings' (`Site A Ur 122-600` beside `Site A Ur 122-600 11`
  and `... wind zone 1`), `--batch "Site A Ur 122-600"` silently pooled all three
  batches' peaks into the time series and then died at the roster with "Multiple
  batchs matching"; addressed by id, the roster resolved but the time series found
  nothing and the run died with "no peaks for batch". `io_mascope.resolve_batch` now
  settles `--batch` up front — an exact batch id, else an exact (case-insensitive)
  name, else a unique literal substring; an ambiguous string raises with the
  candidates, before any run folder exists — and both fetchers go through it: the
  roster is asked by id and the time series by the resolved name with `exact=True`.
  A name several batches in the dataset share is refused for the time series (the
  SDK loader addresses batches by name only, so it cannot be isolated) rather than
  pooled. The resolved DISPLAY name now titles the run folder, the report cover,
  `batch_summary.json` and the manifest even when the run was addressed by id (the
  id is recorded beside it as `input.batch_id` / `RunContext.batch_id`), so the
  `--batch <id> --ts <parquet>` workaround no longer produces a folder named after
  an opaque id. `peaky list samples --batch` and the MCP `list_samples` / `run_batch`
  tools take a name or id the same way; `peaky list batches` and the regex-driven
  `peaky pool` are unchanged.
- **The merge is a vote, and the merged row shows it.** `assign_batch.align` now
  decides each m/z cluster in two stages. *Which ion*: the ion (neutral + adduct
  composition, `_ion_key`) carried by the most FILES wins, with the Assigned-file
  count and `ion_score` only as tie-breaks (the order `collapse_trace_labels`
  already used for competing labels on one trace) and the ion's own text as the
  last key, so serial and parallel runs stay byte-identical. *Which label of it*:
  the reading Assigned in the most files — on a same-ion pair such as
  `C13H14O4 [M+NH4]+` vs `C13H17NO4 [M+H]+` (the reagent-N isobar) the tier engine
  marks a file Assigned only when a discriminating channel was present and
  Candidate when it had nothing to decide with, so counting Candidate files would
  be counting silence. The previous rule ranked the Assigned-file count first for
  everything, so one file's Assigned reading outvoted many files' Candidate
  reading of a *different* ion: on a 15-file uronium run 12 of the 73 split
  clusters were decided by a minority, and nothing on the merged row said so; of
  those 73, 43 were two labels of one ion and 30 different ions, and in 16 of the
  43 a pure count would have handed the ion to a label nobody had corroborated.
  A curated identity — a reference-list rescue or the pass-0 known-species list
  (`_curated_neutrals`) — is exempt from the file count, not from corroboration:
  Assigned in at least one file and in no fewer files than any grid ion, it is
  not outvoted by grid guesses. On that run the D7 cyclosiloxane urea adduct at m/z
  579.171 and tricresyl phosphate at 429.157, each locked in one file, would
  otherwise have lost to an O14 / N4O10 grid formula the per-file engine itself
  flags as implausible (Candidate in every file); sulfolane at 181.065, from the
  same list in one file, met fluorenone `C13H8O [M+H]+` Assigned in nine, and the
  count decided that one. (`certified:` neutrals get no exemption: a multi-channel
  certification is the file's own evidence for a grid formula, already credited by
  its tier.) The merged row records the vote — `n_files_ion` and `n_files_winner`
  (files carrying the winning ion / reading; `n_files` is the cluster),
  `alternatives` (the losing readings, best first: `C15H25N [M+H]+ x1 Candidate
  0.97`), `ion_agree` beside `formula_agree` (a same-ion label split is not a
  spectral disagreement), and a `tier_reason` note whenever the exemption or a
  corroboration-over-count choice decided it — and `batch_summary.json` adds
  `ion_disagreements` next to `formula_disagreements`.
- **The hydrocarbon-on-N-cluster re-read is decided once per batch.**
  `cleanup.relabel_reagent_n_adducts` re-reads a pure hydrocarbon seen via
  `[M+NH4]+` / uronium as `[M+H]+` of the N-heterocycle unless the hydrocarbon also
  shows its own `[M+H]+` — a presence test that, per file, flips with S/N: on the
  same run `C15H22 [M+NH4]+` was kept in the fourteen files holding
  `C15H22 [M+H]+` and re-read to `C15H25N [M+H]+` in the one that did not (the stage
  fired 31–52 times per file), a disagreement the spectra never had and, for the
  vote, a phantom minority. A batch now runs the per-file stage off
  (`assign.run(reagent_n_relabel=False)`, set by `assign_batch.run`) and applies the
  same rule once to the merged ledger, where every file's `[M+H]+` rows are pooled.
  Single-sample runs are unchanged.
- **The merged ledger explains its own re-reads.** The merged row carries
  `tier_reason`, so the batch-level gates' notes land on the row a reader sees — a
  merged formula could differ from every per-file reading with nothing on the row
  to say why (`cleanup._note` found no such column and wrote nothing). The
  reagent-N note names the reading it replaced
  (`re-read C11H20 [M+(CH4N2O)H]+ as [M+H]+ of C12H24N2O: …`), and
  `batch_summary.json["merge_gates"]` records both gates' counts.
- **An explicitly requested progress window closed unread when the run was launched
  off a terminal.** The post-run hold was gated on a tty alone, so `setsid nohup peaky
  batch ... --progress` with `DISPLAY` set opened a real window on the desktop and tore
  it down the instant the run finished — 74 minutes of bars, and the stats panel it was
  opened for never visible. `progress.hold_wanted` now holds a finished window at an
  interactive terminal OR wherever the window was asked for explicitly (`--progress`,
  or `PEAKY_PROGRESS` truthy) and a Tk window actually came up — still for at most
  `PEAKY_PROGRESS_HOLD_S` seconds (default 600; `0` disables it), still ended at once
  by Close or Ctrl-C. The implicit default and the terminal fallback never hold, so a
  script or a CI job cannot wait on a window it did not ask for or could not show. The
  `--progress` help text and the README say so.
- **`run_manifest.json` stamped the wrong package version on every run.**
  `peaky.__version__` restated `"0.5.0"` as a literal while `pyproject.toml` had moved
  to `0.7.0`, so `code.package_version` — the field that exists to tell one run folder's
  code from another's — read 0.5.0 on runs produced by 0.7.0 code and could not
  distinguish them at all. `__version__` is no longer declared in `peaky/__init__.py`:
  it is resolved on first access from pyproject's `[project].version` (a source
  checkout or editable install, name-checked so a vendored `peaky/` cannot inherit a
  host tree's version), falling back to `importlib.metadata` for an installed wheel and
  only then to a literal that `tests/test_shim.py` pins to pyproject. Resolution is lazy
  and cached, so `import peaky` stays ~0.1 ms. `git.commit` / `branch` / `dirty` were
  always correct and remain the way to trace an existing run folder.
- **`code.module_versions` is derived from the package, and now names every module.**
  The registry was a hand-written dict in `assignment/assign.py` listing only the
  modules that file imports at module level, so it had gone 17 modules stale — among
  them `traces`, `pipeline`, `sampling` and `assign_batch`, i.e. exactly the per-peak
  admission and presence set-cover selection behaviour, all reporting `None`.
  `assign.module_versions()` now walks the package and reads each module's
  `__version__` from its AST (parsed, never imported: importing 38 modules to read a
  string would drag matplotlib and the Mascope SDK into every run, and `assign.py`
  cannot import the `pipeline` that calls it). All 38 modules are registered, the
  result is cached per process, and `tests/test_provenance.py` asserts the registry
  equals what is on disk — so a new module is fingerprinted without anyone
  remembering to list it. `MODULE_VERSIONS` (the dict) is gone; call
  `module_versions()`. `code.module_hashes` already pinned every file by sha1, so
  past runs stayed reproducible — only the human-readable naming was missing.
- **The repo's version strings are pinned to each other.** A new
  `tests/test_versioning.py` asserts the whole set agrees: `peaky.__version__` and
  `_FALLBACK_VERSION` against pyproject, `uv.lock`'s pin against pyproject (so a bump
  that forgot `uv lock` fails offline, not just under CI's `--frozen`), and
  `CITATION.cff` against the CHANGELOG. `CITATION.cff` deliberately LAGS pyproject —
  it names the last release actually tagged, published and archived, which a citation
  has to resolve to, and as of 0.7.0 in pyproject that is still 0.6.0 — so it is
  checked against a dated `## [x.y.z]` CHANGELOG heading (version and date both) and
  for never running ahead of pyproject, rather than for equality with it. The comment
  in the file now says so outright instead of leaving the gap to read as drift.
  The 0.5.0 section heading, which still read "Unreleased", is retitled to name the
  release and its date (2026-06-30): 0.5.0 was tagged and released, and a released
  section labelled unreleased made this file's own history unreadable.
- **The isotope bookkeeping lost the parent↔satellite link, which made the P/S
  corroboration gate unauditable from a run's own output.** Two halves of one defect,
  measured on a urea-reagent 122–600 Da batch: (a) all 453 `iso_child` rows in one file
  recorded `parent_peak_id` but nothing about WHO that parent is, so reading a satellite meant
  joining it back to the M0 row; and (b) known-species (pass-0) commits wrote
  `isotopologues: []` even when a matched satellite was the evidence that *licensed*
  them. `C8H13O5PS2` (malathion transformation product, −C2H6O) commits at m/z
  285.00145 on a SINGLE ion channel, so it can only have passed the
  organophosphate/-thiophosphate/indoor-sulfur gate — ≥2 ion channels OR a confirmed
  diagnostic ³⁴S/³⁷Cl/⁸¹Br envelope — via the isotope route, and both its satellites
  were picked and attached (¹³C at 286.0048, ³⁴S at 286.9973, expected 286.9972); the
  ledger recorded none of it. Confirming the commit was legitimate took reading
  `directors.py` and computing the +1.99580 ³⁴S offset by hand. Now:
  `attach_isotopologue` stamps the owner's identity onto the satellite
  (`parent_neutral_formula` / `parent_adduct`, new columns beside `parent_peak_id`),
  so every attach path — `complete_isotope_envelopes`, the siloxane/residual/cleanup
  attachers, `displace_to_isotopologue`'s re-parented grandchildren — yields a row
  that reads "³⁴S satellite of C8H13O5PS2 [M+H]+" on its own, and `validate` treats a
  stamp disagreeing with its parent as an I2 violation; the pass-0 commit path records
  the Mascope-scored satellites it rested on, and the isotope-locked chlorinated-paraffin
  recovery records the ³⁷Cl envelope it was locked on; and `tier_reason` now names the
  route, `"; corroborated by 1 ion channel + a confirmed ³⁴S satellite"` versus
  `"; corroborated by 2 ion channels"`, read off the ledger's own columns (channels
  from the M0 rows sharing the neutral, satellites from `isotopologues` **and** from
  the `iso_child` rows pointing back), so it is right on ledgers written before this
  fix too. Re-tiering that batch's untouched ledger reports all three of its
  single-channel isotope-licensed commits (the malathion TP, `C2H6OS`, `C8H7NS2`)
  correctly. The gate
  had not leaked — it was simply impossible to tell from the output.
- **The persistence path was inert at the shipped default, and the TOF ledger was a
  flood.** With `height_cutoff_x_edge = 1.0` the brightness path admitted ~99 % of a
  TOF's picked peaks (0.12 % of admissions came from persistence), and the merged
  ledger of a 230-spectrum TOF batch was 64 % single-file with 70 % formula
  disagreement among multi-file rows. The batch-derived floor (above) raises that
  batch to 5× — the live sweep measured 1988 merged rows instead of 5331, 55 %
  single-file, recall of the known monomers unchanged or better — while leaving the
  Orbitrap modes whose picker already stops at the noise edge at exactly 1.0.
- **A peak could fail to find its own occurrence bin.** The table was built by
  single-linkage chaining (a bin breaks only where consecutive peaks are more than
  the tolerance apart) and read within ±tolerance of the bin's height-weighted centre:
  on a TOF batch 91 % of the persistent bins were wider than the tolerance (median 51
  peaks, one 134 ppm), so a large share of the persistence signal was the chaining and
  3149 rows sitting inside persistent bins were denied the path at one operating point.
  Matching the lookup to the bin span handed a chained bin's persistence to adjacent
  noise; capping the bin width split one ion's jitter cloud across bins. The per-peak
  rule (above) has neither failure.
- **The report cover under-reported the persistence path** by an order of magnitude:
  it counted MERGED rows admitted by persistence (0–3 on real batches), but the merge
  keeps the highest tier then score so those rows almost always lose to a
  height-admitted row in the same bin; per-file admissions were 14–63, and on one batch
  the line was suppressed entirely. The cover now reports the per-file total alongside
  the merged count, and states the batch-derived floor and the trace reconciliation.

- **The batch time series carried a peak once per MATCH, not once per peak.** Mascope's
  peak loaders expand a peak into one row per target isotope it matches
  (`load_peaks` / `samples.get_peaks`, `matches=True` by default), and nothing in the
  batch path folded that back down — so `per_file/_batch_ts.parquet` held two rows for
  every peak two targets claimed: same `sample_item_id`, same `peak_id`, byte-identical
  `mz` / `area` / `height`, only the advisory `target_*` columns differing. Targets
  collide exactly when they imply the SAME ion (a neutral read as `[M+NO3]-` and a
  neutral one HNO3 heavier read as `[M-H]-` are one ion formula), so the pair sits at
  exactly 0.00 ppm and no mass filter separates it. Everything downstream counted the
  peak twice: `build_matrix` sums heights per (sample, m/z bin), so that bin's intensity
  doubled, and a per-trace peak count read **2.0 peaks/sample for a single ion** — which
  reads as two merged ions rather than one peak listed twice. Measured on two field
  batches: 0.29 % and 0.42 % of rows, always pairs. New
  `timeseries.collapse_peak_matches` keys on `(sample_item_id, peak_id)` — or
  `(sample_item_id, mz)` for a frame trimmed to the TS columns — and keeps the
  best-scoring match's `target_*` columns, ranking on the match scores with the target
  ids as a final tie-break so the winner is fixed by content rather than by the order
  the server returned rows in. Row order is preserved and a clean frame comes back
  untouched, so it is a no-op on collapsed input and idempotent; it runs wherever a time
  series enters (`pipeline.load` / `run_batch` / `run_pool` / `generate_report` and
  `assign_batch.run`), which also protects sample selection, the amine gate and sidelobe
  flagging. Existing parquets are repaired on read.

- **A missing `--group-by` value no longer crashes pooled selection.**
  `sampling.select_cover_samples(group_col=…)` now normalises the group labels to
  strings before it sorts them: on pandas ≥ 3 `astype(str)` leaves NaN alone, so a
  group column holding any null value raised `TypeError: '<' not supported between
  instances of 'str' and 'float'`. Ungrouped samples stay selectable — their bins
  are real — and group under `sampling.UNGROUPED` (`"(ungrouped)"`), which no
  per-group report matches.
- **A batch whose peaks all have zero height no longer produces a NaN coverage.**
  Every bin failed both prevalence gates, the universe was empty, and the mean of
  that empty array became the `coverage` column, `selection.achieved_coverage` and
  a bare `NaN` token in `batch_summary.json` (rejected by strict JSON parsers),
  with numpy warnings on the way. An empty universe now returns an empty selection,
  like a batch with no bins at all.
- **The brightest-coverage selector silently never reached its coverage
  target**: every run on disk had assigned exactly `k_max` + 2 samples at
  0.39–0.61 achieved coverage while `batch_summary.json` recorded the *requested*
  0.85. The new selector records the achieved coverage and the stop reason, and
  warns (log, report, summary) when the `k_max` budget binds while the batch is
  still gaining.
- **The absolute 100 cps `height_cutoff` blinded the height-gated passes
  (ladders, siloxane, residual, reflist rescue, isotope-satellite checks) on
  low-edge modes**: it excluded 97 % of picked TOF peaks and 87 % of an EasyIC
  mode's, while being a no-op on modes whose picker edge sits above it. The
  edge-relative gate keeps every picked peak but the bottom 1 % eligible on any
  instrument. The gate also bounds which unassigned peaks pass 1 enumerates, so
  on a TOF batch the primary pass had been committing ~2 grid assignments per
  file; with the edge gate it commits ~370 (self-calibration backbone 220–460
  peaks, median |ppm| 0.87 vs 1.13 before), most of them Candidate-tier leads
  at 1–5× the edge — a TOF ledger now carries that Candidate tail by design.
  `peaky assign --height-cutoff-x-edge` (the single-sample command; `batch` and
  `pool` gate at the 1.0× default) raises the bar when a tighter list is wanted.
  An EasyIC batch went from 63 to 119 merged M0 with no formula disagreements.

- **A reference list's radicals are read off the formula, not the hydrogen count.**
  `reflists.load_catalog` sorted each species into the closed-shell pool (matched by
  default) or the radical pool (skipped unless `include_radicals=True`) by a
  hand-set `radical` flag, and the monoterpene HOM list had set that flag from an
  odd hydrogen count, which is wrong once nitrogen is present. Its 118 organic
  nitrates (C10H15NO8, C10H13NO10, ...), the main HOM class under NOx, sat in the
  radical pool, where the selection prior, the rescue and the report's
  corroboration never looked, and three nitrogen-bearing radicals were matched
  instead. The loader now reads radical status off DBE parity (a half-integer DBE
  is an odd-electron neutral) and treats the flag as a claim, warning when a list
  disagrees. The list's flags are corrected: 573 closed-shell and 257 radicals,
  where they said 458 and 372 (`data_version` 2024.2).

- **The Keller contaminant list holds molecules only.** Nine entries were ions or
  salts: the CN fragment of acetonitrile, the tetrabutylammonium, trityl and
  monomethoxytrityl cations, and five quaternary-ammonium chlorides, four of them
  at a negative DBE. They are dropped. NMP, entered as its protonated ion, is the
  neutral C5H9NO — which puts its [M+H]+ back on the m/z 100.07569 the source
  measured, so the list is 48 of 50 verified against the source masses rather
  than 47 — and acetic and propionic acid are named for the acids rather than the
  iron complexes the source saw. The list goes from 59 species to 50
  (`data_version` 2008.2), the split Mascope's reference seed uses.

- **`peaky assign` unlocks its reference lists.** Only the batch path ever called
  `active_lists`, so a single-sample run passed `reflists_active=None`: the
  selection prior was empty, the rescue-verify pass never fired, and the manifest
  key above — new in this same release, so it never shipped empty — would have
  landed `[]` on the single-sample path. `reflists.activate` is now the single
  unlock step (`resolve_context_tags` → `active_lists`, tags returned so the
  caller can log them), and `cli.cmd_assign`, the MCP `assign_sample` tool,
  `assign_batch.run` and the report path all go through it. A lone sample has no
  batch name — its metadata is the context plus the reagent profile's label, the
  same pair on both single-sample paths — so it activates the always-active
  lab-contaminant list and nothing chemistry-specific unless one of those names a
  chemistry; `peaky batch` is still the way to unlock a HOM list.

- **A formula is validated before its parity is trusted.** `chemistry.dbe` scores
  an element outside the mass table as divalent — sodium acetate comes out at
  DBE 1.5 and would have pooled as a radical with no message — and
  `parse_formula` ignores charge and bracket notation, so an anion written
  `[C10H14NO8]-` would have loaded as a closed-shell neutral. `load_catalog` now
  warns and skips (counted, on `ReferenceList.skipped`) any species whose formula
  uses an unknown element, does not round-trip as a Hill-notation neutral, or has
  a negative DBE. The bundled lists skip nothing.

- **One parity test for the whole package.** `chemistry.odd_electron` is now the
  single DBE-parity helper the closed-shell grid gate (`dbe_ok`), the
  plausibility radical exemption and the reference-list loader all call, instead
  of three copies of the same half-integer test; `dbe_ok` calls a half-integer
  DBE "odd-electron (radical) — blocked on the closed-shell grid" rather than
  "not a valid neutral", which is what the reference lists had always called it.

- `tests/test_peaklists.py` loads every bundled list and fails on a species with
  a negative DBE or a radical claim its parity contradicts, and holds the
  corrected pool to its consumers: an organic nitrate's ion mass is matched by
  `match_by_mass` / `match_assigned` and carried into the selection prior, a real
  nitrogen-bearing radical's is not, and both are only with
  `include_radicals=True`. Mascope keeps the same test on its own copy of the
  lists.

### Added

- **The batch stamp predicts the diagnostic isotope satellites of every merged analyte**
  (`timeseries.predicted_satellite_rows`, called by `stamping_frame`; stamped by
  `annotate_peaks`). A per-file ledger claims a satellite only where that file's picker
  picked it, and the faint diagnostic lines — 15N (0.36 % per N), 18O (0.20 % per O), a
  single 34S / 29Si / 30Si — sit below the picker's ~150–220 cps edge in most files, so a
  parent Assigned in every assigned file still left its 15N / 18O tracks unexplained
  wherever a plume lifted them into view (a 6154-spectrum uronium batch, 15 assigned:
  C12H27O4P [M+(CH4N2O)H]+ and C12H14O [M+NH4]+ Assigned in every ledger with only their
  13C claimed; the 15N line at m/z 328.2013 stood in 109 spectra up to 1.1 kcps and the
  18O line at 194.1425 in 4, picked in none of the 15 files — while a targeted
  single-sample assign of a plume file claimed both, so the per-file logic was right and
  only the batch stamp was blind). The stamp now adds one `iso_child` row per (parent,
  label) for the 13C / 81Br / 37Cl / 15N / 34S / 29Si / 30Si / 18O lines
  (`cleanup.reclaim_satellites`' diagnostic set) of every M0 with a known ion formula, at
  the parent's stamped m/z (its trace centre, so the instrument offset carries over) plus
  the line's exact shift, with the pattern's atom-count-aware relative abundance
  (`chem.isotopes.isotope_pattern`, merged at 0.5 mDa rather than its 6 mDa default,
  which folds 18O into the 13C2 centroid 13 ppm away at m/z 194). Precedence: a satellite
  a per-file ledger observed supersedes the predicted one of the same (ion, label), and no
  predicted row is minted within the stamping window of any known row — an assigned
  analyte at a satellite offset is an analyte. `annotate_peaks` matches every known row
  first (a peak inside any known row's window, winner or one-to-one loser, is never
  offered to a predicted line) and stamps a predicted line only under the per-file
  passes' intensity gate: the parent must be stamped in the **same sample** and
  height / (parent height × rel) must lie in 0.3–3.5; the one-to-one contest then runs
  among the gated candidates, so a shoulder that fails the gate cannot take the label from
  the real satellite. On top of the per-sample gate sits a **track-coherence rule** it
  cannot express: a true satellite's ratio is a constant of nature and passes the window
  in nearly every judged sample, whereas an independent compound on the line fails in
  most and passes in the few where its height happens to fit — measured on two live
  runs, 7 and 8 such tracks at 1–26 % pass share, 24 and 268 mislabelled peaks that the
  per-sample gate alone handed out. Once a line has been judged in ≥ 10 samples (parent
  present, a candidate on the line; `PRED_TRACK_MIN_N`) it keeps its stamps only if ≥ 50 %
  of them passed (`PRED_TRACK_MIN_SHARE`); otherwise the whole track stays unexplained,
  unstamped and unflagged. Lines judged in fewer samples stand on the per-sample gate.
  `_batch_ts.parquet` gains `stamp_source` (`M0` / `observed` / `predicted`);
  `tables/predicted_satellites.csv` audits every predicted line that had a candidate
  (samples judged / passed, pass share, judged, kept, peaks stamped);
  `batch_summary.json['traces']['stamp']` counts the stamped peaks by source
  (`n_iso_observed` apart from `n_iso_predicted`), the predicted tracks stamped / judged /
  rejected and the predicted rows minted and superseded;
  `stamping_frame(..., predict_satellites=False)` restores the observed-only stamp. A track
  explained as a predicted satellite carries an `ion_formula`, so the residual stage (which
  reads the cover's stamp) no longer targets it as an unexplained bin. The per-file ledgers and their coverage figures are untouched. Re-stamped
  offline on three finished batches: every previously stamped peak kept its stamp and its
  `dup_candidate` flag; 6 766 of 969 135 peaks (10-file uronium batch, 60 tracks),
  7 423 of 3.29 M (12-file uronium, 229 tracks) and 2 309 of 1.96 M (12-file labelled
  nitrate, 118 tracks) were newly explained, with a median measured / predicted height
  ratio of 0.79–0.91 — the 34S lines of the two brightest thio-compounds in every one of
  1 397 spectra among them; the coherence rule then removed 0, 24 and 268 of those stamps,
  every one on a track whose median ratio also sat outside 0.5–2.
- **`peaky/batch/traces.py`** — the one trace primitive over the m/z-sorted batch peak
  list: `PeakIndex` (exact-duplicate rows dropped, deterministic sample codes;
  `occurrence` — the per-peak distinct-spectrum sweep; `occurrence_at`; `coverage_at`;
  `members` — the nearest peak per spectrum within the window; `mean_shift` — the
  local mode of the peak density, capped in drift; `scatter_ppm` — the robust per-ion
  mass scatter, re-measured in a wider window when the first estimate says the cloud
  fills it; `sample_edge` / `height_in_edges`) and `batch_scatter_ppm`. Admission, the
  trace reconciliation of the merged ledger and the stamp all read the batch through
  it, so a peak's occurrence, its trace and its stamp are one object at one rule.
- `admission.derive_height_cutoff_x_edge` / `persistent_trace_count`,
  `timeseries.recentre_ledger` / `collapse_trace_labels` / `stamp_tolerance`, and
  `scripts/eval_trace_stamping.py` (score the trace stamp against the anchor stamp on a
  finished run, per ion and against a list of ions known to be present — the benchmark
  rule for any stamping change is coverage of KNOWN ions, never how many rows were
  admitted).
- `tests/test_traces.py`: a TOF-like batch whose ledger anchor is snapped to theory
  while its trace lives 6.5 ppm away (coverage rises from a minority to > 80 % of
  spectra end to end), a phantom competitor on the same trace losing to the multi-file
  label despite its higher `ion_score`, the low-evidence guard, an Orbitrap-like batch
  where nothing moves, and the derived floor staying at 1× where the picker stops at
  the noise edge and rising where it picks into the noise.

- **`peaky publish-batch <run_dir>`** - publish a `peaky batch` run's merged ledger
  onto Mascope's batch ledger as a batch run of its own (Mascope's
  `POST /api/batch-peaks/batch/{id}/runs/import`). Each merged m/z lands on the
  nearest batch peak and the server measures peaky's formula against every sample
  that holds the peak, so the batch ledger shows Mascope's fit under the `peaky`
  name; adducts are resolved to mechanism ids by default (a row without one lands
  nothing), ion formulas come from the per-file ledgers or are derived, and
  `--dry-run` shows the payload. `docs/PUBLISH.md` gained a section.
- **¹⁵N-labelled ammonium reagent profile `NH4_15N`** (`^NH4+` ionisation mode, server mechanism
  `+^NH4+`; aliases `15nh4`, `^nh4+`, `ammonium-15n`, …) with the `[M+^NH4]+` adduct
  (+19.0309, `chemistry.ADDUCT_SHIFTS`), both mechanism maps, the `ammonium-15n` context
  (every context alias names the label — there is no bare `ammonium` / `nh4` / `nh4-cims`
  alias that would hand an unlabelled-ammonium user the ¹⁵N channels; an unknown context
  raises), an `ammonium15N` reagent-cluster library (`[(^NH3)n+H]+` + hydrates + the ¹⁴N
  monomer), `[M+^NH4]+` on the siloxane/PDMS/phthalate/PEG families, and the relabel-only
  dehydration aliases `[M+^NH4-H2O]+` / `[M+H-H2O]+` in `_DIFF_TO_ADDUCT`. Built from the
  2026-09-10 exploratory file: ¹⁴N/¹⁵N adduct pairs 0.018–0.021 → purity 0.98, reagent
  ions below the 40 Da window → TIC normaliser, `label_isotope=None`. `assign.run` drops
  `[M+NH4]+` from the opportunistic channels on a labelled-ammonium run (it would only
  re-claim the 2 % ¹⁴N satellites). New post-tier stage `nh4_dehydration`
  (`cleanup.relabel_ammonium_dehydration`): the MS2-proven declustering cascade
  `[M+^NH4]+ → [M+H]+ → [M+H-H2O]+` / `[M+^NH4-H2O]+` re-reads the alkene/enone
  readings of X−H2O onto the corroborated hydrate X (own-adduct-weakness gate — the
  parent-relative fallback applies only to an alkene with no protonated form of its own —
  second loss annotated only). `docs/REAGENTS.md` callout, `docs/ASSIGNMENT_DETAIL.md` §3.7b,
  `tests/test_nh4_15n.py`.
- **Labelled-reagent ¹⁴N line in the envelope predictor** (`isotopes._per_atom("^N")`, at
  the active reagent purity, default `LABEL_PURITY_15N` 0.98): a `^N` ion now predicts its
  −0.997 Da `14N` satellite, so
  `complete_isotope_envelopes` claims it — and displaces a pass-1 CHON `[M+H]+` mass-fit
  sitting on it when it matches the predicted 2 % of a ≥10× brighter labelled parent
  (pass-0 locks kept). Before, only 7 of the ~340 `[M+^NH4]+` satellites were attached.
- **Pass-4 iso-pairs respect the context halogen caps** (`residual.stage_a_iso_pairs`): a
  ~1.998-Da doublet in a halogen-free positive run (max_Br = max_Cl = 0) is no longer
  read as a Br/Cl pair (7 `C5H7BrO3 [M+^NH4]+` phantoms on the ammonium file).
- **Positive pass-0 known species**: `cyclosiloxane` (D3–D7, L2–L5; gate ≥2 channels OR a
  confirmed ²⁹Si/³⁰Si envelope + the Si-count M+1 check) and `indoor_sulfur`
  (benzothiazoles, dithiocarbamate ester, thiazoles, DMSO/DMSO₂, DMDS/DMTS, thiophenes,
  sulfolane, NBBS; gate ≥2 channels OR a confirmed ³⁴S envelope). Passes 1/2 are CHO(N)-only
  and no positive pass-3 family opens S, so benzothiazole `[M+H]+` (68 kcps, MS2: −HCN →
  C6H5S⁺) was unexplained and D4 only a low siloxane-ladder Candidate.
- Labelled-ammonium runs score NO opportunistic channel: `[M+Na]+` sits 0.2 mDa from
  `[(X−O2+C2H4)+^NH4]+` (Na − ^NH4 = 3.9584 Da vs C2H4 − O2 = 3.9585 Da), so every ^NH4
  adduct of an O≥2 neutral had a hydrocarbon·Na twin the complexity prior preferred
  (114 Na fits; palmitic acid read as C18H36·Na⁺). Pass-3 family adduct lists drop
  `[M+NH4]+`/`[M+Na]+` on such runs too. The `ammonium-15n` context admits H/C up to 3.0
  (C3–C4 amines). The `ammonium15N` library adds the urea crossover and the reagent-derived
  CO/CO₂ clusters ((¹⁵NH₃)₂H⁺·CO at 65.049 = the doubly-labelled "formamide" ion) and the
  reagent-made ¹⁵N-acetamide ions (61.041 protonated, 79.065 as its ¹⁵NH₄⁺ adduct: the
  79/61 ratio 0.18 equals the ambient ¹⁴N acetamide's 78.068/60.044 = 0.21, so 61.041 is
  the amide, not ambient ketene·¹⁵NH₄⁺ of the same composition).
- `relabel_ammonium_dehydration` brightness ceiling: a dehydration product may not exceed
  1.5× its parent's strongest form (adduct or protonated) — a 2 kcps C3H8O2 parent no
  longer claims 9 kcps acetone `[M+H]+` as its water loss (ambiguity note instead).
- Pass-3 family `organosulfur` (S 1–2 on `[M+H]+`/`[M+^NH4]+`/`[M+NH4]+`/urea; opened by the
  `ammonium-15n` context, ³⁴S-gated by the tier engine): reaches the C5H12N2S / C9H18N2S /
  C11H22N2S `[M+H]+` thioureas (each with a 4 % ³⁴S line) that no other positive pass can;
  tetramethylthiourea (C5H12N2S) added to the `indoor_sulfur` known list.
- **Mass-dependent calibration centre** (`peaky/assignment/masscal.py`, new): the pass-1
  self-calibration and the tier gate now also fit `ppm = a + b·1000/mz` (b = the constant
  absolute offset in mDa) on the backbone; `z_of(ppm, cfg, mz=)` and `tiers._cal_z` judge a
  peak against the centre at ITS m/z, clamped to the backbone's own m/z coverage
  (`cal_mz_lo` / `cal_mz_hi`), so the trend is never extrapolated onto masses the backbone
  never saw. On the 2026-09-10 file the Orbitrap's low-mass residual was −0.12 mDa (−2 ppm
  at m/z 61 vs −0.2 ppm above 160, MAD 0.13–0.22 ppm), so a constant centre rejects every
  bright sub-80 ion (ketene·¹⁵NH₄⁺, urea·H⁺, acetamide, acetic acid, the amines) at z = 6.
  Callers without an m/z keep the constant model unchanged; a flat source keeps it exactly.
  **The fit is accepted only when** `|b| > 3·SE(b)` (`SLOPE_MIN_SE`) **and** the trimmed
  residual RMS is ≤ 0.8× the constant model's on the same points (`TREND_SIGMA_RATIO_MAX`)
  **and** `|b| ≤ 0.5 mDa` (`MAX_ABS_OFFSET_MDA`, a physical cap on the calibration curve's
  residual absolute offset) **and** each half of the fitted `1000/mz` range holds ≥ 5 kept
  points (`MIN_SIDE_N`, the lever guard): a 2-SE rule would be a 5 % two-sided test, i.e. a
  phantom trend on a FLAT source in ~6–7 % of samples at any n (Monte Carlo, 21–300 rows),
  and a backbone whose only low-`1000/mz` point is one corroborated outlier is a lever, not
  a trend. `masscal.centre` / `sigma_at` are the single implementation behind
  `passes.core.cal_center` / `cal_sigma_at` / `z_of` and `tiers._cal_z`.
  The fitted trend is run-derived, so `provenance`'s reproducible config fingerprint
  excludes `cal_a` / `cal_b` / `cal_sigma_trend` / `cal_mz_lo` / `cal_mz_hi`: `calibrate`
  writes them onto the shared `cfg`, so without that the last sample's numbers land in
  `run_manifest.json` and two identical re-runs of a batch fingerprint differently.
  `cal_mu` / `cal_sigma` are excluded for the same reason, now that the pipeline hands the
  provenance manifest the same `cfg` the per-sample loop fits: leaving them in would keep
  the fingerprint dependent on whichever sample finished last. This is a manifest schema
  change — manifests written before it carry the two fields as a record of the run's
  calibration centre, and `batch_summary.json` still reports the per-file offsets.
- `cal_abs_floor_mda` (0.03 mDa, `PassConfig`, default `masscal.ABS_FLOOR_MDA`): an absolute
  floor on the trend sigma, active only below ~m/z 120, where the Orbitrap's residual
  curves faster than 1/mz (dimethylamine `[M+H]+` at 46.065 sat 0.9 ppm = 0.04 mDa off the
  fitted trend). `confidence_label(..., mz=)` / `cal_center` grade against the trend centre
  too, so an on-trend −2 ppm sub-80 ion is Good, not Low. `PassConfig.cal_abs_floor_mda` is
  the single owner of the floor: `apply_tiers` / `compute_tiers` take the run's `cfg` and
  carry the value onto `tiers._Cal`, so overriding it moves the commit gates and the tier
  gate together.
- Reference peaklist `isoprene_ox_wennberg2018` (27 closed-shell isoprene oxidation products, Wennberg et al. 2018) added to `peaky/data/peaklists/`, gated by the new `isoprene_ox` context (batch keywords isoprene/ISOPN/IEPOX/ISOPOOH/methacrolein) and `biogenic_soa`/`ambient_summer`; rescues the isoprene dihydroxy-dinitrate C5H10N2O8 as an isotope-confirmed Assigned in the 2026 field-campaign ¹⁵NO₃⁻ data.
- **A run records which reference lists it had active** — `reflists.active_versions`
  puts `reflists_active: [(id, data_version), ...]` in the single-sample manifest
  (beside the selection prior it builds from the same lists) and in
  `batch_summary.json`. A list's closed-shell/radical split changes with its
  `data_version`, so a ledger now says which revision shaped its prior and its
  rescue instead of silently depending on the installed copy.

- **A reagent profile can carry its own height-gate multiple**
  (`ReagentProfile.height_cutoff_x_edge`, `docs/REAGENTS.md` §3a). The gate is a
  multiple of the sample's own noise edge, and the right multiple belongs to the
  **peak picker**, not to the reagent: a picker that stops at the noise edge
  wants 1.0 (rare real ions sit at 1–3× the edge there, so raising it discards
  them), while a picker that picks *into* the noise admits nearly everything it
  found at 1.0 — on one 230-spectrum time-of-flight batch, 1.0 merged 4346 ions
  of which 3307 were seen in a single file only, where 5.0 kept 57 % of the
  picked peaks and 74 % of the assigned ones, i.e. a tighter candidate list for
  the height-gated passes. So the global default stays **1.0** (now the single
  constant `passes.config.DEFAULT_HEIGHT_CUTOFF_X_EDGE`, read by both
  `PassConfig.height_cutoff_x_edge_resolved` and the fallback), **no bundled
  profile sets the field** (pinned by a test), and behaviour out of the box is
  unchanged. A site
  raises it for its own instrument from a `--reagent-config` file —
  `height_cutoff_x_edge` is now a loadable reagent-config field — with no code
  change. `profiles.resolve_height_cutoff_x_edge` implements the order once —
  an explicit `--height-cutoff-x-edge` / cfg value > the profile's value > the
  package default — and every entry point that resolves a profile and builds a
  `PassConfig` applies it (`peaky assign`, `assign.main`, `assign_batch.run`,
  `pipeline.run_batch` / `run_pooled_batches`, the MCP `assign_sample`,
  `scripts/certify_neutrals.py`). `pipeline.run` builds no `PassConfig` of its
  own; it resolves the profile and *reports* the multiple the assign stage will
  use as `height_cutoff_x_edge` in its return value.
  `peaky assign --height-cutoff-x-edge` and `PassConfig.height_cutoff_x_edge`
  both default to *unset* (`None`) rather than to 1.0, so explicitness is read
  off the value instead of guessed by comparing it to the default: an explicit
  multiple that happens to **equal** the global default still outranks a profile
  that carries a higher one. The resolved multiple is
  recorded: `batch_summary.json` gains `height_cutoff_x_edge` +
  `height_cutoff_x_edge_source` (and each file's `height_cutoff_x_edge` beside
  its `height_gate_cps`), and it stays in the `run_manifest.json['config']`
  fingerprint, which one log line per run mirrors.
- **Admission gate: persistence OR brightness** (`assignment/admission.py`).
  A peak is eligible for formula search at the eight gated sites (pass-1 grid,
  pass-2/3 target peaks, ladder gap-fill, residual stage B, siloxane ladder —
  the full list and its derivation are under *Changed*) if `height >=
  height_cutoff OR occurrence >= threshold`, where occurrence is the fraction
  of the batch's spectra whose m/z bin holds a peak (bins = `timeseries.
  build_matrix` at `sampling.BATCH_TOL_PPM`; computed once per batch from the
  time series) and the threshold is **derived from the batch**
  (`--occurrence-min auto`: Otsu's split of the bimodal bin-occurrence
  distribution, clamped to 0.25–0.75, 0.40–0.55 on every instrument measured;
  a fixed 0.8 was tried first and discarded two-thirds of the recurring weak
  ions; a number overrides, `0` disables, < 10 spectra switch it off). The
  resolver's decision is FINAL: when it switches the path off, the gate stays
  off, so a numeric `--occurrence-min` cannot re-open a path the spectrum count
  (or an occurrence distribution with no split) closed. That is what makes an
  empty `admitted_by` mean exactly "not eligible at the gated sites".
  Noise does not recur at a fixed m/z; ions do: on a 230-spectrum mixed-reagent
  TOF batch the old absolute cutoff kept 32 of 4025 bins while ~500 recur in
  > 80 % of spectra at a median 3–4 cps, and 21 highly oxygenated molecules an
  Orbitrap saw on the same air all sit in that recurrent population at ~2 cps
  (mass-shifted decoys: none). The path is additive and admits peaks for
  consideration only — confirmation rules are unchanged, and **persistence
  gates entry while only corroboration gates the tier**: an occurrence-admitted
  M0 with no isotopologue / cross-channel / series corroboration is capped at
  Candidate (`tier_reason` `persistent-weak`), because at that intensity
  nothing constrains which formula the real ion got. Per-file ledgers record
  `occurrence` (float in [0, 1], NaN without batch context) and `admitted_by`
  (`height` / `occurrence` / `''` = not eligible at the gated sites), the
  merged ledger carries the winner's, `batch_summary.json` gains an `admission`
  block (`occurrence_min` = the knob, `occurrence_threshold` = the resolved
  fraction, `n_bins`, `n_persistent_bins`, `n_spectra`, `tol_ppm`) and per-file
  `admitted` counts, `run_manifest.json` records that block under `counts` and
  the module version under `code.module_versions`, a run whose persistence path
  is off logs which of the four reasons applies (`admission.why_off`),
  and the report cover states how many merged peaks were eligible by
  persistence only (with the resolved threshold and the knob).
  `PassConfig.occurrence_min`; `assign.run(occurrence=)`; `peaky assign
  --ts-batch` computes the table for a single sample. `batch` / `pool` also
  gained the absolute `--height-cutoff` override and `--height-cutoff-x-edge`,
  which only `assign` had (the three flags are defined once for all three).
- **`--progress`: a live progress window for a run** (`peaky/progress.py`, new).
  `peaky assign|batch|pool --progress` opens a small Tk window with a samples bar,
  a within-sample stage bar, elapsed + ETA, and — when the run ends — the run's
  own stats (merged M0, tiers, in-all-files, single-file, formula disagreements)
  next to how long it took. Opt-in, so scripted and skill-driven runs are
  untouched; `PEAKY_PROGRESS=1` also enables it. Everything in the window is also
  on stdout, so nothing is lost by never seeing it.

  **`peaky assign` is a one-sample run and reports as one.** Its samples bar
  reaches 1/1 and its stage bar fills when `assign.run` returns: the `(i/N) done`
  line that drives both comes from `assign_batch`, which that path never goes
  through, so the command marks its own sample complete. It shows **no ETA** —
  an ETA is extrapolated over completed samples, and the only sample here
  completes when the run does; the window omits the field rather than printing a
  clock that cannot move.

  **The hold is for a person at a terminal, and it is bounded.** A finished run
  keeps its window up so the stats panel can be READ — but only when stdin and
  stdout are both a tty, and only until you close the window, press Ctrl-C, or
  `PEAKY_PROGRESS_HOLD_S` seconds pass (default 600; `0` disables the hold
  entirely). A pipe, a CI job or a skill-driven run therefore never waits on a
  window, whatever `PEAKY_PROGRESS` says, and Ctrl-C during a run closes the
  window immediately, with no stats panel and no wait.

  It is a **`log` wrapper, not a pipeline change**: peaky already threads
  `log=print` from `run_batch` down to each assignment stage, so `Reporter` is a
  drop-in for `print` that forwards every line untouched and reads the lines it
  recognises into a progress model. Nothing in the pipeline imports `progress.py`
  or knows a window exists — the log stream is the whole interface, and
  `tests/test_progress.py` pins the literal log strings the pipeline emits
  against the patterns parsed here so a rewording fails a test instead of
  silently flat-lining the bar. Never fatal: no display, no tkinter, or any UI
  exception degrades to a one-line terminal status and then to silence.
  **macOS always takes that fallback**: the window runs on a daemon thread, and
  Tk/Cocoa driven off the process's main thread aborts the process outright —
  not an exception any guard could catch — so on Darwin the progress window
  would kill the run it reports on. There is no window there, by design.

  Parallel runs (`--jobs > 1`) report at **sample granularity only** and say so
  ("N workers" in place of the stage bar): workers buffer their logs and the
  parent replays them after the reduce, so a stage bar driven from them would
  animate a lie.
- **Runs are timed.** `batch_summary.json` gains `elapsed_s` (+ the `n_jobs` that
  produced it — a duration is meaningless without it), and `run_batch` /
  `run_pooled_batches` return a whole-pipeline `elapsed_s` and log it. Run-time
  metadata only: the reproducibility fingerprint hashes `merged_ledger.csv` and
  the input TS, not the summary, so determinism is unaffected.
- **`[phase] <name>` log markers** for the pipeline steps with no per-item
  progress of their own (fetch / select / assign / cluster / vankrevelen /
  report / provenance) — readable in a plain log, and what the window's phase
  line reads. `run_batch` and `run_pooled_batches` emit the same set, so the
  phase line is as truthful on a pooled run as on a single-batch one; `select`
  comes from whichever side runs the set-cover (the pooled pipeline itself, or
  `assign_batch.run` when it picks the cover for one batch, which brackets it
  back to `assign` as soon as the picks are in).

## [0.7.0] - 2026-09-03 (publish a peaky run into Mascope)

### Added

- **Contributor License Agreement** — external contributors now accept the Ultra
  Trace Systems Individual Contributor License Agreement once, on their first
  pull request, by replying to the CLA assistant's comment
  (`.github/workflows/cla.yml`); the `CLA Assistant` check blocks merging until
  every commit author has. The agreement and the signature register are shared
  with Mascope in [ultra-trace-systems/cla](https://github.com/ultra-trace-systems/cla),
  so one acceptance covers both projects. New `CONTRIBUTING.md` explains it.
- **`peaky publish` — upload a finished ledger into Mascope's peak-assignment run
  ledger** (`io/publish.py`, `docs/PUBLISH.md`). This closes the loop peaky was
  missing: a run stops being a local file and becomes a run in the same store the
  in-app engine writes to, visible in the run selector, the peak inspector, the
  batch Assignments overview and the verification loop — which is what makes the
  two engines comparable on one sample. Implements the client half of Mascope's
  run-import contract: chunked assembly sized by serialized bytes as well as row
  count, a row-offset `chunk.index` and an `import_id` so a retried chunk is a
  replay rather than a duplicate, and resume via `--import-id`.

  Three parts of the translation are **not** field-for-field, and each is a place
  a naive mapping is silently wrong:
  - **Two tiers, and neither is a copy of the other.** peaky tiers mechanically
    (window uniqueness, corroboration, degeneracy, O-count); Mascope tiers by
    thresholding a row's _evidence_ — fit weighted by the formula's chemical
    plausibility — against the run's declared bands. The published row carries
    both: `engine_tier` is peaky's verdict, on committed M0 rows only (null
    elsewhere, and absence is not agreement), while `tier` is **not sent at
    all** — it is a pure function of inputs the server already holds, so the
    server derives it and the two implementations cannot drift apart at a band
    edge. On a real ledger this preserved 195 disagreements that were
    previously flattened away. `--dry-run` reports both distributions and the
    disagreement count.
  - **The intensity is instrument-determined**: heights for Orbitrap, areas for
    TOF. It scales the sample's consensus vote in the batch view while the unit
    label is derived separately, so the wrong one mis-weights the sample with
    nothing able to detect it. `--intensity auto` reads the instrument and
    refuses to guess when it cannot classify it.
  - **Vocabularies differ where the shared lineage suggests they would not**:
    peaky's `unexplained` role is Mascope's `unassigned`, and peaky's capitalized
    tiers are not the server's spellings.

  Synthetic de-blending sub-peaks are excluded (they exist in no Mascope peak
  file), an `iso_child` publishes its owner's formula and `parent_peak_id` as the
  owner reference, non-finite floats become nulls, and the reserved provenance
  keys the server strips are dropped locally so the summary says so. Verified
  end to end against a Mascope dev server: 1319 rows over two chunked requests,
  every owner link resolved, the server's derived evidence written on exactly the
  scored rows, no reserved key stored, and the batch fold-in run.

  A **live contract tripwire** (`tests/test_publish_contract.py`, opt-in behind
  `MASCOPE_LIVE=1` like the existing live smoke, which CI asserts is unset) runs
  the real protocol against a real server and reads every contract point back:
  the server-derived tier, the engine tier, the resolved mechanism, the owner
  link, the alternatives shape, the server's own evidence and plausibility, and
  the absence of the reserved keys. The offline suite pins what peaky sends;
  only this catches the server's contract moving underneath a client that owns
  a private copy of it.

  Cosmetic gap, reported by the command itself: `--dry-run`'s preview of the
  tiers Mascope will derive needs
  `mascope_tools.composition.heuristic_filter.formula_plausibility`, which is not
  in the 2026.6.25 release the dependency resolves to. Without it the preview
  assumes a plausibility of 1.0 and reads high for a formula the server weighs
  down. Nothing is at risk — the tier is derived server-side and the preview is
  not published. Upgrade `mascope-tools` once a release exports it.

## [0.6.0] — 2026-08-12 (report refactor + modern-server-only I/O)

### Removed (legacy workspace-server support)

- **The legacy (workspace-based) server code paths are gone** (`io/io_mascope.py`):
  `_patch_datasets_list_for_legacy_servers` (no callers), the `_legacy_*` raw-endpoint
  helpers, `resolve_batch_id`, `_legacy_load_batch_peaks`, and the silent fallback arms
  in `list_datasets` / `list_batches` / `fetch_batch_samples` / `fetch_batch_peaks`.
  Every current server is datasets-based; the fallbacks actively harmed debugging —
  each modern-path failure was swallowed by a bare `except Exception` and re-surfaced
  as the legacy path's own unrelated error (a bare `/api/sample/batches` GET that
  modern servers reject with 422), masking the real cause. The helpers now make one
  modern call, raise a clear error on an empty result, and let SDK errors propagate
  unmasked (regression-tested). Committed run outputs (root-level report PDFs, figure
  PNGs, class time-series CSVs) were also removed from the repository — runs belong in
  the git-ignored `output/`.

### Changed

- **Brand**: Karsa Oy → Ultra Trace Systems Oy (NOTICE, CITATION.cff, repository URLs).
- **A real-SDK contract tripwire** in `tests/test_io_mascope.py` runs peaky's filter
  helpers through the installed SDK's actual matching code offline, so an SDK contract
  change fails CI the day it lands. The suite now also passes on Windows (tempdir-cwd
  teardown, hardcoded `/tmp` paths).

### Fixed (batch-name resolution vs the current mascope-sdk)

- **`peaky batch` matched no batch on current SDKs and died on a legacy-endpoint
  422** (`io/io_mascope.py`). SDKs through 2026.7.7 resolved their two batch
  filters with OPPOSITE conventions — `load_peaks(batches=)` escaped a plain
  string itself (literal substring; only a compiled pattern was a regex), while
  `samples.list(batch=)` used a plain string as a RAW regex and crashed on
  compiled patterns — so the previous one-size `re.escape()`d string was escaped
  twice by `load_peaks`, silently matched nothing, and every batch run fell
  through to the legacy `/api/sample/batches` fallback, which modern servers
  reject (dataset_id required). **mascope-sdk 2026.8.12 unified the contract**
  (a plain string is a case-insensitive literal substring on every name filter;
  only a compiled `re.Pattern` is a regex), so batch names are now passed RAW —
  the interim `escape_batch()` / `literal_batch_pattern()` split introduced on
  this branch is gone again; `fetch_pooled_peaks` still compiles its user regex
  un-escaped. The contract is pinned by a real-SDK offline tripwire (which also
  fails on the SDK's deprecation shim), and `mascope-sdk>=2026.8.12` is the
  floor — keep the SDK at the latest release (SKILL.md gotcha).

### Added

- **`_batch_ts.parquet` stamps every KNOWN ion, analyte or not** (`batch/timeseries.py`
  `identified_rows`/`stamping_frame`, `batch/assign_batch.py`). Three new columns:
  `role` (M0 / reagent / iso_child / artifact), `ion_formula` (the detected ion's
  formula — from the ledger for reagent clusters, the PARENT's for isotope
  satellites) and `iso_label` (13C/81Br satellite labels; the reagent line's
  isotopologue tag, e.g. `79Br+81Br`, so heavy lines of one formula stay distinct
  traces). Motivation: on the 2026-07-21 iodide batch 465 of 695 m/z tracks looked
  "unassigned" when only 206 were actually unknown — the 10 reagent-ladder tracks
  alone are 76.7 % of batch signal and fully identified in the ledger. The file
  goes from ~20 % to ~96.5 % signal-labelled for external consumers; satellites
  deliberately carry NO `neutral_formula` so per-neutral sums cannot double-count.
  The one-to-one/consensus contest now also dedups the non-analyte tracks
  (`dup_candidate` semantics unchanged). Consumer contract:
  `ion_formula.notna()` = identified, `neutral_formula.notna()` = analyte.
- **`[M-H+I2]-` — the deprotonated-acid · I₂ cluster channel (iodide CIMS)**
  (`chem/chemistry.py`, `chem/profiles.py`, `assignment/passes/{core,directors}.py`,
  `assignment/series_gka.py`). After the off-grid iodine fix (below), the I₂
  clusters of ledger acids sat in the unexplained residual: 298.8073
  (`[HCOOH-H+I2]-`), 312.8229 (acetic), 314.8020 (carbonic), 328.8179 (glycolic),
  331.7921 (HNO₄) — each exactly degenerate with the covalent organo-iodine
  `[M+I]-` reading the series passes used to invent (`CHIO2` et al.), and
  unreachable as `[M+I2]-` because the deprotonated neutral is an open-shell
  radical. Follows the `[M+HBr+Br]-` pattern: a relabel-only decomposition alias
  (registered in `ADDUCT_SHIFTS` + `_DIFF_TO_ADDUCT`, deliberately NOT in
  `ADDUCT_TO_MECH`), claimed by a pass-3 resolver (`_resolve_acid_i2_clusters`)
  that scores the covalent alias `(A-H+I) [M+I]-` — the identical ion — and
  commits `neutral = A, adduct = [M-H+I2]-` onto UNEXPLAINED peaks only, for
  acid anchors (O≥1, C/N/S≥1, H≥1, no I) and their ±CH₂ homologs.
  `_prefer_adduct_reading` gains the matching iodide branch (covalent mono-I
  `[M+I]-` winner → acid `[M-H+I2]-`; `[M-H]-` winner → the generic HI
  subtraction, `CIO2- == CO2·I-`), guarded so the pass-0 `reactive_iodine`
  registry species (HOI, INO₂, INO₃, CINO, ICl…) are NEVER re-read — commit
  order (pass 0 locks first) plus the registry guard keep the contested
  `HOI2-`/`I2NO2-` lines with the time-behaviour ruling: ambient iodine
  analytes, not acid clusters. The inverse of the Br organic-acid lesson: the
  new cluster channel must not bury real analytes, and the real iodine species
  must not be dissolved into clusters.

### Fixed (found by the first end-to-end iodide batch)

- **A profile channel missing from `_DIFF_TO_ADDUCT` was silently relabelled
  `[M-H]-`** (`assignment/passes/core.py`). The map turns an ion-vs-neutral element
  difference back into an adduct label and falls through `.get(diff, "[M-H]-")`, so
  a registered-but-unmapped channel does not error — it writes a DEPROTONATION to
  the ledger and inflates the `[M-H]-` census. `[M+I2]-` commits were reported as
  `[M-H]-` (2 merged ions, ~51 TS rows). Added `[M+I2]-`/`[M+I3]-` **and the five
  Br cluster channels that had the same latent gap** (`[M+Br2]-`, `[M+Br3]-`,
  `[M+HBr+Br]-`, `[M+HBr+Br2]-`, `[M+HBr+CO3]-`), plus a test that round-trips
  EVERY channel of EVERY registered profile so the class of bug cannot recur.
- **Covalent iodine could reach a neutral through the series passes**
  (`chem/contexts.py`, `assignment/residual.py`). `ambient-air` had `max_I=1` while
  `max_F`/`max_P` were already 0, and `min_C_for` (the reagent-alias guard that
  protects Br and Cl) had no `I` entry — so pass-2/pass-4 extrapolated `+CO`,
  `+C2H2O`, `+O` off the pass-0 iodine anchors into `CHIO2`, `CHIO3`, `C2H3IO2`,
  `C2H3IO3`, `INO4`. Each is really the I₂ cluster of an acid already in the ledger
  (`CHIO2 [M+I]-` ≡ `[HCOOH−H+I₂]-`) and is un-confirmable, ¹²⁷I being
  monoisotopic. Now `max_I=0`, consistent with the F/P policy; `run_pass0_known`
  bypasses the context filter so the real reactive-iodine chemistry is untouched,
  and the `water` context keeps `max_I=2` (iodinated DBPs are the analyte there).
  `residual.stage_b_series` additionally applies `filter_by_context` — it had only
  the STRUCTURAL gates (DBE + oxygen cap), which is why the pass-0 species became
  springboards; a test pins that DBE/oxygen alone do not reject `CHIO2`.
  Batch verification: iodine-bearing neutrals 20 → 12 (all pass-0), **leaks 8 → 0**.

### Added (sidelobe-contaminated ion channels — trust the formula, not the height)

- **`timeseries.flag_sidelobe_channels`** + two new merged-ledger columns,
  **`intensity_suspect`** (bool) and **`sidelobe_parent_mz`** (float), carried onto
  every stamped row of `_batch_ts.parquet`. A saturating peak rings, and when an
  assigned ion's m/z lands on a sidelobe the FORMULA can be right while the HEIGHT
  is the neighbour's: `C18H30O6` is clean on `[M+H]+` (343.211) but its urea adduct
  (403.244) rides 11.5 mDa from a 520k-cps `C20H34O8` at a locked 0.71 %, so that
  trace tracks the wrong compound. The assignment is **never** altered — no
  retraction, no tier change — only quantification is flagged.
- **Why it lives at merge level, not in per-file cleanup**: static features cannot
  detect it. Over a labelled set of **25 498 raw tracks / 30 runs**, contaminated
  channels look _identical_ to real ions near a bright peak — satellite fraction
  0.69 % vs 0.23 % (the artifact is the BIGGER one), |Δm/z| 11.5 vs 10.1 mDa. Only
  the time series separates them (ratio-to-parent cv 0.033–0.051 vs 0.21–1.09, an
  empty gap between). `SIDELOBE_CV = 0.08` sits in that gap. Scored on the labelled
  set: **6/6 caught, 0 false positives of 72.**
- The rule evaluates **every** raw track carrying ≥`SIDELOBE_MIN_FRAC` of an ion's
  samples, not just the most-sampled one — `C18H30O6`'s dominant track (n=475,
  cv 0.106) hides the locked one (n=288, cv 0.033), and the exported trace mixes
  both. (Found by scoring an earlier draft against the test set.)
- **Uncorroborated sidelobe assignments are now demoted** (`demote_uncorroborated`,
  default on): when a flagged channel's neutral has no OTHER ion channel, nothing
  but the sidelobe supports the compound, so Assigned -> Candidate (demoted, never
  deleted — the ledger's no-drop rule). Campaign-wide: 81 channels checked, 7
  flagged, 1 demoted; `C18H30O6` keeps Assigned in all 4 runs because `[M+H]+` at
  343.211 corroborates it, while `C8H19NO9`/`C31H30` — single-channel — do not.
- **`cleanup.flag_ringing_artifacts` documented as unexplained-peaks-ONLY, on
  purpose.** It runs post-pass-6, so a pass that already claimed a sidelobe hides
  it — which looks like an obvious bug to fix by also displacing committed M0s.
  Measured: that rule selects 74 commits across 30 runs and scores **0/53 correct,
  51 false positives** against the TS oracle (C12H16O6, C13H29NO9, C4H8N2P2S, the
  siloxanes — all real). The docstring now carries that number so the "fix" is not
  reintroduced; the TS-gated merge-level pass is the correct home for it.

### Fixed (time-series parquet: one ion, one peak, one trace)

- **`_batch_ts.parquet` no longer stamps one formula onto two peaks**
  (`batch/timeseries.py` `annotate_peaks`). The stamp is a mass match, not a
  peak-identity join, and it was many-to-one: neighbouring raw peaks each grabbed
  their nearest ledger ion, so a shoulder/split peak inside the same window got the
  SAME `neutral_formula`+`adduct` as the real peak and a downstream
  `groupby(formula, adduct)` saw two traces for one ion in one sample. Measured on
  a 2.4 M-row uronium batch: **2385 duplicated (sample, ion) pairs across 61 ions →
  0**. The assignment itself never did this (9784 per-file M0 keys, zero owned by
  > 1 peak — the shoulder is left `unexplained`), so this only ever affected the
  > parquet. Two rules, both default-on and individually switchable
  > (`one_to_one=` / `consensus=`):
  - **one-to-one** — per `(sample, ion)` keep the single best peak; ties break to
    the brighter, then lowest row index (deterministic → byte-reproducible).
  - **consensus** (`_consensus_offsets`) — "best" is nearest the ion's consensus
    m/z, not the bare ledger mass, which otherwise makes the winner flip between two
    raw tracks sample by sample, splicing two different peaks into one trace (232
    and 378 flips for two ions). Candidates are split into tracks (gap > `halfwin`),
    then one is chosen by **brightest member** (not summed height) with the **ledger
    mass anchored** (`ANCHOR_MARGIN` 2×). Both rules come from real failures found
    in adversarial review: scoring by summed height handed `C12H19NO6 [M+H]+` to an
    **FT ringing sidelobe** — ubiquitous-but-dim (1576 cps × 559 samples) and
    already flagged `role=artifact` by the assignment's own cleanup — over the real
    peak (2390 cps × 70), i.e. worse than the bug being fixed. The anchor encodes
    that offset 0 is the assignment's own answer, not an estimate; a decisively
    brighter track (`C19H34O6Si`, 1205 vs 473 cps) still wins, a marginal one
    (`C14H28O3Si`, 1.86×) does not.
- **New `dup_candidate` column** (`bool`) — `True` for a peak that fell inside an
  ion's window but lost. Its assignment columns stay `<NA>`; **no row is ever
  dropped** and heights are untouched, so the drops are auditable. Adds ~0 bytes
  after compression. Full parquet schema now documented in
  [`docs/OUTPUTS.md`](docs/OUTPUTS.md). (`tests/test_timeseries.py`, +25 checks.)
- **Known residual, now documented honestly** — a stamp is a mass match, not proof
  of identity: where a sample's real peak is absent, a neighbour inside tolerance
  (sometimes a ringing sidelobe) still collects it, because the assignment's
  `role=artifact` verdict exists only for the ~6 assigned samples and cannot be
  carried to the other ~989. Measured: 0.28 % of stamped rows sit >1 mDa from their
  ledger mass; 10 ions of 2127 span >0.5 mDa. (An earlier draft of this note
  claimed the residual was a benign "bistable peak-fit"; the per-file ledgers'
  own FT-sidelobe commentary disproves that, and the note is corrected.)

### Added (iodide reagent profile — I⁻ CIMS as a built-in)

- **`IODIDE` `ReagentProfile`** (`chem/profiles.py`, name `I`, aliases
  `iodide`/`iodine`/`i-`/`i-cims`): negative mode, analyte channels
  `[M+I]-` / `[M-H]-` / `[M+I2]-`, `detect_adduct` `[M+I]-`, normalise on the
  in-window reagent ion (`reagent_ion_re` `I\d*-$`). Chemistry learned from the
  `2026-07-21 Iodide negative m/z 40-600 acquisition` batch
  (server-confirmed channels: HNO₃ as both `HINO3-` and `NO3-`, formic/acetic as
  `[M-H]-`, formic also as `CH2IO2-`). **Covalent iodine is OFF the neutral grid**
  (`ranges` has no I): ¹²⁷I is iodine's only isotope, so an in-neutral I can never
  be isotope-confirmed — same policy as F/P. The Br-specific isotope machinery
  (doublet clear-both, halocarbon relabel, `_prefer_adduct_reading`) is `Br`-gated
  and stays inert under `reagent_element='I'`.
- **`[M+I2]-` / `[M+I3]-` adduct shifts** (`chem/chemistry.py`) — the poly-iodide
  cluster channels; their server mechanisms (`+I2-`/`+I3-`) were already in
  `ADDUCT_TO_MECH`.
- **`_IODINE_BACKGROUND` pure-iodine-oxide source clusters** (`chem/reagents.py`,
  `build_library("I")` only): `I2O-` (269.80, ~2M cps) and `I3O-` (396.71) —
  bright, time-STABLE source ions, on top of the generic In⁻ ladder (I⁻/I₂⁻·/I₃⁻
  = #4/#1/#2 by height), IOₓ⁻ oxides and I·H₂O. Reagent-acid clusters (`HINO3-`,
  `IH2O2-`, `CH2IO2-`) are **deliberately NOT** in the library — they are the
  `[M+I]-` analyte reading of HNO₃/H₂O₂/HCOOH (the Br organic-acid ruling,
  applied to iodide).
- **Pass-0 `reactive_iodine` known-species family** (`assignment/passes/
directors.py`): HOI, HIO₂, HIO₃, INO₂, INO₃, ICN (`CNI`), INCO (`CINO`), ICl,
  IBr — the canonical iodide-CIMS analytes, detected as `[M+I]-`. Covalent iodine
  is monoisotopic + off-grid, so they must be supplied as known formulas (the
  PFCA precedent: at defect −0.19..−0.27 no grid-reachable organic exists, so
  exact-mass commit is safe). Reagent-vs-analyte for poly-iodide ions decided by
  TIME behavior: HOI₂⁻ swings 55× (photochemical HOI), I₂NO₂⁻ 2.3× → analytes;
  the bare ladder and I₂O⁻/I₃O⁻ are stable → source background. Validated live
  on a representative sample: 8 species committed at <0.6 ppm (ICl with its
  0.31-ratio ³⁷Cl twin, IBr with its 0.96-ratio ⁸¹Br twin, ICN cross-channel via
  `[M+I]-` + `[M]-.`); unexplained signal 6.2% → 3.8%.
- **`label_bromide_clusters` is now Br-gated** (`assignment/cleanup.py`
  `run_cleanup`): the defect+1.998-twin heuristic reads ANY heavy-halogen cluster
  region as "bromide" — under iodide it grabbed the I₂NO₂⁻/IBr·I⁻ neighborhood
  with a false bromide note — so it only runs when `cfg.reagent_element == "Br"`.
- **The shed hydrogen halide in the cluster library follows the reagent**
  (`chem/reagents.py` `build_library`): `HBr` was a fixed `_CLUSTER_NEUTRALS`
  entry, so `build_library("I")` emitted phantom `[In+HBr]-` ions (and a Cl
  library would have too). Now the hydride is `H<reagent>` (HBr / HCl / HI):
  the I library carries `[I+HI]-` (254.817) and zero Br-bearing formulas.
- **IOₓ⁻ oxide anions are NOT reagent labels under iodide** (adversarial-review
  catch): `build_library` skips the generic RO⁻/RO₂⁻/RO₃⁻ entries for
  `reagent == "I"` — IO⁻/IO₂⁻/IO₃⁻ are ion-identical to the `[M-H]-` ions of the
  iodine oxyacids, and **iodate IO₃⁻ is iodic acid's dominant channel** (the
  new-particle-formation tracer); labelling it reagent locked THE key
  iodide-CIMS analyte away from assignment (the HNO₃/NO₃⁻ ruling, applied to
  iodine oxides). Br/Cl oxide entries unchanged.
- **OIO added to `reactive_iodine`** (`IO2`, via `[OIO+I]-` = I₂O₂⁻ 285.799);
  the IO radical is deliberately NOT listed — `[IO+I]-` is composition-identical
  to the locked I₂O⁻ source cluster, a blind spot now documented in
  `docs/REAGENTS.md` beside the I₃⁻/ambient-I₂ one (check I₂O⁻/I₂⁻ ratio drift).
- **Coverage hardening from the review**: Cl-library tests (`[Cl+HCl]-` + ³⁷Cl
  twin, no-Br guard) + Br/Cl/I library-size snapshots; a consistency pin that
  every built-in profile adduct resolves in BOTH `ADDUCT_TO_MECH` and
  `ADDUCT_SHIFTS` (a dropped mapping silently disables a channel); the
  `run_cleanup` Br-gate pinned in all three directions (Br runs / I skipped /
  None skipped); the full six-alias iodide loop.
  (`tests/test_profiles.py`, `tests/test_reagents.py`, `tests/test_chemistry.py`,
  `tests/test_passes.py`, `tests/test_cleanup.py`; docs in `docs/REAGENTS.md`.)

### Added (time-series parquet now carries the assignment)

- **`per_file/_batch_ts.parquet` peaks are stamped with their assigned formula/channel**
  (`batch/timeseries.py::annotate_peaks`, wired into `batch/assign_batch.py`). Each ts
  peak gains four columns — `neutral_formula`, `adduct` (the ionisation channel),
  `tier`, and `ion_mz` (the matched assigned m/z) — by nearest-m/z match to the final
  merged ledger within `max(mz·tol_ppm, 1.5 mDa)`; unmatched peaks keep `<NA>`.
  Vectorised (searchsorted), ~2 s on a 4 M-row batch. The file is now written in **both**
  the serial and parallel paths (previously only an internal, un-annotated worker-transfer
  artifact in parallel mode), so downstream time-series analysis has the formula per peak,
  not just `m/z`. (`tests/test_timeseries.py`.)

### Fixed (clustering — weak diel analytes buried in the flat panel)

- **Diel-structure gate lowered `DIURNAL_ETA2` 0.50 → 0.30** (`batch/cluster.py`).
  The 0.50 bar was set where diel analytes score 0.57–0.72, but weak ones (a real
  low-amplitude daily wave, diurnal η² 0.30–0.50 — e.g. TPPO C18H15OP, C17–20 O2
  oxidation products, organonitrates) fell under it and were bunched into the
  "flat background" panel, where their shared wave leaked into the flat median.
  0.30 still clears the ~0.1 structureless background, so both regimes hold; the
  weak analytes now surface into the structured-background / family pages. The
  residual gentle wave in the flat median is pervasive common-mode (boundary-layer
  breathing shared by all ambient channels), which a per-channel gate cannot
  remove, so the panel is retitled **"Low-amplitude / common-mode background"** and
  its subtitle notes the median wave is the shared boundary layer, not a hidden
  analyte.

### Fixed (phantom heteroatom assignments — Si / P)

- **Silicon isotope gate** (`passes/config.py` `het_iso_penalty_Si`,
  `passes/core.py` `_DIAG`). Si now sits in the isotope-evidence gate alongside
  S/Cl/Br: an unconfirmed Si formula (no matched ²⁹Si/³⁰Si satellite) pays a
  het-iso penalty and loses arbitration to a CHO/CHON rival instead of winning on
  accurate mass alone; a real siloxane whose ²⁹Si/³⁰Si envelope is confirmed pays
  nothing. The gate diagnostic accepts either the M+1 (²⁹Si) or M+2 (³⁰Si) line.
- **Tier demotion of uncorroborated Si and mono-isotopic P/I** (`tiers.py`). A Si
  formula with no confirmed satellite and no cross-channel/series support, or a
  mono-isotopic P/I (no possible isotope twin) seen only on a single clustering
  channel, is demoted Assigned → Candidate; `known:` / cross-channel / isotope-
  confirmed species are spared. Kills phantom PDMS/silanol fits and orphan-adduct
  organophosphates (e.g. a "C13H29O4P" that was really a neighbouring CHON's ¹⁵N
  satellite).

### Fixed (exhaustive isotopologue claiming — no leaked satellites)

- **Faint diagnostic satellites are now claimed** (`chem/isotopes.py`
  `diag_min_rel` + `D_15N`/`D_30SI`; `passes/postprocess.py`; `assignment/cleanup.py`
  `reclaim_satellites`). The M+1/M+2 lines of ¹⁵N (0.36 %/N), ¹⁸O, and a single
  ³⁴S/²⁹Si/³⁰Si sit below the envelope plausibility floor and were left unclaimed,
  so they floated free as base peaks that mass-coincidence phantoms grabbed. They
  are now predicted below the floor and swept by `reclaim_satellites` (extended from
  ¹³C/⁸¹Br/³⁷Cl to the full diagnostic set with atom-count-aware ratio gates).
- **Strong-scoring phantoms displaced onto their true parent**
  (`complete_isotope_envelopes`). A peak on a faint parent-satellite line whose
  intensity matches the predicted satellite is moved into the iso-child role even
  when its own accurate-mass score is high — mass identity + intensity consistency
  outweigh the score. Excess-intensity and High-confidence victims are spared.
  (`tests/test_phantom_guards.py`, 27 checks.)

### Added (batch performance — sample-level parallelism)

- **`peaky batch --jobs/-j N`** (`batch/assign_batch.py`, `cli.py`, `pipeline.py`;
  env `PEAKY_JOBS`). Assigns the selected samples across a spawn process pool —
  ~3.5× faster on multicore. Byte-identical to a serial run: results are reduced in
  `sample_ids` order into the deterministic merge, and each worker gets its own
  pickled `PassConfig`. Per-worker `match_compounds` concurrency is scaled down
  (`PEAKY_MATCH_WORKERS`, `io_mascope.py`) so total server load stays bounded.
  `--jobs 1` keeps the exact serial path; default is physical-core count capped at
  the sample count. (`tests/test_batch_parallel.py`, 16 checks.)

### Changed (clustering — residual-space / common-mode redesign)

- **Cluster figures now cluster on de-glued residual correlation**
  (`batch/cluster.py`, `batch/clustering.py`, `reporting/pdf_report.py`). Raw
  pairwise correlation was dominated by a shared diel common-mode wave, collapsing
  distinct chemistries into one blob. The CHANGING set now runs assigned channels +
  gated unassigned bins through ONE unified space clustered on
  log → per-channel diel-anomaly → common-mode-removed residuals (`corr_space='raw'`
  restores the legacy behaviour); families are labeled by their assigned members
  ("co-varies with X"), anchor-free families flagged NOVEL. BACKGROUND is split into
  common-mode diel carriers / low-amplitude diel-structured / genuinely flat; short
  batches fall back to raw correlation. (`tests/test_cluster.py`,
  `tests/test_clustering.py`.)

### Added (off-grid discovery: certified-neutral + organothiophosphates)

- **MCP server** (`peaky/mcp_server.py`, `peaky mcp`; extra `pip install
'mascope-peaky[mcp]'`; see `docs/MCP.md`). Drives the pipeline from any MCP
  client (ChatGPT Developer Mode, Claude Desktop, Cursor) without a shell —
  tools: `health`, `list_workspaces/datasets/batches/samples`, `certify_neutrals`
  (offline), `assign_sample`/`run_batch` (background jobs → `job_status`).
  `io_mascope` stays a direct in-process HTTP client (peak tables never cross
  the MCP boundary); credentials stay server-side. Tool functions are plain
  Python (FastMCP imported lazily), so the offline suite covers them without the
  optional dependency.
- **Certified-neutral discovery** (pass 7 — `peaky/assignment/certified_neutral.py`,
  `run_pass_certified`, `scripts/certify_neutrals.py`; see `docs/CERTIFIED_NEUTRAL.md`).
  When ≥2 distinct ion channels in one spectrum converge on the same neutral core mass
  (different adducts, or reagent-cluster ladder rungs `[M+nUrea+H]+`, urea step 60.0324),
  those are N independent mass constraints on one unknown — a _certificate_ that licenses
  enumerating the expanded element box (P/S/Cl, past the per-peak caps) for that mass
  only, oracle-scored, isotope-gated (³⁴S/³⁷Cl/⁸¹Br; ¹³C never), committed onto every
  member peak under its own channel label. The pass-5 inverse: cross-channel evidence
  _licenses_ new formula space instead of _completing_ known formulas — so off-grid
  families (organophosphate pesticides, sulfonamide plasticizers) are discoverable
  generically, with no whitelist. Also interrogates weak M0 incumbents: a strong
  certificate (iso-confirmed or ≥3 channels) displaces a bogus single-channel fit (e.g.
  an unsupported `[M+Na]+`) via `clear_assignment`, audit-trailed. Reagent-free primary
  path; optional `ts_peaks` co-variation corroboration. Validated on the NBBS urea ladder
  (→ C₁₀H₁₅NO₂S) and cross-channel malathion (C₁₀H₁₉O₆PS₂); first real-ledger run
  blind-rediscovered benzothiazole (C₇H₅NS).
- **Organothiophosphate pesticide family** in positive pass-0 (`_known_species`): malathion
  - homologs + des-ethyl TP + ~14 common OP-thioate insecticides. P is off the grid and S
    above `max_S`, so these were structurally invisible; committed under a ≥2-channel **or**
    diagnostic-isotope gate (the fast-path/naming layer; certified-neutral is the generic path).

### Changed (corroboration + I/O robustness)

- **Generalized the pass-0 P-corroboration gate**: any confirmed diagnostic heavy-isotope
  envelope (³⁴S/³⁷Cl/⁸¹Br) substitutes for the 2nd ion channel — not a hard-coded
  `organothiophosphate`+³⁴S special case. ¹³C is explicitly excluded (every C formula has a
  ¹³C line, so it can't refute an off-grid P). A ³⁷Cl-confirmed single-channel chlorinated
  thiophosphate now commits; a ¹³C-only one still refuses.
- **WAF-retry the bulk batch loader** (`io_mascope.fetch_batch_peaks`): bounded exponential
  backoff on Cloudflare/origin transients (403/429/5xx/521/522, read timeouts); non-transient
  errors (legacy 404) re-raise immediately so the per-sample fallback still fires. Prevents a
  burst 521 from dropping whole-batch TS loads onto the per-sample loader (which hangs).

### Fixed (docs reconciliation)

- Pass-0 docs now list the organothiophosphate family + the isotope waiver; the "flat
  background" cluster panels are documented as amplitude-only (a coherent low-amplitude
  diurnal wave can be mislabeled flat); reagent-is-flat caveat added (reagent normalisation
  cannot remove the common-mode wave — it is real ambient signal); ~45 stale `passes.py:NNN`
  citations re-anchored by function name to `passes/{directors,core,postprocess,config}.py`.

### Added (¹⁵N-labelled nitrate CIMS)

- **Labelled-reagent covalent-product rescue** (`peaky/assignment/labeled.py`, pipeline
  stage `labeled_15n`). In a ¹⁵N-nitrate run a covalent ¹⁵N-organonitrate product sits
  *j·*0.997 Da off any grid formula, so it is left unexplained or absorbed by a
  partially-fluorinated fit. The pass re-enumerates the CHON grid at the shifted mass,
  substitutes ¹⁵N (`^N`), and commits only under a four-gate discipline (on-calibration
  mass, organonitrate plausibility `O≥3·n(¹⁵N)`, matched isotopologue, non-degenerate).
  No-op unless `profile.label_isotope` is set. `NO3_15N` now declares
  `label_isotope='^N'`, `label_max=2`.
- **¹⁵N-nitrate ¹⁴NO₃-cluster re-read** (`cleanup.relabel_nitrate_clusters`, post-tier
  stage `relabel_nitrate_clusters`). In a NOx-oxidation run the free chamber ¹⁴NO₃⁻
  clusters with oxygenated analytes to give `[X+¹⁴NO₃]⁻`, the exact isobar of the
  covalent organonitrate `[Y−H]⁻` (Y = X + HNO₃). ¹⁴NO₃ is kept **off** the scoring
  grid (an uncontrolled isobar competitor would flip genuine organonitrates arbitrarily);
  instead `[Y−H]⁻` is re-read as `[X+NO₃]⁻` only when the parent X is independently
  detected via its own `[X−H]⁻` and/or its ¹⁵N cluster `[X+¹⁵NO₃]⁻` (lenient bar). Tier
  preserved (exact isobar → same ion/mass/score). Gated on the labelled-nitrate profile.

### Fixed (¹⁵N over-reach + clustering)

- **Fluorine F/H-coherence cap** (`tiers.F_H_COHERENCE`). A partially-fluorinated M0
  (`F≥1 & F<2·H`, H-rich, sub-PFAS F) is the classic absorber of a mass shift the grid
  cannot express (¹⁵N-organonitrates in a ¹⁵N run); ¹⁹F is monoisotopic, so the fluorine
  count is a mass-only claim → demote Assigned→Candidate unless a ¹³C child pins the
  carbon count. PFCA/TFA (`H=1`) and true polyfluoro (`F≥2H`) untouched. One of three
  fluorine-exemption closures (with the plausibility carbon-cluster F-free-clause drop
  and the cleanup `(H+F)/C` carbon-rich floor).
- **¹⁵N-rescue calibration gate.** The covalent-product rescue now accepts a ¹⁵N reading
  only inside the run's own calibrated mass window (`|z| ≤ 2.6` on the corroborated ¹⁴N
  core) instead of a blind ±2 ppm window, so it never proposes a fill the tier engine
  would demote as an off-calibration coincidence.
- **Equilibration-settling family demote** (`cluster.py`). A family that is flat once the
  leading `SETTLE_FRAC` (0.18) window is dropped **and** starts high
  (`SETTLING_START_MIN` 0.8) is demoted as instrument/reagent settling; the `_starts_high`
  guard spares real early events. **Bright modest movers**: a bright channel
  (`≥1000 cps`) surfaces as a big changer at the lower `BIG_CHANGE_FOLD_BRIGHT` (2.0) fold.
- **Column-less empty match frame guard** (`cleanup` halogen recovery): a no-match
  `score_candidates` response can be a bare empty DataFrame with no columns; filtering
  `sample_peak_id` then raised `KeyError`. Now tolerated.

### Changed (BREAKING — output schema)

- **Report tier `Identified` renamed to `Assigned`.** The top assignment tier is now
  labelled **Assigned** everywhere it surfaces: the `tier` column values in
  `merged_ledger.csv` (and every per-file ledger), the workbook **Assigned** sheet
  (was "Identified"), the PDF report tier counts/labels, the GKA-widget legend, and
  the Summary "Tiers" rows. **This is a schema break**: downstream consumers that
  filter on `tier == "Identified"` must switch to `tier == "Assigned"`. The
  `Candidate` and below-assignability tiers are unchanged.
- The Summary M0 role label is now **"M0 (has formula)"** (was "assigned (M0)") to
  avoid colliding with the renamed tier; the role word "assigned" is otherwise
  unchanged.

### Added (plausibility hardening — Stage 3, demote-only)

- **One shared plausibility oracle** (`peaky/plausibility.py`): `is_oxygen_monster`
  (`O/C > 1.3`) and `is_carbon_cluster` (`DBE/C >= 1.0`, F-free, C≥2, half-integer-DBE
  radicals EXEMPT) now back BOTH the scrutiny `implausible()`/`scan()` flags and the
  new tier demotes, so a flagged formula and a demoted formula can never disagree. The
  carbon-cluster cutoff is `DBE/C >= 1.0` (NOT the earlier 0.75 proposal, which wrongly
  caught real aromatics — pyridine/coumarin/umbelliferone/furfural/phthalic anhydride
  all sit below 1.0 and are spared).
- **Per-file demotes** (`demote_oxygen_monsters`, `demote_carbon_clusters`, wired into
  `assign.run` after tiering): an oxygen-lattice monster (`O/C > 1.3` AND degeneracy
  mass-saturated — _not_ niso-gated, since a ¹³C confirms carbon count, not the O count)
  or a carbon cluster is demoted Assigned→Candidate + `below_assignability`. Never
  deletes a row.
- **New artifact `tables/plausibility_audit_<tag>.csv`** — one row per touched peak
  (`mz, neutral_formula, before_tier, after_tier_or_role, reason, evidence, degeneracy_note,
n_iso`); always written (header-only when nothing was touched) so the artifact set is
  stable.

### Fixed (off-calibration degenerate-winner displacement)

- **The winner-selection / cross-file merge could pick a mass-degenerate competitor
  that the pipeline's own tiering step then flags as off-calibration with no
  corroboration — displacing a better, corroborated assignment entirely.** Two
  layers were hardened so the calibration-sigma + isotope/cross-channel/series
  corroboration gate the tier engine computes is applied AT WINNER-SELECTION, not
  only at report time:
  - **Per-file re-arbitration** (`passes.rearbitrate_offcal_degenerate`, new
    `rearbitrate` stage after `siloxane`, before `degeneracy`/`tiers`). Pass 1
    commits the highest-`eff_score` candidate _before_ the mass calibration is
    fitted, so the off-cal arbitration penalty never sees it; with the local
    in-process scorer (`PEAKY_LOCAL_SCORING`, default in 0.5.0) a sub-ppm-coincident
    off-cal high-DBE/heteroatom "monster" can out-score the real on-trend molecule.
    The new stage re-uses `tiers._calibrate` (the isotopologue-backed CHO/CHON core)
    and displaces a winner that is off-calibration (>|2.6|σ), uncorroborated, AND in
    the aromatic-monster corner (`DBE/C ≥ 0.70`) with a stored alternative that is
    on-calibration, chemically plausible (`plausibility.implausible`), and strictly
    less unsaturated (lower DBE). The plausibility + lower-DBE guards are essential:
    a blunt "swap to the best on-cal alternative" reverses many correct calls.
    Corroborated, on-cal, locked, known-species, and series/anchor winners are never
    touched. No-op when uncalibrated.
  - **Cross-file consensus merge** (`assign_batch.align`). Per-file mass-calibration
    jitter can flip a degenerate pair in a single file (a competitor reads on-cal /
    Assigned there with a marginally higher local score) while the other files agree
    on the real formula. The winner is now the formula with the broadest
    **Assigned-tier cross-file support** — ranked by (Assigned-file count, file
    count, best tier, best score) — instead of the single highest per-file
    `ion_score`. A no-op when a cluster carries one formula.
  - Validated on a Ur⁺ batch: m/z 424.218 returns to **C18H30O10
    [M+NH4]+** (the α-pinene HOM oligomer, Assigned across 5 files, on the bundled
    Kang reflist) and m/z 464.143 returns to **C22H23N3O7 [M+Na]+** (on-cal CHON)
    instead of the off-cal C17H31N5O6 (5 N, no N source) and C36H17N (DBE-29
    azabenzo-PAH) the local scorer had selected — matching what the server-scored
    path already produced. 4 per-file swaps across the 11-file batch, every one an
    aromatic monster (DBE 21–35) → on-cal oxygenated molecule, zero false positives.

### Deferred

- **In-source fragment auto-detection.** A batch-level heuristic that relabelled an
  adduct-less protonated M0 as an `in-source fragment` of a heavier co-varying parent
  (full adduct-ratio + facile-loss + time-series triangulation), plus a companion
  series-coherence check that dissolved time-incoherent homolog ladders, was prototyped
  and **removed before release**: on real merged multi-sample data the triangulation
  over-fired (co-incidental facile-loss mass matches between unrelated co-varying
  analytes), so the `role=fragment` label, the report "Fragment ions" sheet, the grey
  Van Krevelen fragment marker, and the `ledger.mark_fragment` API were dropped. The
  retained O-monster + carbon-cluster demotes and the `plausibility_audit` CSV are
  unaffected. Fragment detection may return once a more discriminating gate is found.

## [0.5.0] — 2026-06-30 (reference peaklists + chemical-plausibility hardening)

Adds a context-gated literature/contaminant peaklist layer and closes a set of
chemical-plausibility gaps surfaced by manual review and a cross-pipeline
(Orbitool) comparison — the pipeline now assigns by mass **and** checks that the
isotope evidence + ionization chemistry actually support each Assigned formula.

### Added

- **Reference peaklists** (`peaky/reflists.py` + `peaky/data/peaklists/`): a curated,
  self-describing catalog (metadata + version + references + provenance) of known
  molecules per chemical system — seeded with α-pinene OH-oxidation HOM (Kang, FZJ
  E&U 557; 830 neutrals) and the Keller 2008 MS contaminant list (59 neutrals).
  Used three ways, all soft + provenance-tagged (never overrides an isotope-scored
  Assigned): (1) **selection prior** — a candidate on an active list wins a near-tie
  in arbitration; (2) **rescue-verify** — unexplained peaks matched by mass are scored
  with the server and committed if confirmed (or kept as a tentative low-quality
  Candidate when too dim to confirm); (3) **report** corroboration/rescue section
  - `tables/reflist_matches_*.csv`. Lists are context-gated by run metadata
    (contaminants always active).
- `docs/ASSIGNMENT_DETAIL.md` — exhaustive per-pass / per-gate pipeline reference.

### Changed (chemical-plausibility hardening)

- **Reagent-halocarbon relabel** — bromomethane reagent fragments mis-read as a bare
  element + reagent-cluster (e.g. CHBr₂⁻ as "C" via `[M+HBr+Br]-`) are reclassified
  on the invariant ion composition (CH₂Br₂→reagent, dibromoacetic acid→named).
- **Confirmed-isotope F-demote exemption** — a high-F formula is exempted only when a
  Cl/Br/S anchor's diagnostic isotope (³⁴S/³⁷Cl/⁸¹Br) is _confirmed_, not merely in
  the formula (a reagent-Br adduct's ⁸¹Br does not count).
- **Si-count intensity gate** (siloxane ladder **and** pass-0 silanediol) — a Si-rich
  commit requires its ²⁹Si M+1 to _match_ the Si count, not just be matched; stops a
  high-O HOM (e.g. C₁₀H₁₈O₁₁) being claimed as a siloxane on a too-weak envelope.
- **New tier demotes** (post-tiering, never deletes): carbon-cluster (F-free H/C<0.35),
  implausible-ionization (heteroatom-free hydrocarbon via an anion channel that needs
  an acidic/H-bond site), and speculative-residual (residual:\* commits resting on
  off-cal z, uncorroborated multi-N, 0-anchor series, or a sole minor channel).
- **Scrutiny page** — F-flag wording corrected (¹⁹F is monoisotopic — the F _count_ is
  unconfirmable; any ¹³C/⁸¹Br satellites confirm only carbon/the adduct), per-row
  evidence (score · ppm · isotopes · sane-alternative), and pagination.

### Fixed

- Report cover now states the **actual** sample-selection method (single-sample /
  brightest-coverage / representative) and a peak census (total / assigned /
  unexplained) from the ledger; reference-list section paginated (no clipping);
  single-sample reports include the Van Krevelen figure.

## [Unreleased] — 0.4.0 (public-release refactor)

A refactor pass preparing Peaky for the public `karsa-oy/peaky` repo: cleaner
install, content-stable reproducibility, organized outputs, a brightest-coverage
batch mode, and a full design-doc set.

### Added

- **`peaky setup`** — one-command workspace bootstrap: creates `.env` from the
  template, points outputs at the workspace's `output/` folder (`PEAKY_OUTPUT_DIR`),
  creates it, verifies the install (+ the Mascope connection if creds are set), and
  prints the layout + next steps. Re-runnable. Makes "clone → install → know what to
  do" a two-command path. Batch `--out-dir` now defaults to `$PEAKY_OUTPUT_DIR` (the
  workspace `output/`) else `~/peaky-output`.
- `docs/ARCHITECTURE.md` — the canonical design doc (ledger model, pass sequence,
  end-to-end data flow with diagram, reproducibility model, module map).
  Companion docs `docs/ASSIGNMENT.md` (what assignment produces, for a scientist)
  and `docs/OUTPUTS.md` (every artifact, where + what).
- `CHANGELOG.md` (this file).
- **Brightest-coverage batch selection** (`--select brightest`, the "bin-then-assign"
  mode). Bins all batch peaks by m/z and assigns each significant bin's _brightest_
  sample (greedy set-cover, `--coverage-target`/`--k-max`/`--height-floor`). Better
  analyte coverage than the time-grid+max-TIC default (which a reagent-CIMS run's
  reagent ion dominates); feeds the same assign → merge → report chain, so outputs
  are unchanged. A coverage play, not a speed play. (`sampling.select_brightest_coverage_samples`.)
- Legacy workspace-based Mascope server support (`io_mascope`): connects to older
  deployments where `/api/datasets` 404s, resolving workspaces/batches via the raw
  endpoints. Additive and gated — modern servers are unaffected.

### Changed

- **Import package renamed `mascope_assign` → `peaky`.** A `mascope_assign`
  back-compat shim aliases the old import path — including submodules — to the same
  `peaky` objects, so existing `import mascope_assign` code keeps working unchanged.
  Version bumped to 0.4.0.
- **PyPI distribution name is `mascope-peaky`** (`peaky` was already registered).
  The import package and the `peaky` CLI are unchanged — `pip install mascope-peaky`
  then `import peaky` / run `peaky` (dist ≠ import, like scikit-learn/sklearn).
- **Single canonical lockfile.** Removed the hand-maintained `requirements.txt`
  (which had drifted from the real pins); `uv.lock` is now the only pinned source.
  `pip install -e .` uses the pyproject ranges; `uv sync` uses the exact pins. CI
  gains a `locked` job that enforces `uv.lock` with `uv sync --frozen`.
- Moved `ROADMAP.md` → `docs/ROADMAP.md` (kept as development history); README now
  points at `docs/ARCHITECTURE.md` as the entry point for how Peaky works.
- Repository URL → `github.com/karsa-oy/peaky` (the public home).

### Fixed

- **Reproducibility: content is a pure function of inputs; only the report timestamp
  varies.** `pipeline.stamp_source_date_epoch()` pins `SOURCE_DATE_EPOCH` to a FIXED
  content epoch (`CONTENT_EPOCH`, 1980-01-01Z), so matplotlib PNG/PDF metadata and the
  openpyxl xlsx timestamps are constant — every figure's pixels, `merged_ledger.csv`,
  the per-file/cluster csv, and the xlsx tables are byte-identical for identical input
  data, **regardless of when the run happens**. Run time reaches output ONLY as visible
  PDF-cover text (the "generated" line + Report ID), the run-folder name, and
  `run_manifest.json`. The assignment xlsx's run-time "generated" cell was removed (it
  was the only run-time leak into a data file), and `write_excel` is now post-processed
  for byte-stability too. `test_determinism.py` asserts the contract: two runs at
  different times over the same inputs → identical figure/xlsx/csv bytes, with the PDF
  differing only by its visible cover timestamp.
- **`run_batch` now runs the FULL pipeline.** `peaky.run_batch` pointed at the
  assign-only `assign_batch.run` (no figures/report); it now maps to
  `pipeline.run_batch` (assign → cluster → Van Krevelen → report). `run_assign_batch`
  exposes the assign+merge half; `run_pipeline` aliases `run_batch`.
- `run_manifest.json` stores the input time-series path relative to the run dir (or
  absolute when referenced externally) instead of a bare basename, so it stays
  reproducible when the input TS is referenced rather than copied.
- Documented `cleanup.reclaim_envelope_tails` as a known no-op on real data (the leak it
  targets is absorbed upstream); kept but no longer implicitly trusted.

### Changed (outputs)

- **Run folders are organized into subdirectories.** A new `paths.RunPaths` is the single
  source of truth for the layout, shared by the writers and the report reader so their
  filename contract can't drift: `.png` → `figures/`, `.csv`/`.xlsx` → `tables/`, the PDF
  → `report/`. `merged_ledger.csv`, `run_manifest.json`, `batch_summary.json`, and
  `per_file/` stay at the run root (read by several modules + the cross-run registry).
- **The input time-series is no longer copied into every run.** A parquet passed by path
  is referenced in place; only a live-fetched series is persisted once, to `data/`. This
  removes a ~40 MB duplicate per run.
