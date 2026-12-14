# Peaky — Isotopes (pattern prediction + prescan → the grid's carbon cap)

This document explains **two number transforms keyed off isotope masses**: (a)
predicting an ion's isotopologue envelope `[(Δm, rel-intensity, label)]`, and (b)
the *prescan* that reads ¹³C satellites off the raw peak list to **cap the
formula grid's carbon before any scoring call**. It is a module deep-dive companion to
[`ARCHITECTURE.md`](ARCHITECTURE.md) (the whole pipeline),
[`CHEMISTRY.md`](CHEMISTRY.md) (the grid this constrains), and
[`SCORING.md`](SCORING.md) (the authoritative isotope *judge* — this module is
**not** a scorer).

**Code:** `peaky/chem/isotopes.py`. The prescan answers one cheap question —
*how large is C?* — so the candidate search shrinks before the server/local
scorer is ever called. (Its Br / Cl / S / Si flags, their evidence list,
`reagent_mzs` and `constrain_ranges` were removed in isotopes 0.5.3: no code read
them. Heteroatoms enter a neutral only through the pass-3 families'
`extra_elements`; `passes.build_ranges` reads only the carbon estimate.)

> Keep this in sync with the code. Every threshold below is a named constant or a
> literal in `isotopes.py`; if you change one there, change it here.

---

## 1. What this stage does

Two related jobs, both pure arithmetic on isotope masses + natural abundances:

- **`isotope_pattern(ion_formula)`** — convolve each element's per-atom isotope
  distribution into the ion's resolved M+1/M+2/M+4 envelope. This is what lets the
  envelope-completion pass recognize an unexplained peak as a committed parent's
  satellite.
- **`prescan(peaks)`** — walk the brightest peaks for the ¹³C satellite at its
  known Δm with a *plausible intensity ratio* and keep the largest carbon count it
  implies (`estimated_max_C`); `passes.build_ranges` caps C at
  `min(grid_c_max, max(12, estimated_max_C + 4))`, only when the estimate is
  above 0 (else the grid's own C-max stands); the residual stage A caps C at
  `min(40, max(12, estimated_max_C + 4))`, and at 40 when the estimate is 0.

```
PRESCAN (cap C)                                 PATTERN (predict an envelope)
raw peaks (mz, height)                          ion_formula
  │ sort by height, scan brightest ≤400           │ parse → element counts
  ▼ for each parent: probe parent+D_13C           │ convolve per-atom _ISO_DIST
  13C ratio → estimated_max_C                     ▼ (prune 1e-6)
  ▼                                               merge lines < merge_da (0.006)
build_ranges (passes):                            keep rel ≥ min_rel (0.03)
  C ≤ min(c_max, max(12, est_max_C + 4))          ▼  Δm in (0.4, max_shift 6.5]
                                                [(Δm, rel, label)] sorted
```

---

## 2. Inputs

- **`prescan`** — a peak table (`mz`, `height`).
- **`isotope_pattern`** — an **ion** formula string.

---

## 3. The transformation, stage by stage

### Prescan (the carbon cap)

1. **Sort.** Sort by height (the brightest peaks carry the isotope information)
   and scan the top **`n_scan` = min(N, 400)**.

2. **¹³C → carbon count.** Probe `parent + D_13C (1.003355)` within
   **`ppm_tol` (8)**. If the satellite/parent ratio is in **[0.003, 0.9]**,
   estimate `n_C = round(ratio / R_13C_PER_C)` with `R_13C_PER_C = 0.0107` (1.1 %
   per carbon); keep the running max (`estimated_max_C`).

### Pattern prediction

3. **Convolve** (`isotope_pattern`). Build the distribution as the per-atom
   convolution of `_ISO_DIST` (each element's `[(Δm_from_lightest, abundance)]`),
   keyed on the mass shift rounded to mDa. Prune paths below **`PRUNE` 1e-6** — soft
   enough that multi-atom cross terms survive (a 4-Si M+4 is a sum of many ~1e-3
   paths; an aggressive prune underpredicts it and a silanediol M+4 wrongly
   survives as a contaminant).

4. **Merge + threshold.** Keep lines with `0.4 < Δm ≤ max_shift (6.5)`; merge any
   two closer than **`merge_da` (0.006)** (the picker resolves them as one peak, so
   ⁸¹Br at +1.9978 and ³⁰Si at +1.9968 *add*); emit `(Δm, rel, label)` for every
   line with `rel ≥ min_rel (0.03)`. `_label_for_shift` names the dominant
   achievable isotopologue (restricted to combos the formula can form — a 1-Br
   ion's M+4 is `81Br+30Si`, never `81Br2`) when within **0.012 Da**, else `M+N`.

---

## 4. Constants reference

All in `peaky/chem/isotopes.py`.

| constant | value | role |
| --- | --- | --- |
| `D_13C` | 1.003355 | ¹³C−¹²C Δm |
| `D_37CL` | 1.997050 | ³⁷Cl−³⁵Cl Δm |
| `D_81BR` | 1.9979521 | ⁸¹Br−⁷⁹Br Δm (consistent with `passes._DBR`) |
| `D_34S` | 1.995796 | ³⁴S−³²S Δm |
| `D_29SI` | 0.999568 | ²⁹Si−²⁸Si Δm |
| `D_18O` | 2.004246 | ¹⁸O−¹⁶O Δm |
| `R_13C_PER_C` | 0.0107 | ¹³C satellite per carbon (1.1 %) |
| `R_37CL_PER_CL` | 0.3196 | ³⁷Cl/³⁵Cl |
| `R_81BR_PER_BR` | 0.9728 | ⁸¹Br/⁷⁹Br |
| `R_34S_PER_S` | 0.0443 | ³⁴S/³²S |
| `R_29SI_PER_SI` | 0.0510 | ²⁹Si/²⁸Si |
| `_HEAVY_ELEMENTS` | Br, Cl, Si, S | the M+2 drivers |
| `prescan` `ppm_tol` | 8.0 | satellite match window |
| `prescan` `n_scan` | min(N, 400) | brightest peaks scanned |
| ¹³C accept ratio | [0.003, 0.9] | range that yields a carbon estimate |
| C headroom (`passes.build_ranges`) | `min(grid_c_max, max(12, estimated_max_C + 4))`, applied only when the estimate is above 0 | cap above the estimate |
| C headroom (residual stage A) | `min(40, max(12, estimated_max_C + 4))`; 40 when the estimate is 0 | cap above the estimate |
| `isotope_pattern` `min_rel` / `max_shift` / `merge_da` | 0.03 / 6.5 / 0.006 | line floor / mass span / merge window |
| `PRUNE` | 1e-6 | convolution path floor (deliberately soft) |
| `_label_for_shift` tol | 0.012 Da | name an isotopologue vs fall back to `M+N` |

---

## 5. Metrics, defined

- **satellite ratio** — `height(parent+D_13C) / height(parent)`; compared to its
  acceptance window, **not** scored. Outside the window → no carbon estimate.
- **`estimated_max_C`** — `round(¹³C-ratio / 0.0107)`, the running max over scanned
  parents; the carbon ceiling fed to the grid.
- **`rel` (envelope)** — line intensity ÷ M0 intensity, after convolution + merge.
- **`Δm`** — intensity-weighted exact mass shift of a (possibly merged) envelope
  line.

---

## 6. Outputs

| artifact | content |
| --- | --- |
| `PrescanResult` | `estimated_max_C`; `as_dict()` (`{"estimated_max_C": n}`) for the manifest's `prescan` |
| `isotope_pattern` | `[(Δm, rel_intensity, label)]` sorted by shift, lines ≥ `min_rel` |

---

## 7. Properties, invariants & gotchas

- **The prescan is NOT a scorer.** It only proposes the grid's carbon ceiling;
  Mascope's maths (local or server) is the authoritative isotope judge
  ([`SCORING.md`](SCORING.md)). A ratio outside the window means "no estimate",
  never "reject the formula".
- **Heteroatoms are not read off the prescan.** A neutral's Br / Cl / S / Si come
  only from a pass-3 family's `extra_elements`; the element-evidence gate judges a
  committed heteroatom per row.
- **The prune is intentionally soft (1e-6).** Multi-atom M+4 cross terms are sums
  of many tiny paths; pruning hard underpredicts the M+4 and lets a silanediol M+4
  masquerade as a Cl doublet.
- **Merged lines add.** Two isotopologues closer than 6 mDa are reported as one
  line at their intensity-weighted mass, mirroring what the peak picker resolves.
- **Labels are formula-aware.** `_label_for_shift` only names combinations the
  formula can form, so a 1-Br ion never gets an `81Br2` label.
- **Two label conventions share the ledger's `iso_label`.** The scorer's labels
  count heavy atoms from the ion's MONO line (`81Br2`, `M0` = the mono line below
  a heavy parent, `13C+81Br`) and it commits an ion's most ABUNDANT isotopologue
  (a Br2 ion on 79Br81Br); peaky's own labels (`_label_for_shift`, pass 4's
  `(pair)`, the reclaim tails) count from the PARENT line (`2x81Br`, `81Br(pair)`,
  `81Br+13C`, `M+5`). No column records the producer, so the per-file isotope facts
  (`evidence._measure`, which the merge vote's class reads) read a child both ways against the committed line (`resolve_child`
  and `judge_source` below). The evidence scale probes isotope lines with its
  own line model (docs/EVIDENCE_LEVELS.md §5.3).
- **`D_81BR` was corrected** to 1.9979521 (AME2020) from a stale 0.16 mDa-low
  value. The residual pass's doublet constant is the exact 1.9979535 of
  chemistry's masses since 0.10.0 (it was the same stale value); the two agree to
  1.4 µDa, far inside every window that reads them.

---

## 8. Code map

| function | role |
| --- | --- |
| `isotope_pattern` | convolve per-atom `_ISO_DIST` → resolved `(Δm, rel, label)` envelope |
| `_label_for_shift` | name the dominant *achievable* isotopologue at a shift (or `M+N`) |
| `prescan` | scan brightest peaks for ¹³C satellites → `PrescanResult` (the carbon estimate) |
| `_find_partner` | nearest peak to a target m/z within ppm (the satellite probe) |
| `PrescanResult` | the carbon estimate (+ `as_dict` for the run manifest) |
| `split_label` / `parse_label_part` | a child label's `+` parts and each part's heavy atoms (`kx`, counts, `(pair)`, `81Br/37Cl(pair)`, `M0`, `M+n`) |
| `heavy_probability` | P(a heavy configuration) vs the all-light line: the multinomial over the ion's atoms |
| `committed_configuration` | the parent's committed isotopologue, read off its m/z (5 / 20 ppm) |
| `resolve_child` | a label read both ways against the committed line: shift, readings, joint expectation, the elements it adds |
| `fit_position_sigma` / `position_window_ppm` | σ(h)² = a² + b²/h self-fitted on a source's `13C` children; max(1 ppm, 4σ(h)) |
| `judge_source` / `line_facts` | one source's children and isotopologues lists placed and banded; what a pair's kept lines give |

## 9. The isotope-led search (`batch/isoled.py`, off by default)

A line left unassigned at the end of a batch whose own heavy-isotope partner line is measured is searched again
with the count of that element fixed by the measured ratio. The outcome is an **ion formula by isotope-led
search** with a grade -- single formula, candidate, several, none, or count not fixed. It is not an evidence level and not
a merged-ledger row: it lives in the record's `iso_led_*` columns and the stage's own tables only. (Taking it
through the level stage is a later step.) `$PEAKY_ISOTOPE_LED=1` turns it on (unset, empty or `0`: off, and
nothing runs; any other value is refused at run start).

- **Measure.** Per spectrum, the tallest stamped peak within 0.5 FWHM of the record's m/z is the line; at each
  spacing (+1.997050 37Cl, +1.997954 81Br, +1.995796 34S) its partner is the tallest peak within 0.5 FWHM of
  line + spacing. Over the spectra holding both: the pooled ratio (area, or height x ((m + d) / m)^exponent of
  the width model), its relative standard error, r(log, log), the partner's offset and its standard error, the
  partner's median per-spectrum S/N, and whether it is another ion's committed line. The same one spacing below:
  a line that is the heavy line of a co-varying line below it is not searched (`m0_is_heavy_line`).
- **Trigger, strictly.** The line is seen in >= 3 spectra (fewer never triggers); the partner is present with it
  in >= 3 spectra and in >= 60 % of the line's spectra; r >= 0.8 where >= 8 spectra; the partner's MEDIAN
  per-spectrum S/N >= 10 (no pooling by sqrt(n): a 0.9-S/N line seen 670 times is not a measured partner); not
  another ion's committed line in more than half of them.
- **One element per partner peak.** The three spacings lie within 2.2 mDa, so the three windows often hold the
  same physical peak; elements whose partner rows are the same peak in >= half of the shared spectra are one
  partner, and its measured offset decides the element: an element is a hypothesis when |offset - spacing| is
  within the run's mass accuracy for a difference of two positions there (twice the calibrated mass window at
  the partner m/z, or 3 standard errors of the offset, whichever is larger). One left: decided. Several (a TOF, or a wide window): all are searched and
  the outcome is at most `several`. None: `partner_off_spacing`. The reading text names the element used.
- **Count, by likelihood.** The ratio's uncertainty is sigma = sqrt(sigma_line^2 + sigma_resp^2): sigma_line the
  standard error of the pooled ln ratio from its per-spectrum scatter; sigma_resp the run's isotope-line accuracy
  at the partner's S/N -- on an Orbitrap-class run each file's minor-line response (iso_response, fitted on the
  13C lines of many committed CHO / CHON ions: ln(median / 20 % quantile) / 0.84 at that S/N, the median over the
  files, at least 0.05); else the PASS 13C pairs of tables/ratio_calibration.csv (1.4826 x median |ln(measured /
  expected)|, >= 10 pairs); else 0.10. With d_n = ln(ratio / (n x per atom)), the count is fixed at the best n
  only when |d_best| <= 3 sigma and the likelihood ratio over the runner-up, exp((d_runner^2 - d_best^2) /
  (2 sigma^2)), is >= 20; otherwise `count_not_fixed` (`between_bars` / `beyond_3_sigma`). An undecided partner
  carries only the elements whose count is individually fixed (none: `count_not_fixed`, never `several`).
  No count can be fixed above sigma = ln 2 / sqrt(2 ln 20) = 0.283; a run whose response sigma alone exceeds it
  records "isotope ratios not usable on this run (sigma x, source y)" once, in isotope_led.json and the decoy table. sigma_line, sigma_resp, d_best and the likelihood ratio are
  columns of the record.
- **The committed-ion readings** (the run's committed Cl / Br / S ions measured the same way) are recorded as
  information only and gate nothing: those readings include wrong or blended assignments of the main search
  (Cl-rich readings at 2-3x their expected M+2), so their scatter is not the instrument's ratio accuracy.
- **Search.** Ions of C0-3 H0-4 N0-3 O0-8 S0-2 Cl0-4 Br0-3 I0-2 (even-electron, H <= 2C + N + 4, charge from the
  run's polarity) carrying, for every partner, one of its (element, n) hypotheses, inside the run's calibrated
  mass window (axis_bound.csv |centre| + bound at the m/z; else 3 x sigma; else 5 ppm). Each candidate's own fine
  structure must reproduce every partner's ratio at its measured offset within 3 sigma, and predict less than half of one
  atom's line where an element was measured absent.
- **Chance, per run.** Every record that reached the search with its elements decided is searched again at 24
  decoy positions, m/z +-(2 x its window + 5, 10, ..., 60 mDa), its partners' measured ratios and offsets kept.
  The share of decoy trials leaving exactly one formula is the run's chance of a single-formula fit
  (tables/isotope_led_decoys.csv per record; totals in isotope_led.json). One formula is graded `single_formula`
  only when that chance is <= 1 % over >= 100 trials; otherwise `candidate` ("candidate, chance level x %").
  The bound: on the reference runs the decoy rate was 0.5 % on Orbitrap batches and 4.0 % on a field TOF batch
  (half its single fits chance); at 1 % no more than about one in ten of a run's single fits can be chance.
- **Outputs.** New columns of tables/unassigned_record.csv (`iso_led_outcome`, `_why`, `_element`, `_partner_mz`,
  `_offset_da`, `_ratio`, `_expected`, `_n_spectra`, `_partner_snr`, `_sigma_line`, `_sigma_resp`, `_sigma`,
  `_d_best`, `_lr`, `_count`, `_formulas`,
  `_window_ppm`, `_chance`, `_reading`; every existing field's text unchanged, written last through a temporary
  file), tables/isotope_led.csv, tables/isotope_led_decoys.csv, tables/isotope_led.json (outcome counts over every
  record, the triggered count, the response-sigma source, the committed-ion readings, the chance record). Nothing else changes:
  merged_ledger.csv, evidence_levels.csv and batch_summary.json keep their bytes.
- **A finished run.** `python -m peaky.batch.isoled RUN_DIR OUT_DIR` reads the run's record, stamp
  (per_file/_batch_ts.parquet, else data/*_ts.parquet), axis_bound.csv and batch_summary.json (the polarity: its
  `polarity`, else its reagent's profile; the label is never parsed) and writes the outputs into OUT_DIR/tables,
  locally.
