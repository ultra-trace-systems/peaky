# Peaky — Reagents & profiles (the single mode switch)

This document explains **how one reagent choice configures the whole pipeline** —
the analyte adduct channels, the grid element box, the time-series normaliser, and
the labeled reagent-ion clusters — and **how reagent-cluster m/z are enumerated
and matched**. It is a module deep-dive companion to
[`ARCHITECTURE.md`](ARCHITECTURE.md) (the whole pipeline, §6 *Reagent profiles*),
[`CHEMISTRY.md`](CHEMISTRY.md) (the adduct shifts + grid the profile drives), and
[`ASSIGNMENT.md`](ASSIGNMENT.md) (which consumes the reagent labels).

**Code:** `peaky/chem/profiles.py` (`ReagentProfile` + the registry + `resolve`)
and `peaky/chem/reagents.py` (the cluster-ion library + `label_reagents`).

> Keep this in sync with the code. Every threshold below is a named constant or a
> literal in `reagents.py` / `profiles.py`; if you change one there, change it here.

---

## 1. What this stage does

In chemical-ionization MS the reagent anion/cation forms **bright cluster ions
that are not sample chemistry** (bare Rₙ, R·water, R·HBr, protonated-urea
clusters). Left alone they dominate the unexplained residual by signal. This layer
does two things:

1. **Profile selection** — pick (or auto-detect) one `ReagentProfile`, which is
   *everything the pipeline needs to treat the reagent correctly*: polarity, the
   analyte adduct channels, a documented element box (`ranges`, read by no search), the normaliser (`reagent`/`tic`), the
   reagent-ion regex, the assignment context, and any isotopic purity. **The
   reagent is the single switch that flips the same pipeline negative- or
   positive-mode.**
2. **Reagent labeling** — enumerate the cluster m/z (with halogen isotopologue
   combinations) and mark matching ledger peaks `role='reagent'`, recording the
   *known* cluster ion formula as the assignment.

```
peaks  ──► resolve('auto', peaks)              name/alias ──► resolve(name)
              │ detect_adduct in sample? → profile      │
              │ else ValueError (name --reagent)        ▼
              ▼                              ReagentProfile {polarity, adducts,
        ReagentProfile  ────────────────────► ranges, normaliser, reagent_ion_re,
              │                                 detect_adduct, context, purity}
              ▼  reagent_for_adducts → library key ("Br"/"I"/"Cl"/"urea")
        build_library:
          halide  → bare Rₙ⁻ (odd closed-shell, even radical) · Rₙ·neutralₖ · ROₙ⁻
                    (all halogen isotopologue combos)
          urea    → [Rₙ+H]⁺ protonated series (n=1..6)
              ▼  label_reagents (±ppm 15, nearest label, known ion_formula)
        ledger peaks marked role='reagent'
```

---

## 2. Inputs

- A **reagent selector**: a name/alias (`"Br"`, `"uronium"`, `"15no3"`), or
  `"auto"` + a loaded peak table.
- Optional **`--reagent-config`** JSON/TOML registering extra/override profiles.
- For labeling: the **ledger** (peaks with `role`/`mz`/`peak_id`).

---

## 3. The transformation, stage by stage

1. **Resolve a profile** (`profiles.resolve`). A name/alias hits `_BY_ALIAS`
   directly. `"auto"` detects from the sample: every **diagnostic `detect_adduct`**
   among the server's own matches (`io_mascope.recognised_adducts`) is found and
   the profiles they name are composed (a weak signature such as bare `[M]+.`
   counts only when no specific one matched; a profile-only signature, `[M]-.`,
   counts only when every stamp on the table is one of its profile's own adducts).
   When none is present it **raises**,
   naming the mechanisms it saw and their polarity, and asks for `--reagent`; it
   never picks a profile by polarity, and never reads the batch or sample name.
   A `config` path is loaded (registered) before resolving.

2. **The profile configures everything else.** `ReagentProfile` (frozen) carries:
   `polarity`, `adducts` (analyte channels), `ranges` (the element box the
   reagent's analytes span, as a [`CHEMISTRY.md`](CHEMISTRY.md) range string --
   **documentation only**: no search reads it; the per-peak grid box is
   `directors.build_ranges` from the context profile, CHO(N) only, and S / P / Si /
   F / Cl / Br / I reach a neutral only through the context's pass-3 families and
   the curated pass-0 lists, so widening the string widens nothing;
   `tests/test_heteroatom_routes.py` pins this), `normaliser` (`reagent` or `tic`, for the
   TS/correlation layer), `reagent_ion_re` (regex on `ion_formula` picking reagent
   ions), `detect_adduct`, `context` (the assign-time mode + VK priors + caps), and
   `purity` (a labelled reagent's isotopic purity — `assign.run` publishes it via
   `isotopes.set_label_purity`, and it then sets the height of a `^X` ion's
   unlabelled impurity line in both the local scorer's `predict_isotopes` call and
   peaky's own envelope predictor `isotopes.isotope_pattern`; unset ⇒
   `isotopes.LABEL_PURITY_15N` = 0.98), and — for labelled reagents — `label_isotope` /
   `label_max` (the caret heavy isotope a *covalent product* can carry and its max
   count; drives the heavy-isotope rescue in `labeled.py`), the optional
   `height_cutoff_x_edge` (§3a below), and the declared `side_channels` (§3b
   below: `[M+NH4]⁺` on `UR`, none elsewhere). Built-ins: **`BR`**
   (Br⁻, neg, normalise on reagent), **`UR`** (urea/uronium, pos, normalise on
   TIC), **`NO3`** (nitrate, neg, reagent), **`NO3_15N`** (¹⁵N nitrate, neg, TIC,
   `purity 0.98`, `label_isotope='^N'`, `label_max=2`), **`IODIDE`**
   (I⁻, neg, normalise on reagent; adducts `[M+I]⁻`/`[M-H]⁻`/`[M+I2]⁻`/
   `[M-H+I2]⁻`), **`NH4_15N`** (¹⁵N-labelled ammonium, pos, TIC, `purity 0.98`,
   adducts `[M+^NH4]⁺`/`[M+H]⁺`, `label_isotope=None`), **`NH4_14N`** (unlabelled
   ammonium, pos, TIC, adducts `[M+NH4]⁺`/`[M+H]⁺`, the `uronium` context: every
   main-channel commit is the reagent-N isobar of the amine X+NH3, settled by the
   batch's amine gate -- `cleanup.prefer_amine_over_ammonium`), **`PAM`** (`PAm`,
   protonated n-propylamine, pos, TIC, adducts `[M+H]⁺`/`[M+C3H7NH3]⁺`, context
   `aminium`; provisional), **`LUMO_NEG`** (`LUMO_neg`, the fluoranthene
   source in negative polarity, TIC, adducts `[M-H]⁻`/`[M]⁻·`, context
   `lumo-neg`; see the note below).

   > **The fluoranthene source in negative polarity (`LUMO_neg`, Mascope mode
   > "Low pressure, negative", ion types electron attachment and deprotonation).**
   > The same low-pressure source as `EasyIC`, run with negative polarity: the
   > reagent ion is the fluoranthene radical anion C₁₆H₁₀⁻· (202.0788), the base
   > peak. **Channels:** `[M-H]⁻` (the acids: NO₃⁻ = nitric acid, formate, Br⁻,
   > the perfluoro series C₃F₇O⁻, C₆F₁₁O₃⁻ … read as `[M-H]⁻` of fluorinated
   > neutrals) and **`[M]⁻·` as a real grid channel** (SO₂⁻·, SO₃⁻·, phthalate
   > radical anions such as DEHP C₂₄H₃₈O₄⁻· 390.2776, alkyl-anthraquinone-like
   > C₁₆H₁₂O₂ / C₁₇H₁₄O₂ / C₁₈H₁₆O₂ ⁻·). `[M]-.` is in `io_mascope.ADDUCT_TO_MECH`
   > (the standard notation of Mascope ≥ 1.10) but in `PROFILE_ONLY_ADDUCTS`: it
   > opens only where a profile lists it in `adducts`. On the nitrate profiles it
   > stays the ion-only line; a server's `[M]-.` stamp is never detected into a
   > run's channels (`detect_adducts`), never seeds the mass-error estimate
   > (`_anchor_errors`), cannot be opened with `--side-channels`, and an ion-only
   > row publishes no mechanism. `peaky publish` and `publish-batch` resolve the
   > `[M]-.` mechanism only for a run whose profile opened it (the run's
   > `stats.profile_channels`, or a batch's `reagent`; `publish.mechanism_names`):
   > the cleanup's radical-anion relabel writes `[M]-.` rows on nitrate runs too,
   > and those publish a null mechanism as before. On this profile `[M]-.` is NOT
   > a minor channel (`passes.core.minor_channels_of`: no eff-score penalty, no
   > partner needed at commit, primary in the speculative-residual demote); on
   > every other run it stays one. SO₂⁻· and SO₃⁻· (carbon-free, and sulfur is
   > off the grid) commit as `[M]-.` through the pass-0 known-species list, which
   > names them for the `lumo-neg` context only. Auto-detect reads `[M]-.` as a
   > **weak, profile-only** signature, under one rule: it selects `LUMO_neg` only
   > when EVERY stamp on the table is one of the profile's own adducts (`[M]-.` and
   > `[M-H]-`, legacy spellings `-` and `-H+` included). Any other stamp -- a
   > reagent cluster, a positive-mode channel, a bromide cluster without
   > `[M+Br]-`, an unreadable mechanism -- drops the hit, and the table resolves
   > exactly as it did before `[M]-.` was mapped (to its other signatures, or the
   > auto-detect error). **Evidence:** a December 2026 room-air run on an Orbitrap
   > with the low-pressure fluoranthene source (739 files over 27 h) plus a
   > 5-minute nitrogen-overflow test. The spectrum is almost entirely made by the
   > source: fluoranthene and 57 ions made from it (C₁₆H₁₀N⁻ at 22 % of the
   > reagent ion), 175 N-rich, H-poor "discharge" anions (C₂H₂N₄⁻·, C₂N₃⁻
   > dicyanamide, C₃N₂O⁻· …; 45 % of the summed signal, still there in pure
   > nitrogen), 73 electrode metal-oxide lines (Cr, Fe, Ni, Mo, W, Mn, Cu oxides,
   > every isotopologue above 1 % a row of its own) and the air-plasma anions O₃⁻·,
   > CO₃⁻·, HCO₃⁻, NO₂⁻, CNO⁻. These 311 ions are the measured library
   > `peaky/data/source_ions/lumo_neg.csv` (`build_library("LUMO_neg")`;
   > admission: picked in ≥ 97 % of the files, hourly medians within ×1.3 over
   > the run, composition within 1 ppm; an N-rich composition an ordinary CHO /
   > CHNO formula also matches was left out unless its ¹⁵N line confirmed the N
   > count). NO₂⁻ and HCO₃⁻ are plasma-made on this source and listed on purpose.
   > The library labels at **3 ppm at most** (`reagents.LIBRARY_PPM_CAP`; the run
   > labels at 12 ppm, which around 311 masses on an Orbitrap took real
   > neighbours 7–12 ppm away) and never labels a peak closer to one of its
   > protected analyte ions (NO₃⁻, SO₂⁻·, SO₃⁻·, Br⁻, Cl⁻, I⁻, formate, acetate,
   > lactate, TFA, SF₆⁻·, SF₅⁻, PF₆⁻, C₃F₇O⁻, DEHP⁻·, C₁₆H₁₂O₂⁻·, C₁₇H₁₄O₂⁻·;
   > `reagents.PROTECTED_ANALYTE_IONS`) than to the entry. The cap and the guard
   > apply in exactly three functions: `label_reagents`,
   > `reclaim_reagent_clusters` and `strip_reagent_cluster_rows`. The reagent
   > EXCLUSIONS read the whole library at their own tolerance: the calibration
   > core (`calpool.core_rows` at `REAGENT_PPM` 12 ppm, fed by the batch pool and
   > `calfile._reagent_masses`) leaves out a line within 12 ppm of a library ion,
   > and the HC0 table (`halclusters.reagent_line_mz`) one within 2.5 ppm /
   > 0.3 mDa; no protected ion lies within 12 ppm of a library row. A metal-oxide row
   > predicts no isotope satellites (peaky has no Cr / Fe / Ni / Mo / W / Mn / Cu
   > isotope table; the isotopologues are rows of their own). The `lumo-neg`
   > context is ambient air with the aromatic end opened (H/C ≥ 0.3, DBE/C ≤ 1.0,
   > as the positive `easyic` context): the same heteroatom caps, grid box,
   > pass-3 families and carbon-free allowlist. **Limits:** built from ONE
   > instrument's room-air run; almost no sample ions were available to validate
   > the analyte channels; `[M]-.` rows read at whatever tier and evidence level
   > the existing rules give (tier: `tiers.BACKGROUND_CHANNELS` holds an
   > uncorroborated `[M]-.` row at Candidate unless the channel carries a High
   > pass-1 backbone row in the file; level: `levels.space.ION_ONLY` reads every
   > `[M]-.` row as the ion only, so its claim stops at the ion). Not opened: no
   > O₂⁻, CO₃⁻ or NO₂⁻ adduct channel, no side channel, no ion-only bucket.

   > **Propylamine (`PAm`, server mechanism `[M+C3H7NH3]+`).** Analytes cluster onto
   > the reagent ion C₃H₁₀N⁺ (+60.0808); only bases stronger than propylamine take
   > the proton (`[M+H]⁺`), so that channel is mostly other amines, which is why the
   > `aminium` context lifts uronium's H/C ceiling from 2.6 to 3.0 (trimethylamine
   > C₃H₉N is 3.0). The cluster's N is isobaric with analyte N (X·C₃H₁₀N⁺ = `[M+H]⁺`
   > of X+C₃H₉N), so the channel is in `tiers.N_DONOR_ADDUCTS` and the reagent-N
   > hydrocarbon re-read, like urea and NH₄⁺. The reagent ions [(C₃H₉N)ₙ+H]⁺
   > (60.081, 119.154, ...) are labelled by `build_library("propylamine")`. The
   > evidence levels read the profile's own tables (docs/EVIDENCE_LEVELS.md §4, §6):
   > the reagent ions, their clusters and the shipped PAm reference ions go to the
   > reagent bucket, and an N-free neutral read as `[M+H]⁺` keeps its split open
   > (4c) -- a declared chemistry rule with no PAm truth set behind it.

   > **Iodide is a soft adduct source with a monoisotopic reagent.** Most analytes
   > appear as the `[M+I]⁻` cluster; strong acids also deprotonate to `[M-H]⁻` (both
   > server-confirmed on the 2026-07-21 batch — HNO₃ as `[HNO3+I]⁻` *and*
   > `NO3⁻`, formic/acetic acid as `[M-H]⁻`). Because ¹²⁷I is the **only** iodine
   > isotope, covalent iodine cannot be isotope-confirmed and is kept **OFF the
   > neutral grid** (`build_ranges` keeps every heteroatom at 0, like F/P; `IODIDE.ranges` names no `I` either) — iodine reaches a neutral
   > only via the adduct or the pass-0 `reactive_iodine` known-species family (HOI,
   > HIO₂, HIO₃, OIO, INO₂, INO₃, ICN, INCO, ICl, IBr — the canonical iodide-CIMS
   > analytes; 8 committed at <0.6 ppm on the 2026-07-21 batch; ICl/IBr carry
   > their ³⁷Cl/⁸¹Br envelope). The oxyacids also own their `[M-H]⁻` lines
   > (IO⁻/IO₂⁻/IO₃⁻ are **not** reagent-oxide labels under iodide). `[M+I2]⁻` is
   > kept as a secondary channel (server mechanism `+I2-`); the time-stable
   > pure-iodine oxides (I₂O⁻/I₃O⁻) are pre-labelled reagent background, so that
   > channel does not run wild on them.
   >
   > **`[M-H+I2]⁻` — the deprotonated-acid · I₂ cluster.** Acids the run already
   > believes on `[M+I]⁻`/`[M-H]⁻` ALSO appear as the conjugate base bound to I₂
   > (I₂⁻· is the brightest reagent ion): `[HCOOH-H+I2]⁻` @298.807, acetic
   > @312.823, carbonic @314.802, glycolic @328.818, HNO₄ @331.792. A
   > relabel-only decomposition alias like the Br `[M+HBr+Br]⁻` — **no server
   > mechanism**; the pass-3 resolver (`_resolve_acid_i2_clusters`) scores the
   > covalent alias `(A-H+I) [M+I]⁻` (the identical ion — the `CHIO2`-style
   > reading the series passes once invented) and commits the acid. It claims
   > UNEXPLAINED peaks only and skips iodine-bearing / O-free anchors, so the
   > pass-0 reactive-iodine species keep their I₂X⁻ lines (`HOI2⁻`/`I2NO2⁻`
   > were ruled ambient analytes on TIME behaviour, not acid clusters).

   > **¹⁵N-nitrate ¹⁴NO₃-cluster hazard.** In a NOx-oxidation run the chamber holds
   > abundant *unlabelled* ¹⁴NO₃⁻, so a highly-oxygenated analyte X forms
   > `[X+¹⁴NO₃]⁻` — the **exact isobar** of the deprotonated covalent organonitrate
   > `[Y−H]⁻` (Y = X + HNO₃). `[M+NO3]-` (¹⁴N) is therefore **deliberately kept OFF
   > `NO3_15N.adducts`** (adding it would let the scorer arbitrate the isobar
   > arbitrarily); instead the post-tier `relabel_nitrate_clusters` pass re-reads a
   > covalent organonitrate as the cluster only when the parent X is independently
   > corroborated (ASSIGNMENT_DETAIL §3.9). The ¹⁵N cluster channel is the ordinary
   > `[M+^NO3]-`.

   > **¹⁵N-labelled ammonium (`NH4_15N`, `^NH4+` ionisation mode, server mechanism
   > `+^NH4+`).** Built from the 2026-09-10 exploratory acquisition
   > (one 19-min file, m/z 40–600, interleaved MS1/MS2). The analyte cluster is
   > `[M+^NH4]⁺` (+19.0309); `[M+H]⁺` is a **declustering** product (the proton
   > stays on the analyte when the cluster splits) at 0.3–0.95× the adduct for
   > esters, ketones and aromatics. **Why the label:** with ¹⁴NH₄⁺ the adduct of a
   > CHO neutral X is mass- and isotope-identical to `[M+H]⁺` of the amine X+NH₃
   > (the degeneracy `prefer_amine_over_ammonium` arbitrates by time behaviour);
   > with ¹⁵N the adduct sits +0.99703 Da from every unlabelled ion, so each
   > `[M+^NH4]⁺` commit is free of it, `tiers.N_DONOR_ADDUCTS` does not apply, and
   > ambient amines are still read on `[M+H]⁺` at their ¹⁴N mass (C9H18N2O /
   > C11H22N2O `[M+H]⁺` were the 4th/10th brightest ions of the file).
   > **Measured facts that shaped the profile:** (i) the ¹⁴N satellite / ¹⁵N
   > adduct ratio is 0.018–0.021 on the 20 brightest adducts → effective purity
   > 0.98 = the reagent's nominal 98 atom %, ambient ¹⁴NH₃ contributes nothing
   > detectable, so **`[M+NH4]⁺` is not a channel** (assign.run keeps it closed
   > even when `--side-channels` asks — it would only re-claim the satellites as
   > bogus M0s), and
   > **neither is `[M+Na]⁺`**: Na − ^NH4 = 3.9584 Da while C2H4 − O2 = 3.9585 Da, so
   > `[X+Na]⁺` of a hydrocarbon sits 0.2 mDa from `[(X−C2H4+O2)+^NH4]⁺` and the
   > complexity prior picks the hydrocarbon (palmitic acid read as C18H36·Na⁺; 114
   > such fits on the exploratory file, unresolvable at R 60k) — a CI source makes
   > no Na⁺, so the labelled reagent reading is the parsimonious one;
   > (ii) the bare reagent ions `^NH4⁺` 19.031 / `^NH4⁺·H2O` 37.041 /
   > `(^NH3)2H⁺` 37.054 sit **below** the window and none of their in-window
   > hydrates (55.05–55.08, 73.06–73.10) is present above 1 kcps → normaliser
   > `tic`; `build_library("ammonium15N")` still enumerates them for wider
   > windows; (iii) **in-source dehydration is strong**: C11H14O2 shows
   > `[M+H-H2O]⁺` at 0.9× `[M+H]⁺`, and C12H18O2 shows *no* surviving `[M+H]⁺` at
   > all — only `[M+H-H2O]⁺` (113 kcps) and `[M+^NH4-H2O]⁺` (43 kcps). MS2 of the
   > parents reproduces the cascade (197.130 → 179.107 → 161.096; 213.162 →
   > 195.151 / 177.127). `cleanup.relabel_ammonium_dehydration` (stage
   > `nh4_dehydration`, ASSIGNMENT_DETAIL §3.7b) re-reads the alkene/enone `[M+H]⁺`
   > and `[M+^NH4]⁺` of X−H2O onto the hydrate X when X owns the labelled channel
   > and a declustering product is present; (iv) a uronium crossover `[urea+H]⁺`
   > (61.040, the source alternates with the urea module) is present but no
   > analyte urea adduct was seen, so the urea channel is not in `adducts`;
   > (v) `label_isotope=None`: an ammonium reagent adds no covalent ¹⁵N to a
   > product, so the labeled.py rescue must not run. MS2-confirmed identities on
   > that file: benzothiazole `[M+H]⁺` (HCN loss → C6H5S⁺), succinic acid
   > `[M+^NH4]⁺`, octamethylcyclotetrasiloxane (D4) on both channels, a C11H14O2
   > acetate ester (acetylium 43.018 + acetic-acid loss → C9H11⁺).

### 3a. `height_cutoff_x_edge` — the one field a *site* sets, not the reagent

The height-gated passes gate on a **multiple of the sample's own noise edge**
(the 1st percentile of its picked peak heights — see
[`ASSIGNMENT_DETAIL.md`](ASSIGNMENT_DETAIL.md) §3.1). The package policy is
`passes.config.AUTO_HEIGHT_CUTOFF_X_EDGE` = **`"auto"`**: a batch run derives the
multiple from the batch's own peaks (`admission.derive_height_cutoff_x_edge` —
the smallest of 1 / 1.5 / 2 / 3 / 5 / 8 / 12 / 20 at which the peaks it admits are
at most 20 % transient), a single sample with no batch reads it as
`DEFAULT_HEIGHT_CUTOFF_X_EDGE` = **1.0**. A profile may carry its own number (or
`"auto"`) to pin the behaviour for its instrument. Resolution order, implemented
once in `profiles.resolve_height_cutoff_x_edge` and applied wherever a profile is
resolved and a `PassConfig` is built:

```
an explicit --height-cutoff-x-edge / cfg value   (a number, or "auto")
    > the reagent profile's height_cutoff_x_edge  (a number, or "auto")
        > AUTO_HEIGHT_CUTOFF_X_EDGE ("auto": derived per batch; 1.0 without one)
```

Both "explicit" levels are **unset by default** — the flag and
`PassConfig.height_cutoff_x_edge` are `None` — so explicitness is read off the
value rather than guessed by comparing it to a default. An explicit multiple
therefore always wins: asking for `1.0` against a profile that says `5.0` gets
you `1.0`, asking for `auto` gets the derivation, and re-resolving that config
further down the pipeline does not flip it back. The batch path replaces the
`"auto"` token by the derived NUMBER on the config every per-file run copies
(so `PassConfig.height_cutoff_x_edge` holds a number by the time any pass gates),
and the reproducibility manifest fingerprints the *token*, never the derived
number (which lives in `counts`, like the persistence threshold). Read the
multiple in force off `PassConfig.height_cutoff_x_edge_resolved`, never off the
field.

**No bundled profile sets it** (they are all `None`), so out of the box every
batch derives its floor and every single sample gates at 1×. What the right
multiple depends on is the **peak picker**, not the reagent chemistry, which is
why the derivation reads the batch and why a pinned value is a site's setting:

- A picker that stops **at** the noise edge (Orbitrap) wants **1.0**. Rare real
  ions sit at 1–3× the edge there, so raising it would discard them.
- A picker that picks **into** the noise (time-of-flight) admits nearly
  everything it found at 1.0: on one 230-spectrum TOF batch, 1.0 merged 4346
  ions of which 3307 were seen in a single file only, while **5.0** kept 57 % of
  the picked peaks and 74 % of the assigned ones. Raising the multiple there
  hands the passes a tighter candidate list.
- The derivation tells the two apart from the batch itself, on two statistics.
  The picker tail: the share of peaks below 0.75× their sample's 1st-percentile
  edge is at most 1 in 10 000 on every Orbitrap mode (a hard threshold leaves
  nothing under it) and 31 in 10 000 on the TOF (a soft tail — the picker keeps
  picking into the noise); only a share above 5 in 10 000 qualifies a batch for a
  raised floor. Then the transient share: at 1×
  the peaks a clean Orbitrap mode admits are 8–16 % transient (occurrence below
  the persistence threshold), a TOF's 34 %, and the smallest grid multiple
  bringing the TOF's share to ≤ 20 % is 5×. A reagent-in-range Orbitrap mode is
  50 % transient at 1× (the reagent ion's noise skirt plus a scan-edge pile-up)
  yet keeps 1× on the tail condition — a 2× floor there removed 45 pile-up rows
  but also 14 multi-file Assigned ions at 1–2× the edge. The persistence path
  keeps the recurring weak ions a raised floor drops. A live sweep on that TOF
  batch put the precision optimum at 8–12× with recall flat from 5× up, so a
  site wanting the tighter list pins 8 or 12 here.

Pin it for your own instrument from a `--reagent-config` file, no fork needed:

```json
[{"name": "Br-tof", "label": "Br- CIMS (TOF)", "polarity": "-",
  "adducts": ["[M+Br]-", "[M-H]-"], "normaliser": "reagent",
  "reagent_ion_re": "Br\\d-$", "ranges": "C0-40 H0-80 N0-3 O0-18 S0-2 Br0-2",
  "detect_adduct": "[M+Br]-", "height_cutoff_x_edge": 5.0,
  "aliases": ["br-tof"]}]
```

The resolved multiple is recorded per run: `batch_summary.json`
(`height_cutoff_x_edge` + `height_cutoff_x_edge_source`, the `gate` block with the
derivation's transient-share table, plus each file's resolved `height_gate_cps`)
and `run_manifest.json['config']` (the knob: a number, or `"auto"`).

### 3b. `side_channels` — declared per reagent, closed by default

A **side channel** is an adduct the reagent chemistry also makes beside its
analyte channels (`adducts`). `assign.run` scores it on top of the analyte
channels when the server has its mechanism (an offline sample registers it),
on the run's own polarity only. Nothing is opened by polarity.

| profile | `side_channels` | why |
| --- | --- | --- |
| `UR` | `[M+NH4]⁺` | the urea source makes ammonium adducts; the batch's amine gate decides each reading (below) |
| `NO3` | `[M+HNO3+NO3]⁻` | the acid cluster Y·HNO₃·NO₃⁻; a decomposition alias with no server mechanism, opened per file on the file's own evidence and acted on only on a TOF-class run (below) |
| every other built-in | none | — |

- **Uronium `[M+NH4]⁺` rides with the amine gate.** The ammonium adduct of a
  CHO neutral X is the same ion as `[M+H]⁺` of the amine X+NH₃, so the batch
  decides each merged `[M+NH4]⁺` reading by time
  (`cleanup.prefer_amine_over_ammonium`, `merge_gates.amine` in
  `batch_summary.json`; SKILL.md *Reagent-aware chemistry*): it stays an
  ammonium adduct when it tracks its own `[M+H]⁺` / urea parent, else it is
  re-read as the protonated amine (a siloxane, a protected identity or a
  valence-impossible amine keeps it). The re-read is the same ion, so it keeps
  the tier the merge vote gave the ion; the open split is the evidence level's
  (a batch-level re-read takes the level of the pooled pair it replaced). The evidence scale decides
  a committed `[M+NH4]⁺` reading by the same gate alone; its NH4 admissibility
  rule (an ammonium reading of Y needs a uronium adduct ion of Y in the run)
  applies to the ammonium decompositions of committed `[M+H]⁺` readings, not
  to a committed `[M+NH4]⁺` reading ([EVIDENCE_LEVELS.md](EVIDENCE_LEVELS.md) §6).
  On a uronium Orbitrap batch 54 of the 78 merged Assigned ammonium readings
  tracked their own parent at r ≥ 0.7. The gate is a batch stage (it needs the
  batch time series); in every file, and so also in a single-sample
  `peaky assign` run, the reagent-N isobar rule of the tier pass marks an
  ammonium reading's split open (`reagent-N split open`) unless the same
  neutral is also read on `[M+H]⁺` or on the urea adduct, or anchors a series;
  the tier reads the ion and stays with the other rules
  ([ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md), reagent-N isobar).
- **Nitrate `[M+HNO3+NO3]⁻` opens per file, on evidence** (`assignment/acid_clusters.py`;
  `chemistry.ACID_CLUSTER_CHANNELS`). A nitrate source can make its analytes' HNO₃·NO₃⁻
  clusters as well as their NO₃⁻ clusters, but not every source keeps them, so the
  profile only asks for the channel. The ion Y·HNO₃·NO₃⁻ is exactly the ion of the
  organonitrate reading (Y + HNO₃) `[M+NO3]⁻`: no MS1 measurement tells them apart,
  no ¹³C or M+1-excess term is used, and no formula class is refused for its
  nitrogen. `assign.run` routes the channel past the server-mechanism check (it never
  enters `mechanism_ids` or the adducts every pass scores; `PassConfig.acid_cluster_
  channels`) to pass 3, where each file runs a gate on the anchors passes 0-2
  committed on `[M+NO3]⁻` (C ≥ 1, one per neutral; an anchor Y whose Y − HNO₃ is
  also an anchor is left out, so no second-order cluster is opened):
  - **the pair count** — picked peaks above the height gate within W (`series_ppm`,
    or z_accept × the TOF error model's sigma at the partner's S/N) of each anchor's
    *observed* m/z + HNO₃, so an axis offset common to both lines cancels;
  - **the null** — the same count at 14 symmetric decoy offsets, 4 mDa apart,
    starting beyond the picker's own minimum spacing (the 5th-percentile adjacent-
    peak spacing at the partners' median m/z, never inside ±12 mDa); a decoy within
    that spacing of an anchor's d = 0 partner is not counted for that anchor, and the
    decoy rate carries one pseudo-hit, so it is never 0;
  - **the specificity** — the same count at the nitrogen sibling offsets HNO₂,
    NO₂−H, NO₃−H and NO−H. A dense organonitrate population pairs its members at
    those offsets as readily as at HNO₃ (on an ambient nitrate TOF the plain test
    opened 31 of 40 files at HNO₃ and 35 of 40 at HNO₂; on an ambient Orbitrap
    nitrate batch 8 of 8 at every offset), while a cluster's siblings come only
    second-hand, through the analytes' own ±O / ±H₂O ladder.

  The file opens when obs ≥ 4, Poisson p(obs | decoys) ≤ 1e-3, obs ≥ 2 × the decoy
  expectation and spec = HNO₃ excess / max(0.5, the largest sibling excess) ≥ 1.5.
  Measured with these rules at pass-3 time: on a chamber α-pinene + O₃ nitrate TOF
  bench 12 of 18 files open on the four days at +25 to −25 °C (spec 1.51-4.8; the
  closed ones at 1.08-1.45) and 1 of 6 at −50 °C (4 pairs, on N-bearing anchors); on
  an ambient nitrate TOF 0 of 40 (spec at most 1.32); on an ambient Orbitrap nitrate
  batch 0 of 8 (at most 0.86).
  In an open file **on a TOF-class run** one rule prints one reading per ion: an
  anchor's unexplained +HNO₃ partner, scored as Y + HNO₃ under `[M+NO3]⁻` on that very
  peak at ≥ `series_min_score`, is committed as neutral Y, adduct `[M+HNO3+NO3]⁻`,
  method `cluster:HNO3` (pass 3, before any family); after every proposer a committed
  (Y + HNO₃) `[M+NO3]⁻` or (Y + 2 HNO₃) `[M-H]⁻` at the partner position is relabelled
  the same way (the `acid_clusters` stage; ion, scores, ppm and tier inputs
  unchanged; a pass-0 known species keeps its reading). A partner committed to any
  other ion is never displaced. Both forms carry the organonitrate reading in
  `alternatives` and the file's gate numbers in their commentary. On an Orbitrap or
  unknown-class run the gate is computed and recorded (`acted: false`) and no row
  changes. The per-ion identity stays uncertain -- the gate says the channel is
  present in the file, not which ion is a cluster -- so a cluster row is never a
  second channel, route or anchor of Y and reads at most `ion` on the evidence scale
  ([EVIDENCE_LEVELS.md](EVIDENCE_LEVELS.md) §6.1). The labelled `NO3_15N` profile
  declares no acid cluster. **What it does not reach:** a cluster whose anchor the
  file never committed (on the −50 °C bench day the pinonic-acid cluster at m/z
  309.09 has no committed C10H16O3 anchor and no fitted TOF axis).
  The record: each file's stats carry `acid_clusters` (`n_anchors`, `n_anchors_N`,
  `n_chained`, `obs`, `decoy_mean`, `decoy_max`, `rank`, `p`, `excess`, `siblings`,
  `spec`, `p_sibling`, `open`, `acted`, `why`, `window`, `shadow_ppm`, `decoys_mda`,
  `curve`, `hits_on_N_anchors`, `committed`, `relabelled`, `conflicts`, `unscored`,
  `readings`), an acting file lists the channel in its `side_channels`, and
  `batch_summary.json['acid_clusters']` pools them (`requested`, `source`,
  `thresholds`, `files_total` / `files_open` / `files_acted`, `obs`,
  `decoy_expected`, `committed`, `relabelled`, `conflicts`, `curve`, `merged_rows`).
  `--side-channels none` closes it.
- **The opt-in.** `--side-channels ADDUCT ...` on `peaky assign`, `batch` and
  `pool` (`PassConfig.side_channels`; `pipeline.run_batch(side_channels=)`)
  opens exactly the channels named instead of the profile's;
  `--side-channels none` closes them all, the uronium one included. Each must
  be a channel the server can score (`io_mascope.ADDUCT_TO_MECH`) or an acid
  cluster (`chemistry.ACID_CLUSTER_CHANNELS`, whose base channel must be one of the
  run's analyte channels -- refused otherwise, e.g. on a bromide run). A channel of
  the other polarity is skipped and logged; a labelled-ammonium run keeps
  `[M+NH4]⁺` and `[M+Na]⁺` closed even when asked (the ¹⁴N impurity satellite
  and the Na / ¹⁵NH₄ twin, §3 above). A `--reagent-config` profile declares its
  own (`"side_channels": ["[M+CO3]-"]`); `compose` unions them. A forced
  `--adducts` list has no profile, so its side channels stay closed unless
  asked for.
- **Why carbonate, di-bromide and sodium are off by default.** Before 0.10.0
  `[M+CO3]⁻` and `[M+Br2]⁻` opened on every negative run and `[M+Na]⁺` /
  `[M+NH4]⁺` on every positive one whenever the server listed the mechanism.
  On the batches measured they mostly re-read ions the run already held under
  another reading, or had no support of their own. On a labelled-nitrate
  Orbitrap batch 72 of 77 Assigned `[M+CO3]⁻` readings were the ion the closed
  run holds as a radical-anion Candidate (the carbonate cluster of the C(n−1)
  neutral and the radical anion of the Cn neutral are one ion, so the ¹³C line
  cannot split them). In the 45 of the 77 where the readings' neutrals had
  lines to test, the carbonate reading's neutral co-varied better than both
  the radical-anion and the superoxide reading's in 16, never at r ≥ 0.85,
  and less well than one of them in 29. On a bromide/nitrate TOF batch the
  CO₃⁻ ion was present in 2 of 230 spectra, and 20 of the 22 `[M+Br2]⁻`
  readings with a testable M+2 line failed it. On a uronium batch none of 8 `[M+Na]⁺` readings tracked a
  partner. Where the chemistry is real -- a source with a bright CO₃⁻ ion --
  open it: `--side-channels '[M+CO3]-'`.
- **The record.** Each file's stats carry the channels it opened
  (`side_channels`, `[]` = none: two runs of one sample that differ here differ
  for this reason); `batch_summary.json` records `side_channels` (the union the
  files opened), `side_channels_files` (files per channel),
  `side_channels_requested` and `side_channels_source`; the run manifest's
  config carries the knob. The scorecard's decoy arms on the run's own channels
  open what the run recorded ([SCORECARD.md](SCORECARD.md)).
- **The halide machinery reads the declared channels.** The even-shift
  composite test, the reagent halogen, the cluster-library key (step 3, and
  with it the arbitration's `reagent_element` and the bromide-cluster cleanup)
  and pass 3's cluster key (its HX-cluster resolution and organohalogen
  family) are the halide reagents', so they are read from the analyte channels
  before the side channels join: an opted-in `[M+Br2]⁻` (or `[M+Cl]⁻`,
  `[M+I2]⁻`) on a nitrate run scores that adduct and switches none of them on
  ([EVIDENCE_LEVELS.md](EVIDENCE_LEVELS.md) §3.4).
- **Not the evidence scale's lock.** `evidence.SIDE_CHANNELS_LOCKED` is a
  different switch: it keeps formate, acetate, CO₃⁻, … out of the evidence
  scale's decomposition grid whatever the engine scored
  ([EVIDENCE_LEVELS.md](EVIDENCE_LEVELS.md) §6.1).

3. **Pick the cluster-library key** (`reagent_for_adducts`). From the analyte
   adducts: `^NH4` → `"ammonium15N"` (`_AMMONIUM_15N_KEY`); `CH4N2O` → `"urea"`;
   `C3H7NH3` → `"propylamine"`; `[M]+.` → `"EasyIC"`; `[M]-.` → `"LUMO_neg"` (only a profile
   that lists `[M]-.` in its `adducts` reaches it: the nitrate profiles' ion-only line is not an
   analyte channel, so a nitrate run still gets no key); `Br` → `"Br"`; `I` → `"I"`; `Cl` → `"Cl"`. This is the
   **cluster-library key, not** the arbitration `reagent_element` (a molecular
   reagent puts no halogen in the neutral, so `assign.run` sets `reagent_element`
   only for the halogen keys).

4. **Build the cluster library** (`build_library`). For a **halide** (Br/Cl/I):
   - **bare Rₙ⁻**, `n = 1..max_n (4)`, every isotopologue combination
     (`combinations_with_replacement`); **odd n** are closed-shell anions (R⁻,
     R₃⁻), **even n** are radical anions (R₂⁻·, R₄⁻·); each anion adds `M_E`.
   - **Rₙ⁻·(neutral)ₖ**, `k = 1..max_neutral (1)`, over `_CLUSTER_NEUTRALS`
     (`H2O`, `HF`) plus the reagent's **own** shed hydride (`HBr`/`HCl`/`HI` —
     an iodide library carries `[I+HI]⁻`, never a phantom `[I+HBr]⁻`).
   - **reagent-oxide anions** RO⁻/RO₂⁻/RO₃⁻, *both* halogen isotopologues —
     **Br/Cl only**: for iodine the IOₓ⁻ anions are ion-identical to the `[M-H]⁻`
     deprotonation of the iodine oxyacids (IO₃⁻ **is** iodic acid's dominant
     channel — the NPF tracer), so they are left for pass-0 `reactive_iodine`
     (the HNO₃/NO₃⁻ rule, applied to iodine oxides).
   - **iodine only:** the pure-iodine-oxide background clusters `_IODINE_BACKGROUND`
     (`I₂O⁻` ~2M cps, `I₃O⁻`) — bright, time-stable source ions. The time-VARYING
     poly-iodide ions (HOI₂⁻ 55×, I₂NO₂⁻ 2.3× over the 2026-07-21 batch) are
     deliberately NOT here: they are the `[M+I]⁻` reading of the ambient
     reactive-iodine analytes HOI / INO₂ (pass-0 `reactive_iodine` family).

   For a **molecular reagent** (urea): the protonated series **[Rₙ+H]⁺**,
   `n = 1..max_n (6)` (`_build_positive_library`) — a cation (lose an electron),
   repeat unit `CH4N2O`, no isotope branching.

5. **Label matching peaks** (`label_reagents`, `ppm 15`, `only_unexplained=True`;
   `assign.run` calls it at 12 ppm, capped per library by `LIBRARY_PPM_CAP` -- 3 ppm
   for the measured `LUMO_neg` table -- and a peak closer to one of the library's
   `PROTECTED_ANALYTE_IONS` than to the entry is left; the reclaim and the merge
   strip read the same cap and guard, nothing else does: the calibration-core and
   HC0 reagent exclusions read the full library at their own tolerances).
   `bisect` the sorted library masses within `±(mz·ppm·1e-6)`, take the **nearest**
   label, and `L.mark_reagent` records the **known cluster ion formula** as the
   assignment (a reagent cluster has a known formula → it is *assigned*, just a
   different class — never left blank/red in the residual). Returns the count.

6. **The positive cluster adducts carry N/O into every analyte ion** (uronium/
   ammonium mode). The analyte channels of a positive N-reagent are not clean
   protonation: the reagent contributes atoms to the observed ion. `[M+NH4]⁺` adds
   `NH3` over `[M+H]⁺`, and the uronium/urea cluster `[M+(CH4N2O)H]⁺` adds a whole
   `CH4N2O`. Two downstream consequences fall out of that extra N/O and are handled
   in assignment, not here:
   - **CHO-via-N-cluster is isobaric with protonated CHON.** A CHO neutral seen as
     `[M+NH4]⁺` or `[M+(CH4N2O)H]⁺` yields the *same* ion formula as a CHON neutral
     seen as `[M+H]⁺` (e.g. `C12H14O4[M+NH4]⁺` and `C12H17NO4[M+H]⁺` are both
     `C12H18NO4⁺`). Mass and isotopes cannot separate them — the split stays open
     (the row says `reagent-N split open`; the evidence level decides it)
     unless an extra-spectral discriminator fixes the nitrogen count; the tier
     reads the ion (and holds an ion that is nitrogen-rich in every reading on
     mass alone at Candidate). See the reagent-N isobar in
     [`ASSIGNMENT_DETAIL.md`](ASSIGNMENT_DETAIL.md) (tiers).
   - **A pure hydrocarbon "seen via an N-cluster" is re-read as an N-heterocycle.**
     A hydrocarbon has no site to bind `NH4⁺`/uronium and would show `[M+H]⁺`, so an
     `[M+NH4]⁺` / `[M+(CH4N2O)H]⁺` reading of a bare CₓHᵧ is implausible; assignment
     re-reads it as `[M+H]⁺` of the N-heterocycle `M' = M + (cluster − H)` (see
     [`ASSIGNMENT_DETAIL.md`](ASSIGNMENT_DETAIL.md), reagent-N re-read).

---

## 4. Constants reference

`reagents.py` (library) + `profiles.py` (profiles).

| constant | value | role |
| --- | --- | --- |
| `_HALOGEN_ISO` | Br: ⁷⁹/⁸¹ · Cl: ³⁵/³⁷ · I: ¹²⁷ | reagent-halogen isotope masses/labels |
| `_CLUSTER_NEUTRALS` | `H2O`, `HF` + the reagent's own hydride (`HBr`/`HCl`/`HI`, added per reagent in `build_library`) | neutrals that cluster on a halide core (organic acids deliberately removed) |
| `_IODINE_BACKGROUND` | `I2O`, `I3O` | iodine-only pure-oxide source-background clusters (added to the `"I"` library; HOI₂⁻/I₂NO₂⁻ are pass-0 analytes, not background) |
| `_POSITIVE_REAGENTS` | `{urea: CH4N2O}` | molecular positive reagents (protonated series) |
| reagent-N cluster `[M+NH4]⁺` | `{N:1, H:3}` over `[M+H]⁺` | ammonium cluster adduct N/O added to the ion (isobar gate / re-read) |
| reagent-N cluster `[M+(CH4N2O)H]⁺` | `{C:1, H:4, N:2, O:1}` | uronium/urea cluster adduct atoms added to the ion (isobar gate / re-read) |
| `build_library` `max_n` | 4 (halide) / 6 (positive) | largest Rₙ cluster enumerated |
| `build_library` `max_neutral` | 1 | max neutral adducts per halide core |
| `label_reagents` `ppm` | 15.0 | reagent-cluster mass-match window |
| `label_reagents` `only_unexplained` | True | only relabels still-unexplained peaks |
| `ReagentProfile.normaliser` | `reagent` / `tic` | TS/correlation normalisation basis |
| `ReagentProfile.height_cutoff_x_edge` | `None` in every built-in | the profile's own height gate, as a multiple of the sample's noise edge, or `"auto"` (§3a); `None` = the package policy |
| `passes.config.AUTO_HEIGHT_CUTOFF_X_EDGE` | `"auto"` | the package policy: derive the multiple from the batch (`admission.derive_height_cutoff_x_edge`); 1.0 without a batch |
| `passes.config.DEFAULT_HEIGHT_CUTOFF_X_EDGE` | 1.0 | the numeric fallback — the ONE home for the number (`PassConfig.height_cutoff_x_edge_resolved` reads it for an unset or `"auto"` field) |
| `admission.X_EDGE_GRID` / `MAX_TRANSIENT_SHARE` | 1, 1.5, 2, 3, 5, 8, 12, 20 / 0.20 | the derivation's grid and the largest transient share the brightness-admitted peaks may have |
| `admission.PICKER_TAIL_X` / `PICKER_INTO_NOISE_FRACTION` | 0.75 / 0.0005 | the picker-tail statistic (the share of the batch's peaks below this multiple of their sample's 1st-percentile edge) and the share above which a picker counts as picking into the noise — the second condition for a raised floor |
| `BR.ranges` | `C0-40 H0-80 N0-3 O0-18 S0-2 Cl0-2 Br0-2` | bromide element box (documentation: no search reads a profile's `ranges`) |
| `UR.ranges` | `C0-40 H0-90 N0-8 O0-15 S0-2` | uronium element box (documentation) |
| `NO3.ranges` / `NO3_15N.ranges` | `C0-40 H0-60 N0-3 O0-25 S0-2` | nitrate element box (documentation) |
| `NO3_15N.purity` | 0.98 | ~98 % ¹⁵N reagent. Published by `assign.run` via `isotopes.set_label_purity`; read by BOTH the local scorer's `predict_isotopes` call and peaky's own envelope predictor (`isotopes.isotope_pattern`). `isotopes.LABEL_PURITY_15N` is only the fallback default |
| `IODIDE.ranges` | `C0-40 H0-80 N0-3 O0-20 S0-2 Cl0-1` | iodide element box (documentation; **no I** — covalent iodine is monoisotopic, off-grid) |
| `NH4_15N.ranges` | `C0-40 H0-90 N0-6 O0-15 S0-2` | ¹⁵N-ammonium element box (documentation; uronium-like positive box) |
| `NH4_14N.ranges` | `C0-40 H0-90 N0-6 O0-15 S0-2` | unlabelled-ammonium element box (documentation; as `NH4_15N`) |
| `NH4_15N.purity` | 0.98 | ¹⁵N fraction of the ammonium reagent — measured 0.018–0.021 ¹⁴N/¹⁵N on the 2026-09-10 file (= nominal 98 atom %). Same two consumers as `NO3_15N.purity` |
| `_AMMONIUM_15N_KEY` | `ammonium15N` | cluster-library key for `[M+^NH4]+` sources: `[(^NH3)n+H]+` n≤4, hydrates k≤3, + the ¹⁴N monomer twin |
| `relabel_ammonium_dehydration` `ppm` / `own_adduct_max` / ceiling | 4.0 / 0.5 / 1.5× | dehydration-site match window; the alkene reading is re-read only while its OWN `[M+^NH4]+` is < 0.5× its `[M+H]+` (or, when it has no `[M+H]+` at all, ≤ 0.5× the parent's adduct), and never when the product is brighter than 1.5× the parent's strongest form |

---

## 5. Metrics, defined

- **cluster ion m/z** — built from `_HALOGEN_ISO` masses ± `M_E` (anion +e,
  cation −e), summed over the isotopologue combination + any clustered neutral.
- **reagent ppm match** — `(mz − ion_mz)/ion_mz · 1e6`; within ±15 ppm of the
  *nearest* library entry the peak is labeled reagent (the ppm is recorded in the
  note).
- **normaliser** — `reagent` divides traces by a reagent-ion signal; `tic` divides
  by total ion current (used when the reagent ions sit below the acquisition
  window, e.g. ¹⁵N-nitrate / uronium).
  - **UR normalises on TIC** because a positive urea-CIMS spectrum starts at ~m/z 122
    and therefore *excludes* the 61/121 uronium reagent ions — there is no in-window
    reagent signal to divide by.
  - **The uronium reagent is essentially flat over the diurnal cycle** (measured on a
    one ambient urea-CIMS batch, 2026-07-07: m/z 61 monomer ~5% amplitude, m/z 121 dimer ~2%,
    and the dimer even weakly *anti*-correlates with the flat-panel common-mode
    ~15:00 afternoon wave). Consequence: even if the reagent were in-window,
    reagent-normalisation would **not** remove that afternoon common-mode wave — a flat
    divisor can't cancel a varying signal. That wave is therefore **real ambient/
    environmental signal**, not a reagent-flow or detection-sensitivity artifact.

---

## 6. Outputs

| artifact | content |
| --- | --- |
| `ReagentProfile` | the run's mode config: polarity, adducts, ranges, normaliser, reagent_ion_re, detect_adduct, context, purity |
| `build_library` | `[(label, ion_mz, ion_formula)]` — the enumerated reagent-cluster ions; a halide cluster's label carries its core's isotopologue tag (`[Br1+1xH2O]- (81Br)`), which the batch stamp reads to keep the isotopologues of one cluster formula apart |
| `ReagentProfile.side_channels` | the side channels a run of the reagent opens when the server resolves them (§3b); `batch_summary.json` records what the files opened (`side_channels`, `side_channels_files`) and what was asked for (`side_channels_requested`, `side_channels_source`) |
| `ReagentProfile.water_cores` | the reagent-side cores whose water ladder a batch measures on its own time series (`batch/reagent_water.py`, [MERGE.md](MERGE.md) §3 step 4a) — declaring a core claims nothing by itself |
| `label_reagents` | count of ledger peaks set to `role='reagent'` (each with a known `ion_formula`) |
| `reagent_for_adducts` | the cluster-library key (`"Br"`/`"I"`/`"Cl"`/`"urea"`/`None`) |

---

## 7. Properties, invariants & gotchas

- **Organic acids are NOT reagent neutrals.** A `[Br+acid]⁻` ion *is* the
  `[acid+Br]⁻` primary `[M+Br]⁻` analyte channel — the labeler used to steal real
  ambient acids (formic acid's 232k-cps line among them) and bury them as reagent.
  `_CLUSTER_NEUTRALS` is now water + the reagent's own HBr + background HF only.
- **Both Rₙ parities are real** reagent ions: odd = closed-shell anion, even =
  radical anion (e.g. the Br₂⁻· di-bromide, the I₂⁻· di-iodide — the brightest ion
  in an iodide source). All are pure reagent → labeled, not left in the residual.
- **Iodide reagent-acid clusters are the analyte channel, not reagent.** Exactly
  like the Br organic-acid rule: `[HNO3+I]⁻` (189.90), `[H2O2+I]⁻` (160.91),
  `[HCOOH+I]⁻` (172.91) are the `[M+I]⁻` analyte reading of HNO₃/H₂O₂/formic acid
  (server-confirmed), so they are **left for assignment**, not stolen into the
  cluster library. Only `H2O` clusters onto the iodide core (`_CLUSTER_NEUTRALS`).
  What *is* pre-labelled is the bare Iₙ⁻ ladder, IOₓ⁻, and the pure-iodine
  `_IODINE_BACKGROUND` clusters.
- **Reagent-vs-analyte for poly-iodide ions is decided by TIME behavior.** On the
  2026-07-21 batch the bare ladder (I⁻/I₂⁻·/I₃⁻) and I₂O⁻/I₃O⁻ are stable (<±10%)
  → source background; HOI₂⁻ swings 55× (photochemical daytime HOI) and I₂NO₂⁻
  2.3× → ambient analytes, committed by pass 0 as HOI/INO₂ `[M+I]⁻`. Caveat:
  ambient I₂ is detected as `[I2+I]⁻` = **the same I₃⁻ the source makes** — a
  bright, stable I₃⁻ hides any ambient-I₂ contribution; if a campaign targets I₂,
  check I₃⁻/I₂⁻ ratio drift before trusting the reagent label. The same blind
  spot applies to the **IO radical**: `[IO+I]⁻` is composition-identical to the
  locked `I₂O⁻` source cluster — check I₂O⁻/I₂⁻ ratio drift if IO matters. (OIO
  is covered: `[OIO+I]⁻` = I₂O₂⁻ at 285.799 is a `reactive_iodine` known species.)
- **Iodine is monoisotopic → off-grid, and its Br-specific isotope machinery is
  inert.** `_DIAG` (the diagnostic-isotope map) has no `I`, so the complexity prior
  on a covalent I is *never* iso-waived; the Br-doublet clear-both, the
  `relabel_reagent_halocarbons` relabel, and `_prefer_adduct_reading` (needs `HI` in
  `REPEAT_UNITS`) are all `Br`-gated and go inert with `reagent_element='I'`. The
  composite `M+1` test still runs (`has_halogen_adduct` is true for I) and is in fact
  *cleaner* under iodide — a monoisotopic reagent adds nothing to the `M+1` region.
- **A molecular reagent puts no halogen in the neutral.** `reagent_for_adducts`
  returns the *library key*; `reagent_element` (the arbitration complexity element)
  is set only for halogen reagents — never for urea.
- **Charge bookkeeping:** halide clusters *gain* an electron (`+M_E`); the
  protonated positive series *loses* one (`−M_E`).
- **Positive N-reagents make CHO readings isobaric with CHON.** Because `[M+NH4]⁺`
  and `[M+(CH4N2O)H]⁺` fold reagent N/O into the observed ion, a CHO neutral via one
  of these clusters is the *same ion formula* as a protonated CHON neutral — neither
  mass nor isotopes distinguish them. This is a positive-mode-only hazard (the
  halide anions add no N); the tier layer resolves it (isobar gate,
  [`ASSIGNMENT_DETAIL.md`](ASSIGNMENT_DETAIL.md)). It is why `UR.ranges` opens N to
  `N0-8` — the analyte space genuinely spans both readings.
- **A bare hydrocarbon has no N-cluster site.** `NH4⁺`/uronium bind at a polar/basic
  site a pure CₓHᵧ lacks; a hydrocarbon ionises as `[M+H]⁺`. An `[M+NH4]⁺` /
  `[M+(CH4N2O)H]⁺` reading of a hydrocarbon is therefore re-read as the N-heterocycle
  `[M+(cluster−H)+H]⁺` (assignment, not this layer; on a batch, decided once on the
  merged ledger from every file's rows) — *unless* that hydrocarbon also
  has a genuine `[M+H]⁺` row (a real terpene forming `[M+NH4]⁺`), which is left
  alone.
- **`detect_adduct` disambiguates isotopic twins.** `NO3` vs `NO3_15N` differ only
  by their diagnostic adduct (`[M+NO3]⁻` vs `[M+^NO3]⁻`), so auto-detect picks the
  right one; `purity` then flows to both purity consumers (the scorer's
  `predict_isotopes` and `isotopes.isotope_pattern`).
- **A reagent cluster is an assignment, not a blank.** Its formula is known, so it
  is committed with that `ion_formula` (a distinct class), never red in the report.
- **New reagent = a `ReagentProfile`, no fork.** `register` / `from_dict` /
  `load_config` add reagents from JSON/TOML (`--reagent-config`); a top-level list,
  a `{"reagents": [...]}` wrapper, or a `{name: {fields}}` mapping all parse.
- **`height_cutoff_x_edge` is the peak picker's setting, not the reagent's.** No
  bundled profile sets one (the built-ins are reagent chemistry, and the same
  reagent runs on both a TOF and an Orbitrap), so it is left `None` = the package
  policy — derive it from the batch — and a site pins it for its own instrument
  in a `--reagent-config` profile (§3a).
- **Auto-detect needs peaks** and reads only their server matches (the ionization
  mechanisms; never the batch or sample name). With no diagnostic adduct among
  them it stops with an error naming the mechanisms it saw and their polarity,
  rather than guess a profile — pass `--reagent` to name the reagent.

---

## 8. Code map

| function | role |
| --- | --- |
| `profiles.ReagentProfile` | the frozen per-reagent config dataclass |
| `profiles.resolve` | name/alias or `auto` (detect_adduct, else an error) → a profile |
| `profiles.register` / `from_dict` / `load_config` | registry + JSON/TOML reagent loading |
| `profiles.resolve_height_cutoff_x_edge` / `height_cutoff_x_edge_source` / `apply_height_cutoff_x_edge` | the height-gate multiple: resolve (explicit > profile > default), name its source, stamp it on a `PassConfig` |
| `profiles.apply_side_channels` / `side_channels_source` | the side channels: resolve (explicit > the cfg's own tuple > the profile's declaration > none), stamp them on `PassConfig.side_channels`, name their source |
| `profiles._detect_polarity` | the polarity word in the auto-detect error (`+`/`−` from the mechanisms' charge, else a `polarity` column) |
| `reagents.reagent_for_adducts` | analyte adducts → cluster-library key |
| `reagents.build_library` | enumerate the reagent-cluster ions (halide + positive) |
| `reagents._build_positive_library` | the `[Rₙ+H]⁺` protonated-reagent series |
| `reagents.label_reagents` | mass-match + mark ledger peaks `role='reagent'` |
