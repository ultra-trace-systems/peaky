"""The isotope checks of a batch (C11+a, C11+b; docs/EVIDENCE_LEVELS.md §3
`iso_veto`, `lead_lift`, §4.2).

A committed formula makes a claim about its isotope lines: how many carbons the
13C line counts, which heavy lines MUST be there, and how tall the M+2 region
may be. Three checks read those claims off the batch's stamped time series and
refute the formula where the series says otherwise -- a hard input (5b), and the
refuted pair leaves its neutral's chan2 / branch pools in both directions (rule
K's `alien` mechanism). A fourth, rule H, writes a POSITIVE fact instead: the
ion's exact halogen line, which lifts a tentative lead the line answers
(evidence._measure). All four are batch facts: they need the stamped time
series, never run per file, are never an axis, never in `cross`. A fifth, the
merged-ledger isotopologue gate (`satellite_rows`, before the stamp; Orbitrap-
class), removes a merged row whose line is another merged ion's isotopologue at
its expected area ratio, and hands the stripped pair here as a veto (check 'SAT',
`veto_rows`). A sixth, the non-analyte withdrawal (batch/r3.py after_merge, the isotope-line withdrawal: a merged
reading that is another trace's isotope line, tables/r3_withdrawals.csv), is handed
here the same way (check 'WD', `withdrawal_veto_rows`).

The instrument class is batch-generic: Orbitrap-class when the batch's peak-width
model resolves >= ORBITRAP_R200 at m/z 200 (`batch_summary.resolution.r_at_200`),
TOF-class otherwise; a batch with no width model is TOF-class (conservative: no
rule C).

  rule C  (the 13C carbon count; Orbitrap-class only) -- per (neutral, adduct)
        pair the batch stamped, not ion-only: in each spectrum the brightest M0
        stamp and the nearest peak to it + 1.0033548 within C_TOL_PPM; a spectrum
        is used when h0 x C x R13C >= C_KDL x its noise edge (1st-percentile
        height); >= C_NMIN used spectra. The pooled area ratio, corrected for the
        width ((m+1)/m)^1.5 and 17O (nO x R17O), and the pooled height ratio
        (17O only) read a carbon count each (/ R13C), with a delta-method se;
        both are divided by (1 + bias), the LEVEL-FREE median relative misread
        over every testable heteroatom-free pair. The formula is contradicted
        when area AND height both miss the ion's carbons by more than
        max(1.5, 0.25 C, 3 se); a 'too many' reading whose M+1 slot is another
        named pair's line in > C_OCC_MAX of the used spectra is untestable.
        Exempt: ions below the scan start + 1 Da (the batch's lowest m/z), and a
        14N nitrate cluster on a profile that also clusters on the 15N-labelled
        nitrate (its M+1 sits 6.32 mDa above the taller 15N sibling's line).
  REQ     (a required heavy line is absent) -- Orbitrap-class: per pooled pair
        whose ION carries Br / Cl / S / Si, the ion's count-aware fine structure, components closer than one FWHM of the width
        model merged into observable lines, placed relative to the STAMPED line
        (a Br2 ion is committed on its 79Br81Br line); required: every halogen
        group >= REQ_FRAC of the stamped line (81Br per Br, 37Cl per Cl, the
        Br2 1:2:1 and Cl2 patterns), and, on an Orbitrap-class batch without Br
        or Cl, 34S, 29Si and 30Si when the component is >= REQ_SHARE of its
        line. A line is detectable in a spectrum when its expected height >=
        REQ_DET_X x the spectrum's floor (the engine's height gate: noise edge x
        the batch's height_cutoff_x_edge); present when a peak sits within
        max(1 ppm, 4 sigma) of the blend centroid or the pure component.
        Refuted: >= REQ_NMIN detectable spectra and the line present in <=
        REQ_ABSENT_FRAC of them. TOF-class (`_req_tof`): per pooled pair whose
        ION carries Br / Cl (the reagent's included), its own M+2 line in every
        spectrum showing the pair, judged by the tier pass's primitive
        (assignment/satellites.heavy_line_verdict: the whole M+2 cluster
        predicted, testable at k_detect x the batch's detection edge, seen
        within max(15 ppm, 3 sigma) at >= 0.6x, untestable where another line
        holds the position or a split line could carry it); refuted over >=
        REQ_TOF_NMIN testable spectra, at least as many as the blended ones,
        where it is seen in < REQ_TOF_SEEN_MAX of them. Both classes: a pair
        with no stamp takes the tallest peak within the stamp window of its
        pooled m/z. On a TOF-class batch a refuted merged winner is Candidate
        (`tof_m2_gates`, after the stamp).
  HIGH    (a heavy line too high for the formula; variant V4) -- per pooled
        pair: at any heavy offset (81Br, 37Cl, 34S, 30Si, 18O, 13C2) the nearest
        peak within HIGH_TOL_PPM (Orbitrap 1, TOF 10) co-varies with the M0
        (r(log area) >= HIGH_RMIN over >= HIGH_NMIN spectra, present in >=
        HIGH_FRAC of them) at a pooled area AND height ratio >= HIGH_XEXP x the
        ion's count-aware expected M+2 and >= HIGH_FLOOR -- unless the line is
        another committed M0 or a plain '13C' child in > HIGH_SLOT_MAX of its
        spectra (slot guards), sits nearer a non-isotopic +2 alias than the heavy
        spacing (Orbitrap-class), or runs above expected + HIGH_CAP (no isotope
        envelope is that tall).
  rule H  (the halogen lock, C11+b; both classes) -- per pooled pair whose ION
        carries Cl or Br: in each spectrum the brightest M0 stamp and the
        nearest peak to it + the exact 37Cl - 35Cl / 81Br - 79Br spacing
        (LOCK_D) within LOCK_TOL_PPM (1 ppm, of the M0's m/z). A `lock` when the
        line is present in >= LOCK_FRAC of >= LOCK_NMIN M0 spectra, r(log area)
        >= LOCK_RMIN, the pooled area ratio in [LOCK_LO, LOCK_HI] x n x
        LOCK_PER_ATOM for the ion's count n (`count_window`), and the M0 not
        itself a heavy line (`heavy`: a line one Cl or Br spacing below it,
        co-varying, at a count window of either element). The silicon test
        (`si_rich`; the 2026-09-28 decision, "the 29Si line decides", its
        blended reading revised 2026-09-29): from LOCK_SI_MZ (~206.3, where
        the 30Si spacing, 0.206 mDa below 37Cl, enters the 1 ppm window) a Cl
        lock is refused when the ion's M+1 region shows the 29Si line a
        Si-rich ion making the partner from 30Si must carry -- n = ratio /
        0.0335 silicons, 29Si n x 0.0508 at +0.99957 Da, 3.79 mDa below 13C; a
        chlorinated ion carries none. Resolved (the width model's FWHM at the
        +1 m/z < 3.79 mDa): the line itself within 1 ppm, present and
        co-varying like the partner, at >= half its expected area -- where no
        such line is present at all the picker may not have parted it from
        13C, and the +1 region decides as where they blend (`unparted`).
        Blended: the +1 region (every peak from 1 ppm below 29Si to 1 ppm above
        13C), present and co-varying with the M0 like the partner (r(log
        region area, log M0 area) >= LOCK_RMIN), is refused on its POSITION:
        its area-weighted position, the median over the spectra, >= half-way
        from the reading's own +1 position (`m1_line`: 13C, 2H, 15N, 17O, 33S
        and the reading's own 29Si) toward the blend a Si reading implies. A
        reading that itself carries 1-2 Si is also refused on its excess (the
        Si-reading guard): the region reading >= half the implied 29Si area
        above that reading's own +1 line -- its own 29Si pulls the half-way
        mark toward 29Si, so its position can fall short (`_silicon`). Why the
        position and not the height (the excess): whatever the peak picker
        reports for a blend -- a full-area centroid, or one peak at its apex
        carrying part of its area, as the regression batches' picker does on
        their siloxanes -- a Si-rich ion's +1 peak sits toward 29Si while a
        chlorinated ion's sits at its own position; the area does not survive
        that way (an apex carries 72-84 % of the blend, and a carbon-rich Cl
        reading's own 13C line absorbs the rest), and rule C, which the excess
        test leant on, reads no ion too dim for its 13C line. The excess test
        as first built (excess AND position) therefore let dim siloxane
        misreads lock with nothing refuting them, at any m/z from 206.3 (refute
        round 2). 81Br needs no test (30Si sits 1.11 mDa below it). What the
        test cannot refuse: a misread whose +1 region is absent from more than
        40 % of its spectra or does not co-vary with its M0 (the gates that
        keep a real ion's neighbours from refusing its lock); and it refuses a
        real Cl lock where another ion's line near the 29Si position merges into
        a dim ion's +1 region while the ion's own 13C line supplies the
        co-variation (~1.0-1.4 per 1000 real Cl ions placed on real +1 regions,
        against 0.5-0.9 for the excess test). The Si-reading guard can refuse a
        real Si1-2 Cl reading on any excess in its +1 region, a neighbour's line
        at the 13C position included -- it asks no position (measured 0 / 0 / 1
        of the 30 / 12 / 37 real Si1-2 ions of the regression batches from m/z
        206.3, forced blended with a one-Cl partner; the one a TOF C5H7NO2Si
        [M+Br]-: its region reads 4.1x the excess the guard needs while it sits
        2.22 mDa above 29Si, short of its mark at 1.17 -- a Br adduct, whose Cl
        reading would carry both halogens and which rule H therefore never
        tests; on the readings it would test, 0 / 0 / 0). On a TOF the position
        is no silicon signature: its peak list reads an ion's +1 region ~1.3 mDa
        below the ion's own +1 position (the regression TOF's median over its 69
        present regions; ~1.4 below the 13C spacing), past the half-way mark on
        some real ions -- harmless while no TOF Cl lock forms above m/z 206.3
        (the batch's one TOF lock, C2H3ClO2 [M+NO3]- at m/z 156, sits below the
        silicon test's threshold). Never locked
        (`untestable`): an ion carrying Si >= 3, both Cl and Br (a blended M+2),
        a pair with no M0 stamp, one stamped on a heavy isotopologue, one
        stamped in < LOCK_NMIN spectra.
        The halogen must be the sample's (`reagent`, 2026-09-28 decision): the
        batch's reagent supplies up to `reagent_supply` atoms of it per ion (the
        most any adduct of the profile adds), and a line counts only where the
        ion carries more than that -- whatever the adduct label says (the ion
        BrHNO3- is HNO3 [M+Br]- or HBr [M+NO3]-). Each row also carries
        `budget_ok`: the neutral passes the batch context's element budget with
        the locked halogen's cap lifted (the CF2 exemption's construction), the
        gate an element-budget lead is lifted by. At 1 ppm the check is
        Orbitrap-only in practice: a TOF's line scatter is several ppm.

Measured on the three regression batches through this engine against the trunk
with rule K (C18 + K, C19(c)); identified / ion claim signal in % of the batch
series (the runs equal the replay row for row):
  rule C  labelled-nitrate Orbitrap: 19 pairs refuted, 11 merged rows move with
          the pool exclusion (4 of them acid-branch siblings 3b -> 4b),
          identified 45.148 -> 44.713, ion 33.224 -> 32.711; uronium Orbitrap: 2
          refuted, 1 move (5a -> 5b); the TOF: TOF-class, none. 0 of 62 roster /
          well-known species refuted; three Si10-Si12 readings whose +1 line is
          mostly 29Si are not read.
  REQ     labelled nitrate: 152 pooled / 104 merged refuted, 71 merged moves,
          identified -0.774, ion -0.843 (Br / Cl efficiency 1); uronium: 3 / 2
          (Si efficiency 0.58: D7.urea and D5 [M+H]+ untestable, not refuted),
          identified -0.257; the TOF: 94 / 27 at both windows (Br 0.96, Cl 0.70),
          identified 0.000, ion -0.126. The TOF branch re-read as the ion's own
          M+2 line: 993 of 3273 pooled pairs refuted on the bromide /
          nitrate TOF batch (the former branch: 117); with the per-file test
          and the doublet its merged Assigned rows go 355 -> 287 (none of its 34
          true readings lost); a nitrate-only low-resolution TOF moves 0.
  HIGH    labelled nitrate: 11 refuted, 5 merged moves (chloride adducts read as
          aromatic [M+^NO3]-), ion -0.202; uronium: none (no Br fits m/z 131.08);
          the TOF: 64 / 23, 6 merged moves; none identified.
  all three: identified / ion 45.148 / 33.224 -> 44.374 / 32.045 (labelled
          nitrate, 76 merged moves), 73.822 / 12.552 -> 73.565 / 12.549 (uronium,
          3), 11.207 / 4.054 -> 11.207 / 3.907 (the TOF, 25). First measured before
          rule K (C17 + U: 48.266 / 30.879 -> 47.319 / 28.967 on the labelled
          nitrate); the difference is rows rule K already refutes.
  rule H  (against the C11+a trunk, the same batches; the C / REQ / HIGH rows
          recomputed byte-identical) labelled nitrate: 282 tested, 16 locked
          (173 no lock, 92 untestable, 1 heavy), the 16 an independent line
          scan locks; 4 leads lifted (C6H9ClO3, C7H11ClO5, C6H10Cl2O4 [M-H]-,
          HBr [M+^NO3]-: 5b -> 4b), ion 32.045 -> 32.158; uronium: 8 / 1, the
          C7H11ClO2 urea cluster lifted (Cl its only budget violation), ion
          12.549 -> 12.576; the TOF: 2620 / 1, 659 `reagent` (ions the
          bromide reagent could have put the Br into), no lift. Identified 0 on
          all three; a lock at +-4 / 8 / 12 / 16 mDa around either spacing moves
          nothing. The silicon test reads the four Cl locks above m/z 206.3
          (C7H11ClO5, C6H10Cl2O4, C10H19ClO3 [M-H]-; the urea cluster): no 29Si
          line at its own position on any (`unparted`); their +1 region sits
          at the ions' own 13C position, 1.5-1.8 mDa short of the half-way
          mark, and reads -0.04 to +0.03x above their own +1 line -- the locks
          and the lifts stand (the tables are identical under the excess test
          and the position test). On the uronium batch's own siloxanes no Cl
          lock can form (none passes the one-Cl gates at 1 ppm over its
          spectra). As a control of the test alone, their M+2 handed over as
          the partner (within 1 ppm of the 37Cl or the 30Si spacing where
          present in >= 60 % of the spectra, else taken within 3 ppm of the
          30Si spacing where 1 ppm finds it in < 60 % -- Si10 24 %, Si11 0 %
          at the 30Si spacing, 46 % / 1 % at the 37Cl one) and read as each
          CHNOS(+Si <= 2)+Cl formula within 1 ppm, over all, the bright and
          the dim half of the spectra: of 224 such cases the position test
          refuses 115, rule C refutes 48 more, 61 pass -- all 61 with a +1
          region the gates cannot read (the D7 urea cluster's in 26 % of its
          spectra, the D5 urea one's at r 0.59); the excess test refused 2,
          left rule C 150 and let 72 pass. Where the real lock gates pass (the
          Si12 line's bright half, 11 readings) rule C refutes every one.
          Over the full series (and its bright half) rule C refutes every one
          of the 37 Cl1 / Cl2 readings (23 one-Cl) of the D5, Si10 and Si11
          urea clusters within 1 ppm, and Si12's 19 (11); in the dim half it
          is untestable on the D5 urea cluster's 3, 2 of Si10's and all 19 of
          Si12's. The D7 urea cluster's readings are rule-C-untestable, and
          only the lock's 1 ppm gate stops it (its M+2 line is in 0 % of its
          spectra at the 37Cl spacing). On the real
          Si-free ions of the two Orbitrap batches, forced blended with a
          one-Cl partner at the bottom of the window, the position test fires
          on 0 / 1, as the excess test did: the co-variation gate's work (the
          excess test without it fired on 23 / 14 from m/z 206.3, 37 -> 1 --
          the 24th labelled-nitrate fire of the earlier 38 sat at m/z 206.04,
          below the threshold once the AME2020 30Si spacing moved it -- and the
          position test without it on 43 of the 277 with a +1 region); on the
          TOF, blended at every mass, 24 (the excess test 17): the seven more
          are Si-free ions whose +1 region sits 1.4-2.6 mDa below the ion's own
          +1 position (the area-weighted region, the median over the spectra;
          1.7-2.5 mDa below the 13C spacing, 1.2-2.1 mDa above 29Si).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import warnings
from itertools import product

import numpy as np
import pandas as pd

from peaky.assignment.levels import scale as _SC
from peaky.batch import isosingle as _ISG
from peaky.chem import chemistry as C
from peaky.chem import isotopes as ISO

CHECKS = ("C", "REQ", "HIGH", "H")
CHECK_NAME = {"C": "rule C", "REQ": "REQ", "HIGH": "HIGH", "H": "rule H", "SAT": "isotopologue",
              "WD": "withdrawn isotope line"}
#: the vetoes handed in from the merged ledger, never tested here: the isotopologue gate's strips ('SAT',
#: `veto_rows`) and the non-analyte withdrawals ('WD', `withdrawal_veto_rows`)
HANDED_CHECKS = ("SAT", "WD")
#: the checks that refute (a veto); rule H writes a positive fact instead
VETO_CHECKS = ("C", "REQ", "HIGH")
#: Orbitrap-class: the batch's width model resolves at least this at m/z 200
ORBITRAP_R200 = 50_000.0
D13C = ISO.D_13C_EXACT
# --- rule C
R13C = 0.010816
R17O = 0.000381
C_TOL_PPM = 3.0
C_KDL = 5.0
C_NMIN = 8
C_TOL_ABS, C_TOL_REL, C_TOL_SE = 1.5, 0.25, 3.0
C_OCC_MAX = 0.2
C_HETERO = ("F", "S", "Si", "Cl", "P", "I", "Br")
#: rule C reads the +1 line as 13C only where 13C makes at least this share of it
#: (a Si-rich ion's +1 line is mostly 29Si, 3.8 mDa lower: 2026-09-27 decision)
C_MIN_13C_SHARE = 0.5
#: ... and counts a spectrum only where the line's PREDICTED S/N (the M0's own S/N x the
#: natural 13C share) reaches this, beside C_KDL x the spectrum's edge: the edge is one
#: number per spectrum (its 1st-percentile height), a composite file's windows report down
#: to floors 2-14x apart, and a 13C line under its own window's floor reads 0 C. With the
#: per-file 13C audit no longer clearing such readings (PassConfig.audit_min_snr13, the
#: same number), they made the pooled bias below -0.84 on an NH4+ composite and every
#: reading's carbon count x6. The server S/N is per window; a series without it keeps
#: the edge test alone.
C_MIN_SNR13 = 10.0
#: the other light-element contributions to an ion's +1 line, per atom relative to its all-light line
_M1_OTHER = {"H": 0.000115 / 0.999885, "N": 0.00364 / 0.99636, "O": 0.00038 / 0.99757,
             "S": 0.0075 / 0.9499, "Si": 0.04685 / 0.92223}
# --- REQ
REQ_FRAC = 0.25          # a halogen group is required when >= 0.25x the stamped line
REQ_SHARE = 0.5          # an S / Si component must be >= 50 % of its observable line
REQ_DET_X = 3.0          # detectable: expected height >= 3x the spectrum's floor
REQ_NMIN = 3
REQ_ABSENT_FRAC = 0.2
REQ_MERGE_FWHM = 1.0
# --- REQ on a TOF-class batch (`_req_tof`): the ION's own M+2 line in every
# spectrum showing the pair, judged by satellites.heavy_line_verdict (the tier
# pass's per-file test); refuted over >= REQ_TOF_NMIN testable spectra, at least
# as many as the blended ones, where it is seen in < REQ_TOF_SEEN_MAX of them
REQ_TOF_NMIN = 10
REQ_TOF_SEEN_MAX = 0.3
# --- the TOF merged-row gates (`tof_m2_gates`, after the stamp)
#: the doublet: a merged row's line at TOF_DBL_LO..TOF_DBL_HI x the line one
#: 79Br -> 81Br spacing below it, in >= TOF_DBL_SHARE of the spectra showing it,
#: is that line's 81Br partner, not an M0 -- unless its own reading carries Br /
#: Cl whose M+2 the batch sees (REQ's seen share >= TOF_DBL_OWN_SEEN)
TOF_DBL_LO, TOF_DBL_HI = 0.58, 1.56
TOF_DBL_SHARE = 0.5
TOF_DBL_OWN_SEEN = 0.5
#: an element's heavy lines, as tall as this batch shows them: the median seen/theory
#: height over the pairs whose line is present in >= REQ_EFF_SEEN of >= REQ_NMIN
#: detectable spectra, from >= REQ_EFF_PAIRS pairs, read within [REQ_EFF_FLOOR, 1]
#: (never above theory; 2026-09-27 decision: the uronium batch's Si lines run
#: 0.4-0.5x theory on real siloxanes, their peaks 1.3-1.5x wider)
REQ_EFF_SEEN = 0.5
REQ_EFF_PAIRS = 3
REQ_EFF_FLOOR = 0.25
_MIN_REL = 1e-5
_ISO = {
    "C": [(0.0, 0.98930), (D13C, 0.01070, "13C")],
    "H": [(0.0, 0.999885), (1.0062767, 0.000115, "2H")],
    "N": [(0.0, 0.996360), (0.9970349, 0.003640, "15N")],
    "O": [(0.0, 0.997570), (1.0042169, 0.000380, "17O"), (2.0042464, 0.002050, "18O")],
    "S": [(0.0, 0.949900), (0.9993878, 0.007500, "33S"), (1.9957959, 0.042500, "34S")],
    "Cl": [(0.0, 0.757600), (1.9970499, 0.242400, "37Cl")],
    "Br": [(0.0, 0.506900), (1.9979521, 0.493100, "81Br")],
    "Si": [(0.0, 0.922230), (0.9995683, 0.046850, "29Si"), (1.9968442, 0.030920, "30Si")],
}
_MAXK = {"Br": 6, "Cl": 6, "C": 3, "Si": 3, "S": 2, "O": 2, "H": 1, "N": 1}
# --- HIGH
HIGH_TOL_PPM = {"orbitrap": 1.0, "tof": 10.0}
HIGH_PARENT_PPM = {"orbitrap": 2.0, "tof": 12.0}
HIGH_NMIN = 8
HIGH_FRAC, HIGH_RMIN, HIGH_XEXP, HIGH_FLOOR = 0.6, 0.8, 3.0, 0.2
HIGH_SLOT_MAX = 0.2
HIGH_CAP = 3.0
_A13, _A15, _A18 = 0.0107 / 0.9893, 0.00364 / 0.99636, 0.00205 / 0.99757
_A34, _A37, _A81, _A30 = 0.0425 / 0.9499, 0.2424 / 0.7576, 0.4931 / 0.5069, 0.03092 / 0.92223
HIGH_OFFSETS = {"81Br": 1.9979535, "37Cl": 1.9970499, "34S": 1.9957959, "30Si": 1.9968442, "18O": 2.0042463,
                "13C2": 2.0067097}
#: the element each heavy offset needs in the ion (18O / 13C2: any formula makes them)
_OFFSET_ELEMENT = {"81Br": "Br", "37Cl": "Cl", "34S": "S", "30Si": "Si"}
#: the non-isotopic +2 aliases an Orbitrap can tell from a heavy spacing
HIGH_ALIASES = {"F<->OH": 1.995660, "C3<->F2": 1.996810, "N2<->CH2O": 2.004410}
#: per-atom height of each element's heavy line (for the atoms a line implies)
_OFFSET_PER_ATOM = {"81Br": _A81, "37Cl": _A37, "34S": _A34, "30Si": _A30}
#: the element-fit search: an ion carrying the implied atoms must fit its M0 mass
#: with a CHNOS rest (H <= 2C + N + 4) within this window (2026-09-27 decision)
HIGH_FIT_PPM = {"orbitrap": 5.0, "tof": 20.0}
# --- rule H (C11+b): the exact-spacing halogen lock -- a POSITIVE fact, never a veto
LOCK_D = {"Cl": 1.9970499, "Br": 1.9979521}       # 37Cl - 35Cl, 81Br - 79Br (the _ISO spacings)
LOCK_PER_ATOM = {"Cl": 0.3198, "Br": 0.9728}      # the heavy line per atom of the light one
LOCK_OFFSET = {"Cl": "37Cl", "Br": "81Br"}
LOCK_TOL_PPM = 1.0                                # both classes: on a TOF it seldom finds a line
LOCK_NMIN, LOCK_FRAC, LOCK_RMIN = 20, 0.6, 0.8
LOCK_LO, LOCK_HI = 0.65, 1.45                     # the count window: [LO, HI] x n x per atom
#: the heavy check: the counts a lighter line's window is tried at, per element
LOCK_HEAVY_N = {"Cl": (1, 2, 3, 4), "Br": (1, 2)}
LOCK_SI_MAX = 2                                   # an ion with Si >= 3 is never locked
#: a line stamped this far above the ion's all-light m/z is a heavy isotopologue
LOCK_STAMP_MAX_DA = 0.5
# the silicon test (2026-09-28 decision: "the 29Si line decides"; its blended
# reading the +1 peak's position since 2026-09-29). A 30Si line sits 0.206 mDa
# below the 37Cl one, inside the 1 ppm window from LOCK_SI_MZ on; there a Cl lock
# is refused where the M+1 region carries the 29Si line a Si-rich ion making the
# partner's area from 30Si must carry. 81Br needs none: 30Si sits 1.11 mDa below
# it, outside 1 ppm below m/z ~1100. D29SI is the isotope table's 29Si - 28Si
# spacing, 0.9995683 (0.2 uDa above AME2020's 0.9995681, 28.976494665 -
# 27.976926535: 0.0006 ppm at m/z 350). D30SI is the AME2020 30Si - 28Si spacing
# (29.973770136 - 27.976926535); the _ISO / HIGH_OFFSETS entry (1.9968442) is 0.6
# uDa high and stays: re-rounding it there would move HIGH's offset_mda on 45 / 11
# / 73 rows of the three regression batches, two offset labels -- the labelled
# nitrate's C5H8Cl2O2 [M-H]- 30Si -> 37Cl (a rule H lock whose HIGH row names its
# Cl2 M+2 a 30Si line seen in 8 % of its spectra: a `consistent` row is labelled
# by its largest ratio over the expected line, not by `_label`'s nearest spacing)
# and the TOF's C11H10N2O14 [M+NO3]- 37Cl -> 30Si --, n_used / ratio / r /
# presence on 10 rows, other_m0 on 3 TOF HIGH rows and the note on 9 rows; no
# verdict. Left for its own card (2026-09-29).
D29SI, D30SI = _ISO["Si"][1][0], 1.9968436
LOCK_SI_PER_ATOM = {"29Si": _ISO["Si"][1][1] / _ISO["Si"][0][1], "30Si": _ISO["Si"][2][1] / _ISO["Si"][0][1]}
LOCK_SI_MZ = (LOCK_D["Cl"] - D30SI) / (LOCK_TOL_PPM * 1e-6)
#: the share of what the Si reading implies that refuses a Cl lock: the 29Si line's area (resolved); where
#: 29Si and 13C blend, the +1 region's shift toward the Si blend -- or, on a reading carrying 1-2 Si, its excess
LOCK_SI_FRAC = 0.5

TABLE_COLUMNS = (
    "neutral_formula", "adduct", "check", "instrument", "ion", "mz", "stamped", "n_spectra", "n_used",
    "verdict", "veto",
    # rule C
    "n_carbon", "c_area", "c_height", "se_area", "se_height", "bias_area", "bias_height", "occupied",
    # REQ
    "line", "expected", "line_eff", "n_present", "det_frac", "window_ppm", "n_present_wide", "det_frac_wide",
    # HIGH (and rule H: offset .. other_m0)
    "offset", "ratio_area", "ratio_height", "r", "presence", "offset_mda", "other_m0", "other_13c",
    # rule H
    "lock", "element", "n_halogen", "ratio_lo", "ratio_hi", "heavy_cl", "heavy_br", "budget_ok", "budget_why",
    "si_n", "si29_expected", "si29_seen", "si29_mode",
    "note",
)
VERDICTS = {
    "C": ("agree", "ambiguous", "contradict", "untestable", "scan_edge", "exempt_14N"),
    "REQ": ("present", "absent", "untestable"),
    "HIGH": ("consistent", "guarded", "too_high"),
    "H": ("lock", "no_lock", "si_rich", "heavy", "reagent", "untestable"),
}


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=list(TABLE_COLUMNS))


# --------------------------------------------------------------------------- the batch
def _resolution(resolution):
    from peaky.chem.resolution import Resolution
    if resolution is None:
        return None
    if isinstance(resolution, Resolution):
        return resolution
    if isinstance(resolution, dict):
        return Resolution.from_dict(resolution) if resolution.get("coef") is not None else None
    return Resolution.coerce(resolution)


def instrument_class(resolution) -> str:
    """'orbitrap' when the batch's width model resolves >= ORBITRAP_R200 at m/z
    200, else 'tof' -- and 'tof' when there is no width model at all."""
    rp = _resolution(resolution)
    if rp is None:
        return "tof"
    r = rp.r_at(200.0)
    return "orbitrap" if np.isfinite(r) and r >= ORBITRAP_R200 else "tof"


def batch_class(resolution, klass=None) -> str:
    """The class the batch checks act on: the batch's RESOLVED class `klass`
    (PassConfig.instrument_class, assign_batch's `_axis_class`: a TOF roster wins
    over a width model that reads Orbitrap-class) when it names one, else the
    width model's (`instrument_class`). One class source for REQ, rule C, HIGH,
    rule H, the element-signature removal, the TOF gates and the isotopologue
    gate: a TOF declared at --resolving-power 60000 is TOF-class in all of them."""
    if klass in ("orbitrap", "tof"):
        return klass
    return instrument_class(resolution)


def exact_window_ppm(sigma) -> float:
    """The exact-offset search window (ppm) of REQ's Orbitrap branch and the
    isotopologue gate: satellites.element_window_ppm of the batch's mass sigma,
    max(1 ppm, 4 sigma) -- one rule with the per-file element-evidence test."""
    from peaky.assignment import satellites as SAT
    return SAT.element_window_ppm(sigma)


def _scale(mass_scale) -> tuple[float, float]:
    """(sigma_ppm, stamp_ppm) of the batch's traces.MassScale (or its as_dict)."""
    if mass_scale is None:
        return float("nan"), 6.0
    get = mass_scale.get if isinstance(mass_scale, dict) else (lambda k, d=None: getattr(mass_scale, k, d))
    sigma = get("sigma_ppm")
    stamp = get("stamp_ppm")
    sigma = float(sigma) if sigma is not None and np.isfinite(float(sigma)) else float("nan")
    stamp = float(stamp) if stamp is not None and np.isfinite(float(stamp)) else float(get("tol_ppm", 6.0) or 6.0)
    return sigma, stamp


def _lean_codes(sid: pd.Series, keep: np.ndarray, sids=None) -> tuple[np.ndarray, np.ndarray]:
    """(sorted sample ids, int64 code per kept row) without one string per row: the column's
    codes (`cat.codes`, else `pd.factorize`) and its distinct values only, as strings. `sids`
    given: the codes are positions in it (a kept row's id missing from it raises)."""
    if isinstance(sid.dtype, pd.CategoricalDtype):
        fc = np.asarray(sid.cat.codes.to_numpy(), dtype=np.int64)
        fu = np.asarray(sid.cat.categories, dtype=object)
    else:
        fc, fu = pd.factorize(sid, sort=False)
        fc = np.asarray(fc, dtype=np.int64)
        fu = np.asarray(fu, dtype=object)
    fc = fc[keep]
    if len(fc) and int(fc.min()) < 0:
        raise ValueError("a kept series row has no sample_item_id")
    names = np.array([str(u) for u in fu], dtype=object)
    if sids is None:
        present = np.zeros(len(fu), bool)
        present[np.unique(fc)] = True
        out = np.array(sorted(names[present]))
    else:
        out = np.asarray(sids)
    pos = {s_: i for i, s_ in enumerate(out)}
    of = np.array([pos.get(u, -1) for u in names], dtype=np.int64)
    code = of[fc] if len(fc) else np.zeros(0, np.int64)
    if len(code) and int(code.min()) < 0:
        raise ValueError("a gate-frame row's sample id is not among the series' spectra")
    return out, code


class _Series:
    """The stamped batch time series, one array per column, sorted by (spectrum,
    m/z), with each spectrum's noise edge (its 1st-percentile height).

    Built from the columns it reads, never from a copy of the whole series: the
    numeric columns as arrays, the text columns as codes into their distinct
    strings (`colcodes`), the (spectrum, m/z) order by one stable lexsort (the
    order a mergesort on [code, mz] gives), and the M0 groups as small frames of
    the columns the rules read from them. A large batch's series is millions of
    rows; nothing here holds or sorts a copy of it."""

    #: the columns an M0 group carries (every g[...] the rules read)
    M0_COLS = ("code", "mz", "height", "area", "signal_to_noise", "ion_formula")

    def __init__(self, ts: pd.DataFrame, *, lean: bool = False, sids=None):
        """`lean` (the pool isotopologue gate's frame, `gate_frame`): the sample ids are read as
        codes (`cat.codes` / `pd.factorize`, int64), never as one string per row, and the
        per-spectrum noise edge is not measured (a frame holds only the rows around the gate's
        reads; the gate reads no edge). `sids`: the spectra of the series the frame was cut from
        (`gate_frame`'s second value), so every code and every array position is the full
        series' (a spectrum with no row in the frame keeps its code)."""
        from peaky.batch import colcodes as CC
        if ts.attrs:
            # no attrs: pandas deep-copies them into every column read below (a batch series' run
            # record is megabytes; read by nothing). A shallow copy: no column is copied
            ts = ts.copy(deep=False)
            ts.attrs = {}
        cols = ts.columns
        mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        a = (pd.to_numeric(ts["area"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
             if "area" in cols else h)
        keep = np.flatnonzero(np.isfinite(mz) & (h > 0) & (a > 0))
        if lean:
            self.sids, code = _lean_codes(ts["sample_item_id"], keep, sids)
        else:
            sid = ts["sample_item_id"].iloc[keep].astype(str)
            self.sids = np.array(sorted(sid.unique()))
            pos = {s_: i for i, s_ in enumerate(self.sids)}
            if sid.isna().any():
                sid.map(pos).astype(int)      # a missing sample id raises here, as the frame build did
            fc, fu = pd.factorize(sid)
            code = np.array([pos[u] for u in fu], dtype=np.int64)[fc] if len(fu) else np.zeros(0, np.int64)
            del sid, fc, fu
        mz, h, a = mz[keep], h[keep], a[keep]
        o = np.lexsort((mz, code))        # stable: ties keep the series' order
        rows = keep[o]
        del keep
        self.code = code[o]
        self.mz = mz[o]
        self.h = h[o]
        self.a = self.h if "area" not in cols else a[o]
        del code, mz, h, a
        nr = len(rows)
        # a column the frame does not carry reads as one constant per row: a read-only broadcast view, never
        # an array per row (the gate's frame carries none of them: 8 bytes a row each)
        self.snr = (pd.to_numeric(ts["signal_to_noise"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)[rows]
                    if "signal_to_noise" in cols else np.broadcast_to(np.float64(np.nan), (nr,)))
        txt = {}
        for c in ("role", "neutral_formula", "adduct", "iso_label", "ion_formula"):
            if c in cols:
                k, v = CC.text_codes(ts[c])
                txt[c] = (k[rows], v)
            else:
                txt[c] = (np.broadcast_to(np.int64(0), (nr,)), np.array([""], dtype=object))

        def _text(c):
            k, v = txt[c]
            return v[k] if c in cols else np.broadcast_to(v[:1], (nr,))
        self.role = _text("role")
        #: a stamped artifact (a side lobe or ringing a per-file stage marked): no line
        self.artifact = self.role == "artifact"
        self.nf = _text("neutral_formula")
        self.ad = _text("adduct")
        self.label = _text("iso_label")
        self.key = self.code * 1e4 + self.mz
        self.n = len(self.sids)
        # each spectrum's 1st-percentile height (the rows of a code are contiguous); not measured on
        # a lean frame (NaN: the frame holds only the rows around the gate's reads)
        edge = np.full(self.n, np.nan)
        if len(self.code) and not lean:
            starts = np.flatnonzero(np.r_[True, self.code[1:] != self.code[:-1]])
            ends = np.r_[starts[1:], len(self.code)]
            for s0, e0 in zip(starts, ends):
                edge[self.code[s0]] = float(np.percentile(self.h[s0:e0], 1.0))
        self.edge = edge
        self.scan_start = float(self.mz.min()) if len(self.mz) else float("nan")
        # the brightest M0 stamp of each (neutral, adduct) per spectrum: sorted and de-duplicated on
        # codes whose order is the strings' order (equal strings, equal codes), the text read once per
        # kept row
        nfk, nfv = txt["neutral_formula"]
        adk, adv = txt["adduct"]
        ifk, ifv = txt["ion_formula"]
        nfr = np.argsort(np.argsort(nfv.astype(object), kind="stable"), kind="stable")
        adr = np.argsort(np.argsort(adv.astype(object), kind="stable"), kind="stable")
        is_m0 = (self.role == "M0") & (self.nf != "") & (self.ad != "")
        j = np.flatnonzero(is_m0)
        m0 = pd.DataFrame({"code": self.code[j], "mz": self.mz[j], "height": self.h[j], "area": self.a[j],
                           "signal_to_noise": self.snr[j], "_ion": ifk[j],
                           "_nf": nfr[nfk[j]], "_ad": adr[adk[j]]},
                          index=pd.RangeIndex(len(self.code))[is_m0])
        del j
        m0 = m0.sort_values("height", ascending=False, kind="mergesort").drop_duplicates(["_nf", "_ad", "code"])
        m0 = m0.sort_values(["_nf", "_ad", "code"], kind="mergesort")
        m0["ion_formula"] = pd.Series(ifv[m0["_ion"].to_numpy()], index=m0.index, dtype=object).astype(str)
        nf_of = np.empty(len(nfv), dtype=object)
        nf_of[nfr] = nfv
        ad_of = np.empty(len(adv), dtype=object)
        ad_of[adr] = adv
        self.m0 = {(nf_of[k[0]], ad_of[k[1]]): g[list(self.M0_COLS)]
                   for k, g in m0.groupby(["_nf", "_ad"], sort=False)}
        del m0
        # pair ids of every stamped row (the slot guards), in first-appearance order
        if "neutral_formula" in cols or "adduct" in cols:
            pk = nfk * np.int64(len(adv)) + adk
            self.pair_code, first = pd.factorize(pk)
            self.pair_code = self.pair_code.astype(np.int64, copy=False)
            uk = np.asarray(first, dtype=np.int64)
        else:                                 # one pair ("", "") on every row (factorize's codes), read-only
            self.pair_code = np.broadcast_to(np.int64(0), (nr,))
            uk = np.zeros(1 if nr else 0, dtype=np.int64)
        self.pair_index = pd.factorize(pd.Series(list(zip(nfv[uk // len(adv)], adv[uk % len(adv)]))))[1]

    def window(self, codes, targets, ppm):
        """(lo, hi) index ranges of the peaks within +-ppm of each (spectrum, target)."""
        codes = np.asarray(codes)
        targets = np.asarray(targets, float)
        tol = targets * ppm * 1e-6
        lo = np.searchsorted(self.key, codes * 1e4 + targets - tol, "left")
        hi = np.searchsorted(self.key, codes * 1e4 + targets + tol, "right")
        return lo, hi

    def tallest(self, codes, targets, ppm, keep=None):
        """Index of the tallest peak within +-ppm of each (spectrum, target), -1 where none;
        with `keep` (a mask over the series) only among the peaks it keeps."""
        lo, hi = self.window(codes, targets, ppm)
        out = np.full(len(lo), -1, dtype=np.int64)
        for i in np.nonzero(hi > lo)[0]:
            hh = self.h[lo[i]:hi[i]]
            if keep is not None:
                hh = np.where(keep[lo[i]:hi[i]], hh, -np.inf)
                if not np.isfinite(hh).any():
                    continue
            out[i] = lo[i] + int(np.argmax(hh))
        return out

    def nearest(self, codes, targets, ppm_of=None, ppm=None, reach=(-1, 0)):
        """Index of the peak nearest each (spectrum, target) in the same spectrum
        (-1 where the spectrum is empty or, with `ppm`, nothing sits within ppm x
        `ppm_of` / 1e6 of the target)."""
        codes = np.asarray(codes)
        targets = np.asarray(targets, float)
        idx = np.searchsorted(self.key, codes * 1e4 + targets)
        best = np.full(len(targets), -1, dtype=np.int64)
        bestd = np.full(len(targets), np.inf)
        for d in reach:
            k = np.clip(idx + d, 0, max(len(self.key) - 1, 0))
            if not len(self.key):
                break
            ok = self.code[k] == codes
            dist = np.abs(self.mz[k] - targets)
            upd = ok & (dist < bestd)
            best[upd], bestd[upd] = k[upd], dist[upd]
        if ppm is not None:
            ref = targets if ppm_of is None else np.asarray(ppm_of, float)
            best[~(bestd / ref * 1e6 <= ppm)] = -1
        return best


def _pooled(frames: dict) -> pd.DataFrame:
    """One row per (neutral, adduct) the pooled per-file ledgers commit: the ion
    formula of its first M0 row and the median m/z (as evidence._measure pools
    them), and whether it is an ion-only pair."""
    from peaky.assignment import evidence as EV
    parts = [f for f in (frames or {}).values() if f is not None and len(f) and "role" in f.columns]
    cols = ["neutral_formula", "adduct", "ion", "mz", "ion_only"]
    if not parts:
        return pd.DataFrame(columns=cols)
    frame = pd.concat(parts, ignore_index=True, sort=False)
    m0 = frame[frame["role"].astype(str) == "M0"].copy()
    if m0.empty:
        return pd.DataFrame(columns=cols)
    m0["__n"] = m0["neutral_formula"].fillna("").astype(str) if "neutral_formula" in m0.columns else ""
    m0["__a"] = m0["adduct"].fillna("").astype(str) if "adduct" in m0.columns else ""
    m0["__io"] = EV.is_ion_only(m0).to_numpy()
    m0["__mz"] = pd.to_numeric(m0["mz"], errors="coerce") if "mz" in m0.columns else np.nan
    m0["__ion"] = m0["ion_formula"].astype(str) if "ion_formula" in m0.columns else ""
    g = m0.groupby(["__n", "__a"], sort=True)
    out = pd.DataFrame({"ion": g["__ion"].first(), "mz": g["__mz"].median(), "ion_only": g["__io"].any()})
    out = out.reset_index().rename(columns={"__n": "neutral_formula", "__a": "adduct"})
    return out[(out["neutral_formula"] != "") & (out["adduct"] != "")].reset_index(drop=True)[cols]


def ion_counts(neutral: str, adduct: str, ion) -> dict:
    """The ion's composition: its ion formula when it carries a charge sign, else
    neutral + adduct (a ledger can hold the NEUTRAL in `ion_formula`) --
    evidence.ion_composition."""
    from peaky.assignment import evidence as EV
    return EV.ion_composition(neutral, adduct, ion)


# --------------------------------------------------------------------------- rule C
def _labelled_sibling(adduct: str, prof) -> bool:
    """A 14N nitrate cluster on a profile that also clusters on the 15N-labelled
    nitrate: its M+1 slot sits 6.32 mDa above the taller 15N sibling's line."""
    from peaky.assignment import evidence as EV
    lab = EV.LABEL_FOLD.get(adduct)
    return bool(lab and lab != adduct and lab in set(getattr(prof, "adducts", None) or ()))


def _rule_c(S: _Series, pooled: pd.DataFrame, prof, responses=None) -> pd.DataFrame:
    """Rule C (module note). With the single-spectrum form on (batch/isosingle.py, PEAKY_ISO_SINGLE) a pair
    read in 1 .. C_NMIN - 1 spectra, untestable here only for the count, is judged in each of them by the
    per-file 13C rule at the line's own noise and the file's response spread (``responses``: {sample id:
    iso_response fit}); every other row is computed exactly as without it."""
    single = _ISG.enabled()
    scope = set(zip(pooled.loc[~pooled["ion_only"].astype(bool), "neutral_formula"],
                    pooled.loc[~pooled["ion_only"].astype(bool), "adduct"]))
    keys = [k for k in S.m0 if k in scope]
    if not keys:
        return _empty()
    rows = []
    for k in keys:
        g = S.m0[k]
        codes = g["code"].to_numpy()
        mz0 = g["mz"].to_numpy(float)
        j = S.nearest(codes, mz0 + D13C, ppm=C_TOL_PPM)
        hit = j >= 0
        jj = np.where(hit, j, 0)
        h1 = np.where(hit, S.h[jj], 0.0)
        a1 = np.where(hit, S.a[jj], 0.0)
        same = (S.nf[jj] == k[0]) & (S.ad[jj] == k[1])
        occ = hit & (((S.role[jj] == "M0") & ~same) | ((S.role[jj] == "iso_child") & ~same & (S.nf[jj] != "")))
        ion = g["ion_formula"].mode()
        ion = str(ion.iloc[0]) if len(ion) else ""
        ic = _parse_ion(ion)
        nC = int(ic.get("C", 0))
        if nC < 1:
            continue
        mzm = float(np.median(mz0))
        wf = ((mzm + 1.0) / mzm) ** 1.5
        oth = ic.get("O", 0) * R17O
        h0, a0 = g["height"].to_numpy(float), g["area"].to_numpy(float)
        e = S.edge[codes]
        snr13 = g["signal_to_noise"].to_numpy(float) * nC * R13C
        u = (h0 * nC * R13C >= C_KDL * e) & (~np.isfinite(snr13) | (snr13 >= C_MIN_SNR13))
        n = int(u.sum())
        share, other = c13_share(ic)
        rec = dict(neutral_formula=k[0], adduct=k[1], ion=ion, mz=mzm, n_spectra=int(len(g)), n_used=n,
                   n_carbon=nC, het=sum(C.parse_formula(k[0]).get(x, 0) for x in C_HETERO),
                   c13_share=share, m1_other=other)
        if single and 0 < n < C_NMIN:
            sn0 = g["signal_to_noise"].to_numpy(float)
            rec["_single"] = [_ISG.c13_spectrum(n_c=nC, h0=float(h0[i]), h1=float(h1[i]), a0=float(a0[i]),
                                                a1=float(a1[i]), snr0=float(sn0[i]),
                                                resp=(responses or {}).get(str(S.sids[codes[i]])),
                                                occupied=bool(occ[i]))
                              for i in np.flatnonzero(u)]
        if n > 0:
            for nm, x0, x1, w in (("area", a0[u], a1[u], wf), ("height", h0[u], h1[u], 1.0)):
                s0, s1 = x0.sum(), x1.sum()
                rr = s1 / s0
                res = x1 - rr * x0
                se = np.sqrt(n / max(n - 1, 1) * (res ** 2).sum()) / s0 if n > 1 else np.nan
                rec[f"c_{nm}_raw"] = (rr / w - oth) / R13C
                rec[f"se_{nm}"] = se / w / R13C
            rec["occupied"] = float(occ[u].mean())
        rows.append(rec)
    if not rows:
        # every stamped pair is carbon-free (HBr, HNO3): no 13C line to read
        return _empty()
    d = pd.DataFrame(rows)
    for c in ("c_area_raw", "c_height_raw", "se_area", "se_height", "occupied"):
        if c not in d.columns:
            d[c] = np.nan
    edge = d["mz"] < S.scan_start + 1.0
    # the level-free bias: the median relative misread over every testable
    # heteroatom-free pair (the same veto set as a bias fitted on levelled acids)
    pop = d[(d["het"] == 0) & (d["n_used"] >= C_NMIN) & ~edge]
    bias = {u: (float(((pop[f"c_{u}_raw"] - pop["n_carbon"]) / pop["n_carbon"]).median()) if len(pop) else 0.0)
            for u in ("area", "height")}
    d["bias_area"], d["bias_height"] = bias["area"], bias["height"]
    d["c_area"] = d["c_area_raw"] / (1.0 + bias["area"])
    d["c_height"] = d["c_height_raw"] / (1.0 + bias["height"])
    nc = d["n_carbon"].astype(float)
    tola = np.maximum.reduce([np.full(len(d), C_TOL_ABS), C_TOL_REL * nc, C_TOL_SE * d["se_area"].fillna(0)])
    tolh = np.maximum.reduce([np.full(len(d), C_TOL_ABS), C_TOL_REL * nc, C_TOL_SE * d["se_height"].fillna(0)])
    oa = (d["c_area"] - nc).abs() > tola
    oh = (d["c_height"] - nc).abs() > tolh
    v = np.where(d["n_used"] < C_NMIN, "untestable", np.where(~oa, "agree", np.where(oh, "contradict", "ambiguous")))
    v = pd.Series(v, index=d.index, dtype=object)
    v[(v == "contradict") & (d["c_area"] > nc) & (d["occupied"] > C_OCC_MAX)] = "untestable"
    # a +1 line 13C does not dominate is no carbon count (a Si-rich ion's is mostly 29Si)
    v[d["c13_share"] < C_MIN_13C_SHARE] = "untestable"
    ex14 = d["adduct"].map(lambda a: _labelled_sibling(a, prof))
    d["verdict"] = np.where(edge, "scan_edge", np.where(ex14, "exempt_14N", v))
    d["veto"] = d["verdict"].eq("contradict")
    d["note"] = [_c_note(r) for r in d.itertuples(index=False)]
    if "_single" in d.columns:
        _rule_c_single(d)
        d = d.drop(columns="_single")
    d["check"] = "C"
    d["stamped"] = True
    return d


def _rule_c_single(d: pd.DataFrame) -> None:
    """Rule C's single-spectrum form on the rows that carry it (`_rule_c`), in place: only a row whose verdict is
    'untestable' for the count alone (fewer than C_NMIN spectra; not the 29Si / occupancy reasons, not
    scan_edge / exempt_14N) takes the single-form verdict, note and readings; it vetoes only with the lowering
    sub-option."""
    lower = _ISG.lowering()
    for i in d.index:
        reads = d.at[i, "_single"]
        if not isinstance(reads, list) or d.at[i, "verdict"] != "untestable" or int(d.at[i, "n_used"]) >= C_NMIN:
            continue
        share = d.at[i, "c13_share"]
        if isinstance(share, float) and np.isfinite(share) and share < C_MIN_13C_SHARE:
            continue
        nC = int(d.at[i, "n_carbon"])
        verdict, why = _ISG.c13_verdict(reads)
        ok = [r for r in reads if np.isfinite(r["c"])]
        if ok:
            n = len(ok)
            d.at[i, "c_area"] = float(np.mean([r["c"] for r in ok]))
            d.at[i, "c_height"] = float(np.mean([r["c_height"] for r in ok]))
            d.at[i, "se_area"] = d.at[i, "se_height"] = float(np.mean([r["sigma"] for r in ok]) / np.sqrt(n))
        d.at[i, "verdict"] = verdict
        d.at[i, "veto"] = bool(verdict == "contradict" and lower)
        d.at[i, "note"] = _ISG.c13_note(verdict, reads, nC, int(d.at[i, "n_spectra"]), why, lower)


def _parse_ion(ion: str) -> dict:
    return C.parse_formula(str(ion).rstrip("+-."))


def c13_share(ion: dict) -> tuple[float, str]:
    """(13C's share of the ion's +1 line, the largest other contributor) -- the
    +1 line also holds 29Si, 33S, 15N, 2H and 17O, unresolved from 13C where the
    peak is wider than their spacing; rule C reads a carbon count only where
    13C makes at least C_MIN_13C_SHARE of it."""
    c13 = ion.get("C", 0) * R13C
    other = {el: ion.get(el, 0) * a for el, a in _M1_OTHER.items() if ion.get(el, 0) > 0}
    tot = c13 + sum(other.values())
    if tot <= 0:
        return 0.0, ""
    top = max(other, key=other.get) if other else ""
    return float(c13 / tot), top


def _c_note(r) -> str:
    finite = isinstance(r.c_area, float) and np.isfinite(r.c_area)
    txt = (f"13C reads {r.c_area:.1f} C for {r.n_carbon} (height {r.c_height:.1f}, se {r.se_area:.1f}) "
           f"over {r.n_used} spectra") if finite else ""
    why = {"scan_edge": "below the scan start + 1 Da, not tested",
           "exempt_14N": "its M+1 slot is the 15N sibling's line, not tested"}.get(r.verdict)
    if why:
        return f"{txt}; {why}" if txt else why
    share = getattr(r, "c13_share", 1.0)
    if isinstance(share, float) and np.isfinite(share) and share < C_MIN_13C_SHARE:
        iso = {"Si": "29Si", "S": "33S", "N": "15N", "H": "2H", "O": "17O"}.get(getattr(r, "m1_other", ""), "other lines")
        why = f"the +1 line is mostly {iso} (13C {share:.0%} of it): no carbon count"
        return f"{txt}; {why}" if txt else why
    if not finite or r.n_used < C_NMIN:
        return f"{r.n_used} of {r.n_spectra} spectra bright enough for the 13C line (needs {C_NMIN})"
    if r.verdict == "untestable":
        return txt + f"; the M+1 slot is another pair's line in {r.occupied:.0%} of them"
    return txt


# --------------------------------------------------------------------------- REQ
def _element_dist(el: str, n: int):
    lev = _ISO[el]
    a0 = lev[0][1]
    heavy = lev[1:]
    kmax = min(n, _MAXK.get(el, 2))
    out = []
    for ks in product(*[range(kmax + 1)] * len(heavy)):
        t = sum(ks)
        if t > kmax:
            continue
        coef = math.comb(n, t) * math.factorial(t) / math.prod(math.factorial(k) for k in ks)
        rel = coef * float(np.prod([(h[1] / a0) ** k for h, k in zip(heavy, ks)]))
        if rel < _MIN_REL:
            continue
        out.append((sum(h[0] * k for h, k in zip(heavy, ks)), rel, {h[2]: k for h, k in zip(heavy, ks) if k}))
    return out


def fine_structure(counts: dict) -> pd.DataFrame:
    """The ion's isotopologues relative to its all-light line (count-aware,
    multinomial per element; components < 1e-5 dropped): shift, rel, tags."""
    comps = [(0.0, 1.0, {})]
    for el, n in counts.items():
        if el not in _ISO or n <= 0:
            continue
        new = []
        for s0, r0, t0 in comps:
            for s1, r1, t1 in _element_dist(el, int(n)):
                r = r0 * r1
                if r < _MIN_REL or s0 + s1 > 8.5:
                    continue
                t = dict(t0)
                t.update(t1)
                new.append((s0 + s1, r, t))
        comps = new
    df = pd.DataFrame({"shift": [c[0] for c in comps], "rel": [c[1] for c in comps], "tags": [c[2] for c in comps]})
    return df.sort_values("shift", kind="mergesort").reset_index(drop=True)


def _lines(fs: pd.DataFrame, fwhm: float):
    """Observable lines: consecutive components closer than one FWHM merge."""
    g = np.concatenate([[0], np.cumsum(np.diff(fs["shift"].to_numpy()) >= REQ_MERGE_FWHM * fwhm)]).astype(int)
    fs = fs.assign(line=g)
    w = fs["rel"].to_numpy()
    rel = np.bincount(g, weights=w)
    cen = np.bincount(g, weights=w * fs["shift"].to_numpy()) / rel
    return fs, cen, rel


def required_lines(counts: dict, fwhm: float, stamped_shift: float, tof: bool):
    """(stamped centroid, [dict(element, label, centroid, pure, ratio, share)]) --
    the heavy lines the ion's formula requires, relative to the stamped line."""
    fs, cen, rel = _lines(fine_structure(counts), fwhm)
    sl = int(np.argmin(np.abs(cen - stamped_shift)))
    sc, sr = float(cen[sl]), float(rel[sl])
    req = []
    nbr, ncl = counts.get("Br", 0), counts.get("Cl", 0)
    if nbr + ncl > 0:
        halo = fs[[all(k in ("81Br", "37Cl") for k in t) for t in fs["tags"]]]
        nominal = [int(t.get("81Br", 0) + t.get("37Cl", 0)) for t in halo["tags"]]
        for k, g in halo.groupby(nominal):
            main = g.loc[g["rel"].idxmax()]
            ln = int(main["line"])
            if ln == sl:
                continue
            ratio = float(rel[ln]) / sr
            if ratio < REQ_FRAC:
                continue
            el = "BrCl" if (nbr and ncl) else ("Br" if nbr else "Cl")
            lab = (f"M+{2 * k}" if k else "M0") + (f" ({_tag_text(main['tags'])})" if main["tags"] else " (all-light)")
            req.append(dict(element=el, label=lab, centroid=float(cen[ln]), pure=float(main["shift"]), ratio=ratio,
                            share=float(g["rel"].sum() / rel[ln])))
        return sc, req
    if tof:
        return sc, req        # 34S / 29Si / 30Si are unresolved inside a TOF's M+1 / M+2 clusters
    for el, lab in (("S", "34S"), ("Si", "29Si"), ("Si", "30Si")):
        if counts.get(el, 0) <= 0:
            continue
        m = fs[[t == {lab: 1} for t in fs["tags"]]]
        if m.empty:
            continue
        main = m.iloc[0]
        ln = int(main["line"])
        if ln == sl:
            continue
        share = float(main["rel"] / rel[ln])
        if share >= REQ_SHARE:
            req.append(dict(element=el, label=lab, centroid=float(cen[ln]), pure=float(main["shift"]),
                            ratio=float(rel[ln]) / sr, share=share))
    return sc, req


def _tag_text(tags: dict) -> str:
    return " ".join(f"{k}" if v == 1 else f"{v}x{k}" for k, v in tags.items())


def _req(S: _Series, pooled: pd.DataFrame, klass: str, rp, sigma: float, stamp: float,
         x_edge: float, log=None) -> pd.DataFrame:
    """REQ on an Orbitrap-class batch (a TOF-class batch runs `_req_tof`)."""
    heavy = ("Br", "Cl", "S", "Si")
    win = exact_window_ppm(sigma)
    floor = S.edge * x_edge
    single = _ISG.enabled()          # the single-spectrum form (batch/isosingle.py): rows no spectrum tests
    # pass 1: every pair's required lines, where they would sit and what is there
    cases = []
    for r in pooled.itertuples(index=False):
        counts = ion_counts(r.neutral_formula, r.adduct, r.ion)
        if not any(counts.get(el, 0) > 0 for el in heavy):
            continue
        try:
            mz0 = C.ion_mz(r.neutral_formula, r.adduct)
        except Exception:
            continue
        g = S.m0.get((r.neutral_formula, r.adduct))
        stamped = g is not None and len(g) > 0
        if stamped:
            codes, pm, ph = g["code"].to_numpy(), g["mz"].to_numpy(float), g["height"].to_numpy(float)
            psn = g["signal_to_noise"].to_numpy(float) if single else None
        else:
            if not np.isfinite(r.mz):
                continue
            codes = np.arange(S.n)
            j = S.tallest(codes, np.full(S.n, float(r.mz)), stamp)
            ok = j >= 0
            codes, pm, ph = codes[ok], S.mz[j[ok]], S.h[j[ok]]
            psn = np.asarray(S.snr[j[ok]], dtype=float) if single else None
            if not len(codes):
                continue
        sc, req = required_lines(counts, rp.fwhm(mz0), float(np.median(pm)) - mz0, False)
        if not req:
            continue
        fl = floor[codes]
        lines = []
        for q in req:
            t1 = pm + (q["centroid"] - sc)
            t2 = pm + (q["pure"] - sc)
            # a stamped artifact (a per-file side lobe or ringing: the series
            # carries the role, not which stage set it) is no line: it is not
            # 'present', and a spectrum where only an artifact holds the
            # position is not testable there either (neither seen nor absent).
            # The per-file element-evidence test and the evidence levels read
            # an Orbitrap file's artifact rows the same way; _req_tof reads
            # every peak, as the TOF M+2 element-evidence test does
            hl = _line_height(S, codes, t1, t2, win, keep=~S.artifact)
            held = (hl <= 0) & (_line_height(S, codes, t1, t2, win, keep=S.artifact) > 0)
            lines.append(dict(q, t1=t1, t2=t2, pres=hl > 0, held=held,
                              seen=hl / np.maximum(ph * q["ratio"], 1e-12)))
            if single:
                lines[-1]["psn"] = psn
        cases.append((r, stamped, codes, pm, ph, fl, lines))
    # the batch's own line efficiency per element (how tall the lines it sees come out)
    eff = line_efficiency(cases)
    if log is not None and eff:
        log("[iso_checks] REQ line height vs theory: "
            + ", ".join(f"{el} {v:.2f} ({n} pairs)" for el, (v, n) in sorted(eff.items())))
    # pass 2: the verdicts, with each line's detectability at the height this batch shows
    rows = []
    for r, stamped, codes, pm, ph, fl, lines in cases:
        out = []
        for q in lines:
            e = _eff_of(eff, q["element"])
            det = (ph * q["ratio"] * e >= REQ_DET_X * fl) & ~q["held"]
            nd = int(det.sum())
            pres = q["pres"]
            npd = int((pres & det).sum())
            frac = npd / nd if nd else np.nan
            testable = nd >= REQ_NMIN
            absent = testable and frac <= REQ_ABSENT_FRAC
            npw = frw = np.nan
            x = {k: v for k, v in q.items() if k not in ("t1", "t2", "pres", "held", "seen", "psn")}
            out.append(dict(x, eff=e, n_det=nd, n_present=npd, det_frac=frac, n_present_wide=npw,
                            det_frac_wide=frw, testable=testable, absent=absent))
            if single and "psn" in q:
                # the single-spectrum form: the spectra where the line is predicted far above the noise
                bright = det & (q["psn"] * q["ratio"] * e >= _ISG.LINE_SNR_MIN)
                out[-1].update(single=_ISG.line_verdict(bright, pres), n_bright=int(bright.sum()),
                               n_bright_present=int((bright & pres).sum()))
        ab = [x for x in out if x["absent"]]
        tst = [x for x in out if x["testable"]]
        pick = (min(ab, key=lambda x: (x["det_frac"], -x["n_det"])) if ab else
                min(tst, key=lambda x: (x["det_frac"], -x["n_det"])) if tst else
                max(out, key=lambda x: x["n_det"]))
        verdict = "absent" if ab else ("present" if tst else "untestable")
        note = "; ".join(_req_note(x, win) for x in ab) if ab else _req_note(pick, win)
        veto = bool(ab)
        if single and not ab and not tst:
            s_ab = [x for x in out if x.get("single") == "absent"]
            s_pr = [x for x in out if x.get("single") == "present"]
            if s_ab or s_pr:
                pick = (s_ab or s_pr)[0]
                verdict = "absent" if s_ab else "present"
                veto = bool(s_ab) and _ISG.lowering()
                note = "; ".join(_req_single_note(x, win) for x in (s_ab or s_pr[:1]))
                if s_ab and not veto:
                    note += f"; {_ISG.NOT_APPLIED}"
                pick = dict(pick, n_det=pick["n_bright"], n_present=pick["n_bright_present"],
                            det_frac=pick["n_bright_present"] / pick["n_bright"])
        rows.append(dict(neutral_formula=r.neutral_formula, adduct=r.adduct, ion=str(r.ion), mz=float(np.median(pm)),
                         stamped=stamped, n_spectra=int(len(codes)),
                         n_used=pick["n_det"], line=pick["label"], expected=pick["ratio"], line_eff=pick["eff"],
                         n_present=pick["n_present"], det_frac=pick["det_frac"], window_ppm=win,
                         n_present_wide=pick["n_present_wide"], det_frac_wide=pick["det_frac_wide"],
                         verdict=verdict, veto=veto, note=note))
    if not rows:
        return _empty()
    d = pd.DataFrame(rows)
    d["check"] = "REQ"
    return d


def _batch_edge(S: _Series, edge_cps) -> float:
    """The batch's typical detection edge: `edge_cps` when it is a positive
    number, else the median of the spectra's own (1st-percentile) edges."""
    try:
        e = float(edge_cps)
    except (TypeError, ValueError):
        e = float("nan")
    if np.isfinite(e) and e > 0:
        return e
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmedian(S.edge)) if len(S.edge) else float("nan")


def _m0_reads(S: _Series, r, stamp: float):
    """(stamped, codes, m/z, height) of a pooled pair's M0 line per spectrum: its
    brightest M0 stamp, else the tallest peak within the stamp window of its
    pooled m/z (None when it is nowhere)."""
    g = S.m0.get((r.neutral_formula, r.adduct))
    if g is not None and len(g) > 0:
        return True, g["code"].to_numpy(), g["mz"].to_numpy(float), g["height"].to_numpy(float)
    if not np.isfinite(r.mz):
        return None
    codes = np.arange(S.n)
    j = S.tallest(codes, np.full(S.n, float(r.mz)), stamp)
    ok = j >= 0
    if not ok.any():
        return None
    return False, codes[ok], S.mz[j[ok]], S.h[j[ok]]


def _req_tof(S: _Series, pooled: pd.DataFrame, rp, sigma: float, stamp: float, edge_cps=None,
             log=None) -> pd.DataFrame:
    """REQ on a TOF-class batch: the ION's own M+2 line (Br / Cl, the reagent's
    included) in every spectrum showing the pair, by the tier pass's primitive
    (satellites.heavy_line_verdict) -- the floor k_detect x the batch's
    detection edge (tiers.TOF_ASSIGN_FLOOR_X_EDGE x `edge_cps`), the window
    max(the scorer's TOF match window, 3 x the batch's per-ion scatter `sigma`),
    a sighting at >= 0.6x the prediction, and both blend guards. A pair is
    refuted (absent, a veto) over >= REQ_TOF_NMIN testable spectra, at least as
    many as the blended ones, where the line is seen in < REQ_TOF_SEEN_MAX of
    them; present where it is seen in more; untestable otherwise. A pair
    stamped on a heavy isotopologue (its line > 0.5 Da off the ion's all-light
    m/z) is not tested. `occupied` is the share of its spectra whose M+2
    position another line holds (blended)."""
    from peaky.assignment import satellites as SAT
    from peaky.assignment import tiers as T
    win = SAT.heavy_line_window_ppm(sigma, None)
    edge = _batch_edge(S, edge_cps)
    floor = T.TOF_ASSIGN_FLOOR_X_EDGE * edge if np.isfinite(edge) else float("nan")
    cases, flat = [], []
    for r in pooled.itertuples(index=False):
        counts = ion_counts(r.neutral_formula, r.adduct, r.ion)
        ratio, shift, label = SAT.heavy_line_prediction(counts)
        if ratio <= 0:
            continue
        try:
            mz0 = C.ion_mz(r.neutral_formula, r.adduct)
        except Exception:
            continue
        got = _m0_reads(S, r, stamp)
        if got is None:
            continue
        stamped, codes, pm, ph = got
        heavy = abs(float(np.median(pm)) - mz0) > T.TOF_M2_MONO_DA
        k = len(cases)
        cases.append((r, stamped, codes, pm, ratio, label, heavy))
        if not heavy:
            flat.append(pd.DataFrame({"case": k, "code": codes, "pm": pm, "ph": ph, "ratio": ratio,
                                      "shift": shift}))
    if not cases:
        return _empty()
    status = {}
    if flat:
        F = pd.concat(flat, ignore_index=True).sort_values(["code", "case"], kind="mergesort")
        st = np.empty(len(F), dtype=object)
        fcode = F["code"].to_numpy()
        pm_, ph_ = F["pm"].to_numpy(float), F["ph"].to_numpy(float)
        ra_, sh_ = F["ratio"].to_numpy(float), F["shift"].to_numpy(float)
        fw = float(rp.coef) * np.power(pm_ + sh_, float(rp.exponent)) + float(rp.offset)
        # the series is sorted by (spectrum, m/z): one spectrum's lines are one slice
        bounds = np.searchsorted(S.code, np.arange(S.n + 1), "left")
        cut = np.flatnonzero(np.diff(fcode)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(F)]):
            c = int(fcode[a])
            lo, hi = bounds[c], bounds[c + 1]
            v = SAT.heavy_line_verdict(S.mz[lo:hi], S.h[lo:hi], pm_[a:b], ph_[a:b], ra_[a:b], sh_[a:b], floor,
                                       win_ppm=win, fwhm=fw[a:b])
            st[a:b] = v["status"]
        F["status"] = st
        status = {k: g["status"].value_counts().to_dict() for k, g in F.groupby("case", sort=False)}
    rows = []
    for k, (r, stamped, codes, pm, ratio, label, heavy) in enumerate(cases):
        n = status.get(k, {})
        n_seen, n_abs = int(n.get(SAT.HL_SEEN, 0)), int(n.get(SAT.HL_ABSENT, 0))
        n_blend, n_dim = int(n.get(SAT.HL_BLENDED, 0)), int(n.get(SAT.HL_DIM, 0))
        n_test = n_seen + n_abs
        share = n_seen / n_test if n_test else np.nan
        testable = (not heavy) and n_test >= REQ_TOF_NMIN and n_test >= n_blend
        absent = bool(testable and share < REQ_TOF_SEEN_MAX)
        verdict = "absent" if absent else ("present" if testable else "untestable")
        line = f"M+2 ({label})"
        what = f"the ion's own {line} line ({ratio:.2f}x the stamped line)"
        if heavy:
            note = f"{what} not tested: the pair is stamped on a heavy isotopologue"
        else:
            where = (f"within {win:.3g} ppm at >= {SAT.HEAVY_LINE_FRAC:g}x; {n_blend} blended, "
                     f"{n_dim} under the {floor:.3g}-cps floor")
            if testable:
                note = f"{what} seen in {n_seen} of {n_test} testable spectra ({where})"
            else:
                note = (f"{what} testable in {n_test} spectra (needs {REQ_TOF_NMIN} and at least as many as "
                        f"the blended; {where})")
        rows.append(dict(neutral_formula=r.neutral_formula, adduct=r.adduct, ion=str(r.ion), mz=float(np.median(pm)),
                         stamped=stamped, n_spectra=int(len(codes)), n_used=n_test, line=line, expected=float(ratio),
                         line_eff=np.nan, n_present=n_seen, det_frac=share, window_ppm=win,
                         occupied=(n_blend / len(codes)) if len(codes) else np.nan,
                         verdict=verdict, veto=absent, note=note))
    d = pd.DataFrame(rows)
    d["check"] = "REQ"
    if log is not None:
        log(f"[iso_checks] REQ (TOF, the ion's own M+2 line): window {win:.3g} ppm, floor {floor:.3g} cps "
            f"({T.TOF_ASSIGN_FLOOR_X_EDGE:g}x the batch edge {edge:.3g}); {int((d['verdict'] == 'absent').sum())} "
            f"refuted, {int((d['verdict'] == 'present').sum())} present, "
            f"{int((d['verdict'] == 'untestable').sum())} untestable of {len(d)}")
    return d


def line_efficiency(cases) -> dict:
    """{element: (efficiency, n pairs)}: per element, the median over the pairs
    whose line is present in >= REQ_EFF_SEEN of its >= REQ_NMIN theory-detectable
    spectra of that pair's median seen/theory height, read within
    [REQ_EFF_FLOOR, 1]; an element with fewer than REQ_EFF_PAIRS such pairs is
    absent from the dict (read as 1: the theory height)."""
    per: dict = {}
    for _r, _st, _codes, _pm, ph, fl, lines in cases:
        for q in lines:
            det = ph * q["ratio"] >= REQ_DET_X * fl
            if "held" in q:
                det = det & ~q["held"]
            nd = int(det.sum())
            if nd < REQ_NMIN:
                continue
            seen = q["pres"] & det
            if seen.sum() < REQ_EFF_SEEN * nd:
                continue
            per.setdefault(q["element"], []).append(float(np.median(q["seen"][seen])))
    return {el: (float(np.clip(np.median(v), REQ_EFF_FLOOR, 1.0)), len(v))
            for el, v in per.items() if len(v) >= REQ_EFF_PAIRS}


def _eff_of(eff: dict, element: str) -> float:
    """The efficiency REQ reads for a required line's element (a Br + Cl line: the
    smaller of the two where it has none of its own); 1 without a measurement."""
    if element in eff:
        return eff[element][0]
    if element == "BrCl":
        return min(eff.get("Br", (1.0, 0))[0], eff.get("Cl", (1.0, 0))[0])
    return 1.0


def _line_height(S: _Series, codes, t1, t2, ppm, keep=None) -> np.ndarray:
    """The tallest peak within +-ppm of either position of each (spectrum, line), 0 where
    none; with `keep` only among the peaks it keeps (`_Series.tallest`)."""
    out = np.zeros(len(codes))
    for t in (t1, t2):
        j = S.tallest(codes, t, ppm, keep=keep)
        ok = j >= 0
        out[ok] = np.maximum(out[ok], S.h[j[ok]])
    return out


def _req_single_note(x: dict, win: float) -> str:
    """The REQ note of a single-form line (batch/isosingle.py)."""
    e = x.get("eff", 1.0)
    shown = "" if not (isinstance(e, float) and e < 0.995) else f"; this batch shows the element's lines at {e:.2f}x"
    what = f"the {x['label']} line ({x['ratio']:.2f}x the stamped line{shown})"
    gate = f"predicted at S/N >= {_ISG.LINE_SNR_MIN:g}"
    if x["single"] == "absent":
        return f"{_ISG.MARK}: {what} absent in {x['n_bright']} of {x['n_bright']} spectra {gate} (within {win:.3g} ppm)"
    return f"{_ISG.MARK}: {what} present in {x['n_bright_present']} of {x['n_bright']} spectra {gate}"


def _req_note(x: dict, win: float) -> str:
    e = x.get("eff", 1.0)
    shown = "" if not (isinstance(e, float) and e < 0.995) else f"; this batch shows the element's lines at {e:.2f}x"
    what = f"the {x['label']} line ({x['ratio']:.2f}x the stamped line{shown})"
    if not x["testable"]:
        return f"{what} detectable in {x['n_det']} spectra (needs {REQ_NMIN})"
    where = f"within {win:.3g} ppm"
    seen = x["n_present"]
    if x["absent"]:
        return f"{what} absent in {x['n_det'] - int(seen)} of {x['n_det']} detectable spectra ({where})"
    return f"{what} present in {int(seen)} of {x['n_det']} detectable spectra ({where})"


# --------------------------------------------------------------------------- HIGH
def expected_m2(ion: dict) -> float:
    """The ion's count-aware expected M+2 / M0 (first order per element, plus
    the 13C2 and 13C15N pairs)."""
    nc, nn = ion.get("C", 0), ion.get("N", 0)
    return (ion.get("Br", 0) * _A81 + ion.get("Cl", 0) * _A37 + ion.get("S", 0) * _A34
            + ion.get("Si", 0) * _A30 + ion.get("O", 0) * _A18 + nc * (nc - 1) / 2 * _A13 ** 2
            + nc * nn * _A13 * _A15)


def _high(S: _Series, pooled: pd.DataFrame, klass: str) -> pd.DataFrame:
    tol, par = HIGH_TOL_PPM[klass], HIGH_PARENT_PPM[klass]
    keys = list(zip(pooled["neutral_formula"], pooled["adduct"]))
    P = len(keys)
    if not P or not S.n:
        return _empty()
    PM = np.full((S.n, P), np.nan)
    PA, PH = PM.copy(), PM.copy()
    stamped = np.zeros(P, bool)
    for i, k in enumerate(keys):
        g = S.m0.get(k)
        if g is not None and len(g):
            c = g["code"].to_numpy()
            PM[c, i], PA[c, i], PH[c, i] = g["mz"].to_numpy(float), g["area"].to_numpy(float), g["height"].to_numpy(float)
            stamped[i] = True
    for i in np.flatnonzero(~stamped):
        mz = float(pooled["mz"].iat[i])
        if not np.isfinite(mz):
            continue
        codes = np.arange(S.n)
        j = S.tallest(codes, np.full(S.n, mz), par)
        ok = j >= 0
        PM[codes[ok], i], PA[codes[ok], i], PH[codes[ok], i] = S.mz[j[ok]], S.a[j[ok]], S.h[j[ok]]
    npar = np.isfinite(PM).sum(0)
    ions = [ion_counts(n, a, x) for (n, a), x in zip(keys, pooled["ion"])]
    exp = np.array([expected_m2(x) for x in ions])
    sign = np.array([-1.0 if str(a).rstrip().endswith("-") else 1.0 for _n, a in keys])
    # the pair id of each column in the series' factorized (neutral, adduct) codes (-2: never stamped)
    pid = {k: i for i, k in enumerate(S.pair_index)}
    pcol = np.array([pid.get(k, -2) for k in keys])
    is_m0 = S.role == "M0"
    is_13c = (S.role == "iso_child") & (S.label == "13C")
    have = np.isfinite(PM)
    cc, pp = np.nonzero(have)
    per = {}
    for lab, D in HIGH_OFFSETS.items():
        ci = np.full(PM.shape, -1, dtype=np.int64)
        if len(cc):
            pm = PM[cc, pp]
            ci[cc, pp] = S.nearest(cc, pm + D, ppm_of=pm, ppm=tol, reach=(-2, -1, 0, 1))
        hasc = ci >= 0
        cj = np.where(hasc, ci, 0)
        CM = np.where(hasc, S.mz[cj], np.nan)
        CA = np.where(hasc, S.a[cj], np.nan)
        CH = np.where(hasc, S.h[cj], np.nan)
        both = hasc & have
        n = both.sum(0)
        frac = np.where(npar > 0, n / np.maximum(npar, 1), 0.0)
        ra = np.where(n > 0, np.where(both, CA, 0).sum(0) / np.maximum(np.where(both, PA, 0).sum(0), 1e-12), np.nan)
        rh = np.where(n > 0, np.where(both, CH, 0).sum(0) / np.maximum(np.where(both, PH, 0).sum(0), 1e-12), np.nan)
        X = np.where(both, np.log(np.where(both, PA, 1.0)), np.nan)
        Y = np.where(both, np.log(np.where(both, CA, 1.0)), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # a column with no spectrum holding both
            xm, ym = np.nanmean(X, 0), np.nanmean(Y, 0)
            cov = np.nansum((X - xm) * (Y - ym), 0)
            vx, vy = np.nansum((X - xm) ** 2, 0), np.nansum((Y - ym) ** 2, 0)
            r = np.where((n >= HIGH_NMIN) & (vx > 0) & (vy > 0), cov / np.sqrt(vx * vy), np.nan)
            off = np.nanmedian(np.where(both, (CM - PM - D) * 1e3, np.nan), 0)
        nh = hasc.sum(0)
        oth = np.where(nh > 0, (hasc & is_m0[cj] & (S.pair_code[cj] != pcol[None, :])).sum(0) / np.maximum(nh, 1), 0.0)
        o13 = np.where(nh > 0, (hasc & is_13c[cj]).sum(0) / np.maximum(nh, 1), 0.0)
        v0 = ((npar >= HIGH_NMIN) & (frac >= HIGH_FRAC) & (r >= HIGH_RMIN) & (ra >= HIGH_FLOOR) & (rh >= HIGH_FLOOR)
              & (ra >= HIGH_XEXP * exp) & (rh >= HIGH_XEXP * exp))
        if klass == "orbitrap":
            pos = D + off / 1e3
            da = np.min([np.abs(pos - a) for a in HIGH_ALIASES.values()], axis=0)
            alias = np.where(np.isnan(pos), False, da < np.abs(off) / 1e3)
        else:
            alias = np.zeros(P, bool)
        cap = (ra <= exp + HIGH_CAP) & (rh <= exp + HIGH_CAP)
        # an element the formula lacks must fit the ion's mass in the number the line implies
        fit = np.ones(P, bool)
        el = _OFFSET_ELEMENT.get(lab)
        if el:
            for i in np.flatnonzero(v0):
                if ions[i].get(el, 0):
                    continue
                k = max(1, int(round(min(ra[i], rh[i]) / _OFFSET_PER_ATOM[lab])))
                fit[i] = element_fits(float(np.nanmedian(PM[:, i])), el, k, HIGH_FIT_PPM[klass], sign[i])
        v4 = v0 & (oth <= HIGH_SLOT_MAX) & ~alias & cap & (o13 <= HIGH_SLOT_MAX) & fit
        per[lab] = dict(n=n, frac=frac, ra=ra, rh=rh, r=r, off=off, oth=oth, o13=o13, alias=alias, cap=cap,
                        fit=fit, v0=v0, v4=v4)
    rows = []
    for i in np.flatnonzero(npar >= HIGH_NMIN):
        hit = [lab for lab in HIGH_OFFSETS if per[lab]["v4"][i]]
        cand = [lab for lab in HIGH_OFFSETS if per[lab]["v0"][i]]
        if hit:
            lab, verdict = _label(hit, per, i, tol * 1e-6 * float(np.nanmedian(PM[:, i]))), "too_high"
        elif cand:
            lab, verdict = _label(cand, per, i, tol * 1e-6 * float(np.nanmedian(PM[:, i]))), "guarded"
        else:
            fin = [x for x in HIGH_OFFSETS if np.isfinite(per[x]["ra"][i])]
            lab = max(fin, key=lambda x: per[x]["ra"][i] / max(exp[i], 1e-12)) if fin else "81Br"
            verdict = "consistent"
        st = per[lab]
        rows.append(dict(neutral_formula=keys[i][0], adduct=keys[i][1], ion=str(pooled["ion"].iat[i]),
                         mz=float(np.nanmedian(PM[:, i])), stamped=bool(stamped[i]), n_spectra=int(npar[i]),
                         n_used=int(st["n"][i]), expected=float(exp[i]), offset=lab, ratio_area=float(st["ra"][i]),
                         ratio_height=float(st["rh"][i]), r=float(st["r"][i]), presence=float(st["frac"][i]),
                         offset_mda=float(st["off"][i]), other_m0=float(st["oth"][i]), other_13c=float(st["o13"][i]),
                         verdict=verdict, veto=verdict == "too_high",
                         note=_high_note(st, i, lab, exp[i], int(npar[i]), ions[i], verdict)))
    if not rows:
        return _empty()
    d = pd.DataFrame(rows)
    d["check"] = "HIGH"
    return d


def _label(labs: list, per: dict, i: int, tol_da: float) -> str:
    """The tallest line among `labs`, named by the heavy spacing nearest it: every
    offset near +2 Da can reach the same peak (within the matching window
    `tol_da` of each other), and the spacing it sits nearest names it (the larger
    ratio alone named a 37Cl line 30Si)."""
    top = max(labs, key=lambda x: per[x]["ra"][i])
    pos = {x: HIGH_OFFSETS[x] + per[x]["off"][i] / 1e3 for x in labs}
    same = [x for x in labs if x == top or abs(pos[x] - pos[top]) <= tol_da]
    return min(same, key=lambda x: abs(per[x]["off"][i]))


def _high_note(st: dict, i: int, lab: str, exp: float, npar: int, ion: dict, verdict: str) -> str:
    ra = st["ra"][i]
    if not np.isfinite(ra):
        return f"no line at any heavy offset in {npar} spectra"
    txt = (f"a {ra:.2f}x line at the {lab} offset ({ra / max(exp, 1e-12):.0f}x the formula's M+2 {exp:.3f}), "
           f"r {st['r'][i]:.2f}, in {st['frac'][i]:.0%} of {npar} spectra")
    if verdict == "too_high":
        el = _OFFSET_ELEMENT.get(lab)
        if el and not ion.get(el, 0):
            return txt + f": the ion carries {el} the formula lacks"
        return txt + ": more than the formula can make"
    if verdict == "guarded":
        why = []
        if st["oth"][i] > HIGH_SLOT_MAX:
            why.append(f"another committed M0 in {st['oth'][i]:.0%} of its spectra")
        if st["o13"][i] > HIGH_SLOT_MAX:
            why.append(f"a plain 13C line in {st['o13'][i]:.0%} of its spectra")
        if st["alias"][i]:
            why.append("nearer a non-isotopic +2 alias than the heavy spacing")
        if not st["cap"][i]:
            why.append(f"above expected + {HIGH_CAP:g}: no isotope envelope")
        if not st["fit"][i]:
            why.append(f"no ion carrying the {_OFFSET_ELEMENT.get(lab, '')} this line needs fits its mass")
        return txt + "; not an isotope line of this ion (" + "; ".join(why) + ")"
    return txt


_FIT_MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "S": 31.97207100,
             "Br": 78.9183371, "Cl": 34.96885268, "Si": 27.9769265325}


def element_fits(mz: float, element: str, k: int, ppm: float, sign: float) -> bool:
    """Whether a singly charged ion at `mz` can carry `k` atoms of `element`: some
    CcHhNnOoSs rest (n <= 4, s <= 3, 0 <= h <= 2c + n + 4) makes up the rest of
    its mass within `ppm`. A line at a heavy spacing the ion cannot carry is no
    isotope line of it (an O2 <-> H2S analogue sits 0.06 mDa from 81Br)."""
    if not np.isfinite(mz) or mz <= 0:
        return True
    rest = mz + sign * C.M_E - k * _FIT_MASS[element]
    tol = mz * ppm * 1e-6
    if rest < -tol:
        return False
    if abs(rest) <= tol:
        return True
    m = _FIT_MASS
    c = np.arange(0, int(rest // m["C"]) + 1)
    n = np.arange(0, 5)
    o = np.arange(0, int(rest // m["O"]) + 1)
    sx = np.arange(0, 4)
    cc, nn, oo, ss = np.meshgrid(c, n, o, sx, indexing="ij")
    heavy = cc * m["C"] + nn * m["N"] + oo * m["O"] + ss * m["S"]
    h = np.round((rest - heavy) / m["H"])
    ok = (h >= 0) & (h <= 2 * cc + nn + 4) & (np.abs(heavy + h * m["H"] - rest) <= tol)
    return bool(ok.any())


# --------------------------------------------------------------------------- rule H
def reagent_supply(adducts, element: str) -> int:
    """How many atoms of `element` one reagent ion puts into an ion: the most
    any of the batch's adducts adds (a bromide batch's [M+HBr+Br]- adds 2);
    0 when the batch has no such reagent."""
    from peaky.assignment.tiers import _ion_counts
    return max([0] + [int((_ion_counts("C", a) or {}).get(element, 0)) for a in adducts or ()])


def budget_verdict(neutral: str, element: str, context) -> tuple[bool, str]:
    """(budget_ok, why): the neutral passes the context's element budget with
    `element`'s cap lifted -- the locked halogen is its only violation, if it has
    one (the CF2 exemption's construction, plausibility.demote_off_budget) --
    and the budget's own first violation ("" when none). No context: (True, "")
    -- the budget demote never ran."""
    import dataclasses
    from peaky.chem import contexts as X
    try:
        prof = X.get_context(context) if context else None
    except ValueError:
        prof = None
    if prof is None:
        return True, ""
    ok = bool(X.element_budget(neutral, dataclasses.replace(prof, **{f"max_{element}": 10 ** 6}))[0])
    return ok, str(X.element_budget(neutral, prof)[1] or "")


def count_window(element: str, n: int) -> tuple[float, float]:
    """The pooled area ratio a line at the element's spacing must read for an
    ion carrying `n` atoms of it: [LOCK_LO, LOCK_HI] x n x LOCK_PER_ATOM."""
    return LOCK_LO * n * LOCK_PER_ATOM[element], LOCK_HI * n * LOCK_PER_ATOM[element]


def lock_gates(presence: float, r: float, ratio: float, lo: float, hi: float) -> bool:
    """The line co-varies with the M0 and reads the ion's halogen count: present
    in >= LOCK_FRAC of the M0's spectra, r(log area) >= LOCK_RMIN, the pooled
    area ratio in [lo, hi] (NaN fails every gate)."""
    return bool(presence >= LOCK_FRAC and r >= LOCK_RMIN and lo <= ratio <= hi)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.var(x) <= 0 or np.var(y) <= 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _partner(S: _Series, codes, pm, pa, ph, shift: float, pcol: int) -> dict:
    """The line at `shift` from each stamp (nearest within LOCK_TOL_PPM of the
    M0's m/z): its presence over the stamps, the pooled area and height ratio
    line / M0, r(log area), the median offset from `shift` (mDa) and how often
    the line is another committed pair's M0."""
    j = S.nearest(codes, pm + shift, ppm_of=pm, ppm=LOCK_TOL_PPM, reach=(-2, -1, 0, 1))
    hit = j >= 0
    n = int(hit.sum())
    out = dict(n=n, frac=n / max(len(pm), 1), ra=np.nan, rh=np.nan, r=np.nan, off=np.nan, oth=0.0)
    if n:
        jj = j[hit]
        la, lh = S.a[jj], S.h[jj]
        out.update(ra=float(la.sum() / pa[hit].sum()), rh=float(lh.sum() / ph[hit].sum()),
                   r=_pearson(np.log(pa[hit]), np.log(la)),
                   off=float(np.median(S.mz[jj] - pm[hit] - shift)) * 1e3,
                   oth=float(((S.role[jj] == "M0") & (S.pair_code[jj] != pcol)).mean()))
    return out


def _heavy(S: _Series, codes, pm, pa, ph, pcol: int) -> dict:
    """{element: (holds, lighter-line stats)}: the M0 is itself the heavy line of
    a lighter one -- a line one element spacing below it, present in >= LOCK_FRAC
    of the stamps, r >= LOCK_RMIN, the M0 / lighter area ratio in the count
    window of 1..LOCK_HEAVY_N of that element."""
    out = {}
    for el, D in LOCK_D.items():
        st = _partner(S, codes, pm, pa, ph, -D, pcol)
        ratio = 1.0 / st["ra"] if np.isfinite(st["ra"]) and st["ra"] > 0 else np.nan
        holds = any(lock_gates(st["frac"], st["r"], ratio, *count_window(el, k)) for k in LOCK_HEAVY_N[el])
        out[el] = (bool(holds), dict(st, ratio=ratio))
    return out


def silicon_window(el: str, mz: float) -> bool:
    """Whether a 30Si line can pass for the element's lock partner at an M0 of
    `mz`: only Cl's (30Si sits 0.206 mDa below 37Cl), and only from LOCK_SI_MZ on,
    where that is within LOCK_TOL_PPM of the M0's m/z."""
    return el == "Cl" and bool(mz >= LOCK_SI_MZ)


def m1_line(ion: dict) -> tuple[float, float]:
    """(height, position) of the ion's own +1 line: its +1 isotopes (13C, 2H,
    15N, 17O, 33S, 29Si) per atom relative to its all-light line, summed, and
    their height-weighted spacing above the M0 (D13C where it has none)."""
    parts = [(ion.get(el, 0) * p / lines[0][1], d) for el, lines in _ISO.items() for d, p, *_x in lines[1:]
             if d < 1.5 and ion.get(el, 0) > 0]
    h = sum(x for x, _d in parts)
    return float(h), (float(sum(x * d for x, d in parts) / h) if h > 0 else D13C)


def _silicon(S: _Series, codes, pm, pa, ph, ratio: float, ion: dict, rp, pcol: int) -> dict:
    """The silicon test of a Cl lock partner at `ratio` x the M0 (the 2026-09-28
    decision, "the 29Si line decides"; the blended reading revised 2026-09-29).
    Read as 30Si, the line makes n = ratio / 30Si-per-atom silicons, whose 29Si
    line is n x 29Si-per-atom at D29SI, 3.79 mDa below 13C: a chlorinated ion
    carries no such line, a Si-rich ion making the partner from 30Si must.

    Resolved (the width model's FWHM at the ion's +1 m/z < D13C - D29SI): the
    29Si line itself, looked for as the lock partner is -- within LOCK_TOL_PPM,
    present in >= LOCK_FRAC of the stamps, r(log area) >= LOCK_RMIN -- at >=
    LOCK_SI_FRAC of its expected area. Where no such line is present (in <
    LOCK_FRAC of the stamps) the peak picker may have reported the two lines as
    one after all (two Gaussians at a 13C / 29Si height ratio of ~0.4 part only
    from ~1.15 FWHM, refute B6), and the +1 region decides as where they blend
    (mode `unparted`).

    Blended (no width model: blended) and unparted: the +1 region (D29SI - 1
    ppm .. D13C + 1 ppm, every peak in it) must be present in >= LOCK_FRAC of
    the stamps and co-vary with the M0 (r(log region area, log M0 area) >=
    LOCK_RMIN over the spectra it is present in: a Si-rich ion's 29Si line is
    its own isotope line, as the partner is; an anti-correlated region is not),
    and then its POSITION decides: refused where the region's area-weighted
    position, the median over the spectra, sits >= LOCK_SI_FRAC of the way from
    the reading's own +1 position (`m1_line`) toward the blend its own +1 line
    and the implied 29Si line make. Position, not height: whatever the peak
    picker reports for a blend -- a full-area centroid, or one peak at its apex
    carrying part of its area -- a Si-rich ion's +1 peak sits toward 29Si, a
    chlorinated ion's at its own position; the region's area does not survive
    that way (an apex carries part of it, and a carbon-rich reading's own +1
    line absorbs the rest), so the excess test built first -- excess AND
    position -- locked dim misreads rule C cannot read (refute round 2). The
    exception (the Si-reading guard): a reading that itself carries 1-2 Si
    (Si >= 3 is never locked) has its own 29Si in its +1 line, which pulls the
    half-way mark toward 29Si; it is refused on the position OR the excess --
    the region reading >= LOCK_SI_FRAC of the implied 29Si area above the
    reading's own +1 line (pooled, sum over sum). An OR, not an AND (the
    decision's "a Si reading must ALSO show the excess", read as OR and
    confirmed 2026-09-29): as an AND the guard would ask a Si reading for more
    than a Si-free one and reopen the Si2 corner it closes -- 393 of 852
    synthetic blended scenario-2 / D7-urea cases (every one a Si1 / Si2
    reading) no longer refused, the dim scenario-2 Si1 and Si2 readings rule C
    cannot read (excess 0.87x / 0.72x of the need) and the Si2 corner (its
    position 0.06 mDa short of the mark) among them, and on the siloxane
    control the 73 Si readings the position refuses no longer refused by the
    silicon test (115 -> 42; rule C still refutes 64 of them, so 9 more
    misreads go unrefuted: 61 -> 70). The guard
    asks no position, so it can refuse a real Si1-2 Cl reading on any excess
    in its +1 region, a neighbour's line at the 13C position included. Where
    both criteria hold, the note names the position. Areas, not heights: the
    partner's ratio and the silicons it implies are area ratios, and a blend's
    height is not the sum of its lines' either.

    `holds`: the M+1 region shows the Si reading; `seen` is the 29Si area found
    (resolved) or the region's excess over the reading's own +1 line (blended /
    unparted); `pos` / `exc` which blended criterion is met; `si_ion` the
    reading's own Si count."""
    n_si = ratio / LOCK_SI_PER_ATOM["30Si"]
    e29 = n_si * LOCK_SI_PER_ATOM["29Si"]
    mz = float(np.median(pm))
    mode = "blended"
    if rp is not None and rp.fwhm(mz + D13C) < D13C - D29SI:
        st = _partner(S, codes, pm, pa, ph, D29SI, pcol)
        if st["frac"] >= LOCK_FRAC:
            holds = st["r"] >= LOCK_RMIN and st["ra"] >= LOCK_SI_FRAC * e29
            return dict(n=n_si, expected=e29, seen=st["ra"], mode="resolved", holds=bool(holds),
                        presence=st["frac"], r=st["r"])
        # no 29Si line present where the width model parts it from 13C: the picker may
        # not have parted them after all -- the +1 region decides, as where they blend
        mode = "unparted"
    m1, c1 = m1_line(ion)
    blend = (m1 * c1 + e29 * D29SI) / (m1 + e29)
    mid = pm + (D13C + D29SI) / 2
    lo, hi = S.window(codes, mid, ((D13C - D29SI) / 2 + pm * LOCK_TOL_PPM * 1e-6) / mid * 1e6)
    hit = hi > lo
    area, pos = np.zeros(len(pm)), np.full(len(pm), np.nan)
    for i in np.nonzero(hit)[0]:
        a = S.a[lo[i]:hi[i]]
        area[i] = a.sum()
        pos[i] = float((a * (S.mz[lo[i]:hi[i]] - pm[i])).sum() / area[i])
    excess = float(area[hit].sum() / pa[hit].sum()) - m1 if hit.any() else np.nan
    at = float(np.median(pos[hit])) if hit.any() else np.nan
    r = _pearson(np.log(pa[hit]), np.log(area[hit]))
    at_max = c1 - LOCK_SI_FRAC * (c1 - blend)
    si_ion = int(ion.get("Si", 0))
    pos, exc = bool(at <= at_max), bool(excess >= LOCK_SI_FRAC * e29)
    holds = hit.mean() >= LOCK_FRAC and r >= LOCK_RMIN and (pos or (si_ion > 0 and exc))
    return dict(n=n_si, expected=e29, seen=excess, mode=mode, holds=bool(holds), presence=float(hit.mean()),
                r=r, at=at, at_max=at_max, pos=pos, exc=exc, si_ion=si_ion)


def _lock(S: _Series, pooled: pd.DataFrame, klass: str, prof=None, context=None, rp=None) -> pd.DataFrame:
    adducts = (getattr(prof, "adducts", None) if prof is not None else None) or sorted(set(pooled["adduct"]))
    supply = {el: reagent_supply(adducts, el) for el in LOCK_D}
    pid = {k: i for i, k in enumerate(S.pair_index)}
    rows = []
    for r in pooled.itertuples(index=False):
        ion = ion_counts(r.neutral_formula, r.adduct, r.ion)
        els = [el for el in LOCK_D if ion.get(el, 0) > 0]
        if not els:
            continue
        el = els[0]
        n_x = int(ion.get(el, 0))
        exp = n_x * LOCK_PER_ATOM[el]
        lo, hi = count_window(el, n_x)
        g = S.m0.get((r.neutral_formula, r.adduct))
        stamped = g is not None and len(g) > 0
        npar = int(len(g)) if stamped else 0
        st, heavy, si = dict(n=0, frac=0.0, ra=np.nan, rh=np.nan, r=np.nan, off=np.nan, oth=0.0), {}, {}
        mz = float(r.mz) if np.isfinite(r.mz) else np.nan
        ok = False
        if stamped:
            codes, pm = g["code"].to_numpy(), g["mz"].to_numpy(float)
            pa, ph = g["area"].to_numpy(float), g["height"].to_numpy(float)
            mz = float(np.median(pm))
            pcol = pid.get((r.neutral_formula, r.adduct), -2)
            st = _partner(S, codes, pm, pa, ph, LOCK_D[el], pcol)
            heavy = _heavy(S, codes, pm, pa, ph, pcol)
            ok = lock_gates(st["frac"], st["r"], st["ra"], lo, hi)
            if ok and silicon_window(el, mz):
                si = _silicon(S, codes, pm, pa, ph, st["ra"], ion, rp, pcol)
        try:
            shift = mz - C.ion_mz(r.neutral_formula, r.adduct)
        except Exception:
            shift = np.nan
        hv = [e for e, (h, _x) in heavy.items() if h]
        why = ""
        if ion.get("Si", 0) > LOCK_SI_MAX:
            verdict, why = "untestable", f"the ion carries Si{ion['Si']} (rule H never locks Si >= {LOCK_SI_MAX + 1})"
        elif len(els) > 1:
            verdict, why = "untestable", "the ion carries both Cl and Br (its M+2 is a 37Cl / 81Br blend)"
        elif not stamped:
            verdict, why = "untestable", "no M0 stamp in the batch series"
        elif not np.isfinite(shift) or abs(shift) > LOCK_STAMP_MAX_DA:
            verdict, why = "untestable", (f"stamped {shift:+.3f} Da from the all-light ion: a heavy isotopologue"
                                          if np.isfinite(shift) else "no ion m/z for this reading")
        elif npar < LOCK_NMIN:
            verdict, why = "untestable", f"stamped in {npar} spectra (needs {LOCK_NMIN})"
        elif supply[el] and n_x <= supply[el]:
            verdict, why = "reagent", (f"the batch's reagent puts up to {supply[el]} {el} in an ion and this one "
                                       f"carries {n_x}: the line may be the reagent's")
        elif not ok:
            verdict = "no_lock"
        elif si.get("holds"):
            verdict, why = "si_rich", _si_why(si)
        elif hv:
            verdict, why = "heavy", "the M0 is itself a heavy line: " + ", ".join(
                f"{heavy[e][1]['ratio']:.2f}x the line one {LOCK_OFFSET[e]} spacing below it" for e in hv)
        else:
            verdict = "lock"
        budget_ok, budget_why = budget_verdict(r.neutral_formula, el, context)
        rows.append(dict(
            neutral_formula=r.neutral_formula, adduct=r.adduct, ion=str(r.ion), mz=mz, stamped=stamped,
            n_spectra=npar, n_used=int(st["n"]), verdict=verdict, veto=False, lock=verdict == "lock",
            offset=LOCK_OFFSET[el], ratio_area=st["ra"], ratio_height=st["rh"], r=st["r"], presence=st["frac"],
            offset_mda=st["off"], other_m0=st["oth"], expected=exp, element=el, n_halogen=n_x,
            ratio_lo=lo, ratio_hi=hi, heavy_cl=bool(heavy.get("Cl", (False,))[0]),
            heavy_br=bool(heavy.get("Br", (False,))[0]), budget_ok=budget_ok, budget_why=budget_why,
            si_n=si.get("n", np.nan), si29_expected=si.get("expected", np.nan), si29_seen=si.get("seen", np.nan),
            si29_mode=si.get("mode", ""), note=_lock_note(st, el, n_x, lo, hi, npar, mz, verdict, why, si)))
    if not rows:
        return _empty()
    d = pd.DataFrame(rows)
    d["check"] = "H"
    d["n_halogen"] = d["n_halogen"].astype("Int64")
    return d


def _si_text(si: dict) -> str:
    seen = f"{si['seen']:.2f}x" if np.isfinite(si["seen"]) else "none"
    return f"Si{si['n']:.1f} reading of the line ({seen} of {si['expected']:.2f}x, {si['mode']})"


def _si_why(si: dict) -> str:
    """A si_rich row's reason: the 29Si line found (resolved), or what the +1
    region shows (blended / unparted): its position (and the half-way mark) --
    also where a Si reading's excess holds too -- or else a Si reading's
    excess."""
    why = f"the M+1 region carries the 29Si line of a {_si_text(si)}"
    if si["mode"] == "resolved":
        return why
    if si["pos"]:
        at, at_max = (round((x - D29SI) * 1e3, 2) + 0.0 for x in (si["at"], si["at_max"]))    # no "-0.00"
        return why + (f": its +1 peak sits {at:.2f} mDa above 29Si, at least half-way toward that reading's blend "
                      f"(<= {at_max:.2f})")
    return why + (f": the reading carries Si{si['si_ion']} and its +1 peak reads at least half that 29Si above the "
                  f"reading's own +1 line")


def _lock_note(st: dict, el: str, n_x: int, lo: float, hi: float, npar: int, mz: float, verdict: str,
               why: str, si: dict | None = None) -> str:
    lab = LOCK_OFFSET[el]
    if not np.isfinite(st["ra"]):
        txt = f"no line at the {lab} offset in {npar} spectra" if npar else ""
    else:
        ppm = st["off"] / mz * 1e3 if np.isfinite(mz) and mz > 0 else np.nan
        txt = (f"a {st['ra']:.2f}x line at the {lab} offset ({n_x} {el}: {lo:.2f}-{hi:.2f}), r {st['r']:.2f}, "
               f"in {st['frac']:.0%} of {npar} spectra, {ppm:+.2f} ppm")
    if verdict == "no_lock" and np.isfinite(st["ra"]):
        miss = []
        if st["frac"] < LOCK_FRAC:
            miss.append(f"present in < {LOCK_FRAC:.0%}")
        if not st["r"] >= LOCK_RMIN:
            miss.append(f"r < {LOCK_RMIN:g}")
        if not lo <= st["ra"] <= hi:
            miss.append(f"outside the {n_x} {el} window")
        why = "; ".join(miss)
    elif verdict == "lock":
        why = "no lighter line makes the M0 a heavy isotopologue"
        if si:
            why += f"; no 29Si line of a {_si_text(si)}"
    return "; ".join(x for x in (txt, why) if x)


# --------------------------------------------------------------------------- the table
def measure(ts: pd.DataFrame | None, frames: dict, prof=None, *, resolution=None, mass_scale=None,
            x_edge: float = 1.0, context: str | None = None, edge_cps: float | None = None,
            klass: str | None = None, responses: dict | None = None, log=print) -> pd.DataFrame:
    """The isotope-check table: one row per tested pooled pair and check (module
    docstring). `resolution` is the batch's width model (chem.resolution.Resolution
    or its as_dict; it decides the instrument class and REQ's observable lines),
    `mass_scale` the batch's traces.MassScale (sigma_ppm, stamp_ppm), `x_edge` the
    batch's height_cutoff_x_edge (the height gate each spectrum's floor is: its
    noise edge, the 1st-percentile height, x x_edge -- the per-file
    height_gate_cps where a file is also a ledger), `context` the batch's
    assignment context (rule H's `budget_ok`: the element budget each file's
    plausibility stage demoted against; None = no budget), `edge_cps` the
    batch's typical detection edge (PassConfig.noise_edge_batch_cps: the TOF
    REQ test's floor is k_detect x it; None = the median of the spectra's own
    edges). `klass` is the batch's resolved instrument class (`batch_class`;
    None = the width model's). `prof` is the batch's reagent profile (rule C's
    14N exemption, rule H's reagent supply). `responses` ({sample id: the file's
    iso_response fit}) is read only by rule C's single-spectrum form (switch
    PEAKY_ISO_SINGLE, batch/isosingle.py). Empty with a header when the batch
    has no time series or no committed pair."""
    if ts is None or not len(ts):
        return _empty()
    pooled = _pooled(frames)
    if pooled.empty:
        return _empty()
    klass = batch_class(resolution, klass)
    rp = _resolution(resolution)
    sigma, stamp = _scale(mass_scale)
    S = _Series(ts)
    if not S.n:
        return _empty()
    try:
        x_edge = float(x_edge)
    except (TypeError, ValueError):     # an unresolved 'auto' multiple reads as the edge itself
        x_edge = 1.0
    x_edge = x_edge if np.isfinite(x_edge) and x_edge > 0 else 1.0
    parts = []
    if klass == "orbitrap":
        parts.append(_rule_c(S, pooled, prof, responses))
    if rp is not None:
        parts.append(_req_tof(S, pooled, rp, sigma, stamp, edge_cps, log=log) if klass == "tof"
                     else _req(S, pooled, klass, rp, sigma, stamp, x_edge, log=log))
    parts.append(_high(S, pooled, klass))
    parts.append(_lock(S, pooled, klass, prof, context, rp))
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return _empty()
    out = pd.concat(parts, ignore_index=True, sort=False)
    out["instrument"] = klass
    for c in TABLE_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    out["veto"] = out["veto"].fillna(False).astype(bool)
    out["stamped"] = out["stamped"].fillna(False).astype(bool)
    out["lock"] = out["lock"].fillna(False).astype(bool)
    out["note"] = out["note"].fillna("")
    order = {c: i for i, c in enumerate(CHECKS)}
    out = out[list(TABLE_COLUMNS)]
    out = out.assign(__o=out["check"].map(order)).sort_values(["__o", "neutral_formula", "adduct"], kind="mergesort")
    out = out.drop(columns="__o").reset_index(drop=True)
    log(f"[iso_checks] {klass}-class batch: "
        + "; ".join(f"{CHECK_NAME[c]} {int((out['check'] == c).sum())} tested, "
                    + (f"{int((out['veto'] & (out['check'] == c)).sum())} refuted" if c in VETO_CHECKS
                       else f"{int((out['lock'] & (out['check'] == c)).sum())} locked") for c in CHECKS)
        + f" -> {len(veto(out))} pair(s) vetoed, {len(lock(out))} locked"
        + ("" if klass == "orbitrap" else " (TOF-class: no rule C)")
        + ("" if rp is not None else " (no width model: no REQ)"))
    return out


def veto(table: pd.DataFrame | None) -> dict:
    """{(neutral, adduct): note} the checks refute -- one joined note per pair
    ('rule C: ...; REQ: ...') in the order of CHECKS."""
    if table is None or not len(table) or "veto" not in table.columns:
        return {}
    t = table[table["veto"].map(_truth)]
    out: dict = {}
    order = {c: i for i, c in enumerate(CHECKS)}
    t = t.assign(__o=t["check"].map(lambda c: order.get(str(c), len(order)))).sort_values("__o", kind="mergesort")
    for n, a, c, x in zip(t["neutral_formula"], t["adduct"], t["check"], t["note"]):
        k = (str(n), str(a))
        piece = f"{CHECK_NAME.get(str(c), str(c))}: {x}" if isinstance(x, str) and x else CHECK_NAME.get(str(c), str(c))
        out[k] = f"{out[k]}; {piece}" if k in out else piece
    return out


#: the check of each veto-note piece name (`veto` writes CHECK_NAME[check] at the head of each piece)
_NAME_CHECK = {v: k for k, v in CHECK_NAME.items() if k in (*VETO_CHECKS, *HANDED_CHECKS)}
_VETO_PIECE = re.compile(r"(?:^|(?<=; ))(" + "|".join(re.escape(n) for n in _NAME_CHECK) + r")(?::\s?|(?=;|$))")


def veto_checks(note) -> list[tuple[str, str]]:
    """The pieces of a `veto` note as [(check, note)] in their order: 'rule C: x; REQ: y' -> [('C', 'x'), ('REQ',
    'y')] (a bare piece name has an empty note; 'isotopologue' is the merged-ledger gate's 'SAT', 'withdrawn isotope
    line' the non-analyte rules' 'WD'). A piece starts
    only where a check name follows '; ' (a note's own semicolons stay in it). The 5b reason fields read it
    (levels.decide.why_codes_of)."""
    s = "" if note is None or (not isinstance(note, str) and pd.isna(note)) else str(note)
    ms = list(_VETO_PIECE.finditer(s))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(s)
        text = s[m.end():end]
        if text.endswith("; "):
            text = text[:-2]
        out.append((_NAME_CHECK[m.group(1)], text.strip()))
    return out


#: the element-signature lines (the element_evidence removal): a REQ veto on one of these -- the line the
#: element's own heavy isotope makes, absent at its exact position in the
#: spectra that would show it -- removes the reading from the merged ledger
SIGNATURE_ISOTOPES = ("81Br", "37Cl", "34S", "29Si", "30Si")


def signature_vetoes(table: pd.DataFrame | None) -> dict:
    """{(neutral, adduct): note} of the REQ vetoes on an Orbitrap-class batch
    whose absent line is an element-signature line (SIGNATURE_ISOTOPES): the
    batch has looked for the element's own line at its exact offset in every
    spectrum bright enough to show it and found it in at most REQ_ABSENT_FRAC
    of them. The other vetoes (rule C, HIGH, the TOF's whole-M+2 REQ, an
    all-light Br2 line) keep their 5b."""
    if table is None or not len(table) or not {"check", "veto", "line"} <= set(table.columns):
        return {}
    t = table[(table["check"].astype(str) == "REQ") & table["veto"].map(_truth)]
    if "instrument" in t.columns:
        t = t[t["instrument"].astype(str) == "orbitrap"]
    out: dict = {}
    for n, a, ln, x in zip(t["neutral_formula"], t["adduct"], t["line"], t["note"]):
        lab = str(ln)
        if any(iso in lab for iso in SIGNATURE_ISOTOPES):
            out[(str(n), str(a))] = str(x) if isinstance(x, str) else lab
    return out


def remove_signature_vetoed(merged: pd.DataFrame, table: pd.DataFrame | None, *, exempt=frozenset(),
                            klass: str | None = None, log=print) -> tuple[pd.DataFrame, dict]:
    """Drop from the merged ledger every row whose (neutral, adduct) the batch's
    REQ check refutes on an element-signature line (`signature_vetoes`) --
    the reading claims an element whose own line the batch does not show where
    it would. `exempt`: neutrals a curated list stands behind; a known-species
    decision (its tier_reason mark) is kept too. Returns (merged, summary);
    each removed row's entry in summary['pairs'] says whether its reading left
    the merged ledger (`reading_left`: False when another merged row of the same
    reading stays, e.g. the one a known-species decision marks; `gone_pairs`).
    The caller (assign_batch.run) records the removal in the per-file ledgers
    (`record_per_file`) and re-stamps the batch series from the returned
    ledger and the rewritten per-file ledgers, so neither names a removed
    reading.
    `klass`: the batch's resolved instrument class (`batch_class`) -- anything
    but 'orbitrap' removes nothing (a TOF read as Orbitrap-class by its width
    model keeps its vetoes as 5b), whatever class the table's rows carry."""
    out = {"removed": 0, "pairs": []}
    if klass is not None and klass != "orbitrap":
        out["skipped"] = f"instrument class {klass} (removes on an Orbitrap-class batch only)"
        log(f"[iso_checks] element-signature removal skipped: {out['skipped']}")
        return merged, out
    sv = signature_vetoes(table)
    if merged is None or not len(merged) or not sv or "neutral_formula" not in merged.columns:
        return merged, out
    exempt = frozenset(exempt or ())
    drop = []
    for i in merged.index:
        k = (str(merged.at[i, "neutral_formula"]), str(merged.at[i, "adduct"]))
        if k not in sv or k[0] in exempt:
            continue
        if "tier_reason" in merged.columns and KNOWN_LOCK_MARK in str(merged.at[i, "tier_reason"]):
            continue
        drop.append(i)
        out["pairs"].append({"neutral_formula": k[0], "adduct": k[1],
                             "mz": float(pd.to_numeric(merged.at[i, "mz"], errors="coerce")),
                             "tier": str(merged.at[i, "tier"]) if "tier" in merged.columns else "",
                             "note": sv[k]})
    if drop:
        merged = merged.drop(index=drop).reset_index(drop=True)
        # a reading can hold two merged rows (a split cluster, a collapsed loser on
        # its trace); one the known-species decision marks stays, so the reading has
        # not left the merged ledger: `reading_left` False, and nothing downstream
        # (parent_removed, release_signature_removed) treats it as gone
        held = set(zip(merged["neutral_formula"].astype(str), merged["adduct"].astype(str)))
        for p in out["pairs"]:
            p["reading_left"] = (p["neutral_formula"], p["adduct"]) not in held
    out["removed"] = len(drop)
    log(f"[iso_checks] element-signature REQ vetoes: {len(sv)} pair(s); {len(drop)} merged row(s) removed"
        + (": " + ", ".join(f"{p['neutral_formula']} {p['adduct']}" for p in out["pairs"]) if drop else ""))
    return merged, out


def gone_pairs(removed_pairs) -> list:
    """The entries of remove_signature_vetoed's summary['pairs'] whose reading left
    the merged ledger (`reading_left`, True when absent: an entry written before
    the key)."""
    return [p for p in (removed_pairs or ()) if p.get("reading_left", True)]


def lock(table: pd.DataFrame | None) -> dict:
    """{(neutral, adduct): {'element', 'n', 'budget_ok', 'note'}} of the rule H
    rows that lock -- {} for a table written before rule H (no `lock` column,
    no H row)."""
    if table is None or not len(table) or "lock" not in table.columns or "check" not in table.columns:
        return {}
    t = table[(table["check"].astype(str) == "H") & table["lock"].map(_truth)]
    out: dict = {}
    for r in t.itertuples(index=False):
        n = pd.to_numeric(getattr(r, "n_halogen", np.nan), errors="coerce")
        el = getattr(r, "element", "")
        out[(str(r.neutral_formula), str(r.adduct))] = {
            "element": el if isinstance(el, str) else "", "n": int(n) if pd.notna(n) else 0,
            "budget_ok": _truth(getattr(r, "budget_ok", False)),
            "note": str(r.note) if isinstance(r.note, str) else ""}
    return out


def facts(table: pd.DataFrame | None) -> dict | None:
    """What the pooled pair facts read (evidence._level_pairs, its `iso=`): {'veto': {(n, a): note},
    'lock': {(n, a): {...}}} -- the refutations and rule H's locks; None for an
    empty table (no time series, nothing committed)."""
    if table is None or not len(table):
        return None
    return {"veto": veto(table), "lock": lock(table)}


def _truth(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else False


def summary(table: pd.DataFrame | None, resolution=None, klass: str | None = None) -> dict:
    """The funnel, for batch_summary.json: per check the pairs tested and each
    verdict's count (the vetoes of C / REQ / HIGH, the locks of rule H), and the
    pairs vetoed and locked in all. `klass`: the batch's resolved class
    (`batch_class`)."""
    klass = batch_class(resolution, klass)
    if table is None or not len(table):
        return {"instrument": klass, "tested": 0, "vetoed_pairs": 0, "locked_pairs": 0}
    chk = table["check"].astype(str) if "check" in table.columns else pd.Series([], dtype=str)
    n_sat, n_wd = int((chk == "SAT").sum()), int((chk == "WD").sum())
    out = {"instrument": klass, "tested": int(len(table)) - n_sat - n_wd, "vetoed_pairs": len(veto(table)),
           "locked_pairs": len(lock(table))}
    for c in CHECKS:
        t = table[table["check"] == c]
        v = t["verdict"].astype(str)
        head = ({"vetoed": int(t["veto"].map(_truth).sum())} if c in VETO_CHECKS else
                {"locked": int(t["lock"].map(_truth).sum()) if "lock" in t.columns else 0})
        out[c] = {"tested": int(len(t)), **head, **{k: int((v == k).sum()) for k in VERDICTS[c]}}
    if n_sat:
        # the merged-ledger isotopologue gate's vetoes (`satellite_rows` / `veto_rows`)
        out["SAT"] = {"vetoed": n_sat}
    if n_wd:
        # the non-analyte withdrawals (`withdrawal_veto_rows`)
        out["WD"] = {"vetoed": n_wd}
    return out


# --------------------------------------------------------------------------- the TOF merged-row gates
#: the merged row's tier_reason mark of a species lock_known_species decided
from peaky.assignment.mass_only import KNOWN_DECIDED as KNOWN_LOCK_MARK  # noqa: E402  (one literal, two readers)
#: ... and of a lock that displaced the vote's winner (its note goes on "; kept
#: over the N-file X reading", the displaced reading heading `alternatives`)
_KEPT_OVER = re.compile(re.escape(KNOWN_LOCK_MARK) + r"[^|]*; kept over the \d+-file ")


def _merge_ppm(mass_scale) -> float:
    """The batch's merge window (traces.MassScale.merge_ppm, else its tol_ppm, else 6)."""
    if mass_scale is None:
        return 6.0
    get = mass_scale.get if isinstance(mass_scale, dict) else (lambda k, d=None: getattr(mass_scale, k, d))
    for k in ("merge_ppm", "tol_ppm"):
        try:
            v = float(get(k))
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0:
            return v
    return 6.0


def _tallest_height(S: _Series, codes, targets, ppm) -> np.ndarray:
    """The tallest line within +-ppm of each (spectrum, target), 0 where none (vectorised)."""
    lo, hi = S.window(codes, targets, ppm)
    k = hi - lo
    out = np.zeros(len(lo))
    for off in range(int(k.max()) if len(k) else 0):
        sel = k > off
        out[sel] = np.maximum(out[sel], S.h[lo[sel] + off])
    return out


def doublets(S: _Series, mzs, ppm: float) -> pd.DataFrame:
    """Per merged line (m/z): over the spectra showing it (a line within `ppm`),
    how often it stands at TOF_DBL_LO..TOF_DBL_HI x the line one 79Br -> 81Br
    spacing below it (LOCK_D['Br']) -- the 81Br partner of a Br1 ion, not an
    M0. Columns n_spectra, n_band, share (n_band / n_spectra; 0 where none),
    median_ratio."""
    mzs = np.asarray(mzs, dtype=float)
    m = len(mzs)
    if not m or not S.n:
        return pd.DataFrame({"n_spectra": np.zeros(m, int), "n_band": np.zeros(m, int),
                             "share": np.zeros(m), "median_ratio": np.full(m, np.nan)})
    codes = np.repeat(np.arange(S.n), m)
    tg = np.tile(mzs, S.n)
    P = _tallest_height(S, codes, tg, ppm).reshape(S.n, m)
    Q = _tallest_height(S, codes, tg - LOCK_D["Br"], ppm).reshape(S.n, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((P > 0) & (Q > 0), P / np.where(Q > 0, Q, 1.0), np.nan)
    n_p = (P > 0).sum(axis=0)
    band = ((r >= TOF_DBL_LO) & (r <= TOF_DBL_HI)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(r, axis=0) if S.n else np.full(m, np.nan)
    return pd.DataFrame({"n_spectra": n_p, "n_band": band, "share": np.where(n_p > 0, band / np.maximum(n_p, 1), 0.0),
                         "median_ratio": med})


def tof_m2_gates(merged: pd.DataFrame, table: pd.DataFrame | None, ts: pd.DataFrame | None, *,
                 resolution=None, mass_scale=None, klass: str | None = None, log=print) -> dict:
    """The TOF ion-M+2 gates on the merged ledger, after the stamp (in place).

    TOF-class batches only (`klass`, the batch's resolved class, else the
    width model's: `batch_class`), with a width model (without one nothing
    runs). Two demotions, Assigned -> Candidate, no re-vote (the winner
    and its reading stay; the row says why):

      * REQ: the merged winner's pair is refuted by REQ's TOF branch -- the
        ion's own M+2 line absent over the batch (`_req_tof`). This includes a
        species lock_known_species decided (it runs before the stamp, so it
        cannot read REQ): a known reading whose own envelope the batch refutes
        is not Assigned. A lock that displaced the vote's winner is demoted,
        not undone -- the row keeps the known reading, now Candidate, and the
        vote's reading the lock put at the head of `alternatives` stays there
        (the row's note names it). On a bromide TOF batch a 'known' C30
        chlorinated paraffin [M+Br]- (one Br's M+2 line where BrCl4 predicts
        2.3x, no 13C line) is the reagent's water cluster Br-(H2O)31: the TOF
        rung test of the reagent-water ladder strips it before the lock; without
        that rung the per-file test (tiers.apply_tof_m2) holds it Candidate in
        every file, so the vote already makes it Candidate.
      * the doublet: the row's line stands at TOF_DBL_LO..TOF_DBL_HI x the line
        one 81Br spacing below it in >= TOF_DBL_SHARE of the spectra showing it
        (`doublets`, within the batch's merge window) -- it is that line's 81Br
        partner, not an M0 -- unless its reading's ion carries Br / Cl whose own
        M+2 REQ sees in >= TOF_DBL_OWN_SEEN of its testable spectra. A known
        lock is left to REQ.

    Returns counts for batch_summary['merge_gates']['tof_m2']."""
    out = {"ran": False, "req_demoted": 0, "known_demoted": 0, "doublet_demoted": 0, "doublet_exempt": 0}
    rp = _resolution(resolution)
    if rp is None or batch_class(rp, klass) != "tof":
        out["skipped"] = "no width model" if rp is None else "not a TOF-class batch"
        return out
    out["ran"] = True
    if merged is None or not len(merged) or "tier" not in merged.columns:
        return out
    from peaky.assignment.cleanup import _note
    from peaky.assignment.tiers import _ion_counts
    if "tier_reason" not in merged.columns:
        merged["tier_reason"] = pd.NA
    req = (table[table["check"].astype(str) == "REQ"] if table is not None and len(table) and "check" in table.columns
           else pd.DataFrame(columns=list(TABLE_COLUMNS)))
    refuted = {(str(n), str(a)): str(x) for n, a, v, x in zip(req["neutral_formula"], req["adduct"],
                                                               req["veto"].map(_truth), req["note"]) if v}
    seen = {(str(n), str(a)): (float(f) if pd.notna(f) else np.nan)
            for n, a, f in zip(req["neutral_formula"], req["adduct"], pd.to_numeric(req["det_frac"], errors="coerce"))}

    def _assigned(i):
        return str(merged.at[i, "tier"]) == "Assigned"

    def _locked(i):
        return KNOWN_LOCK_MARK in str(merged.at[i, "tier_reason"])

    def _overruled(i) -> str:
        """The note of a REQ-refuted known-species decision; a lock that displaced
        the vote's winner names the reading it put at the head of `alternatives`."""
        why = "; this overrules the known-species decision"
        if not _KEPT_OVER.search(str(merged.at[i, "tier_reason"])) or "alternatives" not in merged.columns:
            return why
        alt = merged.at[i, "alternatives"]
        alt = "" if alt is None or (not isinstance(alt, str) and pd.isna(alt)) else str(alt)
        head = alt.split("; ")[0].strip()
        return why + (f" (demoted, not undone: the vote's reading it was kept over, {head}, heads "
                      "`alternatives`)" if head else "")

    for i in merged.index:
        k = (str(merged.at[i, "neutral_formula"]), str(merged.at[i, "adduct"]))
        if not _assigned(i) or k not in refuted:
            continue
        locked = _locked(i)
        merged.at[i, "tier"] = "Candidate"
        _note(merged, i, "Candidate: the batch refutes the ion's own M+2 line (REQ: " + refuted[k] + ")"
              + (_overruled(i) if locked else ""))
        out["req_demoted"] += 1
        out["known_demoted"] += int(locked)
    if ts is None or not len(ts):
        return out
    S = _Series(ts)
    idx = [i for i in merged.index if _assigned(i) and not _locked(i)]
    if not idx or not S.n:
        return out
    ppm = _merge_ppm(mass_scale)
    mzs = pd.to_numeric(merged.loc[idx, "mz"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(mzs)
    idx = [i for i, g in zip(idx, ok) if g]
    d = doublets(S, mzs[ok], ppm)
    for i, r in zip(idx, d.itertuples(index=False)):
        if not (r.n_spectra > 0 and r.share >= TOF_DBL_SHARE):
            continue
        k = (str(merged.at[i, "neutral_formula"]), str(merged.at[i, "adduct"]))
        ion = _ion_counts(*k) or {}
        own = seen.get(k, np.nan)
        if (ion.get("Br", 0) or ion.get("Cl", 0)) and np.isfinite(own) and own >= TOF_DBL_OWN_SEEN:
            out["doublet_exempt"] += 1
            continue
        merged.at[i, "tier"] = "Candidate"
        _note(merged, i, f"Candidate: the line is the 81Br partner of the line {LOCK_D['Br']:.4f} Da below it "
                         f"({TOF_DBL_LO:g}-{TOF_DBL_HI:g}x it in {int(r.n_band)} of the {int(r.n_spectra)} spectra "
                         f"showing it, median {r.median_ratio:.2f}x), not an M0")
        out["doublet_demoted"] += 1
    log(f"[tof_m2] TOF ion-M+2 gates on the merged ledger: {out['req_demoted']} Assigned -> Candidate by REQ "
        f"({out['known_demoted']} known-species decisions overruled), {out['doublet_demoted']} by the 81Br doublet "
        f"({out['doublet_exempt']} halogen readings exempt: their own M+2 seen)")
    return out


# --------------------------------------------------------------------------- the isotopologue rows (merged gate)
# A merged row whose line is another merged ion's 13C / 18O / 15N / 34S / 37Cl /
# 81Br / Si isotopologue keeps its own formula when every per-file arbitration
# decided by score (a high-scoring reading on the 13C line of a lower-scoring
# parent wins the child attach, and the merge votes over M0 rows only). The batch
# reads the line against the parent's expected ratio, spectrum by spectrum, from
# the peak AREAS of the time series (`satellite_rows`, docstring).
#: the instrument classes the gate runs on (a TOF's M+1 / M+2 clusters blend 13C,
#: 15N and 2H, and its merge window is wider than the lines' spacing: off there)
SAT_CLASSES = ("orbitrap",)
#: the parent's lines read: shift from its all-light line (Da), expected ratio floor
SAT_SHIFT_MIN, SAT_SHIFT_MAX = 0.4, 4.1
SAT_E_MIN = 1e-3
#: the verdict: >= SAT_NMIN spectra holding the line and a parent; the median area
#: ratio (observed / expected) in [SAT_RATIO_MIN, SAT_RATIO_MAX]; and fewer than
#: max(1, SAT_TAIL_FRAC x n) spectra above SAT_TAIL_RHO (a real ion present in only
#: some spectra pulls the median into the band while its own spectra stand 2-3x
#: above it). A median in (SAT_RATIO_MAX, SAT_MIXED_MAX], or an in-band median
#: that fails the tail test, is a MIXED line: a note, no tier change.
SAT_NMIN = 3
SAT_RATIO_MIN, SAT_RATIO_MAX = 0.4, 1.4
SAT_MIXED_MAX = 4.0
SAT_TAIL_RHO = 2.0
SAT_TAIL_FRAC = 0.10
SAT_TABLE_COLUMNS = (
    "mz", "neutral_formula", "adduct", "ion", "tier", "ion_score", "verdict", "action",
    "label", "expected", "parent_mz", "parent_ion", "parent_neutral", "parent_adduct", "parent_tier", "parents",
    "offset_ppm", "rho_area", "rho_height", "n_both", "n_tail", "share",
    "files_m0", "files_iso_parent", "files_other", "alternatives", "note",
)
#: an adduct group naming a heavy isotope: '+15NO3', '+13CO3', '+D2O', '-D' (the
#: group's leading token, an element symbol not running on: '+Cu', '+Dy', '+13Cl'
#: and '+2H' -- two protons -- are ordinary adducts)
_LABEL_GROUP = re.compile(r"(?:13C|15N|18O|34S|D)(?![a-z])")
_ADDUCT_GROUPS = re.compile(r"([+-])([^+\-\]]+)")


def _sat_empty() -> pd.DataFrame:
    return pd.DataFrame(columns=list(SAT_TABLE_COLUMNS))


def _sat_label(tags: dict) -> str:
    """'13C', '18O', '13C2', '13C+18O' -- the line's main component."""
    return "+".join(f"{k}{v if v > 1 else ''}" for k, v in tags.items()) or "all-light"


def _label_elements(tags: dict) -> set:
    return {re.sub(r"^\d+", "", k) for k in tags}


def _is_labelled(neutral, adduct) -> bool:
    """A reading carrying an isotope label: a caret element ('^N') in its neutral or
    adduct, or an adduct naming a heavy isotope ('[M+15NO3]-')."""
    n, a = _txt_of(neutral), _txt_of(adduct)
    if "^" in n or "^" in a:
        return True
    m = re.match(r"\[M(.*)\]", a)
    return bool(m) and any(_LABEL_GROUP.match(grp) for _sign, grp in _ADDUCT_GROUPS.findall(m.group(1)))


def _txt_of(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return ""
    s = str(v)
    return "" if s in ("nan", "<NA>", "None") else s


def _sibling_channel(adduct, prof) -> bool:
    """The reading sits on a channel of a labelled pair (the 14N nitrate cluster on a
    profile that also clusters on the 15N-labelled nitrate, or the labelled one)."""
    from peaky.assignment import evidence as EV
    a = _txt_of(adduct)
    adds = set(getattr(prof, "adducts", None) or ())
    lab = EV.LABEL_FOLD.get(a)
    return bool((lab and lab != a and lab in adds) or (a in set(EV.LABEL_FOLD.values()) and a in adds))


def _parent_lines(counts: dict, fwhm: float, *, main: bool = False) -> list:
    """[(shift, expected, tags)] of the ion's observable lines SAT_SHIFT_MIN..MAX Da
    above its all-light line with expected ratio >= SAT_E_MIN (`fine_structure`,
    components closer than one FWHM merged; the tags of each line's main component).
    `main=True` (a4): [(shift, expected, tags, main_shift)], the line's main component's
    own shift beside the blend centroid (an M+4 blend can centre more than the gate's
    window away from the component that carries it)."""
    fs, cen, rel = _lines(fine_structure(counts), fwhm)
    mono = int(np.argmin(np.abs(cen)))
    r0 = float(rel[mono])
    out = []
    for ln in range(len(cen)):
        sh, e = float(cen[ln]), float(rel[ln]) / r0
        if not (SAT_SHIFT_MIN <= sh <= SAT_SHIFT_MAX) or e < SAT_E_MIN:
            continue
        g = fs[fs["line"] == ln]
        top = g.loc[g["rel"].idxmax()]
        out.append((sh, e, dict(top["tags"]), float(top["shift"])) if main else (sh, e, dict(top["tags"])))
    return out


def _role_votes(per_file: dict | None, r_mz: float, p_mz: float, ppm: float) -> tuple[int, int, int]:
    """(files reading the line as an M0, as an isotope child of a line at the
    parent's m/z, as anything else) -- informational."""
    m0 = iso = other = 0
    for led in (per_file or {}).values():
        if led is None or not len(led) or "role" not in led.columns or "mz" not in led.columns:
            continue
        mz = pd.to_numeric(led["mz"], errors="coerce").to_numpy(dtype=float)
        hit = np.nonzero(np.abs(mz - r_mz) <= r_mz * ppm * 1e-6)[0]
        if not len(hit):
            continue
        roles = led["role"].astype(str).to_numpy()[hit]
        if "M0" in roles:
            m0 += 1
            continue
        if "iso_child" in roles and "parent_peak_id" in led.columns and "peak_id" in led.columns:
            pmz = dict(zip(led["peak_id"].astype(str), mz))
            par = [pmz.get(str(x), np.nan) for x in led["parent_peak_id"].to_numpy()[hit]]
            if any(np.isfinite(x) and abs(x - p_mz) <= p_mz * ppm * 1e-6 for x in par):
                iso += 1
                continue
        other += 1
    return m0, iso, other


def _reagent_parent_lines(reagents: pd.DataFrame | None) -> list:
    """[(ion formula, median m/z)] of the per-file reagent ions the gate takes as parents (one per
    ion formula; a reagent's heavy lines are no parents of their own), in formula order."""
    if reagents is None or not len(reagents) or not {"mz", "ion_formula"} <= set(reagents.columns):
        return []
    rg = reagents.assign(__mz=pd.to_numeric(reagents["mz"], errors="coerce"),
                         __f=reagents["ion_formula"].map(_txt_of))
    if "iso_label" in rg.columns:
        rg = rg[rg["iso_label"].map(_txt_of) == ""]
    rg = rg[(rg["__f"] != "") & np.isfinite(rg["__mz"])]
    return [(f, float(g["__mz"].median())) for f, g in rg.groupby("__f", sort=True)]


def satellite_rows(merged: pd.DataFrame, ts: pd.DataFrame | None, *, resolution=None, mass_scale=None,
                   klass="auto", prof=None, reagents: pd.DataFrame | None = None, per_file: dict | None = None,
                   exempt=frozenset(), lean: bool = False, sids=None, log=print):
    """(kept, table, summary): the merged rows whose line is another merged ion's
    isotopologue leave the merged ledger (the merged-row gate after the trace
    reconciliation and before the stamp, so the stamp gives the line to the parent).

    Scope: an Orbitrap-class batch (`klass`, the batch's resolved instrument class;
    'auto' reads it off the width model) with a width model and a time series that
    carries peak AREAS -- a height-only series is skipped (heights read ~0.75x of
    areas on these lines, which would pull a mixed line into the band).

    Parents: every merged row with a parseable ion composition (not ion-only, not a
    collapsed trace label), plus the per-file reagent ions (`reagents`: mz,
    ion_formula; one parent per ion formula at its median m/z), in ascending m/z.
    Candidates: merged rows above a parent whose position (mz_trace where present)
    sits within max(1 ppm, 4 sigma) of one of the parent's lines
    (`_parent_lines`: 0.4-4.1 Da, expected >= 1e-3, components within one FWHM
    merged). A row stripped earlier is never a parent.

    Per spectrum: rho = A_R / sum_k(e_k A_Pk) over the parents present, each line
    read as the tallest peak within the same window (areas; heights alongside, for
    the record). Over the n spectra holding R and a parent: ISOTOPOLOGUE when n >=
    SAT_NMIN, the median in [SAT_RATIO_MIN, SAT_RATIO_MAX] and fewer than max(1,
    SAT_TAIL_FRAC n) spectra above SAT_TAIL_RHO -- the row leaves the merged ledger
    and the main parent's tier_reason says so; MIXED when the median is in
    (SAT_RATIO_MAX, SAT_MIXED_MAX] or the tail test fails -- a note on the row
    only. Exempt (a note, never stripped): a known-species decision, a curated
    reading (`exempt`: the neutrals a curated list stands behind,
    passes.curated_formulas -- the element-signature removal spares the same set),
    an ion-only row, an isotope-labelled reading, and a reading on a labelled
    pair's channel when the line's label element is the label's.

    `per_file` ({sid: ledger}) adds the per-file role votes to the table (files
    reading the line as an M0 / as the parent's isotope child / else; for the
    record only). Returns the kept merged ledger (original order, index reset), the
    table (SAT_TABLE_COLUMNS; header only when nothing was found) and a summary for
    batch_summary['merge_gates']['isotopologue']."""
    summ = {"ran": False, "n_stripped": 0, "n_mixed": 0, "n_exempt": 0}
    table = _sat_empty()
    if merged is None or not len(merged):
        summ["skipped"] = "no merged rows"
        return merged, table, summ
    if klass == "auto":
        klass = instrument_class(resolution)
    rp = _resolution(resolution)
    why = (f"instrument class {klass or 'unknown'} (runs on {', '.join(SAT_CLASSES)})" if klass not in SAT_CLASSES
           else "no width model" if rp is None
           else "no time series" if ts is None or not len(ts)
           else None)
    if why is None:
        area = pd.to_numeric(ts["area"], errors="coerce") if "area" in ts.columns else None
        if area is None or not bool((np.isfinite(area.to_numpy(dtype=float)) & (area.to_numpy(dtype=float) > 0)).any()):
            why = "the time series carries no peak areas (heights are not read in their place)"
    if why is not None:
        summ["skipped"] = why
        log(f"[isotopologue] skipped: {why}")
        return merged, table, summ
    merged = merged.copy()
    if "tier_reason" not in merged.columns:
        merged["tier_reason"] = pd.NA
    S = _Series(ts[[c for c in ("sample_item_id", "mz", "height", "area") if c in ts.columns]], lean=lean, sids=sids)
    sigma, _stamp = _scale(mass_scale)
    win = exact_window_ppm(sigma)
    vote_ppm = _merge_ppm(mass_scale)
    summ.update(ran=True, instrument=klass, window_ppm=round(float(win), 4),
                constants={"shift_da": [SAT_SHIFT_MIN, SAT_SHIFT_MAX], "e_min": SAT_E_MIN, "n_min": SAT_NMIN,
                           "ratio": [SAT_RATIO_MIN, SAT_RATIO_MAX], "mixed_max": SAT_MIXED_MAX,
                           "tail_rho": SAT_TAIL_RHO, "tail_frac": SAT_TAIL_FRAC})
    rows = merged.reset_index(drop=True)
    pos = pd.to_numeric(rows["mz"], errors="coerce").to_numpy(dtype=float)
    if "mz_trace" in rows.columns:
        mzt = pd.to_numeric(rows["mz_trace"], errors="coerce").to_numpy(dtype=float)
        pos = np.where(np.isfinite(mzt), mzt, pos)
    nf = rows["neutral_formula"].map(_txt_of).to_numpy() if "neutral_formula" in rows.columns else np.full(len(rows), "")
    ad = rows["adduct"].map(_txt_of).to_numpy() if "adduct" in rows.columns else np.full(len(rows), "")
    tier = rows["tier"].map(_txt_of).to_numpy() if "tier" in rows.columns else np.full(len(rows), "")
    reason = rows["tier_reason"].map(_txt_of).to_numpy()
    io = (rows["ion_only_of"].map(_txt_of).to_numpy() != "") if "ion_only_of" in rows.columns \
        else np.zeros(len(rows), bool)
    collapsed = (rows["trace_role"].astype(str).to_numpy() == "collapsed") if "trace_role" in rows.columns \
        else np.zeros(len(rows), bool)
    # the parents: (m/z, counts, ion text, tier, neutral, adduct, merged row or -1 for a reagent ion)
    parents = []
    for i in range(len(rows)):
        if io[i] or collapsed[i] or not np.isfinite(pos[i]):
            continue
        try:
            cnt = ion_counts(nf[i], ad[i], None)
        except Exception:  # noqa: BLE001 -- an unparseable reading is no parent
            cnt = {}
        if cnt:
            sign = ad[i][-1] if ad[i][-1:] in ("+", "-") else ""
            parents.append((pos[i], cnt, C.format_formula(cnt) + sign, tier[i], nf[i], ad[i], i))
    for f, rmz in _reagent_parent_lines(reagents):
        try:
            cnt = ion_counts("", "", f)
        except Exception:  # noqa: BLE001
            cnt = {}
        if cnt:
            parents.append((rmz, cnt, str(f), "reagent", "", "", -1))
    parents.sort(key=lambda p: (p[0], p[2]))
    summ["n_parents"] = len(parents)
    # the candidates, by position
    cand = np.array([i for i in range(len(rows)) if np.isfinite(pos[i]) and not collapsed[i]
                     and tier[i] in ("Assigned", "Candidate")], dtype=int)
    order = cand[np.lexsort((ad[cand], nf[cand], pos[cand]))] if len(cand) else cand
    cpos = pos[order]
    expect: dict[int, list] = {}
    for pk, (pmz, cnt, ion, ptier, pn, pa, prow) in enumerate(parents):
        for sh, e, tags, msh in _parent_lines(cnt, rp.fwhm(pmz + 1.0), main=True):
            # a4: a candidate within the window of the line's blend centroid OR of its main
            # component is judged (once), its offset read from the nearer of the two
            t, tm = pmz + sh, pmz + msh
            hit: dict = {}
            for c in ((t, tm) if tm != t else (t,)):
                lo = int(np.searchsorted(cpos, c - c * win * 1e-6, side="left"))
                hi = int(np.searchsorted(cpos, c + c * win * 1e-6, side="right"))
                for j in order[lo:hi]:
                    if j != prow:
                        hit.setdefault(int(j), []).append(c)
            for j, cs in hit.items():
                c = min(cs, key=lambda x: (abs(pos[j] - x), x))
                expect.setdefault(j, []).append((pk, e, tags, (pos[j] - c) / c * 1e6))
    summ["n_matched"] = len(expect)
    codes = np.arange(S.n)
    cache: dict = {}

    def _read(key, mz):
        if key not in cache:
            k = S.tallest(codes, np.full(S.n, mz), win)
            ok = k >= 0
            cache[key] = (np.where(ok, S.a[np.maximum(k, 0)], np.nan), np.where(ok, S.h[np.maximum(k, 0)], np.nan))
        return cache[key]

    from peaky.assignment.cleanup import _note
    exempt = frozenset(exempt or ())
    stripped_rows: set = set()
    out_rows = []
    n_judged = 0
    for j in order:                                   # ascending m/z: a parent is decided before its lines
        j = int(j)
        ps = [x for x in expect.get(j, []) if parents[x[0]][6] not in stripped_rows]
        if not ps:
            continue
        aR, hR = _read(("r", j), pos[j])
        den_a, den_h = np.zeros(S.n), np.zeros(S.n)
        anyp = np.zeros(S.n, bool)
        contrib = []
        seen: list = []
        for pk, e, tags, d in ps:
            q = parents[pk][0]
            if any(abs(q - x) <= q * win * 1e-6 for x in seen):
                contrib.append(0.0)        # two parents on one peak (a reagent ion and a merged
                continue                   # row): its area enters the expectation once
            seen.append(q)
            aP, hP = _read(("p", pk), q)
            ok = np.isfinite(aP)
            den_a[ok] += e * aP[ok]
            den_h[ok] += e * hP[ok]
            anyp |= ok
            contrib.append(float(np.nansum(e * aP)))
        both = anyp & np.isfinite(aR)
        n = int(both.sum())
        if n < SAT_NMIN:
            continue
        n_judged += 1
        ra = aR[both] / den_a[both]
        rh = hR[both] / den_h[both]
        rho_a, rho_h = float(np.median(ra)), float(np.median(rh))
        n_tail = int((ra > SAT_TAIL_RHO).sum())
        tail_ok = n_tail < max(1.0, SAT_TAIL_FRAC * n)
        in_band = SAT_RATIO_MIN <= rho_a <= SAT_RATIO_MAX
        if in_band and tail_ok:
            verdict = "isotopologue"
        elif (in_band and not tail_ok) or SAT_RATIO_MAX < rho_a <= SAT_MIXED_MAX:
            verdict = "mixed"
        else:
            continue
        main = ps[int(np.argmax(contrib))]
        pk, e, tags, d = main
        pmz, _cnt, pion, ptier, pn, pa, prow = parents[pk]
        lab = _sat_label(tags)
        share = min(1.0, 1.0 / rho_a) if rho_a > 0 else float("nan")
        why_exempt = ""
        if verdict == "isotopologue":
            if KNOWN_LOCK_MARK in reason[j]:
                why_exempt = "a known-species decision"
            elif nf[j] in exempt:
                why_exempt = "a curated formula (the known-species registry or an active reference list)"
            elif io[j]:
                why_exempt = "an ion-only row"
            elif _is_labelled(nf[j], ad[j]) and (_label_elements(tags) & {"N"}):
                # a5: the label exemption covers the label element's (N) lines only
                why_exempt = "an isotope-labelled reading"
            elif prof is not None and _sibling_channel(ad[j], prof) and (
                    _label_elements(tags) & {"N"}):
                why_exempt = "a reading on the labelled pair's channel, the line's label element the label's"
            if why_exempt:
                verdict = "exempt"
        r_txt = f"{nf[j]} {ad[j]}".strip()
        where = f"{pion} at m/z {pmz:.4f}" + (" (reagent)" if prow < 0 else "")
        stats = (f"area {rho_a:.2f}x expected (height {rho_h:.2f}x) over {n} spectra, "
                 f"{n_tail} above {SAT_TAIL_RHO:g}x")
        idx_j = merged.index[j]
        if verdict == "isotopologue":
            note = f"the line is the {lab} isotopologue of {where}: {stats}"
            stripped_rows.add(j)
            if prow >= 0:
                _note(merged, merged.index[prow],
                      f"the line at m/z {pos[j]:.4f} (was {r_txt}) is its {lab} isotopologue ({stats}; "
                      f"tables/isotopologue_rows.csv)")
        elif verdict == "mixed" and in_band:
            # the median reads the isotopologue, the upper tail a real ion: no share
            # of the whole line, the median one and the spectra that hold more
            note = (f"in the median spectrum {share:.0%} of this line is the {lab} isotopologue of {where}, "
                    f"but {n_tail} of {n} spectra hold more than {SAT_TAIL_RHO:g}x the expected line: "
                    f"a real ion shares it ({stats})")
            _note(merged, idx_j, note)
        elif verdict == "mixed":
            note = f"{share:.0%} of this line is the {lab} isotopologue of {where} ({stats})"
            _note(merged, idx_j, note)
        else:
            note = f"in band as the {lab} isotopologue of {where} ({stats}); kept: {why_exempt}"
            _note(merged, idx_j, note)
        m0v, isov, oth = _role_votes(per_file, float(pos[j]), float(pmz), vote_ppm)
        try:
            rion = C.format_formula(ion_counts(nf[j], ad[j], None) or {}) + (ad[j][-1] if ad[j][-1:] in ("+", "-")
                                                                             else "")
        except Exception:  # noqa: BLE001
            rion = ""
        out_rows.append({
            "mz": float(pos[j]), "neutral_formula": nf[j], "adduct": ad[j], "ion": rion, "tier": tier[j],
            "ion_score": rows["ion_score"].iloc[j] if "ion_score" in rows.columns else np.nan,
            "verdict": verdict, "action": "stripped" if verdict == "isotopologue" else "note",
            "label": lab, "expected": float(e), "parent_mz": float(pmz), "parent_ion": pion,
            "parent_neutral": pn, "parent_adduct": pa, "parent_tier": ptier,
            "parents": "; ".join(f"{parents[x[0]][2]} {parents[x[0]][0]:.4f} {_sat_label(x[2])} {x[1]:.4g}"
                                 for x in ps),
            "offset_ppm": float(d), "rho_area": rho_a, "rho_height": rho_h, "n_both": n, "n_tail": n_tail,
            "share": share, "files_m0": m0v, "files_iso_parent": isov, "files_other": oth,
            "alternatives": _txt_of(rows["alternatives"].iloc[j]) if "alternatives" in rows.columns else "",
            "note": note})
    if out_rows:
        table = pd.DataFrame(out_rows)[list(SAT_TABLE_COLUMNS)]
        table = table.sort_values(["mz", "neutral_formula", "adduct"], kind="mergesort").reset_index(drop=True)
    keep = np.ones(len(merged), bool)
    keep[list(stripped_rows)] = False
    kept = merged.loc[keep].reset_index(drop=True)
    st = table[table["verdict"] == "isotopologue"]
    summ.update(n_judged=n_judged, n_stripped=int(len(st)),
                n_stripped_assigned=int((st["tier"] == "Assigned").sum()),
                n_mixed=int((table["verdict"] == "mixed").sum()), n_exempt=int((table["verdict"] == "exempt").sum()),
                stripped=[f"{a} {b} = {c} of {p}" for a, b, c, p in
                          zip(st["neutral_formula"], st["adduct"], st["label"], st["parent_ion"])])
    log(f"[isotopologue] {klass}-class batch, window +-{win:g} ppm: {summ['n_matched']} merged row(s) on a "
        f"parent's isotope line, {n_judged} judged over >= {SAT_NMIN} spectra -> {summ['n_stripped']} "
        f"isotopologue row(s) leave the merged ledger ({summ['n_stripped_assigned']} Assigned), "
        f"{summ['n_mixed']} mixed, {summ['n_exempt']} exempt (notes only)"
        + (": " + ", ".join(summ["stripped"][:4]) + (" ..." if len(summ["stripped"]) > 4 else "")
           if summ["stripped"] else ""))
    return kept, table, summ


#: the verdict of a stripped isotopologue row whose parent reading left the merged
#: ledger afterwards (the element-signature removal): no SAT veto, see `parent_removed`
SAT_PARENT_REMOVED = "parent removed"


# --------------------------------------------------------------------------- P: the pool's area store
# A pooled run's series carries no `area` (pipeline.TS_COLS; adding it would switch other readers to
# areas), so `satellite_rows` skipped every pool. The pool loader keeps the areas apart instead: one
# float32 per row (`GateArea`), taken after the axis is restored and before the series is slimmed,
# with a fingerprint over (index, sample id) of the slim frame. At each merge the gate reads a FRAME:
# the rows within the gate's window of every position it can read (`gate_read_targets`), with their
# stored areas, through the lean reader -- only when the store is aligned with the series it is
# handed (same length, same fingerprint), else the gate records POOL_STORE_NOT_ALIGNED.
FP_CHUNK = 1 << 17                 # rows per chunk of the fingerprint
GATE_FRAME_CHUNK = 1 << 20         # rows per chunk of the gate frame's target mask
GATE_FRAME_PAD_PPM = 0.5           # the frame is cut this much wider than the window (a superset: reads unchanged)
POOL_STORE_NOT_ALIGNED = "pool area store not aligned"


class GateArea:
    """The pool's isotopologue-gate area store: `area` (float32, one per series row, in row
    order), `n` (rows) and `fp` (`series_fingerprint` of the slim frame; None until taken).

    The pool loader cannot know the batch's class (the run measures it from its width model), so it
    DEFERS the fingerprint (`defer_fingerprint(slim)`: a reference to the slim frame the store was cut
    for, no hash yet); the run then either `seal()`s it (an Orbitrap-class batch: the fingerprint of
    that same frame) or `release()`s the store (any other class: no fingerprint is ever taken)."""
    __slots__ = ("area", "n", "fp", "_src")

    def __init__(self, area: np.ndarray, fp: str | None = None):
        self.area = np.asarray(area, dtype=np.float32)
        self.n = int(len(self.area))
        self.fp = fp
        self._src = None

    def defer_fingerprint(self, ts) -> None:
        """Hold the slim frame the store was cut for; `seal()` fingerprints it (the caller keeps that frame
        unchanged until then, as the pool loader does: it holds it through the run)."""
        self._src = ts

    def seal(self) -> None:
        """Take the deferred fingerprint (no-op when one is already taken or nothing was deferred)."""
        if self.fp is None and self._src is not None:
            self.fp = series_fingerprint(self._src)
        self._src = None

    def aligned(self, ts) -> bool:
        return ts is not None and len(ts) == self.n and self.fp is not None and series_fingerprint(ts) == self.fp

    def release(self) -> None:
        """Drop the areas (end of the store's lifetime: after the last merge that reads it). The holder stays
        (the loader and the run hold the same one) and is never aligned again."""
        self.area = np.zeros(0, dtype=np.float32)
        self.fp = None
        self._src = None

    @property
    def released(self) -> bool:
        return self.fp is None and self.n > 0 and not len(self.area)


def series_fingerprint(ts: pd.DataFrame) -> str:
    """blake2b-128 over the row count, then FP_CHUNK-row chunks of (index as int64, the sample ids'
    value hashes): the rows' identity and order, never their m/z (an axis correction moves m/z and
    keeps the store aligned)."""
    from pandas.api.types import is_integer_dtype
    h = hashlib.blake2b(digest_size=16)
    n = int(len(ts))
    h.update(np.int64(n).tobytes())
    idx, sid = ts.index, ts["sample_item_id"]
    for a in range(0, n, FP_CHUNK):
        b = min(n, a + FP_CHUNK)
        ix = idx[a:b]
        if is_integer_dtype(ix.dtype):
            h.update(np.asarray(ix, dtype=np.int64).tobytes())
        else:
            h.update(pd.util.hash_pandas_object(pd.Series(ix), index=False).to_numpy().tobytes())
        h.update(pd.util.hash_pandas_object(sid.iloc[a:b], index=False).to_numpy().tobytes())
    return h.hexdigest()


def pool_gate_area(ts: pd.DataFrame | None, *, log=print) -> GateArea | None:
    """L0: the float32 area store of a pooled series (None without an `area` column or with
    PEAKY_POOL_GATE_AREA=0). It reads no roster column: a pooled series carries no
    `instrument_type` (the pool loader and its caches serve none). Whether the batch keeps the store
    is decided inside the run by `cfg.instrument_class` (the width model's measured class; a TOF
    roster wins; the roster is the fallback when no width model is measured): `assign_batch.run`
    keeps it for an Orbitrap class with a series to align it with (`seal()`) and releases it at once
    otherwise. The fingerprint is deferred to the slim frame (`GateArea.defer_fingerprint(slim)`) and
    taken only at seal."""
    from peaky.batch import halclusters as HC
    if ts is None or "area" not in getattr(ts, "columns", ()):
        return None
    if not HC.switch_on("gate_area"):
        log("[isotopologue] pool area store off (PEAKY_POOL_GATE_AREA=0)")
        return None
    col = ts["area"]
    area = (col.to_numpy(dtype=np.float32, na_value=np.nan) if pd.api.types.is_numeric_dtype(col.dtype)
            else pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan))
    log(f"[isotopologue] pool area store: {len(area):,} rows (float32, {area.nbytes / 1e6:.1f} MB)")
    return GateArea(area)


def gate_window_ppm(mass_scale) -> float:
    """The gate's read window (ppm): exact_window_ppm of the batch's mass sigma."""
    return float(exact_window_ppm(_scale(mass_scale)[0]))


def gate_read_targets(merged: pd.DataFrame | None, reagents: pd.DataFrame | None = None) -> np.ndarray:
    """Every m/z `satellite_rows` can read a line at (sorted): each merged row's position (its
    mz_trace where finite, else mz) -- every parent and every candidate, the a4 main-component
    matches included, is read at its own position -- and each per-file reagent parent's median m/z.
    A superset of the reads (rows the gate never judges are in it too)."""
    out = []
    if merged is not None and len(merged):
        pos = pd.to_numeric(merged["mz"], errors="coerce").to_numpy(dtype=float)
        if "mz_trace" in merged.columns:
            mzt = pd.to_numeric(merged["mz_trace"], errors="coerce").to_numpy(dtype=float)
            pos = np.where(np.isfinite(mzt), mzt, pos)
        out.append(pos[np.isfinite(pos)])
    rg = [m for _f, m in _reagent_parent_lines(reagents)]
    if rg:
        out.append(np.asarray(rg, float))
    return np.unique(np.concatenate(out)) if out else np.zeros(0)


def gate_frame(ts: pd.DataFrame, store: GateArea, targets, window_ppm: float, *,
               chunk: int = GATE_FRAME_CHUNK) -> tuple[pd.DataFrame, np.ndarray]:
    """(frame, spectra): the series rows within (window_ppm + GATE_FRAME_PAD_PPM) of any target,
    with columns sample_item_id, mz, height and area (= store.area at the row), in series order;
    and the sorted sample ids of every spectrum of the WHOLE series holding a readable row (finite
    m/z, height and area > 0) -- `_Series(frame, lean=True, sids=spectra)` then holds the full
    series' codes. The target mask is built in `chunk`-row chunks."""
    t = np.sort(np.asarray(targets, float))
    w = (float(window_ppm) + GATE_FRAME_PAD_PPM) * 1e-6
    lo, hi = t * (1.0 - w), t * (1.0 + w)
    if len(t):                                    # merge overlapping intervals (both ends ascend)
        start = np.r_[True, lo[1:] > np.maximum.accumulate(hi)[:-1]]
        lo, hi = lo[start], np.maximum.reduceat(hi, np.flatnonzero(start))
    mz_all = ts["mz"].to_numpy(dtype=float, na_value=np.nan)
    h_all = ts["height"].to_numpy(dtype=float, na_value=np.nan)
    sid = ts["sample_item_id"]
    keep, names = [], set()
    n = len(ts)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        m = mz_all[a:b]
        ok = np.isfinite(m) & (h_all[a:b] > 0) & (store.area[a:b] > 0)
        if ok.any():
            names.update(str(u) for u in pd.unique(sid.iloc[a:b].to_numpy()[ok]))
        if len(lo):
            k = np.searchsorted(lo, m, side="right") - 1
            inside = (k >= 0) & (m <= hi[np.maximum(k, 0)])
            keep.append(np.flatnonzero(inside) + a)
    pos = np.concatenate(keep) if keep else np.zeros(0, np.int64)
    frame = pd.DataFrame({"sample_item_id": sid.iloc[pos].reset_index(drop=True),
                          "mz": mz_all[pos], "height": h_all[pos], "area": store.area[pos]})
    return frame, np.array(sorted(names))


def stripped_aux_rows(table: pd.DataFrame | None) -> pd.DataFrame:
    """Each line the gate stripped (verdict 'isotopologue'), as an observed iso_child row of its
    parent for the post-strip stamp (`timeseries.stamping_frame(stripped=)`): mz, role, the parent's
    ion formula, the line's label."""
    cols = ["mz", "role", "ion_formula", "iso_label"]
    if table is None or not len(table) or "verdict" not in table.columns:
        return pd.DataFrame(columns=cols)
    st = table[table["verdict"] == "isotopologue"]
    return pd.DataFrame({"mz": st["mz"].astype(float).to_numpy(), "role": "iso_child",
                         "ion_formula": st["parent_ion"].astype(str).to_numpy(),
                         "iso_label": st["label"].astype(str).to_numpy()}, columns=cols)


def parent_removed(table: pd.DataFrame | None, removed_pairs, *, log=print) -> tuple[pd.DataFrame, int]:
    """Reconcile the isotopologue table with the element-signature removal that runs
    after it (`remove_signature_vetoed`, its summary's 'pairs' whose reading left:
    `gone_pairs`): a row the gate stripped as the isotopologue of a parent reading
    that has since left the merged ledger reads verdict SAT_PARENT_REMOVED, with a note -- the line is no longer
    read as that reading's satellite, so its pooled pair carries no SAT veto
    (`veto_rows` takes only 'isotopologue' rows) and the evidence levels judge it on
    its own evidence. The row stays out of the merged ledger and its line stays
    unexplained: the line still sits at the refuted reading's isotope offset and
    ratio, which is no evidence for its own reading either. Returns (table, n)."""
    if table is None or not len(table) or not removed_pairs or "verdict" not in table.columns:
        return table, 0
    gone = {(str(p["neutral_formula"]), str(p["adduct"])) for p in gone_pairs(removed_pairs)}
    if not gone:
        return table, 0
    t = table.copy()
    hit = ((t["verdict"].astype(str) == "isotopologue").to_numpy(dtype=bool)
           & np.array([(_txt_of(n), _txt_of(a)) in gone for n, a in zip(t["parent_neutral"], t["parent_adduct"])],
                      dtype=bool))
    n = int(hit.sum())
    if not n:
        return table, 0
    t.loc[hit, "verdict"] = SAT_PARENT_REMOVED
    t.loc[hit, "action"] = "stripped; parent removed"
    t.loc[hit, "note"] = [f"{x}; its parent {pn} {pa} then left the merged ledger (an element-signature "
                          f"REQ veto): no longer read as its satellite, no SAT veto, the line unexplained"
                          for x, pn, pa in zip(t.loc[hit, "note"], t.loc[hit, "parent_neutral"],
                                               t.loc[hit, "parent_adduct"])]
    log(f"[isotopologue] {n} stripped row(s) whose parent the element-signature removal took out: "
        + ", ".join(f"{a} {b}" for a, b in zip(t.loc[hit, "neutral_formula"], t.loc[hit, "adduct"])))
    return t, n


def veto_rows(table: pd.DataFrame | None) -> pd.DataFrame:
    """The stripped isotopologue rows as isotope-check vetoes (check 'SAT', TABLE_COLUMNS),
    for the evidence level's inputs: the pooled pair of a line the merged ledger gave
    to its parent reads 'an isotope check refutes the formula' (5b), as the merged
    ledger does. Empty (header only) when nothing was stripped."""
    if table is None or not len(table) or "verdict" not in table.columns:
        return _empty()
    t = table[table["verdict"].astype(str) == "isotopologue"]
    t = t[(t["neutral_formula"].astype(str) != "") & (t["adduct"].astype(str) != "")]
    if not len(t):
        return _empty()
    out = pd.DataFrame({
        "neutral_formula": t["neutral_formula"].astype(str).to_numpy(), "adduct": t["adduct"].astype(str).to_numpy(),
        "check": "SAT", "instrument": "orbitrap", "ion": t["ion"].to_numpy(), "mz": t["mz"].to_numpy(),
        "stamped": False, "n_spectra": t["n_both"].to_numpy(), "n_used": t["n_both"].to_numpy(),
        "verdict": "isotopologue", "veto": True, "line": t["label"].to_numpy(), "expected": t["expected"].to_numpy(),
        "ratio_area": t["rho_area"].to_numpy(), "ratio_height": t["rho_height"].to_numpy(),
        "lock": False, "note": t["note"].to_numpy()})
    for c in TABLE_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    return out[list(TABLE_COLUMNS)].drop_duplicates(["neutral_formula", "adduct"]).reset_index(drop=True)


#: the non-analyte withdrawal table (batch/r3.py after_merge) and the action that withdrew a reading
R3_WITHDRAWALS_FILE = "r3_withdrawals.csv"
R3_WITHDRAW_ACTION = "withdraw"
#: the note head of a withdrawal's veto
WD_NOTE = "isotope line of another trace"


def withdrawal_veto_rows(tab_dir: str) -> pd.DataFrame:
    """The non-analyte rules' withdrawn readings as isotope-check vetoes (check 'WD', TABLE_COLUMNS), for the evidence level's
    inputs: batch/r3.py `after_merge` withdraws a merged reading that is another trace's isotope line and
    writes it to <tab_dir>/r3_withdrawals.csv with action 'withdraw'; its pooled pair still has its per-file rows,
    so -- as the isotopologue gate's strips (`veto_rows`) -- it reads 'an isotope check refutes the formula' (5b,
    why_code contradicted_isotopologue_of_other) and lends no row to its neutral's other channels. `after_merge`
    rewrites the table on every run in which the rule runs and removes it otherwise. Empty (header only) when the
    table is missing, unreadable or withdraws nothing."""
    f = os.path.join(str(tab_dir), R3_WITHDRAWALS_FILE)
    if not os.path.exists(f):
        return _empty()
    try:
        t = pd.read_csv(f)
    except Exception:  # noqa: BLE001 -- an empty or unreadable table withdraws nothing
        return _empty()
    if not len(t) or not {"neutral_formula", "adduct", "action"} <= set(t.columns):
        return _empty()
    t = t[t["action"].astype(str) == R3_WITHDRAW_ACTION]
    t = t[(t["neutral_formula"].fillna("").astype(str) != "") & (t["adduct"].fillna("").astype(str) != "")]
    if not len(t):
        return _empty()
    col = (lambda c: t[c].to_numpy() if c in t.columns else np.full(len(t), np.nan, dtype=object))

    def _note(r) -> str:
        sp, pion, pmz = (r.get(k) for k in ("spacing", "parent_ion", "parent_mz"))
        bits = []
        if isinstance(sp, str) and sp:
            bits.append(f"{sp} line")
        if isinstance(pion, str) and pion:
            bits.append(f"of {pion}")
        if pmz is not None and np.isfinite(pd.to_numeric(pmz, errors="coerce")):
            bits.append(f"at m/z {float(pmz):.4f}")
        return WD_NOTE + (f" ({' '.join(bits)})" if bits else "") + "; withdrawn from the merged ledger"
    out = pd.DataFrame({
        "neutral_formula": t["neutral_formula"].astype(str).to_numpy(), "adduct": t["adduct"].astype(str).to_numpy(),
        "check": "WD", "instrument": "orbitrap", "ion": col("ion_formula"), "mz": col("mz"), "stamped": False,
        "verdict": "withdrawn", "veto": True, "line": col("spacing"), "lock": False,
        "note": [_note(r) for r in t.to_dict("records")]})
    for c in TABLE_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    return out[list(TABLE_COLUMNS)].drop_duplicates(["neutral_formula", "adduct"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# the gate's decision in the per-file ledgers and on the parent's merged row
# ---------------------------------------------------------------------------
#: the commentary prefix of every per-file row the isotopologue gate rewrote
SAT_LEDGER_MARK = "batch isotopologue gate"
#: the per-reading columns a rewritten row stops carrying: they described the
#: committed reading it no longer holds (the evidence-scale stamp of the file's own
#: run, and the resolvability / degeneracy / calibrated-mass facts of its M0)
_READING_COLUMNS = (*_SC.COLUMNS, "resolvability", "sep_hwhm", "d_crit_hwhm", "degeneracy_density",
                    "degeneracy_note", "ppm_error_cal", "ion_score_massfree")
#: how far (x the merge window) a reading is followed off the gate's position: a
#: file's own m/z of the line, or of the parent, may sit beyond one window from the
#: trace-centred position the gate read
_FOLLOW_X = 3.0


def _nearest_row(led: pd.DataFrame, mask: np.ndarray, target: float, ppm: float):
    """The ledger index of the row under `mask` nearest `target` within `ppm`, or None."""
    mz = pd.to_numeric(led["mz"], errors="coerce").to_numpy(dtype=float)
    d = np.abs(mz - target)
    ok = mask & np.isfinite(d) & (d <= abs(target) * ppm * 1e-6)
    if not ok.any():
        return None
    k = np.flatnonzero(ok)
    return led.index[int(k[np.argmin(d[k])])]


def _clear_noting_children(led: pd.DataFrame, i, *, reason: str, child_note: str) -> int:
    """`ledger.clear_assignment` of row `i`, its released children noted: each
    child's commentary reads 'CLEARED (<child_note>)' and keeps what it was, as
    the cleared row's does (clear_assignment itself leaves a child's commentary
    as it was). Returns the number of children released."""
    from peaky.assignment import ledger as L
    pid = led.at[i, "peak_id"]
    kids = list(led.index[led["parent_peak_id"] == pid]) if "parent_peak_id" in led.columns else []
    L.clear_assignment(led, pid, reason=reason)
    for k in kids:
        old = _txt_of(led.at[k, "commentary"]) if "commentary" in led.columns else ""
        led.at[k, "commentary"] = f"CLEARED ({child_note})." + (f" Was: {old}" if old else "")
    return len(kids)


def _col_txt(led: pd.DataFrame, col: str) -> np.ndarray:
    return led[col].map(_txt_of).to_numpy() if col in led.columns else np.full(len(led), "")


def reconcile_per_file(ledgers: dict, table: pd.DataFrame | None, *, mass_scale=None,
                       log=print) -> tuple[set, dict]:
    """Record the isotopologue gate's decisions in the per-file ledgers (in place).

    For every row of the gate's table that left the merged ledger (verdict
    'isotopologue' or SAT_PARENT_REMOVED) and every ledger in `ledgers` ({sid: full
    per-file ledger}): the M0 row on the line -- the nearest M0 within the batch's
    merge window (`_merge_ppm`) of the gate's position, else the stripped reading
    itself within _FOLLOW_X windows -- is rewritten through the ledger API:

      * 'isotopologue', the parent committed in that file (its reading's M0 nearest
        the parent's position within _FOLLOW_X windows): the row becomes the
        parent's iso_child under the gate's label (`ledger.displace_to_isotopologue`:
        the row's own children follow it to the parent, labels combined);
      * 'isotopologue', a reagent parent the file marks reagent: the row is cleared
        and marked a reagent isotopologue of that ion, as the reagent labeller
        marks the reagent's own lines;
      * 'isotopologue', the parent not committed in that file, and every
        SAT_PARENT_REMOVED row: the row is released to unexplained
        (`ledger.clear_assignment`; its own children with it).

    Each rewritten row's commentary starts with SAT_LEDGER_MARK, names the parent
    ion and the label, and keeps what the row was; its per-reading columns
    (_READING_COLUMNS) are emptied. A locked row is rewritten all the same (the
    batch decides after every file's passes) and keeps its lock. Rows on the line
    in any other role -- already the parent's child, unexplained, reagent -- are
    left as they are, and 'mixed' / 'exempt' rows of the table are never read.

    Returns (the sids whose ledger changed, a summary: counts by action, per file,
    and the ledger-invariant problems found after the rewrite, if any)."""
    from peaky.assignment import ledger as L
    summ = {"iso_child": 0, "reagent": 0, "released": 0, "released_parent_removed": 0, "files": {}}
    changed: set = set()
    if table is None or not len(table) or not ledgers or "verdict" not in table.columns:
        return changed, summ
    t = table[table["verdict"].astype(str).isin(["isotopologue", SAT_PARENT_REMOVED])]
    if not len(t):
        return changed, summ
    ppm = _merge_ppm(mass_scale)
    t = t.sort_values(["mz", "neutral_formula", "adduct"], kind="mergesort")
    for _, r in t.iterrows():
        rmz, pmz = float(r["mz"]), float(r["parent_mz"])
        lab, pion = _txt_of(r["label"]), _txt_of(r["parent_ion"])
        rn, ra = _txt_of(r["neutral_formula"]), _txt_of(r["adduct"])
        pn, pa = _txt_of(r["parent_neutral"]), _txt_of(r["parent_adduct"])
        removed = str(r["verdict"]) == SAT_PARENT_REMOVED
        try:
            stats = (f"area {float(r['rho_area']):.2f}x the predicted line over {int(r['n_both'])} spectra; "
                     "tables/isotopologue_rows.csv")
        except (TypeError, ValueError):
            stats = "tables/isotopologue_rows.csv"
        where = f"{pion} at m/z {pmz:.4f}"
        # the gate's own measurement as the child's isotope fit: the batch area ratio's
        # agreement with the parent's prediction (1 at x1.00, 0.75 at x0.75 or x1.33)
        try:
            rho = float(r["rho_area"])
            fit = min(rho, 1.0 / rho) if rho > 0 and np.isfinite(rho) else None
        except (TypeError, ValueError):
            fit = None
        for sid in sorted(ledgers):
            led = ledgers[sid]
            if led is None or not len(led) or not {"role", "mz", "peak_id"} <= set(led.columns):
                continue
            role = led["role"].astype(str).to_numpy()
            nf, ad = _col_txt(led, "neutral_formula"), _col_txt(led, "adduct")
            m0 = role == L.ROLE_M0
            i = _nearest_row(led, m0, rmz, ppm)
            if i is None:
                i = _nearest_row(led, m0 & (nf == rn) & (ad == ra), rmz, _FOLLOW_X * ppm)
            if i is None:
                continue
            own = " ".join(x for x in (_txt_of(led.at[i, "neutral_formula"]), _txt_of(led.at[i, "adduct"])) if x)
            tier = _txt_of(led.at[i, "tier"]) if "tier" in led.columns else ""
            was = f"was {own}" + (f", {tier}" if tier else "")
            old = _txt_of(led.at[i, "commentary"]) if "commentary" in led.columns else ""
            pid = led.at[i, "peak_id"]
            locked = bool(led.at[i, "locked"]) if "locked" in led.columns else False
            if locked:
                led.at[i, "locked"] = False
            parent = reagent = None
            if not removed and pn:
                parent = _nearest_row(led, m0 & (nf == pn) & (ad == pa), pmz, _FOLLOW_X * ppm)
            elif not removed and "ion_formula" in led.columns:
                reagent = _nearest_row(led, (role == L.ROLE_REAGENT) & (_col_txt(led, "ion_formula") == pion),
                                       pmz, _FOLLOW_X * ppm)
            per = summ["files"].setdefault(sid, {"iso_child": 0, "reagent": 0, "released": 0})
            if parent is not None:
                L.displace_to_isotopologue(led, pid, led.at[parent, "peak_id"], iso_label=lab,
                                           iso_match_score=fit)
                led.at[i, "commentary"] = (f"{SAT_LEDGER_MARK}: the {lab} line of {where} ({was}; {stats})"
                                           + (f". Was: {old}" if old else ""))
                action = "iso_child"
            elif reagent is not None:
                _clear_noting_children(led, i, reason=SAT_LEDGER_MARK,
                                       child_note=f"{SAT_LEDGER_MARK}: a line of {own}, released with it")
                L.mark_reagent(led, pid, f"reagent isotopologue: {lab} of {pion} ({lab}); {SAT_LEDGER_MARK}, "
                                         f"{was}; {stats}" + (f". Was: {old}" if old else ""), ion_formula=pion)
                action = "reagent"
            else:
                why = (f"{SAT_LEDGER_MARK}: the {lab} line of {where}, whose reading {pn} {pa} then left the "
                       "merged ledger (an element-signature REQ veto): no longer read as its satellite, the line "
                       f"unexplained ({was})" if removed else
                       f"{SAT_LEDGER_MARK}: the {lab} line of {where}, which this file does not commit; the batch "
                       f"series stamps the line as that ion's predicted satellite ({was}; {stats})")
                _clear_noting_children(led, i, reason=why,
                                       child_note=f"{SAT_LEDGER_MARK}: a line of {own}, released with it")
                action = "released"
                if removed:
                    summ["released_parent_removed"] += 1
            for c in _READING_COLUMNS:
                if c in led.columns:
                    led.at[i, c] = pd.NA
            if locked:
                led.at[i, "locked"] = True
            summ[action] += 1
            per[action] += 1
            changed.add(sid)
    problems = {sid: p for sid in sorted(changed) if (p := L.validate(ledgers[sid]))}
    if problems:
        summ["problems"] = problems
    if changed:
        log(f"[isotopologue] per-file ledgers: {summ['iso_child']} row(s) now the parent's iso_child, "
            f"{summ['reagent']} a reagent isotopologue, {summ['released']} released to unexplained "
            f"({summ['released_parent_removed']} of a removed parent) in {len(changed)} file(s)"
            + (f"; LEDGER VALIDATION PROBLEMS {problems}" if problems else ""))
    return changed, summ


#: the commentary prefix of every per-file row the element-signature removal released
SIG_LEDGER_MARK = "batch element-signature removal"


def release_signature_removed(ledgers: dict, removed_pairs, *, log=print) -> tuple[set, dict]:
    """Record the element-signature removal (`remove_signature_vetoed`, its summary's
    'pairs') in the per-file ledgers (in place): every M0 row that commits a removed
    reading (neutral, adduct) is released to unexplained through the ledger API
    (`ledger.clear_assignment`; its own children with it), whatever its m/z -- the
    batch refuted the reading, not one file's line. Its commentary starts with
    SIG_LEDGER_MARK, names the refuted line (the REQ note) and keeps what the row
    was; its per-reading columns (_READING_COLUMNS) are emptied. A locked row is
    released all the same (the batch decides after every file's passes) and keeps
    its lock. Rows in any other role are left as they are; a reading the removal
    spared (a curated formula, a known-species decision) is not in the pairs.

    Returns (the sids whose ledger changed, a summary: `released` M0 rows,
    `children` released with them, `files` = {sid: {released, children}}, and the
    ledger-invariant problems found after the rewrite, if any). Only the pairs
    whose reading left the merged ledger are read (`gone_pairs`); each released
    child's commentary says it went with the reading."""
    from peaky.assignment import ledger as L
    summ = {"released": 0, "children": 0, "files": {}}
    changed: set = set()
    notes = {(str(p["neutral_formula"]), str(p["adduct"])): p for p in gone_pairs(removed_pairs)}
    if not ledgers or not notes:
        return changed, summ
    for sid in sorted(ledgers):
        led = ledgers[sid]
        if led is None or not len(led) or not {"role", "peak_id", "neutral_formula", "adduct"} <= set(led.columns):
            continue
        nf, ad = _col_txt(led, "neutral_formula"), _col_txt(led, "adduct")
        hit = np.flatnonzero((led["role"].astype(str).to_numpy() == L.ROLE_M0)
                             & np.array([(n, a) in notes for n, a in zip(nf, ad)], dtype=bool))
        for k in hit:
            i = led.index[int(k)]
            p = notes[(nf[k], ad[k])]
            tier = _txt_of(led.at[i, "tier"]) if "tier" in led.columns else ""
            was = f"was {nf[k]} {ad[k]}" + (f", {tier}" if tier else "")
            locked = bool(led.at[i, "locked"]) if "locked" in led.columns else False
            if locked:
                led.at[i, "locked"] = False
            n_ch = _clear_noting_children(
                led, i, reason=(f"{SIG_LEDGER_MARK}: the batch's REQ check refutes the reading on its "
                                f"element-signature line ({_txt_of(p.get('note'))}); the reading left the "
                                f"merged ledger ({was})"),
                child_note=f"{SIG_LEDGER_MARK}: a line of the refuted reading {nf[k]} {ad[k]}, released with it")
            for c in _READING_COLUMNS:
                if c in led.columns:
                    led.at[i, c] = pd.NA
            if locked:
                led.at[i, "locked"] = True
            per = summ["files"].setdefault(sid, {"released": 0, "children": 0})
            per["released"] += 1
            per["children"] += n_ch
            summ["released"] += 1
            summ["children"] += n_ch
            changed.add(sid)
    problems = {sid: p for sid in sorted(changed) if (p := L.validate(ledgers[sid]))}
    if problems:
        summ["problems"] = problems
    if changed:
        log(f"[iso_checks] per-file ledgers: {summ['released']} M0 row(s) of a removed reading released to "
            f"unexplained ({summ['children']} child line(s) with them) in {len(changed)} file(s)"
            + (f"; LEDGER VALIDATION PROBLEMS {problems}" if problems else ""))
    return changed, summ


def record_per_file(ledgers: dict, table: pd.DataFrame | None, removed_pairs, *, mass_scale=None,
                    log=print) -> tuple[set, dict, dict]:
    """Record both merged-ledger gates in the per-file ledgers (in place), in the
    one order that keeps each line's record: the isotopologue gate's rows first
    (`reconcile_per_file`: a line becomes its parent's iso_child, or is released),
    then the element-signature removal (`release_signature_removed`) over the M0
    rows that are left. A reading the removal took out that a file had committed
    on a parent's isotope line is that parent's line: the first step records it
    so; releasing it first would leave the line unexplained.

    Returns (the sids whose ledger changed, the isotopologue summary, the
    element-signature summary)."""
    rw, rw_summ = reconcile_per_file(ledgers, table, mass_scale=mass_scale, log=log)
    sg, sg_summ = release_signature_removed(ledgers, removed_pairs, log=log)
    return rw | sg, rw_summ, sg_summ


#: the merged-ledger column listing, on a parent's row, the lines the gate gave it
SAT_LINES_COLUMN = "isotopologue_lines"


def parent_lines(merged: pd.DataFrame, table: pd.DataFrame | None) -> pd.DataFrame:
    """The merged ledger with SAT_LINES_COLUMN: on each parent row the lines the
    isotopologue gate assigned to it ('13C 283.0501 (area x1.00 of predicted, 9
    spectra; was C14H10O5 [M-H]-)', '; '-joined in ascending m/z), empty elsewhere
    and on every row when the gate stripped nothing (or did not run). The parent is
    the merged row holding the parent reading nearest the gate's parent position; a
    reagent parent has no merged row. One row per parent ion stays the contract."""
    if merged is None:
        return merged
    out = merged.copy()
    out[SAT_LINES_COLUMN] = ""
    if not len(out) or table is None or not len(table) or "verdict" not in table.columns \
            or not {"neutral_formula", "adduct"} <= set(out.columns):
        return out
    t = table[table["verdict"].astype(str) == "isotopologue"]
    if not len(t):
        return out
    pos = pd.to_numeric(out["mz"], errors="coerce").to_numpy(dtype=float)
    if "mz_trace" in out.columns:
        mzt = pd.to_numeric(out["mz_trace"], errors="coerce").to_numpy(dtype=float)
        pos = np.where(np.isfinite(mzt), mzt, pos)
    nf, ad = _col_txt(out, "neutral_formula"), _col_txt(out, "adduct")
    lines: dict = {}
    for _, r in t.sort_values(["mz", "neutral_formula", "adduct"], kind="mergesort").iterrows():
        pn, pa = _txt_of(r["parent_neutral"]), _txt_of(r["parent_adduct"])
        hit = np.flatnonzero((nf == pn) & (ad == pa) & np.isfinite(pos)) if pn else []
        if not len(hit):
            continue
        k = int(hit[np.argmin(np.abs(pos[hit] - float(r["parent_mz"])))])
        was = " ".join(x for x in (_txt_of(r["neutral_formula"]), _txt_of(r["adduct"])) if x)
        lines.setdefault(k, []).append(f"{_txt_of(r['label'])} {float(r['mz']):.4f} (area x{float(r['rho_area']):.2f} "
                                       f"of predicted, {int(r['n_both'])} spectra; was {was})")
    for k, v in lines.items():
        out.iloc[k, out.columns.get_loc(SAT_LINES_COLUMN)] = "; ".join(v)
    return out


# --------------------------------------------------------------------------- ringing flags on isotope lines
#: cleanup.flag_ringing_artifacts marks an unexplained peak within RING_DMZ of a >= RING_FACTOR x brighter,
#: >= MIN_RING_PARENT cps peak as an artifact: one spectrum cannot tell a ringing lobe from a real line there
#: (its own docstring). The batch series can: a lobe keeps a constant ratio to its ringing parent
#: (timeseries.flag_sidelobe_channels' test), an isotope line to its own ion. On an NH4+ composite of a 2026
#: chamber campaign the flag sat on 538 predicted isotope lines of committed readings (M+2 lines 9-12 mDa under a
#: +H2 homologue's M0); with the predicted positions shifted 5 mDa, 243 -- and the test below releases 202 of
#: the first and none of the second.
RING_LINE_CV_MAX = 0.30      # the line's ratio to the reading's M0 over the series: cv at most this ...
RING_LINE_CV_K = 0.7         # ... and at most this x its cv against the ringing parent
RING_LINE_LOCK_CV = 0.08     # a cv against the parent under this is locked to it (timeseries.SIDELOBE_CV)
RING_LINE_BAND = (0.5, 2.0)  # the median ratio within this x the line's predicted share
RING_LINE_MIN_N = 20         # spectra holding the line, the M0 and the parent (timeseries.SIDELOBE_MIN_PAIRS)
RING_LINE_ATTACH = (0.3, 3.5)    # the file's own line height against its prediction (the envelope sweep's band)
RING_LINE_TOL_DA = 8e-4      # the line's series window (half-width); the M0 and the parent take TRACE_TOL_DA
RING_TRACE_TOL_DA = 1.2e-3


def release_ringing_lines(ledgers: dict, ts_peaks: pd.DataFrame | None, resolution, *,
                          purity: float = ISO.LABEL_PURITY_15N, log=print) -> tuple[set, dict]:
    """Release FT-ringing artifacts that are a committed reading's isotope line (in place).

    In every per-file ledger, an `artifact` row carrying cleanup's ringing label that sits on a predicted line
    of a committed M0 of the same file -- the evidence scale's line model (`levels.lines.cand_lines`), within
    max(1 mDa, 2 ppm), at RING_LINE_ATTACH x the predicted height -- is judged over the batch series against
    that M0 and against its ringing parent (the brightest peak of the file within cleanup.RING_DMZ). It becomes
    the M0's iso_child (`ledger.attach_isotopologue`, its label the line's) when, over >= RING_LINE_MIN_N
    spectra holding all three, it is not locked to the parent (cv >= RING_LINE_LOCK_CV), its ratio to the M0
    has cv <= RING_LINE_CV_MAX and <= RING_LINE_CV_K x its cv against the parent, and the median of that ratio
    is RING_LINE_BAND x the predicted share. Anything else stays an artifact. Without a series or a width
    model nothing runs. Returns (the sids whose ledger changed, a summary)."""
    from peaky.assignment import cleanup as CL
    from peaky.assignment import ledger as L
    from peaky.assignment.levels import lines as LN
    from peaky.assignment.levels import space as SP
    summ = {"ran": False, "checked": 0, "released": 0, "by_label": {}, "files": {}}
    if not ledgers or ts_peaks is None or not len(ts_peaks) or resolution is None \
            or not {"mz", "sample_item_id"} <= set(ts_peaks.columns):
        return set(), summ
    vcol = "area" if "area" in ts_peaks.columns and ts_peaks["area"].notna().mean() > 0.9 else "height"
    if vcol not in ts_peaks.columns:
        return set(), summ
    ts = ts_peaks[["sample_item_id", "mz", vcol]].dropna().sort_values("mz", kind="mergesort")
    tmz = ts["mz"].to_numpy(dtype=float)
    cache: dict = {}

    def trace(mz: float, tol: float) -> pd.Series:
        key = (round(mz, 4), tol)
        if key not in cache:
            i0, i1 = np.searchsorted(tmz, [mz - tol, mz + tol])
            cache[key] = ts.iloc[i0:i1].groupby("sample_item_id")[vcol].max()
        return cache[key]

    summ["ran"] = True
    changed = set()
    for sid, led in ledgers.items():
        if led is None or not len(led) or "commentary" not in led.columns:
            continue
        art = led[(led["role"] == L.ROLE_ARTIFACT) & led["commentary"].fillna("").astype(str).str.startswith(CL.RING_LABEL)]
        if not len(art):
            continue
        m0 = led[(led["role"] == L.ROLE_M0) & led["neutral_formula"].notna() & led["adduct"].notna()]
        preds = []
        for r in m0.itertuples(index=False):
            try:
                cnt = SP.ion_counts_of(str(r.neutral_formula), str(r.adduct))
                lines = LN.cand_lines(cnt, resolution.fwhm(float(r.mz)), 0.0, purity) if cnt else []
            except Exception:  # noqa: BLE001 -- a reading the line model cannot read has no line here
                continue
            for ln in lines:
                if ln.get("mode") == "reagent14N" or ln["d"] <= 0.5 or ln["ratio"] <= 0:
                    continue
                preds.append((float(r.mz) + ln["d"], float(r.height) * ln["ratio"], ln["label"], r.peak_id,
                              float(r.mz), float(ln["ratio"]), f"{r.neutral_formula} {r.adduct}"))
        if not preds:
            continue
        preds.sort()
        pm = np.array([p[0] for p in preds])
        pk = led.dropna(subset=["mz"]).sort_values("mz", kind="mergesort")
        pk_mz, pk_h = pk["mz"].to_numpy(dtype=float), pk["height"].to_numpy(dtype=float)
        for a in art.itertuples(index=False):
            amz, ah = float(a.mz), float(a.height)
            tol = max(1e-3, 2e-6 * amz)
            i = int(np.searchsorted(pm, amz))
            best = None
            for j in (i - 1, i):
                if 0 <= j < len(preds) and abs(pm[j] - amz) <= tol and preds[j][1] > 0 \
                        and RING_LINE_ATTACH[0] <= ah / preds[j][1] <= RING_LINE_ATTACH[1]:
                    if best is None or abs(pm[j] - amz) < abs(pm[best] - amz):
                        best = j
            if best is None:
                continue
            _p_mz, _p_h, lab, ppid, m0mz, ratio, who = preds[best]
            j0, j1 = np.searchsorted(pk_mz, [amz - CL.RING_DMZ, amz + CL.RING_DMZ])
            near = [(pk_h[q], pk_mz[q]) for q in range(j0, j1) if abs(pk_mz[q] - amz) > 1e-4]
            if not near:
                continue
            src = max(near)[1]
            summ["checked"] += 1
            tl, t0, tp = trace(amz, RING_LINE_TOL_DA), trace(m0mz, RING_TRACE_TOL_DA), trace(src, RING_TRACE_TOL_DA)
            k = tl.index.intersection(t0.index).intersection(tp.index)
            if len(k) < RING_LINE_MIN_N:
                continue
            ri, rp_ = (tl[k] / t0[k]).replace([np.inf, -np.inf], np.nan).dropna(), \
                (tl[k] / tp[k]).replace([np.inf, -np.inf], np.nan).dropna()
            if len(ri) < RING_LINE_MIN_N or len(rp_) < RING_LINE_MIN_N or ri.mean() <= 0 or rp_.mean() <= 0:
                continue
            cv_i, cv_p = float(ri.std() / ri.mean()), float(rp_.std() / rp_.mean())
            rel = float(ri.median() / ratio)
            if not (cv_p >= RING_LINE_LOCK_CV and cv_i <= RING_LINE_CV_MAX and cv_i <= RING_LINE_CV_K * cv_p
                    and RING_LINE_BAND[0] <= rel <= RING_LINE_BAND[1]):
                continue
            L.attach_isotopologue(led, a.peak_id, ppid, iso_label=lab)
            ci = led.index[led["peak_id"] == a.peak_id][0]
            led.at[ci, "commentary"] = (
                f"released from the ringing flag ({str(a.commentary)[:60]}...): the {lab} line of {who} -- "
                f"over {len(k)} spectra its ratio to the M0 has cv {cv_i:.2f} at {rel:.2f}x the predicted share, "
                f"against cv {cv_p:.2f} to the ringing parent {src:.4f}")
            changed.add(sid)
            summ["released"] += 1
            summ["by_label"][lab] = summ["by_label"].get(lab, 0) + 1
            summ["files"][sid] = summ["files"].get(sid, 0) + 1
    if summ["checked"]:
        log(f"[iso_checks] ringing flags on isotope lines: {summ['released']} of {summ['checked']} released to "
            f"their reading over the batch series ({summ['by_label']})")
    return changed, summ
