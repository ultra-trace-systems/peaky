"""Reagent-ion library + labeler.

In chemical-ionization MS the reagent anion (Br-, I-, NO3-, ...) forms bright
cluster ions that are NOT sample chemistry: bare R_n clusters and R.(neutral)
clusters (water, HNO3, small acids). These otherwise land in 'unexplained' and
dominate the residual by signal. This module enumerates the cluster m/z (with
halogen isotopologue combinations) and labels matching ledger peaks as reagent.

It is keyed on the reagent detected from the sample's adducts (see
`reagent_for_adducts` -> `build_library`), so a Br-CIMS run gets the Br_n /
Br.(acid) library and an I-CIMS run gets the I_n library. The keys are:

  * "Br" / "Cl" / "I"   halide anion clusters (all isotopologue combinations)
  * "urea"              the protonated uronium/urea cluster series [R_n+H]+
  * "propylamine"       the protonated n-propylamine cluster series [R_n+H]+
  * "EasyIC"            the fluoranthene charge-transfer reagent
  * "ammonium15N"       (_AMMONIUM_15N_KEY) the 15N-labelled ammonium source:
                        [(^NH3)n+H]+ up to n=4, their water clusters up to k=3,
                        and the bare monomer's ~2 % 14N impurity twin
  * "LUMO_neg"        (LUMO_NEG_KEY) the fluoranthene source in NEGATIVE
                        polarity: a MEASURED table of the source's own anions
                        (data/source_ions/lumo_neg.csv), not an enumeration
"""
from __future__ import annotations

import functools
import itertools
import re

import numpy as np
import pandas as pd

from peaky.chem import chemistry as C
from peaky.assignment import ledger as L

__version__ = "0.6.0"  # 0.6.0: the LUMO_neg key -- a measured source-ion table (read_source_table validates it, line by line: real file lines, one trailing "-", mass-less elements only in "metal oxide" and only the electrode metals, stored m/z within 5 ppm of the formula, labels unique up to case and whitespace), labelled at LIBRARY_PPM_CAP 3 ppm and never onto a PROTECTED_ANALYTE_IONS peak (label_reagents / reclaim_reagent_clusters / strip_reagent_cluster_rows); predictable_isotopes: no satellites for a metal-oxide row

# isotope masses for the reagent halogens (light, heavy, heavy abundance)
_HALOGEN_ISO = {
    "Br": [(78.9183371, "79Br"), (80.9162906, "81Br")],
    "Cl": [(34.96885268, "35Cl"), (36.96590259, "37Cl")],
    "I":  [(126.9044719, "127I")],
}
_M_E = C.M_E

# small neutrals that cluster onto the reagent anion. ONLY genuine reagent /
# background species belong here -- water and the hydrogen halide the reagent
# itself sheds (HBr for Br-CIMS, HI for I-CIMS: resolved per reagent in
# build_library, so an iodide library no longer carries phantom [In+HBr]-
# entries). Organic acids (HCOOH/CH3COOH/pyruvic/pinic/...) were REMOVED
# 2026-06-12: a [Br1+acid]- ion IS [acid+Br]- = the primary [M+Br]- ANALYTE
# channel, so the labeler was stealing real ambient-acid analytes (formic
# acid's 232k-cps line among them) and burying them as "reagent". They are now
# left for the assignment passes, exactly like the HNO3/HNO2 ruling.
_CLUSTER_NEUTRALS = {
    "H2O": "H2O",
    # HF clusters onto bromide as [Br+HF]- = BrHF- (m/z 98.925). HF is a
    # background/contaminant volatile (released by the fluorinated instrument
    # background, abundant in this source), not an analyte -- it was the only
    # clean ID among the variable-unassigned residual (time-series v47, -0.14 ppm),
    # so it belongs in the inorganic/halogen background-cluster list, not as an
    # organic. Extra Br_n.HF entries are harmless (labeled only if present).
    "HF": "HF",
}


# Iodine-source poly-iodide background clusters. Learned from the
# 2026-07-21 iodide batch (docs/REAGENTS.md): besides the bare In⁻ ladder and the
# IOₓ⁻ oxides (both generated below), an iodide source throws bright + time-STABLE
# pure-iodine-oxide clusters I₂O⁻ (269.80, ~2M cps) and I₃O⁻ (396.71). These are
# source background, so they are LABELLED (immovable) rather than left in the
# residual or mis-read as exotic organoiodines (I is off the neutral grid).
# HOI₂⁻ and I₂NO₂⁻ are deliberately NOT here: they are the [M+I]- analyte reading
# of HOI / INO₂ (time-VARYING ambient reactive-iodine species, 55x/2.3x over the
# 2026-07-21 batch) -- pass-0 `reactive_iodine` known species, the same ruling as
# the reagent-acid clusters below. ⚠ CAVEAT (mirror of the I₃⁻/ambient-I₂ blind
# spot): I₂O⁻ is composition-identical to [IO+I]-, so a locked I₂O⁻ hides any
# ambient IO radical -- a campaign targeting IO must check I₂O⁻/I₂⁻ ratio drift
# before trusting this label. Iodine-specific -- generated only for
# reagent == "I". Formula = the ION composition (anion: +1 electron added by
# build_library, so the dict here is the neutral atom count).
_IODINE_BACKGROUND: dict[str, dict[str, int]] = {
    "[I2O]-": {"I": 2, "O": 1},
    "[I3O]-": {"I": 3, "O": 1},
}


# Positive-mode reagent ions: a protonated-reagent cluster series [R_n + H]+.
# Keyed like the halogen library but the cluster is a CATION (lose an electron),
# the repeat unit is a molecular neutral (urea CH4N2O), and there is no isotope
# branching (C/H/N/O reagents have no bright heavy-isotope cluster the way Br
# does). Used by urea-CIMS (uronium): [urea_n+H]+ at 61.04 / 121.07 / 181.10 /
# 241.14 ... are the dominant reagent ions and otherwise dominate 'unexplained'.
_POSITIVE_REAGENTS = {
    "urea": "CH4N2O",
    # amine CIMS: C3H10N+ (60.0808) and the proton-bound dimer (C3H9N)2H+
    # (119.1543). The n=1 ion is also [M+H]+ of any C3H9N amine (trimethylamine,
    # isopropylamine); in this source it is the reagent.
    "propylamine": "C3H9N",
}
# reagents whose multimers also carry ambient NH4+ ([R_n+NH4]+, n >= 2); see
# _build_positive_library. Only urea: nothing measured says an amine source
# makes them.
_NH4_MULTIMER_REAGENTS = ("urea",)


# EasyIC⁺ source ions -- the Orbitrap's internal-calibration (EASY-IC)
# fluoranthene cation beam used as a LOW-PRESSURE charge-transfer reagent
# (2026 EasyIC+ acquisition batches). Three ion classes, all pure source -- no
# analyte atoms -- so they must be LABELLED, not left red in the residual:
#   * the fluoranthene ladder: C16H10+. itself (202.0776, the reagent ion;
#     server 'test compound'), its H-loss fragment C16H9+, protonated C16H11+
#     and the dimer cation (C32H20+., in-window only for mz40-500);
#   * the air-plasma cations the discharge throws: N3+ (42.0087) and NO2+
#     (45.9924) are the bright in-window pair (both server-matched on the
#     2026-02-26 mz40-500 batch); NO+/O2+. sit below a 40 Da window start but
#     are kept for wider windows;
#   * urea CROSSOVER: the instrument alternates with the uronium source, and
#     [urea_n+H]+ (61.0396 / 121.0720) DOMINATE the mz40-160 EasyIC batches --
#     the urea positive library is merged in so they read as source ions, not
#     analytes. Formula dicts here are the NEUTRAL composition; build adds the
#     cation charge (lose an electron).
#
# WHAT IS DELIBERATELY *NOT* HERE (2026-09-22 certified-mixture audit). The run
# showed two bright families that are demonstrably NOT the sample -- flat to
# within 0.93-1.07 across a step that moved every analyte 100x:
#   * a PAH ladder bracketing the calibrant (C13H8, C14H10, C14H12, C15H8,
#     C15H10, C15H12 below 202.0777; C17H14, C17H16, C17H14O2 above), which reads
#     like the coal-tar PAH impurities of a fluoranthene charge; and
#   * a low-mass C/N/O family (C2N2O at 207 kcps, C2HN3, C2H3N3, C2H2N2, C3H2N2).
# Neither goes in this library, because a reagent label is permanent and these
# compositions are real analytes elsewhere: anthracene/phenanthrene C14H10 is a
# primary target of any combustion or urban-air run, and the nitriles likewise.
# Labelling them here would lock those analytes away exactly as a reagent label on
# the iodine oxides would have locked away iodic acid (the HIO3 ruling). What
# identifies them is not composition but BEHAVIOUR, so the time series labels them
# instead (`ts_disposition` = `background:flat`, batch/timeseries.apply_timeseries).
# The label never tiers them, and in a run where they actually vary it no longer
# reads background.
# Only ions that can never be an analyte are listed below.
_EASYIC_SOURCE_IONS: dict[str, dict[str, int]] = {
    "[C16H10]+. (fluoranthene)": {"C": 16, "H": 10},
    "[C16H10-H]+ (fluoranthene fragment)": {"C": 16, "H": 9},
    "[C16H10+H]+ (fluoranthene)": {"C": 16, "H": 11},
    "[(C16H10)2]+. (fluoranthene dimer)": {"C": 32, "H": 20},
    # PAH acetylene-loss fragments of the calibrant ion. Sequential -C2H2 (with
    # -H) is the canonical PAH cation fragmentation, so these ARE derivable from
    # the reagent rather than guessed: C14H8+. @176.0621 is present and flat
    # (cv_norm 0.13 against 1.1-3.8 for every certified analyte) on the
    # 2026-09-22 run. Unlike the H-RICHER ladder above them, a fragment cannot
    # gain hydrogen, which is what makes this subset attributable.
    "[C16H10-C2H2]+. (fluoranthene fragment)": {"C": 14, "H": 8},
    "[C16H10-2xC2H2]+. (fluoranthene fragment)": {"C": 12, "H": 6},
    "[N3]+ (air plasma)": {"N": 3},
    "[NO2]+ (air plasma)": {"N": 1, "O": 2},
    "[NO]+ (air plasma)": {"N": 1, "O": 1},
    "[O2]+. (air plasma)": {"O": 2},
    # carbon-free air-plasma cations completing the set the 2026-09-21 low-mass
    # file (acquired 17.28-199.96) put in range. N2+. is the discharge's primary
    # ion; NO+ above it is the one every analyte depletes, i.e. the actual
    # reagent (N3+ only falls for ethanol).
    "[N2]+. (air plasma)": {"N": 2},
    "[N4]+. (air plasma)": {"N": 4},
    # HYDRONIUM + its water clusters. Pure source (no analyte atoms) and now in
    # range for the m/z 17-250 acquisitions. On the 2026-09-21 file H3O+ (19.018)
    # and (H2O)2H+ (37.028) are present while (H2O)3H+ (55.039) and (H2O)4H+
    # (73.050) are EXACTLY zero -- the source is dry, which is why the baseline
    # runs on charge transfer and hydride abstraction instead of proton transfer.
    # The larger members are listed so a wet source is labelled too, not because
    # they were seen.
    "[H3O]+ (hydronium)": {"H": 3, "O": 1},
    "[(H2O)2+H]+ (water cluster)": {"H": 5, "O": 2},
    "[(H2O)3+H]+ (water cluster)": {"H": 7, "O": 3},
    "[(H2O)4+H]+ (water cluster)": {"H": 9, "O": 4},
}


def _build_easyic_library() -> list[tuple[str, float, str]]:
    """[(label, ion_mz, ion_formula)] for the EasyIC⁺ source ions + the urea
    crossover series (see _EASYIC_SOURCE_IONS)."""
    out = [(label, C.neutral_mass(d) - _M_E, C.format_formula(d) + "+")
           for label, d in _EASYIC_SOURCE_IONS.items()]
    out.extend(_build_positive_library("urea"))
    return out


def _proton() -> float:
    return C.M["H"] - _M_E   # H+ = proton (one H atom minus its electron)


# The fluoranthene source in NEGATIVE polarity (profiles.LUMO_NEG): the reagent
# ion is the radical anion C16H10-. (202.0788). Unlike every library above, this
# one is not enumerated from a reagent unit: the source makes hundreds of its own
# anions, and only a measurement says which. The table
# (data/source_ions/lumo_neg.csv; columns family, label, ion_formula, mz = the
# calculated ion m/z, electron included) was built from a December 2026 room-air
# run on an Orbitrap with the low-pressure fluoranthene source (739 files over
# 27 h) plus a 5-minute nitrogen-overflow test. ADMISSION RULE: an ion is listed
# when it was picked in >= 97 % of the files, its hourly medians stayed within
# x1.3 over the run, and its composition matches within 1 ppm. An N-rich
# composition that an ordinary CHO / CHNO formula also matches (N7 = CH6O5 is a
# true mass identity) was left out unless its 15N line confirmed the N count.
# Four families, 311 ions:
#   * reagent      fluoranthene-. itself and 57 ions made from it (H loss, +N,
#                  +O, +CN from the plasma; C16H10N- at 22 % of the reagent ion);
#   * discharge    175 N-rich, H-poor C/N/O anions (C2H2N4-., C2N3- dicyanamide,
#                  C3N2O-. ...): 45 % of the summed signal, steady to a few
#                  percent, still there in pure nitrogen;
#   * metal oxide  73 lines of the electrode metals' oxide anions (Cr, Fe, Ni,
#                  Mo, W, Mn, Cu), every isotopologue above 1 % a row of its own
#                  (the label carries the isotope, the formula does not: the
#                  halide-library convention);
#   * air plasma   O3-., CO3-., HCO3-, NO2-, CNO-. NO2- and HCO3- are plasma-made
#                  here (the positive profile lists NO2+ the same way; the
#                  nitrate batch library lists HCO3-), so on this source they are
#                  not read as HNO2 / H2CO3.
# Built from ONE instrument's room-air run: almost no sample ions were there to
# show what a real neighbour of a library ion looks like on another source.
LUMO_NEG_KEY = "LUMO_neg"
_LUMO_NEG_TABLE = ("source_ions", "lumo_neg.csv")
LUMO_NEG_FAMILIES = ("reagent", "discharge", "metal oxide", "air plasma")

#: label tolerance cap (ppm) per library key. assign.run labels at 12 ppm, which
#: is a reagent-cluster window for a handful of halide / urea masses; around 311
#: measured source ions on an Orbitrap it would take real neighbours too (the
#: room-air file holds peaks 7-12 ppm beside 15 of the library ions). The table
#: was admitted at 1 ppm and every library ion sat within -1.5..+2.1 ppm of its
#: peak in that run, so 3 ppm keeps the labels and leaves the neighbours.
#: The cap and the protected-ion guard below apply in label_reagents,
#: reclaim_reagent_clusters and strip_reagent_cluster_rows ONLY. The reagent
#: EXCLUSIONS read build_library at their own tolerance: the calibration core
#: (calpool.core_rows at REAGENT_PPM 12 ppm, fed by the batch pool and
#: calfile._reagent_masses) and the HC0 table (halclusters.reagent_line_mz, 2.5
#: ppm / 0.3 mDa). They leave a line out of a fit, never label it; no protected
#: ion lies within 12 ppm of a library row.
LIBRARY_PPM_CAP = {LUMO_NEG_KEY: 3.0}

#: analyte ions a library must never label as source (m/z, ion name). A peak
#: that sits closer to one of these than to the library entry stays unlabelled,
#: whatever the tolerance (`_protected_wins`). For the negative fluoranthene
#: source: the sample-side ions of the room-air run and the common negative-mode
#: acids / halides / fluorinated ions. NO2- and HCO3- are deliberately NOT here
#: (plasma-made on this source, see above).
PROTECTED_ANALYTE_IONS = {
    LUMO_NEG_KEY: (
        (61.98837, "NO3-"), (63.96245, "SO2-."), (79.95736, "SO3-."),
        (78.91889, "79Br-"), (80.91684, "81Br-"), (34.96940, "35Cl-"), (126.90502, "I-"),
        (44.99820, "formate"), (59.01385, "acetate"), (89.02442, "lactate"),
        (112.98559, "TFA"), (145.96304, "SF6-."), (126.96409, "SF5-"), (144.96473, "PF6-"),
        (184.98432, "C3F7O-"), (390.27756, "C24H38O4-. (DEHP)"),
        (236.08430, "C16H12O2-."), (250.09995, "C17H14O2-."),
    ),
}


def predictable_isotopes(ion_formula) -> bool:
    """True when every element of ``ion_formula`` is in peaky's element table
    (chemistry.M), so its isotope lines can be predicted. A metal-oxide source
    ion (CrO3-) is not: predicted from its O atoms alone it would show an 18O
    line 6 ppm from the 54Cr isotopologue the library lists as its own row."""
    try:
        d = C.parse_formula(str(ion_formula).rstrip("+-"))
    except Exception:  # noqa: BLE001 -- an unreadable formula predicts nothing
        return False
    return bool(d) and all(el in C.M for el in d)


class BadSourceRowError(ValueError):
    """A measured source-ion table row peaky cannot read (`read_source_table`)."""


#: an anion's formula: element symbols with optional counts, then exactly one "-"
_ION_FORMULA_RE = re.compile(r"((?:[A-Z][a-z]?\d*)+)-")

#: the only family whose rows may carry an element peaky has no mass for, and the
#: only such elements: the source's electrode metals (the label carries the isotope)
MASSLESS_FAMILY = "metal oxide"
MASSLESS_ELEMENTS = frozenset({"Cr", "Fe", "Ni", "Mo", "W", "Mn", "Cu"})

#: largest stored-vs-computed m/z difference (ppm) on a row whose mass is
#: recomputed: the file stores five decimals (<= 0.12 ppm rounding at m/z 40)
SOURCE_MZ_PPM_TOL = 5.0


def read_source_table(path, *, families=None) -> tuple[dict, ...]:
    """Read and VALIDATE a measured source-ion table (columns family, label,
    ion_formula, mz): one dict per row. The m/z of a row whose elements peaky
    knows is recomputed from its formula and must agree with the stored one (when
    the row stores one) within SOURCE_MZ_PPM_TOL; a metal-oxide row whose metal
    peaky has no mass for (MASSLESS_ELEMENTS, in family MASSLESS_FAMILY only)
    keeps the file's value, the only mass it has (its isotope is in the label).
    Fails loudly, naming the real file line, on: an empty or unparsable formula,
    or one that does not end in exactly one "-"; an element without a mass
    outside that family and set; a non-numeric m/z, or a missing one where it
    cannot be recomputed; a stored m/z off its formula; an empty label, or one
    that repeats another up to case and surrounding whitespace; and a family
    outside ``families`` (default LUMO_NEG_FAMILIES). A silently skipped or
    mis-read row would label the wrong peak as source."""
    import csv

    families = tuple(LUMO_NEG_FAMILIES if families is None else families)
    out, seen = [], {}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in ("family", "label", "ion_formula", "mz") if c not in (reader.fieldnames or ())]
        if missing:
            raise BadSourceRowError(f"{path}: missing column(s) {', '.join(missing)}")
        for r in reader:
            line = reader.line_num                     # the row's last physical line in the file
            where = f"{path} line {line}"
            fam, label, f = (str(r.get(k) or "").strip() for k in ("family", "label", "ion_formula"))
            raw_mz = str(r.get("mz") or "").strip()
            if fam not in families:
                raise BadSourceRowError(f"{where}: unknown family {fam!r} (one of {', '.join(families)})")
            if not label:
                raise BadSourceRowError(f"{where}: empty label")
            key = label.casefold()
            if key in seen:
                raise BadSourceRowError(f"{where}: duplicate label {label!r} (first on line {seen[key]})")
            seen[key] = line
            m = _ION_FORMULA_RE.fullmatch(f)
            d = C.parse_formula(m.group(1)) if m else None
            if not d:
                raise BadSourceRowError(f"{where}: empty or unparsable ion formula {f!r} "
                                        "(element symbols and counts, then exactly one '-')")
            unknown = sorted(el for el in d if el not in C.M)
            if unknown and (fam != MASSLESS_FAMILY or not set(unknown) <= MASSLESS_ELEMENTS):
                raise BadSourceRowError(
                    f"{where}: element(s) {', '.join(unknown)} in {f!r} have no mass; only family "
                    f"{MASSLESS_FAMILY!r} may carry one, and only {', '.join(sorted(MASSLESS_ELEMENTS))}")
            try:
                stored = float(raw_mz) if raw_mz or unknown else None
            except ValueError:
                stored = float("nan")
            if stored is not None and (not np.isfinite(stored) or stored <= 0):
                raise BadSourceRowError(f"{where}: missing or non-numeric m/z {raw_mz!r} on {f!r}"
                                        + (", whose mass cannot be recomputed from its formula" if unknown else ""))
            if unknown:
                mz = stored
            else:
                mz = C.neutral_mass(d) + _M_E
                ppm = (stored - mz) / mz * 1e6 if stored is not None else 0.0
                if abs(ppm) > SOURCE_MZ_PPM_TOL:
                    raise BadSourceRowError(f"{where}: stored m/z {raw_mz} is {ppm:+.1f} ppm off the "
                                            f"formula mass {mz:.5f} of {f!r}")
            out.append({"family": fam, "label": label, "ion_formula": f, "mz": float(mz)})
    return tuple(out)


@functools.lru_cache(maxsize=1)
def lumo_neg_table() -> tuple[dict, ...]:
    """The measured source-ion table of the negative fluoranthene source, one
    dict per row (family, label, ion_formula, mz), read and validated by
    `read_source_table`."""
    from peaky.paths import pkg_data
    return read_source_table(pkg_data(*_LUMO_NEG_TABLE))


def _build_lumo_neg_library() -> list[tuple[str, float, str]]:
    """[(label, ion_mz, ion_formula)] of the negative fluoranthene source's ions."""
    return [(e["label"], e["mz"], e["ion_formula"]) for e in lumo_neg_table()]


def _label_ppm(reagent: str, ppm: float) -> float:
    """The tolerance a library labels at: the caller's, capped per key (LIBRARY_PPM_CAP)."""
    cap = LIBRARY_PPM_CAP.get(reagent)
    return min(float(ppm), cap) if cap is not None else float(ppm)


def _protected_wins(reagent: str, mz: float, entry_mz: float) -> bool:
    """True when a peak at ``mz`` sits closer to a protected analyte ion of this
    library (PROTECTED_ANALYTE_IONS) than to the library entry ``entry_mz``: the
    entry must not label it."""
    d = abs(mz - entry_mz)
    return any(abs(mz - p) < d for p, _ in PROTECTED_ANALYTE_IONS.get(reagent, ()))


# ¹⁵N-labelled ammonium source ('^NH4+' ionisation mode). The reagent ions are
# the protonated ¹⁵N-ammonia clusters and their hydrates:
#   [(^NH3)n+H]+   19.031 / 37.054 / 55.078 / 73.101
#   [^NH4+(H2O)k]+ 37.041 / 55.052 / 73.063  and the mixed (^NH3)2H+·H2O 55.065,
#   (^NH3)2H+·(H2O)2 73.076, (^NH3)3H+·H2O 73.088
# plus the ¹⁴N impurity twin of the bare monomer (18.034). On the 2026-09-10
# exploratory file (m/z 40-600) NONE of the in-window members (55.05-
# 55.08, 73.06-73.10) is present above 1 kcps -- the reagent lives below the
# window start -- so this library matters for wider windows only; it is kept so
# the labeler is complete, not because those peaks dominate the residual.
_AMMONIUM_15N_KEY = "ammonium15N"


def _build_ammonium_library(*, max_n: int = 4, max_water: int = 3
                            ) -> list[tuple[str, float, str]]:
    """[(label, ion_mz, ion_formula)] for the ¹⁵N-ammonia reagent-cluster ions
    (see _AMMONIUM_15N_KEY). Cations: lose an electron."""
    out: list[tuple[str, float, str]] = []
    for n in range(1, max_n + 1):          # ^NH3 units, built inline as `d` below
        for k in range(0, max_water + 1):
            if n + k > max_n:                      # cluster size cap (n ammonia + k water)
                continue
            d = {"^N": n, "H": 3 * n + 1 + 2 * k, "O": k}
            mz = C.neutral_mass(d) - _M_E
            water = f"+{k}xH2O" if k else ""
            out.append((f"[(^NH3){n}+H{water}]+", mz, C.format_formula(d) + "+"))
    # the ¹⁴N impurity twin of the bare reagent ion (~2 % of ^NH4+)
    out.append(("[NH4]+ (14N impurity)", C.neutral_mass({"N": 1, "H": 4}) - _M_E,
                "H4N+"))
    # reagent-DERIVED source clusters: CO / CO2 on the bare ion and on the
    # ammonia dimer. (^NH3)2H+·CO at 65.0494 (= 15N-formamide·^NH4+, the same
    # composition) was the 5th brightest sub-80 ion of the 2026-09-10 file; it
    # carries TWO 15N so it cannot be an ambient analyte. The others are listed
    # so the labeler is complete (they match only if present, ±15 ppm).
    # ... and KETENE: 15N-acetamide forms in the source (ketene/acetyl + ^NH3).
    # Proof on the 2026-09-10 file: 15N-acetamide.^NH4+ (79.065, doubly labelled,
    # impossible for an ambient neutral) / 15N-acetamide.H+ (61.041) = 0.18,
    # equal to the ambient 14N acetamide's adduct/protonated ratio 78.068/60.044 =
    # 0.21 -- so 61.041 is the protonated reagent-made amide, not ketene.^NH4+
    # (the same composition). Both are labelled here, never assigned.
    for n in (1, 2):
        for name, add in (("CO", {"C": 1, "O": 1}), ("CO2", {"C": 1, "O": 2}),
                          ("C2H2O", {"C": 2, "H": 2, "O": 1})):
            d = {"^N": n, "H": 3 * n + 1 + add.get("H", 0), "C": add["C"], "O": add["O"]}
            out.append((f"[(^NH3){n}+H+{name}]+ (reagent-derived)",
                        C.neutral_mass(d) - _M_E, C.format_formula(d) + "+"))
    # uronium CROSSOVER: the source alternates with the urea module and
    # [urea+H]+ (61.040, 23 kcps on the 2026-09-10 file) survives the switch --
    # the EasyIC precedent; merged so it reads as a source ion, not an analyte.
    out.extend(_build_positive_library("urea"))
    return out


def _build_positive_library(reagent: str, *, max_n: int = 6
                            ) -> list[tuple[str, float, str]]:
    """[(label, ion_mz, ion_formula)] for the protonated-reagent cluster series,
    n = 1..max_n:

      * [R_n + H]+   -- the bare protonated cluster (61.04 / 121.07 / ...);
      * [R_n + NH4]+ for n >= 2, urea only (_NH4_MULTIMER_REAGENTS) -- a urea
        MULTIMER charged by ambient ammonia; an
        ion-source cluster. (The n=1 case [urea+NH4]+ == [NH3+(urea)H]+ at 78.07 is
        NOT here: it is ammonia measured via its single urea adduct -- the same ion,
        but the meaningful neutral is the AMBIENT NH3 analyte, so it is registered
        as a pass-0 known species, not stolen as reagent.)

    The ion has the elemental composition R_n + (H or NH4) and charge +1 (an
    electron removed)."""
    unit = _POSITIVE_REAGENTS.get(reagent)
    if unit is None:
        return []
    unit_cnt = C.parse_formula(unit)
    out: list[tuple[str, float, str]] = []
    for n in range(1, max_n + 1):
        base = {el: c * n for el, c in unit_cnt.items()}
        # [R_n + H]+
        dH = dict(base); dH["H"] = dH.get("H", 0) + 1
        out.append((f"[({unit}){n}+H]+", C.neutral_mass(dH) - _M_E,
                    C.format_formula(dH) + "+"))
        # [R_n + NH4]+ for n>=2 (ammonia on a urea multimer = ion-source cluster);
        # n=1 is the ambient-NH3 analyte (pass-0 known species), left off here.
        if n >= 2 and reagent in _NH4_MULTIMER_REAGENTS:
            dN = dict(base); dN["N"] = dN.get("N", 0) + 1; dN["H"] = dN.get("H", 0) + 4
            out.append((f"[({unit}){n}+NH4]+", C.neutral_mass(dN) - _M_E,
                        C.format_formula(dN) + "+"))
    return out


def build_library(reagent: str = "Br", *, max_n: int = 4, max_neutral: int = 1
                  ) -> list[tuple[str, float, str]]:
    """Return [(label, ion_mz, ion_formula)] for the reagent's cluster ions.

    Negative-mode halide reagents (Br/Cl/I):
      * bare R_n^-  (odd n = closed-shell anion R-, R3-, R5-; even n = radical
        anion R2-., R4-. -- e.g. the di-bromide Br2-. the user registered on
        the server 2026-06-12)
      * R_n^- . (neutral)_k  for the reagent/background neutral list
      * the reagent-oxide anions RO-/RO2-/RO3-
    All halogen isotopologue combinations are enumerated.

    Positive-mode molecular reagents (urea, propylamine):
      * the protonated cluster series [R_n + H]+ (see _build_positive_library).

    The ion_formula is the elemental composition of the ion -- a reagent cluster
    has a KNOWN formula, so it must be recorded as an assignment, not left blank:
    known formula -> assigned, regardless of whether the species is an analyte or
    an ion-source cluster (it's just a different class)."""
    if reagent == "EasyIC":
        return _build_easyic_library()
    if reagent == LUMO_NEG_KEY:
        return _build_lumo_neg_library()
    if reagent == _AMMONIUM_15N_KEY:
        return _build_ammonium_library()
    if reagent in _POSITIVE_REAGENTS:
        return _build_positive_library(reagent)
    if reagent not in _HALOGEN_ISO:
        return []
    isos = _HALOGEN_ISO[reagent]
    out: list[tuple[str, float, str]] = []

    # bare R_n clusters (charge -1) for n = 1..max_n. Both parities are real
    # reagent ions in a halide source: odd n are closed-shell (R-, R3-), even n
    # are radical anions (R2-., R4-.). All are pure reagent -- no analyte atoms
    # -- so they must be LABELLED, not left red in the residual.
    core_masses: list[tuple[str, float, int, str]] = []   # (label, mass, n, isotopologue tag)
    for n in range(1, max_n + 1):
        f_core = C.format_formula({reagent: n}) + "-"
        for combo in itertools.combinations_with_replacement(range(len(isos)), n):
            mass = sum(isos[i][0] for i in combo) + _M_E   # anion: +1 electron
            tag = "+".join(isos[i][1] for i in combo)
            radical = "." if n % 2 == 0 else ""
            label = f"[{reagent}{n}]-{radical} ({tag})"
            out.append((label, mass, f_core))
            core_masses.append((label, mass, n, tag))

    # R_n^- . (neutral)_k clusters -- neutrals adduct onto each bare core.
    # The shed hydrogen halide is the REAGENT'S OWN (HBr / HCl / HI), not a
    # fixed HBr: [I+HI]- is the iodide analog of the Br-CIMS [Br+HBr]-.
    # The label carries the core's isotopologue tag like the bare core's does:
    # every isotopologue of one cluster shares its ion formula, and the batch
    # stamp (`timeseries.identified_rows`) tells them apart only by that tag --
    # untagged, the 79Br and 81Br lines of Br-.H2O collapsed onto one median
    # m/z (97.93) that matches neither peak, and the TOF's largest water family
    # (8 % of its signal) stayed unstamped.
    neutrals = dict(_CLUSTER_NEUTRALS)
    neutrals["H" + reagent] = "H" + reagent
    for label, core_mz, n, tag in core_masses:
        for name, formula in neutrals.items():
            nm = C.neutral_mass(formula)
            for k in range(1, max_neutral + 1):
                d = {reagent: n}
                for el, c in C.parse_formula(formula).items():
                    d[el] = d.get(el, 0) + k * c
                out.append((f"[{reagent}{n}+{k}x{name}]- ({tag})", core_mz + k * nm,
                            C.format_formula(d) + "-"))

    # reagent-halogen oxide anions RO-/RO2-/RO3- -- BOTH halogen isotopologues
    # (the 81Br twin of BrO- at 96.91 was previously dropped: only isos[0] was
    # used, so [81BrO]- never entered the library and sat in 'unexplained').
    # Br/Cl ONLY: for iodine the IOx- anions are ion-identical to the [M-H]-
    # deprotonation of the iodine OXYACIDS (IO- == [HOI-H]-, IO2- == [HIO2-H]-,
    # IO3- == [HIO3-H]- -- and iodate is the SIGNATURE of iodic acid, THE key
    # iodide-CIMS analyte for new-particle formation). Labelling them reagent
    # would lock the acids' dominant channel away from pass-0 `reactive_iodine`
    # -- the HNO3/NO3- ruling, applied to iodine oxides.
    if reagent != "I":
        for no in (1, 2, 3):
            f_ox = C.format_formula({reagent: 1, "O": no}) + "-"
            for biso_mass, biso_tag in isos:
                out.append((f"[{reagent}O{no if no > 1 else ''}]- ({biso_tag})",
                            biso_mass + no * C.M["O"] + _M_E, f_ox))

    # iodine-source poly-iodide background clusters (I₂O⁻/HOI₂⁻/I₂NO₂⁻/I₃O⁻) --
    # the bright non-ladder iodine ions this source throws. Iodine-specific.
    if reagent == "I":
        for label, d in _IODINE_BACKGROUND.items():
            out.append((label, C.neutral_mass(d) + _M_E, C.format_formula(d) + "-"))
    return out


def label_reagents(ledger: pd.DataFrame, reagent: str = "Br", *, ppm: float = 15.0,
                   only_unexplained: bool = True, lock: bool = True) -> int:
    """Mark ledger peaks matching a reagent-cluster m/z as role='reagent'.

    Reagent clusters are NOT sample chemistry, so once claimed they must be
    immovable: `lock=True` (default) LOCKS each labelled peak so a later pass with
    `claim_unexplained_only=False` (e.g. the pass-1 backbone) cannot overwrite the
    reagent label with an analyte M0 -- the bug that let the bright [urea+H]+
    (61.04) and [urea2+H]+ (121.07) reagent ions be re-read as `CHNO`/`CH4N2O`
    ammonium-adduct analytes and dominate the 'assigned' signal.

    `only_unexplained=True` skips already-committed peaks; use
    `reclaim_reagent_clusters` to DISPLACE an M0 that a pass already put on a
    reagent mass. `ppm` is capped per library (LIBRARY_PPM_CAP), and a peak
    closer to one of the library's protected analyte ions than to the entry is
    left alone (PROTECTED_ANALYTE_IONS). Returns the number of peaks labelled."""
    lib = build_library(reagent)
    if not lib:
        return 0
    ppm = _label_ppm(reagent, ppm)
    lib_sorted = sorted(lib, key=lambda x: x[1])
    masses = [t[1] for t in lib_sorted]
    import bisect
    n = 0
    for i, row in ledger.iterrows():
        if only_unexplained and row["role"] != L.ROLE_UNEXPLAINED:
            continue
        mz = row["mz"]
        tol = mz * ppm * 1e-6
        lo = bisect.bisect_left(masses, mz - tol)
        hi = bisect.bisect_right(masses, mz + tol)
        if hi > lo:
            # nearest label; record the KNOWN ion formula as the assignment
            best = min(lib_sorted[lo:hi], key=lambda x: abs(x[1] - mz))
            if _protected_wins(reagent, mz, best[1]):
                continue
            try:
                L.mark_reagent(ledger, row["peak_id"],
                               f"reagent ion: {best[0]} ({(mz-best[1])/best[1]*1e6:+.1f} ppm)",
                               ion_formula=best[2])
                if lock:
                    L.lock_peaks(ledger, [row["peak_id"]])
                n += 1
            except L.LedgerError:
                continue
    return n


def label_reagent_isotopologues(ledger: pd.DataFrame, *, ppm: float = 12.0,
                                min_rel: float = 0.004, gate: float = 3.0,
                                log=print) -> dict:
    """Claim the ISOTOPE SATELLITES of every already-labelled reagent ion.

    A reagent cluster ion is bright, so its ¹³C/¹⁵N (and for halide reagents ³⁷Cl/
    ⁸¹Br) satellites are large in ABSOLUTE terms even though small relative to the
    parent -- the ¹³C/¹⁵N of the 15.9M-cps urea dimer [urea2+H]+ are 332k/224k cps.
    The reagent labeler claimed only the monoisotopic line, and
    `complete_isotope_envelopes` runs on role=M0 analytes only, so these satellites
    landed in 'unexplained' and dominated the residual. This predicts each reagent
    ion's envelope from its KNOWN ion_formula (`isotopes.isotope_pattern`) and marks
    the matching UNEXPLAINED peaks reagent too.

    Guarded by intensity: a satellite peak is claimed only if its height is within
    `gate`x the predicted (rel_intensity x parent height) -- a peak far BRIGHTER than
    the reagent satellite should be has a co-eluting analyte on top, so it is left.
    `merge_da` is tightened to 3 mDa so the ¹³C (+1.00335) and ¹⁵N (+0.99703) lines
    stay resolved (they are separate peaks in the data, 6.3 mDa apart)."""
    from peaky.chem import isotopes as ISO
    if "height" not in ledger.columns:
        return {"iso_reagent": 0}
    reag = ledger[(ledger["role"] == L.ROLE_REAGENT)
                  & ledger["ion_formula"].notna()].copy()
    if not len(reag):
        return {"iso_reagent": 0}
    mzs = ledger["mz"].to_numpy()
    claimed = 0
    for _, pr in reag.iterrows():
        pmz = float(pr["mz"]); ph = float(pr["height"]) if pd.notna(pr["height"]) else 0.0
        ionf = str(pr["ion_formula"]).rstrip("+-")
        if not predictable_isotopes(ionf):
            # an element peaky has no isotopes for (a source metal oxide): no
            # satellite can be predicted -- its isotopologues are library rows
            continue
        try:
            pattern = ISO.isotope_pattern(ionf, min_rel=min_rel, max_shift=6.5,
                                          merge_da=0.003)
        except Exception:
            continue
        for dm, rel, lab in pattern:
            if dm <= 0.01:                       # skip the M0 line itself
                continue
            target = pmz + dm
            tol = target * ppm * 1e-6
            cand = ledger.index[(np.abs(mzs - target) <= tol)
                                & (ledger["role"].to_numpy() == L.ROLE_UNEXPLAINED)]
            if not len(cand):
                continue
            i = min(cand, key=lambda j: abs(float(ledger.at[j, "mz"]) - target))
            h = float(ledger.at[i, "height"]) if pd.notna(ledger.at[i, "height"]) else 0.0
            pred = rel * ph
            if pred > 0 and h > gate * pred:     # analyte sitting on top -> leave it
                continue
            try:
                L.mark_reagent(ledger, ledger.at[i, "peak_id"],
                               f"reagent isotopologue: {lab} of {pr['ion_formula']} "
                               f"(rel {rel*100:.1f}%)",
                               ion_formula=pr["ion_formula"])
                L.lock_peaks(ledger, [ledger.at[i, "peak_id"]])
                claimed += 1
            except L.LedgerError:
                continue
    if claimed:
        log(f"[reagent] claimed {claimed} reagent isotopologue satellite(s) "
            f"(¹³C/¹⁵N/heavy-halogen of the reagent ions)")
    return {"iso_reagent": claimed}


def reclaim_reagent_clusters(ledger: pd.DataFrame, reagent: str = "Br", *,
                             ppm: float = 12.0, log=print) -> dict:
    """Authoritatively claim the reagent-cluster masses: for each library ion, take
    the BRIGHTEST peak within `ppm` and force it to role='reagent' (+lock), even if
    a pass already committed an analyte M0 there (displacing that phantom and its
    isotope children). This is the post-hoc guard for the reagent-vs-analyte
    exact-mass degeneracy (urea `[R_n+H]+`/`[R_n+NH4]+` == `CHNO`/`CH4N2O`
    ammonium/urea analyte reading). Returns counts."""
    lib = build_library(reagent)
    if not lib or "height" not in ledger.columns:
        return {"reagent": 0, "displaced_m0": 0}
    ppm = _label_ppm(reagent, ppm)
    reag = disp = 0
    mzs = ledger["mz"].to_numpy()
    for _label, ion_mz, ion_formula in lib:
        tol = ion_mz * ppm * 1e-6
        cand = ledger.index[(ledger["mz"] - ion_mz).abs() <= tol]
        cand = [i for i in cand if not bool(ledger.at[i, "locked"])
                and not _protected_wins(reagent, float(ledger.at[i, "mz"]), ion_mz)]
        if not cand:
            continue
        # brightest peak at this reagent mass is the reagent ion itself
        i = max(cand, key=lambda j: (ledger.at[j, "height"]
                                     if pd.notna(ledger.at[j, "height"]) else 0.0))
        pid = ledger.at[i, "peak_id"]
        role = str(ledger.at[i, "role"])
        if role == L.ROLE_REAGENT:
            continue
        if role == L.ROLE_M0:
            L.clear_assignment(ledger, pid, reason=f"reagent cluster {_label}")
            disp += 1
        try:
            L.mark_reagent(ledger, pid,
                           f"reagent ion: {_label} "
                           f"({(ledger.at[i, 'mz']-ion_mz)/ion_mz*1e6:+.1f} ppm)",
                           ion_formula=ion_formula)
            L.lock_peaks(ledger, [pid])
            reag += 1
        except L.LedgerError:
            continue
    if reag:
        log(f"[reagent] reclaimed {reag} reagent-cluster ion(s) "
            f"({disp} displaced an analyte M0 phantom)")
    return {"reagent": reag, "displaced_m0": disp}


def strip_reagent_cluster_rows(merged: pd.DataFrame, reagent: str = "Br", *,
                               ppm: float = 12.0, log=print):
    """Merge-level guard: drop analyte M0 rows whose ion m/z coincides with a
    reagent-cluster ion. The batch merge keeps only per-file M0 rows, so a reagent
    cluster that a per-file pass mislabelled as an analyte (urea `[R_n+H]+` read as
    `CHNO`/`CH4N2O` on the [M+NH4]+/urea channel) survives into the merged ledger
    and dominates the 'assigned' signal. This removes them by exact-mass match to
    the reagent library. Returns (kept, stripped) DataFrames."""
    lib = build_library(reagent)
    if not lib or not len(merged):
        return merged, merged.iloc[0:0]
    ppm = _label_ppm(reagent, ppm)
    masses = sorted(m for _l, m, _f in lib)
    import bisect
    drop = []
    for i, mz in merged["mz"].items():
        tol = mz * ppm * 1e-6
        lo = bisect.bisect_left(masses, mz - tol)
        hi = bisect.bisect_right(masses, mz + tol)
        if hi > lo:
            near = min(masses[lo:hi], key=lambda m: abs(m - mz))
            if not _protected_wins(reagent, float(mz), near):
                drop.append(i)
    stripped = merged.loc[drop]
    kept = merged.drop(index=drop).reset_index(drop=True)
    if len(stripped):
        log(f"[reagent] merge guard: removed {len(stripped)} reagent-cluster ion(s) "
            f"mislabelled as analyte ({', '.join(stripped['neutral_formula'].astype(str).head(4))}...)")
    return kept, stripped


def reagent_for_adducts(adducts: list[str]) -> str | None:
    """Pick the reagent-cluster library key implied by the sample's adducts.

    Returns a halogen symbol ("Br"/"Cl"/"I") for a halide-CIMS source, or a
    positive reagent key: "ammonium15N" (_AMMONIUM_15N_KEY) for a ¹⁵N-labelled
    ammonium source, "urea" for a urea-CIMS / uronium source, "propylamine"
    for a propylamine-CIMS source, "EasyIC" for the fluoranthene cation, and
    "LUMO_neg" (LUMO_NEG_KEY) for the fluoranthene anion ([M]-. as an
    analyte channel).
    NB: this is the CLUSTER-LIBRARY key, not the arbitration `reagent_element`
    (a molecular reagent puts no halogen in the neutral, so assign.run sets
    cfg.reagent_element only for the halogen keys)."""
    for a in adducts:
        # ¹⁵N-labelled ammonium source: the [M+^NH4]+ cluster channel
        if "^NH4" in a:
            return _AMMONIUM_15N_KEY
        # positive molecular reagents: the urea adduct [M+(CH4N2O)H]+ ...
        if "CH4N2O" in a:
            return "urea"
        # ... and the protonated-propylamine cluster [M+C3H7NH3]+
        if "C3H7NH3" in a:
            return "propylamine"
        # EasyIC fluoranthene charge transfer: the molecular-cation channel
        if a == "[M]+.":
            return "EasyIC"
        # ... and the same source in negative polarity: electron attachment as an
        # ANALYTE channel. Only a profile that lists [M]-. in its adducts reaches
        # this (the nitrate profiles open it as an ion-only line, never in adducts)
        if a == "[M]-.":
            return LUMO_NEG_KEY
        if "Br" in a:
            return "Br"
        if a.endswith("I]-") or "+I" in a:
            return "I"
        if "Cl" in a:
            return "Cl"
    return None


# ---- the batch non-analyte library (batch/nonanalyte.py) ----------------------------------
# One entry per ion whose identity is known by construction: the added reagent's own ions
# and the ion source's own ions. Each carries its BASIS -- why the identity is known --
# one of ADDED / SOURCE / SUSPECTED. Reagent ions are a separate class, outside the
# evidence-level ladder: no level, never an analyte count, never in the truth benchmark.
#
# This is a NEW entry point on purpose. `build_library` (per-file labelling, the per-file
# reclaim, the calibration-core exclusion in calpool / calfile, the merged-ledger reagent
# strip) is keyed through `reagent_for_adducts`, which returns None for both nitrate
# profiles; switching that on would strip merged rows (the HCO3- [M-H]- reading of H2CO3 is
# one) and change the per-file ledgers, which only a real run can measure. The batch library
# labels ONLY peaks the stamp left unknown and changes no ledger row.
#
# What stays OUT (analyte readings): on the 14N nitrate profile NO3-, HNO3.NO3- and
# HNO2.NO3- (ambient HNO3 / HONO); on the 15N profile 14NO3- and H14NO3.15NO3- (ambient HNO3
# plus the reagent's 14N impurity: their impurity share is annotated, never subtracted).
# HCO3- IS listed as a source ion; on a batch where it is a committed reading the reading
# stays and the table only annotates it (the batch rule never relabels a stamped peak).
BASIS_ADDED = "added reagent"
BASIS_SOURCE = "source ion"
BASIS_SUSPECTED = "suspected reagent"

# (label, neutral-atom composition of the ION, basis); anions gain an electron
_NITRATE_SOURCE = [
    ("O2-.", {"O": 2}),
    ("O2-.(H2O)", {"H": 2, "O": 3}),
    ("O3-.", {"O": 3}),
    ("CO3-.", {"C": 1, "O": 3}),
    ("CO4-.", {"C": 1, "O": 4}),
    ("HCO3-", {"H": 1, "C": 1, "O": 3}),
]
_NITRATE_15N_ADDED = [
    ("15NO3-", {"^N": 1, "O": 3}),
    ("H15NO3.15NO3-", {"H": 1, "^N": 2, "O": 6}),
    ("(H15NO3)2.15NO3-", {"H": 2, "^N": 3, "O": 9}),
    ("15NO2-", {"^N": 1, "O": 2}),
    ("H15NO2.15NO3-", {"H": 1, "^N": 2, "O": 5}),
    ("H15NO4-", {"H": 1, "^N": 1, "O": 4}),
]


def _anion(label: str, d: dict, basis: str) -> dict:
    return {"label": label, "mz": C.neutral_mass(d) + _M_E, "ion_formula": C.format_formula(d) + "-",
            "basis": basis, "charge": -1}


def _cation_entries(lib: list, basis: str) -> list[dict]:
    return [{"label": lab, "mz": float(mz), "ion_formula": f, "basis": basis, "charge": 1} for lab, mz, f in lib]


def batch_library(profile: str) -> list[dict]:
    """[{label, mz, ion_formula, basis, charge}] of the profile's non-analyte ions (module
    note above); [] for a profile without one. Ion formulas are written as the TOF
    source-ion stamp writes them (`format_formula(...)` + charge sign), so identical ions
    collapse in the stamping frame's (ion_formula, iso_label) grouping."""
    p = str(profile or "")
    if p in ("NO3_15N", "NO3"):
        out = [_anion(lab, d, BASIS_SOURCE) for lab, d in _NITRATE_SOURCE]
        if p == "NO3_15N":
            out += [_anion(lab, d, BASIS_ADDED) for lab, d in _NITRATE_15N_ADDED]
            out.append(_anion("CO3-.(H15NO3)", {"C": 1, "O": 6, "H": 1, "^N": 1}, BASIS_SOURCE))
        else:
            out.append(_anion("CO3-.(HNO3)", {"C": 1, "O": 6, "H": 1, "N": 1}, BASIS_SOURCE))
            # the source-ion set of batch/source_ions.py on the 14N profile (H2CO3.NO3-, ion CH2NO6-)
            out.append(_anion("H2CO3.NO3-", {"C": 1, "H": 2, "N": 1, "O": 6}, BASIS_SOURCE))
        return out
    if p == "Ur":
        return _cation_entries(_build_positive_library("urea"), BASIS_ADDED)
    if p == "EasyIC":
        out = []
        for label, d in _EASYIC_SOURCE_IONS.items():
            basis = (BASIS_ADDED if "fluoranthene" in label
                     else BASIS_SUSPECTED if "air plasma" in label else BASIS_SOURCE)
            out.append({"label": label, "mz": C.neutral_mass(d) - _M_E, "ion_formula": C.format_formula(d) + "+",
                        "basis": basis, "charge": 1})
        # the urea crossover: the other source's reagent, a source ion here
        out += [dict(e, label=e["label"] + " (urea crossover)") for e in
                _cation_entries(_build_positive_library("urea"), BASIS_SOURCE)]
        return out
    if p == LUMO_NEG_KEY:
        # fluoranthene-. itself is the added reagent; the air-plasma anions and the
        # electrode metal oxides are the source's by construction; the
        # fluoranthene-derived ions and the discharge anions are attributed by
        # their measured behaviour (steady, present without sample, in nitrogen)
        # rather than by construction, hence SUSPECTED
        out = []
        for e in lumo_neg_table():
            fam = e["family"]
            basis = (BASIS_ADDED if fam == "reagent" and e["ion_formula"] == "C16H10-"
                     else BASIS_SOURCE if fam in ("air plasma", "metal oxide")
                     else BASIS_SUSPECTED)
            out.append({"label": e["label"], "mz": e["mz"], "ion_formula": e["ion_formula"],
                        "basis": basis, "charge": -1})
        return out
    if p == "NH4_15N":
        lib = _build_ammonium_library()
        ur = {f for _l, _m, f in _build_positive_library("urea")}
        return [{"label": lab + (" (urea crossover)" if f in ur else ""), "mz": float(mz), "ion_formula": f,
                 "basis": BASIS_SOURCE if f in ur else BASIS_ADDED, "charge": 1} for lab, mz, f in lib]
    return []


def reagent_class(label: str, profile: str) -> str | None:
    """The basis (ADDED / SOURCE / SUSPECTED) of a batch-library entry, by label."""
    for e in batch_library(profile):
        if e["label"] == label:
            return e["basis"]
    return None
