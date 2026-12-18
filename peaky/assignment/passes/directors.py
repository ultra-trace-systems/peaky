"""passes.directors — split from the former passes.py monolith."""

from __future__ import annotations


import functools
import json
import re

import numpy as np
import pandas as pd

from peaky.chem import chemistry as C
from peaky.chem import contexts as X
from peaky.chem import isotopes as ISO
from peaky.io import io_mascope as IO
from peaky.assignment import blocked as BL
from peaky.assignment import fluorine as _FL
from peaky.assignment import ledger as L
from peaky.assignment import satellites as _SAT
from peaky.assignment import series_gka as G


from .config import PassConfig
from .core import (ABSTRACTION_ADDUCTS, UnknownAdductError, _f, _mech_to_adduct, _run_channels, arbitrate,
                   commit_winners, confidence_label)
from .postprocess import _DBR, _peak_near, _si_m1_consistent, scored_line_is_own

__all__ = [
    "_silanediol_series",
    "_known_species",
    "known_formulas",
    "curated_formulas",
    "hard_budget_check",
    "anchor_budget_check",
    "_D37CL",
    "_RECOVERABLE_KNOWN_FAMS",
    "run_pass0_known",
    "_recover_isotope_locked_known",
    "run_pass5_completion",
    "build_ranges",
    "ranges_to_string",
    "_resolve_hx_clusters",
    "_resolve_acid_i2_clusters",
    "_target_peaks",
    "_family_ok",
    "_context_filter",
    "_enumerate",
    "_mech_ids_for",
    "run_pass1",
    "run_pass2",
    "run_pass3",
    "run_pass_certified",
]


def _silanediol_series(n_max: int = 8) -> list[str]:
    """HO-(Si(CH3)2-O)n-H: PDMS hydrolysis products, the classic inlet/tubing
    contamination. Composition C(2n)H(6n+2)O(n+1)Si(n)."""
    return [f"C{2 * n}H{6 * n + 2}O{n + 1}Si{n}" for n in range(1, n_max + 1)]


#: known species a context adds ONLY because its profile opens a profile-only
#: channel (io_mascope.PROFILE_ONLY_ADDUCTS) -- {context label: {formula: name}},
#: family "atmospheric". `_known_species` lists them for that context alone, and the
#: global name universe (lists/universe/build.imp_registry) never imports them:
#: every profile reads that universe.
PROFILE_CHANNEL_SPECIES: dict[str, dict[str, str]] = {
    "lumo-neg": {"SO2": "sulfur dioxide", "SO3": "sulfur trioxide"},
}


def _known_species(polarity: str = "negative", context: str | None = None) -> dict:
    # The known-species privilege is reagent/polarity-specific. The lists below
    # are NEGATIVE-mode (Br/halide-CIMS): small atmospheric acids/radicals seen
    # as Br- adducts, [M-H]- nitroaromatics, and the silanediol [M+Br]-/[M-H]-
    # contaminant series. In POSITIVE mode (urea-CIMS) none of these apply -- the
    # N-base / oxygenated-VOC analytes are reachable by the organic grid, and the
    # silanediol series would be scored under the wrong (anion) ion form -- so
    # pass 0 is a no-op and the grid + pass-3 families carry the sample.
    if str(polarity) == "positive":
        # Positive (urea-CIMS): the N-base / oxygenated-VOC analytes are reachable
        # by the organic grid, so most of pass 0 is a no-op. EXCEPTION:
        # ORGANOPHOSPHATE esters / phosphine oxides -- ubiquitous lab & indoor
        # contaminants that ionise well as [M+H]+ / [M+(urea)H]+ but are INVISIBLE
        # to the CHNOS grid (P is off by default; opening the P grid floods mass-
        # degeneracy with P2/P3, N-rich monsters). Supply them as explicit known
        # formulas. P is monoisotopic -> no isotope twin to confirm, so the commit
        # is gated on CROSS-CHANNEL corroboration (>=2 ion channels) in pass 0.
        organophosphate = {
            "C6H15O4P": "triethyl phosphate (TEP)",
            "C9H21O4P": "tripropyl phosphate (TPrP)",
            "C12H27O4P": "tri-n-butyl phosphate (TBP / TiBP)",
            "C18H15O4P": "triphenyl phosphate (TPhP)",
            "C18H15OP": "triphenylphosphine oxide (TPPO)",
            "C18H39O7P": "tris(2-butoxyethyl) phosphate (TBEP)",
            "C24H51O4P": "tris(2-ethylhexyl) phosphate (TEHP)",
            "C21H21O4P": "tricresyl phosphate (TMPP / TCrP)",
            # a phosphonate and a chlorinated phosphate ester, both seen in a
            # field campaign's uronium blanks on two or three channels: DMMP
            # ([M+H]+ and the urea adduct, 0.97-0.98 each) and the TCPP flame
            # retardant ([M+H]+, [M+NH4]+ and the urea adduct, its 37Cl line at
            # 0.93-0.96x M0 against the 0.96 three chlorines predict); the gate
            # below is unchanged (>= 2 channels or a 37Cl / 34S / 81Br envelope)
            "C3H9O3P": "dimethyl methylphosphonate (DMMP)",
            "C9H18Cl3O4P": "tris(chloroisopropyl) phosphate (TCPP / TCIPP)",
        }
        # ORGANOTHIOPHOSPHATE / -DITHIOATE insecticides: agricultural
        # organophosphorus pesticides (P + 1-3 S), primary AMBIENT analytes over
        # farmland (not lab contaminants). Like the phosphate esters they are
        # invisible to the CHNOS grid (P off; and the S2/S3 count is above the
        # grid's max_S), and they ionise as [M+H]+ / [M+(urea)H]+. Unlike the
        # esters they DO carry a ³⁴S twin, so a confirmed ³⁴S envelope can stand
        # in for the 2nd channel (see the gate below). Seeded from a field
        # campaign where the malathion family was the brightest unexplained
        # nocturnal cluster (P off the grid) + common OP insecticides. Only
        # those present + on-cal + corroborated commit; listing absent ones is
        # harmless.
        organothiophosphate = {
            "C10H19O6PS2": "malathion",
            "C11H21O6PS2": "malathion homolog (+CH2)",
            "C9H17O6PS2": "malathion homolog (-CH2)",
            "C8H13O5PS2": "malathion transformation product (-C2H6O)",
            "C10H19O7PS": "malaoxon (malathion oxon)",
            "C5H12NO3PS2": "dimethoate",
            "C8H19O2PS3": "disulfoton",
            "C7H17O2PS3": "phorate",
            "C9H21O2PS3": "terbufos",
            "C10H15O3PS2": "fenthion",
            "C12H21N2O3PS": "diazinon",
            "C10H14NO5PS": "parathion",
            "C8H10NO5PS": "methyl parathion",
            "C9H12NO5PS": "fenitrothion",
            "C11H12NO4PS2": "phosmet",
            "C10H12N3O3PS2": "azinphos-methyl",
            "C9H11Cl3NO3PS": "chlorpyrifos",
            "C7H7Cl3NO3PS": "chlorpyrifos-methyl",
            # N-bearing malathion-relative dithioate observed in ambient air
            # with a [M+H]+/urea pair (m/z 444.13); an isobaric CHON-Cl2 fit
            # exists, but the >=2-channel gate + family context favour the
            # P-thioate.
            "C16H30NO7S2P": "organothiophosphate (C16 N-dithioate; Cl2 isobar)",
        }
        # AMBIENT AMMONIA. NH3 is measured in urea-CIMS via its urea adduct
        # [NH3+(CH4N2O)H]+ (m/z 78.066) -- the SAME ion as [urea+NH4]+, but the
        # meaningful neutral is the ambient NH3, not the reagent. Its other channels
        # ([M+H]+ 18.03, [M+NH4]+ 35.06) fall below the measured range, so it is a
        # single-channel known species (the >=2-channel gate is P-only). Supplying
        # it here keeps the ambient-NH3 signal as an analyte instead of discarding it
        # as a reagent cluster, and stops the CHON grid reading 78.066 as the phantom
        # `CH4N2O [M+NH4]+` (urea as its own ammonium adduct).
        ambient_inorganic = {
            "H3N": "ammonia (ambient; via urea adduct)",
        }
        # VOLATILE METHYLSILOXANES: the cyclic D3-D7 and linear L2-L5 PDMS
        # monomers/oligomers, THE ubiquitous indoor/lab contaminant (personal-care
        # products, silicone tubing). The generic siloxane ladder pass reaches them
        # only as a low Candidate; here they commit like any known species, gated
        # on >=2 ion channels OR a confirmed 29Si/30Si envelope (Si is isotope-
        # confirmable) PLUS the Si-count M+1 consistency check below. D4 on the
        # 2026-09-10 15N-ammonium file: [M+H]+ 297.082 + [M+^NH4]+ 315.106 within
        # 1 ppm, Si4 envelope (M+1 18 %, M+2 13 %), MS2 = -^NH3 then -CH4.
        cyclosiloxane = {
            "C6H18O3Si3": "hexamethylcyclotrisiloxane (D3)",
            "C8H24O4Si4": "octamethylcyclotetrasiloxane (D4)",
            "C10H30O5Si5": "decamethylcyclopentasiloxane (D5)",
            "C12H36O6Si6": "dodecamethylcyclohexasiloxane (D6)",
            "C14H42O7Si7": "tetradecamethylcycloheptasiloxane (D7)",
            "C6H18OSi2": "hexamethyldisiloxane (L2)",
            "C8H24O2Si3": "octamethyltrisiloxane (L3)",
            "C10H30O3Si4": "decamethyltetrasiloxane (L4)",
            "C12H36O4Si5": "dodecamethylpentasiloxane (L5)",
        }
        # INDOOR / RUBBER ORGANOSULFUR: benzothiazoles (tyre/rubber vulcanisation
        # accelerators), dithiocarbamate esters, thiazoles, DMSO/DMSO2, dimethyl
        # (di/tri)sulfide, thiophenes, sulfolane, NBBS. Passes 1/2 are CHO(N)-
        # only and no positive pass-3 family opens S, so these were unexplained
        # (benzothiazole [M+H]+ 136.0215 at 68 kcps on the 2026-09-10 file, MS2:
        # -HCN -> C6H5S+ 109.011; the C4H9NS2 ester at 136.025, MS2: -CH3SH ->
        # C3H6NS+ 88.022). Gated like the thiophosphates: >=2 channels OR a
        # confirmed 34S envelope.
        indoor_sulfur = {
            "C7H5NS": "benzothiazole",
            "C8H7NS": "2-methylbenzothiazole",
            "C7H5NS2": "2-mercaptobenzothiazole",
            "C7H5NOS": "2(3H)-benzothiazolone",
            "C8H7NS2": "2-(methylthio)benzothiazole",
            "C4H9NS2": "dithiocarbamate methyl ester (methyl dimethyldithiocarbamate-type)",
            "C3H3NS": "thiazole",
            "C4H5NS": "methylthiazole",
            "C2H6OS": "dimethyl sulfoxide (DMSO)",
            "C2H6O2S": "dimethyl sulfone",
            "C2H6S2": "dimethyl disulfide",
            "C2H6S3": "dimethyl trisulfide",
            "C4H4S": "thiophene",
            "C5H6S": "methylthiophene",
            "C8H6S": "benzothiophene",
            "C4H8O2S": "sulfolane",
            "C10H15NO2S": "N-butylbenzenesulfonamide (NBBS)",
            "C5H12N2S": "tetramethylthiourea (TMTU, rubber accelerator)",
        }
        out = {
            "organophosphate": organophosphate,
            "organothiophosphate": organothiophosphate,
            "ambient_inorganic": ambient_inorganic,
            "cyclosiloxane": cyclosiloxane,
            "indoor_sulfur": indoor_sulfur,
        }
        # EasyIC⁺ HYDRIDE-abstraction species. The scorer only reaches
        # mechanism-mapped channels, so the hydride ion is scored as the
        # RADICAL's bare cation on the '+' mechanism (C2H5O+ -- the same ion,
        # the [M-H+I2]- ruling); run_pass0_known then commits the MEANINGFUL
        # neutral, the parent alcohol as [M-H]+ (the ammonia-via-urea-adduct
        # ruling). Without this pin the exact-mass degenerate [M+H]+ reading
        # wins (C2H5O+ read as protonated ACETALDEHYDE) -- but ethanol's
        # [M+H]+ (47.049) is absent from the EasyIC batches: hydride
        # abstraction is its ONLY channel, so the pin is observation, not
        # taste. C3H7O+ is deliberately NOT listed: protonated acetone owns
        # that composition (its [M+H]+ reading is the high-PA default), and a
        # locked propanol claim would steal it.
        if context == "easyic":
            out["easyic_hydride"] = {
                "C2H5O": "ethanol via hydride abstraction ([C2H6O-H]+)",
            }
        return out
    atmos = {
        # small atmospheric acids / radicals detected as Br- adducts -- the
        # PRIMARY analytes of a Br-CIMS, all invisible to the organic grid:
        # HO2 is a radical (half-integer DBE); the rest are C0 inorganics.
        # HNO3/HNO2 confirmed AMBIENT analytes by the user (2026-06-12),
        # so they were removed from the reagent-cluster library.
        "HO2": "hydroperoxyl radical",
        "HNO3": "nitric acid",
        "HNO2": "nitrous acid",
        "HNO4": "peroxynitric acid",
        # SULFURIC ACID and MSA -- the two canonical negative-mode ambient
        # sulfur analytes, and the pair every nitrate/bromide CIMS is pointed at.
        # Neither was reachable as a KNOWN species before: H2SO4 arrived only
        # when the pass-3 `organosulfate` family happened to be open in the
        # active context (it is C-free, so the grid reaches it solely through the
        # carbon-free allowlist in contexts._inorganic_allowed), and it was then
        # reported as `Good (organosulfate)` -- a contaminant label on the most
        # measured acid in the field. MSA is on the grid (C1) but is routinely
        # dim and single-channel, so pass 3 leaves it a Candidate.
        # Both are S-monoisotopic-free (34S is 4.4% per S), so unlike the C0
        # nitrogen acids above they CAN be isotope-corroborated -- and they are
        # gated on that below (`_ATMOS_CORROBORATE`): >=2 ion channels OR a
        # confirmed 34S envelope, the same rule `indoor_sulfur` uses. Without it
        # a pass-0 lock at m/z 94.98 / 96.96 would be a confident claim on a
        # single centroid, which on a TOF is routinely a blend of several ions.
        "H2SO4": "sulfuric acid",
        "CH4O3S": "methanesulfonic acid (MSA)",
    }
    # The NEGATIVE fluoranthene source (context lumo-neg, profiles.LUMO_NEG):
    # electron attachment makes the sulfur oxides' own radical anions, SO2-.
    # (63.9624) and SO3-. (79.9574). Both are carbon-free and off the CHNOS grid
    # (no sulfur there), and only this source opens [M]-. as an analyte channel,
    # so the known-species list is their one route. Listed for this context alone:
    # on every other run [M]-. is not a scored channel and the list is unchanged.
    # The name universe (lists/universe/build.imp_registry), read by every
    # profile, never imports them (PROFILE_CHANNEL_SPECIES).
    atmos = dict(atmos, **PROFILE_CHANNEL_SPECIES.get(context or "", {}))
    # REACTIVE IODINE species -- the canonical iodide-CIMS analytes, detected as
    # [M+I]- (I2X- ions). Covalent iodine is monoisotopic and OFF the organic grid
    # (like F/P), so these must be supplied as known formulas. Safe on exact mass
    # alone (the PFCA precedent): at defect -0.19..-0.27 around m/z 270-335 no
    # grid-reachable organic exists, so the only degeneracy is other iodine
    # species. ICl/IBr additionally get their 37Cl/81Br envelope attached by the
    # oracle (both confirmed on the 2026-07-21 batch: I2Cl- 288.778 with
    # a 0.31-ratio 37Cl twin, I2Br- 332.728 with a 0.96-ratio 81Br twin). HOI and
    # INO2 are time-VARYING there (photochemical HOI 55x over 7 h) -- ambient
    # analytes, not source background, which is why they are NOT in the reagent
    # cluster library. In a non-iodide run the [M+I]- channel is absent from
    # cfg.mechanism_ids, so this family self-gates to iodide sources.
    # The oxyacids ALSO own their deprotonation lines: IO-/IO2-/IO3- are the
    # [M-H]- ions of HOI/HIO2/HIO3 (iodate IO3- is iodic acid's DOMINANT channel
    # -- the NPF tracer), which is why build_library skips the generic IOx-
    # reagent-oxide entries for iodine. OIO (the IO2 radical, a canonical daytime
    # iodine species) commits via [OIO+I]- = I2O2- (285.799). The IO radical
    # itself is NOT listed: its [IO+I]- is composition-identical to the locked
    # I2O- source cluster (see the reagents.py caveat).
    reactive_iodine = {
        "HOI": "hypoiodous acid",
        "HIO2": "iodous acid",
        "HIO3": "iodic acid",
        "IO2": "iodine dioxide radical (OIO)",
        "INO2": "iodine nitrite (nighttime I + NO2 reservoir)",
        "INO3": "iodine nitrate",
        "CNI": "iodine cyanide (ICN)",
        "CINO": "iodine isocyanate (INCO)",
        "ICl": "iodine monochloride",
        "IBr": "iodine monobromide",
    }
    # Atmospheric nitroaromatics (brown-carbon tracers from NOx + aromatic VOC /
    # biomass burning), detected as [M-H]-. These are H-POOR / high-DBE, so the
    # ambient Van Krevelen floor + DBE/C ceiling block them from the organic grid
    # -- they must be supplied as known tracers (the v45->v46 fix; dinitrophenol
    # was independently confirmed present by an Orbitool assignment). Only those
    # actually present + |ppm|<=2 commit, so listing absent ones is harmless.
    nitroaromatic = {
        "C6H4N2O5": "2,4-dinitrophenol",
        "C6H5NO3": "nitrophenol",
        "C6H5NO4": "nitrocatechol",
        "C7H6N2O5": "dinitrocresol",
    }
    contam = {
        f: "dimethylsilanediol oligomer (PDMS hydrolysis, inlet/tubing)"
        for f in _silanediol_series()
    }
    # Perfluorocarboxylic acids CnHF(2n-1)O2 -- ubiquitous environmental / lab
    # contaminants and a classic CIMS signal (TFA, PFPrA, PFBA, ... PFOA). They are
    # F-rich so the organic grid (max_F=0, or pass-4's clamped-F path) misses the
    # clean low-F ones (TFA was the brightest peak in the ¹⁵NO₃⁻ batch yet went
    # unexplained). The PFCA formula is HIGHLY specific (high negative mass defect),
    # so supply the series as known formulas; only those present + on-cal commit.
    # In a narrow high-m/z window TFA's [M-H]- (112.99) is out of range and it is
    # seen ONLY as the reagent adduct, so do NOT require the deprotonation channel.
    perfluoroacid = {
        f"C{n}HF{2 * n - 1}O2": f"perfluoro-C{n} acid (PFCA)" for n in range(2, 13)
    }
    # Chlorinated paraffins (SCCP/MCCP/LCCP): saturated CnH(2n+2-x)Clx, the
    # persistent-organic-pollutant family the user's screenshot showed (C10H17Cl5 ..
    # C14H22Cl8). Cl 3-15 is FAR above the organic grid's max_Cl (<=2), so they are
    # never enumerated -> they land in 'unexplained'. Supply the (tight, 2-parameter)
    # family as known formulas; they commit ONLY with a confirmed ³⁷Cl envelope, so
    # this is safe despite the wide n/x range. Listing absent ones is harmless.
    chlorinated_paraffin = {}
    for _n in range(10, 31):
        for _x in range(3, 16):
            _h = 2 * _n + 2 - _x
            if _h >= 1:
                chlorinated_paraffin[f"C{_n}H{_h}Cl{_x}"] = (
                    f"chlorinated paraffin C{_n}Cl{_x}"
                )
    return {
        "atmospheric": atmos,
        "reactive_iodine": reactive_iodine,
        "nitroaromatic": nitroaromatic,
        "perfluoroacid": perfluoroacid,
        "chlorinated_paraffin": chlorinated_paraffin,
        "contaminant:silanediol": contam,
    }


def known_formulas(polarity: str = "negative", context: str | None = None) -> frozenset[str]:
    """Every formula the pass-0 registry names for this polarity / context, all
    families together -- the curated half of the plausibility element-budget
    exemption (plausibility.demote_off_budget): a formula a curated list names
    is admitted by that list, whichever pass committed it."""
    return frozenset(f for family in _known_species(polarity, context).values() for f in family)


def curated_formulas(polarity: str = "negative", context: str | None = None,
                     reflist_formulas=(), *, roles=None) -> frozenset[str]:
    """The formulas a curated list stands behind for a run: the pass-0 registry
    for its polarity / context (`known_formulas`) and the active reference
    lists' formulas (`reflist_formulas`: cfg.reflist_formulas, or
    reflists.prior_formulas of the active lists). One set for every gate that
    spares a curated reading: the plausibility demotes, the degeneracy count,
    the element-evidence stage, pass 7's element gate, and the batch's
    isotopologue gate and element-signature removal.
    ``roles`` (reflists.ListRoles, default ROLES_ON): the registry half only with ``registry_exempt``, the list
    half only with ``exempt`` (the --list-roles switch)."""
    from peaky.assignment import reflists as RL
    roles = roles or RL.ROLES_ON
    out = known_formulas(polarity, context) if roles.registry_exempt else frozenset()
    return out | (frozenset(reflist_formulas or ()) if roles.exempt else frozenset())


def _run_curated(profile, cfg) -> frozenset[str]:
    from peaky.assignment import reflists as RL
    return curated_formulas(getattr(profile, "polarity", "negative"), getattr(profile, "label", None),
                            getattr(cfg, "reflist_formulas", None), roles=RL.list_roles_of(cfg))


def hard_budget_check(profile, cfg, *, reagent=None):
    """The run's element budget as a predicate (degeneracy.run_budget_check:
    ``check(formula) -> (keep, reason)``) when the context declares it HARD
    (ContextProfile.hard_element_budget), else None. Its spaces are the
    context and the families it DECLARES (its pass-3 families, the reagent's
    organohalogen family) -- never a family a series opened on GKA evidence,
    which is exactly the widening a hard budget forbids; a curated formula is
    always kept. Class-free: the budget is a property of the context."""
    if profile is None or not getattr(profile, "hard_element_budget", False):
        return None
    from peaky.assignment import degeneracy as DG
    return DG.run_budget_check(profile, DG.opened_families(profile, reagent), _run_curated(profile, cfg))


def anchor_budget_check(ledger, profile, cfg, *, reagent=None):
    """Which committed neutrals may SEED a series walk (pass 4's deep series,
    pass 6's ladder gap-fill): a predicate over the anchor formula, or None
    (every anchor, today's behaviour). Active on a hard budget (the hard
    predicate, `hard_budget_check`) and on a TOF-class run (the batch's class,
    cfg.instrument_class, which a trace-first sample keeps): there an anchor
    must pass the element budget of the run's spaces -- the context, its
    declared families and every family a committed row names
    (degeneracy.opened_families) -- or be named by a curated list. A TOF
    confirms no S / Si line and its Cl / Br lines only on the ion's own M+2,
    so an off-budget, non-curated commit is a mass fit; walked as an anchor,
    every rung it seeds inherits its heteroatoms (measured on a chamber
    nitrate TOF bench: all 12 off-budget pass-6 commits extended off-budget
    anchors). Orbitrap and unknown-class runs without a hard budget: None."""
    hard = hard_budget_check(profile, cfg, reagent=reagent)
    if hard is not None:
        return hard
    if profile is None or getattr(cfg, "instrument_class", None) != "tof":
        return None
    from peaky.assignment import degeneracy as DG
    return DG.run_budget_check(profile, DG.opened_families(profile, reagent, None, ledger),
                               _run_curated(profile, cfg))


_D37CL = 1.9970499

# The `atmospheric` known species that must be corroborated before they are
# LOCKED: both carry sulfur, so a ³⁴S twin is available as evidence, and both sit
# at low m/z where a TOF centroid is routinely a blend (on a coastal TOF campaign the m/z 94.98
# MSA position is a comb of 4-6 persistent slices inside one FWHM, none carrying a
# ³⁴S twin). The C0 nitrogen acids beside them are NOT gated: they have no
# diagnostic heavy isotope to demand, and they are reagent-adjacent ions the
# source produces in every spectrum. Formulas in peaky's canonical Hill order.
_ATMOS_CORROBORATE = frozenset({"H2O4S", "CH4O3S"})

#: the pass-0 families whose rule DEMANDS corroboration beyond the exact mass
#: (a second ion channel, or the element's own envelope -- the silanediols'
#: Si M+1 line at >= SI_M1_MIN_FRAC of its prediction, `_si_m1_consistent`);
#: every other family commits on exact mass alone (the PFCAs, the
#: nitroaromatics, the C0 acids, reactive iodine ...)
CORROBORATED_KNOWN_FAMILIES = frozenset({"organophosphate", "organothiophosphate", "indoor_sulfur",
                                         "cyclosiloxane", "chlorinated_paraffin",
                                         "contaminant:silanediol"})


def known_demands_corroboration(family, formula) -> bool:
    """Whether the pass-0 rule of this known species asks for more than the
    exact mass: its family is one of CORROBORATED_KNOWN_FAMILIES, or it is one
    of the gated atmospheric species (`_ATMOS_CORROBORATE`, compared in
    canonical Hill order whatever spelling the record carries). The batch's
    known-species cap (assign_batch.lock_known_species) applies to these
    species, and to them only."""
    if str(family or "") in CORROBORATED_KNOWN_FAMILIES:
        return True
    try:
        hill = C.format_formula(C.parse_formula(str(formula or "")))
    except Exception:  # noqa: BLE001 -- an unparseable formula: not a gated species
        return False
    return hill in _ATMOS_CORROBORATE


_RECOVERABLE_KNOWN_FAMS = {"chlorinated_paraffin"}


# the twin test lives in assignment/satellites.py (the tier engine reads it too);
# the names pass 0 has always used keep resolving here
_twin_element = _SAT.twin_element
_TWIN_LINES = _SAT.TWIN_LINES
TWIN_REFUTE_X_FLOOR = _SAT.TWIN_REFUTE_X_FLOOR
TWIN_MIN_FRAC = _SAT.TWIN_MIN_FRAC
_TWIN_PPM = _SAT.TWIN_PPM


def _twin_verdict(ledger: pd.DataFrame, pid, counts: dict, cfg: PassConfig) -> dict:
    """What a refused single-channel known claim leaves behind, judged on the
    LEDGER, never on the scorer's silence (`satellites.twin_verdict`, which the
    tier engine applies to every committed heteroatom row as well): `refuted`
    when a diagnostic line the file could show (predicted at >=
    TWIN_REFUTE_X_FLOOR x the resolved gate) is absent from the ledger or sits
    under TWIN_MIN_FRAC of its predicted height; `deferred` otherwise -- no twin
    element at all (a composition monoisotopic in every heteroatom), no resolved
    gate, every line predicted under the multiple (absent: untestable; present:
    support, its ratio censored), or every testable line present and consistent
    (the scorer did not credit it, but the ledger holds it). The batch pools
    these verdicts across files (assign_batch.lock_known_species): silence never
    votes against a species, a refutation does. Returns the four fields a
    `known_lead` records: verdict, twin, why, summary.

    Measured on a 10-file uronium batch: the D5 cyclosiloxane urea adduct shows
    the 29Si line at 0.16-0.22x and the 30Si line at 0.10-0.17x the parent in
    EVERY file (predicted 0.26 / 0.15), yet the scorer credited the envelope in
    two files only -- a scorer-based verdict called the other eight refutations."""
    try:
        floor = cfg.height_cutoff
    except Exception:                                    # noqa: BLE001 -- unresolved gate
        floor = None
    v = _SAT.twin_verdict(ledger, pid, counts, floor, prefix="single channel; ", ppm=_SAT.twin_ppm(cfg))
    return {k: v[k] for k in ("verdict", "twin", "why", "summary")}


def _record_known_lead(ledger: pd.DataFrame, pid, *, formula: str, fam: str, lbl: str,
                       adduct: str, ion_formula, mz: float, ppm, ion_score, channels: int,
                       verdict: str, why: str, twin: str | None = None,
                       summary: str | None = None) -> None:
    """Stamp `known_lead` on the peak's ledger row: the known-species reading
    pass 0 anchored on-cal in this file but did not commit, with its `verdict`
    (`deferred` = the file could not test it; `refuted` = it tested it and it
    failed), `why` (with this file's numbers) and `summary` (the same reason
    without them, so the batch can count files per reason on the merged row).
    One JSON record per peak; a peak is one ion, so the
    first refused claim on it stands. The row itself is untouched otherwise --
    the grid may still assign it -- and the batch reads the record back
    (assign_batch.known_evidence) to decide the species once, by evidence.
    Every refused claim is also noted as a blocked reading of the peak
    (blocked.note; `pass0:<verdict>: <summary>`)."""
    BL.note(pid, f"pass0:{verdict}: {BL.short(summary or why)}", neutral=formula, adduct=adduct,
            ion=ion_formula, score=ion_score, ppm=ppm)
    if "known_lead" not in ledger.columns:
        ledger["known_lead"] = pd.NA
    idx = ledger.index[ledger["peak_id"] == pid]
    if not len(idx) or pd.notna(ledger.at[idx[0], "known_lead"]):
        return
    ledger.at[idx[0], "known_lead"] = json.dumps({
        "formula": formula, "family": fam, "label": lbl, "adduct": adduct,
        "ion_formula": None if ion_formula is None or pd.isna(ion_formula) else str(ion_formula),
        "mz": round(float(mz), 5),
        "ppm": None if ppm is None or pd.isna(ppm) else round(float(ppm), 3),
        "ion_score": None if ion_score is None or pd.isna(ion_score) else round(float(ion_score), 3),
        "channels": int(channels), "verdict": verdict, "twin": twin, "why": why,
        "summary": summary or why})


#: the pass-0 family of a carried-over reading (PassConfig.carried_readings): a class, never a compound
#: (evidence.KNOWN_FAMILY_SCOPE reads an unlisted family as a class)
CARRIED_FAMILY = "carried_over"


def run_pass0_known(
    client,
    sample_id: str,
    ledger: pd.DataFrame,
    profile,
    cfg: PassConfig,
    adducts: list[str],
    *,
    score_fn=None,
    log=print,
) -> dict:
    """Pass 0 -- assign explicit KNOWN species (contaminant series + small
    atmospheric acids/radicals) before the organic passes run. Mascope scores
    the compositions (its isotope model covers 29Si/30Si + the reagent
    halogen); commits are LOCKED so pass 1 cannot displace them with grid CHO
    fits. Each still passes the mass gate (|ppm - prior_offset| <= cfg.pass0_ppm,
    2.0 by default) and the 81Br-twin consistency check, so a composite
    collision is refused, not locked."""
    score_fn = score_fn or IO.score_candidates
    out = {"committed": 0, "locked": 0, "iso_attached": 0}
    # `profile` here is the CONTEXT profile (assign.run resolves the reagent's
    # context and threads that), so the context key is its label, not a
    # `.context` attribute (which only the ReagentProfile has).
    registry = _known_species(
        getattr(profile, "polarity", "negative"), getattr(profile, "label", None)
    )
    label_of = {f: (fam, lbl) for fam, d in registry.items() for f, lbl in d.items()}
    known = frozenset(label_of)
    # CARRIED-OVER readings (PassConfig.carried_*: another reagent's clusters the batch located in its own
    # spectra): scored on the carried channels' mechanisms; a carried channel's row stands only for a located
    # reading (a known species is not opened there: a bromide cluster's 81Br twin sits where a chlorinated known
    # species' 37Cl line would, so one file's C10H18Cl4.NO3- out-voted the files reading C10H15NO7.Br-), and a
    # located-only formula is never committed on the run's own channels
    carried = {(str(n), str(a)): str(lbl) for n, a, lbl in (getattr(cfg, "carried_readings", ()) or ())}
    carried_mech = list(getattr(cfg, "carried_mechanism_ids", None) or [])
    carried_ads = {a for _, a in carried} | {str(a) for a in (getattr(cfg, "carried_channels", ()) or ())}
    if not carried_mech:
        carried, carried_ads = {}, set()
    for (n, _a), lbl in carried.items():
        label_of.setdefault(n, (CARRIED_FAMILY, lbl))
    formulas = sorted(label_of)
    if not formulas:  # positive mode: pass 0 is a no-op
        log(
            f"[pass0] no known-species list for polarity="
            f"{getattr(profile, 'polarity', 'negative')!r}; skipping"
        )
        return out
    mech_ids = cfg.mechanism_ids
    if carried_mech and mech_ids is not None:
        mech_ids = list(mech_ids) + [m for m in carried_mech if m not in mech_ids]
    scored = score_fn(client, sample_id, formulas, mechanism_ids=mech_ids)
    if scored is None or len(scored) == 0:
        log("[pass0] WARNING scoring returned EMPTY for the known-species list")
        out["scoring_empty"] = True
        return out
    if carried_ads:
        # every scored row -- base ions, their lines, what the isotope recovery re-anchors -- stands on the rule
        _ad = scored.apply(_mech_to_adduct, axis=1)
        _on = _ad.isin(carried_ads)
        _kf = scored["compound_formula"].astype(str)
        _ok = (_on & pd.Series([(f, a) in carried for f, a in zip(_kf, _ad)], index=scored.index, dtype=bool)) \
            | (~_on & _kf.isin(known))
        out["carried"] = int((_on & _ok & scored["is_base"].fillna(False).astype(bool)).sum())
        scored = scored[_ok]
    base = scored[
        scored["is_base"]
        & scored["sample_peak_id"].notna()
        & scored["ion_score"].notna()
    ]
    # cross-channel corroboration count (on-cal): how many distinct ion channels
    # each known formula matches. Monoisotopic-P organophosphates require >=2.
    if "mechanism_id" in base.columns:
        _onc = base[
            (pd.to_numeric(base["ppm_error"], errors="coerce") - cfg.prior_offset).abs()
            <= cfg.pass0_ppm
        ]
        ope_channels = (
            _onc.groupby("compound_formula")["mechanism_id"].nunique().to_dict()
        )
    else:
        ope_channels = {}
    kids = scored[
        (~scored["is_base"])
        & scored["sample_peak_id"].notna()
        & (pd.to_numeric(scored["iso_score"], errors="coerce").fillna(0) > 0.4)
    ]
    # A matched DIAGNOSTIC heavy-isotope satellite (³⁴S / ³⁷Cl / ⁸¹Br) is
    # INDEPENDENT corroboration that a pure phosphate ester (monoisotopic in every
    # atom) lacks: the envelope both confirms the heteroatom count and refutes a
    # single-channel mass coincidence, so it substitutes for the >=2-channel
    # requirement below (e.g. des-ethyl malathion, seen only as [M+H]+, is ³⁴S-
    # confirmed). ¹³C is DELIBERATELY EXCLUDED -- every carbon-bearing formula has
    # a ¹³C line, so it refutes nothing and must never license an off-grid P.
    _DIAG_ISO = ("34S", "37Cl", "81Br")
    iso_confirmed = set(
        kids[kids["iso_label"].astype(str).str.contains("|".join(_DIAG_ISO), na=False)][
            "compound_formula"
        ].unique()
    )
    # silicon IS isotope-confirmable (29Si 4.7 %, 30Si 3.1 % per Si): for the
    # methylsiloxane family a matched 29Si/30Si envelope stands in for the 2nd
    # channel (the Si-count M+1 consistency check below still applies)
    iso_confirmed_si = set(
        kids[kids["iso_label"].astype(str).str.contains("29Si|30Si", na=False)][
            "compound_formula"
        ].unique()
    )
    mzs = ledger["mz"]
    # the commit contract (satellites.own_line_verdict; Orbitrap-class, inert elsewhere)
    line_gate = _SAT.LineGate(ledger, cfg)
    for _, r in base.iterrows():
        ppm = r["ppm_error"]
        # the known-list privilege still requires the MASS, but judged against the
        # rough offset (cfg.prior_offset) so a uniformly-shifted instrument (e.g.
        # -1.9 ppm) doesn't drop on-trend contaminants and hand the peak to an
        # off-trend CHO mass-fit (the silanediol-vs-C5H10O6 collision at -1.9 ppm).
        if ppm is None or pd.isna(ppm) or abs(float(ppm) - cfg.prior_offset) > cfg.pass0_ppm:
            if BL.active() and ppm is not None and pd.notna(ppm):
                BL.note(r["sample_peak_id"],
                        f"pass0:ppm {abs(float(ppm) - cfg.prior_offset):.1f}>{cfg.pass0_ppm:.1f}",
                        neutral=r["compound_formula"], adduct=_mech_to_adduct(r), ion=r["ion_formula"],
                        score=r["ion_score"], ppm=ppm)
            continue
        pid = r["sample_peak_id"]
        try:
            if L.role_of(ledger, pid) != L.ROLE_UNEXPLAINED:
                continue
            fam, lbl = label_of[r["compound_formula"]]
            if carried and (r["compound_formula"], _mech_to_adduct(r)) in carried:
                # a located reading on its carried channel: the batch's own find, whatever the formula's family
                fam, lbl = CARRIED_FAMILY, carried[(r["compound_formula"], _mech_to_adduct(r))]
            _cnt = C.parse_formula(r["compound_formula"])
            # the record a refused claim leaves on the peak (`known_lead`): the
            # batch pools it with the other files' commits and leads and decides
            # the species once, by evidence (assign_batch.lock_known_species)
            _lead = functools.partial(
                _record_known_lead, ledger, pid, formula=r["compound_formula"],
                fam=fam, lbl=lbl, adduct=_mech_to_adduct(r),
                ion_formula=r["ion_formula"], mz=float(r["sample_peak_mz"]),
                ppm=ppm, ion_score=r["ion_score"],
                channels=ope_channels.get(r["compound_formula"], 0))
            # self-twin consistency: a [M+Br]- contaminant claim must own a
            # consistent 81Br twin of its OWN. v25 lesson: silanediol n=1
            # (170.9482) collided with lactic acid's 81Br child (170.9485);
            # the 12k cps peak's twin at 172.946 was 427 cps (ratio 0.04) --
            # the peak belongs to the lactic-acid envelope, not the
            # contaminant. A composite minor component cannot be LOCKED.
            if "Br" in str(r["ion_formula"]):
                i0 = ledger.index[ledger["peak_id"] == pid][0]
                m0 = float(ledger.at[i0, "mz"])
                h0 = float(ledger.at[i0, "height"])
                tw = _peak_near(mzs, m0 + _DBR, ppm=8.0)
                rt = (float(ledger.at[tw, "height"]) / h0) if tw is not None else 0.0
                if not (0.5 <= rt <= 1.7):
                    log(
                        f"[pass0] skip {r['compound_formula']} @{m0:.4f}: "
                        f"own-81Br-twin ratio {rt:.2f} inconsistent "
                        f"(composite or wrong claim)"
                    )
                    _lead(verdict="refuted", twin="Br",
                          why=f"own 81Br twin ratio {rt:.2f} outside 0.5-1.7 (composite or wrong claim)",
                          summary="own 81Br twin ratio inconsistent (composite or wrong claim)")
                    continue
            # organophosphates are monoisotopic in P -> require >=2 ion channels
            # (e.g. [M+H]+ AND [M+(urea)H]+) before locking, since there is no
            # isotope twin to confirm a single-channel mass coincidence. The one
            # accepted substitute for the 2nd channel is a confirmed DIAGNOSTIC
            # heavy-isotope envelope (³⁴S / ³⁷Cl / ⁸¹Br) -- independent evidence a
            # phosphate ester cannot forge. Generic across families (a chlorinated
            # thiophosphate qualifies via ³⁷Cl, not just malathion via ³⁴S); ¹³C is
            # excluded upstream in `iso_confirmed`.
            _iso_ok = r["compound_formula"] in iso_confirmed
            if (
                fam == "cyclosiloxane"
                and ope_channels.get(r["compound_formula"], 0) < 2
                and r["compound_formula"] not in iso_confirmed_si
            ):
                log(
                    f"[pass0] skip {r['compound_formula']} @{float(r['sample_peak_mz']):.4f}: "
                    "single ion channel, no 29Si/30Si envelope (methylsiloxane needs "
                    ">=2 channels or the Si envelope)"
                )
                _lead(**_twin_verdict(ledger, pid, _cnt, cfg))
                continue
            if (
                (fam in ("organophosphate", "organothiophosphate", "indoor_sulfur")
                 or r["compound_formula"] in _ATMOS_CORROBORATE)
                and ope_channels.get(r["compound_formula"], 0) < 2
                and not _iso_ok
            ):
                log(
                    f"[pass0] skip {r['compound_formula']} @{float(r['sample_peak_mz']):.4f}: "
                    f"single ion channel, no diagnostic-isotope (³⁴S/³⁷Cl/⁸¹Br) envelope ("
                    + ("H2SO4 / MSA need >=2 channels or a ³⁴S twin"
                       if r["compound_formula"] in _ATMOS_CORROBORATE
                       else "an off-grid S species needs >=2 channels or a ³⁴S twin"
                       if fam == "indoor_sulfur"
                       else "P needs >=2 channels or an isotope twin")
                    + " to corroborate)"
                )
                _lead(**_twin_verdict(ledger, pid, _cnt, cfg))
                continue
            tag = (
                "atmospheric"
                if fam == "atmospheric"
                else "reactive-iodine"
                if fam == "reactive_iodine"
                else "nitroaromatic"
                if fam == "nitroaromatic"
                else "organophosphate"
                if fam == "organophosphate"
                else "organothiophosphate"
                if fam == "organothiophosphate"
                else "perfluoroacid"
                if fam == "perfluoroacid"
                else "chlorinated-paraffin"
                if fam == "chlorinated_paraffin"
                else "ambient"
                if fam == "ambient_inorganic"
                else "easyic-hydride"
                if fam == "easyic_hydride"
                else "methylsiloxane"
                if fam == "cyclosiloxane"
                else "indoor-sulfur"
                if fam == "indoor_sulfur"
                else "carried-over cluster"
                if fam == CARRIED_FAMILY
                else "contaminant"
            )
            # this ION's own scored satellites (C11+c, I7): the scorer returns the
            # lines of every ion of a known compound, and keyed on the compound
            # alone an ion took its OTHER ions' lines -- HNO4's nitrate cluster the
            # 81Br line of HNO4.Br- 18.93 Da up, a PFCA's [M+NO3]- its bromide
            # cluster's, TPPO's urea adduct its [M+H]+ ion's 13C 59 Da below
            fam_kids = kids[(kids["compound_formula"] == r["compound_formula"])
                            & (kids["ion_formula"] == r["ion_formula"])]
            n_kids = int((fam_kids["sample_peak_id"] != pid).sum())
            # The Mascope-scored satellites this commit RESTS ON -- the ion's own
            # (above): what the chlorinated-paraffin gate and the confidence below
            # count, what the attach loop hangs under this M0, and what is recorded
            # in `isotopologues` (same {label, score, peak_id} shape core.py's
            # `_iso_list` writes, empty exactly when the ion matched no satellite).
            # The single-channel P / S / Si gates above (`iso_confirmed`,
            # `iso_confirmed_si`) stay keyed on the compound: an envelope of ANY of
            # its ions shows the compound is there; they license the commit, the
            # ion's own lines are its evidence.
            _iso_ev = [
                {
                    "label": k["iso_label"],
                    "score": _f(k["iso_score"]),
                    "peak_id": k["sample_peak_id"],
                }
                for _, k in fam_kids.iterrows()
                if k["sample_peak_id"] != pid
            ]
            # chlorinated paraffins (Cl is off the organic grid at Cl>2): commit ONLY
            # when the ³⁷Cl envelope is confirmed (>=2 matched ³⁷Cl satellites), so a
            # CnHmClx mass coincidence is rejected. Cl IS isotope-confirmable (unlike
            # monoisotopic F/P), and the server's aggregate score is artificially low
            # for ¹⁵N-labelled poly-Cl (¹⁴N phantoms + wide envelope), so we lock on
            # the isotope evidence instead of the depressed compound_score.
            if fam == "chlorinated_paraffin" and n_kids < 2:
                log(
                    f"[pass0] skip {r['compound_formula']} @{float(r['sample_peak_mz']):.4f}: "
                    f"³⁷Cl envelope not confirmed (n_kids={n_kids})"
                )
                _lead(**_twin_verdict(ledger, pid, _cnt, cfg))
                continue
            # silanediol / any Si-rich known species: the 29Si M+1 must MATCH the Si
            # count, not merely exist. A high-O organic is mass-degenerate with a Si_k
            # oligomer; if the M+1 is too small the Si is over-claimed -> skip, leaving
            # the peak for the organic grid (the C10H18O11 vs C8H26O5Si4 case @393).
            _c0 = C.parse_formula(r["compound_formula"])
            if _c0.get("Si", 0) > 0:
                _ix = ledger.index[ledger["peak_id"] == pid]
                _m0h = (
                    float(ledger.at[_ix[0], "height"])
                    if len(_ix) and pd.notna(ledger.at[_ix[0], "height"])
                    else 0.0
                )
                if not _si_m1_consistent(
                    ledger,
                    float(r["sample_peak_mz"]),
                    _m0h,
                    _c0.get("Si", 0),
                    _c0.get("C", 0),
                ):
                    log(
                        f"[pass0] skip {r['compound_formula']} @{float(r['sample_peak_mz']):.4f}: "
                        f"29Si M+1 too small for Si{_c0.get('Si', 0)} (over-claimed; likely "
                        "a high-O organic) -- left for the grid"
                    )
                    out["si_underclaimed"] = out.get("si_underclaimed", 0) + 1
                    # the gate judged the picked M+1 against a BLENDED 29Si+13C
                    # prediction; the lead is judged on the resolved lines (the
                    # 29Si line alone, and the 30Si line) like every other refusal
                    _lead(**_twin_verdict(ledger, pid, _c0, cfg))
                    continue
            # the commit contract: a known S / Cl / Br / Si species whose own line
            # the file would show (predicted at >= COMMIT_LINE_X_FLOOR x the gate)
            # and does not is not locked here. Its lead votes against the species
            # at the batch only where the line was predicted at the twin test's
            # own TWIN_REFUTE_X_FLOOR (a refutation); under it the lead is
            # 'deferred' -- the per-file list censors such a line.
            lv = line_gate.row_verdict(ledger, pid, r["compound_formula"], r["ion_formula"])
            if lv["verdict"] == _SAT.LG_REFUSED:
                xs = [rec["x"] for rec in lv["lines"] if rec["status"] in ("absent", "low")]
                hard = bool(xs) and max(xs) >= _SAT.TWIN_REFUTE_X_FLOOR
                out["line_refused"] = out.get("line_refused", 0) + 1
                log(f"[pass0] skip {r['compound_formula']} @{float(r['sample_peak_mz']):.4f}: its own "
                    f"line is absent where the file would show it ({lv['why']})")
                _lead(verdict="refuted" if hard else "deferred",
                      twin=next((el for el, ev in lv["elements"].items() if ev == _SAT.LG_REFUSED), None),
                      why=lv["why"],
                      summary=("own diagnostic line absent where predicted above the floor" if hard else
                               f"own diagnostic line absent, predicted under {_SAT.TWIN_REFUTE_X_FLOOR:g}x "
                               "the floor (censored)"))
                _SAT.record_refusal(ledger, pid, reading=f"{r['compound_formula']} {_mech_to_adduct(r)}",
                                    route=f"pass 0 known:{fam}", why=lv["why"], ion=r.get("ion_formula"),
                                    score=r.get("ion_score"), ppm=r.get("ppm_error"))
                continue
            conf = (
                f"Good ({tag})"
                if float(r["ion_score"]) >= 0.7 or n_kids >= 2
                else f"Low ({tag})"
            )
            # easyic_hydride is scored as the RADICAL's bare cation (the only
            # mechanism-mapped reading of the ion) but committed as the parent
            # alcohol's [M-H]+ -- the MEANINGFUL neutral (see _known_species).
            _neutral, _adduct = r["compound_formula"], _mech_to_adduct(r)
            if fam == "easyic_hydride":
                _dh = C.parse_formula(_neutral)
                _dh["H"] = _dh.get("H", 0) + 1
                _neutral, _adduct = C.format_formula(_dh), "[M-H]+"
            L.commit_assignment(
                ledger,
                pid,
                neutral_formula=_neutral,
                adduct=_adduct,
                ion_formula=r["ion_formula"],
                ion_score=float(r["ion_score"]),
                compound_score=_f(r.get("compound_score")),
                ppm_error=float(ppm),
                pass_no=0,
                method=f"known:{fam}",
                confidence=conf,
                isotopologues=_iso_ev,
                commentary=(
                    f"Pass 0 (known {tag}): {_neutral} "
                    f"{_adduct} = {lbl}, ppm "
                    f"{float(ppm):.2f}, ion score {float(r['ion_score']):.2f}"
                    + (
                        "; excluded from the organic grid (radical / C0 inorganic)"
                        if fam == "atmospheric"
                        else "; H-poor nitroaromatic blocked by the ambient "
                        "VK floor/DBE ceiling -- assigned as a known BrC tracer"
                        if fam == "nitroaromatic"
                        else "; organophosphate contaminant (P off the grid); "
                        f"corroborated across {ope_channels.get(r['compound_formula'], 0)} "
                        "ion channels (monoisotopic P, no isotope twin)"
                        if fam == "organophosphate"
                        else "; organothiophosphate/-dithioate pesticide (P off the "
                        "grid, S above grid max); corroborated by "
                        + (
                            f"{ope_channels.get(r['compound_formula'], 0)} ion channels"
                            if ope_channels.get(r["compound_formula"], 0) >= 2
                            else "a confirmed diagnostic-isotope (³⁴S/³⁷Cl/⁸¹Br) "
                            "envelope (single channel)"
                        )
                        if fam == "organothiophosphate"
                        else "; perfluorocarboxylic acid (F off the grid); "
                        "known PFCA series formula, exact-mass committed"
                        if fam == "perfluoroacid"
                        else "; chlorinated paraffin (Cl off the grid); ³⁷Cl "
                        f"envelope confirmed ({n_kids} satellites), isotope-locked"
                        if fam == "chlorinated_paraffin"
                        else "; volatile methylsiloxane (PDMS monomer/oligomer, "
                        "indoor/lab contaminant); corroborated by "
                        + (
                            f"{ope_channels.get(r['compound_formula'], 0)} ion channels"
                            if ope_channels.get(r["compound_formula"], 0) >= 2
                            else "a confirmed 29Si/30Si envelope (single channel)"
                        )
                        if fam == "cyclosiloxane"
                        else "; indoor/rubber organosulfur (S unreachable by the "
                        "positive grid); corroborated by "
                        + (
                            f"{ope_channels.get(r['compound_formula'], 0)} ion channels"
                            if ope_channels.get(r["compound_formula"], 0) >= 2
                            else "a confirmed ³⁴S envelope (single channel)"
                        )
                        if fam == "indoor_sulfur"
                        else "; another reagent's cluster the batch located in its own spectra (carried over)"
                        if fam == CARRIED_FAMILY
                        else ""
                    )
                ),
            )
            out["committed"] += 1
            L.lock_peaks(ledger, [pid])
            out["locked"] += 1
            for _, k in fam_kids.iterrows():
                if k["sample_peak_id"] == pid:
                    continue
                try:
                    L.attach_isotopologue(
                        ledger,
                        k["sample_peak_id"],
                        pid,
                        iso_label=k["iso_label"],
                        iso_match_score=_f(k["iso_score"]),
                    )
                    out["iso_attached"] += 1
                except L.LedgerError:
                    continue
        except L.LedgerError:
            continue
    # isotope-confirmed RECOVERY of known species the server scored too low to
    # anchor (e.g. ¹⁵N-labelled chlorinated paraffins, whose aggregate score
    # collapses so the base ion comes back UNANCHORED and the main loop above --
    # which iterates only server-anchored bases -- never sees it).
    rec = _recover_isotope_locked_known(ledger, scored, label_of, cfg, log=log)
    for k, v in rec.items():
        out[k] = out.get(k, 0) + v
    log(f"[pass0] {out}")
    return out


def _recover_isotope_locked_known(
    ledger: pd.DataFrame,
    scored: pd.DataFrame,
    label_of: dict,
    cfg: PassConfig,
    *,
    anchor_tol: float = 2.0,
    sat_ppm: float = 7.0,
    min_sats: int = 2,
    height_floor: float = 20.0,
    log=print,
) -> dict:
    """Recover an isotope-confirmable KNOWN species (Cl/Br/S family) whose server
    compound_score was too low to anchor a real peak.

    For ¹⁵N-labelled poly-Cl the server's aggregate match_score collapses (the
    ¹⁴N phantom lines + the wide Cl envelope drag it under possible_match_
    threshold), so ``match_compounds`` returns the base ion UNANCHORED
    (sample_peak_id / ppm NaN). ``run_pass0_known``'s main loop only iterates
    server-anchored bases, so those congeners never reach the ³⁷Cl confirmation
    and are left unexplained -- exactly the "too low score on the server" miss.

    Re-anchor against the LEDGER by exact mass (the server's theoretical M0 mz)
    and commit ONLY when BOTH hold:

      * a real, still-unexplained ledger peak sits within ``anchor_tol`` ppm of
        the theoretical M0 mass (offset-aware, like the main loop), AND
      * >= ``min_sats`` ³⁷Cl satellites (M0 + k·Δ³⁷Cl) are present in the ledger.

    This is the SAME isotope evidence the committed congeners passed; only the
    server's depressed aggregate score is bypassed. It cannot fabricate: no real
    peak, or no ³⁷Cl envelope, means no commit. Returns counter deltas
    (committed / locked / iso_attached / recovered) for the caller to fold in."""
    out = {"committed": 0, "locked": 0, "iso_attached": 0, "recovered": 0}
    if scored is None or len(scored) == 0 or "is_base" not in scored.columns:
        return out
    fam_of = {f: fam for f, (fam, _lbl) in label_of.items()}
    is_base = scored["is_base"].fillna(False)
    recoverable = scored["compound_formula"].map(
        lambda f: fam_of.get(f) in _RECOVERABLE_KNOWN_FAMS
    )
    bases = scored[is_base & recoverable]
    if not len(bases):
        return out
    mzs = ledger["mz"]
    for _, r in bases.iterrows():
        cf = r["compound_formula"]
        theo = r.get("theo_mz")
        if theo is None or pd.isna(theo):
            continue
        theo = float(theo)
        # offset-aware exact-mass anchor onto a still-unexplained ledger peak
        i = _peak_near(mzs, theo * (1 + cfg.prior_offset * 1e-6), ppm=anchor_tol)
        if i is None:
            continue
        pid = ledger.at[i, "peak_id"]
        try:
            if L.role_of(ledger, pid) != L.ROLE_UNEXPLAINED:
                continue
        except L.LedgerError:
            continue
        bh = ledger.at[i, "height"]
        if pd.isna(bh) or float(bh) < height_floor:
            continue
        led_ppm = (float(ledger.at[i, "mz"]) - theo) / theo * 1e6
        # ³⁷Cl envelope confirmation against the LEDGER (NOT the server iso_score,
        # which is itself depressed). Server satellite theo_mz preferred, with the
        # M0 + k·Δ³⁷Cl ladder as a fallback; count DISTINCT, still-unexplained
        # ledger peaks so a server/ladder mz that resolve to one peak count once.
        sib = scored[
            (scored["compound_formula"] == cf)
            & (scored["ion_formula"] == r["ion_formula"])
            & (~scored["is_base"].fillna(False))
        ]
        sat_theos = {
            round(float(tm), 3)
            for tm in sib["theo_mz"].dropna()
            if float(tm) > theo + 0.5
        }
        sat_theos.update(round(theo + k * _D37CL, 3) for k in (1, 2, 3, 4))
        sat_pids: list = []
        for tm in sorted(sat_theos):
            j = _peak_near(mzs, tm, ppm=sat_ppm)
            if j is None:
                continue
            jh = ledger.at[j, "height"]
            if pd.isna(jh) or float(jh) < height_floor * 0.5:
                continue
            jpid = ledger.at[j, "peak_id"]
            if jpid == pid or jpid in sat_pids:
                continue
            try:
                if L.role_of(ledger, jpid) == L.ROLE_UNEXPLAINED:
                    sat_pids.append(jpid)
            except L.LedgerError:
                continue
        if len(sat_pids) < min_sats:
            continue
        fam, lbl = label_of[cf]
        sc = _f(r.get("ion_score"))
        adduct = _mech_to_adduct(r)
        L.commit_assignment(
            ledger,
            pid,
            neutral_formula=cf,
            adduct=adduct,
            ion_formula=r["ion_formula"],
            ion_score=(0.0 if sc is None else float(sc)),
            compound_score=_f(r.get("compound_score")),
            ppm_error=float(led_ppm),
            pass_no=0,
            method=f"known:{fam}",
            confidence="Good (chlorinated-paraffin, recovered)",
            # this commit rests ENTIRELY on the ³⁷Cl envelope (the server score was
            # too low to anchor), so the envelope belongs on the row. Confirmed
            # against the LEDGER rather than the server, hence no per-line score --
            # the same distinction the commentary draws.
            isotopologues=[
                {"label": "37Cl", "score": None, "peak_id": spid}
                for spid in sat_pids
            ],
            commentary=(
                f"Pass 0 (known chlorinated-paraffin, RECOVERED): {cf} "
                f"{adduct} = {lbl}, ppm {led_ppm:.2f}; the server "
                f"compound_score ({_f(r.get('compound_score'))}) was too low "
                "to anchor a peak (¹⁵N-phantom / wide-envelope depression), "
                "so it was exact-mass anchored to the ledger and "
                f"isotope-locked on its ³⁷Cl envelope ({len(sat_pids)} "
                "satellites)."
            ),
        )
        out["committed"] += 1
        out["recovered"] += 1
        L.lock_peaks(ledger, [pid])
        out["locked"] += 1
        for spid in sat_pids:
            try:
                L.attach_isotopologue(ledger, spid, pid, iso_label="37Cl")
                out["iso_attached"] += 1
            except L.LedgerError:
                continue
    return out


def run_pass5_completion(
    client,
    sample_id: str,
    ledger: pd.DataFrame,
    profile,
    cfg: PassConfig,
    adducts: list[str],
    *,
    score_fn=None,
    log=print,
) -> dict:
    """Pass 5 -- known-neutral completion. Opens NO new formula space: it only
    proposes neutrals the run already believes, onto unexplained peaks that are

      (a) cross-channel partners: another registered adduct of an assigned
          neutral (e.g. the [M+Br]- of a Good [M-H]- compound, TFA's [M-H]-), or
      (b) series-gap members: a CH2-bracketed gap inside an assigned homolog
          ladder (the C2/C5/C6 hydroxy-acid ladder whose missing C3 rung,
          C3H6O3.Br- at 10.3k cps, was the biggest unexplained peak of v20).

    Mascope still scores every proposal (its ppm/isotope attribution is
    authoritative) and the normal commit gates apply; 'completion' in the
    method name grants the pattern-evidence band, since the evidence is an
    independently assigned neutral."""
    score_fn = score_fn or IO.score_candidates
    out = {"committed": 0, "locked": 0, "iso_attached": 0}
    m0 = ledger[ledger["role"] == L.ROLE_M0].dropna(subset=["neutral_formula"])
    anchors = m0[m0["confidence"].astype(str).str.startswith(("High", "Good"))]
    assigned = set(anchors["neutral_formula"])
    if not assigned:
        log("[pass5] no High/Good anchors; skipping")
        return out
    un = ledger[ledger["role"] == L.ROLE_UNEXPLAINED]
    gadducts = [a for a in adducts if a in C.ADDUCT_SHIFTS]

    def un_peak_near(target: float):
        if not len(un):
            return None
        d = (un["mz"] - target).abs()
        i = d.idxmin()
        return (
            un.at[i, "peak_id"] if d.loc[i] <= target * cfg.search_ppm * 1e-6 else None
        )

    targets: dict[str, set] = {}
    n_cross = n_gap = 0
    # (a) cross-channel partners of assigned neutrals (sorted: never walk a set)
    for nf in sorted(assigned):
        for ad in gadducts:
            try:
                pid = un_peak_near(C.ion_mz(nf, ad))
            except Exception:
                continue
            if pid is not None:
                targets.setdefault(nf, set()).add(pid)
                n_cross += 1
    # (b) CH2-bracketed gaps between assigned ladder anchors
    for nf in sorted(assigned):
        for k in (2, 3):
            if G.formula_add(nf, "CH2", k) not in assigned:
                continue
            for j in range(1, k):
                mid = G.formula_add(nf, "CH2", j)
                if not mid or mid in assigned or not C.dbe_ok(mid)[0]:
                    continue
                for ad in gadducts:
                    pid = un_peak_near(C.ion_mz(mid, ad))
                    if pid is not None:
                        targets.setdefault(mid, set()).add(pid)
                        n_gap += 1
    if not targets:
        log("[pass5] no completion targets")
        return out
    only = set().union(*targets.values())
    log(
        f"[pass5] {len(targets)} known neutrals -> {len(only)} target peaks "
        f"({n_cross} cross-channel, {n_gap} series-gap)"
    )
    scored = score_fn(
        client, sample_id, sorted(targets), mechanism_ids=cfg.mechanism_ids
    )
    if scored is None or len(scored) == 0:
        log(
            f"[pass5] WARNING scoring returned EMPTY for {len(targets)} known "
            f"neutrals -- server likely degraded; completion skipped"
        )
        out["scoring_empty"] = True
        return out
    arb = arbitrate(scored, cfg, ledger=ledger)
    s = commit_winners(
        ledger,
        arb,
        pass_no=5,
        method="completion:known-neutral",
        context=profile.label,
        cfg=cfg,
        lock=False,
        min_raw_score=cfg.tau_suspect,
        confidence_suffix="completion",
        claim_unexplained_only=True,
        only_peaks=only,
    )
    log(f"[pass5] {s}")
    return s


def build_ranges(
    profile: X.ContextProfile,
    pre,
    *,
    include_N: bool,
    extra_elements: dict[str, tuple[int, int]] | None = None,
    o_max: int | None = None,
    c_max: int | None = None,
) -> dict[str, tuple[int, int]]:
    """Build a NEUTRAL-formula grid box.

    Pass 1/2 are CHO(N) only: heteroatoms are NOT auto-added from the (noisy)
    prescan -- they enter the neutral exclusively via `extra_elements` (Pass 3
    contaminant families). This is what prevents the [M+Br]- alias from being
    mis-read as a brominated neutral: in a Br-CIMS sample the Br lives in the
    ADDUCT, not the neutral. The prescan only caps C here.

    The box width defaults to the context's grid_c_max / grid_o_max (40 / 30 for
    the ambient Br-CIMS profiles; wider for a heavier positive source like
    urea-CIMS). An explicit c_max / o_max argument overrides the profile.
    """
    if o_max is None:
        o_max = getattr(profile, "grid_o_max", 30)
    if c_max is None:
        c_max = getattr(profile, "grid_c_max", 40)
    cmax = c_max
    if pre is not None and getattr(pre, "estimated_max_C", 0):
        cmax = min(c_max, max(12, pre.estimated_max_C + 4))
    r = {
        "C": (0, cmax),
        "H": (0, cmax * 2 + 4),
        "O": (0, o_max),
        "N": (0, profile.max_N if include_N else 0),
        "S": (0, 0),
        "P": (0, 0),
        "Si": (0, 0),
        "F": (0, 0),
        "Cl": (0, 0),
        "Br": (0, 0),
        "I": (0, 0),
    }
    if extra_elements:
        for el, (lo, hi) in extra_elements.items():
            cap = getattr(profile, f"max_{el}", hi) or hi
            r[el] = (lo, min(hi, cap))
    return r


def ranges_to_string(r: dict[str, tuple[int, int]]) -> str:
    return " ".join(f"{el}{lo}-{hi}" for el, (lo, hi) in r.items() if hi > 0)


def _resolve_hx_clusters(
    client,
    sample_id: str,
    ledger: pd.DataFrame,
    profile,
    cfg: PassConfig,
    reagent: str,
    hx: str,
    *,
    log=print,
) -> dict:
    """Explain unassigned peaks as anchor.HX clusters (Y.HBr.Br- etc.).

    For each anchor Y, the cluster composition X = Y+HX under [M+X]- is scored
    by Mascope (identical ion to the covalent alias), but committed with
    neutral = Y and adduct = '[M+HX+X]-' so the target list reports the real
    analyte, with commentary naming the cluster interpretation."""
    out = {"committed": 0, "locked": 0, "iso_attached": 0, "claimed_formulas": set()}
    anchors = ledger.loc[ledger["role"] == L.ROLE_M0, ["peak_id", "neutral_formula"]]
    anchor_by_formula = dict(zip(anchors["neutral_formula"], anchors["peak_id"]))
    if not anchor_by_formula:
        return out
    adduct = f"[M+{reagent}]-"
    if adduct not in C.ADDUCT_SHIFTS:
        return out
    # cluster bases: anchors plus their +/-CH2 homologs (GKA-validated bridge --
    # e.g. glutaric sits between anchored succinic and adipic acids).
    ys: dict[str, tuple[object, str]] = {
        y: (apid, "anchor") for y, apid in anchor_by_formula.items()
    }
    for y, apid in anchor_by_formula.items():
        for s in (+1, -1):
            y2 = G.formula_add(y, "CH2", s)
            if y2 and y2 not in ys:
                keep, _ = X.filter_by_context(y2, profile)
                if keep:
                    ys[y2] = (apid, f"homolog of anchor {y} ({s:+d}CH2)")
    tgt = _target_peaks(ledger, cfg)
    # propose: peak mz near ANY isotopologue line of Y+HX under [M+X]- is fine;
    # at minimum the base line within series ppm
    proposals: dict[str, tuple[str, object, str]] = {}  # X -> (Y, anchor_pid, note)
    tmz = sorted(tgt["mz"].tolist())
    import bisect as _bs

    for y, (apid, note) in ys.items():
        x = G.formula_add(y, hx, +1)
        if not x:
            continue
        theo = C.ion_mz(x, adduct)
        # accept proposal if a target peak sits at the base line OR the +2
        # heavy-isotope line (Br2 envelopes often have the base line weak)
        for line in (theo, theo + 1.99795):
            tol = line * cfg.series_ppm * 1e-6
            j = _bs.bisect_left(tmz, line - tol)
            if j < len(tmz) and tmz[j] <= line + tol:
                proposals[x] = (y, apid, note)
                break
    if not proposals:
        return out
    scored = IO.score_candidates(
        client, sample_id, sorted(proposals), mechanism_ids=cfg.mechanism_ids
    )
    if len(scored) == 0:
        return out
    n_committed = 0
    n_iso = 0
    want_x = scored["compound_formula"].isin(proposals)
    for (x, ion_f), grp in scored[want_x].groupby(["compound_formula", "ion_formula"]):
        # only the CLUSTER ion form (reagent count = neutral's + 1 from adduct)
        if (
            C.parse_formula(ion_f).get(reagent, 0)
            != C.parse_formula(x).get(reagent, 0) + 1
        ):
            continue
        y, apid, note = proposals[x]
        brow = grp[grp["is_base"]].iloc[0] if grp["is_base"].any() else None
        if brow is None:
            continue
        ion_score = brow["ion_score"]
        if pd.isna(ion_score) or float(ion_score) < cfg.series_min_score:
            continue
        attributed_iso = grp[
            (~grp["is_base"])
            & grp["sample_peak_id"].notna()
            & (pd.to_numeric(grp["iso_score"], errors="coerce").fillna(0) > 0.4)
        ]
        # target peak: base-line attribution preferred; for split Br2 envelopes
        # fall back to the ledger peak at the base line's theoretical m/z,
        # requiring at least one Mascope-attributed heavy isotopologue.
        pid = brow["sample_peak_id"]
        ppm_err = _f(brow["ppm_error"])
        envelope_note = ""
        if pid is None or pd.isna(pid):
            if len(attributed_iso) == 0:
                continue
            theo0 = float(brow["theo_mz"])
            tol = theo0 * cfg.series_ppm * 1e-6
            cand = tgt[(tgt["mz"] - theo0).abs() <= tol]
            if len(cand) == 0:
                continue
            pid = cand.sort_values("height", ascending=False)["peak_id"].iloc[0]
            ppm_err = float((cand["mz"].iloc[0] - theo0) / theo0 * 1e6)
            envelope_note = (
                " Base isotopologue attribution recovered from the "
                "heavy-isotope line (split halogen envelope)."
            )
        try:
            if L.is_locked(ledger, pid) or L.role_of(ledger, pid) != L.ROLE_UNEXPLAINED:
                continue
            score = float(ion_score)
            conf = confidence_label(
                score, ppm_err, len(attributed_iso), False, cfg, suffix=f"{hx}-cluster"
            )
            if conf == "Reject":
                continue
            L.commit_assignment(
                ledger,
                pid,
                neutral_formula=y,
                adduct=f"[M+{hx}+{reagent}]-",
                ion_formula=ion_f,
                ion_score=score,
                compound_score=_f(brow["compound_score"]),
                ppm_error=ppm_err,
                pass_no=3,
                method=f"cluster:{hx}",
                confidence=conf,
                commentary=(
                    f"Pass 3 (cluster): {hx} cluster of {y} ({note}, "
                    f"ref peak {apid}); ion {ion_f} scored {score:.2f} "
                    f"by Mascope. Composition identical to covalent {x};"
                    f" cluster reading preferred.{envelope_note}"
                ),
                anchor_peak_id=apid,
                series_unit=hx,
            )
            out["claimed_formulas"].add(x)
            n_committed += 1
            for _, k in attributed_iso.iterrows():
                kp = k["sample_peak_id"]
                if kp == pid:
                    continue
                try:
                    L.attach_isotopologue(
                        ledger,
                        kp,
                        pid,
                        iso_label=k["iso_label"],
                        iso_match_score=_f(k["iso_score"]),
                    )
                    n_iso += 1
                except L.LedgerError:
                    continue
        except L.LedgerError:
            continue
    out["committed"] = n_committed
    out["iso_attached"] = n_iso
    log(f"[pass3:cluster-{hx}] {{'committed': {n_committed}, 'iso_attached': {n_iso}}}")
    return out


def _resolve_acid_i2_clusters(
    client,
    sample_id: str,
    ledger: pd.DataFrame,
    profile,
    cfg: PassConfig,
    *,
    score_fn=None,
    log=print,
) -> dict:
    """Iodide CIMS: explain unassigned peaks as I2 clusters of DEPROTONATED
    acids the run already believes ([A-H+I2]- = A⁻ · I₂).

    I₂⁻· is the brightest reagent ion in an iodide source, and acids A that are
    in the ledger on [M+I]-/[M-H]- ALSO appear as the conjugate base bound to
    I2, at A - H + 2*126.9045 (e.g. [HCOOH-H+I2]- @298.807, [CH3COOH-H+I2]-
    @312.823, [HNO4-H+I2]- @331.792). On the registered channels that ion is
    only reachable as covalent (A-H+I) [M+I]- -- the off-grid organoiodine
    reading the series passes used to invent (CHIO2 et al.) -- while [M+I2]- of
    A-H is an open-shell radical (integer-DBE blocked), so after the off-grid
    fix these peaks sit in the unexplained residual. The iodide analog of
    `_resolve_hx_clusters`, with the DEPROTONATED stoichiometry: score the
    covalent alias X = A - H + I under [M+I]- (the identical ion), commit
    neutral = A, adduct = '[M-H+I2]-'.

    Anchor eligibility: M0 neutrals (plus their context-plausible +/-CH2
    homologs) with an abstractable H, O>=1 AND a C/N/S skeleton atom (acidity
    proxy -- keeps H2O and HCl out) and NO iodine (the poly-iodide space
    belongs to the reagent labeler and pass-0). Claims UNEXPLAINED peaks only,
    so the pass-0 reactive-iodine species (HOI/INO2/ICl/IBr..., committed +
    LOCKED before any of this runs) always keep their I2X- lines: the
    contested inorganic clusters (HOI2-, I2NO2-) were ruled ambient analytes
    on TIME behaviour (docs/REAGENTS.md), and this resolver must never re-read
    them -- the Br organic-acid lesson, inverted."""
    out = {"committed": 0, "locked": 0, "iso_attached": 0, "claimed_formulas": set()}
    anchors = ledger.loc[ledger["role"] == L.ROLE_M0, ["peak_id", "neutral_formula"]]
    anchor_by_formula = dict(zip(anchors["neutral_formula"], anchors["peak_id"]))
    if not anchor_by_formula:
        return out
    if "[M-H+I2]-" not in C.ADDUCT_SHIFTS or "[M+I]-" not in C.ADDUCT_SHIFTS:
        return out

    def _acid_ok(f: str) -> bool:
        cnt = C.parse_formula(f)
        return (
            cnt.get("H", 0) >= 1
            and cnt.get("O", 0) >= 1
            and any(cnt.get(e, 0) for e in ("C", "N", "S"))
            and cnt.get("I", 0) == 0
        )

    # cluster bases: acid anchors plus their +/-CH2 homologs (GKA-validated
    # bridge, as in the HBr resolver).
    ys: dict[str, tuple[object, str]] = {
        y: (apid, "anchor")
        for y, apid in anchor_by_formula.items()
        if _acid_ok(y)
    }
    for y, (apid, _n) in list(ys.items()):
        for s in (+1, -1):
            y2 = G.formula_add(y, "CH2", s)
            if y2 and y2 not in ys and y2 not in anchor_by_formula and _acid_ok(y2):
                keep, _ = X.filter_by_context(y2, profile)
                if keep:
                    ys[y2] = (apid, f"homolog of anchor {y} ({s:+d}CH2)")
    if not ys:
        return out
    tgt = _target_peaks(ledger, cfg)
    tmz = sorted(tgt["mz"].tolist())
    import bisect as _bs

    # propose where a target peak sits at the [A-H+I2]- base line (iodine is
    # monoisotopic: no heavy-twin fallback line, unlike the Br2 envelopes)
    proposals: dict[str, tuple[str, object, str]] = {}  # X -> (A, anchor_pid, note)
    for y, (apid, note) in ys.items():
        cnt = dict(C.parse_formula(y))
        cnt["H"] -= 1
        cnt["I"] = cnt.get("I", 0) + 1
        cnt = {k: v for k, v in cnt.items() if v > 0}
        x = C.format_formula(cnt)
        line = C.ion_mz(y, "[M-H+I2]-")   # == C.ion_mz(x, "[M+I]-")
        tol = line * cfg.series_ppm * 1e-6
        j = _bs.bisect_left(tmz, line - tol)
        if j < len(tmz) and tmz[j] <= line + tol:
            proposals[x] = (y, apid, note)
    if not proposals:
        return out
    score_fn = score_fn or IO.score_candidates
    scored = score_fn(
        client, sample_id, sorted(proposals), mechanism_ids=cfg.mechanism_ids
    )
    if scored is None or len(scored) == 0:
        return out
    n_committed = 0
    n_iso = 0
    want_x = scored["compound_formula"].isin(proposals)
    for (x, ion_f), grp in scored[want_x].groupby(["compound_formula", "ion_formula"]):
        # only the CLUSTER ion form (I count = covalent alias's + 1 from the
        # [M+I]- adduct, i.e. the neutral acid's + 2)
        if (
            C.parse_formula(ion_f).get("I", 0)
            != C.parse_formula(x).get("I", 0) + 1
        ):
            continue
        y, apid, note = proposals[x]
        brow = grp[grp["is_base"]].iloc[0] if grp["is_base"].any() else None
        if brow is None:
            continue
        ion_score = brow["ion_score"]
        if pd.isna(ion_score) or float(ion_score) < cfg.series_min_score:
            continue
        pid = brow["sample_peak_id"]
        if pid is None or pd.isna(pid):
            continue
        ppm_err = _f(brow["ppm_error"])
        attributed_iso = grp[
            (~grp["is_base"])
            & grp["sample_peak_id"].notna()
            & (pd.to_numeric(grp["iso_score"], errors="coerce").fillna(0) > 0.4)
        ]
        try:
            if L.is_locked(ledger, pid) or L.role_of(ledger, pid) != L.ROLE_UNEXPLAINED:
                continue
            score = float(ion_score)
            conf = confidence_label(
                score, ppm_err, len(attributed_iso), False, cfg, suffix="I2-cluster"
            )
            if conf == "Reject":
                continue
            L.commit_assignment(
                ledger,
                pid,
                neutral_formula=y,
                adduct="[M-H+I2]-",
                ion_formula=ion_f,
                ion_score=score,
                compound_score=_f(brow["compound_score"]),
                ppm_error=ppm_err,
                pass_no=3,
                method="cluster:I2",
                confidence=conf,
                commentary=(
                    f"Pass 3 (cluster): I2 cluster of deprotonated {y} ({note}, "
                    f"ref peak {apid}); ion {ion_f} scored {score:.2f} by "
                    f"Mascope via the covalent alias {x} [M+I]- (identical "
                    f"ion); conjugate-base . I2 reading preferred."
                ),
                anchor_peak_id=apid,
            )
            out["claimed_formulas"].add(x)
            n_committed += 1
            for _, k in attributed_iso.iterrows():
                kp = k["sample_peak_id"]
                if kp == pid:
                    continue
                try:
                    L.attach_isotopologue(
                        ledger,
                        kp,
                        pid,
                        iso_label=k["iso_label"],
                        iso_match_score=_f(k["iso_score"]),
                    )
                    n_iso += 1
                except L.LedgerError:
                    continue
        except L.LedgerError:
            continue
    out["committed"] = n_committed
    out["iso_attached"] = n_iso
    log(f"[pass3:cluster-I2] {{'committed': {n_committed}, 'iso_attached': {n_iso}}}")
    return out


def _target_peaks(ledger: pd.DataFrame, cfg: PassConfig, *, targeted: bool = True) -> pd.DataFrame:
    """The unexplained peaks ELIGIBLE for formula search: bright enough for the
    height gate OR persistent across the batch (admission.admissible).

    FIVE pass functions share this helper -- `run_pass1`, `run_pass2`,
    `run_pass3` and pass-3's two cluster resolvers (`_resolve_hx_clusters`,
    `_resolve_acid_i2_clusters`) -- so one call to `admissible` here gates five
    of the eight gated sites. Anything added or removed from that caller list
    changes what an empty `admitted_by` means to a reader of the ledger; keep
    `admission.py`'s module note (and the docs it feeds) in step.

    `targeted` (assignment/targeted.py): on a targeted run's ledger (an
    `in_target` column) only rows in a search window are eligible. Pass 1 asks
    with targeted=False: its whole-file grid is the calibration backbone a
    targeted file shares with its full run."""
    from peaky.assignment import admission as ADM
    un = L.unassigned_peaks(ledger)
    return un[ADM.admissible(un, cfg, targeted=targeted)]


def _family_ok(formula: str, ranges: dict[str, tuple[int, int]]) -> bool:
    """Structural gates (integer DBE + Senior + oxygen cap) plus the family's
    element ceilings. Used for Pass-3 contaminant families, where the family's
    ranges -- not the context caps -- are the elemental authority."""
    ok, _ = C.dbe_ok(formula)
    if not ok:
        return False
    ok, _ = C.oxygen_ok(formula)
    if not ok:
        return False
    cnt = C.parse_formula(formula)
    for el, n in cnt.items():
        lo, hi = ranges.get(el, (0, 0))
        if n > hi:
            return False
    return True


def _context_filter(formulas, context, rejected: dict | None = None, *, hc0_sets=frozenset()) -> list[str]:
    """Context plausibility gate for the generic passes. ``context`` is the run's
    ContextProfile (its run-level switches: the NOx-skeleton reading) or a name.

    This is also where the OFF-GRID ELEMENT invariant is enforced, via the context's
    own heteroatom caps: `ambient-air` sets max_F/max_P/max_I = 0 because those
    elements are monoisotopic (or, for P, otherwise unconfirmable), so a neutral
    containing them can never be isotope-confirmed. They may enter a neutral ONLY
    through the curated pass-0 known-species list, which does not pass through here.
    Without that, the SERIES passes extrapolate off pass-0 anchors and invent them:
    the first iodide batch produced 8 covalent-organoiodine neutrals (CHIO2,
    C2H3IO2, INO4, ...), each really an [acid-H+I2]- reagent cluster.

    ``rejected`` (a dict), when given, collects every refused formula with the
    filter's reason -- what the passes note as blocked readings (blocked.py).

    ``hc0_sets``: the halogen sets whose (H+X)/C upper bound the filter does not
    apply (contexts.filter_by_profile; the whole-cluster dispatch hands its
    target's set, `_halcluster_route`). Empty: the filter as it always read."""
    out = []
    for f in formulas:
        keep, why = X.filter_by_context(f, context, hc0_sets=hc0_sets)
        if keep:
            out.append(f)
        elif rejected is not None:
            rejected[f] = why
    return out


def _enumerate(
    client,
    mzs,
    mech_ids,
    ranges: dict,
    cfg: PassConfig,
    adducts: list[str],
    *,
    use_grid: bool = True,
) -> set[str]:
    """Candidate NEUTRAL formulas for these m/z. The local grid is primary
    (complete for CHO/CHON in-range, never fails); cheminfo is best-effort and
    only consulted when cfg.use_cheminfo is set."""
    formulas: set[str] = set()
    if use_grid:
        # The ABSTRACTION channels are scored (they are in cfg.mechanism_ids) but
        # never ENUMERATED FROM. The asymmetry is the point: score the channel for
        # a neutral the run already believes in -- pass 0's known species, pass 5's
        # cross-channel partner search, a reference-list rescue -- but do not
        # propose a neutral merely because some grid formula happens to fit the
        # peak once you subtract an H or a CH3. This is the [M+Br3]- ruling. Both
        # halves were measured on the 2026-09-22 certified mixture: enumerating
        # from them turned 59 honestly-unexplained peaks into commits, 40 of them
        # nitrogen-bearing neutrals in a nitrogen-FREE cylinder, and gained
        # nothing on the certified set -- while scoring them for pass-0 known
        # species is exactly what recovers D4 and D5 on their own ²⁹Si/³⁰Si
        # evidence.
        gadducts = [a for a in adducts
                    if a in C.ADDUCT_SHIFTS and a not in ABSTRACTION_ADDUCTS]
        formulas.update(
            C.candidates_for_peaks(
                list(mzs), ranges, gadducts, ppm_tolerance=cfg.search_ppm
            )
        )
    if cfg.use_cheminfo and mech_ids:
        rng_str = ranges_to_string(ranges)
        if rng_str:
            bulk = IO.query_candidates_bulk(
                client,
                list(mzs),
                mech_ids,
                formula_ranges=rng_str,
                ppm=cfg.search_ppm,
                limit=cfg.limit_per_peak,
                workers=cfg.workers,
            )
            for cands in bulk.values():
                formulas.update(cands)
    return formulas


def _mech_ids_for(client, adducts: list[str]) -> list[str]:
    names = [IO.ADDUCT_TO_MECH[a] for a in adducts if a in IO.ADDUCT_TO_MECH]
    return list(IO.resolve_mechanism_ids(client, names).values())


def run_pass1(
    client,
    sample_id: str,
    ledger: pd.DataFrame,
    profile,
    pre,
    cfg: PassConfig,
    adducts: list[str],
    *,
    log=print,
) -> dict:
    tgt = _target_peaks(ledger, cfg, targeted=False)   # the whole file: the calibration backbone (targeted.py)
    mzs = tgt["mz"].tolist()
    mech_ids = _mech_ids_for(client, adducts)
    log(f"[pass1] {len(mzs)} target peaks; adducts={adducts}")
    # single CHO+CHON enumeration; arbitration's complexity penalty handles the
    # CHO-before-CHON preference, so no need for two separate sub-passes.
    ranges = build_ranges(profile, pre, include_N=True)
    grid = _enumerate(client, mzs, mech_ids, ranges, cfg, adducts)
    rejected = {} if BL.active() else None
    formulas = set(_context_filter(grid, profile, rejected))
    if rejected is not None:
        # the exits of the grid: a target it gave no candidate (the box), and the
        # candidates the context filter refused, on the targets they reach
        gadducts = [a for a in adducts if a not in ABSTRACTION_ADDUCTS]
        BL.note_grid(tgt, grid, gadducts, cfg.search_ppm, f"{ranges_to_string(ranges)}, integer DBE")
        BL.note_context(tgt, rejected, gadducts, cfg.search_ppm)
    log(f"[pass1] {len(formulas)} context-plausible CHO/CHON candidate formulas")
    scored = IO.score_candidates(
        client, sample_id, sorted(formulas), mechanism_ids=cfg.mechanism_ids
    )
    log(f"[pass1] scored rows={len(scored)}")
    arb = arbitrate(scored, cfg, profile, ledger=ledger)
    summary = commit_winners(
        ledger,
        arb,
        pass_no=1,
        method="cheminfo+grid",
        context=profile.label,
        cfg=cfg,
        lock=True,
        min_raw_score=cfg.tau_low,
        profile=profile,
    )
    log(f"[pass1] {summary}")
    summary["outcomes"] = record_pass1_outcomes(
        ledger, tgt, grid, formulas, scored, cfg, adducts, profile=profile, log=log)
    return summary


PASS1_COL = "pass1_outcome"


def record_pass1_outcomes(ledger, tgt, grid, formulas, scored, cfg, adducts, *,
                          profile=None, log=print) -> dict:
    """Why pass 1 left each of its target peaks without a commit, in the
    ledger's ``pass1_outcome`` column (created here, NA elsewhere; a later pass
    that commits the peak leaves it standing as the pass-1 record). A peak no
    pass ever explains otherwise keeps an empty row, and the four ways out of
    pass 1 are told apart only here:

      no-grid      no CHO/CHON formula within +-search_ppm under any enumerated adduct
      context      grid formulas in the window, every one refused by the context
                   filter (the first refusal's reason is quoted)
      unscored     context-plausible formulas, none matched (no M0 line inside the
                   scorer's class window)
      below-tau    best raw score < tau_low (the best reading is quoted)
      not-committed  a reading >= tau_low that commit_winners skipped (mass gate,
                   minor channel, Reject confidence, a conflict)

    On a TOF-class run (cfg.instrument_class) a target pass 1 COMMITTED is
    recorded too ('pass1 committed: <neutral> <adduct> raw <s>'), so a peak a
    later stage clears -- the isotope audit's carbon clamp, the mass gate, the
    element-evidence gate, the batch's per-file rewrite -- still says what pass
    1 read there (its blocked_by names the clear); without it such a row had no
    pass-1 record, the one hole in the unexplained rows' account. Orbitrap and
    unknown-class ledgers are unchanged.

    Returns the count per outcome (also logged)."""
    if PASS1_COL not in ledger.columns:
        ledger[PASS1_COL] = pd.NA
    out = {"no-grid": 0, "context": 0, "unscored": 0, "below-tau": 0, "not-committed": 0}
    if tgt is None or not len(tgt):
        return out
    tof = getattr(cfg, "instrument_class", None) == "tof"
    if tof:
        out["committed"] = 0
    gadducts = [a for a in adducts if a in C.ADDUCT_SHIFTS and a not in ABSTRACTION_ADDUCTS]

    def _ions(fs):
        rows = []
        for f in fs:
            for a in gadducts:
                try:
                    rows.append((C.ion_mz(f, a), f, a))
                except Exception:
                    continue
        rows.sort()
        return np.array([r[0] for r in rows], float), rows

    g_mz, g_rows = _ions(grid)
    c_mz, _ = _ions(formulas)
    best = {}
    if scored is not None and len(scored) and {"is_base", "sample_peak_id"} <= set(scored.columns):
        base = scored[scored["is_base"] & scored["sample_peak_id"].notna()
                      & scored["ion_score"].notna()].copy()
        if len(base):
            base["raw"] = base[["ion_score", "compound_score"]].min(axis=1, skipna=True)
            for pid, grp in base.groupby("sample_peak_id"):
                top = grp.sort_values("raw", ascending=False).iloc[0]
                try:                                   # the adduct as arbitrate labels it
                    ad = str(top["adduct_label"]) if "adduct_label" in top.index else str(_mech_to_adduct(top))
                except Exception:  # noqa: BLE001 -- a row the label map cannot read: no adduct named
                    ad = ""
                best[pid] = (float(top["raw"]), str(top["compound_formula"]), ad, len(grp))
    tol = cfg.search_ppm * 1e-6
    for i, r in tgt.iterrows():
        if i not in ledger.index:
            continue
        if (tof and str(ledger.at[i, "role"]) == L.ROLE_M0 and "pass_no" in ledger.columns
                and pd.to_numeric(ledger.at[i, "pass_no"], errors="coerce") == 1):
            raw = pd.to_numeric(pd.Series([ledger.at[i, c] for c in ("ion_score", "compound_score")
                                           if c in ledger.columns]), errors="coerce").min()
            ledger.at[i, PASS1_COL] = (f"pass1 committed: {ledger.at[i, 'neutral_formula']} {ledger.at[i, 'adduct']}"
                                       + (f" raw {float(raw):.2f}" if pd.notna(raw) else ""))
            out["committed"] += 1
            continue
        if str(ledger.at[i, "role"]) != L.ROLE_UNEXPLAINED:
            continue
        mz = float(r["mz"])
        lo, hi = mz * (1 - tol), mz * (1 + tol)
        n_grid = int(np.searchsorted(g_mz, hi, "right") - np.searchsorted(g_mz, lo, "left"))
        n_ctx = int(np.searchsorted(c_mz, hi, "right") - np.searchsorted(c_mz, lo, "left"))
        b = best.get(r["peak_id"])
        if n_grid == 0 and b is None:
            k, why = "no-grid", f"no CHO/CHON grid formula within +-{cfg.search_ppm:g} ppm under {gadducts}"
        elif n_ctx == 0 and b is None:
            j0 = int(np.searchsorted(g_mz, lo, "left"))
            f0, a0 = g_rows[j0][1], g_rows[j0][2]
            _, reason = X.filter_by_context(f0, profile) if profile is not None else (False, None)
            k, why = "context", (f"{n_grid} grid formula(s) in the window, all refused by the "
                                 f"context filter (e.g. {f0} {a0}: {reason})")
        elif b is None:
            k, why = "unscored", (f"{n_ctx} context-plausible formula(s) in the window, none "
                                  f"matched an M0 line in the scorer's window")
        elif b[0] < cfg.tau_low:
            k, why = "below-tau", (f"best {b[1]} {b[2]} raw {b[0]:.2f} < tau_low {cfg.tau_low:g} "
                                   f"({b[3]} reading(s) scored)")
        else:
            k, why = "not-committed", (f"best {b[1]} {b[2]} raw {b[0]:.2f} >= tau_low, skipped by "
                                       f"commit (mass gate / minor channel / Reject / conflict)")
        ledger.at[i, PASS1_COL] = f"pass1 {k}: {why}"
        out[k] += 1
    log(f"[pass1] uncommitted target peaks by outcome: {out}")
    return out


def run_pass2(
    client,
    sample_id: str,
    ledger: pd.DataFrame,
    profile,
    cfg: PassConfig,
    adducts: list[str],
    *,
    log=print,
) -> dict:
    units = tuple(G.ORGANIC_UNITS)
    if {"siloxane", "pdms"} & set(profile.pass3_families):
        units = units + ("C2H6OSi",)  # the PDMS dimethylsiloxane rung (+74.019)
    if "fluorinated" in profile.pass3_families:
        units = units + ("CF2",)
    total = {"committed": 0, "locked": 0, "iso_attached": 0}
    tried: set[str] = set()
    noted: set[str] = set()      # context-refused proposals already noted (blocked.py)
    # Iterative GKA: each round, confirmed members (incl. last round's) act as
    # anchors, so homologous series are walked outward step by step.
    for it in range(cfg.series_max_iter):
        anchors = set(
            ledger.loc[ledger["role"] == L.ROLE_M0, "neutral_formula"].dropna()
        )
        if not anchors:
            break
        tgt = _target_peaks(ledger, cfg)
        proposals: set[str] = set()
        for mz in tgt["mz"]:
            for p in G.propose_for_peak(
                mz, anchors, adducts, units=units, ppm=cfg.series_ppm, max_steps=1
            ):
                proposals.add(p.neutral_formula)
        rejected = {} if BL.active() else None
        proposals = set(_context_filter(proposals, profile, rejected)) - anchors - tried
        if rejected:
            BL.note_context(tgt, {f: w for f, w in rejected.items() if f not in noted}, adducts, cfg.series_ppm)
            noted |= set(rejected)
        if not proposals:
            log(f"[pass2.{it}] no new proposals; stopping")
            break
        tried |= proposals
        scored = IO.score_candidates(
            client, sample_id, sorted(proposals), mechanism_ids=cfg.mechanism_ids
        )
        arb = arbitrate(scored, cfg, profile, ledger=ledger)
        s = commit_winners(
            ledger,
            arb,
            pass_no=2,
            method="gka-series",
            context=profile.label,
            cfg=cfg,
            lock=False,
            min_raw_score=cfg.series_min_score,
            confidence_suffix="series",
            claim_unexplained_only=True,
            profile=profile,
        )
        for k in total:
            total[k] += s[k]
        log(f"[pass2.{it}] {len(anchors)} anchors -> {len(proposals)} proposals -> {s}")
        if s["committed"] == 0:
            break
    log(f"[pass2] total {total}")
    return total


# run_pass3's `reagent` default: read the key from the adducts it is given
_KEY_FROM_ADDUCTS = object()


def _gate_floor(cfg) -> float | None:
    """The file's floor an isotope-gated family judges testability against
    (the resolved height gate), or None where it is unresolved."""
    import math
    try:
        fl = float(cfg.height_cutoff)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    return fl if math.isfinite(fl) and fl > 0 else None


def _gated_family_runs(fam_key: str, cfg) -> bool:
    """Whether pass 3 runs the isotope-gated family `fam_key` on this run. A
    family naming run channels (contexts.family_run_channels: the nitrate
    source's organosulfur_34s_anion) runs only where one of them is among the
    run's OWN analyte channels (cfg.run_adducts, `core._run_channels`: a
    carried-over or side channel is not one; unstamped = none) and its own line
    can be read (satellites.own_line_window_ppm: Orbitrap-class, not the
    trace-first sample). Every other gated family runs as before (and is
    skipped off an Orbitrap by `_iso_gate_targets`)."""
    need = X.family_run_channels(fam_key)
    if not need:
        return True
    return bool(set(need) & set(_run_channels(cfg))) and _SAT.own_line_window_ppm(cfg) is not None


def _iso_gate_targets(ledger: pd.DataFrame, tgt: pd.DataFrame, fam_key: str, element: str, profile,
                      cfg: PassConfig) -> dict | None:
    """The peaks an isotope-gated family reads (contexts.family_iso_gate): the
    target peaks with a picked partner at `element`'s exact offset, within the
    own-line window (satellites.own_line_window_ppm), at a height the family's
    counts allow (OWN_LINE_RATIO x 1..n_max atoms) -- and, for a family that
    commits an untestable reading (contexts.family_iso_gate_untestable), the
    peaks whose one-atom line is predicted under the testable level
    (satellites.own_line_testable): no partner could have shown there. None
    where no window exists (not an Orbitrap-class run: the family is skipped).
    Returns {'mzs', 'pids', 'label', 'lines' (the file's real peak lines,
    sorted), 'window_ppm', 'element', 'floor', 'untestable_ok', 'profile' (the
    context with the element's cap lifted to the family's where it is lower)}."""
    import dataclasses
    win = _SAT.own_line_window_ppm(cfg)
    if win is None:
        return None
    fam = X.CONTAMINANT_FAMILIES[fam_key]
    delta, per, label = _SAT.TWIN_LINES[element][0]
    n_max = int(fam["add"][element][1])
    lo, hi = _SAT.OWN_LINE_RATIO
    floor = _gate_floor(cfg)
    untestable_ok = X.family_iso_gate_untestable(fam_key)
    lmz, lh = _SAT._peak_lines(ledger, artifacts=False)
    mzs, pids = [], []
    for pid, mz0, h0 in zip(tgt["peak_id"], pd.to_numeric(tgt["mz"], errors="coerce"),
                            pd.to_numeric(tgt["height"], errors="coerce")):
        if not (pd.notna(mz0) and pd.notna(h0) and h0 > 0):
            continue
        tg = float(mz0) + delta
        j = _SAT._nearest(lmz, tg, tg * win * 1e-6)
        if (j is not None and lo * per <= float(lh[j]) / float(h0) <= hi * per * n_max) or (
                untestable_ok and not _SAT.own_line_testable(h0, {element: 1}, element, floor)):
            mzs.append(float(mz0))
            pids.append(pid)
    cap = int(getattr(profile, f"max_{element}", 0))
    lifted = dataclasses.replace(profile, **{f"max_{element}": n_max}) if cap < n_max else profile
    return {"mzs": mzs, "pids": set(pids), "label": label, "lines": (lmz, lh), "window_ppm": win,
            "element": element, "floor": floor, "untestable_ok": untestable_ok, "profile": lifted}


def _iso_gate_winners(ledger: pd.DataFrame, arb: dict, gate: dict, *, log=print, fam_key: str = "") -> dict:
    """`arb` with only the winners of an isotope-gated family whose ION shows
    its own line of the gate element (satellites.own_line, on the winner's
    peak in this file) -- or, where the family commits an untestable reading
    (`gate['untestable_ok']`), whose line is predicted under the testable level
    (satellites.own_line_testable; the tier engine holds such a row at
    Candidate) -- and only those winners' isotope children. A winner whose line
    was testable and is not seen is refused."""
    from peaky.assignment.tiers import _ion_counts
    win = arb.get("winners", pd.DataFrame())
    if not len(win):
        return arb
    by_pid = ledger.drop_duplicates("peak_id").set_index("peak_id")
    el = gate["element"]
    keep, refused, held = [], 0, 0
    for _, w in win.iterrows():
        pid = w["peak_id"]
        ion = _ion_counts(w["neutral"], w["adduct"])
        ok = False
        why = f"no {gate['label']} partner at the gate offset"
        if pid in gate["pids"] and ion and pid in by_pid.index:
            h0 = by_pid.at[pid, "height"]
            v = _SAT.own_line(gate["lines"][0], gate["lines"][1], by_pid.at[pid, "mz"], h0,
                              ion, el, window_ppm=gate["window_ppm"])
            ok = bool(v["confirmed"])
            why = v["why"]
            if not ok and gate.get("untestable_ok") and int(ion.get(el, 0) or 0) > 0 \
                    and not _SAT.own_line_testable(h0, ion, el, gate.get("floor")):
                ok = True
                held += 1
        keep.append(ok)
        refused += int(not ok)
        if not ok:
            # the peak's blocked reading (blocked.py; a no-op outside a run)
            BL.note_winner(w, BL.short(f"iso_gate:{fam_key}: {why}"))
    win = win[pd.Series(keep, index=win.index, dtype=bool)]
    kids = arb.get("iso_children", pd.DataFrame())
    if len(kids):
        kids = kids[kids["parent_peak_id"].isin(set(win["peak_id"]))]
    if refused:
        log(f"[pass3:{fam_key}] {refused} winner(s) refused: no own {gate['label']} line at the ion's count"
            + (" where one was testable" if gate.get("untestable_ok") else ""))
    if held:
        log(f"[pass3:{fam_key}] {held} winner(s) committed with their {gate['label']} line untestable "
            "(the tier holds them at Candidate)")
    return {**arb, "winners": win, "iso_children": kids}


# ---------------------------------------------------------------------------
# The whole-cluster halogen route (batch.halclusters part (b)): an Orbitrap batch's HC0 read dispatches its
# targets (lines whose whole blended cluster passes for one Br + Cl set) to the workers; pass 3 enumerates
# each target peak in the context's box with Br / Cl lifted to the target's set, re-tests every exact ion on
# the target's own HC0 reads, and commits the best reading that passes as an ordinary
# `contaminant:halogen_cluster` row, listing every other reading of the window in `alternatives`.
# ---------------------------------------------------------------------------
_HETTYPES_RE = re.compile(r"^\d+ heteroatom types > \d+$")


def _halcluster_dispatched(profile, cfg) -> bool:
    """Pass 3 inserts the whole-cluster family: a dispatched target exists (the worker HC0 state), the
    context is one of contexts.HALCLUSTER_CONTEXTS and the run is Orbitrap-class."""
    from peaky.batch import halclusters as HC
    return (bool(HC.targets()) and getattr(profile, "label", None) in X.HALCLUSTER_CONTEXTS
            and _SAT.orbitrap_class(cfg))


def _halcluster_targets(tgt: pd.DataFrame) -> dict:
    """{peak_id: (mz, target)}: the file's unexplained peaks that sit on a dispatched target (within the
    target's own line tolerance, halclusters.target_at -- the one the tier and plausibility reads use)."""
    from peaky.batch import halclusters as HC
    out = {}
    for pid, mz0 in zip(tgt["peak_id"], pd.to_numeric(tgt["mz"], errors="coerce")):
        if pd.notna(mz0):
            t = HC.target_at(float(mz0))
            if t is not None:
                out[pid] = (float(mz0), t)
    return out


def _ion_text(counts: dict, adduct) -> str:
    """An ion's formula with its charge sign ('C10H6Br2Cl2F3N2+')."""
    a = str(adduct or "").rstrip(".")
    return C.format_formula(counts) + (a[-1] if a[-1:] in ("+", "-") else "")


def _hc0_entry(r: dict, status: str) -> dict:
    return {"formula": r.get("formula"), "adduct": r.get("adduct"), "ion_score": r.get("ion_score"),
            "raw_score": r.get("raw_score"), "eff_score": r.get("eff_score"), "ppm": r.get("ppm"),
            "hc0_status": status}


def _readings(arb: dict | None, pid) -> list[dict]:
    """The readings one arbitration ranked at one peak: its winner first, then its alternatives (eff order)."""
    win = (arb or {}).get("winners", pd.DataFrame())
    if not len(win):
        return []
    sub = win[win["peak_id"] == pid]
    if not len(sub):
        return []
    w = sub.iloc[0]
    head = {"formula": w["neutral"], "adduct": w["adduct"], "ion_score": w.get("ion_score"),
            "raw_score": w.get("raw_score"), "eff_score": w.get("eff_score"), "ppm": w.get("ppm_error")}
    return [head] + [dict(a) for a in (w.get("alternatives") or [])]


def _halcluster_winners(scored: pd.DataFrame, targets: dict, refused: set, cfg: PassConfig, profile,
                        ledger: pd.DataFrame, *, log=print) -> dict:
    """The (b) winners of one set's targets ({peak_id: (mz, target)}) from the scored readings.

    Each base reading at a target peak is re-tested on the target's own HC0 reads
    (halclusters.ion_test, the exact ion's fine structure blended at the line): it is ELIGIBLE when its
    ion carries the target's (Br, Cl) and the HC0 set test does not fail it, EXCLUDED otherwise; a reading
    whose neutral the heteroatom-type rule refuses (`refused`: degeneracy._space_reason, more than
    MAX_HET_TYPES types) is scored and listed only. Three arbitrations on the three disjoint sets rank
    them; the eligible one's winner is committed. Its `alternatives` hold every ranked reading with its
    `hc0_status` (tiers.HC0_*): the winner's own entry, `left` (eligible), `excluded: HC0 set`, `removed
    by the heteroatom-type rule, not by data` (with its ion and its delta to the winner's ion, mDa) and
    `same ion (decomposition)` (the winner's ion under another split, whatever set it came from).
    `eff_margin` / `tied` are the winner's against the `left` readings alone."""
    from peaky.batch import halclusters as HC
    from peaky.assignment import tiers as T
    empty = {"winners": pd.DataFrame(), "iso_children": pd.DataFrame()}
    if scored is None or not len(scored) or not targets:
        return empty
    sc = scored[(~scored["is_base"]) | scored["sample_peak_id"].isin(set(targets))]
    status: dict = {}
    for _, r in sc[sc["is_base"]].iterrows():
        key = (r["compound_formula"], r["ion_formula"])
        if key in status:
            continue
        if r["compound_formula"] in refused:
            status[key] = "het"
            continue
        mz0, t = targets[r["sample_peak_id"]]
        try:
            ion = T._ion_counts(r["compound_formula"], _mech_to_adduct(r)) or {}
        except UnknownAdductError:
            status[key] = "excluded"
            continue
        ok = int(ion.get("Br", 0)) == t["n_br"] and int(ion.get("Cl", 0)) == t["n_cl"]
        it = HC.ion_test(mz0, ion) if ok else None
        status[key] = "eligible" if (it is not None and it["state"] != "F") else "excluded"
    keys = pd.Series(list(zip(sc["compound_formula"], sc["ion_formula"])), index=sc.index)

    def _arb(kind):
        sub = sc[keys.map(lambda k: status.get(k) == kind).astype(bool)]
        return arbitrate(sub, cfg, profile, ledger=ledger) if len(sub) else None

    arb_e, arb_x, arb_h = _arb("eligible"), _arb("excluded"), _arb("het")
    win = (arb_e or {}).get("winners", pd.DataFrame())
    out = []
    for pid in targets:
        if not len(win) or not (win["peak_id"] == pid).any():
            for rd in _readings(arb_x, pid)[:1]:
                BL.note_winner({"peak_id": pid, "neutral": rd["formula"], "adduct": rd["adduct"],
                                "raw_score": rd.get("raw_score"), "ppm_error": rd.get("ppm")},
                               BL.short("halogen_cluster: no reading of the ion passes the HC0 set test"))
            continue
        w = win[win["peak_id"] == pid].iloc[0].to_dict()
        w_ion = T._ion_counts(w["neutral"], w["adduct"])
        w_mz = C.ion_mz(str(w["neutral"]), str(w["adduct"]))
        ent = [_hc0_entry(_readings(arb_e, pid)[0], T.HC0_WINNER)]
        for src, kind in ((arb_e, T.HC0_LEFT), (arb_x, T.HC0_EXCLUDED), (arb_h, T.HC0_HETTYPES)):
            rds = _readings(src, pid)
            for rd in (rds[1:] if src is arb_e else rds):
                ion = T._ion_counts(rd["formula"], rd["adduct"])
                e = _hc0_entry(rd, T.HC0_SAME_ION if ion is not None and ion == w_ion else kind)
                if e["hc0_status"] == T.HC0_HETTYPES:
                    e["ion"] = _ion_text(ion or {}, rd["adduct"])
                    e["delta_mda"] = round((C.ion_mz(str(rd["formula"]), str(rd["adduct"])) - w_mz) * 1e3, 4)
                ent.append(e)
        left = [float(e["eff_score"]) for e in ent if e["hc0_status"] == T.HC0_LEFT and e["eff_score"] is not None]
        margin = (float(w["eff_score"]) - max(left)) if left and w.get("eff_score") is not None else None
        w.update(alternatives=ent, eff_margin=margin, tied=bool(margin is not None and margin < T.TIE_MARGIN))
        out.append(w)
    kids = (arb_e or {}).get("iso_children", pd.DataFrame())
    if len(kids):
        kids = kids[kids["parent_peak_id"].isin({w["peak_id"] for w in out})]
    log(f"[pass3:halogen_cluster] {len(out)} of {len(targets)} target peak(s) with a reading that passes the "
        "HC0 set test")
    return {"winners": pd.DataFrame(out), "iso_children": kids}


def _halcluster_route(client, sample_id: str, ledger: pd.DataFrame, tgt: pd.DataFrame, profile, pre,
                      cfg: PassConfig, adducts: list[str], *, log=print) -> dict:
    """The whole-cluster family's pass 3 on one file (`_halcluster_winners`, then the ordinary commit)."""
    import dataclasses
    from peaky.batch import halclusters as HC
    from peaky.assignment import degeneracy as DG
    total = {"committed": 0, "locked": 0, "iso_attached": 0}
    if not _SAT.orbitrap_class(cfg):
        log("[pass3:halogen_cluster] skipped: the whole-cluster read is an Orbitrap-class test")
        return total
    tg = _halcluster_targets(tgt)
    if not tg:
        log("[pass3:halogen_cluster] no unexplained peak sits on a dispatched target; skipping")
        return total
    fam = X.CONTAMINANT_FAMILIES["halogen_cluster"]
    vk = HC.switch_on("vk")
    run_adducts = [a for a in adducts if a in C.ADDUCT_SHIFTS]
    mech_ids = _mech_ids_for(client, run_adducts)
    by_set: dict = {}
    for pid, (_mz, t) in tg.items():
        by_set.setdefault((int(t["n_br"]), int(t["n_cl"])), []).append(pid)
    for (nbr, ncl), pids in sorted(by_set.items()):
        lifted = dataclasses.replace(profile, max_Br=max(int(profile.max_Br), nbr),
                                     max_Cl=max(int(profile.max_Cl), ncl))
        hs = frozenset({(nbr, ncl)}) if vk else frozenset()
        extra = {"Br": (nbr, nbr), "Cl": (ncl, ncl)}
        extra.update({el: (0, int(getattr(lifted, f"max_{el}"))) for el in ("S", "P", "Si")
                      if int(getattr(lifted, f"max_{el}")) > 0})
        ranges = build_ranges(lifted, pre, include_N=True, extra_elements=extra)
        formulas = _enumerate(client, [tg[p][0] for p in pids], mech_ids, ranges, cfg, run_adducts)
        het = {f for f in formulas
               if _HETTYPES_RE.match(DG._space_reason(f, [lifted], frozenset(), hc0_sets=hs) or "")}
        rejected = {} if BL.active() else None
        ok = set(_context_filter(set(formulas) - het, lifted, rejected, hc0_sets=hs))
        BL.note_context(tgt[tgt["peak_id"].isin(pids)], rejected, run_adducts, cfg.search_ppm)
        if not ok:
            log(f"[pass3:halogen_cluster] Br{nbr}Cl{ncl}: no reading passes the context filter"
                + ("" if vk else " (the VK exemption is off)"))
            continue
        scored = IO.score_candidates(client, sample_id, sorted(ok | het), mechanism_ids=cfg.mechanism_ids)
        arb = _halcluster_winners(scored, {p: tg[p] for p in pids}, het, cfg, profile, ledger, log=log)
        s = commit_winners(ledger, arb, pass_no=3, method="contaminant:halogen_cluster", context=profile.label,
                           cfg=cfg, lock=False, min_raw_score=cfg.tau_low, confidence_suffix="halogen_cluster",
                           claim_unexplained_only=True, line_gate=fam.get("line_gate", "refuse"))
        for k in total:
            total[k] += s.get(k, 0)
    return total


def run_pass3(
    client,
    sample_id: str,
    ledger: pd.DataFrame,
    profile,
    pre,
    cfg: PassConfig,
    adducts: list[str],
    *,
    log=print,
    phase: str = "all",
    carried: dict | None = None,
    reagent=_KEY_FROM_ADDUCTS,
) -> dict:
    """``phase`` splits this pass in two so that EVIDENCE-OPENED families claim
    last, not first.

    ``reagent`` is the run's cluster-library key (``assign.run`` passes the one
    it read from the DECLARED channels): ``adducts`` also carries the opened side
    channels, and an [M+Br2]- side channel on a nitrate run must not start the
    HBr-cluster resolution or open the bromo-organic family. Unset, the key is
    read from ``adducts``.

    ``curated`` runs the HX/I2 cluster resolution and the profile's own families,
    detects the GKA series structure, and hands it back in ``_carry`` WITHOUT
    opening anything. ``series`` runs later (after passes 4/5/7) and opens only
    the evidence-backed families, on whatever residual is left -- and then the
    profile's ISOTOPE-GATED families (contexts.family_iso_gate: the positive
    sources' organosulfur_34s and organochlorine; on a nitrate run's own
    channels, ambient air's organosulfur_34s_anion -- `_gated_family_runs`),
    last of all, with or without series evidence. ``all`` runs those last too.

    Why: pass 3 sits before the residual/completion/certified passes and claims
    from the same unexplained pool, so an evidence-opened family took peaks those
    passes would have explained better -- measured on one Orbitrap ambient batch,
    its F commits reached `Assigned` 2.0 % of the time (batch baseline 41 %), and
    the peaks freed by holding the family back reached it 48 % of the time. The
    detection is unchanged and still measured on the FULL residual (that is why
    the evidence is carried rather than re-detected); only the claim order moves.
    The isotope-gated families are a new route for an element on a source that
    otherwise never proposes it, and their box holds near-exact aliases of
    better-evidenced readings (a cyclic siloxane [M+H]+ and an S2 reading of
    it are 0.17 ppm apart), so they take only what everything else left.

    ``all`` is the original single-shot behaviour and stays the default.
    """
    if phase not in ("all", "curated", "series"):
        raise ValueError(f"run_pass3: unknown phase {phase!r}")
    tgt = _target_peaks(ledger, cfg)
    # --- the reagent ACID-CLUSTER side channel (acid_clusters.py) -------------
    # The per-file gate reads the anchors passes 0-2 committed, so it runs first,
    # and also on a file with nothing left unassigned (the late relabel of the
    # same-ion organonitrate readings needs its verdict). Its record rides back
    # in `_acid_clusters` (assign._stage_pass3_curated keeps it on the run state).
    acid = None
    if phase != "series" and getattr(cfg, "acid_cluster_channels", ()):
        from peaky.assignment import acid_clusters as _AC
        rec, state = _AC.run_gate(ledger, cfg, log=log)
        acid = {"record": rec, "state": state}
    if len(tgt) == 0:
        log(f"[pass3{'' if phase == 'all' else ':' + phase}] nothing unassigned; skipping")
        res = {"committed": 0, "locked": 0, "iso_attached": 0}
        if acid is not None:
            res["_acid_clusters"] = acid
        return res
    mzs = tgt["mz"].tolist()
    total = {"committed": 0, "locked": 0, "iso_attached": 0}
    from peaky.chem import reagents as _RG

    if reagent is _KEY_FROM_ADDUCTS:
        reagent = _RG.reagent_for_adducts(adducts)

    # --- HX-cluster resolution (halide CIMS) -------------------------------
    # A peak at anchor+HX under [M+X]- is the analyte's HX cluster
    # (Y.HX.X-), NOT a new covalent organohalogen. Resolve these against the
    # anchors FIRST so the organohalogen family below never sees them.
    if acid is not None and acid["record"] is not None and acid["record"]["acted"]:
        # an open file on a TOF-class run: each anchor's unexplained +HNO3 partner
        # is committed as the anchor's cluster (case (a)), before any family sees it
        s = _AC.commit_partners(client, sample_id, ledger, cfg, acid["record"], acid["state"],
                                targets=set(tgt["peak_id"]), log=log)
        for k in total:
            total[k] += s.get(k, 0)
    cluster_claimed: set[str] = set()
    if phase == "series":
        # reuse the curated phase's resolution: those peaks are no longer
        # unexplained, so re-running it would find nothing and cost a round trip.
        cluster_claimed = set((carried or {}).get("cluster_claimed") or ())
    elif reagent in ("Br", "Cl"):
        hx = "H" + reagent
        s = _resolve_hx_clusters(
            client, sample_id, ledger, profile, cfg, reagent, hx, log=log
        )
        for k in total:
            total[k] += s[k]
        cluster_claimed = s.get("claimed_formulas", set())
    elif reagent == "I":
        # iodide: the cluster stoichiometry is DEPROTONATED (A- . I2), not the
        # Br-style intact-molecule Y.HX.X- -- see _resolve_acid_i2_clusters.
        s = _resolve_acid_i2_clusters(
            client, sample_id, ledger, profile, cfg, log=log
        )
        for k in total:
            total[k] += s[k]
        cluster_claimed = s.get("claimed_formulas", set())

    # halide-CIMS: also try covalent organohalogens. The arbitration keeps the
    # complexity prior on the reagent element (its ion isotope can't prove
    # neutral ownership), so these only win with a real score margin.
    # The profile's ISOTOPE-GATED families (contexts.family_iso_gate) claim last:
    # in the series phase when the pass is split, else after every other family.
    gated_all = [f for f in profile.pass3_families if X.family_iso_gate(f)]
    # a gated family that names run channels (contexts.family_run_channels) is not this run's
    # unless `_gated_family_runs`: it is then neither held nor claimed, and the run reads as
    # if the context did not declare it
    gated = [f for f in gated_all if _gated_family_runs(f, cfg)]
    if _halcluster_dispatched(profile, cfg):
        # the whole-cluster family: inserted at run time only, first among the gated families
        gated = ["halogen_cluster"] + [f for f in gated if f != "halogen_cluster"]
    families = [] if phase == "series" else [f for f in profile.pass3_families if f not in gated_all]
    if phase != "series":
        if reagent == "Br" and "bromo_organic" not in families:
            families.append("bromo_organic")
        if reagent == "Cl" and "chloro_organic" not in families:
            families.append("chloro_organic")

    # --- automatic GKA series detection (the machine 'rotating plot') -------
    # Repeat-unit structure in the residual opens the matching contaminant
    # family even when the context has it off (e.g. CF2 links -> fluorinated).
    from peaky.assignment import series_detect as SD

    if phase == "series":
        # Detection stays where it was -- on the FULL residual, before passes
        # 4/5/7 consumed any of it. Re-detecting here would measure shorter
        # chains (a chain whose every other member is now explained no longer
        # links) and so would quietly weaken the evidence as a side effect of
        # the reorder. Only the CLAIM is deferred, not the measurement.
        evidence = (carried or {}).get("evidence")
        fam_members = dict((carried or {}).get("fam_members") or {})
        if (evidence is None or evidence.empty) and not gated:
            log("[pass3:series] no carried series evidence; skipping")
            return {"committed": 0, "locked": 0, "iso_attached": 0}
        if evidence is None:
            evidence = pd.DataFrame(columns=["unit", "mass", "n_links", "significant", "action"])
    else:
        evidence = SD.detect_series(
            ledger, ppm=cfg.search_ppm, min_height=cfg.height_cutoff
        )
        log(
            "[pass3] series evidence: "
            + ", ".join(
                f"{r.unit}:{r.n_links}x{r.enrichment}" + ("*" if r.significant else "")
                for r in evidence.itertuples()
            )
        )
        fam_members = {}
        for r in evidence.itertuples():
            action = r.action
            if r.significant and isinstance(action, str) and action:
                fam_members.setdefault(r.action, set()).update(
                    SD.unit_members(
                        ledger, r.mass, ppm=cfg.search_ppm,
                        min_height=cfg.height_cutoff
                    )
                )

    if phase == "curated":
        # hand the evidence to the late phase instead of opening anything now.
        opened = [f for f in SD.families_from_evidence(evidence)
                  if f not in families]
        if opened:
            log(f"[pass3] GKA evidence held for the late series phase: "
                f"{', '.join(opened)}")
        if gated:
            log(f"[pass3] isotope-gated families held for the late series phase: {', '.join(gated)}")
    else:
        for fam in SD.families_from_evidence(evidence):
            if fam not in families:
                families.append(fam)
                log(
                    f"[pass3{'' if phase == 'all' else ':series'}] GKA evidence "
                    f"opened family: {fam} "
                    f"({len(fam_members.get(fam, []))} chain-member targets)"
                )
        # last of all: what every pass and family before left unexplained
        families.extend(f for f in gated if f not in families)
    anchors_now = set(
        ledger.loc[ledger["role"] == L.ROLE_M0, "neutral_formula"].dropna()
    )
    for fam_key in families:
        fam = X.CONTAMINANT_FAMILIES.get(fam_key)
        if not fam:
            continue
        if fam.get("route") == "halogen_cluster":
            # the whole-cluster route never falls through to the generic iso-gate branch below
            try:
                s = _halcluster_route(client, sample_id, ledger, tgt, profile, pre, cfg, adducts, log=log)
            except Exception as e:
                from peaky.io import netwait as _netwait
                if _netwait.propagates(e):
                    raise
                log(f"[pass3:{fam_key}] FAILED: {type(e).__name__}: {e}")
                continue
            for k in total:
                total[k] += s[k]
            log(f"[pass3:{fam_key}] {s}")
            continue
        # an isotope-gated family (contexts.family_iso_gate) reads only the
        # peaks that show a partner at its element's offset, and commits only
        # where the ion's own line is seen (`_iso_gate_targets` / `_iso_gate_winners`)
        gate = None
        if X.family_iso_gate(fam_key):
            gate = _iso_gate_targets(ledger, tgt, fam_key, X.family_iso_gate(fam_key), profile, cfg)
            if gate is None:
                log(f"[pass3:{fam_key}] skipped: its {X.family_iso_gate(fam_key)} gate reads the ion's own "
                    "exact-offset line, an Orbitrap-class test")
                continue
            if not gate["mzs"]:
                log(f"[pass3:{fam_key}] no unexplained peak shows a {gate['label']} partner"
                    + (" or sits where it would be untestable" if gate["untestable_ok"] else "")
                    + "; skipping")
                continue
        try:
            ranges = build_ranges(
                profile, pre, include_N=True, extra_elements=fam["add"]
            )
            # family-specific adducts unioned with the sample's reagent adducts.
            # A LABELLED-ammonium run excludes the 14N ammonium and the alkali
            # channels the family lists carry (see assign.run: the 14N adduct is
            # the 2 % impurity satellite, Na is a 0.2 mDa twin of the ^NH4 adduct).
            _excl = ({"[M+NH4]+", "[M+Na]+"} if any("^NH4" in str(a) for a in adducts)
                     else set())
            # A family that declares `run_adducts` (siloxane, pdms) takes only
            # those of the run's channels beside its own: unioned with a nitrate
            # source's [M+NO3]-, the siloxane grid fitted Si1 "clusters" (O6-O9,
            # N) onto ordinary nitrate-cluster lines -- no siloxane chemistry,
            # none with a 29Si / 30Si line.
            run_ok = fam.get("run_adducts")
            fam_adducts = list(
                dict.fromkeys(
                    [a for a in fam["adducts"] if a in C.ADDUCT_SHIFTS and a not in _excl]
                    + [a for a in adducts if run_ok is None or a in run_ok]
                )
            )
            mech_ids = _mech_ids_for(client, fam_adducts)
            if fam_key in fam_members:
                # CHAIN-BASED generation for evidence-opened families: grid the
                # chain HEADS only, then propagate arithmetically along each
                # detected chain. Cheaper than gridding every member, and it
                # imposes series consistency -- a member's formula must be its
                # neighbour's formula +/- the unit.
                link_ppm = max(2.0, 2 * cfg.ppm)
                formulas = set()
                for r in evidence.itertuples():
                    if (
                        r.action != fam_key
                        or not r.significant
                        or r.unit not in G.REPEAT_UNITS
                    ):
                        continue
                    for chain in SD.unit_chains(
                        ledger,
                        r.mass,
                        ppm=link_ppm,
                        min_height=cfg.height_cutoff,
                        min_len=2,
                    ):
                        heads = C.candidates_for_peaks(
                            [chain[0][1]],
                            ranges,
                            [a for a in fam_adducts if a in C.ADDUCT_SHIFTS],
                            ppm_tolerance=cfg.search_ppm,
                        )
                        for f0 in heads:
                            if not _family_ok(f0, ranges):
                                continue
                            f = f0
                            formulas.add(f)
                            for _k in range(1, len(chain)):
                                f = G.formula_add(f, r.unit, +1)
                                if f and _family_ok(f, ranges):
                                    formulas.add(f)
                                else:
                                    break
            else:
                formulas = _enumerate(client, gate["mzs"] if gate else mzs, mech_ids, ranges, cfg,
                                      fam_adducts)
            # Structural-only filtering is EARNED BY EVIDENCE: GKA-opened
            # families bypass the context caps (ambient max_F=0 would veto the
            # very candidates the detected CF2 chains justify), with the chain
            # membership + arbitration priors as the guard. Profile-default
            # families keep the full context filter -- without chain evidence,
            # dropping the ratio priors lets mass-fit junk flood in (v9/v10
            # lesson: 142 'amines').
            # An isotope-gated family keeps the full context filter with only
            # its own element's cap lifted to the family's (the gate is its
            # evidence for that element, and for nothing else).
            if fam_key in fam_members:
                formulas = {f for f in formulas if _family_ok(f, ranges)}
            else:
                rejected = {} if BL.active() else None
                formulas = set(_context_filter(formulas, gate["profile"] if gate else profile, rejected))
                # noted on the run's own (scored) channels only
                BL.note_context(tgt, rejected, [a for a in fam_adducts if a in adducts], cfg.search_ppm)
            if fam_key in ("bromo_organic", "chloro_organic"):
                # drop covalent-X aliases of anchor.HX clusters: if stripping
                # one HX from X yields an existing anchor, the cluster reading
                # owns that composition.
                el = "Br" if fam_key == "bromo_organic" else "Cl"
                formulas = {
                    f
                    for f in formulas
                    if G.formula_add(f, "H" + el, -1) not in anchors_now
                }
                formulas -= cluster_claimed
            if not formulas:
                continue
            scored = IO.score_candidates(
                client, sample_id, sorted(formulas), mechanism_ids=cfg.mechanism_ids
            )
            # the fluorinated family's sub-mDa aliases (C8 vs H1F5) also answer
            # to the peak's 13C line (fluorine.c13_alias_penalties)
            arb = arbitrate(scored, cfg, profile, ledger=ledger,
                            c13_alias=(_FL.c13_lines(ledger, cfg) if fam_key == "fluorinated" else None))
            if gate:
                arb = _iso_gate_winners(ledger, arb, gate, log=log, fam_key=fam_key)
            s = commit_winners(
                ledger,
                arb,
                pass_no=3,
                # ':gka' = opened by a significant GKA series: structural-only
                # filtering, no context filter (tiers.consults_context_filter)
                method=f"contaminant:{fam_key}" + (":gka" if fam_key in fam_members else ""),
                context=profile.label,
                cfg=cfg,
                lock=False,
                # pass 1's score bar: a family widens the element box, not the
                # score bar (at tau_suspect, siloxane Si3 readings whose 29Si line
                # no file showed took bright S lines under the pass-1 bar)
                min_raw_score=cfg.tau_low,
                confidence_suffix=fam_key,
                claim_unexplained_only=True,
                only_peaks=fam_members.get(fam_key),
                # its own S / Cl / Br / Si line where the file would show it
                # (satellites.own_line_verdict); a family declaring
                # line_gate='strict' commits an untestable one Low at most
                line_gate=fam.get("line_gate", "refuse"),
            )
        except Exception as e:
            from peaky.io import netwait as _netwait
            if _netwait.propagates(e):
                raise       # a dropped connection in a file the batch re-runs (io.netwait)
            log(f"[pass3:{fam_key}] FAILED: {type(e).__name__}: {e}")
            continue
        for k in total:
            total[k] += s[k]
        log(f"[pass3:{fam_key}] {s}")
    log(f"[pass3{'' if phase == 'all' else ':' + phase}] total {total}")
    total["series_evidence"] = evidence.to_dict("records")
    if phase == "curated":
        # popped by the stage wrapper before the summary is stored -- it holds a
        # DataFrame and a set, neither of which belongs in the JSON summary.
        total["_carry"] = {"evidence": evidence, "fam_members": fam_members,
                           "cluster_claimed": cluster_claimed}
    if acid is not None:
        total["_acid_clusters"] = acid      # popped by the stage wrapper (holds a function)
    return total


# ---------------------------------------------------------------------------
# Certified-neutral discovery (the pass-5 INVERSE): multi-channel / cluster-
# ladder convergence licenses off-grid formula space for UNEXPLAINED peaks.
# Pure algorithm in peaky.assignment.certified_neutral; this director wires it
# to the ledger + oracle. Ground truth: the NBBS urea ladder (214/274/334 ->
# core 213.0823 = C10H15NO2S) and cross-channel malathion (C10H19O6PS2).
# ---------------------------------------------------------------------------
_CERT_MAX_CANDIDATES = 24   # a certificate whose expanded box yields more is
#                             mass-saturated -> skip (degeneracy guard)
_CERT_ENUM_TOL_MDA = 2.0    # candidate-enumeration window around the certified
#                             core (tighter than the 3-mDa convergence gate: the
#                             weighted core is sub-mDa when the channels agree)
_CERT_DIAG_ISO = ("34S", "37Cl", "81Br")   # 13C excluded -- refutes nothing
#: the anion adducts whose [M-H]- / [M+X]- pair differs by the reagent ACID HX
#: (HNO3, HBr ...): the ordinary cluster pattern of every acid the source
#: deprotonates, so such a two-channel certificate is no evidence for an
#: off-grid element (`_reagent_acid_pair`)
_REAGENT_ACID_ADDUCTS = frozenset({"[M+NO3]-", "[M+^NO3]-", "[M+Br]-", "[M+Cl]-", "[M+I]-"})


def _reagent_acid_pair(cert) -> bool:
    """A two-channel certificate whose members are X- and X.HX- -- [M-H]- and
    the reagent anion's adduct, both bare (order 0): the members differ by the
    reagent acid, the pattern every deprotonated acid of a nitrate (bromide)
    source shows. It certifies the neutral MASS; it says nothing a lone peak
    does not about an off-grid element."""
    if cert.n_channels != 2 or any(h.cluster_order for h in cert.hits):
        return False
    ads = {h.adduct for h in cert.hits}
    return len(ads) == 2 and "[M-H]-" in ads and len(ads & _REAGENT_ACID_ADDUCTS) == 1


def _cert_element_evidence(ctx, cert, member_ion: dict, winner_counts: dict, *, reagent_lines: bool) -> dict:
    """The element-evidence predicate (satellites.element_evidence) over a
    certificate's member ions: {element: [verdicts]} for each of the winner's own
    S / Cl / Br / Si, and -- `reagent_lines` -- under the key 'reagent' the ion's
    own Br / Cl line of a member whose adduct brings a halogen the winner lacks
    (the ion question: is the channel a real bromide cluster)."""
    out: dict = {}
    if ctx is None:
        return out
    for h in cert.hits:
        ion = _SAT._ion_body(member_ion.get(h.peak_id))
        if not ion:
            continue
        for el in _SAT.EE_ELEMENTS:
            if winner_counts.get(el, 0) > 0:
                out.setdefault(el, []).append(
                    _SAT.element_evidence(ctx, h.mz, h.height, winner_counts, ion, el)["verdict"])
            elif reagent_lines and el in ("Br", "Cl") and ion.get(el, 0) > 0:
                out.setdefault("reagent", []).append(
                    _SAT.element_evidence(ctx, h.mz, h.height, None, ion, el)["verdict"])
    return out


def _rung_ion(winner: str, hit, reagent: str | None, scored_ions: dict) -> str | None:
    """The ion formula of a pass-7 ladder rung (C11+c): the oracle's own ion
    string where it scored the rung's channel (`scored_ions`: adduct -> ion),
    else neutral + the rung's reagent units + its adduct; None when neither
    reads. Committed without one, a rung stored the bare NEUTRAL as its ion, so
    its own heavy line could not attach and the isotope audit refused it."""
    if hit.cluster_order == 0 and hit.adduct in scored_ions:
        return scored_ions[hit.adduct]
    from peaky.assignment.tiers import _ion_counts
    from peaky.chem import reagents as RG
    counts = _ion_counts(winner, hit.adduct, labelled=True)          # a labelled reagent keeps its '^N'
    if not counts:
        return None
    if hit.cluster_order:
        unit = RG._POSITIVE_REAGENTS.get(reagent or "")
        if not unit:
            return None
        for el, n in C.parse_formula(unit).items():
            counts[el] = counts.get(el, 0) + n * int(hit.cluster_order)
    sign = str(hit.adduct).rstrip(".")[-1:]
    return C.format_formula(counts) + sign if sign in ("+", "-") else None


def run_pass_certified(
    client,
    sample_id: str,
    ledger: pd.DataFrame,
    profile,
    cfg: PassConfig,
    adducts: list[str],
    *,
    reagent: str | None = None,
    ts_peaks=None,
    score_fn=None,
    resolving_power=None,
    log=print,
) -> dict:
    """Pass 7 -- certified-neutral discovery over the unexplained residual.

    Find groups of unexplained peaks whose back-calculated neutral masses
    CONVERGE across >=2 distinct ion channels (adducts and/or reagent-cluster
    ladder rungs); for each certified core mass enumerate the EXPANDED element
    box (P / S / Cl open -- the per-peak grid keeps them shut because a lone
    mass cannot earn a monoisotopic heteroatom); score through the oracle;
    commit the winning formula onto EVERY member peak (same neutral, each under
    its own channel label) so the tier engine's cross-channel corroboration
    sees the certificate. S/Cl/Br winners additionally want their diagnostic
    isotope envelope -- a 34S / 37Cl / 81Br line under an ion the certificate
    commits (the reagent's 81Br line of a committed bromide cluster of a Br-free
    winner only on a certificate of >= 3 channels); a matched one earns Good
    confidence.

    ts_peaks is OPTIONAL (a batch may not include the reagent mass range, and a
    single-sample run has no TS at all): when provided, member-channel time
    co-variation is annotated as extra corroboration; when None the pass is
    fully functional on the single-spectrum mass domain.

    The element gate (the element_evidence stage's predicate). On an Orbitrap-class run (cfg.instrument_class, not
    trace-first's synthetic sample) the diagnostic envelope is the file's PEAK
    LIST, not a scorer label: `iso_ok` holds when the element-evidence
    predicate (satellites.element_evidence: the exact offset, the file's own
    detection calibration) confirms one of the winner's own S / Cl / Br / Si
    lines on a member ion -- or, on >= 3 channels, a member's own reagent
    halogen line; elsewhere the scorer-label rule above stands (no exact-offset
    test off an Orbitrap). A winner passes the gate when no member contradicts
    its element and, carrying a monoisotopic P / I its profile budgets at 0
    and no curated list names, it stands on >= 3 channels. Displacement needs
    (iso_ok or >= 3 channels) AND the gate. A two-channel REAGENT-ACID pair
    ([M-H]- with [M+NO3]- / [M+Br]-: X and X.HX, the ordinary cluster pattern)
    commits nothing that is non-curated and carries such a P / I, nor -- on an
    Orbitrap-class run -- an S / Cl / Br / Si winner none of whose elements the
    predicate confirms, nor -- on a TOF-class batch (cfg.instrument_class, also
    on its trace-first sample) -- any S / Cl / Br / Si winner, a TOF confirming
    none of them on two channels. P / I forms stay in the ranking either way, so
    a tie is a tie. On a context whose element budget is hard
    (ContextProfile.hard_element_budget) a candidate outside the run's element
    spaces that no curated list names is never enumerated (`hard_budget_check`).
    """
    from peaky.assignment import certified_neutral as CN

    score_fn = score_fn or IO.score_candidates
    out = {"certificates": 0, "committed": 0, "peaks_claimed": 0,
           "rungs_committed": 0, "iso_attached": 0, "skipped_saturated": 0,
           "displaced": 0, "corroborated_existing": 0}
    un = L.unassigned_peaks(ledger)
    # ALSO interrogate weak M0s: an uncorroborated Low/Suspect or near-tie
    # commit (e.g. a single-channel [M+Na]+ mass fit on an instrument with no
    # Na source) is weaker evidence than a multi-channel certificate, so it
    # must not shield its peak from re-reading. Locked and Good/High-confidence
    # owners are NOT interrogated.
    m0 = ledger[(ledger["role"] == L.ROLE_M0) & (~ledger["locked"].astype(bool))]
    _conf = m0["confidence"].astype(str)
    weak = m0[_conf.str.startswith("Low") | _conf.str.startswith("Suspect")
              | (m0["tied"].fillna(False).astype(bool))]
    weak_ids = set(weak["peak_id"])
    interro = pd.concat([un, weak], axis=0)
    if len(interro) < 2:
        return out
    offsets = CN.channel_offsets(adducts, reagent)
    if len(offsets) < 2:
        log("[pass7] <2 distinct channels for this profile; skipping")
        return out
    certs = CN.find_certificates(
        interro[["peak_id", "mz", "height"]].reset_index(drop=True), offsets)
    # a TARGETED run (assignment/targeted.py): the certificates are found over the whole residual,
    # as in a full run, and only those with a member peak in a search window are scored
    from peaky.assignment import targeted as TG
    _tm = TG.target_mask(ledger)
    if _tm is not None and certs:
        _tids = set(ledger.loc[_tm, "peak_id"].astype(str))
        n_all = len(certs)
        certs = [c for c in certs if TG.certificate_in_windows(c, _tids)]
        out["targeted_certificates"] = {"found": n_all, "scored": len(certs)}
        log(f"[pass7] targeted: {len(certs)} of {n_all} certificates have a member in a search window")
    if not certs:
        log("[pass7] no multi-channel certificates in the residual")
        return out
    out["gated"] = 0
    # the element gate's inputs (the element_evidence stage's predicate): the
    # curated formulas, the class, the file's own exact-offset calibration
    # (Orbitrap-class only)
    # (the --list-roles switch reaches it: `_run_curated` passes the run's roles)
    curated = _run_curated(profile, cfg)
    klass = None if getattr(cfg, "trace_sample", False) else getattr(cfg, "instrument_class", None)
    ee_ctx = (_SAT.evidence_context(ledger, klass="orbitrap", cal_sigma=getattr(cfg, "cal_sigma", None),
                                    resolution=resolving_power)
              if klass == "orbitrap" else None)
    # the commit contract (satellites.own_line_verdict; Orbitrap-class, inert elsewhere)
    line_gate = _SAT.LineGate(ledger, cfg, resolution=resolving_power)
    own_cache: dict = {}       # the members' envelopes, for the own-line test of their scored lines

    # the reagent-acid pair gate on a TOF reads the BATCH's class: `klass` is
    # nulled on a trace-first sample, whose pass 7 keeps today's behaviour on an
    # Orbitrap or unknown-class batch (`tof_pair_gate` below)
    tof_batch = getattr(cfg, "instrument_class", None) == "tof"
    # a hard element budget (ContextProfile.hard_element_budget): no candidate
    # outside the run's element spaces unless a curated list names it -- the
    # certificate proposes a neutral MASS, not leave to break the declared budget
    in_budget = hard_budget_check(profile, cfg, reagent=reagent)
    if in_budget is not None:
        out["budget_refused"] = 0

    # enumerate expanded-box candidates per certificate (off-grid P/S/Cl only:
    # plain CHON near the core is pass-1's territory and already lost there)
    cert_formulas: dict[int, list[str]] = {}
    all_formulas: set[str] = set()
    for ci, cert in enumerate(certs):
        forms = CN.enumerate_certified(cert.core_mass, profile,
                                       tol_mda=_CERT_ENUM_TOL_MDA, force=True)
        forms = [f for f in forms
                 if any(C.parse_formula(f).get(el, 0) > 0 for el in ("P", "S", "Cl"))]
        if in_budget is not None and forms:
            kept = [f for f in forms if in_budget(f)[0]]
            out["budget_refused"] += len(forms) - len(kept)
            forms = kept
        if not forms:
            continue
        if len(forms) > _CERT_MAX_CANDIDATES:
            out["skipped_saturated"] += 1
            continue
        cert_formulas[ci] = forms
        all_formulas |= set(forms)
    if not all_formulas:
        log(f"[pass7] {len(certs)} certificates, none with off-grid candidates"
            + (f" ({out['budget_refused']} outside the hard {getattr(profile, 'label', '?')} element budget)"
               if out.get("budget_refused") else ""))
        return out
    out["certificates"] = len(cert_formulas)
    log(f"[pass7] {len(certs)} certificates -> {len(cert_formulas)} with "
        f"{len(all_formulas)} off-grid candidate formulas")

    scored = score_fn(client, sample_id, sorted(all_formulas),
                      mechanism_ids=cfg.mechanism_ids)
    if scored is None or len(scored) == 0:
        log("[pass7] WARNING scoring returned EMPTY for certified candidates")
        return out
    base = scored[scored["is_base"]
                  & scored["sample_peak_id"].notna()
                  & scored["ion_score"].notna()]
    kids = scored[(~scored["is_base"])
                  & scored["sample_peak_id"].notna()
                  & (pd.to_numeric(scored["iso_score"], errors="coerce").fillna(0) > 0.4)]

    for ci, cert in enumerate(certs):
        forms = cert_formulas.get(ci)
        if not forms:
            continue
        member_ids = {h.peak_id for h in cert.hits}
        # rank candidates: server-anchored member coverage, then complexity-
        # penalised mean score (the arbitrate() spirit, per-certificate)
        ranked = []
        for f in forms:
            rows = base[(base["compound_formula"] == f)
                        & (base["sample_peak_id"].isin(member_ids))]
            ok_rows = rows[
                (pd.to_numeric(rows["ppm_error"], errors="coerce")
                 - cfg.prior_offset).abs() <= 2.0]
            if not len(ok_rows):
                continue
            eff = (float(ok_rows["ion_score"].mean())
                   - C.complexity_penalty(f))
            ranked.append((len(set(ok_rows["sample_peak_id"])), eff, f, ok_rows))
        ranked.sort(key=lambda t: (-t[0], -t[1], t[2]))
        if not ranked or ranked[0][0] < 2:
            continue   # the oracle must anchor >=2 member channels
        n_anchored, eff, winner, win_rows = ranked[0]
        tied = len(ranked) > 1 and ranked[1][0] == n_anchored and (eff - ranked[1][1]) < 0.02
        anchored_by_pid = {r["sample_peak_id"]: r for _, r in win_rows.iterrows()}
        # the oracle's own ion string per channel of the winner (anchored or not):
        # a ladder rung on a registered channel is committed under it. A caller's
        # scorer may also read a reagent-cluster rung no adduct registers (the
        # urea dimer +(CH4N2O)2H+): no rung looks it up, so it is left out rather
        # than keyed under a guessed label.
        win_ions = {}
        for _, r_ in scored[scored["is_base"] & (scored["compound_formula"] == winner)].iterrows():
            if not (isinstance(r_["ion_formula"], str) and r_["ion_formula"]):
                continue
            try:
                win_ions[_mech_to_adduct(r_)] = r_["ion_formula"]
            except UnknownAdductError:
                continue
        # the ion each member is committed under: an anchored member the oracle's
        # string, a ladder rung `_rung_ion`
        member_ion = {h.peak_id: (anchored_by_pid[h.peak_id]["ion_formula"] if h.peak_id in anchored_by_pid
                                  else _rung_ion(winner, h, reagent, win_ions)) for h in cert.hits}
        # diagnostic-isotope gate for isotope-confirmable winners (13C never counts),
        # keyed on the IONS the certificate commits (C11+c): a line the scorer found
        # under another ion of the winner (a bromide cluster no member is) is no
        # line of the certificate. A line naming only the reagent halogen's heavy
        # isotope ('81Br', '13C+81Br') of a winner that carries no Br counts only on a
        # certificate of >= 3 channels, where two other ions confirm (the user,
        # 2026-10-02): on two, one file, two ions and the reagent's own line are not
        # enough. The winner's own 34S / 37Cl (and a Br winner's 81Br) count on two.
        wf = C.parse_formula(winner)
        wants_iso = any(wf.get(el, 0) > 0 for el in ("S", "Cl", "Br"))
        cert_ions = {i for i in member_ion.values() if isinstance(i, str) and i}
        win_kids = kids[(kids["compound_formula"] == winner) & kids["ion_formula"].isin(cert_ions)]
        diag = (_CERT_DIAG_ISO if wf.get("Br", 0) or cert.n_channels >= 3
                else tuple(d for d in _CERT_DIAG_ISO if d != "81Br"))
        iso_ok = bool(win_kids["iso_label"].astype(str).str.contains(
            "|".join(diag), na=False).any())
        # the element gate (element_evidence's predicate): on an Orbitrap-class run the peak list decides
        ee = _cert_element_evidence(ee_ctx, cert, member_ion, wf, reagent_lines=cert.n_channels >= 3)
        own = [el for el in _SAT.EE_ELEMENTS if wf.get(el, 0) > 0]
        own_confirmed = any(_SAT.EE_CONFIRMED in ee.get(el, ()) for el in own)
        if ee_ctx is not None:
            iso_ok = own_confirmed or _SAT.EE_CONFIRMED in ee.get("reagent", ())
        contradicted = [el for el in own if _SAT.EE_CONTRADICTED in ee.get(el, ())]
        non_curated = winner not in curated
        mono_off = [el for el in ("P", "I")
                    if wf.get(el, 0) > 0 and getattr(profile, f"max_{el}", 99) == 0 and non_curated]
        gate_ok = not contradicted and not (mono_off and cert.n_channels < 3)
        # on a TOF-class batch no own S / Cl / Br / Si line counts as confirmed:
        # ee_ctx is Orbitrap-only, and the scorer's 34S / 37Cl label is no
        # evidence where M+1 / M+2 lines run ~1.3-2x their prediction (measured
        # on a field TOF and a chamber nitrate TOF bench). About 70 % of the
        # +HNO3 pairs a nitrate TOF's residual holds are chance coincidences
        # (control offsets HNO3 + k x 4 mDa), and none of the pair commits there
        # carried a reviewed line's formula; the curated S acids (MSA, H2SO4,
        # the sulfonamides) commit in passes 0 / 3 and stay exempt here.
        tof_pair_gate = tof_batch and bool(own)
        if _reagent_acid_pair(cert) and non_curated and (
                mono_off or (ee_ctx is not None and own and not own_confirmed) or tof_pair_gate):
            out["gated"] += 1
            why = (f"{'/'.join(mono_off)} budgeted at 0 in {getattr(profile, 'label', '?')}" if mono_off
                   else f"no {'/'.join(own)} line confirmed in the peak list" if ee_ctx is not None
                   else f"a TOF confirms no {'/'.join(own)} line of a two-channel pair")
            log(f"[pass7] {winner} @core {cert.core_mass:.4f} not committed: a two-channel "
                f"{'/'.join(sorted(h.adduct for h in cert.hits))} pair differs by the reagent acid "
                f"(the ordinary cluster pattern) and {why}")
            continue
        # the commit contract over the member ions: an element any member shows
        # stands; one no member shows while a member's file would show it (its
        # line predicted at >= COMMIT_LINE_X_FLOOR x the resolved gate, absent)
        # refuses the certificate -- nothing committed, nothing displaced, the
        # reason on the unexplained members' rows. An F reading the certificate
        # box cannot offer is then left to the late families.
        if own:
            lv = _SAT.pool_line_verdicts(line_gate.row_verdict(ledger, h.peak_id, winner, member_ion.get(h.peak_id))
                                         for h in cert.hits)
            if lv["verdict"] == _SAT.LG_REFUSED:
                out["line_refused"] = out.get("line_refused", 0) + 1
                log(f"[pass7] {winner} @core {cert.core_mass:.4f} not committed: its own line is absent "
                    f"where the file would show it ({lv['why']})")
                for h in cert.hits:
                    _SAT.record_refusal(ledger, h.peak_id, reading=f"{winner} {h.adduct}",
                                        route="pass 7 certified", why=lv["why"])
                continue
        # optional TS corroboration (guarded: fully optional)
        ts_note = ""
        if ts_peaks is not None and len(ts_peaks):
            cov = CN.ts_covariation(ts_peaks, [h.mz for h in cert.hits])
            if cov is not None:
                ts_note = (f"; member channels co-vary in time (r_min={cov:.2f})"
                           if cov >= 0.6 else
                           f"; member channels DO NOT co-vary (r_min={cov:.2f})")
                if cov < 0.3:
                    log(f"[pass7] skip {winner} @core {cert.core_mass:.4f}: "
                        f"channels anti-correlated in time (r_min={cov:.2f})")
                    continue
        n_corr = CN.corroboration_count(
            cert.n_channels, iso_confirmed=iso_ok,
            ts_covaries=bool(ts_note and "co-vary in time" in ts_note))
        conf = ("Good (certified)"
                if (iso_ok or (not wants_iso and cert.n_channels >= 3)) and not tied
                else "Low (certified)")
        cert_desc = (f"CERTIFIED core {cert.core_mass:.4f} by {cert.n_channels} "
                     f"channels (spread {cert.spread_mda:.2f} mDa): "
                     + ", ".join(f"{h.mz:.4f}[{h.adduct}"
                                 + (f"+{h.cluster_order}R]" if h.cluster_order else "]")
                                 for h in cert.hits))
        committed_any = False
        # a gated winner (an element contradicted, or an off-budget P / I on two
        # channels) commits on unexplained peaks at most -- it never displaces
        strong_cert = (iso_ok or cert.n_channels >= 3) and gate_ok
        displaced_note: dict = {}
        for h in cert.hits:
            try:
                role_now = L.role_of(ledger, h.peak_id)
                if role_now == L.ROLE_M0 and h.peak_id in weak_ids:
                    row_i = ledger.index[ledger["peak_id"] == h.peak_id][0]
                    inc_formula = str(ledger.at[row_i, "neutral_formula"])
                    inc_adduct = str(ledger.at[row_i, "adduct"])
                    if inc_formula == winner:
                        # the certificate CONFIRMS the incumbent -- corroboration,
                        # not displacement (the tier engine sees the channels)
                        out["corroborated_existing"] += 1
                        continue
                    if not strong_cert:
                        continue   # a 2-channel no-iso cert is not stronger evidence
                    L.clear_assignment(
                        ledger, h.peak_id,
                        reason=f"displaced by certified-neutral {winner}: "
                               f"{cert.n_channels}-channel certificate"
                               + ("+isotope envelope" if iso_ok else "")
                               + f" outweighs weak {inc_formula} {inc_adduct}")
                    displaced_note[h.peak_id] = (
                        f"; DISPLACED weak incumbent {inc_formula} {inc_adduct}")
                    out["displaced"] += 1
                elif role_now != L.ROLE_UNEXPLAINED:
                    continue
                r = anchored_by_pid.get(h.peak_id)
                if r is not None:
                    L.commit_assignment(
                        ledger, h.peak_id,
                        neutral_formula=winner,
                        adduct=_mech_to_adduct(r),
                        ion_formula=r["ion_formula"],
                        ion_score=float(r["ion_score"]),
                        compound_score=_f(r.get("compound_score")),
                        ppm_error=_f(r.get("ppm_error")),
                        tied=tied,
                        pass_no=7,
                        method="certified:multi-channel",
                        confidence=conf,
                        commentary=(f"Pass 7 (certified-neutral): {winner} -- {cert_desc}"
                                    f"; {n_corr} corroborations"
                                    + ("; diagnostic isotope envelope confirmed" if iso_ok else "")
                                    + ts_note
                                    + displaced_note.get(h.peak_id, "")),
                    )
                else:
                    # a ladder rung above the oracle's registered channels
                    # ([M+2R+H]+ ...): committed on the certificate evidence,
                    # with the rung's OWN ppm vs the certified core so the
                    # calibrated mass-gate audit can judge it.
                    off = next(o for a, n, o in offsets
                               if a == h.adduct and n == h.cluster_order)
                    theo = cert.core_mass + off
                    rung_ppm = (h.mz - theo) / theo * 1e6
                    rung_adduct = (h.adduct if h.cluster_order == 0 else
                                   f"[M+{h.cluster_order}R{h.adduct[2:]}")
                    L.commit_assignment(
                        ledger, h.peak_id,
                        neutral_formula=winner,
                        adduct=rung_adduct,
                        ion_formula=member_ion[h.peak_id],
                        ion_score=float(win_rows["ion_score"].min()),
                        ppm_error=float(rung_ppm),
                        tied=tied,
                        pass_no=7,
                        method="certified:ladder-rung",
                        confidence=conf,
                        commentary=(f"Pass 7 (certified-neutral, ladder rung "
                                    f"n={h.cluster_order}): {winner} -- {cert_desc}"
                                    + ts_note
                                    + displaced_note.get(h.peak_id, "")),
                    )
                    out["rungs_committed"] += 1
                out["peaks_claimed"] += 1
                committed_any = True
                # the committed ion's OWN scored satellites (C11+c, I7b): keyed on
                # the compound alone, every member took the lines of the certificate's
                # other ions (chloroacetic acid's bromide cluster its nitrate
                # cluster's 37Cl lines, 14.93 Da below it); a ladder rung reads its
                # own ion (`_rung_ion`)
                h_ion = member_ion[h.peak_id]
                for _, k in kids[(kids["compound_formula"] == winner)
                                 & (kids["ion_formula"] == h_ion)
                                 & (kids["sample_peak_id"] != h.peak_id)].iterrows():
                    # a heteroatom line is the member's own only by the envelope
                    # sweep's test (calibrated Orbitrap-class run): the scorer's
                    # window took a line 2.5-3.2 ppm off a P/S certificate's 34S
                    # position as its 34S line
                    if not scored_line_is_own(ledger, h.peak_id, k["sample_peak_id"], h_ion,
                                              k["iso_label"], cfg, cache=own_cache):
                        out["iso_not_own"] = out.get("iso_not_own", 0) + 1
                        continue
                    try:
                        L.attach_isotopologue(ledger, k["sample_peak_id"], h.peak_id,
                                              iso_label=k["iso_label"],
                                              iso_match_score=_f(k["iso_score"]))
                        out["iso_attached"] += 1
                    except L.LedgerError:
                        continue
            except L.LedgerError:
                continue
        if committed_any:
            out["committed"] += 1
            log(f"[pass7] {winner} committed on {cert.n_channels} channels "
                f"@core {cert.core_mass:.4f} ({conf}"
                + (", iso-confirmed" if iso_ok else "") + ")")
    log(f"[pass7] {out}")
    return out
