"""The STRICT small-acid band on negative-mode TOF and unknown-class runs
(chem/contexts.py: run_profile, small_acid_band_applies, ContextProfile.small_acid_band_strict).

The C3-C4 polycarbonyl-acid band widens the Van Krevelen windows for malonic / maleic /
malic / tartaric / mesoxalic-type acids. On an Orbitrap nitrate run it reads Ceff = C + Si
and lets S, Si and halogens through; a TOF cannot test any of those by an isotope line, so
the runs it is newly opened on take it strict: C, H and O only, a real C of 3-4. The
Orbitrap cases (nitrate: the loose band with the skeleton readings; bromide / iodide / other
reagents and the trace-first sample: nothing) stay exactly as they were. Offline, no scorer.
"""
from __future__ import annotations

import dataclasses
import itertools

import pytest

from peaky.assignment import plausibility as PL
from peaky.chem import chemistry as C
from peaky.chem import contexts as X

STRICT = {"small_acid_band": True, "small_acid_band_strict": True}
ORBI_NITRATE = {"nox_skeleton": True, "small_acid_band": True}
HALOGENS = ("F", "Cl", "Br", "I")


def tof(ctx: str, reagent: str | None = "NO3", klass: str | None = "tof", **kw) -> X.ContextProfile:
    return X.run_profile(X.get_context(ctx), reagent=reagent, instrument_class=klass, **kw)


def keep(f: str, prof: X.ContextProfile) -> bool:
    return X.filter_by_profile(f, prof)[0]


# --- the scope: which runs take the band, and which way ------------------------------------------------------
@pytest.mark.parametrize("ctx", ["clean-chamber", "ambient-air", "chamber"])
@pytest.mark.parametrize("reagent,klass", [("NO3", "tof"), ("Br", "tof"), ("I", "tof"), ("NO3_15N", "tof"),
                                           ("NO3+Br", "tof"), (None, "tof"), ("NO3", None), ("Br", None)])
def test_negative_tof_and_unknown_class_runs_take_the_strict_band(ctx, reagent, klass):
    for trace in (False, True):          # a TOF trace-first sample too: its residual files run without the flag
        p = tof(ctx, reagent, klass, trace_sample=trace)
        assert X.profile_flags(p) == STRICT, (reagent, klass, trace)
        assert not p.nox_skeleton
        # the record round-trips: the evidence levels' space and the PDF rebuild the same profile
        assert X.as_profile(ctx, X.profile_flags(p)) == p


def test_orbitrap_runs_and_positive_runs_are_unchanged():
    amb = X.get_context("ambient-air")
    # the Orbitrap nitrate case: the skeleton readings and the LOOSE band, as before
    for r in ("NO3", "NO3_15N"):
        p = X.run_profile(amb, reagent=r, instrument_class="orbitrap")
        assert X.profile_flags(p) == ORBI_NITRATE and not p.small_acid_band_strict
        assert p == dataclasses.replace(amb, nox_skeleton=True, small_acid_band=True)
    # Orbitrap bromide / iodide / unknown reagent, and the Orbitrap nitrate trace sample: the named context
    for kw in (dict(reagent="Br", instrument_class="orbitrap"), dict(reagent="I", instrument_class="orbitrap"),
               dict(reagent=None, instrument_class="orbitrap"),
               dict(reagent="NO3", instrument_class="orbitrap", trace_sample=True)):
        assert X.run_profile(amb, **kw) is amb, kw
    # a positive-mode run, on any class, whatever its context says
    for ctx, r in (("uronium", "Ur"), ("easyic", "EasyIC"), ("ambient-air", "NH4_15N"), ("ambient-air", "Ur")):
        for klass in ("tof", None, "orbitrap"):
            base = X.get_context(ctx)
            assert X.run_profile(base, reagent=r, instrument_class=klass) is base, (ctx, r, klass)
    # no reagent named: the context's polarity decides
    assert X.run_profile(X.get_context("uronium"), reagent=None, instrument_class="tof") is X.get_context("uronium")


@pytest.mark.parametrize("ctx", ["ambient-air", "clean-chamber", "chamber"])
@pytest.mark.parametrize("adducts", [["[M+H]+"], ["[M+H3O]+"], ["[M+H]+", "[M+Na]+"], ["[M-H]-", "[M+H]+"]])
@pytest.mark.parametrize("klass", ["tof", None])
def test_positive_channels_that_name_no_reagent_keep_the_named_context(ctx, adducts, klass):
    # a single-sample run whose channels match no registered profile (`--adducts "[M+H]+"`, an
    # auto-detected [M+H3O]+): no reagent to ask, and the context's default polarity is negative;
    # the run's own channels say it reads cations, so nothing is switched on
    from peaky.assignment import assign as A
    base = X.get_context(ctx)
    for trace in (False, True):
        assert A.run_context_profile(base, reagent_profile=None, adducts=adducts, instrument_class=klass,
                                     trace_sample=trace) is base, (adducts, klass, trace)
        assert X.run_profile(base, reagent=None, instrument_class=klass, trace_sample=trace,
                             polarity="positive") is base


@pytest.mark.parametrize("adducts", [["[M-H]-"], ["[M+NO3]-"], ["[M-H]-", "[M+Br]-"]])
def test_negative_channels_that_name_no_reagent_take_the_strict_band(adducts):
    from peaky.assignment import assign as A
    for klass in ("tof", None):
        p = A.run_context_profile("ambient-air", reagent_profile=None, adducts=adducts, instrument_class=klass,
                                  trace_sample=False)
        assert X.profile_flags(p) == STRICT, (adducts, klass)
    # on an Orbitrap the channels change nothing: only the nitrate reagent case switches
    assert A.run_context_profile("ambient-air", reagent_profile=None, adducts=["[M-H]-"],
                                 instrument_class="orbitrap", trace_sample=False) == X.get_context("ambient-air")


def test_the_runs_channels_decide_polarity_before_the_reagent_and_the_context():
    from peaky.assignment import assign as A
    assert A.adduct_polarity(["[M+H]+"]) == "positive"
    assert A.adduct_polarity(["[M-H]-", "[M+NH4]+"]) == "positive"     # any cation form: assign.run's rule
    assert A.adduct_polarity(["[M+NO3]-"]) == "negative"
    assert A.adduct_polarity([]) is None and A.adduct_polarity(None) is None
    # a negative reagent whose run reads cations (channels forced over --reagent): the channels decide
    amb = X.get_context("ambient-air")
    assert X.run_profile(amb, reagent="NO3", instrument_class="tof", polarity="positive") is amb
    # a positive context whose run reads anions: the channels decide
    uro = X.get_context("uronium")
    assert X.profile_flags(X.run_profile(uro, reagent=None, instrument_class="tof", polarity="negative")) == STRICT
    # the Orbitrap nitrate case is not polarity-gated: it is unchanged
    p = X.run_profile(amb, reagent="NO3", instrument_class="orbitrap", polarity="negative")
    assert X.profile_flags(p) == ORBI_NITRATE


def test_a_profile_that_carries_its_switches_is_not_switched_again():
    p = tof("ambient-air")
    assert X.run_profile(p, reagent="NO3", instrument_class="tof") is p
    orbi = X.run_profile(X.get_context("ambient-air"), reagent="NO3", instrument_class="orbitrap")
    assert X.run_profile(orbi, reagent="NO3", instrument_class="orbitrap") is orbi


# --- what the band admits and refuses -----------------------------------------------------------------------
def test_tof_clean_chamber_admits_the_small_acids_and_nothing_beside_them():
    """The clean-chamber DBE/C 0.7 and H/C 0.9 windows refuse C4H4O4-O7 (DBE/C 0.75) and C3H2O4
    (H/C 0.67); the strict band admits them. An organonitrate (no skeleton reading on a TOF), a C5
    and an organochlorine (cap 0) stay refused."""
    named, run = X.get_context("clean-chamber"), tof("clean-chamber")
    for f in ("C4H4O4", "C4H4O5", "C4H4O6", "C4H4O7", "C3H2O4"):
        assert not keep(f, named) and keep(f, run), f
    for f in ("C4H5NO7", "C5H4O4", "C10H16Cl2O5"):
        assert not keep(f, named) and not keep(f, run), f


@pytest.mark.parametrize("reagent,klass", [("NO3", "tof"), ("Br", "tof"), ("NO3", None)])
def test_tof_air_keeps_refusing_cho_s_and_c2si_acids(reagent, klass):
    """On an air context (S and Si caps 1) the loose band admits C3H2O4S, C4H2O6S, C2H2O4Si and
    C2H4O5Si (Ceff = C + Si = 3); the strict band refuses every one, as the named context does.
    The Orbitrap nitrate run keeps the loose band and still admits them."""
    named, run = X.get_context("ambient-air"), tof("ambient-air", reagent, klass)
    orbi = X.run_profile(named, reagent="NO3", instrument_class="orbitrap")
    for f in ("C3H2O4S", "C4H2O6S", "C2H2O4Si", "C2H4O5Si"):
        assert not keep(f, named) and not keep(f, run), f
        assert not X.small_acid_band_applies(C.parse_formula(f), run), f
        assert keep(f, orbi), f
    # the CHO acids of the same skeletons are in
    for f in ("C3H2O4", "C3H4O5", "C4H2O6"):
        assert X.small_acid_band_applies(C.parse_formula(f), run) and keep(f, run), f


def test_strict_predicate_refuses_every_other_element():
    band = dataclasses.replace(X.get_context("none"), small_acid_band=True, small_acid_band_strict=True)
    assert X.small_acid_band_applies({"C": 4, "H": 4, "O": 5}, band)
    for extra in ("N", "^N", "S", "Si", "P", *HALOGENS):
        cnt = {"C": 4, "H": 4, "O": 5, extra: 1}
        assert not X.small_acid_band_applies(cnt, band), extra
    # a zero count is no element
    assert X.small_acid_band_applies({"C": 3, "H": 2, "O": 4, "S": 0}, band)
    # Ceff is the real C: C2 + Si is out, C5 is out
    assert not X.small_acid_band_applies({"C": 2, "H": 2, "O": 4, "Si": 1}, band)
    assert not X.small_acid_band_applies({"C": 5, "H": 4, "O": 6}, band)


def test_the_strict_band_exempts_no_silicon_carbon_cluster():
    """The carbon-cluster demote's band exemption follows the band: C2H2O4Si (DBE/C 1.0 on its
    two carbons) is exempt on the Orbitrap nitrate run's loose band, a cluster on a TOF as on the
    named context."""
    named = X.get_context("ambient-air")
    orbi = X.run_profile(named, reagent="NO3", instrument_class="orbitrap")
    for f in ("C2H2O4Si", "C2H4O5Si"):
        cnt = C.parse_formula(f)
        assert PL.is_carbon_cluster(cnt) and PL.is_carbon_cluster(cnt, tof("ambient-air"))
        assert not PL.is_carbon_cluster(cnt, orbi)


# --- the alias regression: what the band adds, enumerated to each context's caps ----------------------------
#: carbon numbers enumerated with every heteroatom up to the context's caps (a Ceff-read band
#: reaches C2 + Si ... C4; C5-C6 show nothing beyond it), then CHON-only up to C30
C_FULL, C_MAX = 6, 30
#: a cap of 99 (no limit) is enumerated to this many atoms of the element, halogens in total
OPEN_CAP = 2


def _box(prof: X.ContextProfile):
    """Every DBE-parity-valid neutral of the enumeration box: C1-C30, H up to the saturation of
    C + Si, O up to min(2C + 2, the grid's O box) and, for C <= C_FULL, N, S, Si and each halogen
    up to the context's cap (`OPEN_CAP` for an open one); N up to its cap at every C."""
    caps = {el: min(getattr(prof, f"max_{el}"), OPEN_CAP) for el in ("N", "S", "Si", *HALOGENS)}
    for c in range(1, C_MAX + 1):
        rng = [range((cap if c <= C_FULL or el == "N" else 0) + 1) for el, cap in caps.items()]
        for het in itertools.product(*rng):
            hd = dict(zip(caps, het))
            hx = sum(hd[x] for x in HALOGENS)
            if hx > OPEN_CAP:
                continue
            for h in range(0, max(2 * (c + hd["Si"]) + 2 + hd["N"] - hx, 0) + 1):
                if (h + hx + hd["N"]) % 2:
                    continue
                for o in range(0, min(2 * c + 2, prof.grid_o_max) + 1):
                    yield C.format_formula({k: v for k, v in {"C": c, "H": h, "O": o, **hd}.items() if v})


def _added(named: X.ContextProfile, run: X.ContextProfile) -> set:
    return {f for f in _box(named) if keep(f, run) and not keep(f, named)}


@pytest.mark.parametrize("ctx,n_added", [("clean-chamber", 19), ("ambient-air", 22), ("chamber", 19)])
def test_the_strict_band_adds_only_c3_c4_cho_formulas(ctx, n_added):
    named, run = X.get_context(ctx), tof(ctx)
    added = _added(named, run)
    assert len(added) == n_added, sorted(added)
    for f in added:
        cnt = C.parse_formula(f)
        assert set(k for k, v in cnt.items() if v) <= {"C", "H", "O"}, f
        assert cnt["C"] in (3, 4) and cnt.get("N", 0) == cnt.get("S", 0) == cnt.get("Si", 0) == 0, f
    # it only loosens: nothing the named context admits is refused
    assert not {f for f in _box(named) if keep(f, named) and not keep(f, run)}
    # every reagent and the unknown class get the same profile, so the same set
    for r, k in (("Br", "tof"), ("I", None)):
        assert tof(ctx, r, k) == run


def test_the_enumeration_catches_the_loose_band():
    """The regression has teeth: on an air context the loose band (the Orbitrap nitrate one,
    without its skeleton readings) adds S- and Si-bearing formulas the strict one does not."""
    named = X.get_context("ambient-air")
    loose = dataclasses.replace(named, small_acid_band=True)
    extra = _added(named, loose) - _added(named, tof("ambient-air"))
    assert any("S" in C.parse_formula(f) for f in extra)
    assert {"C2H2O4Si", "C2H4O5Si", "C3H2O4S"} <= extra
