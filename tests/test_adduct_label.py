"""Offline tests for `passes.core._mech_to_adduct`: the adduct label a row is
committed under, derived from the exact ion-minus-compound element difference.

The diff -> label table used to be a hand-written dict with a "[M-H]-" default,
so every channel a profile declared but the dict did not key was written to the
ledger as a deprotonation with the right ion formula (the urea cluster, [M+I2]-,
[M-CH3]+, and the propylaminium cluster: 209 of 291 pass-1 commits of its first
file). The table is now built from chemistry.ADDUCT_SHIFTS and an unkeyed diff
raises."""
import importlib.util

import pytest

from peaky.chem import chemistry as C
from peaky.assignment.passes import core as PC

NEUTRAL = "C10H16O4"


def _builtin_adducts() -> list[str]:
    """The labels chemistry ships, read off a fresh copy of the module: the live
    table also holds whatever other tests registered at run time (solvent
    cluster rungs), which can legitimately share a composition."""
    spec = importlib.util.spec_from_file_location("_chem_fresh", C.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.ADDUCT_SHIFTS)


BUILTIN = _builtin_adducts()


def _group(adduct: str, *, labelled: bool) -> dict:
    """What `adduct` adds to its neutral: the built-in group formula
    (chemistry.ADDUCT_GROUPS, the source _mech_to_adduct keys on; the label
    grammar cannot read a labelled atom inside a token, '[M+H^NO3+^NO3]-'),
    else the label grammar (Na, K, run-time labels)."""
    g = C.ADDUCT_GROUPS.get(adduct)
    if g is None:
        return C.adduct_delta(adduct, labelled=labelled)
    return dict(g) if labelled else C.fold_isotopes(dict(g))


def _ion(neutral: str, adduct: str, *, labelled: bool, sign: str) -> str | None:
    """The ion formula string `neutral` + `adduct` would carry, None when the
    adduct removes more than the neutral has."""
    cnt = dict(C.parse_formula(neutral))
    for el, n in _group(adduct, labelled=labelled).items():
        cnt[el] = cnt.get(el, 0) + n
    if min(cnt.values()) < 0:
        return None
    return C.format_formula({k: v for k, v in cnt.items() if v}) + sign


def _label(ion: str, comp: str = NEUTRAL, **extra) -> str:
    return PC._mech_to_adduct({"ion_formula": ion, "compound_formula": comp, **extra})


@pytest.mark.parametrize("adduct", BUILTIN)
def test_every_builtin_adduct_round_trips(adduct):
    """Each shipped label comes back from the ion it makes, with the
    charge sign the server writes and the '^' marker a labelled reagent writes."""
    sign = "+" if adduct.rstrip(".").endswith("+") else "-"
    ion = _ion(NEUTRAL, adduct, labelled="^" in adduct, sign=sign)
    assert ion is not None
    assert _label(ion) == adduct


def test_no_two_builtin_adducts_share_a_diff_and_a_sign():
    """The diff cannot tell two such labels apart -- the table would keep the
    first and silently re-label the second. Labelled reagents are the one
    allowed overlap: they are read on their unfolded diff (the '^' marker)."""
    seen = {}
    for lab in BUILTIN:
        key = (PC._diff_key(_group(lab, labelled=True)), PC._label_polarity(lab))
        assert key not in seen, f"{lab} and {seen.get(key)} share {key}"
        seen[key] = lab


def test_the_propylaminium_cluster_is_not_a_deprotonation():
    # the regression: C8H12O4 . C3H10N+ was committed as "[M-H]-"
    assert _label("C11H22NO4+", "C8H12O4") == "[M+C3H7NH3]+"
    # the same ion read as the protonated amine X+C3H9N is a different row, and
    # its own label
    assert _label("C11H22NO4+", "C11H21NO4") == "[M+H]+"


def test_an_unregistered_diff_raises_instead_of_reading_deprotonation():
    with pytest.raises(PC.UnknownAdductError, match=r"C\+3 H\+11 N\+1"):
        _label("C11H23NO4+", "C8H12O4")             # C3 H11 N: no such channel
    with pytest.raises(PC.UnknownAdductError):
        _label("C5H12NaO5-", "C5H10O")


def test_a_signed_ion_is_never_labelled_with_the_other_polarity():
    # (H+1) is a cation channel only: a negative ion presenting it is no
    # registered reading, not "[M+H]+"
    with pytest.raises(PC.UnknownAdductError, match="anion"):
        _label("C10H17O4-")
    # and a positive ion with the nitrate diff is not "[M+NO3]-"
    with pytest.raises(PC.UnknownAdductError, match="cation"):
        _label("C10H16NO7+")


def test_polarity_twins_resolve_by_the_charge_sign():
    assert _label("C10H15O4-") == "[M-H]-"
    assert _label("C10H15O4+") == "[M-H]+"          # hydride abstraction
    assert _label("C10H16O4-.") == "[M]-."
    assert _label("C10H16O4+.") == "[M]+."
    # an unsigned ion: the negative reading where both exist, the server's bare
    # '+' stamp flips it, and a one-polarity diff needs no sign
    assert _label("C10H15O4") == "[M-H]-"
    assert _label("C10H16O4") == "[M]-."
    assert _label("C10H16O4", ionization_mechanism="+") == "[M]+."
    assert _label("C9H13O4") == "[M-CH3]+"


def test_labelled_reagents_follow_the_caret_marker():
    assert _label("C10H16NO7-") == "[M+NO3]-"
    assert _label("C10H16O7^N-") == "[M+^NO3]-"
    assert _label("C10H20NO4+") == "[M+NH4]+"
    assert _label("C10H20^NO4+") == "[M+^NH4]+"
    # the labelled dehydration alias has no 14N twin: reached either way
    assert _label("C10H18^NO3+") == "[M+^NH4-H2O]+"
    assert _label("C10H18NO3+") == "[M+^NH4-H2O]+"
    # a 14N nitrate cluster on a 15N-organonitrate stays 14N: the marker in the
    # ion string belongs to the compound, not to the adduct
    assert _label("C5H8N^NO8-", "C5H8^NO5") == "[M+NO3]-"
    assert _label("C5H8^N2O8-", "C5H8^NO5") == "[M+^NO3]-"


def test_a_label_registered_at_run_time_is_keyed_without_editing_the_table():
    lab = "[M+C2H8N]+"                              # not a real channel
    assert lab not in C.ADDUCT_SHIFTS
    with pytest.raises(PC.UnknownAdductError):
        _label("C12H24NO4+")
    try:
        C.register_adduct(lab, 2 * C.M["C"] + 8 * C.M["H"] + C.M["N"] - C.M_E)
        assert _label("C12H24NO4+") == lab
    finally:
        del C.ADDUCT_SHIFTS[lab]
    with pytest.raises(PC.UnknownAdductError):
        _label("C12H24NO4+")


def test_adduct_delta_grammar():
    assert C.adduct_delta("[M+HBr+Br]-") == {"H": 1, "Br": 2}
    assert C.adduct_delta("[M-CH3]+") == {"C": -1, "H": -3}
    assert C.adduct_delta("[M]+.") == {}
    assert C.adduct_delta("[M+(CH4N2O)H]+") == {"C": 1, "H": 5, "N": 2, "O": 1}
    assert C.adduct_delta("[M+(C2H6O)(C2H6O)H]+") == {"C": 4, "H": 13, "O": 2}
    assert C.adduct_delta("[M+C3H7NH3]+") == {"C": 3, "H": 10, "N": 1}
    assert C.adduct_delta("[M+^NO3]-") == {"N": 1, "O": 3}
    assert C.adduct_delta("[M+^NO3]-", labelled=True) == {"^N": 1, "O": 3}
    assert C.adduct_delta("not an adduct") is None
