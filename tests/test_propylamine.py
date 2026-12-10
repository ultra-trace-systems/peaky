"""Offline tests for the protonated-propylamine (PAm) reagent profile: the
[M+C3H7NH3]+ cluster channel registered in every table a channel has to be in,
the `aminium` context, auto-detect from the server mechanism, the reagent
cluster library, and the reagent-N isobar handling the cluster's N gets."""
import pandas as pd
import pytest

from peaky.chem import chemistry as C, contexts as X, profiles as P, reagents as R
from peaky.io import io_mascope as IO, local_scoring as LS
from peaky.assignment import cleanup, tiers
from peaky.assignment.passes import core as PC

ADDUCT = "[M+C3H7NH3]+"


def test_profile_resolves():
    prof = P.resolve("PAm")
    assert prof.polarity == "+"
    assert prof.adducts == ["[M+H]+", ADDUCT]
    assert prof.detect_adduct == ADDUCT
    assert prof.context == "aminium"
    assert prof.ranges == "C0-30 H0-70 N0-4 O0-15 S0-2"
    for alias in ("pam", "propylamine", "n-propylamine", "propylaminium"):
        assert P.resolve(alias).name == "PAm", alias


def test_the_cluster_shift_is_protonated_propylamine():
    # C3H10N+ = 3 C + 10 H + N - e
    assert C.ADDUCT_SHIFTS[ADDUCT] == pytest.approx(60.0807757, abs=1e-6)
    assert C.ion_mz("C8H12O4", ADDUCT) == pytest.approx(
        C.neutral_mass("C11H22NO4") - C.M_E, abs=1e-9)
    assert C.adduct_delta(ADDUCT) == {"C": 3, "H": 10, "N": 1}


def test_the_channel_is_registered_everywhere_a_channel_is_read():
    # the server mechanism, in the standard spelling, both ways
    assert IO.ADDUCT_TO_MECH[ADDUCT] == "[M+C3H7NH3]+"
    assert IO.MECH_TO_ADDUCT["[M+C3H7NH3]+"] == ADDUCT
    # the label a committed row is written under
    assert PC._mech_to_adduct({"ion_formula": "C11H22NO4+",
                               "compound_formula": "C8H12O4"}) == ADDUCT
    # an N-donor: X.C3H10N+ is the same ion as [M+H]+ of the amine X+C3H9N
    assert ADDUCT in tiers.N_DONOR_ADDUCTS
    x = "C8H12O4"
    amine = C.format_formula({**C.parse_formula(x), "C": 11, "H": 21, "N": 1})
    assert tiers._ion_counts(x, ADDUCT) == tiers._ion_counts(amine, "[M+H]+")
    # the hydrocarbon re-read absorbs the cluster minus its proton
    hc = dict(C.adduct_delta(ADDUCT))
    hc["H"] -= 1
    assert cleanup._REAGENT_N_CLUSTERS[ADDUCT] == hc


def test_auto_detect_from_the_server_mechanism():
    peaks = pd.DataFrame({"peak_id": [1, 2], "mz": [232.154, 60.081],
                          "ionization_mechanism": ["[M+C3H7NH3]+", "[M+H]+"]})
    assert IO.detect_adducts(peaks) == [ADDUCT, "[M+H]+"]
    assert P.resolve("auto", peaks).name == "PAm"


def test_the_aminium_context_admits_the_small_amines_uronium_refuses():
    ctx = X.get_context("aminium")
    assert ctx is X.get_context("amine-cims")
    assert ctx.polarity == "positive"
    assert set(ctx.reagent_adducts) == {"[M+H]+", ADDUCT}
    # trimethylamine / diethylamine: H/C 3.0 / 2.75, the protonated channel's
    # analytes in an amine source
    for f in ("C3H9N", "C4H11N", "C6H15N"):
        assert X.filter_by_context(f, "aminium")[0], f
    assert not X.filter_by_context("C3H9N", "uronium")[0]
    # the profile's N box fits under the context cap
    assert ctx.max_N >= 4
    # oxygenates and acids, the cluster channel's analytes, still pass
    assert X.filter_by_context("C8H12O4", "aminium")[0]


def test_reagent_cluster_library():
    assert R.reagent_for_adducts(P.resolve("PAm").adducts) == "propylamine"
    lib = R.build_library("propylamine")
    by_formula = {f: mz for _l, mz, f in lib}
    assert by_formula["C3H10N+"] == pytest.approx(60.0807757, abs=1e-6)
    assert by_formula["C6H19N2+"] == pytest.approx(119.1542750, abs=1e-6)
    # no [R_n+NH4]+ multimers for an amine (urea keeps them)
    assert all(not lab.endswith("+NH4]+") for lab, _m, _f in lib)
    assert any(lab.endswith("+NH4]+") for lab, _m, _f in R.build_library("urea"))


def test_local_scoring_commits_the_cluster_under_its_own_label():
    """End to end through the scorer: a C8H12O4 cluster ion scored on the
    channel comes back labelled [M+C3H7NH3]+, not [M-H]- (the regression)."""
    mz = C.ion_mz("C8H12O4", ADDUCT)
    peaks = pd.DataFrame({"peak_id": ["a", "b"], "mz": [mz, mz + 1.00336],
                          "height": [500_000.0, 60_000.0]})
    res = LS.score_candidates_local(peaks, ["C8H12O4"], [ADDUCT])
    base = res[res["is_base"].astype(bool) & res["sample_peak_id"].notna()]
    assert len(base), res
    labels = {PC._mech_to_adduct(r) for r in base.to_dict(orient="records")}
    assert labels == {ADDUCT}


def test_a_pure_hydrocarbon_on_the_cluster_is_re_read_as_the_amine():
    led = pd.DataFrame([dict(peak_id="u", role="M0", neutral_formula="C5H8",
                             adduct=ADDUCT, ion_formula="C8H18N+", dbe=2.0)]).assign(tier="Assigned")
    out = cleanup.relabel_reagent_n_adducts(led, log=lambda *a: None)
    assert out == {"reagent_n_relabeled": 1}
    assert led.at[0, "neutral_formula"] == "C8H17N"
    assert led.at[0, "adduct"] == "[M+H]+"
    assert led.at[0, "ion_formula"] == "C8H18N+"        # the same ion
