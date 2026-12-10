"""The TOF same-ion nitrate labelling convention (passes.core): on a TOF-class run
X [M+NO3]- and (X + HNO3) [M-H]- are one ion, and the reagent-cluster reading is
the reported decomposition -- in arbitration (`_nitrate_twin_first`, the twin scored
on the same peak), at commit (`_prefer_adduct_reading`'s nitrate branch, a pass that
proposed the [M-H]- reading alone), and in the reference-list prior, which follows
the ion (`_ion_keyed_reflist`) so it never separates the two. The acid exception
keeps [M-H]- where X fails the run's filter. Orbitrap and unknown-class runs keep
today's labels. Synthetic frames only."""
from __future__ import annotations

import pandas as pd

from peaky.assignment import ledger as L
from peaky.assignment.passes import core as PC
from peaky.assignment.passes.config import PassConfig
from peaky.chem import chemistry as C
from peaky.chem import contexts as X

CHAMBER = X.run_profile(X.get_context("clean-chamber"), reagent="NO3", instrument_class="tof")
AMB_TOF = X.run_profile(X.get_context("ambient-air"), reagent="NO3", instrument_class="tof")
ORBI = X.run_profile(X.get_context("ambient-air"), reagent="NO3", instrument_class="orbitrap")


def _row(**kw):
    base = dict(compound_formula=None, compound_score=None, compound_category=2, ion_formula=None,
                ion_score=None, ion_category=2, mechanism_id="m", isotope_formula=None, iso_label="M0",
                is_base=True, theo_mz=100.0, rel_abundance=1.0, iso_score=None, iso_category=2,
                sample_peak_id=None, sample_peak_mz=100.0, sample_peak_intensity=1e4, ppm_error=0.2,
                abundance_error=0.0)
    base.update(kw)
    return base


NO3_RUN = ("[M+NO3]-", "[M-H]-")


def _cfg(klass, **kw):
    kw.setdefault("run_adducts", NO3_RUN)
    cfg = PassConfig(**kw)
    cfg.instrument_class = klass
    return cfg


def _tie_scored():
    """The chamber bench's 192.015 tie: C5H7NO7 [M-H]- and C5H6O4 [M+NO3]- (one ion,
    C5H6NO7-) at the same raw score, plus an unrelated rival a full score lower."""
    return pd.DataFrame([
        _row(sample_peak_id="P", compound_formula="C5H7NO7", compound_score=0.828,
             ion_formula="C5H6NO7-", ion_score=0.828),
        _row(sample_peak_id="P", compound_formula="C5H6O4", compound_score=0.828,
             ion_formula="C5H6NO7-", ion_score=0.828),
        _row(sample_peak_id="P", compound_formula="C4H6N2O6", compound_score=0.60,
             ion_formula="C4H5N2O6-", ion_score=0.60, ppm_error=1.5),
    ])


def test_tof_cluster_first_beats_a_reflist_organonitrate_tie():
    """The organonitrate on the reference list: its +0.04 bonus used to beat the cluster
    reading's lower nitrogen prior by 0.01, so the ion was reported as the organonitrate."""
    cfg = _cfg("tof", reflist_formulas=frozenset({"C5H7NO7"}))
    w = PC.arbitrate(_tie_scored(), cfg, CHAMBER)["winners"].set_index("peak_id").loc["P"]
    assert (w["neutral"], w["adduct"]) == ("C5H6O4", "[M+NO3]-")
    assert any(a["formula"] == "C5H7NO7" for a in w["alternatives"])


def test_tof_twin_first_when_the_deprotonated_reading_outscores():
    """The [M-H]- reading ranked first (its compound score higher): on a TOF it yields
    to its scored cluster twin, and the demoted twin is no rival -- the margin is to
    the next other reading."""
    scored = _tie_scored()
    scored.loc[0, "compound_score"] = scored.loc[0, "ion_score"] = 0.99
    scored.loc[1, "ion_score"] = 0.99
    scored.loc[1, "compound_score"] = 0.90
    plain = PC.arbitrate(scored, _cfg("orbitrap"), CHAMBER)["winners"].set_index("peak_id").loc["P"]
    assert plain["neutral"] == "C5H7NO7"
    w = PC.arbitrate(scored, _cfg("tof"), CHAMBER)["winners"].set_index("peak_id").loc["P"]
    assert (w["neutral"], w["adduct"]) == ("C5H6O4", "[M+NO3]-")
    assert not w["tied"] and w["eff_margin"] > 0.2
    # the flip says why on the merged row, as the commit-time relabel does
    assert "Ion identical to C5H7NO7 [M-H]-" in w["_twin_note"]
    assert "same-ion decomposition" in PC._commentary(w, 1, "grid")
    assert "_twin_note" not in plain or not isinstance(plain["_twin_note"], str)


def _twin_pair(pid, y, x, ion):
    """One peak's [M-H]- reading y ranked first beside its scored [M+NO3]- twin x."""
    return pd.DataFrame([
        _row(sample_peak_id=pid, compound_formula=y, compound_score=0.95, ion_formula=ion, ion_score=0.95),
        _row(sample_peak_id=pid, compound_formula=x, compound_score=0.80, ion_formula=ion, ion_score=0.95),
    ])


def test_twin_first_keeps_an_implausible_cluster_neutral_on_deprotonation():
    """The acid exception covers an X that cannot hold an anion: C14H15NO3 [M-H]- is
    never re-read as the pure hydrocarbon C14H14 [M+NO3]-, nor C10H21N3O3 [M-H]- as
    the N-only C10H20N2 [M+NO3]- -- cleanup.demote_implausible_ionization would rule
    either cluster impossible. Both X pass the run's filter, DBE and oxygen checks."""
    for y, x, ion in (("C14H15NO3", "C14H14", "C14H14NO3-"),
                      ("C10H21N3O3", "C10H20N2", "C10H20N3O3-")):
        assert X.filter_by_profile(x, CHAMBER)[0]
        w = PC.arbitrate(_twin_pair("I", y, x, ion), _cfg("tof"), CHAMBER)["winners"].iloc[0]
        assert (w["neutral"], w["adduct"]) == (y, "[M-H]-"), y


def test_twin_first_needs_the_twin_on_a_run_channel():
    """The same channel guard as the commit-time relabel: a scored [M+NO3]- twin on a
    bromide run (an opted-in side channel, not one of the run's own) takes nothing."""
    br = _cfg("tof", run_adducts=("[M+Br]-", "[M-H]-"))
    w = PC.arbitrate(_twin_pair("B", "C10H17NO11", "C10H16O8", "C10H16NO11-"), br, CHAMBER)["winners"].iloc[0]
    assert (w["neutral"], w["adduct"]) == ("C10H17NO11", "[M-H]-")
    w = PC.arbitrate(_twin_pair("B", "C10H17NO11", "C10H16O8", "C10H16NO11-"), _cfg("tof"), CHAMBER)["winners"].iloc[0]
    assert (w["neutral"], w["adduct"]) == ("C10H16O8", "[M+NO3]-")


def test_orbitrap_and_unknown_class_keep_the_score_order():
    """The broadened twin rule and the ion-keyed prior are TOF-only: an Orbitrap
    nitrate run without the skeleton switch, and an unknown class, decide as before."""
    for klass in ("orbitrap", None):
        cfg = _cfg(klass, reflist_formulas=frozenset({"C5H7NO7"}))
        w = PC.arbitrate(_tie_scored(), cfg, AMB_TOF)["winners"].set_index("peak_id").loc["P"]
        assert (w["neutral"], w["adduct"]) == ("C5H7NO7", "[M-H]-"), klass
    # no profile: no twin rule on any class
    w = PC.arbitrate(_tie_scored(), _cfg("tof"), None)["winners"].set_index("peak_id").loc["P"]
    assert w["adduct"] == "[M+NO3]-"          # here the N prior alone already decides


def test_orbitrap_skeleton_rule_is_unchanged():
    """With the skeleton switch on (an Orbitrap nitrate run) the old rule holds: a
    raw-admissible [M-H]- twin keeps its order whatever the class stamp says."""
    assert not X.skeleton_only("C6H11NO6", ORBI)
    scored = pd.DataFrame([
        _row(sample_peak_id="Q", compound_formula="C6H11NO6", compound_score=0.99,
             ion_formula="C6H10NO6-", ion_score=0.99),
        _row(sample_peak_id="Q", compound_formula="C6H10O3", compound_score=0.90,
             ion_formula="C6H10NO6-", ion_score=0.99),
    ])
    for klass in ("orbitrap", "tof"):
        w = PC.arbitrate(scored, _cfg(klass), ORBI)["winners"].set_index("peak_id").loc["Q"]
        assert w["neutral"] == "C6H11NO6", klass


def test_acid_exception_keeps_the_deprotonated_reading():
    """C7H5NO5 [M-H]- beside its twin C7H4O2 [M+NO3]-: X fails the ambient filter, so
    the [M-H]- reading stays on a TOF."""
    assert not X.filter_by_profile("C7H4O2", AMB_TOF)[0]
    scored = pd.DataFrame([
        _row(sample_peak_id="A", compound_formula="C7H5NO5", compound_score=0.95,
             ion_formula="C7H4NO5-", ion_score=0.95),
        _row(sample_peak_id="A", compound_formula="C7H4O2", compound_score=0.80,
             ion_formula="C7H4NO5-", ion_score=0.95),
    ])
    w = PC.arbitrate(scored, _cfg("tof"), AMB_TOF)["winners"].set_index("peak_id").loc["A"]
    assert (w["neutral"], w["adduct"]) == ("C7H5NO5", "[M-H]-")


def test_reflist_prior_is_keyed_on_the_ion_on_a_tof():
    """The bonus never separates two same-ion decompositions on a TOF: both readings
    of the listed ion carry it, so their eff gap is the nitrogen prior alone; a
    different ion on the same peak gets nothing. On an Orbitrap only the listed label
    carries it, as before."""
    scored = _tie_scored()
    tof = PC.arbitrate(scored, _cfg("tof", reflist_formulas=frozenset({"C5H7NO7"})), None)
    alts = {a["formula"]: a["eff_score"] for a in tof["winners"].iloc[0]["alternatives"]}
    top = float(tof["winners"].iloc[0]["eff_score"])
    plain = PC.arbitrate(scored, _cfg("tof"), None)
    palts = {a["formula"]: a["eff_score"] for a in plain["winners"].iloc[0]["alternatives"]}
    ptop = float(plain["winners"].iloc[0]["eff_score"])
    assert abs((top - alts["C5H7NO7"]) - (ptop - palts["C5H7NO7"])) < 1e-9
    assert abs(top - ptop - 0.04) < 1e-9
    assert abs(alts["C4H6N2O6"] - palts["C4H6N2O6"]) < 1e-9
    orbi = PC.arbitrate(scored, _cfg("orbitrap", reflist_formulas=frozenset({"C5H7NO7"})), None)
    w = orbi["winners"].iloc[0]
    assert w["neutral"] == "C5H7NO7"          # the label bonus decides, as before


def _w(neutral, adduct="[M-H]-"):
    return pd.Series({"neutral": neutral, "adduct": adduct, "ion_formula": "x", "raw_score": 0.9})


def test_prefer_adduct_reading_reads_a_tof_organonitrate_as_its_cluster():
    cfg = _cfg("tof", run_adducts=("[M+NO3]-", "[M-H]-"))
    r = PC._prefer_adduct_reading(_w("C10H17NO11"), cfg, CHAMBER)
    assert (r["neutral"], r["adduct"]) == ("C10H16O8", "[M+NO3]-")
    assert "same-ion decomposition" in r["_relabel_note"]
    # the ion is unchanged
    assert abs(C.ion_mz("C10H16O8", "[M+NO3]-") - C.ion_mz("C10H17NO11", "[M-H]-")) < 1e-9


def test_prefer_adduct_reading_labelled_nitrate():
    cfg = _cfg("tof", run_adducts=("[M+^NO3]-", "[M-H]-"))
    r = PC._prefer_adduct_reading(_w("C10H17^NO11"), cfg, CHAMBER)
    assert (r["neutral"], r["adduct"]) == ("C10H16O8", "[M+^NO3]-")
    # a 14N organonitrate is no 15N cluster
    assert PC._prefer_adduct_reading(_w("C10H17NO11"), cfg, CHAMBER)["adduct"] == "[M-H]-"


def test_prefer_adduct_reading_nitrate_branch_guards():
    tof = _cfg("tof", run_adducts=("[M+NO3]-", "[M-H]-"))
    # no profile, an Orbitrap or unknown class, no nitrate run channel: no relabel
    assert PC._prefer_adduct_reading(_w("C10H17NO11"), tof, None)["adduct"] == "[M-H]-"
    for klass in ("orbitrap", None):
        cfg = _cfg(klass, run_adducts=("[M+NO3]-", "[M-H]-"))
        assert PC._prefer_adduct_reading(_w("C10H17NO11"), cfg, CHAMBER)["adduct"] == "[M-H]-"
    br = _cfg("tof", run_adducts=("[M+Br]-", "[M-H]-"), carried_channels=("[M+NO3]-",))
    assert PC._prefer_adduct_reading(_w("C10H17NO11"), br, CHAMBER)["adduct"] == "[M-H]-"
    # the acid exception: X fails the run's filter, or holds no anion (a hydrocarbon,
    # an N-only formula) though the filter, DBE and oxygen checks admit it
    assert PC._prefer_adduct_reading(_w("C7H5NO5"), tof, AMB_TOF)["adduct"] == "[M-H]-"
    for y in ("C14H15NO3", "C10H21N3O3"):
        r = PC._prefer_adduct_reading(_w(y), tof, CHAMBER)
        assert (r["neutral"], r["adduct"]) == (y, "[M-H]-"), y
    # N-free or too small: nothing to subtract
    assert PC._prefer_adduct_reading(_w("C10H16O8"), tof, CHAMBER)["adduct"] == "[M-H]-"
    assert PC._prefer_adduct_reading(_w("HNO3"), tof, CHAMBER)["neutral"] == "HNO3"
    # a cluster reading is never moved further ([M+NO3]- -> [M+HNO3+NO3]- is not this rule)
    assert PC._prefer_adduct_reading(_w("C10H16O8", "[M+NO3]-"), tof, CHAMBER)["adduct"] == "[M+NO3]-"


def test_commit_winners_relabels_on_a_tof_with_the_profile():
    """End to end: a pass's [M-H]- organonitrate winner is committed as its nitrate
    cluster on a TOF when the director hands its profile; without it, as arbitrated."""
    def _commit(profile):
        peaks = pd.DataFrame({"peak_id": ["A"], "mz": [C.ion_mz("C10H17NO11", "[M-H]-")],
                              "height": [1e5]})
        led = L.new_ledger(peaks)
        arb = {"winners": pd.DataFrame([dict(
            peak_id="A", neutral="C10H17NO11", ion_formula="C10H16NO11-", adduct="[M-H]-",
            ion_score=0.95, ion_score_massfree=0.95, compound_score=0.95, raw_score=0.95,
            eff_score=0.92, eff_margin=0.2, ppm_error=0.3, n_iso=1, tied=False, alternatives=[])]),
            "iso_children": pd.DataFrame()}
        cfg = _cfg("tof", run_adducts=("[M+NO3]-", "[M-H]-"))
        PC.commit_winners(led, arb, pass_no=2, method="gka-series", context="clean-chamber", cfg=cfg,
                          lock=False, min_raw_score=0.7, line_gate=None, profile=profile)
        return led.loc[led["peak_id"] == "A", ["neutral_formula", "adduct", "commentary"]].iloc[0]
    r = _commit(CHAMBER)
    assert (r["neutral_formula"], r["adduct"]) == ("C10H16O8", "[M+NO3]-")
    assert "nitrate-cluster reading preferred" in r["commentary"]
    r0 = _commit(None)
    assert (r0["neutral_formula"], r0["adduct"]) == ("C10H17NO11", "[M-H]-")


def test_run_adducts_is_a_runtime_field():
    assert "run_adducts" in PassConfig.RUNTIME_FIELDS
    assert PassConfig().run_adducts == ()
