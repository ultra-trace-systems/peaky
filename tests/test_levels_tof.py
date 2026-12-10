"""The TOF test set of the evidence scale (levels.context / lines / competitors / source / decide): a TOF-class
source with a fitted mass axis (mass_axis['tof_axis'], batch.tofaxis) is levelled -- the window follows the axis
at the pair's m/z, only heavy-dominated nominal lines test, only 37Cl / 81Br lines confirm an element, silicon
opens only on a siloxane chain, the HNO3 twin joins the split, a pair outside the axis's span reads at most 5a --
and one without an axis stays NA. Synthetic, offline."""
import numpy as np
import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment import ledger as L
from peaky.assignment.levels import context as CX
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import source as SRC
from peaky.batch.tofaxis import TofAxis
from peaky.chem import chemistry as C
from peaky.chem.resolution import Resolution

TOF = Resolution(coef=200 / 9000 / 200 ** 1.0, exponent=1.0, offset=0.0).as_dict()  # R(200) = 9 000
ORBI = Resolution(coef=0.002 / 200 ** 1.5, exponent=1.5, offset=0.0).as_dict()
AXIS = TofAxis(a=0.4, s=0.08, m0=220.0, sigma=2.0, first=80.0, last=300.0, n=20, model="hinge")


def _file(rows, ppm=0.0):
    led = L.new_ledger(pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(rows))],
                                     "mz": [C.ion_mz(n, a) * (1 + ppm * 1e-6) for n, a in rows],
                                     "height": [1e5] * len(rows)}))
    for i, (n, a) in enumerate(rows):
        L.commit_assignment(led, f"p{i}", neutral_formula=n, adduct=a, ion_formula=f"{n}{a[-1]}", ion_score=0.9,
                            compound_score=0.9, ppm_error=ppm, pass_no=1, method="cheminfo+grid",
                            confidence="Good", commentary="x")
    return led


def _summary(resolution, axis=AXIS):
    s = dict(reagent="NO3", context="ambient-air", reflists_active=[], resolution=resolution,
             per_file=[dict(sample_id="f1", height_gate_cps=1e3, degeneracy_cal={"mu": 0.0, "sigma": 0.3})])
    if axis is not None:
        s["mass_axis"] = {"tof_axis": {"fitted": True, **axis.as_dict()}}
    return s


# --------------------------------------------------------------------------- lines
def test_a_tof_line_tests_only_where_heavy_isotopes_dominate_and_confirms_only_on_37cl_81br():
    fw = 200.0 / 9000.0                                         # FWHM at m/z 200, R 9 000
    def lines(f, a="[M-H]-"):
        return LN.tof_lines(LN.cand_lines(dict(C.parse_formula(f), **({"N": 1, "O": 3} if a == "[M+NO3]-" else {})),
                                          fw, 0.0, 0.98))
    cho = lines("C10H16O6")
    assert not any(L["testable"] for L in cho)                  # M+1 (13C) and an 18O / 13C M+2: nothing to test
    br = [L for L in lines("C6H10BrO4") if L["nominal"] == 2]
    assert br and br[0]["testable"] and br[0]["fact"]           # the 81Br line: testable and a positive fact
    s = [L for L in lines("C4H6O4S") if L["nominal"] == 2]
    assert s and s[0]["testable"] and not s[0]["fact"]          # 34S: may exclude, never confirm (an M0 inflates it)
    assert all(not L["testable"] for L in lines("C6H10BrO4") if abs(L["nominal"]) == 1)


def test_orbitrap_lines_keep_their_testability_and_fact_default():
    fw = 200.0 / 100000.0
    raw = LN.cand_lines({"C": 10, "H": 16, "O": 6}, fw, 0.0, 0.98)
    assert any(L["testable"] for L in raw) and all("fact" not in L for L in raw)
    rec = [dict(L=L, n_test_x=3, n_ok_x=3) for L in raw if L["testable"]]
    assert "C" in LN.matched_elements(rec, 3)[0]                 # an Orbitrap 13C line still confirms carbon
    tof = [dict(L=L, n_test_x=3, n_ok_x=3) for L in LN.tof_lines(raw)]
    assert LN.matched_elements(tof, 3)[0] == set()               # the same records on a TOF confirm nothing


# --------------------------------------------------------------------------- context
def test_the_tof_axis_is_read_only_off_a_tof_source():
    assert CX.tof_axis_of(_summary(TOF)).as_dict() == AXIS.as_dict()
    assert CX.tof_axis_of(_summary(ORBI)) is None                # an Orbitrap ignores a stray record
    assert CX.tof_axis_of(_summary(TOF, axis=None)) is None
    unfitted = _summary(TOF, axis=None); unfitted["mass_axis"] = {"tof_axis": {"fitted": False}}
    assert CX.tof_axis_of(unfitted) is None


def test_the_window_and_position_tolerance_follow_the_axis_on_a_tof():
    led = _file([("C10H16O6", "[M+NO3]-")])
    ctx = CX.build_run_context(_summary(TOF), {"f1": led}, CX.run_windows(_summary(TOF), {"f1": led}), nmin=1)
    assert ctx.tof_axis is not None
    mu, sg = ctx.window_at(290.0)
    assert mu == pytest.approx(0.4 + 0.08 * 70) and sg == pytest.approx(2.0)
    assert ctx.window_at(320.0)[1] > 2.0                          # sigma grows outside the fitted span
    assert ctx.tol_da(290.0, 1e4) == pytest.approx(CX.TOF_POS_FWHM * ctx.fwhm(290.0))
    assert "[M+HNO3+NO3]-" in ctx.decomp_adducts                  # the HNO3 twin joins the split


def test_an_orbitrap_context_is_unchanged():
    led = _file([("C10H16O6", "[M+NO3]-")])
    ctx = CX.build_run_context(_summary(ORBI), {"f1": led}, CX.run_windows(_summary(ORBI), {"f1": led}), nmin=1)
    assert ctx.tof_axis is None and ctx.window_at(290.0) == ctx.run_window
    assert "[M+HNO3+NO3]-" not in ctx.decomp_adducts
    with pytest.raises(ValueError):
        CX.build_run_context(_summary(TOF, axis=None), {"f1": led}, CX.run_windows(_summary(TOF), {"f1": led}))


def test_silicon_opens_on_a_tof_only_on_a_siloxane_chain():
    assert CX.step_chain(["C2H6OSi", "C4H12O2Si2", "C6H18O3Si3", "C10H16O4"], CX.SILOXANE_STEP, "Si") == 3
    assert CX.cf2_chain(["C2HF3O2", "C3HF5O2", "C4HF7O2"]) == 3   # the CF2 chain reads as before
    led = _file([("C10H16O6", "[M+NO3]-")])
    assert "siloxane" in CX.evidenced_families(_summary(ORBI), led, ("siloxane",))   # declared: kept on an Orbitrap
    assert "siloxane" not in CX.evidenced_families(_summary(TOF), led, ("siloxane",))
    chain = _file([("C2H6OSi", "[M+NO3]-"), ("C4H12O2Si2", "[M+NO3]-"), ("C6H18O3Si3", "[M+NO3]-")])
    chain["method"] = np.where(chain["role"] == "M0", "contaminant:siloxane", "")
    chain["tier"] = np.where(chain["role"] == "M0", "Assigned", "")
    assert "siloxane" in CX.evidenced_families(_summary(TOF), chain, ("siloxane",))


# --------------------------------------------------------------------------- levelling
def test_a_tof_source_without_an_axis_stays_na():
    src = EV.source_from_frames({"f1": _file([("C10H16O4", "[M-H]-")])},
                                run_inputs=SRC.RunInputs(summary=_summary(TOF, axis=None)), mode="adapted")
    r = EV.level_source(src).iloc[0]
    assert r.evidence_level == "NA" and r.evidence.startswith("NA · not assessed on this instrument class")


def test_a_tof_source_with_an_axis_is_levelled_and_its_above_span_pair_takes_no_span_ceiling():
    rows = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C20H32O10", "[M-H]-")]   # the last at m/z ~431
    src = EV.source_from_frames({"f1": _file(rows)}, run_inputs=SRC.RunInputs(summary=_summary(TOF)), mode="adapted")
    out = EV.level_source(src).set_index("neutral_formula")
    assert "NA" not in set(out["evidence_level"])
    hi = out.loc["C20H32O10"]                     # above the last anchor: flagged, no 5a span ceiling (2026-11-16)
    assert bool(hi.tof_above_span) and not bool(hi.tof_extrapolated)
    assert "5a ceiling" not in hi.tags and DC.TOF_EXTRAPOLATED_REASON not in hi.evidence
    lo = out.loc["C9H14O4"]
    assert lo.evidence_level == "4c" and "calibrated span" not in lo.tags
    # silicon is no competitor on a TOF, counted or listed: neither space opens it without a siloxane chain
    assert "Si" not in str(lo.competitors_left)


def test_the_tof_space_caps_silicon_at_zero_and_an_orbitrap_keeps_the_context():
    assert CX.run_space_args(_summary(TOF))[1].max_Si == 0
    assert CX.run_space_args(_summary(ORBI))[1] == "ambient-air"


def test_the_extrapolated_ceiling_is_a_ceiling_not_a_rejection():
    assert DC.TOF_EXTRAPOLATED_REASON in DC.CEILING_REASONS
    assert "5a ceiling" in DC.TOF_EXTRAPOLATED_WHY and "not refuted" in DC.TOF_EXTRAPOLATED_WHY
    # the ceiling now means the untrusted self-calibrated stretch only: its text says so, not 'outside the span'
    assert "self-calibrated" in DC.TOF_EXTRAPOLATED_WHY and "outside" not in DC.TOF_EXTRAPOLATED_WHY
