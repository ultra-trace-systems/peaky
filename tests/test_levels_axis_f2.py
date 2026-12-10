"""The mass axis's bound (levels.axis: `axis_at`, tables/axis_bound.csv), the F2 note on TOF rows beyond the
calibrated span (evidence_levels.csv's axis columns, the merged ledger's axis_ambiguity / axis_alternatives /
alternatives), and the record / label guards (levels.records, the labelled acid cluster, the label
pin's G2 guard in levels.split), and the TOF 5a ceiling's scope (an untrusted self-calibrated stretch only, never
past the span on either side). Synthetic, offline."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment import ledger as L
from peaky.assignment.levels import axis as AX
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import records as REC
from peaky.assignment.levels import source as SRC
from peaky.assignment.levels import space as SP
from peaky.assignment.levels import split as SPL
from peaky.batch import tofaxis as TA
from peaky.chem import chemistry as C
from peaky.chem.resolution import Resolution

TOF = Resolution(coef=200 / 9000 / 200 ** 1.0, exponent=1.0, offset=0.0).as_dict()  # R(200) = 9 000
ORBI = Resolution(coef=0.002 / 200 ** 1.5, exponent=1.5, offset=0.0).as_dict()
AXIS = TA.TofAxis(a=0.0, s=0.0, m0=0.0, sigma=2.0, first=80.0, last=300.0, n=20)
#: a self-calibrated residual axis whose self-calibrants' leave-one-out sigma (2.9) is above the 2.5 ppm scope bar:
#: the stretch 250-400 (inside the fitted span, outside the reference span) reads extrapolated with d = 0
SELF = TA.TofAxis(a=0.0, sigma=2.0, first=80.0, last=400.0, n=30, scope=TA.SELF_SCOPE, ref_first=80.0,
                  ref_last=250.0, self_sigma=2.9)


def _summary(axis=AXIS, resolution=TOF, extrap=True):
    s = dict(reagent="NO3", context="ambient-air", reflists_active=[], resolution=resolution,
             per_file=[dict(sample_id="f1", height_gate_cps=1e3, degeneracy_cal={"mu": 0.0, "sigma": 0.3})])
    if axis is not None:
        s["mass_axis"] = {"tof_axis": {"fitted": True, **axis.as_dict()}}
        if extrap:
            TA.attach_extrap(s["mass_axis"])
    elif resolution is TOF:
        s["mass_axis"] = {"tof_axis": {"fitted": False, "reason": "fewer than 3 usable reference ions"}}
    return s


def _file(rows, ppm=0.0, alternatives=None):
    led = L.new_ledger(pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(rows))],
                                     "mz": [C.ion_mz(n, a) * (1 + ppm * 1e-6) for n, a in rows],
                                     "height": [1e5] * len(rows)}))
    for i, (n, a) in enumerate(rows):
        L.commit_assignment(led, f"p{i}", neutral_formula=n, adduct=a, ion_formula=f"{n}{a[-1]}", ion_score=0.9,
                            compound_score=0.9, ppm_error=ppm, pass_no=1, method="cheminfo+grid",
                            confidence="Good", commentary="x")
    for pid, alts in (alternatives or {}).items():
        led.loc[led["peak_id"] == pid, "alternatives"] = json.dumps(alts)
    return led


# --------------------------------------------------------------------------- E(d) on the axis record
def test_the_extrap_record_is_the_measured_max_curve_and_is_attached_only_to_a_fitted_axis():
    rec = TA.extrap_record()
    assert rec["statistic"] == "max_abs" and rec["lower_bound"] is True and rec["d_max_measured"] == 250.0
    assert [e for _lo, _hi, e in rec["curve"]] == [8.01, 9.10, 13.42, 15.19, 15.82, 16.04]
    info = {"tof_axis": {"fitted": True, **AXIS.as_dict()}}
    assert TA.attach_extrap(info)["tof_axis"]["extrap"] == rec
    unfitted = {"tof_axis": {"fitted": False}}
    assert "extrap" not in TA.attach_extrap(unfitted)["tof_axis"]
    assert TA.attach_extrap({"verdict": "axis_ok"}) == {"verdict": "axis_ok"}       # an Orbitrap record: untouched
    # the axis's own record keeps its keys (a reference axis record has no new key)
    assert "extrap" not in AXIS.as_dict() and TA.TofAxis.from_dict(info["tof_axis"]).as_dict() == AXIS.as_dict()


@pytest.mark.parametrize("d,e,held", [(0.5, 8.01, False), (25.0, 8.01, False), (25.5, 9.10, False),
                                      (74.9, 13.42, False), (100.0, 15.19, False), (149.0, 15.82, False),
                                      (250.0, 16.04, False), (251.0, 16.04, True), (900.0, 16.04, True)])
def test_e_of_d_is_the_bin_value_and_is_held_beyond_the_measured_distance(d, e, held):
    assert TA.extrap_at(d) == (pytest.approx(e), held)


def test_no_extrapolation_term_inside_the_span():
    assert math.isnan(TA.extrap_at(0.0)[0]) and math.isnan(TA.extrap_at(-3.0)[0])


# --------------------------------------------------------------------------- axis_at
def test_in_span_the_bound_is_the_levels_window():
    a = AX.axis_at(_summary(), 200.0)
    assert a["axis_state"] == "in_span" and a["axis_side"] == "in" and a["axis_trusted"]
    assert a["d_beyond_da"] == 0.0 and a["extrap_ppm"] is None
    assert a["bound_ppm"] == pytest.approx(6.0) and a["bound_source"] == AX.SRC_WINDOW
    # a position past the last ion but inside its EDGE_K slack is inside the calibrated window (the levels' test)
    edge = AX.axis_at(_summary(), 300.0003)
    assert edge["axis_state"] == "in_span" and edge["d_beyond_da"] == 0.0


def test_beyond_the_span_the_bound_adds_the_measured_term_in_quadrature():
    a = AX.axis_at(_summary(), 320.0)
    assert a["axis_state"] == "beyond" and a["axis_side"] == "above" and not a["axis_trusted"]
    assert a["d_beyond_da"] == pytest.approx(20.0) and a["extrap_ppm"] == pytest.approx(8.01)
    assert a["bound_ppm"] == pytest.approx(math.hypot(6.0, 8.01), abs=1e-3)
    assert a["sigma_in_ppm"] == pytest.approx(2.0)                      # sigma clipped into the span
    assert a["bound_source"].startswith("extrap max_abs, ") and AX.SRC_DEFAULT not in a["bound_source"]
    below = AX.axis_at(_summary(), 50.0)
    assert below["axis_side"] == "below" and below["d_beyond_da"] == pytest.approx(30.0)
    assert below["bound_ppm"] == pytest.approx(math.hypot(6.0, 9.10), abs=1e-3)


def test_beyond_250_da_the_bound_is_held_and_says_so():
    a = AX.axis_at(_summary(), 300.0 + 400.0)
    assert a["extrap_ppm"] == pytest.approx(16.04) and a["bound_ppm"] == pytest.approx(math.hypot(6.0, 16.04), abs=1e-3)
    assert a["bound_source"].startswith(AX.SRC_HELD)


def test_without_the_record_the_module_default_is_used_and_named():
    a = AX.axis_at(_summary(extrap=False), 320.0)
    assert a["extrap_ppm"] == pytest.approx(8.01) and AX.SRC_DEFAULT in a["bound_source"]
    assert AX.axis_at(AXIS, 320.0)["bound_ppm"] == pytest.approx(a["bound_ppm"])        # a bare axis: the same


def test_the_self_only_stretch_is_untrusted_with_d_zero_and_the_levels_window():
    assert bool(SELF.extrapolated(300.0)) and 80.0 <= 300.0 <= 400.0
    a = AX.axis_at(_summary(SELF), 300.0)
    assert a["axis_state"] == "beyond" and a["axis_side"] == "self_only" and not a["axis_trusted"]
    assert a["d_beyond_da"] == 0.0 and a["extrap_ppm"] is None
    assert a["bound_ppm"] == pytest.approx(3 * 2.9) and a["bound_source"] == AX.SRC_SELF


def test_a_tof_batch_without_an_axis_knows_nothing():
    for obj in (None, _summary(axis=None)):
        a = AX.axis_at(obj, 300.0)
        assert a["axis_state"] == "no_axis" and a["bound_ppm"] is None and a["bound_source"] == AX.NO_AXIS_TEXT
        assert not a["axis_trusted"]


def test_the_orbitrap_states_are_read_only_lock_domain_states():
    s = dict(resolution=ORBI, per_file=[dict(sample_id="f1", degeneracy_cal={"mu": 0.1, "sigma": 0.15})],
             mass_axis={"applied": False, "verdict": "axis_ok", "scope_mz": [100.0, 300.0],
                        "locks": {"holes": [[200.0, 210.0]]},
                        "edge_carry": {"reach_da": 30.0, "above": {"mz": 300.0, "ppm": -0.7}}})
    v = AX.axis_view(s)
    got = {m: v.at(m) for m in (150.0, 205.0, 320.0, 340.0, 90.0)}
    assert got[150.0]["axis_state"] == "in_span" and got[150.0]["bound_ppm"] == pytest.approx(0.45)
    assert got[205.0]["axis_state"] == "beyond" and got[205.0]["bound_source"] == AX.SRC_HOLE
    assert got[320.0]["axis_state"] == "carried" and got[320.0]["applied_ppm"] == pytest.approx(-0.7)
    assert got[340.0]["axis_state"] == "beyond" and got[340.0]["d_beyond_da"] == pytest.approx(40.0)
    assert got[90.0]["axis_state"] == "beyond"                       # no carry recorded below
    assert all(r["extrap_ppm"] is None and r["bound_source"] in (AX.SRC_RUN_WINDOW, AX.SRC_HOLE) for r in got.values())
    nowin = dict(s, per_file=[dict(sample_id="f1", degeneracy_cal=None)])
    r = AX.axis_at(nowin, 150.0)
    assert r["axis_state"] == "no_window" and r["bound_ppm"] is None


def test_the_table_has_one_row_per_da_and_a_header(tmp_path):
    t, head = AX.bound_table(_summary(), None, ts=pd.DataFrame({"mz": [99.6, 351.2]}))
    assert list(t.columns) == list(AX.COLUMNS) and len(t) == 352 - 99 + 1
    assert t["mz"].iloc[0] == 99.0 and t["mz"].iloc[-1] == 352.0
    assert set(t["axis_state"]) == {"in_span", "beyond"}
    assert head["table"] == "tables/axis_bound.csv" and head["margin_da"] is None and head["span"] == [80.0, 300.0]
    assert head["extrap"]["statistic"] == "max_abs" and head["n_rows"] == len(t)
    json.dumps(head)                                                  # the summary header is JSON-safe


# --------------------------------------------------------------------------- the F2 note: levels
ROWS = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C20H32O10", "[M-H]-")]       # the last at m/z ~431


def _levels(summary, rows=ROWS, alternatives=None):
    src = EV.source_from_frames({"f1": _file(rows, alternatives=alternatives)},
                                run_inputs=SRC.RunInputs(summary=summary), mode="adapted")
    return EV.level_source(src)


def test_the_level_columns_name_the_readings_inside_the_bound_only_beyond_the_span(monkeypatch):
    lv = _levels(_summary()).set_index("neutral_formula")
    assert list(lv.columns[-3:]) == list(AX.LEVEL_COLUMNS)              # trailing
    hi = lv.loc["C20H32O10"]
    assert bool(hi.tof_above_span) and not bool(hi.tof_extrapolated)
    d = C.ion_mz("C20H32O10", "[M-H]-") - 300.0
    assert hi.axis_d_beyond_da == pytest.approx(d, abs=0.01)
    assert hi.axis_bound_ppm == pytest.approx(math.hypot(6.0, 15.82), abs=0.01)
    rd = json.loads(hi.axis_readings)
    assert rd and all(abs(x["ppm"]) <= hi.axis_bound_ppm for x in rd)
    assert [abs(x["ppm"]) for x in rd] == sorted(abs(x["ppm"]) for x in rd)
    own = SP.ion_counts_of("C20H32O10", "[M-H]-")
    assert all(SP.ion_counts_of(x["neutral"], x["adduct"]) != own for x in rd)
    assert {x["levels"] for x in rd} <= set(AX.LEVELS_STATUS) and all(set(x) == {"neutral", "adduct", "ppm", "levels",
                                                                                  "scored"} for x in rd)
    for n in ("C10H16O4", "C9H14O4"):                                   # inside the span: nothing
        assert np.isnan(lv.loc[n, "axis_d_beyond_da"]) and lv.loc[n, "axis_readings"] == ""
    # every other cell is the level frame without the note
    monkeypatch.setattr(AX, "level_columns", lambda src, S, frame: frame)
    base = _levels(_summary()).set_index("neutral_formula")
    after = lv[list(base.columns)]
    pd.testing.assert_frame_equal(after, base)


def test_a_reading_a_file_scored_carries_its_score():
    first = json.loads(_levels(_summary()).set_index("neutral_formula").loc["C20H32O10", "axis_readings"])
    x = first[0]
    alts = {"p2": [{"formula": x["neutral"], "adduct": x["adduct"], "ion_score": 0.61, "ppm": x["ppm"]}]}
    rd = json.loads(_levels(_summary(), alternatives=alts).set_index("neutral_formula").loc["C20H32O10",
                                                                                           "axis_readings"])
    got = {(r["neutral"], r["adduct"]): r["scored"] for r in rd}
    assert got[(x["neutral"], x["adduct"])] == pytest.approx(0.61)


def test_the_self_only_d_zero_case_gets_no_note():
    """A pair the levels call extrapolated INSIDE the fitted span (the self-calibrated stretch, d = 0) keeps its
    5a ceiling and gets no F2 note: the note is for positions past the span."""
    rows = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C14H22O8", "[M-H]-")]       # the last at m/z ~317
    lv = _levels(_summary(SELF), rows).set_index("neutral_formula")
    r = lv.loc["C14H22O8"]
    assert bool(r.tof_extrapolated) and 250.0 < float(r.mz) < 400.0
    assert np.isnan(r.axis_d_beyond_da) and r.axis_readings == ""


#: AXIS with its first anchor moved below m/z 59: the same window, the low acid inside the span
AXIS_LOW = TA.TofAxis(a=0.0, s=0.0, m0=0.0, sigma=2.0, first=50.0, last=300.0, n=20)
ROWS_LOW = [("C2H4O2", "[M-H]-"), ("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C20H32O10", "[M-H]-")]


def test_below_the_first_anchor_no_5a_ceiling_and_the_level_is_the_in_span_level():
    """Checked on reference identifications (it broke more than it fixed): the 5a ceiling holds above the span and on an untrusted
    self-calibrated stretch only. Below the first anchor the pair is flagged ``tof_below_span``, keeps its own
    tof_off_window test, and levels as it would inside the span."""
    lv = _levels(_summary(), ROWS_LOW).set_index("neutral_formula")
    low = lv.loc["C2H4O2"]
    assert float(low.mz) < AXIS.first and bool(AXIS.extrapolated(float(low.mz)))
    assert not bool(low.tof_extrapolated) and bool(low.tof_below_span)
    assert DC.TOF_EXTRAPOLATED_REASON not in str(low.evidence)
    inside = _levels(_summary(AXIS_LOW), ROWS_LOW).set_index("neutral_formula").loc["C2H4O2"]
    assert not bool(inside.tof_extrapolated) and not bool(inside.tof_below_span)
    assert low.evidence_level == inside.evidence_level
    hi = lv.loc["C20H32O10"]                                      # above the span: flagged, no ceiling either
    assert bool(hi.tof_above_span) and not bool(hi.tof_below_span) and not bool(hi.tof_extrapolated)
    assert "tof_off_window" in lv.columns


#: AXIS with its last anchor moved above m/z 431: the same window, the high pair inside the span
AXIS_HIGH = TA.TofAxis(a=0.0, s=0.0, m0=0.0, sigma=2.0, first=80.0, last=450.0, n=20)


def test_above_the_last_anchor_no_5a_ceiling_and_the_level_is_the_in_span_level():
    """Checked on reference identifications (it broke more than it fixed): the 5a ceiling holds on an untrusted self-calibrated
    stretch only. Above the last anchor the pair is flagged ``tof_above_span``, keeps its own tof_off_window test,
    and levels as it would inside the span."""
    lv = _levels(_summary()).set_index("neutral_formula")
    hi = lv.loc["C20H32O10"]
    assert float(hi.mz) > AXIS.last and bool(AXIS.extrapolated(float(hi.mz)))
    assert not bool(hi.tof_extrapolated) and bool(hi.tof_above_span) and not bool(hi.tof_below_span)
    assert DC.TOF_EXTRAPOLATED_REASON not in str(hi.evidence) and "5a ceiling" not in str(hi.tags)
    inside = _levels(_summary(AXIS_HIGH)).set_index("neutral_formula").loc["C20H32O10"]
    assert not bool(inside.tof_extrapolated) and not bool(inside.tof_above_span)
    assert hi.evidence_level == inside.evidence_level
    for n in ("C10H16O4", "C9H14O4"):                                   # inside the span: neither flag
        assert not bool(lv.loc[n, "tof_above_span"]) and not bool(lv.loc[n, "tof_below_span"])


def test_above_the_last_anchor_an_off_window_reading_still_reads_5a():
    """No span ceiling above the last anchor, but the reading's own mass test stays: 40 ppm off the window -> 5a."""
    rows = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C20H32O10", "[M-H]-")]
    src = EV.source_from_frames({"f1": _file(rows, ppm=40.0)}, run_inputs=SRC.RunInputs(summary=_summary()),
                                mode="adapted")
    hi = EV.level_source(src).set_index("neutral_formula").loc["C20H32O10"]
    assert bool(hi.tof_above_span) and not bool(hi.tof_extrapolated)
    assert bool(hi.tof_off_window) and hi.evidence_level == "5a"


def test_the_axis_says_above_span_on_the_high_side_only():
    m = np.array([50.0, 80.0, 200.0, 300.0, 300.001, 431.0])
    assert AXIS.above_span(m).tolist() == [False, False, False, False, False, True]
    assert AXIS.below_span(m).tolist() == [True, False, False, False, False, False]
    assert (AXIS.extrapolated(m) == (AXIS.above_span(m) | AXIS.below_span(m))).all()
    ext, below, above = SRC.tof_span_flags(AXIS, [50.0, 200.0, 431.0, float("nan")])
    assert ext == [False, False, False, False] and below == [True, False, False, False] \
        and above == [False, False, True, False]
    ext, below, above = SRC.tof_span_flags(SELF, [100.0, 317.0, 500.0])     # 250-400: the untrusted stretch
    assert ext == [False, True, False] and above == [False, False, True] and below == [False, False, False]


def test_above_the_last_anchor_the_f2_note_stays():
    lv = _levels(_summary()).set_index("neutral_formula")
    hi = lv.loc["C20H32O10"]
    assert hi.axis_d_beyond_da == pytest.approx(float(hi.mz) - AXIS.last, abs=0.01)
    assert isinstance(hi.axis_readings, str) and hi.axis_readings.startswith("[")
    out = AX.stamp_merged(_merged(lv.reset_index()), lv.reset_index(), _summary())
    i = int(np.flatnonzero(out["neutral_formula"] == "C20H32O10")[0])
    assert " above its calibrated span " in out["axis_ambiguity"].iloc[i]


def test_below_the_first_anchor_the_f2_note_stays():
    lv = _levels(_summary(), ROWS_LOW).set_index("neutral_formula")
    low = lv.loc["C2H4O2"]
    assert low.axis_d_beyond_da == pytest.approx(AXIS.first - float(low.mz), abs=0.01)
    assert isinstance(low.axis_readings, str) and low.axis_readings.startswith("[")
    out = AX.stamp_merged(_merged(lv.reset_index()), lv.reset_index(), _summary())
    i = int(np.flatnonzero(out["neutral_formula"] == "C2H4O2")[0])
    assert " below its calibrated span " in out["axis_ambiguity"].iloc[i]


def test_the_self_only_stretch_keeps_its_ceiling():
    rows = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C14H22O8", "[M-H]-")]
    r = _levels(_summary(SELF), rows).set_index("neutral_formula").loc["C14H22O8"]
    assert bool(r.tof_extrapolated) and not bool(r.tof_below_span) and not bool(r.tof_above_span)
    assert r.evidence_level == "5a"


def test_an_orbitrap_or_axis_less_source_gets_no_level_column():
    assert not set(AX.LEVEL_COLUMNS) & set(_levels(_summary(resolution=ORBI)).columns)
    na = _levels(_summary(axis=None))
    assert set(na["evidence_level"]) == {"NA"} and not set(AX.LEVEL_COLUMNS) & set(na.columns)


# --------------------------------------------------------------------------- the F2 note: the merged ledger
def _merged(lv, alternatives=""):
    return pd.DataFrame({"mz": pd.to_numeric(lv["mz"]), "neutral_formula": lv["neutral_formula"],
                         "adduct": lv["adduct"], "tier": "Candidate", "alternatives": alternatives,
                         "evidence_level": lv["evidence_level"]})


def test_text_json_and_level_readings_are_the_same_readings_and_the_old_text_stays_a_prefix():
    s = _summary()
    lv = _levels(s)
    m = _merged(lv, alternatives="C9H14O4 [M-H]- x2 (0.81)")
    out = AX.stamp_merged(m, lv, s)
    assert list(out.columns[-2:]) == list(AX.MERGED_COLUMNS)
    i = int(np.flatnonzero(out["neutral_formula"] == "C20H32O10")[0])
    rd = json.loads(lv.set_index("neutral_formula").loc["C20H32O10", "axis_readings"])
    js = json.loads(out["axis_alternatives"].iloc[i])
    assert js["readings"] == rd and js["n_readings"] == len(rd) and js["mz_source"] == AX.MZ_SOURCE
    text = out["axis_ambiguity"].iloc[i]
    assert text.startswith("TOF axis extrapolated: pooled pair m/z ") and "Reading, tier and level unchanged." in text
    assert f"{len(rd)} other reading" in text and "unique" not in text
    names = [f"{x['neutral']} {x['adduct']} {x['ppm']:+.1f} ppm" for x in rd[:AX.N_NAMED]]
    assert all(nm in text for nm in names)
    alt = out["alternatives"].iloc[i]
    assert alt.startswith("C9H14O4 [M-H]- x2 (0.81); ")
    assert alt[len("C9H14O4 [M-H]- x2 (0.81); "):].split("; ") == [f"{AX.ALT_TAG} {nm}" for nm in names]
    # the rows inside the span: no note, nothing appended, every other cell as it was
    other = out.drop(index=i)
    assert other["axis_ambiguity"].isna().all() and other["axis_alternatives"].isna().all()
    assert (other["alternatives"] == "C9H14O4 [M-H]- x2 (0.81)").all()
    pd.testing.assert_frame_equal(out[list(m.columns)].drop(columns="alternatives"), m.drop(columns="alternatives"))


def test_a_field_size_list_names_the_nearest_five_and_counts_all():
    s = _summary()
    rd = [dict(neutral=f"C{10 + k}H20O5", adduct="[M+NO3]-", ppm=float(k) * (-1) ** k, levels="none", scored=None)
          for k in range(1, 9)]
    lv = pd.DataFrame(dict(neutral_formula=["C20H32O10"], adduct=["[M-H]-"], mz=[431.1923], evidence_level=["5a"],
                           axis_d_beyond_da=[131.19], axis_bound_ppm=[16.92], axis_readings=[json.dumps(rd)]))
    out = AX.stamp_merged(_merged(lv, alternatives=np.nan), lv, s)
    text = out["axis_ambiguity"].iloc[0]
    assert "8 other readings of the run's level space fit inside +-16.9 ppm; nearest 5: " in text
    assert "(all 8 in axis_alternatives)" in text
    alt = out["alternatives"].iloc[0].split("; ")
    assert len(alt) == 5 and all(a.startswith("axis: ") for a in alt) and alt[0] == "axis: C11H20O5 [M+NO3]- -1.0 ppm"
    assert len(json.loads(out["axis_alternatives"].iloc[0])["readings"]) == 8
    # a gated row with no reading inside the bound: a count of none, never a claim of uniqueness for the reading
    lv0 = lv.assign(axis_readings="[]")
    t0 = AX.stamp_merged(_merged(lv0, alternatives=np.nan), lv0, s)
    assert "does not make the reading unique" in t0["axis_ambiguity"].iloc[0]
    assert pd.isna(t0["alternatives"].iloc[0])


def test_an_axis_less_tof_batch_flags_every_row_and_names_nothing():
    s = _summary(axis=None)
    lv = _levels(s)
    m = _merged(lv, alternatives="x")
    out = AX.stamp_merged(m, lv, s)
    assert (out["axis_ambiguity"] == AX.NO_AXIS_TEXT).all() and out["axis_alternatives"].isna().all()
    assert (out["alternatives"] == "x").all()


def test_an_orbitrap_merged_ledger_is_returned_as_it_was():
    s = _summary(resolution=ORBI)
    m = _merged(_levels(s))
    assert AX.stamp_merged(m, _levels(s), s) is m


# --------------------------------------------------------------------------- the guards
def test_record_markers():
    f = pd.DataFrame(dict(admitted_by=["r3:pool15N", "height", None, "occurrence", ""],
                          method=["cheminfo+grid", "record:series", "cluster:HNO3", None, "grid"],
                          evidence_record_id=[None, "", "", "rec-17", "nan"]))
    assert REC.record_origin(f).tolist() == [True, True, False, True, False]
    assert not REC.record_origin(pd.DataFrame({"x": [1, 2]})).any()


def _measured(marks):
    rows = [("C10H16O4", "[M+NO3]-"), ("C10H16O4", "[M-H]-")]
    led = _file(rows)
    for col, v in marks.items():
        led[col] = np.where(led["role"] == "M0", v, None)
    led["__file"] = "f1"
    return EV._measure(led, halogen=None).set_index(["neutral_formula", "adduct"])


@pytest.mark.parametrize("marks", [dict(admitted_by="r3:pool15N"), dict(method="record:series"),
                                   dict(evidence_record_id="rec-1")])
def test_g1_a_record_made_row_is_levelled_ion_only_and_stays_out_of_the_pools(marks):
    base = _measured({})
    assert bool(base.loc[("C10H16O4", "[M+NO3]-"), "chan2"]) and not base["ion_only"].any()
    f = _measured(marks)
    assert f["ion_only"].all()                                         # ion formula only: at most 4b
    assert not f["chan2"].any() and not f["branch"].any()               # never a second channel / acid branch


def test_g1_a_record_made_row_never_levels_above_4b():
    """Through the decision: a pinned reading with an own isotope line is 4a; the same reading made by a record
    is 'ion formula only' (the ion-only fact the level gradient sets)."""
    import importlib
    T = importlib.import_module("test_levels_decide")
    acid = dict(neutral_formula="C10H16O4", adduct="[M-H]-", committed_matched="C", committed_matched_lines="13C")
    assert T._one(acid).evidence_level == "4a"
    f = _measured(dict(admitted_by="r3:pool15N"))
    r = T._one(dict(acid, ion_only_reading=bool(f.loc[("C10H16O4", "[M-H]-"), "ion_only"])))
    assert r.evidence_level == "4c" and r.claim == "ion"      # the level gradient: the ion formula only
    assert r.ion_only_why.startswith("record-made row: [M-H]-: ")


def test_g1b_the_labelled_acid_cluster_is_levelled_ion_only():
    assert "[M+H^NO3+^NO3]-" in EV.ACID_CLUSTER_ADDUCTS and "[M+HNO3+NO3]-" in EV.ACID_CLUSTER_ADDUCTS
    f = pd.DataFrame(dict(adduct=["[M+H^NO3+^NO3]-", "[M+^NO3]-"]))
    assert EV.is_acid_cluster(f).tolist() == [True, False]


def test_g1c_a_record_made_merged_row_never_takes_a_re_read_level():
    pairs = pd.DataFrame(dict(neutral_formula=["C8H18"], adduct=["[M+NH4]+"], evidence_level=["4a"],
                              evidence=["4a · ion: unique · split: PINNED -- only decomposition"],
                              would_lift=[""], competitors_left=[""], tags=[""], context=[""],
                              context_source=[""], claim=["neutral"]))
    note = "re-read C8H18 [M+NH4]+ as [M+H]+ of C8H21N: a hydrocarbon on an N-cluster"
    from peaky.assignment import cleanup as CL
    assert CL.reread_source(note) == ("C8H18", "[M+NH4]+")
    merged = pd.DataFrame(dict(neutral_formula=["C8H21N", "C8H21N"], adduct=["[M+H]+", "[M+H]+"],
                               tier_reason=[note, note], admitted_by=["height", "r3:pool15N"]))
    out = EV.stamp_merged(merged, pairs)
    assert out["evidence_level"].iloc[0] == "4c"                        # an ordinary re-read: the ion only (the level gradient)
    assert pd.isna(out["evidence_level"].iloc[1]) and out["evidence"].iloc[1] == REC.RECORD_NOPAIR_TEXT
    assert out["would_lift"].iloc[1] == REC.RECORD_HELD_LIFT


class _LabCtx:
    def __init__(self, space=None):
        self.space = space or SP.Space("NO3_15N", "ambient-air", [], ())
        self.decomp_adducts = ["[M+^NO3]-", "[M-H]-"]
        self.labelled = True
        self.tof_axis = None

    def decompositions(self, counts, n, a, adducts=None):
        return SP.decompositions(self.space, counts, n, a, self.decomp_adducts if adducts is None else adducts)


def _split(n, ctx=None):
    S = NS(ctx=ctx or _LabCtx(), pol="negative", alien=frozenset(), gate=None)
    r = NS(neutral_formula=n, adduct="[M+^NO3]-", ion="", ion_only=False, label_veto=False, committed_matched="")
    return SPL.split_core(S, r, S.ctx.decomp_adducts), SPL.as_built_split(S, r)


def test_the_label_still_pins_a_plausible_labelled_reading():
    (pinned, how, _p, lab, _gi), (pu, _plu) = _split("C10H16O4")
    assert pinned and lab and how.startswith("label") and pu


@pytest.mark.parametrize("neutral", ["C2H3FO3", "C5H4O5"])
def test_the_label_pins_a_labelled_reading_whatever_its_plausibility(neutral):
    """G2 only: the plausibility half moved pairs and on the reference identifications broke some and fixed
    none, so the label pins a committed neutral the space calls implausible, as it did before the guards."""
    (pinned, how, plaus, lab, _gi), (pu, _plu) = _split(neutral)
    assert not any(d["adduct"] == "[M+^NO3]-" and SP.same_formula(d["neutral"], neutral) for d in plaus)
    assert pinned and lab and pu and how.startswith("label")
    assert SPL.LABEL_HELD_NOTE not in how


def test_label_pins_reads_g2_alone():
    S = NS(alien=frozenset())
    r = NS(label_veto=False)
    assert SPL.label_pins(S, r, "C5H4O5", "[M+^NO3]-", True)                 # implausible neutral: pins
    assert not SPL.label_pins(S, r, "C5H9^NO3", "[M+^NO3]-", True)           # G2: carries ^N
    assert SPL.label_pins(S, r, "C5H9^NO3", "[M+^NO3]-", True, guard=False)  # unguarded: the label alone
    assert not SPL.label_pins(S, r, "C5H4O5", "[M+NO3]-", True)              # no ^N adduct: no label


def test_g2_a_neutral_carrying_the_label_never_pins_even_where_the_space_admits_it(monkeypatch):
    sp = SP.Space("NO3_15N", "ambient-air", [], ())
    monkeypatch.setattr(sp, "plausible_neutral", lambda counts: (True, ""))   # a space that admits ^N neutrals
    (pinned, how, _p, lab, _gi), (pu, _plu) = _split("C5H9^NO3", _LabCtx(sp))
    assert not lab and not how.startswith("label") and not pu
    assert SPL.LABEL_HELD_NOTE in how                                         # the note: only where G2 held the pin
    assert "carries ^N" in SPL.LABEL_HELD_NOTE and "plausible" not in SPL.LABEL_HELD_NOTE


def test_a_labelled_pin_on_an_implausible_neutral_keeps_its_base_level():
    """Through the decision: label-pinned with the label as its only positive fact reads 4a, the committed neutral
    plausible or not (G2 only: the plausibility half broke more than it fixed on the reference identifications)."""
    import importlib
    T = importlib.import_module("test_levels_decide")

    def level(n):
        P = pd.DataFrame([{**T.ROW, "neutral_formula": n, "adduct": "[M+^NO3]-",
                           "mz": C.ion_mz(n, "[M+^NO3]-")}])
        led = pd.DataFrame(dict(role="M0", neutral_formula=P["neutral_formula"], adduct=P["adduct"],
                                method="grid", height=1e5, mz=P["mz"]))
        cm = pd.DataFrame(columns=list(__import__("peaky.assignment.levels.competitors",
                                                  fromlist=["x"]).COMP_COLUMNS))
        S = DC.Prepared(name="t", P=P, comps=cm, pf={"f1": led}, ctx=_LabCtx(), lists=T._NoLists(), ts=None,
                        tol_ppm=1.0, pol="negative", run_classes=DC.run_classes_of(["[M+^NO3]-", "[M-H]-"]),
                        below={}, alien=frozenset(), arm=False, skip_m0=frozenset(), gate=None, lead_by=None)
        return T._level(S).iloc[0]
    ok = level("C10H16O4")
    assert ok.evidence_level == "4a" and "15N label" in ok.positive_fact
    bad = level("C5H4O5")
    assert bad.evidence_level == "4a" and "15N label" in str(bad.positive_fact)
    assert bad.split_how.startswith("label") and SPL.LABEL_HELD_NOTE not in bad.split_how


# --------------------------------------------------------------------------- the window, the text, the stamp
def _ctx_of(summary, rows=ROWS):
    src = EV.source_from_frames({"f1": _file(rows)}, run_inputs=SRC.RunInputs(summary=summary), mode="adapted")
    return SRC.context_of(src)


def _independent(ctx, n, a, mz, lo, hi):
    """The level space's own enumeration over [lo, hi] ppm at mz, minus the pair's ion composition."""
    own = SP.ion_counts_of(n, a)
    return {(str(cn), str(ca)) for cn, ca, _p in ctx.space.enumerate(mz, lo, hi, ctx.channels).values()
            if SP.ion_counts_of(cn, ca) != own}


def test_the_readings_are_the_level_space_over_the_whole_bound():
    """The F2 window is +-B around the axis centre, the whole of it: the readings equal an independent enumeration
    of the level space over [-B, +B] (own ion out), and some lie in the outer half of the window."""
    ctx = _ctx_of(_summary())
    n, a = "C20H32O10", "[M-H]-"
    mz = C.ion_mz(n, a)
    b = AX.axis_at(_summary(), mz)["bound_ppm"]
    rd = AX.readings_at(ctx, n, a, mz, b)
    got = {(x["neutral"], x["adduct"]) for x in rd}
    assert got == _independent(ctx, n, a, mz, -b, b) and len(got) >= 3
    assert any(abs(x["ppm"]) > b / 2 for x in rd)                      # a half-width window would miss these
    assert all(abs(x["ppm"]) <= b + 1e-9 for x in rd)


def test_the_window_is_centred_on_the_axis_centre_and_the_text_says_so():
    ctx = _ctx_of(_summary())
    shifted = NS(space=ctx.space, channels=ctx.channels,
                 tof_axis=TA.TofAxis(a=5.0, s=0.0, m0=0.0, sigma=2.0, first=80.0, last=300.0, n=20))
    n, a = "C20H32O10", "[M-H]-"
    mz = C.ion_mz(n, a)
    b = 10.0
    got = {(x["neutral"], x["adduct"]) for x in AX.readings_at(shifted, n, a, mz, b)}
    assert got == _independent(ctx, n, a, mz, 5.0 - b, 5.0 + b)
    assert got != _independent(ctx, n, a, mz, -b, b)                    # the centre matters here
    row = dict(AX.axis_at(_summary(), mz), centre_ppm=5.0)
    text, js = AX.note(mz, 131.2, b, row, (80.0, 300.0), [], 0.0)
    assert "inside +-10.0 ppm of the axis centre (+5.0 ppm)" in text and json.loads(js)["centre_ppm"] == 5.0
    t0, _ = AX.note(mz, 131.2, b, AX.axis_at(_summary(), mz), (80.0, 300.0), [], 0.0)
    assert "axis centre" not in t0                                     # a zero centre: the plain wording


def test_the_text_names_the_side_and_below_the_span_says_e_is_unmeasured_there():
    s = _summary()
    up = AX.axis_at(s, 431.0)
    down = AX.axis_at(s, 46.0)
    assert AX.SRC_BELOW not in up["bound_source"] and down["bound_source"].endswith(AX.SRC_BELOW)
    t_up, js_up = AX.note(431.0, 131.0, up["bound_ppm"], up, (80.0, 300.0), [], 0.0)
    t_dn, js_dn = AX.note(46.0, 34.0, down["bound_ppm"], down, (80.0, 300.0), [], 0.0)
    assert "lies 131.0 Da above its calibrated span" in t_up and json.loads(js_up)["side"] == "above"
    assert "lies 34.0 Da below its calibrated span" in t_dn and json.loads(js_dn)["side"] == "below"
    assert AX.SRC_BELOW in t_dn


def test_the_committed_ppm_is_the_pair_against_its_own_formula():
    s = _summary()
    th = C.ion_mz("C20H32O10", "[M-H]-")
    lv = pd.DataFrame(dict(neutral_formula=["C20H32O10"], adduct=["[M-H]-"], mz=[th * (1 + 3e-6)],
                           evidence_level=["5a"], axis_d_beyond_da=[131.19], axis_bound_ppm=[16.92],
                           axis_readings=["[]"]))
    out = AX.stamp_merged(_merged(lv, alternatives=np.nan), lv, s)
    assert "(committed reading +3.0 ppm)" in out["axis_ambiguity"].iloc[0]
    assert json.loads(out["axis_alternatives"].iloc[0])["committed_ppm"] == pytest.approx(3.0, abs=0.01)


def test_a_second_stamp_replaces_its_own_entries():
    s = _summary()
    lv = _levels(s)
    m = _merged(lv, alternatives="C9H14O4 [M-H]- x2 (0.81)")
    once = AX.stamp_merged(m, lv, s)
    twice = AX.stamp_merged(once, lv, s)
    pd.testing.assert_frame_equal(twice, once)
    # a row with no reading left on the second stamp loses the old entries, the vote's text stays
    i = int(np.flatnonzero(once["neutral_formula"] == "C20H32O10")[0])
    lv0 = lv.assign(axis_readings=lv["axis_readings"].where(lv["neutral_formula"] != "C20H32O10", "[]"))
    again = AX.stamp_merged(once, lv0, s)
    assert again["alternatives"].iloc[i] == "C9H14O4 [M-H]- x2 (0.81)"
    assert AX._strip_axis("axis: X [M-H]- +1.0 ppm") == "" and AX._strip_axis("A; B") == "A; B"


def test_the_scored_value_is_the_best_file_score_and_left_wins_over_excluded():
    def led(score):
        return pd.DataFrame(dict(role=["M0"], neutral_formula=["C20H32O10"], adduct=["[M-H]-"],
                                 alternatives=[json.dumps([{"formula": "C21H36O9", "adduct": "[M-H]-",
                                                            "ion_score": score}])]))
    got = AX._file_scores({"f1": led(0.4), "f2": led(0.61), "f3": led(0.5)}, {("C20H32O10", "[M-H]-")})
    assert list(got[("C20H32O10", "[M-H]-")].values()) == [pytest.approx(0.61)]
    k = AX._ion_key("C21H36O9", "[M-H]-")
    assert AX._comp_status("C21H36O9 [M-H]-", "C21H36O9 [M-H]-: window") == {k: "left"}
    assert AX._comp_status("", "C21H36O9 [M-H]-: window") == {k: "excluded"}


def test_a_not_counted_reading_of_competitors_left_is_uncounted_never_left():
    # the second and later readings of a not-counted segment were marked 'left' and the first
    # none (the default output changes: all are 'uncounted' now); alone (no counted competitor, no ' || ' before them),
    # and after a counted one
    a, b, c = (AX._ion_key(n, "[M-H]-") for n in ("C9H12O5", "C8H8O6", "C10H18O3"))
    alone = "not counted (element family not open on evidence): C9H12O5 [M-H]-; C8H8O6 [M-H]-"
    assert AX._comp_status(alone, "") == {a: "uncounted", b: "uncounted"}
    mixed = "C10H18O3 [M-H]- || " + alone
    assert AX._comp_status(mixed, "") == {c: "left", a: "uncounted", b: "uncounted"}
    assert AX._comp_status(alone, "C9H12O5 [M-H]-: window") == {a: "uncounted", b: "uncounted"}
    assert AX._comp_status(None, "") == {} and AX._comp_status(float("nan"), "") == {}
    assert "uncounted" in AX.LEVELS_STATUS


def test_applied_ppm_is_the_applied_correction_held_beyond_the_span():
    s = _summary()
    s["mass_axis"]["tof_axis"]["applied"] = TA.TofAxis(a=3.0, s=0.0, m0=0.0, sigma=2.0, first=80.0, last=300.0,
                                                        n=20).as_dict()
    assert AX.axis_at(s, 200.0)["applied_ppm"] == pytest.approx(3.0)
    assert AX.axis_at(s, 420.0)["applied_ppm"] == pytest.approx(3.0)    # the end value, held past the span
    assert AX.axis_at(_summary(), 420.0)["applied_ppm"] == 0.0           # nothing applied


def test_orbitrap_carried_positions_wait_for_the_level_rule():
    s = dict(resolution=ORBI, per_file=[dict(sample_id="f1", degeneracy_cal={"mu": 0.1, "sigma": 0.15})],
             mass_axis={"applied": False, "verdict": "axis_ok", "scope_mz": [100.0, 300.0],
                        "edge_carry": {"reach_da": 30.0, "above": {"mz": 300.0, "ppm": -0.7}}})
    v = AX.axis_view(s)
    assert v.at(150.0)["axis_trusted"] is True
    assert v.at(320.0)["axis_state"] == "carried" and v.at(320.0)["axis_trusted"] is None
    assert v.at(340.0)["axis_trusted"] is False
    assert "carried null" in v.header()["trusted_rule"]
    # a file whose stats lack the window key: the levels fit it from the ledger; the table says it was not recorded
    un = dict(s, per_file=[dict(sample_id="f1")])
    r = AX.axis_at(un, 150.0)
    assert r["axis_state"] == "no_window" and r["bound_source"] == AX.UNRECORDED_WINDOW_TEXT
    assert AX.axis_view(un).header()["files_without_recorded_window"] == 1


def test_the_header_points_to_the_gate_and_names_the_reach_stop(tmp_path):
    tab = tmp_path / "tables"
    tab.mkdir()
    pd.DataFrame(dict(mz_theory=[100.0, 290.0, 320.0, 340.0], neutral=["A", "B", "C", "D"],
                      channel="[M+NO3]-", tof_axis_kept=[True, True, False, False],
                      tof_axis_use=["", "", "not found", "outlier"])).to_csv(tab / "tof_axis.csv", index=False)
    _t, head = AX.bound_table(_summary(), str(tab), ts=pd.DataFrame({"mz": [99.6, 351.2]}))
    assert head["gate"]["pointer"] == "gate.tof_error"
    assert head["reach_stop"] == {"next_candidate_mz": 320.0, "why": "C [M+NO3]-: not found"}
    _t2, head2 = AX.bound_table(_summary(), None, ts=pd.DataFrame({"mz": [99.6, 351.2]}))
    assert head2["reach_stop"]["next_candidate_mz"] is None


def test_the_reach_stop_is_none_when_every_listed_ion_above_the_top_was_kept(tmp_path):
    # the empty-frame case: no unkept reference ion above the top anchor (most TOF runs) must say "none listed",
    # not name an ion from the full table (a full-length Series assigned to an empty frame took its index)
    tab = tmp_path / "tables"
    tab.mkdir()
    pd.DataFrame(dict(mz_theory=[100.0, 290.0, 320.0], neutral=["A", "B", "C"], channel="[M+NO3]-",
                      tof_axis_kept=[True, True, True], tof_axis_use=["", "", ""])).to_csv(tab / "tof_axis.csv", index=False)
    _t, head = AX.bound_table(_summary(), str(tab), ts=pd.DataFrame({"mz": [99.6, 351.2]}))
    assert head["reach_stop"]["next_candidate_mz"] is None


def test_run_summary_takes_the_axis_the_levels_judged_with():
    reg = {"fitted": True, **TA.TofAxis(a=0.0, sigma=2.0, first=80.0, last=420.0, n=24).as_dict(), "registered": {}}
    s = AX.run_summary({"mass_axis": {"tof_axis": reg}, "resolution": TOF},
                       {"tof_axis": {"fitted": True, **AXIS.as_dict()}, "verdict": "x"})
    assert s["mass_axis"]["tof_axis"] is reg and s["mass_axis"]["verdict"] == "x"
    assert AX.axis_at(s, 400.0)["axis_state"] == "in_span"


def test_a_same_air_registration_keeps_the_extrapolation_record():
    import importlib
    T = importlib.import_module("test_levels_sameair")
    from peaky.assignment.levels import context as CX
    from peaky.assignment.levels import sameair as SA
    neu = T.ACIDS[4:]
    own = T._walks(neu, seed=31)
    me_ts = T._ts(neu, ["[M+NO3]-"], seed=32, own=own, mz_ppm=0.4)
    levels = pd.DataFrame(dict(neutral_formula=neu, adduct="[M+Br]-", evidence_level="4b"))
    partner = SA.SameAir.from_frames("bromide run", "Br", T._ts(neu, ["[M+Br]-"], seed=33, own=own), levels=levels)
    s = _summary()
    table = pd.DataFrame(dict(mz_theory=np.linspace(80, 200, 8), offset_ppm=0.4, sigma_ppm=0.5, occurrence=1.0,
                              height=1.0, found=True, source="reagent"))
    s["mass_axis"] = {"tof_axis": {"fitted": True, **TA.fit_from_table(table)[0].as_dict()}}
    TA.attach_extrap(s["mass_axis"])
    src = EV.source_from_frames(T._ledgers([(n, "[M+NO3]-") for n in neu], ppm=0.4),
                                run_inputs=SRC.RunInputs(summary=s, ts=me_ts), mode="run")
    EV.level_source(src, same_air=partner, axis_table=table)
    rec = src.summary["mass_axis"]["tof_axis"]
    assert "registered" in rec and rec["extrap"] == TA.extrap_record()
    assert CX.tof_axis_of(src.summary).last > 200.0


def test_the_level_columns_never_stop_the_levels(monkeypatch):
    def boom(*a, **k):
        raise ValueError("synthetic")
    monkeypatch.setattr(AX, "_level_columns", boom)
    with pytest.warns(RuntimeWarning, match="F2 level columns failed"):
        lv = _levels(_summary())
    assert not set(AX.LEVEL_COLUMNS) & set(lv.columns) and len(lv)
    merged, head = AX.batch_outputs(_merged(lv), lv, _summary(), {}, None, None)
    assert "level_columns failed" in head["merged_error"] and merged["axis_ambiguity"].isna().all()


def test_batch_outputs_records_its_failures_and_keeps_the_ledger(tmp_path, monkeypatch):
    s = _summary()
    lv = _levels(s)
    m = _merged(lv)

    def boom(*a, **k):
        raise ValueError("synthetic")
    monkeypatch.setattr(AX, "stamp_merged", boom)
    out, head = AX.batch_outputs(m, lv, s, {}, pd.DataFrame({"mz": [99.6, 451.2]}), str(tmp_path))
    assert out is m and head["merged_error"].startswith("F2 note failed (ValueError") and "error" not in head
    assert (tmp_path / AX.TABLE).is_file()
    monkeypatch.undo()
    monkeypatch.setattr(AX, "bound_table", boom)
    out2, head2 = AX.batch_outputs(m, lv, s, {}, None, str(tmp_path))
    assert head2["error"].startswith("axis_bound table failed") and "axis_ambiguity" in out2.columns


def test_g1c_a_record_made_merged_row_takes_no_pooled_level_on_a_direct_hit():
    pairs = pd.DataFrame(dict(neutral_formula=["C10H16O4"], adduct=["[M+^NO3]-"], evidence_level=["4a"],
                              evidence=["4a · ion: unique · split: PINNED -- label"], would_lift=[""],
                              competitors_left=[""], tags=[""], context=[""], context_source=[""],
                              claim=["neutral"]))
    merged = pd.DataFrame(dict(neutral_formula=["C10H16O4"] * 4, adduct=["[M+^NO3]-"] * 4,
                               tier_reason=[""] * 4, admitted_by=["height", "r3:pool15N", "height", "height"],
                               method=["grid", "grid", "record:series", "grid"],
                               evidence_record_id=["", "", "", "rec-1"]))
    out = EV.stamp_merged(merged, pairs)
    assert out["evidence_level"].iloc[0] == "4a" and out["claim"].iloc[0] == "neutral"
    for i in (1, 2, 3):
        assert pd.isna(out["evidence_level"].iloc[i]) and out["evidence"].iloc[i] == REC.RECORD_HELD_TEXT
        assert out["would_lift"].iloc[i] == REC.RECORD_HELD_LIFT and out["claim"].iloc[i] == EV.claim_class(np.nan)
    # a record-made row whose ion no pair holds says so (it is no batch-level re-read); the plain row keeps the
    # no-pooled-pair text
    lone = EV.stamp_merged(merged.assign(neutral_formula="C9H14O4"), pairs)
    assert lone["evidence_level"].isna().all()
    assert lone["evidence"].iloc[0] == EV.NO_POOLED_PAIR_TEXT and lone["would_lift"].iloc[0] == EV.NO_POOLED_PAIR_LIFT
    assert (lone["evidence"].iloc[1:] == REC.RECORD_NOPAIR_TEXT).all()
    assert (lone["would_lift"].iloc[1:] == REC.RECORD_HELD_LIFT).all()
    # no pairs at all: still the record text
    none = EV.stamp_merged(merged, None)
    assert (none["evidence"].iloc[1:] == REC.RECORD_NOPAIR_TEXT).all()


def test_a_position_just_inside_an_end_but_off_its_window_reads_that_side_not_the_ceiling():
    # an end offset beyond EDGE_K sigma: the window edge sits inside the span, so a position between that edge and the
    # end is outside the window but on the span's side of the end. It reads that side (no 5a ceiling), never the
    # self-calibrated stretch's ceiling
    hi = TA.TofAxis(a=-20.0, s=0.0, m0=0.0, sigma=1.0, first=100.0, last=400.0, n=20)
    m = 399.996                                   # window edge 400 * (1 - 17e-6) = 399.9932
    assert bool(hi.extrapolated(m)) and bool(hi.above_span(m)) and not bool(hi.below_span(m))
    assert SRC.tof_span_flags(hi, [m]) == ([False], [False], [True])
    lo = TA.TofAxis(a=20.0, s=0.0, m0=0.0, sigma=1.0, first=100.0, last=400.0, n=20)
    m2 = 100.001                                  # window edge 100 * (1 + 17e-6) = 100.0017
    assert bool(lo.extrapolated(m2)) and bool(lo.below_span(m2)) and not bool(lo.above_span(m2))
    assert SRC.tof_span_flags(lo, [m2]) == ([False], [True], [False])
    a = AX.axis_at(_summary(axis=hi), m)
    assert a["axis_side"] == "above" and a["d_beyond_da"] == 0.0
    b = AX.axis_at(_summary(axis=lo), m2)
    assert b["axis_side"] == "below" and b["d_beyond_da"] == 0.0
    # a plain inside position is untouched
    assert SRC.tof_span_flags(hi, [250.0]) == ([False], [False], [False])
