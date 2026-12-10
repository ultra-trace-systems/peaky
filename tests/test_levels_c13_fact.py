"""Q4: the 13C carbon count is a 4a positive fact only where the 13C line is
predicted at S/N >= 10 (the same predicted S/N as the per-file 13C clamp gate, PassConfig.audit_min_snr13) and its
measured / predicted ratio lies in the run's own band (calibrated on the run's committed readings). Synthetic,
offline."""
import numpy as np
import pytest

from peaky.assignment.levels import lines as LN
from peaky.assignment.passes.config import PassConfig


class _Ctx:
    def __init__(self, band, eff=None, tof=False):
        self.c13_band = band
        self.eff = eff or {}
        self.tof_axis = object() if tof else None


def _rec(per, label="13C", els=("C",)):
    """A line record: ``per`` = [(status, h_obs, exp_h, det)]."""
    L = dict(label=label, elements=list(els), mode="full", ratio=0.11)
    return dict(L=L, per=[(st, h, e, det, False, 0) for st, h, e, det in per])


BAND = LN.c13_band([np.log(0.92) + d for d in np.linspace(-0.05, 0.05, 40)])


# --------------------------------------------------------------------------- the run's own band
def test_the_band_is_the_run_own_and_needs_15_points():
    assert BAND["calibrated"] and BAND["n"] == 40
    assert np.exp(BAND["lo"]) < 0.92 < np.exp(BAND["hi"])
    # 15-99 points: median +- 5 robust sd (robust sd floored at 0.02)
    assert BAND["hi"] - BAND["med"] == pytest.approx(5 * BAND["rsd"])
    assert BAND["rsd"] >= LN.C13_BAND_MIN_RSD
    few = LN.c13_band([0.0] * 14)
    assert not few["calibrated"] and few["n"] == 14
    # >= 100 points: the empirical 0.5-99.5 % joined with median +- 4 robust sd (the wider of the two)
    rng = np.random.default_rng(1)
    pts = list(rng.normal(-0.08, 0.03, 300)) + [0.6]          # one wild reading
    big = LN.c13_band(pts)
    assert big["calibrated"] and big["hi"] >= big["med"] + 4 * big["rsd"] and big["lo"] <= big["med"] - 4 * big["rsd"]


def test_the_s_n_floor_is_the_clamp_gate():
    assert LN.DET_SNR == PassConfig().audit_min_snr13 == 10.0


# --------------------------------------------------------------------------- the fact
def test_13c_in_the_run_band_at_s_n_10_is_a_fact():
    r = _rec([("free", 0.92, 1.0, True)] * 3)
    ok, note = LN.c13_line_test(_Ctx(BAND), [r], 3)
    assert ok and note.startswith("13C in the run's band in 3/3 files at predicted S/N >= 10")


def test_mutant_under_s_n_10_is_no_fact_even_in_the_fixed_band():
    r = _rec([("free", 0.92, 1.0, False)] * 3)          # in the 0.5-2 band, but predicted under S/N 10
    ok, note = LN.c13_line_test(_Ctx(BAND), [r], 3)
    assert not ok and "testable in 0 files at predicted S/N >= 10" in note


def test_mutant_outside_the_run_band_is_no_fact_though_inside_0p5_2():
    r = _rec([("free", 0.70, 1.0, True)] * 3)           # q 0.70: in the fixed band, far below the run's
    ok, note = LN.c13_line_test(_Ctx(BAND), [r], 3)
    assert not ok and "in the run's band in 0/3" in note


def test_an_uncalibrated_run_judges_against_the_fixed_band():
    """Q4: a run with fewer than C13_BAND_MIN_N band points judges the 13C line against
    today's fixed 0.5-2x band (still at predicted S/N >= 10) instead of dropping the fact; the row records which band
    judged it."""
    r = _rec([("free", 0.92, 1.0, True)] * 3)
    for band in (LN.c13_band([0.0] * 3), None):
        ok, note, src = LN.c13_line_judge(_Ctx(band), [r], 3)
        assert ok and src == "fixed" and note.startswith("13C in the fixed 0.5-2x band in 3/3 files at predicted "
                                                         "S/N >= 10")
        assert LN.c13_line_test(_Ctx(band), [r], 3) == (ok, note)
    assert LN.c13_line_judge(_Ctx(BAND), [r], 3)[2] == "own"


def test_mutant_the_fixed_band_still_rejects_a_line_outside_0p5_2_or_under_s_n_10():
    few = LN.c13_band([0.0] * 3)
    ok, note, src = LN.c13_line_judge(_Ctx(few), [_rec([("free", 0.40, 1.0, True)] * 3)], 3)
    assert not ok and src == "fixed" and "in the fixed 0.5-2x band in 0/3" in note
    ok, note, _ = LN.c13_line_judge(_Ctx(few), [_rec([("free", 2.5, 1.0, True)] * 3)], 3)
    assert not ok
    ok, note, _ = LN.c13_line_judge(_Ctx(few), [_rec([("free", 0.92, 1.0, False)] * 3)], 3)
    assert not ok and "testable in 0 files at predicted S/N >= 10" in note


def test_mutant_the_own_band_where_it_exists_wins_over_the_fixed_band():
    r = _rec([("free", 0.70, 1.0, True)] * 3)           # in the fixed band, outside the run's own
    ok, _note, src = LN.c13_line_judge(_Ctx(BAND), [r], 3)
    assert not ok and src == "own"


def test_the_gate_records_the_band_source():
    c = dict(matched_els=set(), matched_labels=[], recs=[_rec([("free", 0.92, 1.0, True)] * 3)])
    LN.c13_gate(_Ctx(None), c, 3)
    assert c["matched_els"] == {"C"} and c["c13_band_source"] == "fixed"
    c = dict(matched_els=set(), matched_labels=[], recs=[_rec([("free", 0.92, 1.0, True)] * 3)])
    LN.c13_gate(_Ctx(BAND), c, 3)
    assert c["c13_band_source"] == "own"
    c = dict(matched_els={"Cl"}, matched_labels=["37Cl"], recs=[_rec([("free", 0.3, 0.3, True)] * 3, label="37Cl",
                                                                        els=("Cl",))])
    LN.c13_gate(_Ctx(BAND), c, 3)
    assert c["c13_band_source"] == ""                    # no 13C line record: no band judged it


def test_pass_b_carries_the_band_source_column():
    from peaky.assignment.levels import competitors as CP
    assert "c13_band_source" in CP.PASS_B_COLUMNS


def test_the_band_is_read_on_the_raw_ratio_the_efficiency_corrected_prediction_is_undone():
    # exp_h carries the run's 13C efficiency 0.9: raw q = h_obs * eff / exp_h = 0.828 * 0.9 / 0.9 ... = 0.92
    r = _rec([("free", 0.92, 0.9, True)] * 3)
    ok, _ = LN.c13_line_test(_Ctx(BAND, eff={"C": 0.9}), [r], 3)
    assert ok


def test_absent_files_count_against_occupied_ones_are_untestable():
    r = _rec([("free", 0.92, 1.0, True), ("absent", 0.0, 1.0, True), ("absent", 0.0, 1.0, True),
              ("occupied", 0.5, 1.0, True)])
    ok, note = LN.c13_line_test(_Ctx(BAND), [r], 3)
    assert not ok and "in 1/3 files" in note


# --------------------------------------------------------------------------- the matched elements
def test_the_gate_takes_c_off_the_matched_elements_unless_the_test_passes():
    bad = _rec([("free", 0.70, 1.0, True)] * 3)
    cl = _rec([("free", 0.3, 0.3, True)] * 3, label="37Cl", els=("Cl",))
    c = dict(matched_els={"C", "Cl"}, matched_labels=["13C", "2x13C", "37Cl"], recs=[bad, cl])
    LN.c13_gate(_Ctx(BAND), c, 3)
    assert c["matched_els"] == {"Cl"} and c["matched_labels"] == ["37Cl"]
    assert c["c13_test"].startswith("no 13C fact")
    good = _rec([("free", 0.92, 1.0, True)] * 3)
    c = dict(matched_els=set(), matched_labels=[], recs=[good])
    LN.c13_gate(_Ctx(BAND), c, 3)                         # the run band admits it where the fixed band did not count
    assert c["matched_els"] == {"C"} and c["matched_labels"] == ["13C"]


def test_the_gate_leaves_a_tof_alone():
    c = dict(matched_els={"Cl"}, matched_labels=["37Cl"], recs=[_rec([("free", 0.92, 1.0, True)] * 3)])
    LN.c13_gate(_Ctx(BAND, tof=True), c, 3)
    assert c["matched_els"] == {"Cl"} and c["c13_test"] == "" and c["c13_band_source"] == ""
