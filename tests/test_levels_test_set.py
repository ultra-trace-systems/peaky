"""Every level row names the truth check its level was validated on.

`test_set` is one of the scale's COLUMNS: 'orbitrap' on an Orbitrap-class row, 'tof-provisional' on a TOF-class row
(lifted when the TOF test set passes the same truth check), '' where the class is not assessed (NA) or the row has
no level. It rides the stamp onto the per-file and merged ledgers like every other column of the scale.
Synthetic, offline."""
import pandas as pd

from peaky.assignment import evidence as EV
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import source as SRC
from tests.test_levels_decide import ORBI, _file, _summary
from tests.test_levels_tof import TOF
from tests.test_levels_tof import _file as _tof_file
from tests.test_levels_tof import _summary as _tof_summary

ROWS = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-")]


def _orbi_levels():
    return EV.level_source(EV.source_from_frames({"f1": _file(ROWS)}, run_inputs=SRC.RunInputs(summary=_summary(ORBI)),
                                                 mode="adapted"))


def test_test_set_is_a_column_of_the_scale_and_no_scale_mark():
    assert "test_set" in SC.COLUMNS and "test_set" not in SC.SCALE_MARK_COLUMNS
    assert SC.COLUMNS[-1] == "claim"
    assert SC.test_set_of("orbitrap") == "orbitrap" and SC.test_set_of("TOF") == "tof-provisional"
    assert SC.test_set_of("") == "" and SC.test_set_of(None) == ""


def test_every_orbitrap_row_reads_orbitrap():
    out = _orbi_levels()
    assert len(out) == 2 and (out["test_set"] == SC.TEST_SET_ORBITRAP).all()


def test_every_tof_row_reads_tof_provisional():
    rows = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-")]
    src = EV.source_from_frames({"f1": _tof_file(rows)}, run_inputs=SRC.RunInputs(summary=_tof_summary(TOF)),
                                mode="adapted")
    out = EV.level_source(src)
    assert "NA" not in set(out["evidence_level"])
    assert (out["test_set"] == SC.TEST_SET_TOF).all()


def test_mutant_a_tof_source_without_an_axis_is_not_assessed_and_names_no_test_set():
    src = EV.source_from_frames({"f1": _tof_file(ROWS[:1])},
                                run_inputs=SRC.RunInputs(summary=_tof_summary(TOF, axis=None)), mode="adapted")
    r = EV.level_source(src).iloc[0]
    assert r.evidence_level == "NA" and r.test_set == ""


def test_the_stamp_carries_test_set_to_the_merged_ledger_and_a_reread_row():
    pairs = _orbi_levels()
    merged = pd.DataFrame(dict(neutral_formula=["C10H16O4", "C11H18O4"], adduct=["[M-H]-", "[M-H]-"],
                               role=["M0", "M0"], tier=["Assigned", "Assigned"], method=["grid", "grid"],
                               tier_reason=["", "re-read of C10H16O4 [M-H]-"]))
    out = EV.stamp_merged(merged, pairs).set_index("neutral_formula")
    assert out.loc["C10H16O4", "test_set"] == "orbitrap"
    carried = EV._reread_level(pairs[pairs["neutral_formula"] == "C10H16O4"].iloc[0], ("C10H16O4", "[M-H]-"))
    assert carried["test_set"] == "orbitrap"


def test_the_per_file_stamp_writes_test_set_on_every_committed_m0_row():
    led = _file(ROWS)
    s = EV.apply_levels(led, run_inputs=SRC.RunInputs(summary=_summary(ORBI)), sample_id="f1")
    m0 = led["role"].astype(str) == "M0"
    assert s["n_levelled"] == 2 and (led.loc[m0, "test_set"] == "orbitrap").all()
