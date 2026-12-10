"""The 13C carbon clamp's predicted-S/N gate (postprocess.audit_isotopes, step 3).

On an Orbitrap-class spectrum (not a trace sample) the clamp judges a committed 13C line only where the
line's predicted S/N -- the M0's server S/N x the expected line / M0 height -- reaches
PassConfig.audit_min_snr13 (10), the gate the completeness check (step 4) already had. Below it the line is
not testable: the reading stays and its row records why (C13_CLAMP_NOT_TESTABLE, line_below_noise, the
predicted S/N). A TOF-class run keeps its one-sided clamp ungated, as do unknown-class runs, trace samples,
rows without an S/N and audit_min_snr13=None.
"""
import math

import pandas as pd
import pytest

from peaky.assignment import ledger as L
from peaky.assignment import passes as P
from peaky.assignment.passes import postprocess as PP

R13C = PP._R13C
M0_MZ, M0_H = 444.9861, 4761.0          # C19 claimed ...
SAT_H = 564.0                           # ... the 13C line reads ~C11 (564 / 4761 / 0.0107)
NEUTRAL, ION = "C19H15N2O4S", "C19H14BrN2O4S-"


def _snr0_for(target: float, share: float) -> float:
    """The M0 S/N whose predicted 13C S/N (snr0 x share, no response) is `target` -- exactly at the boundary."""
    s = target / share
    while s * share < target:
        s = math.nextafter(s, math.inf)
    return s


def _clamp_ledger(snr0, *, sat_h=SAT_H, neutral=NEUTRAL, ion=ION):
    led = L.new_ledger(pd.DataFrame({"peak_id": ["M", "K"], "mz": [M0_MZ, M0_MZ + 1.0033548],
                                     "height": [M0_H, sat_h]}))
    L.commit_assignment(led, "M", neutral_formula=neutral, adduct="[M+Br]-", ion_formula=ion,
                        ion_score=0.9, ppm_error=0.1, pass_no=3, method="test", confidence="Good",
                        commentary="t")
    L.attach_isotopologue(led, "K", "M", iso_label="13C")
    led.loc[led.peak_id == "M", "signal_to_noise"] = snr0
    return led


def _cfg(**kw):
    base = dict(height_cutoff_cps=100.0, instrument_class="orbitrap")
    base.update(kw)
    return P.PassConfig(**base)


def _run(led, cfg):
    logs = []
    s = P.audit_isotopes(led, cfg, log=logs.append)
    return s, logs


def _commentary(led, pid="M"):
    return str(led.loc[led.peak_id == pid, "commentary"].iloc[0])


SHARE19 = R13C * 19


def test_orbitrap_below_gate_is_not_testable_and_keeps_the_reading():
    snr0 = 9.9 / SHARE19                                      # predicted 13C S/N 9.9
    led = _clamp_ledger(snr0)
    s, logs = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_M0
    assert L.role_of(led, "K") == L.ROLE_ISO                  # the 13C child stays attached
    assert s["c13_clamp"] == 0 and s["c13_clamp_untestable"] == 1
    note = _commentary(led)
    # the record's words are fixed: the why token is the evidence-record vocabulary's
    assert PP.C13_CLAMP_NOT_TESTABLE == "13C clamp not testable" and PP.WHY_LINE_BELOW_NOISE == "line_below_noise"
    assert "; 13C clamp not testable (line_below_noise): predicted 13C S/N 9.9 < 10" in note
    assert "formula C19" in note and "~C11" in note
    assert note.startswith("t; ")                             # appended, the commit's own text kept
    assert any("1 carbon clamps not testable" in m for m in logs)


@pytest.mark.parametrize("prev", [float("nan"), None, ""], ids=["nan", "none", "empty"])
def test_note_alone_on_a_row_without_commentary(prev):
    # a row whose commentary is missing (NaN / None) or empty gets the note alone, never "nan; ..."
    led = _clamp_ledger(9.9 / SHARE19)
    led["commentary"] = led["commentary"].astype(object)
    led.loc[led.peak_id == "M", "commentary"] = prev
    s, _ = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_M0 and s["c13_clamp_untestable"] == 1
    assert _commentary(led) == ("13C clamp not testable (line_below_noise): predicted 13C S/N 9.9 < 10; "
                                "the line reads ~C11, formula C19")


def test_orbitrap_at_gate_clears_as_before():
    led = _clamp_ledger(_snr0_for(10.0, SHARE19))             # predicted 13C S/N exactly 10.0
    s, _ = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_UNEXPLAINED
    assert s["c13_clamp"] == 1 and s["c13_clamp_untestable"] == 0
    assert _commentary(led).startswith("CLEARED (isotope audit: 13C ratio measures ~C11, formula claims C19)")
    assert PP.C13_CLAMP_NOT_TESTABLE not in _commentary(led)


@pytest.mark.parametrize("snr13,kept", [(9.9, True), (9.999, True), (10.0, False), (10.1, False), (35.0, False)])
def test_gate_boundary(snr13, kept):
    led = _clamp_ledger(_snr0_for(snr13, SHARE19) if snr13 == 10.0 else snr13 / SHARE19)
    s, _ = _run(led, _cfg())
    assert (L.role_of(led, "M") == L.ROLE_M0) is kept
    assert s["c13_clamp_untestable"] == int(kept) and s["c13_clamp"] == int(not kept)


def test_gate_follows_the_knob():
    led = _clamp_ledger(12.0 / SHARE19)                       # S/N 12: testable at 10, not at 15
    s, _ = _run(led, _cfg(audit_min_snr13=15.0))
    assert L.role_of(led, "M") == L.ROLE_M0 and s["c13_clamp_untestable"] == 1
    assert "predicted 13C S/N 12.0 < 15" in _commentary(led)


def test_tof_clamp_is_unchanged_at_low_snr():
    led = _clamp_ledger(2.0 / SHARE19)                        # predicted S/N 2: far under the Orbitrap gate
    s, _ = _run(led, P.PassConfig(height_cutoff_cps=100.0, instrument_class="tof"))
    assert L.role_of(led, "M") == L.ROLE_UNEXPLAINED          # the one-sided TOF clamp fires as before
    assert s["c13_clamp"] == 1 and s["c13_clamp_untestable"] == 0
    assert PP.C13_CLAMP_NOT_TESTABLE not in _commentary(led)


def test_orbitrap_vs_tof_same_ledger():
    orbi, tof = _clamp_ledger(5.0 / SHARE19), _clamp_ledger(5.0 / SHARE19)
    so, _ = _run(orbi, _cfg())
    st, _ = _run(tof, P.PassConfig(height_cutoff_cps=100.0, instrument_class="tof"))
    assert L.role_of(orbi, "M") == L.ROLE_M0 and so["c13_clamp_untestable"] == 1
    assert L.role_of(tof, "M") == L.ROLE_UNEXPLAINED and st["c13_clamp"] == 1


@pytest.mark.parametrize("cfg", [
    P.PassConfig(height_cutoff_cps=100.0),                                         # unknown class
    P.PassConfig(height_cutoff_cps=100.0, instrument_class="orbitrap", trace_sample=True),
    P.PassConfig(height_cutoff_cps=100.0, instrument_class="orbitrap", audit_min_snr13=None),
], ids=["unknown-class", "trace-sample", "knob-off"])
def test_ungated_runs_clear_as_before(cfg):
    led = _clamp_ledger(5.0 / SHARE19)
    s, _ = _run(led, cfg)
    assert L.role_of(led, "M") == L.ROLE_UNEXPLAINED
    assert s["c13_clamp"] == 1 and s["c13_clamp_untestable"] == 0


def test_row_without_snr_keeps_the_height_gate_only():
    led = _clamp_ledger(float("nan"))
    s, _ = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_UNEXPLAINED and s["c13_clamp"] == 1


def test_consistent_line_below_gate_leaves_no_record():
    # a C11 claim whose line reads ~C11: the clamp does not fire, so the gate has nothing to record
    led = _clamp_ledger(5.0 / (R13C * 11), neutral="C11H15N2O4S", ion="C11H14BrN2O4S-")
    s, _ = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_M0
    assert s["c13_clamp"] == 0 and s["c13_clamp_untestable"] == 0
    assert _commentary(led) == "t"


def test_high_reading_below_gate_is_not_testable_either():
    # the gate is on the line's predicted S/N, not on the direction: a dim line read HIGH (C19 claimed,
    # ~C30 read) is as untestable as one read low: the scans it misses under the floor pull it low, and
    # noise or a weak unresolved neighbour, a large share of so small a line, can push it high
    led = _clamp_ledger(6.0 / SHARE19, sat_h=M0_H * R13C * 30)
    s, _ = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_M0 and s["c13_clamp_untestable"] == 1
    assert "~C30, formula C19" in _commentary(led)
    led = _clamp_ledger(40.0 / SHARE19, sat_h=M0_H * R13C * 30)  # the same reading at S/N 40 is cleared
    s, _ = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_UNEXPLAINED and s["c13_clamp"] == 1


@pytest.mark.parametrize("snr13", [5.0, 40.0])
def test_small_carbon_count_is_never_clamped(snr13):
    # under C8 the clamp does not judge at all (the existing guard): no clear at any S/N, and no record
    led = _clamp_ledger(snr13 / (R13C * 7), sat_h=M0_H * R13C * 2, neutral="C7H15N2O4S", ion="C7H14BrN2O4S-")
    s, _ = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_M0
    assert s["c13_clamp"] == 0 and s["c13_clamp_untestable"] == 0
    assert _commentary(led) == "t"


def test_sub_floor_satellite_guard_still_first():
    # the satellite is under the height gate: the old guard skips the clamp before the S/N gate is asked
    led = _clamp_ledger(5.0 / SHARE19, sat_h=90.0)
    s, _ = _run(led, _cfg())
    assert L.role_of(led, "M") == L.ROLE_M0
    assert s["c13_clamp"] == 0 and s["c13_clamp_untestable"] == 0
    assert _commentary(led) == "t"


def test_response_scales_the_predicted_snr():
    # with a fitted response the predicted line S/N is snr0 x share x the response at that S/N: a 0.5
    # response halves it, so an M0 whose raw line S/N would be 16 is predicted at 8 -> not testable
    resp = {"x": [0.0, 3.0], "y": [0.5, 0.5], "lo": [0.5, 0.5], "n": 20, "col": "area"}
    led = _clamp_ledger(16.0 / SHARE19, sat_h=M0_H * R13C * 5)   # reads ~C5 raw, ~C10 corrected: still bad
    s, _ = _run(led, _cfg(iso_response_fit=resp))
    assert L.role_of(led, "M") == L.ROLE_M0 and s["c13_clamp_untestable"] == 1
    assert "predicted 13C S/N 8.0 < 10" in _commentary(led)


def test_summary_keys_and_log_unchanged_without_untestable():
    # a run with no untestable clamp prints the audit line exactly as before (TOF logs stay identical)
    led = _clamp_ledger(_snr0_for(10.0, SHARE19))
    _, logs = _run(led, _cfg())
    assert logs and all("not testable" not in m for m in logs)
    assert logs[-1].endswith("1 carbon-clamp clears, 0 missing-13C clears")
