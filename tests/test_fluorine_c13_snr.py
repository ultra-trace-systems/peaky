"""The 13C veto on the CF2-ladder lift (fluorine._c13_test) reads the isotope audit's predicted-S/N gate.

On an Orbitrap-class file (not a trace sample) a 13C line whose carbon count contradicts the reading refutes
its ladder only where the line's predicted S/N -- the M0's server S/N x the natural share x the file's response
-- reaches PassConfig.audit_min_snr13 (10), the gate of the audit's carbon clamp (postprocess.audit_isotopes).
Below it the veto is not testable: the ladder lifts as if no line were there and its lift note carries the
audit's record words (C13_CLAMP_NOT_TESTABLE, line_below_noise, the predicted S/N). A TOF-class or
unknown-class file, a trace sample, a row without an S/N and audit_min_snr13=None keep the veto ungated.
"""
import math

import pandas as pd
import pytest

from peaky.assignment import cleanup as CL
from peaky.assignment import fluorine as FL
from peaky.assignment import ledger as L
from peaky.assignment import passes as P
from peaky.assignment import tiers as T
from peaky.assignment.passes import postprocess as PP
from peaky.chem import chemistry as C

ADD = "[M-H]-"
SERIES = {"C5H5F5O2": 1000.0, "C6H5F7O2": 800.0, "C7H5F9O2": 600.0, "C8H5F11O2": 400.0}
ROW, H0, N_C = "C8H5F11O2", 400.0, 8          # the row; its 13C line reads ~C3
SHARE = FL._R13C_SHARE * N_C


def _ion(nf):
    return C.format_formula(T._ion_counts(nf, ADD, labelled=True)) + "-"


def _snr0_for(target: float) -> float:
    """The M0 S/N whose predicted 13C S/N (snr0 x share, no response) is exactly `target`, or just above it."""
    s = target / SHARE
    while s * SHARE < target:
        s = math.nextafter(s, math.inf)
    return s


def _ledger(snr0=None, *, c13_carbons=3):
    rows = [dict(peak_id=nf, mz=C.ion_mz(nf, ADD), height=h) for nf, h in SERIES.items()]
    rows.append(dict(peak_id="c13", mz=C.ion_mz(ROW, ADD) + FL.IR.D13C, height=H0 * 0.0107 * c13_carbons))
    led = L.new_ledger(pd.DataFrame(rows))
    for nf in ("C6H5F7O2", "C7H5F9O2", ROW):
        L.commit_assignment(led, nf, neutral_formula=nf, adduct=ADD, ion_formula=_ion(nf),
                            ion_score=0.95, compound_score=0.95, eff_score=0.75, eff_margin=None, tied=False,
                            ppm_error=0.1, pass_no=3, method="contaminant:fluorinated:gka",
                            confidence="High (fluorinated)", commentary="Pass 3 (contaminant:fluorinated:gka)")
    L.attach_isotopologue(led, "c13", ROW, iso_label="13C")
    if snr0 is not None:
        led.loc[led["peak_id"] == ROW, "signal_to_noise"] = snr0
    return led


def _cfg(**kw):
    cfg = P.PassConfig(height_cutoff_cps=5.0, instrument_class=kw.pop("cls", "orbitrap"))
    cfg.cal_mu, cfg.cal_sigma = 0.0, 0.2
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _lad(led, cfg):
    return FL.verdicts(led, cfg=cfg)[ROW]


def test_the_default_gate_is_the_audits():
    assert P.PassConfig().audit_min_snr13 == 10.0
    assert FL._c13_min_snr(_cfg()) == 10.0
    assert FL._R13C_SHARE == PP._R13C


def test_a_line_under_the_gate_does_not_refute_and_the_ladder_says_why():
    lad = _lad(_ledger(_snr0_for(9.9)), _cfg())
    assert lad.veto is None and lad.lift and lad.full
    assert lad.c13_open == ("13C clamp not testable (line_below_noise): predicted 13C S/N 9.9 < 10; "
                            "the line reads ~C3, formula C8")
    assert lad.c13_open.startswith(f"{PP.C13_CLAMP_NOT_TESTABLE} ({PP.WHY_LINE_BELOW_NOISE})")
    assert lad.c13_open in FL.lift_note(lad)


def test_a_line_at_the_gate_refutes_as_before():
    lad = _lad(_ledger(_snr0_for(10.0)), _cfg())
    assert lad.veto == "its 13C line reads ~C3 for C8" and lad.c13_open is None
    assert not lad.lift
    assert "does not lift the refusal: its 13C line reads ~C3 for C8" in FL.veto_note(lad)


def test_the_gate_reads_the_files_response():
    # a response of 0.5 at every S/N halves the predicted line: S/N 15 by the share alone is 7.5, not testable.
    # The response also corrects the count read (iso_response.contradicts): a line at ~C1.5 (over the floor) still contradicts C8
    resp = {"x": [0.0, 1.0, 2.0, 3.0], "y": [0.5, 0.5, 0.5, 0.5]}
    led = _ledger(_snr0_for(15.0), c13_carbons=1.5)
    assert _lad(led, _cfg()).veto is not None
    lad = _lad(led, _cfg(iso_response_fit=resp))
    assert lad.veto is None and "predicted 13C S/N 7.5 < 10" in lad.c13_open


def test_an_agreeing_line_leaves_nothing_to_record():
    lad = _lad(_ledger(_snr0_for(5.0), c13_carbons=8), _cfg())
    assert lad.veto is None and lad.c13_open is None and lad.full


@pytest.mark.parametrize("cfg_kw", [dict(cls="tof"), dict(cls=None), dict(trace_sample=True),
                                    dict(audit_min_snr13=None)],
                         ids=["tof", "unknown-class", "trace-sample", "knob-none"])
def test_the_veto_stays_ungated_off_the_orbitrap_gate(cfg_kw):
    lad = _lad(_ledger(_snr0_for(2.0)), _cfg(**cfg_kw))
    assert lad.veto is not None and "13C line reads" in lad.veto and lad.c13_open is None
    assert not lad.lift


def test_a_row_without_an_snr_keeps_the_veto():
    lad = _lad(_ledger(None), _cfg())
    assert lad.veto is not None and lad.c13_open is None


def test_a_raised_knob_moves_the_gate():
    led = _ledger(_snr0_for(12.0))
    assert _lad(led, _cfg()).veto is not None
    lad = _lad(led, _cfg(audit_min_snr13=15.0))
    assert lad.veto is None and "predicted 13C S/N 12.0 < 15" in lad.c13_open


def test_the_demote_writes_the_record_on_a_lifted_row():
    led = _ledger(_snr0_for(6.0))
    T.apply_tiers(led, cfg=_cfg())
    CL.demote_unconfirmed_fluorine(led, cfg=_cfg(), log=lambda *a: None)
    r = led.loc[led["peak_id"] == ROW].iloc[0]
    assert not bool(r["below_assignability"])
    assert "does not lift the refusal" not in str(r["commentary"])
    assert "13C clamp not testable (line_below_noise): predicted 13C S/N 6.0 < 10" in str(r["commentary"])


def test_the_demote_refuses_a_testable_line_as_before():
    led = _ledger(_snr0_for(10.0))
    T.apply_tiers(led, cfg=_cfg())
    CL.demote_unconfirmed_fluorine(led, cfg=_cfg(), log=lambda *a: None)
    r = led.loc[led["peak_id"] == ROW].iloc[0]
    assert bool(r["below_assignability"])
    assert "does not lift the refusal: its 13C line reads ~C3 for C8" in str(r["commentary"])
    assert PP.C13_CLAMP_NOT_TESTABLE not in str(r["commentary"])
