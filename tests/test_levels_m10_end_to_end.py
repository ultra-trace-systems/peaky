"""The level gradient step 3 (M10) end to end: a synthetic Orbitrap source whose stamped batch time series carries the
server S/N and the ion formula, levelled through `evidence.level_source`. The level fixtures' series cut carries no
server S/N, so no golden exercises this path; this test pins the fact, the band that judged it and the honest
label and carbon range on a few spectra: one pair with a bright 13C line that reads right, one with
a dim 13C line that reads low.

Synthetic, offline."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import isoseries as IS
from peaky.assignment.levels import source as SRC
from peaky.chem import chemistry as C
from tests.test_levels_tof import ORBI, _summary
from tests.test_levels_tof_facts import _ion, _ledger

AD = "[M-H]-"
P13 = 0.0107 / 0.9893          # one 13C substitution per carbon, relative to the all-12C ion
D13 = 1.003355
DIM = "C6H10O4"                # its 13C line reads 0.40 of the prediction: below every band
SPECTRA = 6


def _ts(neutrals, q_dim=0.40, sn=3000.0, seed=5):
    """The stamped series: per spectrum each pair's M0 (server S/N ``sn``) and its 13C line (0.92 of the
    prediction, ``q_dim`` for DIM), plus two scan-edge peaks."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in neutrals:
        ion = _ion(n, AD)
        mz = C.ion_mz(n, AD)
        nc = C.parse_formula(ion)["C"]
        q = q_dim if n == DIM else 0.92
        for j in range(SPECTRA):
            H = float(np.exp(10 + rng.normal(0, 0.3)))
            rows.append(dict(sample_item_id=f"s{j}", mz=mz, height=H, signal_to_noise=sn, role="M0",
                             neutral_formula=n, adduct=AD, ion_formula=ion))
            rows.append(dict(sample_item_id=f"s{j}", mz=mz + D13, height=q * H * nc * P13, signal_to_noise=np.nan,
                             role="iso_child", neutral_formula=None, adduct=None, ion_formula=ion))
    for j in range(SPECTRA):
        for m in (50.0, 600.0):
            rows.append(dict(sample_item_id=f"s{j}", mz=m, height=50.0, signal_to_noise=1.0, role="unassigned",
                             neutral_formula=None, adduct=None, ion_formula=None))
    return pd.DataFrame(rows)


def _pooled(note: str) -> float:
    return float(re.search(r"pooled ([0-9.]+) over", note).group(1))


def _level(neutrals, ts):
    # 2x the file gate in the per-file ledger: no 13C line there, so the vote has nothing -- only the series reads it
    src = EV.source_from_frames({"f1": _ledger([(n, AD) for n in neutrals], None, 0.0, 2e3)},
                                run_inputs=SRC.RunInputs(summary=_summary(ORBI), ts=ts), mode="adapted")
    return EV.level_source(src).set_index(["neutral_formula", "adduct"])


MANY = [f"C{k}H{2 * k - 2}O4" for k in range(3, 20)]        # 17 pairs: an own band (>= 15 readings)
FEW = MANY[:5]                                              # 5 pairs: no own band, the fixed band


def test_an_own_bin_band_reads_the_13c_fact_and_its_carbon_range():
    out = _level(MANY, _ts(MANY))
    r = out.loc[("C10H18O4", AD)]
    assert r.evidence_level == "4a" and r.c13_band_source == IS.SRC_BIN
    assert r.committed_matched == "C" and r.committed_matched_lines == "13C"
    # the band (0.83-0.97) is narrow, but the reading admits 11 C beside 10: the count is not resolved (words only)
    assert r.committed_c13_test.startswith("13C line in band (count not resolved): pooled ")
    assert _pooled(r.committed_c13_test) == pytest.approx(0.92, abs=0.03)
    assert "own bin 30-inf, n=17" in r.committed_c13_test        # every committed reading with R > 0, the dim one too
    assert r.committed_c13_test.endswith("; carbon range admitted 10-11 (formula 10)")
    assert r.c13_c_range == "10-11" and r.committed_c13_c_range == "10-11"
    assert r.fact_kind == "ion: 13C line in band (count not resolved)" and r.fact_family == "ion"
    assert str(r.c13_c_resolved) == "False" and str(r.committed_c13_c_resolved) == "False"
    assert r.positive_fact == "ion: own in-band isotope line(s) 13C line in band (count not resolved) (C of the neutral)"
    assert r.evidence.startswith("4a (ion confirmed by a measured line, split by exclusion) · ")
    assert r.rung_facts == "4a: own isotope line"
    d = out.loc[(DIM, AD)]
    assert d.evidence_level == "4b" and d.positive_fact == "" and d.fact_kind == "" and d.c13_c_resolved == ""
    assert d.fact_family == "" and d.c13_c_range == ""
    assert d.committed_c13_test.startswith("no 13C fact: below band, pooled 0.3")
    assert d.c13_band_source == IS.SRC_BIN and d.committed_c13_c_resolved == ""


def test_the_fixed_band_keeps_the_4a_fact_and_labels_it_count_not_resolved():
    out = _level(FEW, _ts(FEW))
    r = out.loc[("C5H8O4", AD)]
    assert r.evidence_level == "4a" and r.c13_band_source == IS.SRC_FIXED     # the level is unchanged
    assert r.committed_matched_lines == "13C"                                 # the line label stays the data's
    assert r.committed_c13_test.startswith("13C line in band (count not resolved): pooled ")
    assert _pooled(r.committed_c13_test) == pytest.approx(0.92, abs=0.03) and "fixed 0.5-2x" in r.committed_c13_test
    assert r.fact_kind == "ion: 13C line in band (count not resolved)" and str(r.c13_c_resolved) == "False"
    assert r.c13_c_range == "3-9"
    assert r.positive_fact == "ion: own in-band isotope line(s) 13C line in band (count not resolved) (C of the neutral)"
    assert "own lines in band: 13C line in band (count not resolved)" in r.evidence
    assert "positive fact: ion: own in-band isotope line(s) 13C line in band (count not resolved)" in r.evidence
    d = out.loc[(DIM, AD)]
    assert d.evidence_level == "4b" and d.committed_c13_test.startswith("no 13C fact: below band, pooled 0.3")


def test_without_the_server_s_n_the_series_test_is_off():
    ts = _ts(FEW).drop(columns=["signal_to_noise"])
    out = _level(FEW, ts)
    assert not out["c13_band_source"].astype(str).str.startswith("m10").any()
    assert (out["c13_c_resolved"] == "").all() and (out["c13_c_range"] == "").all()


@pytest.mark.parametrize("sn,testable", [(3000.0, True), (1.0, False)])
def test_only_spectra_at_predicted_s_n_10_feed_the_fact(sn, testable):
    out = _level(FEW, _ts(FEW, sn=sn))
    r = out.loc[("C5H8O4", AD)]
    if testable:
        assert r.committed_c13_test.startswith("13C line in band (count not resolved): ")
    else:
        assert r.committed_c13_test.startswith("no 13C fact: no file at predicted S/N >= 10")
        assert r.fact_kind == "" and r.c13_c_resolved == "" and r.c13_c_range == ""
