"""Where the TOF isotope scoring (assignment/tof_m1.py) meets the TOF error model (assignment/tof_error.py) and the
self-calibrated axis (batch/tofselfcal.py) meets the strict small-acid band (chem.contexts.run_profile): one reading
of a TOF M+1 line and one formula space on both sides of each seam. Every behaviour stays gated on the TOF class;
the Orbitrap / unknown paths are checked unchanged next to each. Synthetic, offline."""
import numpy as np
import pandas as pd
import pytest
from mascope_tools.composition import PatternScoring

from peaky.assignment import ledger as L
from peaky.assignment import passes as P
from peaky.assignment import tof_m1 as TM
from peaky.batch import assign_batch as AB
from peaky.batch import tofselfcal as SC
from peaky.chem import contexts as X
from peaky.chem.resolution import Resolution
from peaky.io.local_scoring import score_candidates_local

TOF = Resolution(coef=1 / 10000, exponent=1.0, offset=0.0).as_dict()
MZ0, ION, NEUTRAL = 310.0780, "C10H16NO10-", "C10H16O7"
#: a TOF error model as a batch measures it (assignment.tof_error.build's keys)
ERR = {"k": 16.0, "s_ion": 1.0, "first": 50.0, "last": 400.0, "growth": 0.03, "cap": 2.0, "z_accept": 2.0}
NARROW = PatternScoring(sigma_ppm=1.0, mu_ppm=0.0, mz_tolerance_ppm=15.0)


# --------------------------------------------------------------------------- the scorer: minor lines x error model
def _spectrum(h0, *, m0_ppm=0.0, m1_mda=0.0, snr=None):
    pred1 = TM.m1_ratio(ION)
    rows = [(MZ0 * (1 + m0_ppm * 1e-6), h0), (MZ0 + TM.D13C + m1_mda * 1e-3, h0 * pred1),
            (MZ0 + 2.0042449, h0 * 0.0205)] + [(250.0 + k, 5.0) for k in range(5)]
    df = pd.DataFrame(rows, columns=["mz", "height"])
    df["peak_id"] = [f"p{i}" for i in range(len(df))]
    df["signal_to_noise"] = (df["height"] / np.sqrt(df["height"] + 1.0)) if snr is None else float(snr)
    return df


def _score(df, *, lines=True, err=None):
    rec = {"resolution": TOF, "edge": 1.0, "m1": None} if lines else None
    out = score_candidates_local(df, [NEUTRAL], ["[M+NO3]-"], scoring=NARROW, tof_lines=rec, tof_error=err)
    return float(out["ion_score"].iloc[0]), out


def test_with_both_records_a_minor_line_s_centroid_still_never_feeds_the_mass_term():
    on, _ = _score(_spectrum(3000.0, snr=40.0), err=ERR)
    off, _ = _score(_spectrum(3000.0, m1_mda=4.0, snr=40.0), err=ERR)
    assert off == pytest.approx(on, abs=1e-9)


def test_with_both_records_the_error_model_widens_the_ion_s_own_line():
    shifted = _spectrum(3000.0, m0_ppm=2.5, snr=40.0)
    narrow, _ = _score(shifted)
    wide, rows = _score(shifted, err=ERR)
    assert wide > narrow + 0.05
    assert rows.loc[rows["is_base"], "sample_peak_snr"].iloc[0] == 40.0
    # the error model alone (no minor-line record) widens it the same way: the two records compose
    alone, _ = _score(shifted, lines=False, err=ERR)
    assert alone > _score(shifted, lines=False)[0]


# --------------------------------------------------------------------------- the 13C-line guard x the M+1 model
def _guard_ledger(ratio_of_share, h0=200.0):
    """One committed M0 and an unexplained peak at its 13C position reading `ratio_of_share` x the full +1 share."""
    df = pd.DataFrame({"mz": [MZ0, MZ0 + TM.D13C], "height": [h0, h0 * TM.m1_ratio(ION) * ratio_of_share],
                       "peak_id": ["a", "b"], "signal_to_noise": [30.0, 5.0]})
    led = L.new_ledger(df)
    L.commit_assignment(led, "a", neutral_formula=NEUTRAL, adduct="[M+NO3]-", ion_formula=ION, ion_score=0.9,
                        ppm_error=0.1, pass_no=1, method="test", confidence="Good", commentary="t")
    return led


def _cfg(klass):
    cfg = P.PassConfig()
    cfg.instrument_class = klass
    cfg.noise_edge_cps = 1.0
    return cfg


def test_a_dim_tof_m1_within_the_model_s_ceiling_is_the_parent_s_line_for_the_error_model_s_guard():
    led = _guard_ledger(5.0)          # a dim TOF M+1 at 5x its share: inside the prior's dim ceiling
    mz, h = float(led.loc[led["peak_id"] == "b", "mz"].iloc[0]), float(led.loc[led["peak_id"] == "b", "height"].iloc[0])
    assert P.iso_line_of_committed(led, mz, h, exclude="b", cfg=_cfg("tof"))
    # off a TOF (and without a cfg) the guard reads the classic 13C share and band, as before
    assert not P.iso_line_of_committed(led, mz, h, exclude="b", cfg=_cfg("orbitrap"))
    assert not P.iso_line_of_committed(led, mz, h, exclude="b", cfg=_cfg(None))
    assert not P.iso_line_of_committed(led, mz, h, exclude="b")
    # a reading far above any ceiling is another species on every path
    far = _guard_ledger(40.0)
    h2 = float(far.loc[far["peak_id"] == "b", "height"].iloc[0])
    assert not P.iso_line_of_committed(far, mz, h2, exclude="b", cfg=_cfg("tof"))


# --------------------------------------------------------------------------- the self-calibration x the small-acid band
def test_the_self_calibration_enumerates_the_run_profile_of_a_tof_file():
    prof = AB._axis_context("clean-chamber", lambda *a: None, reagent_profile="NO3",
                            adducts=["[M+NO3]-", "[M-H]-"])
    assert prof.small_acid_band and prof.small_acid_band_strict and not prof.nox_skeleton
    # the named context without a reagent, as before
    assert not AB._axis_context("clean-chamber", lambda *a: None).small_acid_band


def _has(sp, c, h, o, **het):
    m = (sp["C"] == c) & (sp["H"] == h) & (sp["O"] == o)
    for el in ("N", "S", "Si", "Cl", "Br"):
        m &= sp[el] == het.get(el, 0)
    return bool(m.any())


def test_the_band_s_acids_are_competitors_never_calibrants():
    run = AB._axis_context("clean-chamber", lambda *a: None, reagent_profile="NO3", adducts=["[M+NO3]-", "[M-H]-"])
    named = X.as_profile("clean-chamber")
    loose, strict = SC.space(run, 400, loose=True), SC.space(run, 400, loose=False)
    for f in ((3, 2, 4), (4, 2, 6), (4, 2, 8), (3, 2, 6)):       # DBE/C 1: outside the widened windows alone
        assert _has(loose, *f) and not _has(strict, *f)
        assert not _has(SC.space(named, 400, loose=True), *f)
    # the strict band admits no heteroatom: every competitor it adds is a C3-C4 CHO neutral
    base = SC.space(named, 400, loose=True)
    key = lambda sp: set(zip(*(sp[e].tolist() for e in SC.NEUTRAL_ELS)))
    added = key(loose) - key(base)
    els = list(SC.NEUTRAL_ELS)
    assert added and all(f[els.index("C")] in (3, 4) and not any(f[els.index(e)] for e in ("N", "S", "Si", "Cl", "Br"))
                         for f in added)
    # the strict set is the named context's: the band adds no calibrant
    s_named = SC.space(named, 400, loose=False)
    assert len(strict["M"]) == len(s_named["M"])
