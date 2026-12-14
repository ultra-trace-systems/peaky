"""The single-spectrum form of the isotope checks (batch/isosingle.py, switch PEAKY_ISO_SINGLE).

Rule C needs 8 spectra, REQ 3, the level stage's line test (a) 3 files: a run of one file gets no isotope
evidence however bright its lines. With the switch on, the same checks are run on each spectrum where the line
is bright (rule C: at its own gate; a heavy line or a missing 13C line: predicted S/N >= LINE_SNR_MIN), every
such spectrum must agree, and a row the several-spectra form tests keeps exactly its result. A contradiction
(rule C contradict, REQ absent, the committed reading's own line absent) acts only with the lowering
sub-option (PEAKY_ISO_SINGLE=lower). Synthetic spectra only.

Run: pytest tests/test_iso_single.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import source as SRC
from peaky.assignment.levels import space as SP
from peaky.batch import iso_checks as IC
from peaky.batch import isosingle as ISG
from peaky.chem import chemistry as C
from tests.test_iso_checks import (D81, FILL, H, ORBI, REFS, SCALE_O, _c13, _filler, _get, _ion, _measure, _row,
                                   _series)
from tests.test_levels_lines import CL, CLA, PH, PHA, _ctx, _edges, _obs, _own_lines, _t

X = "C12H20O4"
Y = "C6H9BrO3"


@pytest.fixture
def switch(monkeypatch):
    def set_(v):
        if v is None:
            monkeypatch.delenv(ISG.ENV, raising=False)
        else:
            monkeypatch.setenv(ISG.ENV, v)
    set_(None)
    return set_


def _few(build, n, snr_x=3.0):
    """n spectra (each: the noise filler + `build(i)`), with the server S/N = height / noise x snr_x."""
    rows = []
    for i in range(n):
        rows += _filler(i)
        rows += build(i)
    ts = pd.DataFrame(rows)
    ts["signal_to_noise"] = ts["height"] / FILL * snr_x
    return ts


def _br(i, *, h=1e4, present=True):
    rows = _c13(i, Y, H, h=h)
    mz, h0 = rows[0]["mz"], rows[0]["height"]
    if present:
        rows.append(_row(i, mz + D81, 0.9728 * h0, role="iso_child", label="81Br"))
    return rows


# --------------------------------------------------------------------------- the switch
def test_the_switch_reads_off_on_and_lower():
    assert ISG.mode({}) == ISG.MODE_OFF and not ISG.enabled({})
    for v in ("", "0", "off", "OFF", "false"):
        assert ISG.mode({ISG.ENV: v}) == ISG.MODE_OFF
    for v in ("1", "on", "true"):
        assert ISG.enabled({ISG.ENV: v}) and not ISG.lowering({ISG.ENV: v})
    assert ISG.enabled({ISG.ENV: "lower"}) and ISG.lowering({ISG.ENV: "lower"})
    with pytest.raises(ValueError):
        ISG.mode({ISG.ENV: "maybe"})


def test_response_sigma_reads_the_fit_or_the_default():
    assert ISG.response_sigma(None, 2.0) == ISG.SIGMA_RESP_DEFAULT
    flat = dict(x=[1.0, 3.0], y=[1.0, 1.0], lo=[1.0, 1.0])
    assert ISG.response_sigma(flat, 2.0) == ISG.SIGMA_RESP_FLOOR
    wide = dict(x=[1.0, 3.0], y=[0.9, 0.9], lo=[0.5, 0.5])
    assert ISG.response_sigma(wide, 2.0) == pytest.approx(np.log(0.9 / 0.5) / 0.8416, rel=1e-3)
    st = [dict(sample_id="s000", iso_response=dict(fit=wide)), dict(sample_id="s001", iso_response={}), "x"]
    assert ISG.responses_of(st) == {"s000": wide}


# --------------------------------------------------------------------------- rule C
def test_rule_c_single_spectrum_agrees_and_contradicts(switch):
    for c, verdict in ((None, "agree"), (6.0, "contradict")):
        ts = _few(lambda i: _c13(i, X, H, c=c), 1)
        switch(None)
        off = _get(_measure(ts, [(X, H)]), "C", X)
        assert off["verdict"] == "untestable" and off["n_used"] == 1 and "needs 8" in off["note"]
        switch("1")
        r = _get(_measure(ts, [(X, H)]), "C", X)
        assert r["verdict"] == verdict and not r["veto"], r.to_dict()
        assert r["note"].startswith(ISG.MARK) and r["n_used"] == 1
        assert r["c_area"] == pytest.approx(12.0 if c is None else 6.0, abs=0.3)
        if verdict == "contradict":
            assert ISG.NOT_APPLIED in r["note"]
            switch("lower")
            r = _get(_measure(ts, [(X, H)]), "C", X)
            assert r["verdict"] == "contradict" and r["veto"] and ISG.NOT_APPLIED not in r["note"]


def test_rule_c_single_spectra_must_all_agree(switch):
    switch("lower")
    ts = _few(lambda i: _c13(i, X, H, c=6.0 if i == 0 else None), 3)
    r = _get(_measure(ts, [(X, H)]), "C", X)
    assert r["verdict"] == "untestable" and not r["veto"] and "the spectra disagree" in r["note"]
    ts = _few(lambda i: _c13(i, X, H, c=6.0), 3)
    assert _get(_measure(ts, [(X, H)]), "C", X)["verdict"] == "contradict"


def test_rule_c_single_a_missing_13c_line_counts_only_far_above_the_floor(switch):
    switch("lower")

    def no_line(i, h):
        return _c13(i, X, H, h=h)[:1]
    # 13C predicted at S/N = h / FILL x 3 x 12 x R13C: 1e3 -> 39 (no claim), 1e4 -> 389 (0 C contradicts)
    r = _get(_measure(_few(lambda i: no_line(i, 1e3), 1), [(X, H)]), "C", X)
    assert r["verdict"] == "untestable" and "predicted under S/N 100" in r["note"]
    r = _get(_measure(_few(lambda i: no_line(i, 1e4), 1), [(X, H)]), "C", X)
    assert r["verdict"] == "contradict" and r["veto"] and r["c_area"] == pytest.approx(0.0, abs=1e-9)


def test_rule_c_noise_widens_the_tolerance(switch):
    """sigma_C = nC x hypot(1 / line S/N, sigma_resp): a 13C line at S/N ~11 (just over rule C's gate) adds
    ~1.1 C of noise, so a 12-carbon formula read at 7.4 C is no contradiction there (tol 3 sigma = 4.9) but is
    one at line S/N ~580 (tol max(2.5, 0.35 nC) = 4.2)."""
    switch("1")
    for snr_x, verdict in ((0.0055, "agree"), (3.0, "contradict")):
        ts = _few(lambda i: _c13(i, X, H, c=7.2), 1, snr_x=snr_x)
        r = _get(_measure(ts, [(X, H)]), "C", X)
        assert r["verdict"] == verdict, (snr_x, r["note"])


def test_rule_c_rows_the_eight_spectra_form_tests_are_unchanged(switch):
    pairs = [(n, H) for n in REFS] + [(X, H)]
    ts = _series(lambda i: [r for n in REFS for r in _c13(i, n, H)] + _c13(i, X, H, c=6.0))
    ts["signal_to_noise"] = ts["height"] / FILL * 3.0
    switch(None)
    off = _measure(ts, pairs)
    for v in ("1", "lower"):
        switch(v)
        pd.testing.assert_frame_equal(_measure(ts, pairs), off)


def test_rule_c_single_agree_is_a_batch_13c_fact_only_with_the_switch(switch):
    switch("1")
    r = _get(_measure(_few(lambda i: _c13(i, X, H), 1), [(X, H)]), "C", X).to_dict()
    assert r["verdict"] == "agree"
    txt = SRC.batch_c13_text(r)
    assert txt.endswith(f"{ISG.MARK})") and "1 spectra" in txt
    switch(None)
    assert SRC.batch_c13_text(r) == ""


# --------------------------------------------------------------------------- REQ
def test_req_single_spectrum_absent_and_present(switch):
    for present, verdict in ((False, "absent"), (True, "present")):
        ts = _few(lambda i: _br(i, present=present), 1)
        switch(None)
        off = _get(_measure(ts, [(Y, H)]), "REQ", Y)
        assert off["verdict"] == "untestable" and "needs 3" in off["note"]
        switch("1")
        r = _get(_measure(ts, [(Y, H)]), "REQ", Y)
        assert r["verdict"] == verdict and not r["veto"] and r["note"].startswith(ISG.MARK), r.to_dict()
        assert (r["n_used"], r["n_present"]) == (1, int(present))
        if not present:
            assert ISG.NOT_APPLIED in r["note"]
            switch("lower")
            r = _get(_measure(ts, [(Y, H)]), "REQ", Y)
            assert r["verdict"] == "absent" and r["veto"]
            assert IC.signature_vetoes(_measure(ts, [(Y, H)])) == {(Y, H): r["note"]}


def test_req_single_needs_the_line_far_above_the_noise(switch):
    switch("lower")
    # 81Br at 0.97 x an M0 of S/N 3 x 1e3 / 10 = 300 is predicted at S/N ~290; at h = 200: ~58 (< 100)
    r = _get(_measure(_few(lambda i: _br(i, h=200.0, present=False), 1), [(Y, H)]), "REQ", Y)
    assert r["verdict"] == "untestable" and not r["veto"]
    r = _get(_measure(_few(lambda i: _br(i, h=1e3, present=False), 1), [(Y, H)]), "REQ", Y)
    assert r["verdict"] == "absent" and r["veto"]
    # two bright spectra: the line in one, not the other -> no claim
    r = _get(_measure(_few(lambda i: _br(i, present=i == 0), 2), [(Y, H)]), "REQ", Y)
    assert r["verdict"] == "untestable" and not r["veto"]


def test_req_rows_the_three_spectra_form_tests_are_unchanged(switch):
    ts = _few(lambda i: _br(i, present=i < 1), 5)
    switch(None)
    off = _measure(ts, [(Y, H)])
    assert _get(off, "REQ", Y)["verdict"] == "absent"
    switch("1")
    on = _measure(ts, [(Y, H)])
    req = off["check"] == "REQ"            # (its rule-C row, 5 spectra, takes the single form)
    pd.testing.assert_frame_equal(on[req], off[req])
    assert _get(on, "C", Y)["note"].startswith(ISG.MARK)


# --------------------------------------------------------------------------- the level stage's test (a)
def _pair_cands(rows, snr, sids=("a",)):
    m0 = C.ion_mz(CL, CLA)
    ctx = _ctx({s: _t(rows + _edges()) for s in sids})
    fw = ctx.fwhm(m0)
    J = dict(name=f"{PH} {PHA}", neutral=PH, adduct=PHA, counts=SP.ion_counts_of(PH, PHA), kind="committed",
             lines=ctx.lines(SP.ion_counts_of(PH, PHA), fw, 0.0))
    K = dict(name=f"{CL} {CLA}", neutral=CL, adduct=CLA, counts=SP.ion_counts_of(CL, CLA), kind="mass",
             lines=ctx.lines(SP.ion_counts_of(CL, CLA), fw, 0.0))
    obs = [dict(o, snr=snr) for o in _obs(m0, sids=sids)]
    pair = dict(key=(PH, PHA), pairkey=f"{PH}|{PHA}", obs=obs, own_pk=set())
    return ctx, pair, J, K


def test_levels_single_file_excludes_a_competitor_whose_heavy_line_is_missing(switch):
    _m0, rows = _own_lines(PH, PHA)          # the committed chlorine-free reading's lines; no 37Cl line anywhere
    ctx, pair, J, K = _pair_cands(rows, snr=3000.0)        # K's 37Cl predicted at S/N ~960
    switch(None)
    LN.q1_isotopes(ctx, pair, [J, K], 3)
    assert not K["contradicted"] and "a1" not in K
    switch("1")
    LN.q1_isotopes(ctx, pair, [J, K], 3)
    assert K["contradicted"] and K["a"] == []
    assert K["a1"] == [f"{ISG.MARK}: 37Cl (0.32x) absent in 1/1 files at predicted S/N >= 100 (lowest 960)"]
    # predicted under the gate: no claim
    ctx, pair, J, K = _pair_cands(rows, snr=200.0)         # 37Cl predicted at S/N ~64
    LN.q1_isotopes(ctx, pair, [J, K], 3)
    assert K["a1"] == [] and not K["contradicted"]


def test_levels_single_file_line_in_band_keeps_the_competitor_and_says_so(switch):
    switch("1")
    _m0, rows = _own_lines(CL, CLA)
    ctx, pair, J, K = _pair_cands(rows, snr=3000.0)
    LN.q1_isotopes(ctx, pair, [J, K], 3)
    assert K["a1"] == [] and any(s.startswith(f"{ISG.MARK}: 37Cl (0.32x) in band in 1/1") for s in K["stay1"])


def test_levels_single_file_committed_line_refutes_only_with_lowering(switch):
    _m0, rows = _own_lines(CL, CLA, skip=("37Cl",))
    m0 = C.ion_mz(CL, CLA)
    for v, bad in (("1", False), ("lower", True)):
        switch(v)
        ctx = _ctx({"a": _t(rows + _edges())})
        K = dict(name=f"{CL} {CLA}", neutral=CL, adduct=CLA, counts=SP.ion_counts_of(CL, CLA), kind="committed",
                 lines=ctx.lines(SP.ion_counts_of(CL, CLA), ctx.fwhm(m0), 0.0))
        pair = dict(key=(CL, CLA), pairkey=f"{CL}|{CLA}", obs=[dict(o, snr=3000.0) for o in _obs(m0, sids=("a",))],
                    own_pk=set())
        LN.q1_isotopes(ctx, pair, [K], 3)
        assert K["contradicted"] == bad and bool(K["a1"]) == bad


def test_levels_lines_the_three_file_form_tests_keep_their_result(switch):
    _m0, rows = _own_lines(PH, PHA)
    ctx, pair, J, K = _pair_cands(rows, snr=3000.0, sids=("a", "b", "c"))
    switch(None)
    LN.q1_isotopes(ctx, pair, [J, K], 3)
    off = (list(K["a"]), K["contradicted"])
    assert "37Cl (0.32x) absent in 3/3 files" in off[0]
    ctx, pair, J, K = _pair_cands(rows, snr=3000.0, sids=("a", "b", "c"))
    switch("lower")
    LN.q1_isotopes(ctx, pair, [J, K], 3)
    assert (K["a"], K["contradicted"]) == off and K["a1"] == []


def test_levels_single_carbon_count_excludes_competitors_never_the_committed_reading(switch):
    from peaky.assignment.levels import context as CX
    tab = pd.DataFrame([dict(check="C", neutral_formula=X, adduct=H, verdict=v, c_area=c, se_area=0.3, n_used=1,
                             note=f"{ISG.MARK}: ...") for v, c in (("agree", 12.1),)]
                       + [dict(check="C", neutral_formula="C9H14O4", adduct=H, verdict="contradict", c_area=5.0,
                               se_area=0.3, n_used=1, note=f"{ISG.MARK}: ...")])
    for v, keys in ((None, set()), ("1", {(X, H)}), ("lower", {(X, H), ("C9H14O4", H)})):
        switch(v)
        out = {}
        CX._single_counts(out, tab)
        assert set(out) == keys, v
    switch("1")
    ctx = type("Ctx", (), {"c13": {(X, H): dict(c=12.1, se=0.3, n=1, src=f"rule C {ISG.MARK}, 1 spectra")}})()
    assert LN.carbon_test(ctx, (X, H), {"C": 6, "H": 9, "O": 4})[0] == "contradicts"     # a C6 competitor
    assert LN._single_count_held(ctx, (X, H))
    switch("lower")
    assert LN._single_count_held(ctx, (X, H))       # the committed reading: only the rule-C veto refutes it


def test_levels_single_carbon_count_excludes_a_competitor_only_at_the_single_tolerance(switch):
    """A competitor is excluded on a single-spectrum count only outside the single form's own tolerance
    (isosingle.c13_tol: max(2.5, 0.35 nC, 3 sigma)), not at test (c)'s tighter max(1.5, 0.25 nC, 3 se)."""
    switch("1")
    for cobs, inside, outside in ((8.1, 12, 18), (7.0, 10, 16)):
        single = type("Ctx", (), {"c13": {(X, H): dict(c=cobs, se=0.3, n=1, src=f"rule C {ISG.MARK}, 1 spectra")}})()
        v, txt = LN.carbon_test(single, (X, H), {"C": inside, "H": 9, "O": 4})
        assert v == "agrees", (cobs, inside, txt)
        v, txt = LN.carbon_test(single, (X, H), {"C": outside, "H": 9, "O": 4})
        assert v == "contradicts", (cobs, outside)
        assert f"tol {ISG.c13_tol(outside, 0.3):.1f}" in txt
        # a several-spectra count keeps test (c)'s own tolerance: the same reading excludes the near competitor
        several = type("Ctx", (), {"c13": {(X, H): dict(c=cobs, se=0.3, n=9, src="per-file 13C, 9 files")}})()
        assert LN.carbon_test(several, (X, H), {"C": inside, "H": 9, "O": 4})[0] == "contradicts"


def _single_a_recs(sids=("a",)):
    """A pair seen in one (or two) files whose competitor K's 37Cl line is predicted at S/N ~960 with nothing
    there: K's records."""
    _m0, rows = _own_lines(PH, PHA)
    ctx, pair, J, K = _pair_cands(rows, snr=3000.0, sids=sids)
    K["recs"] = LN.eval_candidate(ctx, K, pair["obs"], pair["pairkey"], pair=pair)
    return ctx, pair, K


def test_levels_single_a_counts_a_file_only_above_its_detection_gate(switch):
    switch("1")
    ctx, pair, K = _single_a_recs()
    bad, _stay = LN.single_spectrum_a(ctx, K, pair["obs"], 3)
    assert bad and "37Cl" in bad[0]
    # the same line under det_x x the file's height gate (bright by S/N, not by the gate): no claim
    r = next(r for r in K["recs"] if r["L"]["label"] == "37Cl")
    exp_h = r["per"][0][2]
    ctx.gates = {k: 2.0 * exp_h / r["L"].get("det_x", LN.DET_X) for k in ctx.gates}
    assert LN.single_spectrum_a(ctx, K, pair["obs"], 3) == ([], [])


@pytest.mark.parametrize("state", ["offscan", "shadowed"])
def test_levels_single_a_never_counts_an_offscan_or_shadowed_file(switch, state):
    """Two files, the line absent in the first and off the scan (or shadowed) in the second: the second makes no
    claim, so the line is absent in 1 of 1 files (counted, the second file's 'present' state would make the
    files disagree)."""
    switch("1")
    ctx, pair, K = _single_a_recs(sids=("a", "b"))
    r = next(r for r in K["recs"] if r["L"]["label"] == "37Cl")
    assert [p[0] for p in r["per"]] == ["absent", "absent"]
    assert "absent in 2/2 files" in LN.single_spectrum_a(ctx, K, pair["obs"], 3)[0][0]
    r["per"] = [r["per"][0], (state, *r["per"][1][1:])]
    bad, stay = LN.single_spectrum_a(ctx, K, pair["obs"], 3)
    assert len(bad) == 1 and "absent in 1/1 files" in bad[0] and stay == []


def test_c13_verdict_contradicts_only_in_one_direction():
    hi = dict(verdict="contradict", sign=1, why="")
    lo = dict(verdict="contradict", sign=-1, why="")
    ok = dict(verdict="agree", sign=0, why="")
    assert ISG.c13_verdict([hi, dict(hi)]) == ("contradict", "")
    assert ISG.c13_verdict([lo, dict(lo)]) == ("contradict", "")
    assert ISG.c13_verdict([hi, lo]) == ("untestable", "the spectra disagree")
    assert ISG.c13_verdict([hi, ok])[0] == "untestable"


def test_c13_tolerance_floors():
    """The single-spectrum tolerance max(2.5, 0.35 nC, 3 sigma): the absolute floor binds a small formula at
    high S/N, the relative one a large formula."""
    assert ISG.c13_tol(4, 0.1) == pytest.approx(2.5)
    assert ISG.c13_tol(20, 0.1) == pytest.approx(7.0)
    assert ISG.c13_tol(4, 1.0) == pytest.approx(3.0)
    # through one spectrum: C4 read as C6 at high S/N agrees (2 < 2.5)
    from peaky.assignment import iso_response as IR
    h0 = 1e6
    r = ISG.c13_spectrum(n_c=4, h0=h0, h1=h0 * 6 * IR.R13C_RAW, a0=h0, a1=h0 * 6 * IR.R13C_RAW, snr0=1e5)
    assert r["tol"] == pytest.approx(2.5, abs=0.05) and r["verdict"] == "agree", r


def test_c13_too_many_carbons_on_an_occupied_slot_is_untestable():
    from peaky.assignment import iso_response as IR
    h0 = 1e6
    kw = dict(n_c=4, h0=h0, h1=h0 * 12 * IR.R13C_RAW, a0=h0, a1=h0 * 12 * IR.R13C_RAW, snr0=1e5)
    assert ISG.c13_spectrum(**kw)["verdict"] == "contradict"
    r = ISG.c13_spectrum(**kw, occupied=True)
    assert r["verdict"] == "untestable" and "another pair's line" in r["why"]
    # too few carbons on an occupied slot still contradicts (the other line can only add height)
    kw.update(h1=h0 * 0.5 * IR.R13C_RAW, a1=h0 * 0.5 * IR.R13C_RAW)
    assert ISG.c13_spectrum(**kw, occupied=True)["verdict"] == "contradict"
