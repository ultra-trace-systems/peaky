"""The 13C own-line vote (levels.lines.matched_elements over eval_candidate's n_test_x / n_ok_x):
on an Orbitrap a file where the C-only line (13C, 2x13C) is missing counts against the match only where
that line is predicted at S/N >= DET_SNR (10, the 13C clamp's gate PassConfig.audit_min_snr13); a file under it is
untested, not a miss. A line seen in band still counts at the 3x-gate alone (hits are unchanged). Every other line
keeps its count (a missing 37Cl under S/N 10 still counts against the match). Synthetic, offline."""
import pandas as pd

from peaky.assignment.levels import context as CX
from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import space as SP
from peaky.assignment.passes.config import PassConfig
from peaky.chem import chemistry as C
from peaky.chem.resolution import Resolution

ORBI = Resolution(coef=0.002 / 200 ** 1.5, exponent=1.5, offset=0.0).as_dict()
PH, PHA = "C6H6O", "[M-H]-"            # 13C line ~0.066 x the M0
CL, CLA = "C6H5ClO", "[M-H]-"          # 37Cl line 0.32 x


def _t(rows):
    return pd.DataFrame([dict(peak_id=p, mz=m, height=h, area=h, role=r, parent_peak_id=par, neutral_formula=n,
                              adduct=a, iso_label=lab) for p, m, h, r, par, n, a, lab in rows])


def _edges():
    return [("lo", 50.0, 1e3, "unexplained", None, None, None, None),
            ("hi", 400.0, 1e3, "unexplained", None, None, None, None)]


def _own(n, a, h=1e6, gate=100.0, skip=()):
    m0 = C.ion_mz(n, a)
    rows = [("p1", m0, h, "M0", None, n, a, None)]
    for L in LN.cand_lines(SP.ion_counts_of(n, a), 0.001, 0.0, 0.98):
        if L["testable"] and h * L["ratio"] >= L["det_x"] * gate and L["label"] not in skip:
            rows.append((f"k{L['label']}", m0 + L["d"], h * L["ratio"], "iso_child", "p1", None, None, L["label"]))
    return m0, rows


def _ctx(tables):
    summary = dict(reagent="NO3", context="ambient-air", reflists_active=[], resolution=ORBI,
                   per_file=[dict(sample_id=s, height_gate_cps=100.0) for s in tables])
    ctx = CX.build_run_context(summary, tables, {s: dict(fams=(), fit=(0.0, 0.3)) for s in tables})
    ctx.sig_fit = None
    ctx.c13_band = LN.c13_band([0.0] * 20)
    return ctx


def _case(n, a, label, files):
    """files: [(sid, line present?, server S/N of the M0)] -> the line's record."""
    m0, with_line = _own(n, a)
    _m0, without = _own(n, a, skip=(label,))
    tables = {s: _t((with_line if present else without) + _edges()) for s, present, _sn in files}
    ctx = _ctx(tables)
    cand = dict(lines=LN.cand_lines(SP.ion_counts_of(n, a), ctx.fwhm(m0), 0.0, 0.98))
    obs = [dict(sid=s, mz=m0, h=1e6, area=1e6, pid="p1", ppm=0.0, snr=sn) for s, _p, sn in files]
    recs = LN.eval_candidate(ctx, cand, obs, f"{n}|{a}")
    return ctx, cand, recs, next(r for r in recs if r["L"]["label"] == label)


HI, LO = 1000.0, 100.0                 # the 13C line predicted at S/N ~66 / ~6.6


def test_the_gate_is_the_clamp_gate():
    assert LN.DET_SNR == PassConfig().audit_min_snr13 == 10.0


def test_a_13c_miss_under_s_n_10_is_untested_not_a_miss():
    files = [("a", True, HI), ("b", True, HI), ("c", True, HI)] + [(s, False, LO) for s in "defg"]
    _ctx_, _c, recs, r = _case(PH, PHA, "13C", files)
    assert (r["n_test_x"], r["n_ok_x"]) == (3, 3)               # 4 dim misses do not vote; the 3 hits stand
    assert "13C" in LN.matched_elements(recs, 3)[1]


def test_mutant_a_13c_miss_at_s_n_10_or_more_still_counts():
    files = [("a", True, HI), ("b", True, HI), ("c", True, HI)] + [(s, False, HI) for s in "defg"]
    _ctx_, _c, recs, r = _case(PH, PHA, "13C", files)
    assert (r["n_test_x"], r["n_ok_x"]) == (7, 3)               # 3/7 < 50 %: no match
    assert "13C" not in LN.matched_elements(recs, 3)[1]


def test_a_13c_hit_under_s_n_10_still_counts():
    files = [(s, True, LO) for s in "abc"] + [("d", False, LO)]
    _ctx_, _c, recs, r = _case(PH, PHA, "13C", files)
    assert (r["n_test_x"], r["n_ok_x"]) == (3, 3)
    assert r["n_det"] == 0                                       # ... and none of them can refute (test (a))


def test_a_file_without_a_server_s_n_keeps_its_miss():
    files = [("a", True, HI), ("b", True, HI), ("c", True, HI)] + [(s, False, float("nan")) for s in "defg"]
    _ctx_, _c, _recs, r = _case(PH, PHA, "13C", files)
    assert (r["n_test_x"], r["n_ok_x"]) == (7, 3)


def test_other_lines_keep_the_3x_gate_count():
    files = [(s, False, 20.0) for s in "abc"]                    # 37Cl predicted at S/N 6.4, missing
    _ctx_, _c, _recs, r = _case(CL, CLA, "37Cl", files)
    assert (r["n_test_x"], r["n_ok_x"]) == (3, 0)


def test_the_q4_fact_reads_the_same_files_for_a_miss():
    """Q4 (c13_line_judge) tests only files at predicted S/N >= 10 (hits and misses alike): the vote's dim misses
    are untested there too, so the vote never counts a miss Q4 does not read."""
    files = [("a", True, HI), ("b", True, HI), ("c", True, HI)] + [(s, False, LO) for s in "defg"]
    ctx, cand, recs, _r = _case(PH, PHA, "13C", files)
    fact, note, _src = LN.c13_line_judge(ctx, recs, 3)
    assert fact and "3/3 files" in note
    cand.update(recs=recs, matched_els=set(), matched_labels=[])
    cand["matched_els"], cand["matched_labels"] = LN.matched_elements(recs, 3)
    LN.c13_gate(ctx, cand, 3)
    assert "C" in cand["matched_els"] and "13C" in cand["matched_labels"]


def test_a_tof_run_keeps_the_old_count():
    """The vote's gate is the Orbitrap clamp's: on a TOF-class context (ctx.tof_axis set) a dim miss still counts
    (a TOF's 13C line is never fact-grade there anyway: tof_lines)."""
    files = [("a", True, HI), ("b", True, HI), ("c", True, HI)] + [(s, False, LO) for s in "defg"]
    m0, with_line = _own(PH, PHA)
    _m0, without = _own(PH, PHA, skip=("13C",))
    tables = {s: _t((with_line if present else without) + _edges()) for s, present, _sn in files}
    ctx = _ctx(tables)
    ctx.tof_axis = object()
    cand = dict(lines=LN.cand_lines(SP.ion_counts_of(PH, PHA), ctx.fwhm(m0), 0.0, 0.98))
    obs = [dict(sid=s, mz=m0, h=1e6, area=1e6, pid="p1", ppm=0.0, snr=sn) for s, _p, sn in files]
    r = next(r for r in LN.eval_candidate(ctx, cand, obs, f"{PH}|{PHA}") if r["L"]["label"] == "13C")
    assert (r["n_test_x"], r["n_ok_x"]) == (7, 3)
