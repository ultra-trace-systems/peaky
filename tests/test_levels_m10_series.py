"""The level gradient step 3 (with the max-file direction): on an Orbitrap batch a
candidate's isotope line is a positive fact when, read off the STAMPED BATCH TIME SERIES and pooled over only the
files where it is predicted at S/N >= 10 (no minimum file count), it reads inside the run's own band for its label and
predicted-S/N bin. It replaces the 3-file vote and the 13C gate for the facts; it never contradicts (test (a) stays the
vote). Synthetic, offline: each rule has a mutation test (the S/N >= 10 file set, the stamped-series reading, the
per-bin band, no 3-file minimum, Orbitrap only)."""
import numpy as np
import pandas as pd
import pytest

from peaky.assignment.levels import context as CX
from peaky.assignment.levels import isoseries as IS
from peaky.assignment.levels import lines as LN

D13 = 1.003355
ION = "C10H15O4-"
PK = "C10H16O4|[M-H]-"


class _Ctx:
    def __init__(self, tof=False, eff=None):
        self.tof_axis = object() if tof else None
        self.eff = eff or {}
        self.c13_band = None
        self.m10 = None

    def tol_da(self, mz, h):
        return 2e-4

    def fwhm(self, mz):
        return 0.002


def _line(label="13C", ratio=0.11, els=("C",), d=D13, ratio_main=None):
    return dict(label=label, ratio=ratio, ratio_main=ratio if ratio_main is None else ratio_main, d=d, span=(d, d),
                elements=list(els), mode="full", testable=True, fact=True)


def _ts(files, line_d=D13, extra=()):
    """A stamped series: per file (sid, parent height, parent S/N, line height or None, line role, line ion); scan
    edge peaks at m/z 100 and 400 in every file."""
    rows = []
    for sid, H, sn, h, role, ion in files:
        rows.append(dict(sample_item_id=sid, mz=200.0, height=H, signal_to_noise=sn, role="M0",
                         neutral_formula="C10H16O4", adduct="[M-H]-", ion_formula=ION))
        if h is not None:
            rows.append(dict(sample_item_id=sid, mz=200.0 + line_d, height=h, signal_to_noise=np.nan, role=role,
                             neutral_formula=None, adduct=None, ion_formula=ion))
        for m in (100.0, 400.0):
            rows.append(dict(sample_item_id=sid, mz=m, height=50.0, signal_to_noise=1.0, role="unassigned",
                             neutral_formula=None, adduct=None, ion_formula=None))
    rows += list(extra)
    return pd.DataFrame(rows)


def _series(files, **kw):
    S = IS.StampedSeries.from_frame(_ts(files, **kw))
    assert S is not None
    return S


def _read(S, L=None, ctx=None):
    return IS.read_line(ctx or _Ctx(), S, PK, ION, L or _line(), set())


def _ctx_with(S, tof=False):
    ctx = _Ctx(tof=tof)
    ctx.m10 = S
    return ctx


def _cand(lines, recs=(), counts=None):
    return dict(lines=lines, recs=list(recs), matched_els=set(), matched_labels=[],
                counts={"C": 10, "H": 15, "O": 4} if counts is None else counts)     # the ion C10H15O4-


PAIR = dict(pairkey=PK, ion=ION, own_pk=set(), key=("C10H16O4", "[M-H]-"), obs=[])


# --------------------------------------------------------------------------- the series and its columns
def test_the_level_stage_reads_the_server_s_n_off_the_series():
    assert "signal_to_noise" in CX.TS_COLUMNS


def test_a_series_without_the_server_s_n_keeps_the_vote():
    ts = _ts([("s1", 1e5, 100.0, 1.1e4, "iso_child", ION)]).drop(columns="signal_to_noise")
    assert IS.StampedSeries.from_frame(ts) is None
    assert IS.StampedSeries.from_frame(None) is None
    assert IS.prepare(_Ctx(), ts, {}, pd.DataFrame(), set()) is None


def test_the_pool_threshold_is_the_13c_clamp_gate():
    assert IS.SNR == LN.DET_SNR == 10.0


# --------------------------------------------------------------------------- the file set: predicted S/N >= 10
def test_only_files_at_predicted_s_n_10_are_pooled():
    # s1: line S/N 0.11 x 200 = 22, in band (0.92); s2, s3: 0.11 x 50 = 5.5, line lost (absent)
    S = _series([("s1", 1e5, 200.0, 0.92 * 0.11e5, "iso_child", ION),
                 ("s2", 2.5e4, 50.0, None, "", ""), ("s3", 2.5e4, 50.0, None, "", "")])
    r = _read(S)
    assert r["testable"] and r["n_pool"] == 1 and r["n_test"] == 1
    assert r["R"] == pytest.approx(0.92, rel=1e-6)
    assert r["s_max"] == pytest.approx(22.0, rel=1e-6)


def test_mutant_pooling_the_sub_threshold_files_would_read_the_line_low():
    files = [("s1", 1e5, 200.0, 0.92 * 0.11e5, "iso_child", ION),
             ("s2", 2.5e4, 50.0, None, "", ""), ("s3", 2.5e4, 50.0, None, "", "")]
    S = _series(files)
    pooled_all = 0.92 * 0.11e5 / ((1e5 + 2 * 2.5e4) * 0.11)        # what an all-file pool would read
    assert pooled_all < 0.65
    assert _read(S)["R"] == pytest.approx(0.92, rel=1e-6)
    # every file under the threshold: untestable, never pooled
    S = _series(files[1:])
    r = _read(S)
    assert not r["testable"] and r["n_pool"] == 0 and "S/N >= 10" in r["why"]


def test_the_predicted_s_n_uses_the_raw_line_ratio():
    # server S/N 95 x 0.11 = 10.45 >= 10 (pooled); 90 x 0.11 = 9.9 (not)
    assert _read(_series([("s1", 1e5, 95.0, 1.0e4, "iso_child", ION)]))["testable"]
    assert not _read(_series([("s1", 1e5, 90.0, 1.0e4, "iso_child", ION)]))["testable"]


# --------------------------------------------------------------------------- no 3-file minimum
def test_one_pooled_file_is_enough_for_a_fact():
    S = _series([("s1", 1e5, 200.0, 0.92 * 0.11e5, "iso_child", ION)])
    S.bands = {("13C", "all"): IS.band_of(np.log([0.92] * 20))}
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)            # nmin 3: the vote's minimum does not apply
    assert c["matched_els"] == {"C"} and c["matched_labels"] == ["13C"]
    assert c["c13_band_source"] == IS.SRC_LABEL and c["c13_test"].startswith("13C in band: pooled 0.92 over 1 files")


def test_mutant_the_vote_would_not_give_a_fact_on_one_file():
    rec = dict(L=_line(), n_test_x=1, n_ok_x=1, n_test=1, n_bad=0)
    assert LN.matched_elements([rec], 3) == (set(), [])


# --------------------------------------------------------------------------- the stamped series, any file
def test_the_line_is_read_from_every_stamped_file_not_only_the_assigned_ones():
    """The files with a per-file ledger (ctx.files) are not consulted: the pair's brightest file may be a file of the
    series that was never assigned."""
    S = _series([("s1", 1e4, 20.0, None, "", ""),                                   # assigned, dim
                 ("s9", 2e5, 400.0, 0.93 * 0.22e5, "iso_child", ION)])             # series only, bright
    ctx = _ctx_with(S)
    ctx.files = {"s1": object()}
    r = IS.read_line(ctx, S, PK, ION, _line(), set())
    assert r["testable"] and r["n_test"] == 1 and r["R"] == pytest.approx(0.93, rel=1e-6)


def test_mutant_assigned_files_only_would_have_no_reading():
    S = _series([("s1", 1e4, 20.0, None, "", ""), ("s9", 2e5, 400.0, 0.93 * 0.22e5, "iso_child", ION)])
    rows = S.stamps[S.code(PK)]
    assigned = np.array([S.sids[f] == "s1" for f in S.F[rows]])
    s = S.SN[rows].astype(float) * 0.11
    assert not (assigned & (s >= IS.SNR)).any()          # the assigned file alone is under S/N 10


def test_an_unstamped_pair_has_no_reading():
    S = _series([("s1", 1e5, 200.0, 1e4, "iso_child", ION)])
    assert IS.read_line(_Ctx(), S, "C9H14O4|[M-H]-", "C9H13O4-", _line(), set()) is None


# --------------------------------------------------------------------------- the per-file reading
def test_absent_reads_zero_artifact_only_or_off_scan_is_untestable():
    r = _read(_series([("s1", 1e5, 200.0, None, "", "")]))
    assert r["testable"] and r["R"] == 0.0
    r = _read(_series([("s1", 1e5, 200.0, 1e4, "artifact", "")]))
    assert not r["testable"]
    # a line within SCAN_MARGIN of the file's last peak: off-scan
    r = _read(_series([("s1", 1e5, 200.0, 1e4, "iso_child", ION)]), L=_line(d=199.7))
    assert not r["testable"]


def test_another_reading_or_a_reagent_or_another_ions_child_occupies_the_line():
    for role, ion in (("reagent", ""), ("iso_child", "C9H11O5-")):
        assert not _read(_series([("s1", 1e5, 200.0, 1e4, role, ion)]))["testable"]
    # an unrefuted other reading's M0 sits on the line
    extra = [dict(sample_item_id="s1", mz=200.0 + D13, height=1e4, signal_to_noise=20.0, role="M0",
                  neutral_formula="C9H12O5", adduct="[M-H]-", ion_formula="C9H11O5-")]
    S = _series([("s1", 1e5, 200.0, None, "", "")], extra=extra)
    assert not _read(S)["testable"]
    S.refuted_codes = S.codes({"C9H12O5|[M-H]-"})            # ... a refuted one does not
    r = _read(S)
    assert r["testable"] and r["R"] == pytest.approx(1e4 / 0.11e5)


def test_the_tallest_non_artifact_peak_is_the_line():
    extra = [dict(sample_item_id="s1", mz=200.0 + D13 + 1e-4, height=9e4, signal_to_noise=50.0, role="artifact",
                  neutral_formula=None, adduct=None, ion_formula=None)]
    S = _series([("s1", 1e5, 200.0, 1e4, "iso_child", ION)], extra=extra)
    assert _read(S)["R"] == pytest.approx(1e4 / 0.11e5)


# --------------------------------------------------------------------------- the band per predicted-S/N bin
def test_the_bins_and_the_band_recipe():
    assert IS.BINS == (10.0, 15.0, 30.0, np.inf)
    assert [IS.s_bin(x) for x in (9.9, 10.0, 14.9, 15.0, 29.9, 30.0, 1e4)] == [-1, 0, 0, 1, 1, 2, 2]
    lo, hi, n = IS.band_of(np.log([0.9] * 20))             # zero spread: the robust sd floor
    assert n == 20 and hi - lo == pytest.approx(2 * IS.BAND_K * IS.BAND_MIN_RSD)


def _bin_bands():
    return {("13C", 0): (np.log(0.70), np.log(1.10), 30),      # S/N 10-15: wide, low
            ("13C", 2): (np.log(0.90), np.log(0.98), 40),      # S/N >= 30: tight
            ("13C", "all"): (np.log(0.60), np.log(1.20), 90)}


def test_the_band_is_the_lines_own_bin():
    S = _series([("s1", 1e5, 120.0, 0.80 * 0.11e5, "iso_child", ION)])     # s_max 13.2
    S.bands = _bin_bands()
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_els"] == {"C"} and c["c13_band_source"] == IS.SRC_BIN
    S = _series([("s1", 1e5, 400.0, 0.80 * 0.11e5, "iso_child", ION)])     # s_max 44: 0.80 is below the bin's band
    S.bands = _bin_bands()
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_els"] == set() and c["c13_test"].startswith("no 13C fact: below band")


def test_mutant_one_band_for_all_bins_would_pass_the_bright_low_line():
    S = _series([("s1", 1e5, 400.0, 0.80 * 0.11e5, "iso_child", ION)])
    S.bands = {k: v for k, v in _bin_bands().items() if k[1] == "all"}
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_els"] == {"C"} and c["c13_band_source"] == IS.SRC_LABEL


def test_without_an_own_band_the_fixed_band_of_the_efficiency_corrected_prediction():
    S = _series([("s1", 1e5, 400.0, 0.40 * 0.11e5, "iso_child", ION)])     # R 0.40, eff 0.7: 0.35-1.4
    ctx = _ctx_with(S)
    ctx.eff = {"C": 0.7}
    c = _cand([_line()])
    IS.line_facts(ctx, PAIR, c, 3)
    assert c["matched_els"] == {"C"} and c["c13_band_source"] == IS.SRC_FIXED
    ctx.eff = {}
    c = _cand([_line()])
    IS.line_facts(ctx, PAIR, c, 3)
    assert c["matched_els"] == set()


def test_the_main_component_reading_also_passes():
    S = _series([("s1", 1e5, 400.0, 0.05e5, "iso_child", ION)])           # R 0.45 vs ratio, 0.91 vs ratio_main
    S.bands = {("13C", 2): (np.log(0.85), np.log(1.0), 30)}
    c = _cand([_line(ratio_main=0.055)])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_els"] == {"C"}


def test_the_band_is_calibrated_on_committed_unrefuted_readings(monkeypatch):
    rows, pairs = [], {}
    for i in range(20):
        n = f"C{10 + i}H16O4"
        q = 0.90 + 0.002 * (i % 5)
        rows.append(dict(sample_item_id="s1", mz=200.0 + 2 * i, height=1e5, signal_to_noise=400.0, role="M0",
                         neutral_formula=n, adduct="[M-H]-", ion_formula=f"ion{i}"))
        rows.append(dict(sample_item_id="s1", mz=200.0 + 2 * i + D13, height=q * 0.11e5, signal_to_noise=40.0,
                         role="iso_child", neutral_formula=None, adduct=None, ion_formula=f"ion{i}"))
        pairs[(n, "[M-H]-")] = dict(obs=[{}], ion=f"ion{i}", mz=200.0 + 2 * i, own_pk=set())
    rows += [dict(sample_item_id="s1", mz=m, height=50.0, signal_to_noise=1.0, role="x", neutral_formula=None,
                  adduct=None, ion_formula=None) for m in (100.0, 400.0)]
    monkeypatch.setattr(CX, "pairs_from_files", lambda pf, facts: pairs)
    from peaky.assignment.levels import space as SP
    monkeypatch.setattr(SP, "ion_counts_of", lambda n, a, ion: {"C": 10})
    ctx = _Ctx()
    ctx.lines = lambda cnt, fw, ash: [_line()]
    S = IS.prepare(ctx, pd.DataFrame(rows), {}, pd.DataFrame(), set())
    assert set(S.bands) == {("13C", "all"), ("13C", 2)} and S.bands[("13C", 2)][2] == 20
    assert np.exp(S.bands[("13C", 2)][0]) < 0.90 < 0.908 < np.exp(S.bands[("13C", 2)][1])
    # refuted readings never calibrate: 6 refuted leave 14 < 15 points, no own band
    refuted = {f"C{10 + i}H16O4|[M-H]-" for i in range(6)}
    S = IS.prepare(ctx, pd.DataFrame(rows), {}, pd.DataFrame(), refuted)
    assert S.bands == {}
    # a TOF has no series test
    assert IS.prepare(_Ctx(tof=True), pd.DataFrame(rows), {}, pd.DataFrame(), set()) is None


# --------------------------------------------------------------------------- the facts
def test_c_comes_only_from_the_13c_line():
    files = [("s1", 1e5, 4000.0, 0.92 * 0.11e5, "iso_child", ION)]
    extra = [dict(sample_item_id="s1", mz=200.0 + 2 * D13, height=0.006e5, signal_to_noise=np.nan,
                  role="iso_child", neutral_formula=None, adduct=None, ion_formula=ION),
             dict(sample_item_id="s1", mz=200.0 + 1.9958, height=0.045e5, signal_to_noise=np.nan,
                  role="iso_child", neutral_formula=None, adduct=None, ion_formula=ION),
             dict(sample_item_id="s1", mz=200.0 + D13 + 1.9958, height=0.005e5, signal_to_noise=np.nan,
                  role="iso_child", neutral_formula=None, adduct=None, ion_formula=ION)]
    S = _series(files, extra=extra)
    l13, l2, l34 = _line(), _line("2x13C", 0.006, d=2 * D13), _line("34S", 0.045, ("S",), d=1.9958)
    lc = _line("13C+34S", 0.005, ("C", "S"), d=D13 + 1.9958)
    S.bands = {(x, "all"): IS.band_of(np.log([1.0] * 20)) for x in ("13C", "2x13C", "34S", "13C+34S")}
    S.bands[("13C", "all")] = (np.log(0.5), np.log(0.6), 20)                # 13C out of band
    c = _cand([l13, l2, l34, lc])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    # 2x13C and 13C+34S pass, but neither gives C (the composite gives its S)
    assert c["matched_els"] == {"S"} and c["matched_labels"] == ["34S", "13C+34S"]
    S.bands[("13C", "all")] = IS.band_of(np.log([0.92] * 20))
    c = _cand([l13, l2, l34, lc])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_els"] == {"C", "S"} and c["matched_labels"] == ["13C", "2x13C", "34S", "13C+34S"]


def test_the_series_test_never_contradicts():
    S = _series([("s1", 1e5, 400.0, None, "", "")])                        # the 13C line absent
    ctx = _ctx_with(S)
    c = _cand([_line()])
    c["a"] = []
    IS.line_facts(ctx, PAIR, c, 3)
    assert c["a"] == [] and c["matched_els"] == set() and c["c13_test"].startswith("no 13C fact: absent")


def test_the_reagent_line_keeps_the_vote():
    rl = dict(label=LN.REAGENT14N_LABEL, ratio=0.02, ratio_main=0.02, d=-0.997, span=(-0.997, -0.997),
              elements=["N"], mode="reagent14N", testable=True)
    S = _series([("s1", 1e5, 400.0, None, "", "")])
    rec = dict(L=rl, n_test_x=3, n_ok_x=3, n_test=3, n_bad=0)
    c = _cand([rl], recs=[rec])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_labels"] == [LN.REAGENT14N_LABEL] and c["matched_els"] == set()


# --------------------------------------------------------------------------- Orbitrap only, through q1_isotopes
def _q1(ctx, monkeypatch):
    seen = []
    monkeypatch.setattr(LN, "eval_candidate", lambda *a, **k: [])
    monkeypatch.setattr(LN, "carbon_test", lambda *a, **k: (None, ""))
    monkeypatch.setattr(LN, "twin_test", lambda *a, **k: "")
    monkeypatch.setattr(IS, "line_facts", lambda ctx, pair, c, nmin: seen.append("series"))
    monkeypatch.setattr(LN, "c13_gate", lambda ctx, c, nmin: seen.append("vote"))
    LN.q1_isotopes(ctx, PAIR, [dict(_cand([_line()]), counts={"C": 10}, name="x")], 3)
    return seen


def test_q1_uses_the_series_on_an_orbitrap_batch(monkeypatch):
    S = _series([("s1", 1e5, 400.0, None, "", "")])
    assert _q1(_ctx_with(S), monkeypatch) == ["series"]


def test_mutant_a_tof_or_a_source_without_the_series_keeps_the_vote(monkeypatch):
    S = _series([("s1", 1e5, 400.0, None, "", "")])
    assert _q1(_ctx_with(S, tof=True), monkeypatch) == ["vote"]
    assert _q1(_Ctx(), monkeypatch) == ["vote"]


# --------------------------------------------------------------------------- cases that pin single choices of the series test
def test_the_pairs_own_twin_on_the_line_does_not_occupy_it():
    """An M0 of the pair's own other reading (own_pk, e.g. its 14N / 15N twin) on the line is no other reading."""
    extra = [dict(sample_item_id="s1", mz=200.0 + D13, height=1e4, signal_to_noise=20.0, role="M0",
                  neutral_formula="C10H16O4", adduct="[M+NO3]-", ion_formula="C10H16NO7-")]
    S = _series([("s1", 1e5, 200.0, None, "", "")], extra=extra)
    assert not IS.read_line(_Ctx(), S, PK, ION, _line(), set())["testable"]
    r = IS.read_line(_Ctx(), S, PK, ION, _line(), S.codes({"C10H16O4|[M+NO3]-"}))
    assert r["testable"] and r["R"] == pytest.approx(1e4 / 0.11e5)


def test_the_bin_is_the_highest_predicted_s_n_of_the_testable_files():
    """s_max (the bin's key) is the brightest testable file's predicted S/N, not the dimmest."""
    S = _series([("s1", 1e5, 120.0, 0.80 * 0.11e5, "iso_child", ION),        # predicted S/N 13.2 (bin 0)
                 ("s2", 1e5, 400.0, 0.80 * 0.11e5, "iso_child", ION)])       # 44 (bin 2)
    r = _read(S)
    assert r["s_max"] == pytest.approx(44.0, rel=1e-5) and r["n_test"] == 2
    S.bands = _bin_bands()
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_els"] == set() and c["c13_test"].startswith("no 13C fact: below band")


def test_the_band_is_median_plus_minus_four_robust_sd():
    """BAND_K = 4 robust sd (1.4826 MAD) above the floor."""
    assert IS.BAND_K == 4.0 and IS.MAD_SIGMA == 1.4826
    pts = np.log([0.80, 0.85, 0.90, 0.95, 1.00] * 4)
    med = float(np.median(pts))
    rsd = 1.4826 * float(np.median(np.abs(pts - med)))
    assert rsd > IS.BAND_MIN_RSD
    lo, hi, n = IS.band_of(pts)
    assert n == 20 and lo == pytest.approx(med - 4 * rsd) and hi == pytest.approx(med + 4 * rsd)


def test_a_file_exactly_at_predicted_s_n_10_is_pooled():
    """The pool is predicted S/N >= 10 (80 x 0.125 = 10.0 exactly)."""
    r = _read(_series([("s1", 1e5, 80.0, 0.125e5, "iso_child", ION)]), L=_line(ratio=0.125))
    assert r["testable"] and r["n_pool"] == 1 and r["R"] == pytest.approx(1.0)


def test_the_line_is_found_within_the_mass_tolerance():
    """A line peak off the predicted m/z by less than ctx.tol_da (2e-4 Da here) is the line."""
    r = _read(_series([("s1", 1e5, 200.0, 1e4, "iso_child", ION)], line_d=D13 + 1.5e-4))
    assert r["testable"] and r["n_found"] == 1 and r["R"] == pytest.approx(1e4 / 0.11e5)
    r = _read(_series([("s1", 1e5, 200.0, 1e4, "iso_child", ION)], line_d=D13 + 3e-4))   # outside: absent
    assert r["testable"] and r["R"] == 0.0


def test_the_tallest_of_several_non_artifact_peaks_is_the_line_whatever_its_m_z_order():
    """The tallest peak in the window, not the first by m/z."""
    extra = [dict(sample_item_id="s1", mz=200.0 + D13 - 1e-4, height=2e3, signal_to_noise=5.0, role="unassigned",
                  neutral_formula=None, adduct=None, ion_formula=None)]
    S = _series([("s1", 1e5, 200.0, 1e4, "iso_child", ION)], extra=extra)
    assert _read(S)["R"] == pytest.approx(1e4 / 0.11e5)


def _cal_rows(n_present, n_absent):
    rows, pairs = [], {}
    for i in range(n_present + n_absent):
        n = f"C{10 + i}H16O4"
        rows.append(dict(sample_item_id="s1", mz=200.0 + 2 * i, height=1e5, signal_to_noise=400.0, role="M0",
                         neutral_formula=n, adduct="[M-H]-", ion_formula=f"ion{i}"))
        if i < n_present:
            rows.append(dict(sample_item_id="s1", mz=200.0 + 2 * i + D13, height=0.92 * 0.11e5,
                             signal_to_noise=40.0, role="iso_child", neutral_formula=None, adduct=None,
                             ion_formula=f"ion{i}"))
        pairs[(n, "[M-H]-")] = dict(obs=[{}], ion=f"ion{i}", mz=200.0 + 2 * i, own_pk=set())
    rows += [dict(sample_item_id="s1", mz=m, height=50.0, signal_to_noise=1.0, role="x", neutral_formula=None,
                  adduct=None, ion_formula=None) for m in (100.0, 400.0)]
    return pd.DataFrame(rows), pairs


def test_an_absent_line_never_calibrates_the_band(monkeypatch):
    """Only readings with R > 0 calibrate (an absent line reads R = 0: no log point)."""
    ts, pairs = _cal_rows(16, 6)
    monkeypatch.setattr(CX, "pairs_from_files", lambda pf, facts: pairs)
    from peaky.assignment.levels import space as SP
    monkeypatch.setattr(SP, "ion_counts_of", lambda n, a, ion: {"C": 10})
    ctx = _Ctx()
    ctx.lines = lambda cnt, fw, ash: [_line()]
    S = IS.prepare(ctx, ts, {}, pd.DataFrame(), set())
    assert S.bands[("13C", 2)][2] == 16 and S.bands[("13C", "all")][2] == 16
    assert np.isfinite(S.bands[("13C", 2)][0])


# --------------------------------------------------------------------------- the honest label (+-2 C)
def test_c13_resolved_needs_both_neighbouring_counts_outside_the_band():
    # the fixed 0.5-2x band (half-width log 2) never tells nC from nC +- 2 from 2 C up
    lo, hi = np.log(0.5 * 0.9), np.log(2.0 * 0.9)
    assert not any(IS.c13_resolved(lo, hi, n) for n in range(2, 60))
    assert IS.c13_resolved(lo, hi, 1)                    # 1 C: no -1 C line; 3 C reads 3x
    # an own band at the robust-sd floor: +-0.08 in log R around its median
    m = np.log(0.92)
    assert IS.c13_resolved(m - 0.08, m + 0.08, 10)       # log(12/10) = 0.18, log(8/10) = -0.22: both out
    assert IS.c13_resolved(m - 0.08, m + 0.08, 24)       # log(26/24) = 0.0800 > 0.08
    assert not IS.c13_resolved(m - 0.08, m + 0.08, 25)   # log(27/25) = 0.077: +2 C inside
    # one side inside is enough to leave +-2 C open: half-width 0.2 at 10 C (log 1.2 = 0.18 in, log 0.8 out)
    assert not IS.c13_resolved(m - 0.2, m + 0.2, 10)
    # the centre is the band's own (its median bias), not the raw prediction 1.0
    assert IS.c13_resolved(np.log(0.70) - 0.08, np.log(0.70) + 0.08, 10)
    assert not IS.c13_resolved(-0.1, 0.1, None) and not IS.c13_resolved(-0.1, 0.1, 0)


def test_a_13c_fact_from_the_fixed_band_reads_count_not_resolved():
    S = _series([("s1", 1e5, 400.0, 0.90 * 0.11e5, "iso_child", ION)])
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_els"] == {"C"} and c["matched_labels"] == ["13C"]          # still the 4a fact
    assert c["c13_band_source"] == IS.SRC_FIXED and c["c13_c_resolved"] is False
    # 0.9 read as n' carbons: 0.9 x 10/n' inside 0.5-2x for n' = 5 .. 18
    assert c["c13_c_range"] == "5-18"
    assert c["c13_test"].startswith("13C line in band (count not resolved): pooled 0.9 over 1 files")
    assert c["c13_test"].endswith("; carbon range admitted 5-18 (formula 10)")
    assert LN.C13_OPEN_KIND == "13C line in band (count not resolved)"


def test_a_13c_fact_from_a_narrow_own_band_resolves_the_carbon_count():
    S = _series([("s1", 1e5, 400.0, 0.92 * 0.11e5, "iso_child", ION)])
    S.bands = {("13C", b): IS.band_of(np.log([0.92] * 20)) for b in (0, 1, 2)}
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    # +-0.08 in log R at 10 C: 9 C reads log(10/9) = 0.105 off, 11 C 0.095 off -- the range is {10}
    assert c["c13_band_source"] == IS.SRC_BIN and c["c13_c_resolved"] is True and c["c13_c_range"] == "10"
    assert c["c13_test"].startswith("13C in band: ") and c["c13_test"].endswith("(formula 10: count resolved)")
    c = _cand([_line()], counts={"C": 30, "H": 15, "O": 4})                      # 30 C: 28-32 inside +-0.08
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["matched_els"] == {"C"} and c["c13_c_resolved"] is False and c["c13_c_range"] == "28-32"
    assert c["c13_test"].startswith("13C line in band (count not resolved): ")
    # a count whose own line falls in a bin with no own band is judged as the pipeline would judge it there: by the
    # fallback (here the fixed 0.5-2x band) -- 5 and 6 C predict S/N 22 and 26.4, the [15, 30) bin
    S.bands = {("13C", 2): IS.band_of(np.log([0.92] * 20))}
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["c13_c_range"] == "5-6,10" and c["c13_c_resolved"] is False


def test_no_13c_fact_has_no_label_and_no_flag():
    S = _series([("s1", 1e5, 400.0, None, "", "")])
    c = _cand([_line()])
    IS.line_facts(_ctx_with(S), PAIR, c, 3)
    assert c["c13_c_resolved"] is None and c["c13_test"].startswith("no 13C fact: absent")
    assert c["c13_c_range"] == ""


def test_the_positive_fact_and_fact_kind_carry_the_label():
    from peaky.assignment.levels import decide as DC
    from peaky.assignment.levels import scale as SC
    assert SC.FACT_C13_OPEN in SC.FACT_KINDS and SC.FACT_KINDS.index(SC.FACT_C13_OPEN) == 1
    assert DC.c13_open_lines("13C|2x13C|34S", False) == "13C line in band (count not resolved)|2x13C|34S"
    assert DC.c13_open_lines("13C|2x13C|34S", "False") == "13C line in band (count not resolved)|2x13C|34S"
    for v in (True, "True", "", None):
        assert DC.c13_open_lines("13C|34S", v) == "13C|34S"
    pf = "ion: own in-band isotope line(s) 13C line in band (count not resolved)|34S (C,S of the neutral)"
    assert DC.fact_kinds(pf) == {SC.FACT_C13_OPEN, "34S"}
    assert DC.fact_kind_cell("4a", pf, {"own isotope line"}) == "ion: 13C line in band (count not resolved), 34S"
    assert DC.fact_kinds("own in-band isotope line(s) 13C|34S (C,S of the neutral)") == {"13C", "34S"}
    assert DC.c13_c_resolved_cell(pf, True, False, "") is False
    assert DC.c13_c_resolved_cell(pf, True, True, "") is True
    assert DC.c13_c_resolved_cell(pf, True, "", "") == ""                         # the per-file gate's 13C
    # the M10 verdict counts only where C is among the neutral's matched elements (a 13C line on carbon from the
    # adduct alone, e.g. urea on a carbon-free neutral, gives the neutral no 13C fact and no verdict)
    assert DC.c13_c_resolved_cell(pf, False, True, "") == ""
    assert DC.c13_c_resolved_cell(pf, False, False, "") == ""
    assert DC.c13_c_resolved_cell("", True, True, "") == ""
    assert DC.c13_c_resolved_cell("x", False, "", "13C line in band (count not resolved) (batch rule C, 8 spectra)") \
        is False
    assert DC.c13_c_resolved_cell("x", False, "", "13C (+-2 C not excluded) (batch rule C, 8 spectra)") is False
    assert DC.c13_c_resolved_cell("x", False, "", "13C (batch rule C, 8 spectra)") is True
