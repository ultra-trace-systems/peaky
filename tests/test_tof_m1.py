"""The M+1 line of a TOF-class run (assignment/tof_m1.py): the full-formula prediction, the run's height-dependent
M+1 model fitted once before the clamps, the one-sided 13C carbon clamp and the sweeper's cap that read it, and
the local scorer's TOF minor-line verdicts. Every behaviour is gated on cfg.instrument_class 'tof' (the scorer
on its `tof_lines` record): the Orbitrap / unknown paths are checked unchanged next to each. Synthetic, offline."""
import math

import numpy as np
import pandas as pd
import pytest
from mascope_tools.composition import PatternScoring

from peaky.assignment import assign as A
from peaky.assignment import iso_response as IR
from peaky.assignment import ledger as L
from peaky.assignment import passes as P
from peaky.assignment import tof_m1 as TM
from peaky.batch import assign_batch as AB
from peaky.chem.resolution import Resolution
from peaky.io import io_mascope as IO
from peaky.io.local_scoring import score_candidates_local

TOF = Resolution(coef=1 / 10000, exponent=1.0, offset=0.0).as_dict()       # R = 10 000: FWHM(312) = 31 mDa
D13C = TM.D13C
QUIET = {"log": lambda *a: None}
#: a model as a run fits it: a dim line may read 6x its share, a bright one 1.2x
MODEL = {"source": "fitted", "n": 30, "x": [0.5, 1.5, 2.5, 3.5], "med": [3.0, 1.8, 1.15, 1.05],
         "hi": [6.0, 3.0, 1.4, 1.2], "q_hi": TM.Q_HI, "edge": 1.0}


def _m0(led, pid, neutral, ion, conf="Good"):
    L.commit_assignment(led, pid, neutral_formula=neutral, adduct="[M+NO3]-", ion_formula=ion, ion_score=0.9,
                        ppm_error=0.1, pass_no=1, method="test", confidence=conf, commentary="t")


def _cfg(tof=True, **kw):
    cfg = P.PassConfig(height_cutoff_cps=kw.pop("cutoff", 5.0))
    cfg.noise_edge_cps = 1.0
    if tof:
        cfg.instrument_class = "tof"
        cfg.width_model = TOF
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


# --------------------------------------------------------------------------- the full-formula prediction
def test_the_m1_share_counts_every_isotope_a_tof_blends_into_the_13c_line():
    r = TM.m1_ratio("C10H14NO12-")                  # C10H14O9 [M+NO3]-
    assert r == pytest.approx(10 * 0.010816 + 14 * 0.000115 + 0.003654 + 12 * 0.000381)
    assert r - 10 * TM.R13C > 0.009                 # ~1 % absolute: a true C10 reads ~C10.9 on 13C alone
    assert TM.carbon_read("C10H14NO12-", 1000.0, 1000.0 * r) == pytest.approx(10.0)
    assert TM.m1_ratio("C10H16BrO4-") == pytest.approx(10 * 0.010816 + 16 * 0.000115 + 4 * 0.000381)


# --------------------------------------------------------------------------- the model
def _population_ledger(n, *, edge=1.0, seed=0):
    """n CHON nitrate clusters over three decades of height, each with an unclaimed M+1 reading the additive
    floor of a baseline-free picker: observed = 1.1 x the full share + 20 edges."""
    rng = np.random.default_rng(seed)
    rows, ions = [], []
    for k in range(n):
        c = 6 + k % 8
        ion = f"C{c}H{2 * c - 4}NO10-"
        mz0 = 200.0 + 9.7 * k
        h0 = 10 ** rng.uniform(1.5, 4.5) * edge
        pred = TM.m1_ratio(ion)
        rows += [dict(peak_id=f"m{k}", mz=mz0, height=h0, area=h0, signal_to_noise=30.0),
                 dict(peak_id=f"s{k}", mz=mz0 + D13C, height=1.1 * pred * h0 + 20.0 * edge, area=1.0,
                      signal_to_noise=5.0)]
        ions.append((f"m{k}", f"C{c}H{2 * c - 3}O7", ion))
    led = L.new_ledger(pd.DataFrame(rows))
    for pid, neutral, ion in ions:
        _m0(led, pid, neutral, ion)
    return led


def test_the_model_falls_with_height_and_its_ceiling_holds_bright_lines_near_their_share():
    m = TM.fit(_population_ledger(40), _cfg())
    assert m["source"] == "fitted" and m["n"] == 40
    assert all(b <= a for a, b in zip(m["hi"], m["hi"][1:]))           # a brighter line never reads higher
    assert all(h >= md >= TM.RATIO_FLOOR for h, md in zip(m["hi"], m["med"]))
    assert m["hi"][0] > 2.0 and m["hi"][-1] < 1.4                      # dim lines read far high, bright ones not
    assert TM.ceiling(m, 10.0) == m["hi"][-1] and TM.ceiling(m, -5.0) == m["hi"][0]   # held beyond the ends
    assert TM.ceiling(m, None) == m["hi"][-1]                          # unknown height: the strictest reading


def test_a_run_with_too_few_m0s_reads_the_prior_and_says_so():
    m = TM.fit(_population_ledger(TM.MIN_POINTS - 1), _cfg())
    assert m["source"] == "prior" and m["n"] == TM.MIN_POINTS - 1 and m["hi"] == TM.PRIOR["hi"]
    assert "prior" in TM.describe(m)


def test_the_population_skips_a_satellite_another_reading_claims():
    led = _population_ledger(TM.MIN_POINTS)
    assert len(TM.population(led, _cfg(), edge=1.0)[0]) == TM.MIN_POINTS
    _m0(led, "s0", "C7H10O8", "C7H9NO11-")                             # the M+1 peak is another reading's M0
    assert len(TM.population(led, _cfg(), edge=1.0)[0]) == TM.MIN_POINTS - 1


def test_the_model_is_fitted_once_before_the_clamp_and_never_again():
    led = _population_ledger(30)
    cfg = _cfg()
    P.demote_carbon_inconsistent(led, cfg, **QUIET)
    fitted = cfg.tof_m1_model
    assert fitted is not None and fitted["source"] == "fitted"
    P.audit_isotopes(led, cfg, **QUIET)                               # attaches children: the model stays
    assert cfg.tof_m1_model is fitted
    assert TM.model_for(led, _cfg(tof=False)) is None                 # never off a TOF


# --------------------------------------------------------------------------- the one-sided clamp
def test_an_over_tall_m1_alone_does_not_refute_but_a_bright_excess_monster_is_still_cleared():
    # a dim C10 reading whose M+1 reads 2x its share: within the dim ceiling, kept
    ion = "C10H16NO10-"
    pred = TM.m1_ratio(ion)
    bad, c, _ = TM.contradicts(MODEL, ion, 10, h0=50.0, h_sat=2.0 * pred * 50.0, edge=1.0)
    assert not bad and c > 10 + max(2.5, 3.5)                          # it IS a carbon excess -- and allowed
    # ... which the symmetric (Orbitrap / unknown-class) reading clears
    assert IR.contradicts(None, 10, h0=50.0, h_sat=2.0 * pred * 50.0)[0]
    # a bright C11 claim whose M+1 says C16 (1.45x): above the bright ceiling, cleared
    mon = "C11H10N3O18-"
    pm = TM.m1_ratio(mon)
    bad, c, note = TM.contradicts(MODEL, mon, 11, h0=1e5, h_sat=1.45 * pm * 1e5, edge=1.0)
    assert bad and c > 15 and "ceiling 1.20x" in note and "fitted n=30" in note
    # a deficit on a resolvable line still refutes
    bad, c, note = TM.contradicts(MODEL, ion, 10, h0=1e4, h_sat=0.5 * pred * 1e4, edge=1.0)
    assert bad and c < 6 and "deficit" in note


def _clamp_ledger(h0, ratio, *, ion="C10H16NO10-", neutral="C10H16O7", kid=False):
    pred = TM.m1_ratio(ion)
    led = L.new_ledger(pd.DataFrame([
        dict(peak_id="M", mz=310.078, height=h0, area=h0, signal_to_noise=30.0),
        dict(peak_id="S", mz=310.078 + D13C, height=ratio * pred * h0, area=1.0, signal_to_noise=5.0),
        dict(peak_id="far", mz=400.0, height=3.0, area=1.0, signal_to_noise=2.0)]))
    _m0(led, "M", neutral, ion)
    if kid:
        L.attach_isotopologue(led, "S", "M", iso_label="13C")
    return led


@pytest.mark.parametrize("fn", [P.demote_carbon_inconsistent, P.audit_isotopes])
def test_both_clamps_are_one_sided_on_a_tof_and_unchanged_elsewhere(fn):
    for kid in (False, True):
        led = _clamp_ledger(50.0, 2.0, kid=kid)                        # dim, 2x: prior ceiling ~6.2 there
        fn(led, _cfg(), **QUIET)
        assert L.role_of(led, "M") == L.ROLE_M0
        led = _clamp_ledger(50.0, 2.0, kid=True)
        fn(led, _cfg(tof=False), **QUIET)                              # the symmetric clamp: cleared as before
        assert L.role_of(led, "M") != L.ROLE_M0
    led = _clamp_ledger(1e5, 1.45, ion="C11H10N3O18-", neutral="C11H10N2O15", kid=True)
    fn(led, _cfg(), **QUIET)
    assert L.role_of(led, "M") != L.ROLE_M0
    why = led.loc[led["peak_id"] == "M", "commentary"].iloc[0]
    assert "13C ratio measures ~C" in why and "M+1 model" in why and "prior" in why


def test_the_tof_sweeper_attaches_up_to_the_run_s_ceiling():
    def attached(tof, ratio):
        led = _clamp_ledger(50.0, ratio)
        return P.audit_isotopes(led, _cfg(tof=tof), **QUIET)["c13_attached"]
    assert attached(True, 3.0) == 1 and attached(False, 3.0) == 0       # 2.5x the natural share off a TOF
    assert attached(True, 9.0) == 0                                      # above the dim ceiling (~6.2): not its line


# --------------------------------------------------------------------------- the scorer's minor lines
SC = PatternScoring(sigma_ppm=3.0, mu_ppm=0.0, mz_tolerance_ppm=15.0)
MZ0, ION, NEUTRAL = 310.0780, "C10H16NO10-", "C10H16O7"


def _spectrum(h0, *, m1x=1.0, m2x=1.0, m2=True, m1_mda=0.0, extra=()):
    pred1 = TM.m1_ratio(ION)
    rows = [(MZ0, h0), (MZ0 + D13C + m1_mda * 1e-3, h0 * pred1 * m1x)]
    if m2:
        rows.append((MZ0 + 2.0042449, h0 * 0.0205 * m2x))
    rows += list(extra) + [(250.0 + k, 5.0) for k in range(5)]
    df = pd.DataFrame(rows, columns=["mz", "height"])
    df["peak_id"] = [f"p{i}" for i in range(len(df))]
    df["signal_to_noise"] = df["height"] / np.sqrt(df["height"] + 1.0)
    return df


def _score(df, *, tof=True, m1=None, massfree=False):
    rec = {"resolution": TOF, "edge": 1.0, "m1": m1} if tof else None
    out = score_candidates_local(df, [NEUTRAL], ["[M+NO3]-"], scoring=SC, tof_lines=rec)
    return float(out["ion_score_massfree" if massfree else "ion_score"].iloc[0]), out


def test_a_dim_over_tall_m1_is_neutral_on_a_tof_and_a_bright_one_well_above_the_model_is_charged():
    dim_tof, rows = _score(_spectrum(1000.0, m1x=1.9))
    dim_classic, _ = _score(_spectrum(1000.0, m1x=1.9), tof=False)
    assert dim_tof >= 0.95 and dim_tof > dim_classic + 0.05
    assert rows.loc[rows["iso_label"] == "13C", "sample_peak_id"].isna().all()   # reported unmatched
    assert (rows["compound_formula"] == NEUTRAL).all() and (rows["ion_formula"] == ION).all()
    bright_ok, _ = _score(_spectrum(1e5, m1x=1.0), m1=MODEL)
    bright_tall, _ = _score(_spectrum(1e5, m1x=1.6), m1=MODEL)                    # bright ceiling 1.2
    assert bright_tall < bright_ok - 0.05


def _m1_pred():
    """The scorer's own TOF M+1 prediction for ION (the full nominal +1 share, IsoSpec's 13C line)."""
    out = _score(_spectrum(1000.0))[1]
    return float(out.loc[out["iso_label"] == "13C", "rel_abundance"].iloc[0])


def _at(h0, ratio, m1=None):
    """The TOF score with the M+1 reading `ratio` x the scorer's own prediction."""
    df = _spectrum(h0)
    df.loc[1, "height"] = h0 * _m1_pred() * ratio
    df["signal_to_noise"] = df["height"] / np.sqrt(df["height"] + 1.0)
    return _score(df, m1=m1)[0]


@pytest.mark.parametrize("m1", [None, MODEL])
@pytest.mark.parametrize("h0", [300.0, 3000.0, 1e5])
def test_the_tof_score_never_rises_with_the_m1_excess(h0, m1):
    """An M+1 excess up to the run's ceiling costs nothing, inside the ratio test's band as past it; beyond the
    ceiling it is charged, never more than the line absent -- so the score never rises with the excess."""
    ratios = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.39, 1.41, 1.45, 1.5, 1.6, 1.8, 2.0, 2.5]
    scores = [_at(h0, r, m1) for r in ratios]
    for a, b in zip(scores, scores[1:]):
        assert b <= a + 1e-9
    assert scores[ratios.index(1.15)] == pytest.approx(scores[0], abs=1e-9)   # the model's typical reading


def test_a_true_line_at_the_typical_excess_outranks_a_monster_above_the_ceiling():
    for h0 in (3000.0, 1e5):
        true, monster = _at(h0, 1.25, MODEL), _at(h0, 1.5, MODEL)
        assert true > monster + 0.05
        assert _at(h0, 1.15, MODEL) >= 0.99
    # beyond the ceiling the excess over it is charged: just above a 1.2x bright ceiling, a little
    assert _at(1e5, 1.25, MODEL) < _at(1e5, 1.2, MODEL)


def test_the_m1_excess_rule_is_one_rule_with_or_without_a_width_model():
    """The M+1's allowance is the model's ceiling whatever the width: the model measures the floor and the +H
    neighbour together. Without a width model a 1.9x dim M+1 is still neutral; a bright 1.6x is charged."""
    judge = TM.LineJudge({"resolution": None, "edge": 1.0, "m1": MODEL}, np.array([MZ0]), np.array([1.0]))
    pred = TM.m1_ratio(ION)
    assert judge.verdict(MZ0 + D13C, MZ0, "13C", pred, 1000.0, 1.9 * pred) == "neutral"
    assert judge.verdict(MZ0 + D13C, MZ0, "13C", pred, 1e5, 1.6 * pred) == "classic"
    assert judge.allowance(MZ0 + 2.0042, MZ0, "18O", 0.02, 1e5) == 1.0          # no width: an M+2 excess counts


def test_an_isotope_listed_at_nominal_plus_1_is_not_counted_again_in_the_13c_line():
    """IsoSpec lists 29Si (5 % per Si) as its own line: the TOF 13C prediction takes on only the shares that
    are not listed, so a silicon ion's 29Si is predicted once."""
    df = pd.DataFrame({"mz": [284.04474], "height": [1e4], "peak_id": ["p0"], "signal_to_noise": [100.0]})
    out = score_candidates_local(df, ["C6H18O3Si3"], ["[M+NO3]-"], scoring=SC,
                                 tof_lines={"resolution": TOF, "edge": 1.0, "m1": None})
    classic = score_candidates_local(df, ["C6H18O3Si3"], ["[M+NO3]-"], scoring=SC)
    r = out.set_index("iso_label")["rel_abundance"]
    c = classic.set_index("iso_label")["rel_abundance"]
    added = r["13C"] - c["13C"]
    cnt = {"C": 6, "H": 18, "O": 6, "Si": 3, "N": 1}
    unlisted = TM.m1_ratio(cnt) - TM.R13C * 6 - 3 * TM.M1_PER_ATOM["Si"]
    assert any(str(k).startswith("29Si") for k in r.index)
    assert 0 <= added < 0.01 and added == pytest.approx(unlisted, abs=0.004)
    assert added < 3 * TM.M1_PER_ATOM["Si"] / 10                               # not the 15 % 29Si share again


def test_a_minor_line_s_centroid_never_feeds_the_mass_term_on_a_tof():
    on, _ = _score(_spectrum(1000.0))
    off, _ = _score(_spectrum(1000.0, m1_mda=4.0))                    # pulled toward the +H radical
    assert off == pytest.approx(on, abs=1e-9)
    assert _score(_spectrum(1000.0, m1_mda=4.0), tof=False)[0] < _score(_spectrum(1000.0), tof=False)[0] - 0.3


def test_an_m2_merged_with_its_h2_homologue_or_hidden_by_the_picker_is_neutral_a_resolvable_deficit_is_not():
    h0 = 1e5
    full, _ = _score(_spectrum(h0))
    homologue = _score(_spectrum(h0, m2=False, extra=[(MZ0 + 2 * TM.DH, 0.9 * h0)]))[0]   # 11.4 mDa off
    over_tall = _score(_spectrum(h0, m2x=3.0))[0]
    hidden = _score(_spectrum(h0, m2=False, extra=[(MZ0 + 1.95, 0.5 * h0)]))[0]          # 2 % under 10 % of it
    absent = _score(_spectrum(h0, m2=False))[0]
    deficit = _score(_spectrum(h0, m2x=0.3))[0]
    for s in (homologue, over_tall, hidden):
        assert s == pytest.approx(full, abs=1e-3)
    assert absent < full - 0.01 and deficit < full - 0.01
    assert _score(_spectrum(h0, m2=False, extra=[(MZ0 + 2 * TM.DH, 0.9 * h0)]), tof=False)[0] < full - 0.1


def test_without_a_tof_record_the_scorer_is_unchanged():
    df = _spectrum(1000.0, m1x=1.9, m1_mda=4.0)
    a = score_candidates_local(df, [NEUTRAL], ["[M+NO3]-"], scoring=SC)
    b = score_candidates_local(df, [NEUTRAL], ["[M+NO3]-"], scoring=SC, tof_lines=None)
    pd.testing.assert_frame_equal(a, b)


# --------------------------------------------------------------------------- wiring
def test_the_tof_record_rides_the_isotope_line_record_and_the_snapshot():
    sid = "tof-m1-wiring"
    try:
        IO.set_iso_scoring(sid, col="height")
        IO.set_tof_lines(sid, {"resolution": TOF, "edge": 1.0, "m1": None})
        iso = IO.iso_scoring(sid)
        assert iso["col"] == "height" and iso["resp"] is None and iso["tof"]["edge"] == 1.0
        IO.set_tof_lines(sid, None)
        assert "tof" not in IO.iso_scoring(sid)
    finally:
        IO.reset_iso_scoring(sid)


def test_the_stage_runs_only_on_a_tof_before_the_pre_pass_4_clamp_and_the_audit():
    names = [s.name for s in A._STAGES]
    assert names.index("tof_m1") < names.index("iso_env_pre4") < names.index("carbon_clamp_pre4")
    assert names.index("tof_m1_late") == names.index("audit_iso") - 1
    stage = A._STAGES[names.index("tof_m1")]

    class St:
        cfg = _cfg(tof=False)
    assert not stage.when(St)
    St.cfg = _cfg()
    assert stage.when(St)
    St.cfg.tof_m1_model = TM.prior_record()
    assert not stage.when(St)


def test_a_stand_in_reads_the_prior_until_the_stage_then_the_measured_sample_s_model():
    """A decoy arm inherits the measured sample's FINAL record (its fitted model) but is judged on that
    sample's schedule: the prior in passes 1-3, the inherited model -- for the clamps as for the scorer -- from
    the `tof_m1` stage on; it fits none of its own."""
    sid = "tof-m1-stand-in"
    IO._ISO_SCORING[sid] = {"col": "height", "resp": None, "tof": {"resolution": TOF, "edge": 1.0, "m1": MODEL}}
    IO._ISO_SCORING_INHERITED.add(sid)
    try:
        A._stand_in_tof_lines(sid, before_stage=True)
        assert IO.iso_scoring(sid)["tof"]["m1"] is None
        A._stand_in_tof_lines(sid, before_stage=True)                    # a re-run: still the prior
        assert IO.iso_scoring(sid)["tof"]["m1"] is None

        class St:
            sample_id = sid
            cfg = _cfg()
            led = _population_ledger(40)
            log = staticmethod(lambda *a: None)
        res = A._stage_tof_m1(St)
        assert St.cfg.tof_m1_model == MODEL and res == {"source": "fitted", "n": 30}
        assert IO.iso_scoring(sid)["tof"]["m1"] == MODEL
        assert IO.iso_scoring_inherited(sid)
    finally:
        IO._ISO_SCORING_INHERITED.discard(sid)
        IO._ISO_SCORING.pop(sid, None)


def test_batch_summary_reports_the_files_models():
    fitted = dict(MODEL)
    rec = AB._tof_m1_summary([{"tof_m1": fitted}, {"tof_m1": TM.prior_record()}, {"tof_m1": None}])
    assert rec["files"] == {"fitted": 1, "prior": 1} and rec["ceiling_bright"] == [1.2]
    assert rec["ceiling_dim"] == [6.0] and rec["n_points"] == [30, 0]
    assert AB._tof_m1_summary([{"tof_m1": None}, {}]) is None
    assert math.isclose(TM.typical(MODEL, 3.5), 1.05)


def test_the_residual_carbon_bracket_keeps_the_true_count_under_an_over_tall_tof_m1():
    from peaky.assignment import residual as RS
    pred = 10 * IR.R13C_RAW
    led = L.new_ledger(pd.DataFrame([
        dict(peak_id="M", mz=310.078, height=50.0, area=1.0, signal_to_noise=10.0),
        dict(peak_id="S", mz=310.078 + D13C, height=2.0 * pred * 50.0, area=1.0, signal_to_noise=3.0)]))
    sid = "tof-m1-residual"
    try:
        IO.set_iso_scoring(sid, col="height")
        lo, hi = RS._carbon_clamp(led, "M", sid)
        assert lo > 10                                                  # the raw bracket reads ~C20
        IO.set_tof_lines(sid, {"resolution": TOF, "edge": 1.0, "m1": None})
        lo_t, hi_t = RS._carbon_clamp(led, "M", sid)
        assert lo_t <= 10 and hi_t == hi                                # a dim TOF line 2x high: C10 searched
    finally:
        IO.reset_iso_scoring(sid)
