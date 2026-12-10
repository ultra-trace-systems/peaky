"""The Orbitrap level window beyond the batch lock model's reach (levels.lockreach, context, competitors, source;
assign_batch._levels_mass_axis hands the record to a batch's own levels).

A lock model corrects peak m/z only inside its scope; a sub-ppm model's edge carry moves the scorer's centre of
every line up to reach_da beyond its first / last lock by the axis there (masscal.edge_carry_at). The levels
judge in the same frame:

  * in the lock domain (a hole or a gap between segments included): the window as before, the level as before;
  * carried (the scorer's own test) and the side's carry passes its check: the window centre is the carried
    centre -- the run centre + the carry at the pooled m/z, each file's centre + the carry at its m/z (the
    per-file probes, the alternatives' file windows, the committed reading's z and the candidates' order);
  * past the carry's reach, under a model with no carry, on a frame batch (the scorer's per-item frame map carries
    none), or carried by a side whose carry fails its check: judged exactly as on the base (no cap, no level rule;
    the 5a lock-reach cap was dropped);
  * a TOF, an unapplied (axis_ok) model and a run without a mass axis have no lock reach.

Synthetic, offline.
"""
import numpy as np
import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment import ledger as L
from peaky.assignment import masscal as MC
from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import context as CX
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import lockreach as LR
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import source as SRC
from peaky.batch import axisframe as AF
from peaky.batch import axislock as AL
from peaky.chem import chemistry as C
from peaky.chem.resolution import Resolution

ORBI = Resolution(coef=0.002 / 200 ** 1.5, exponent=1.5, offset=0.0).as_dict()
TOF = Resolution(coef=200 / 9000 / 200 ** 1.0, exponent=1.0, offset=0.0).as_dict()
LO, HI = 120.0, 200.0
SHIFT = -0.6                        # the measured axis (ppm): removed in the scope, kept outside it
MU, SIGMA = 0.02, 0.15              # every file's level window (a second file: MU2)
MU2 = 0.40
K = CX.K_SIGMA
# CHO acids [M-H]- (odd nominal masses, no line on another's 13C)
IN_SPAN = ["C5H8O4", "C8H10O2", "C7H12O3"]                         # m/z 131-143
ABOVE = ["C9H14O5", "C9H16O5", "C8H14O6", "C13H20O2"]              # m/z 201-207: within 30 Da of the last lock
BELOW = ["C4H6O3", "C4H8O3", "C7H8O"]                              # m/z 101-107: within 30 Da of the first lock
FAR = ["C14H22O4"]                                                 # m/z 253: 53 Da past the last lock


def _rec(v_lo=SHIFT, v_hi=SHIFT, reach=30.0) -> dict:
    return {"reach_da": reach, "slack_ppm": AL.SCOPE_SLACK_PPM,
            "below": {"mz": LO, "ppm": v_lo, "model_ppm": v_lo, "n_locks": 0},
            "above": {"mz": HI, "ppm": v_hi, "model_ppm": v_hi, "n_locks": 0}}


def _model(carry=True, holes=(), shift=SHIFT) -> AL.AxisModel:
    m = AL.AxisModel(segments=[{"kind": "spline", "lo": LO, "hi": HI, "n": 12, "x": np.array([LO, HI]),
                                "y": np.array([shift, shift]), "holes": [list(h) for h in holes]}], n_locks=12)
    if carry:
        m.stats["edge_carry"] = _rec()
    return m


def _mass_axis(carry=True, applied=True, holes=(), verdict="axis_trend", top_carry=None) -> dict:
    """A batch_summary['mass_axis'] record of a lock model (the scorer's carry is the model's own record;
    ``top_carry`` sets the top-level key alone)."""
    m = _model(carry, holes)
    out = {"mode": "auto", "applied": applied, "verdict": verdict, "model": "locks", "wave": m.as_dict(),
           "scope_mz": [LO, HI], "locks": {"n": 12}, "max_abs_ppm": abs(SHIFT)}
    if carry or top_carry:
        out["edge_carry"] = _rec()
    return out


def _frame_axis(inner_carry=True) -> dict:
    """A frame batch's record: zero band steps around the lock model (its inner model's stats carry an edge-carry
    record when ``inner_carry``, as assign_batch._lock_model writes it on a sub-ppm W model)."""
    B0, C0, PERIOD, PHASE = 6.78e7, -3.40e8, 16.28, 8.14
    item = AF.FrameItem(sample_item_id="f1", B=B0, C=C0, period=PERIOD, phase=PHASE, k0=30, d=np.zeros(20),
                        measured=np.ones(20, bool), zone_khz=0.0)
    fs = AF.FrameSet(items={"f1": item}).with_inner(_model(inner_carry))
    out = {"mode": "auto", "applied": True, "verdict": "axis_trend", "model": "frame", "wave": fs.as_dict(),
           "scope_mz": [LO, HI]}
    if inner_carry:
        out["edge_carry"] = _rec()          # a raw model's carry left at the top level: no item is scored under it
    return out


def _served(n, a="[M-H]-", off=0.0, mu=MU) -> float:
    """A line's served m/z: corrected (on theory + the file centre) in the scope, measured (+ SHIFT) outside it;
    `off` ppm more."""
    th = C.ion_mz(n, a)
    ppm = mu + off + (SHIFT if not (LO <= th <= HI) else 0.0)
    return th * (1 + ppm * 1e-6)


D13C = 1.0033548
R13C = 0.010816                     # 13C / 12C


def _file(names, off=None, mu=MU):
    """A file: each reading's M0 line committed, its 13C line (at the M0's own offset) left uncommitted. ``names``:
    neutrals ([M-H]-) or (neutral, adduct) pairs."""
    off = off or {}
    na = [(x, "[M-H]-") if isinstance(x, str) else tuple(x) for x in names]
    mz = [_served(n, a, off=off.get(n, 0.0), mu=mu) for n, a in na]
    nc = [dict(C.parse_formula(n)).get("C", 0) for n, _a in na]
    led = L.new_ledger(pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(na))]
                                     + [f"c{i}" for i in range(len(na))],
                                     "mz": mz + [m + D13C * (1 + (m - C.ion_mz(n, a)) / m)
                                                 for m, (n, a) in zip(mz, na)],
                                     "height": [1e5] * len(na) + [1e5 * k * R13C for k in nc]}))
    for i, (n, a) in enumerate(na):
        g = C.adduct_group(a)
        cnt = dict(C.parse_formula(n))
        for el, v in g.items():
            cnt[el] = cnt.get(el, 0) + v
        ion = C.format_formula({el: v for el, v in cnt.items() if v})
        L.commit_assignment(led, f"p{i}", neutral_formula=n, adduct=a, ion_formula=ion, ion_score=0.9,
                            compound_score=0.9, ppm_error=0.0, pass_no=1, method="cheminfo+grid",
                            confidence="Good", commentary="x")
    led["tier"] = np.where(led["role"] == "M0", "Assigned", "")
    return led


def _summary(mass_axis=None, resolution=ORBI, mus=(("f1", MU),)) -> dict:
    s = dict(reagent="NO3", context="ambient-air", reflists_active=[], resolution=resolution,
             per_file=[dict(sample_id=sid, height_gate_cps=1e3, degeneracy_cal={"mu": mu, "sigma": SIGMA})
                       for sid, mu in mus])
    if mass_axis is not None:
        s["mass_axis"] = mass_axis
    return s


ALL = IN_SPAN + ABOVE + BELOW + FAR
TWO = (("f1", MU), ("f2", MU2))


def _ctx(mass_axis=None, off=None, names=ALL, resolution=ORBI, mus=(("f1", MU),)):
    s = _summary(mass_axis, resolution, mus)
    pf = {sid: _file(names, off, mu) for sid, mu in mus}
    return CX.build_run_context(s, pf, CX.run_windows(s, pf), nmin=1)


def _mz(n, mu=MU):
    return _served(n, mu=mu)


# --------------------------------------------------------------------------- the window choice
def test_inside_the_lock_domain_the_window_is_unchanged():
    ctx = _ctx(_mass_axis())
    assert ctx.lock_reach is not None
    m = _mz(IN_SPAN[0])
    assert ctx.lock_reach.state(m) == (LR.IN_SPAN, 0.0)
    assert ctx.window_at(m) == ctx.run_window == (pytest.approx(MU), pytest.approx(SIGMA))
    assert ctx.file_window("f1", m) == ctx.windows["f1"]
    assert ctx.lock_reach.check_text(m) == ""


def test_within_the_carry_reach_the_window_centre_is_the_carried_centre():
    ctx = _ctx(_mass_axis())
    for n in ABOVE + BELOW:
        m = _mz(n)
        st, c = ctx.lock_reach.state(m)
        assert st == LR.CARRIED and c == pytest.approx(SHIFT)
        mu, sg = ctx.window_at(m)                       # the pooled probe: the run centre + the carry
        assert mu == pytest.approx(MU + SHIFT) and sg == pytest.approx(SIGMA)
        mu_f, sg_f = ctx.file_window("f1", m)           # a file's probe: its own centre + the carry at its m/z
        assert mu_f == pytest.approx(MU + SHIFT) and sg_f == pytest.approx(SIGMA)
    # the scorer's own centre at the same line (masscal.carried_centre): the same number
    assert ctx.window_at(_mz(ABOVE[0]))[0] == pytest.approx(MC.carried_centre(_rec(), MU, _mz(ABOVE[0])))


def test_each_file_takes_its_own_centre_plus_the_carry():
    ctx = _ctx(_mass_axis(), mus=TWO)
    m1, m2 = _mz(ABOVE[0]), _mz(ABOVE[0], mu=MU2)
    assert ctx.windows["f1"][0] == pytest.approx(MU) and ctx.windows["f2"][0] == pytest.approx(MU2)
    assert ctx.file_window("f1", m1)[0] == pytest.approx(MU + SHIFT)
    assert ctx.file_window("f2", m2)[0] == pytest.approx(MU2 + SHIFT)
    assert ctx.window_at(m1)[0] == pytest.approx(ctx.run_window[0] + SHIFT)
    assert ctx.file_window("f2", _mz(IN_SPAN[0], mu=MU2)) == ctx.windows["f2"]


def test_beyond_the_carry_reach_the_window_is_the_base_window():
    ctx = _ctx(_mass_axis())
    m = _mz(FAR[0])
    assert ctx.lock_reach.state(m) == (LR.OUTSIDE, 0.0)
    assert ctx.window_at(m) == ctx.run_window and ctx.file_window("f1", m) == ctx.windows["f1"]
    assert ctx.lock_reach.check_text(m) == ""


def test_a_carry_that_fails_its_check_carries_nothing():
    # the carried Assigned readings above sit 0.3 ppm off the carried centre (> CARRY_CHECK_PPM); below they agree
    ctx = _ctx(_mass_axis(), off={n: -0.3 for n in ABOVE})
    chk = ctx.lock_reach.check
    assert chk["above"]["ok"] is False and chk["above"]["n_pairs"] == len(ABOVE)
    assert chk["above"]["resid_ppm"] == pytest.approx(-0.3, abs=1e-6)
    assert chk["above"]["rows_ppm"] == pytest.approx(-0.3, abs=1e-6)
    assert chk["above"]["mean_ppm"] == pytest.approx(-0.3, abs=1e-6)
    assert chk["above"]["se_ppm"] == pytest.approx(0.0, abs=1e-6)
    assert chk["below"]["ok"] is True and abs(chk["below"]["resid_ppm"]) < 1e-6
    assert ctx.lock_reach.state(_mz(ABOVE[0])) == (LR.OUTSIDE, 0.0)
    assert ctx.window_at(_mz(ABOVE[0])) == ctx.run_window
    assert ctx.lock_reach.state(_mz(BELOW[0]))[0] == LR.CARRIED          # the other side stands
    assert "passes its check" in ctx.lock_reach.check_text(_mz(BELOW[0]))
    txt = ctx.lock_reach.check_text(_mz(ABOVE[0]))
    assert "fails its check" in txt and "-0.300 ppm" in txt and f"median of {len(ABOVE)} pair medians" in txt


def _se(offs):
    """The check's SE of the median of the pairs' medians (one file: each pair's median is its own offset)."""
    v = np.asarray(offs, float)
    return LR.SE_MEDIAN * LR.MAD_SIGMA * float(np.median(np.abs(v - np.median(v)))) / np.sqrt(len(v))


@pytest.mark.parametrize("offs, ok", [
    # large AND significant: median -0.275 ppm (> 0.1), SE 0.046 (2 SE 0.093 < 0.275): fails
    ((-0.35, -0.30, -0.25, -0.20), False),
    # large but within 2 SE: median -0.15 ppm (> 0.1), SE 0.372 (2 SE 0.743 > 0.15): passes
    ((-0.90, -0.20, -0.10, +0.60), True),
    # small and significant: median -0.08 ppm (<= 0.1), SE 0.009 (2 SE 0.019 < 0.08): passes
    ((-0.09, -0.08, -0.08, -0.07), True),
    # small, SE 0 (every pair the same): passes
    ((-0.05, -0.05, -0.05, -0.05), True),
])
def test_the_check_fails_only_past_the_ppm_limit_and_past_two_standard_errors(offs, ok):
    ctx = _ctx(_mass_axis(), off=dict(zip(ABOVE, offs)))
    chk = ctx.lock_reach.check["above"]
    res, se = float(np.median(offs)), _se(offs)
    assert chk["resid_ppm"] == pytest.approx(res, abs=1e-6) and chk["se_ppm"] == pytest.approx(se, abs=1e-6)
    # the rule itself: fails iff |median| > CARRY_CHECK_PPM and |median| > CARRY_CHECK_SE x SE
    assert LR.CARRY_CHECK_PPM == 0.1 and LR.CARRY_CHECK_SE == 2.0
    assert ok is not (abs(res) > LR.CARRY_CHECK_PPM and abs(res) > LR.CARRY_CHECK_SE * se)
    assert chk["ok"] is ok
    st = ctx.lock_reach.state(_mz(ABOVE[0]))[0]
    assert st == (LR.CARRIED if ok else LR.OUTSIDE)
    txt = chk["text"]
    assert ("passes its check" if ok else "fails its check") in txt
    if ok and abs(res) > LR.CARRY_CHECK_PPM:
        assert "within 2 SE" in txt
    if not ok:
        assert "more than 0.1 ppm and more than 2 SE" in txt


def test_the_check_reads_each_file_off_its_own_carried_centre():
    # two files 0.38 ppm apart, each reading on its own centre + the carry: the check passes on both sides
    ctx = _ctx(_mass_axis(), mus=TWO)
    assert ctx.lock_reach.check["above"]["ok"] is True and ctx.lock_reach.check["below"]["ok"] is True
    assert abs(ctx.lock_reach.check["above"]["resid_ppm"]) < 1e-6
    assert ctx.lock_reach.check["above"]["n_rows"] == 2 * len(ABOVE)


def test_too_few_carried_pairs_leave_the_check_unrun_and_the_carry_standing():
    ctx = _ctx(_mass_axis(), names=IN_SPAN + ABOVE[:2], off={n: -0.3 for n in ABOVE})
    chk = ctx.lock_reach.check["above"]
    assert chk["ok"] is None and chk["n_pairs"] == 2 and "check not run" in chk["text"]
    assert ctx.lock_reach.state(_mz(ABOVE[0]))[0] == LR.CARRIED
    assert "check not run" in ctx.lock_reach.check_text(_mz(ABOVE[0]))


def test_a_hole_counts_as_inside_and_a_model_without_a_carry_carries_nothing():
    ctx = _ctx(_mass_axis(holes=[(150.0, 160.0)]), names=IN_SPAN + ["C7H10O4"])   # [M-H]- 157.05: in the hole
    m = C.ion_mz("C7H10O4", "[M-H]-") * (1 + (MU + SHIFT) * 1e-6)
    assert ctx.lock_reach.state(m) == (LR.IN_SPAN, 0.0)
    assert ctx.window_at(m) == ctx.run_window
    ctx = _ctx(_mass_axis(carry=False))
    assert ctx.lock_reach.state(_mz(ABOVE[0])) == (LR.OUTSIDE, 0.0)


def test_the_carry_is_the_scorers_own_record_not_the_top_level_key():
    # io_mascope.axis_edge_carry reads the per-item fit's own record: a top-level edge_carry alone carries nothing
    lr = _ctx(_mass_axis(carry=False, top_carry=True)).lock_reach
    assert lr.carry is None and lr.state(_mz(ABOVE[0]))[0] == LR.OUTSIDE
    assert LR.scorer_carry(_model(True)) == _rec() and LR.scorer_carry(_model(False)) is None


def test_a_frame_batch_judges_on_the_inner_model_and_carries_nothing(monkeypatch):
    """The scorer serves each item its FrameItem (no edge carry: io_mascope.axis_edge_carry is None), so the levels
    carry nothing on a frame batch, though the inner model's stats and the top level hold a record."""
    ma = _frame_axis(inner_carry=True)
    lr = _ctx(ma).lock_reach
    assert lr is not None and lr.frame_inner and lr.carry is None and lr.check == {}
    assert (lr.lo, lr.hi) == (LO, HI)
    assert lr.state(_mz(IN_SPAN[0]))[0] == LR.IN_SPAN
    assert lr.state(_mz(ABOVE[0])) == (LR.OUTSIDE, 0.0)
    # the scorer's side of the same record
    from peaky.io import io_mascope as IO
    try:
        IO.set_axis_correction(["f1"], ma["wave"])
        assert IO.axis_edge_carry("f1") is None
    finally:
        IO.clear_axis_correction(["f1"])


def test_the_served_image_of_the_domain_is_in_span():
    # a +10 ppm model: a peak measured just inside the first lock is served below it (past the domain's slack) --
    # still the lock domain
    m = _model(carry=False, shift=10.0)
    r = LO + 0.0003
    c = r * (1 - 10.0e-6)
    assert c < LO * (1 - AL.SCOPE_SLACK_PPM * 1e-6)
    assert LR.LockReach(model=m, carry=None, check={}).state(c)[0] == LR.IN_SPAN


def test_no_lock_reach_without_an_applied_lock_model_or_on_a_tof():
    assert _ctx(_mass_axis(applied=False, verdict="axis_ok")).lock_reach is None   # axis_ok: nothing corrected
    assert not hasattr(LR, "AXIS_OK_REACH")                                        # no axis_ok variant
    assert _ctx(None).lock_reach is None
    assert LR.lock_reach_of({"mass_axis": {"applied": True, "wave": {"kind": "tof_axis"}}}, {}, {}) is None
    from peaky.batch.tofaxis import TofAxis
    ax = TofAxis(a=0.4, s=0.08, m0=220.0, sigma=2.0, first=80.0, last=300.0, n=20, model="hinge")
    ma = dict(_mass_axis(), tof_axis={"fitted": True, **ax.as_dict()})
    ctx = _ctx(ma, resolution=TOF)
    assert ctx.lock_reach is None and ctx.tof_axis is not None


def test_an_unreadable_record_is_logged_and_gives_no_lock_reach():
    from loguru import logger
    seen = []
    hid = logger.add(lambda m: seen.append(str(m)), level="WARNING")
    try:
        bad = {"applied": True, "wave": {"model": "locks", "segments": "not a segment list"}}
        assert LR.lock_reach_of({"mass_axis": bad}, {}, {}) is None
    finally:
        logger.remove(hid)
    assert any("lock-model record could not be read" in s for s in seen)


# --------------------------------------------------------------------------- the carried windows in the competitors
def _pair(ctx, n, alts=()):
    obs = [dict(sid=sid, mz=_served(n, mu=ctx.windows[sid][0]), h=1e5, area=1e5, pid="p0", ppm=0.0)
           for sid in sorted(ctx.windows)]
    return dict(key=(n, "[M-H]-"), pairkey=f"{n}|[M-H]-", mz=float(np.median([o["mz"] for o in obs])), ion=n,
                ppm=np.nan, obs=obs, alts=list(alts), own_pk={})


def test_the_per_file_probes_enumerate_in_each_files_carried_window(monkeypatch):
    ctx = _ctx(_mass_axis(), mus=TWO)
    calls = []
    sp = type(ctx.space)
    orig = sp.enumerate

    def spy(self, mz, lo, hi, chans):
        calls.append((mz, lo, hi))
        return orig(self, mz, lo, hi, chans)
    monkeypatch.setattr(sp, "enumerate", spy)
    pr = _pair(ctx, ABOVE[0])
    CP.build_candidates(ctx, pr, want_alts=False)
    mu_r, sg = ctx.run_window[0] + SHIFT, SIGMA
    got = {round(m, 7): (lo, hi) for m, lo, hi in calls}
    assert got[round(pr["mz"], 7)] == (pytest.approx(mu_r - K * sg), pytest.approx(mu_r + K * sg))
    for o, mu in zip(pr["obs"], (MU, MU2)):
        assert got[round(o["mz"], 7)] == (pytest.approx(mu + SHIFT - K * sg), pytest.approx(mu + SHIFT + K * sg))


def test_an_alternative_counts_where_its_files_carried_window_holds_it():
    ctx = _ctx(_mass_axis(), mus=TWO)
    run_c, f2_c = ctx.run_window[0] + SHIFT, MU2 + SHIFT
    assert f2_c + K * SIGMA > run_c + K * SIGMA + 0.1
    inside_f2 = f2_c + K * SIGMA - 0.05            # in f2's carried window, past the run's carried window
    uncarried_only = MU2 + 0.05                    # in f2's bare window only
    assert not (run_c - K * SIGMA <= uncarried_only <= f2_c + K * SIGMA)
    alts = [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=inside_f2), False, "f2"),
            (dict(formula="C12H24O2", adduct="[M-H]-", ppm=uncarried_only), False, "f2")]
    cands, n_alt, _o, _t = CP.build_candidates(ctx, _pair(ctx, ABOVE[0], alts))
    names = [c["name"] for c in cands[1:]]
    assert "C11H20O3 [M-H]-" in names and "C12H24O2 [M-H]-" not in names and n_alt == 1


def test_the_candidates_are_tested_in_order_of_distance_from_the_carried_centre(monkeypatch):
    ctx = _ctx(_mass_axis())
    c_mu = MU + SHIFT
    near_run, near_carry = c_mu + 0.38, c_mu - 0.32         # nearer the run centre / nearer the carried centre
    assert abs(near_run - MU) < abs(near_carry - MU) and abs(near_carry - c_mu) < abs(near_run - c_mu)
    alts = [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=near_run), False, "f1"),
            (dict(formula="C12H24O2", adduct="[M-H]-", ppm=near_carry), False, "f1")]
    seen = []
    orig = CP.LN.q1_isotopes

    def spy(ctx_, pr, cands, nmin):
        seen.append([c["name"] for c in cands])
        return orig(ctx_, pr, cands, nmin)
    monkeypatch.setattr(CP.LN, "q1_isotopes", spy)
    pr = _pair(ctx, ABOVE[0], alts)
    CP._q1_serial(ctx, {pr["key"]: pr}, 1)
    assert seen and seen[0][1:3] == ["C12H24O2 [M-H]-", "C11H20O3 [M-H]-"]



# --------------------------------------------------------------------------- the level: the base's past the carry
def _level(mass_axis, off=None, names=ALL, mus=(("f1", MU),), mode="adapted"):
    s = _summary(mass_axis, mus=mus)
    pf = {sid: _file(names, off, mu) for sid, mu in mus}
    src = EV.source_from_frames(pf, run_inputs=SRC.RunInputs(summary=s), mode=mode)
    return EV.level_source(src).set_index(["neutral_formula", "adduct"]).xs("[M-H]-", level="adduct",
                                                                             drop_level=False) \
        .reset_index(level="adduct")


#: the level columns a reading past the carry must read exactly as on the base (no lock model)
LEVEL_COLS = ["evidence_level", "evidence", "would_lift", "competitors_left", "tags", "tag_kinds", "inpass_level",
              "anchor_kind", "claim"]


def _same_as_base(after, base, names):
    for n in names:
        got = {c: str(after.loc[n, c]) for c in LEVEL_COLS}
        want = {c: str(base.loc[n, c]) for c in LEVEL_COLS}
        assert got == want, (n, got, want)


def test_no_lock_reach_reason_or_ceiling_is_left():
    assert not hasattr(DC, "ORBI_REACH_REASON") and not hasattr(DC, "ORBI_REACH_WHY")
    assert not hasattr(LR, "BEYOND")
    assert "orbi_beyond_reach" not in SRC.ORBI_REACH_COLUMNS and "orbi_reach_why" not in SRC.ORBI_REACH_COLUMNS
    out = _level(_mass_axis(), off={n: -0.3 for n in ABOVE})
    assert not any("lock reach" in str(t) for t in out["tags"]) and not any("5a ceiling" in str(t) and "Orbitrap"
                                                                            in str(t) for t in out["tag_kinds"])
    assert not any("lock model's reach" in str(e) for e in out["evidence"])
    assert "orbi_beyond_reach" not in out.columns and "orbi_reach_why" not in out.columns


def test_past_the_carry_reach_the_pair_keeps_the_base_level():
    after = _level(_mass_axis())
    base = _level(None)
    far = after.loc[FAR[0]]
    assert far.orbi_axis_state == LR.OUTSIDE and float(far.orbi_carry_ppm) == 0.0 and far.orbi_carry_check == ""
    assert far.evidence_level == base.loc[FAR[0], "evidence_level"] != "5a"   # no cap: the base level
    _same_as_base(after, base, FAR + IN_SPAN)


def test_a_failed_carry_leaves_its_side_at_the_base_level():
    off = {n: -0.3 for n in ABOVE}
    after = _level(_mass_axis(), off=off)
    base = _level(None, off=off)
    for n in ABOVE:
        r = after.loc[n]
        assert r.orbi_axis_state == LR.OUTSIDE and float(r.orbi_carry_ppm) == 0.0
        assert "fails its check" in r.orbi_carry_check            # the check is still on the row
    _same_as_base(after, base, ABOVE + FAR + IN_SPAN)


def test_a_reading_in_a_lock_hole_keeps_the_base_level():
    hole = "C7H10O4"                                            # [M-H]- 157.05
    names = IN_SPAN + [hole]
    after = _level(_mass_axis(holes=[(150.0, 160.0)]), names=names)
    base = _level(None, names=names)
    assert after.loc[hole, "orbi_axis_state"] == LR.IN_SPAN
    _same_as_base(after, base, names)


def test_a_model_without_an_edge_carry_record_keeps_every_base_level():
    after = _level(_mass_axis(carry=False))
    base = _level(None)
    assert set(after.loc[ABOVE + BELOW + FAR, "orbi_axis_state"]) == {LR.OUTSIDE}
    _same_as_base(after, base, ALL)


def test_a_frame_batch_keeps_every_base_level():
    after = _level(_frame_axis(inner_carry=True))
    base = _level(None)
    _same_as_base(after, base, ALL)


def test_an_axis_ok_run_outside_its_lock_span_keeps_every_base_level():
    unapplied = _level(_mass_axis(carry=False, applied=False, verdict="axis_ok"))
    base = _level(None)
    assert not any(c.startswith("orbi_") for c in unapplied.columns)
    _same_as_base(unapplied, base, ALL)
    assert unapplied[LEVEL_COLS].equals(base[LEVEL_COLS])


def test_the_carried_and_in_span_pairs_read_their_own_facts(monkeypatch):
    # 11 readings: under the run's own 13C band's 15 (Q4); the band's size is not this test's subject
    monkeypatch.setattr(LN, "C13_BAND_MIN_N", 5)
    out = _level(_mass_axis())
    for n in ABOVE + BELOW + IN_SPAN:
        r = out.loc[n]
        assert r.evidence_level == "4a", (n, r.evidence_level, r.evidence)
    assert set(out.loc[ABOVE + BELOW, "orbi_axis_state"]) == {LR.CARRIED}
    assert set(out.loc[IN_SPAN, "orbi_axis_state"]) == {LR.IN_SPAN}
    assert all("passes its check" in out.loc[n, "orbi_carry_check"] for n in ABOVE + BELOW)
    assert set(out.loc[IN_SPAN, "orbi_carry_check"]) == {""}


def test_a_carried_reading_sits_on_its_own_window():
    out = _level(_mass_axis(), mus=TWO)
    for n in ABOVE + BELOW:
        r = out.loc[n]
        assert abs(float(r.committed_z_med)) < 1.0 and not bool(r.off_own_window)
        assert float(r.orbi_carry_ppm) == pytest.approx(SHIFT)


def test_without_a_lock_model_the_levels_and_columns_are_as_before():
    out = _level(None)
    assert not any(c.startswith("orbi_") for c in out.columns)


# a CH2 ladder [M-H]- across the last lock, anchored by its two members past the carry's reach (two routes each:
# [M-H]- + [M+NO3]-; read at the in-scope frame so the spacing agrees): the anchors past the reach and the in-span
# member read exactly as on the base
CHAIN = ["C9H16O4", "C10H18O4", "C11H20O4", "C12H22O4", "C13H24O4", "C14H26O4"]   # [M-H]- 187 ... 257
ANCHORS = ["C13H24O4", "C14H26O4"]


def test_a_ladder_anchored_past_the_reach_reads_as_on_the_base():
    names = CHAIN + [(n, "[M+NO3]-") for n in ANCHORS]
    off = {n: -SHIFT for n in ANCHORS}
    base = _level(None, names=names, off=off, mus=TWO, mode="run")
    after = _level(_mass_axis(), names=names, off=off, mus=TWO, mode="run")
    for n in ANCHORS:
        assert after.loc[n, "orbi_axis_state"] == LR.OUTSIDE
        assert base.loc[n, "inpass_level"] == SC.INPASS_ROUTES and after.loc[n, "inpass_level"] == SC.INPASS_ROUTES
    assert after.loc["C9H16O4", "orbi_axis_state"] == LR.IN_SPAN
    assert "ladder" in base.loc["C9H16O4", "tag_kinds"] and base.loc["C9H16O4", "inpass_level"] == SC.INPASS_LADDER
    _same_as_base(after, base, ANCHORS + ["C9H16O4"])


# --------------------------------------------------------------------------- a one-file context, a batch's own levels
def test_a_one_file_source_in_the_main_runs_context_inherits_the_lock_reach():
    s = _summary(_mass_axis())
    pf = {"f1": _file(ALL)}
    main = EV.source_from_frames(pf, run_inputs=SRC.RunInputs(summary=s), name="main")
    one = EV.source_from_frames({"f1": pf["f1"].copy()}, run_inputs=main.inputs, mode="adapted", name="one",
                                main=main)
    ctx = SRC.context_of(one)
    assert ctx is not SRC.context_of(main) and ctx.lock_reach is SRC.context_of(main).lock_reach
    out = EV.level_source(one).set_index("neutral_formula")
    assert out.loc[FAR[0], "orbi_axis_state"] == LR.OUTSIDE
    assert out.loc[ABOVE[0], "orbi_axis_state"] == LR.CARRIED


def test_a_batch_hands_its_own_levels_the_lock_model_record():
    """assign_batch builds the in-run levels from `_levels_mass_axis(axis_info)`, not from batch_summary.json: the
    lock model, its carry and its scope must reach them, so the in-run levels equal a re-level of the run dir."""
    from peaky.batch import assign_batch as AB
    full = _mass_axis()
    got = AB._levels_mass_axis(full)
    assert set(got) == set(LR.SUMMARY_KEYS) and got["wave"] == full["wave"] and got["wave"] is not full["wave"]
    assert LR.lock_reach_of({"mass_axis": got}, {}, {}) is not None
    assert AB._levels_mass_axis({"applied": False, "verdict": None, "skipped": "--mass-axis off"}) == {}
    assert AB._levels_mass_axis(None) == {}
    tof = {"fitted": True, "a": 0.4}
    assert AB._levels_mass_axis({**full, "tof_axis": tof}) == {"tof_axis": tof}
    assert AB._levels_mass_axis({**full, "tof_axis": {"fitted": False}}) == {}
    in_run = _level(got)
    re_level = _level(full)
    assert in_run.equals(re_level)
    assert "orbi_axis_state" in in_run.columns
