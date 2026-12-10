"""THE EVIDENCE TOP-UP planner (batch/topup.py): what it counts is the level test's.

Small synthetic merge views and pool series: line P = C12H22O4 [M+H]+ (13C line 0.131 x), read in
some files and stamped in others. The planner's constants are the levels' own objects; a file
counts where levels.lines.eval_candidate tests the line; candidates follow P's own S/N.
"""
import json

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment import ledger as L
from peaky.assignment import targeted as TGT
from peaky.assignment.levels import context as CX
from peaky.assignment.levels import lines as LN
from peaky.batch import topup as TU
from peaky.chem import chemistry as C
from peaky.chem.resolution import Resolution

P = ("C12H22O4", "[M+H]+")
MZ = C.ion_mz(*P)
R13 = 0.1313
D13C = 1.003355
GATE = 240.0
RP = Resolution.coerce(200_000)
SI_ALT = {"formula": "C9H22O3Si2", "adduct": "[M+H]+", "ppm": 0.3}   # not this ion: a competitor


def _peaks(sid, lines):
    """One file's peaks: `lines` = [(mz, height, S/N, key)], plus two far noise peaks (the scan edges)."""
    rows = [(MZ - 60.0, 300.0, 2.0, "edge"), (MZ + 60.0, 300.0, 2.0, "edge")] + list(lines)
    d = pd.DataFrame(rows, columns=["mz", "height", "signal_to_noise", "key"]).sort_values("mz")
    d["peak_id"] = [f"{sid}-{i}" for i in range(len(d))]
    d["sample_item_id"] = sid
    return d.reset_index(drop=True)


def _p_lines(h, sn, r13=R13, mz=MZ):
    return [(mz, h, sn, "P"), (mz + D13C, h * r13, sn * r13, "P13")]


def _ledger(pk, *, commit=True, alts=None, targets=None):
    led = L.new_ledger(pk[["peak_id", "mz", "height", "signal_to_noise"]])
    if commit:
        pid = pk.loc[pk["key"] == "P", "peak_id"]
        if len(pid):
            L.commit_assignment(led, pid.iloc[0], neutral_formula=P[0], adduct=P[1],
                                ion_formula=C.format_formula(EV.ion_composition(*P, None)) + "+",
                                ion_score=0.95, compound_score=0.95, ppm_error=0.1, pass_no=1,
                                method="cheminfo+grid", confidence="High", commentary="Pass 1", alternatives=alts)
    led["tier"] = led["tier"].astype(object)
    led.loc[led["role"] == L.ROLE_M0, "tier"] = "Assigned"
    if targets is not None:
        led[TGT.TARGET_COL] = True
        TGT.finalize(led, targets=targets)
    return led


def _stamp(pk):
    s = pk[["sample_item_id", "mz", "height", "signal_to_noise"]].copy()
    on = pk["key"] == "P"
    s["role"] = np.where(on, "M0", None)
    s["neutral_formula"] = np.where(on, P[0], None)
    s["adduct"] = np.where(on, P[1], None)
    return s


def _merged():
    return pd.DataFrame({"role": ["M0"], "neutral_formula": [P[0]], "adduct": [P[1]], "mz": [MZ],
                         "tier": ["Assigned"]})


def _plan(read: dict, unread: dict, *, full=(), targeted=(), alts=None, tried=frozenset(), scopes=None,
          stalled=None):
    """read / unread: sid -> peak frame. `targeted` = read sids run targeted on another unit (P outside
    their scope); `full` = read sids that ran in full."""
    ledgers = {}
    for sid, pk in read.items():
        if sid in targeted:
            ledgers[sid] = TGT.merge_view(_ledger(pk, alts=alts, targets=[[500.0, 500.0]]))
        else:
            ledgers[sid] = _ledger(pk, alts=alts)
    frames = [_stamp(pk) for pk in list(read.values()) + list(unread.values())]
    series = pd.concat(frames, ignore_index=True) if frames else _stamp(_peaks("none", []))
    pl = TU.Planner(rp=RP, x_edge=None, gate_cps=GATE)
    pl.update(series=series, ledgers=ledgers, read_gates={s: GATE for s in read})
    sc = scopes if scopes is not None else {s: TGT.scope_intervals(ledgers[s]) for s in targeted}
    return pl, pl.plan(_merged(), full_run=set(full), scopes=sc, tried=tried, stalled=stalled)


# --------------------------------------------------------------------------- the constants are the levels'
def test_the_constants_are_the_levels_own(monkeypatch):
    assert TU.nmin() == CX.NMIN_FILES
    c = TU.constants()
    assert (c["nmin"], c["det_x"], c["det_x_minor"], c["det_snr"]) == \
        (CX.NMIN_FILES, LN.DET_X, LN.DET_X_MINOR, LN.DET_SNR)
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {f"u{i}": _peaks(f"u{i}", _p_lines(40000 + 1000 * i, 200 + i)) for i in range(4)}
    _, plan = _plan(read, unread)
    r = plan["pairs"][f"{P[0]}|{P[1]}"]
    assert r["before"]["need"] == 1 and len(r["picks"]) == 1
    monkeypatch.setattr(CX, "NMIN_FILES", 4)              # the levels' minimum moves: so does need
    _, plan = _plan(read, unread)
    r = plan["pairs"][f"{P[0]}|{P[1]}"]
    assert r["before"]["need"] == 2 and len(r["picks"]) == 2


# --------------------------------------------------------------------------- detection: the level test's bars
def _one_file_count(h, sn):
    pl, _ = _plan({}, {})
    pk = _peaks("u", _p_lines(h, sn))
    series = _stamp(pk)
    pl.update(series=series, ledgers={}, read_gates={})
    hyp = TU.hypotheses(pl.ctx, {"key": P, "mz": MZ, "alts": []})[0]
    row = series[series["role"] == "M0"].assign(h_=lambda d: d["height"]).iloc[0]
    o = TU.anchor_obs(pl, "u", row)
    return TU.count_testable(pl.ctx, hyp, [o], "k")["13C"]


@pytest.mark.parametrize("h, sn, want", [
    (LN.DET_X * GATE / (R13 * TU.EFF) * 1.01, 1000.0, 1),     # just above DET_X x gate
    (LN.DET_X * GATE / (R13 * TU.EFF) * 0.99, 1000.0, 0),     # just under
    (1e5, LN.DET_SNR / (R13 * TU.EFF) * 1.01, 1),             # just above DET_SNR on the line
    (1e5, LN.DET_SNR / (R13 * TU.EFF) * 0.99, 0),             # just under
    (1e5, np.nan, 1),                                         # no S/N: the gate alone
])
def test_detection_is_the_frozen_test_at_its_edges(h, sn, want):
    assert _one_file_count(h, sn) == want


def test_a_shadowed_line_does_not_count():
    """A peak 1 FWHM from the 13C position at the line's height, nothing in its position window:
    the level test's probe calls it shadowed (untestable), so the file does not count."""
    pl, _ = _plan({}, {})
    fw = RP.fwhm(MZ + D13C)
    pk = _peaks("u", [(MZ, 1e5, 500, "P"), (MZ + D13C + fw, 1e5 * R13, 50, "x")])
    series = _stamp(pk)
    pl.update(series=series, ledgers={}, read_gates={})
    hyp = TU.hypotheses(pl.ctx, {"key": P, "mz": MZ, "alts": []})[0]
    row = series[series["role"] == "M0"].assign(h_=lambda d: d["height"]).iloc[0]
    assert TU.count_testable(pl.ctx, hyp, [TU.anchor_obs(pl, "u", row)], "k")["13C"] == 0


# --------------------------------------------------------------------------- hypotheses
def test_hypotheses_lines_and_competitors():
    ctx = TU.ProbeCtx(TU.Planner(rp=RP), rp=RP)
    h = TU.hypotheses(ctx, {"key": P, "mz": MZ, "alts": [(SI_ALT, False, "c1"),
                                                         ({"formula": "C12H22O4", "adduct": "[M+H]+"}, True, "c1")]})
    assert [x["kind"] for x in h] == ["committed", "competitor"]             # the same ion read again is no competitor
    assert any(L_["label"] == "13C" and L_["testable"] for L_ in h[0]["lines"])
    assert any(L_["label"] == "29Si" and L_["testable"] for L_ in h[1]["lines"])
    s = TU.hypotheses(ctx, {"key": ("C10H19O6PS2", "[M+H]+"), "mz": C.ion_mz("C10H19O6PS2", "[M+H]+"), "alts": []})
    assert {"13C", "34S"} <= {L_["label"] for L_ in s[0]["lines"] if L_["testable"]}
    # a pair with no testable line is never short
    hyps = [dict(name="x", kind="committed", lines=[], testable=False)]
    assert TU._state(hyps, [{}], 3) is None


def test_tof_uses_tof_lines():
    ctx = TU.ProbeCtx(TU.Planner(rp=RP), rp=RP, tof_axis=object())
    h = TU.hypotheses(ctx, {"key": P, "mz": MZ, "alts": []})
    assert not h[0]["testable"]                                        # a TOF never tests 13C


# --------------------------------------------------------------------------- short and need
def test_short_and_need_count_testable_read_files_only():
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250)),
            "c3": _peaks("c3", _p_lines(60000, 50))}                  # c3: line S/N under DET_SNR
    _, plan = _plan(read, {})
    r = plan["pairs"][f"{P[0]}|{P[1]}"]
    assert r["n_read"] == 3 and r["before"]["best"] == 2 and r["before"]["need"] == 1 and r["before"]["short"]
    read["c3"] = _peaks("c3", _p_lines(60000, 300))
    _, plan = _plan(read, {})
    assert not plan["pairs"][f"{P[0]}|{P[1]}"]["before"]["short"] and plan["n_short"] == 0


def test_a_weaker_competitor_makes_the_pair_short():
    """P's own 13C is testable in 3 files, the engine's silicon alternative's best line in 2
    of them (its 13C-free lines are weaker there): the pair is short on the competitor."""
    alt = {"formula": "C4H10N2O7", "adduct": "[M+H]+", "ppm": 0.3}    # a C4 ion: its 13C line is 4 x weaker
    read = {f"c{i}": _peaks(f"c{i}", _p_lines(h, sn)) for i, (h, sn) in enumerate([(2e5, 1000), (2e5, 1000),
                                                                                   (8000, 100)])}
    unread = {"u1": _peaks("u1", _p_lines(3e5, 1500))}
    _, plan = _plan(read, unread, alts=[alt])
    r = plan["pairs"][f"{P[0]}|{P[1]}"]
    assert r["before"]["own_best"] == 3
    assert r["before"]["short"] and r["before"]["limiting_kind"] == "competitor"
    assert [p[0] for p in r["picks"]] == ["u1"]


# --------------------------------------------------------------------------- candidates and their order
def test_candidates_follow_the_lines_own_signal_not_the_file_brightness():
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u_dim_line": _peaks("u_dim_line", _p_lines(9000, 120) + [(MZ - 30, 5e7, 9000, "tic")]),
              "u_b": _peaks("u_b", _p_lines(30000, 400)), "u_c": _peaks("u_c", _p_lines(90000, 350))}
    _, plan = _plan(read, unread)
    r = plan["pairs"][f"{P[0]}|{P[1]}"]
    assert [p[0] for p in r["picks"]] == ["u_b"] and r["stop"] == TU.STOP_REACHED
    assert plan["files"]["u_b"]["kind"] == TU.KIND_NEW


def test_ties_break_on_height_then_sample_id():
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u2": _peaks("u2", _p_lines(40000, 300)), "u1": _peaks("u1", _p_lines(40000, 300)),
              "u0": _peaks("u0", _p_lines(30000, 300))}
    _, plan = _plan(read, unread)
    assert [p[0] for p in plan["pairs"][f"{P[0]}|{P[1]}"]["picks"]] == ["u1"]


def test_full_run_files_are_never_candidates_targeted_files_are_reruns():
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250)),
            "full": _peaks("full", _p_lines(90000, 900)), "tgt": _peaks("tgt", _p_lines(80000, 800))}
    ledgers_full = _ledger(read["full"], commit=False)                 # ran in full, read P otherwise
    pl, _ = _plan({}, {})
    ledgers = {"c1": _ledger(read["c1"]), "c2": _ledger(read["c2"]), "full": ledgers_full,
               "tgt": TGT.merge_view(_ledger(read["tgt"], targets=[[500.0, 500.0]]))}
    series = pd.concat([_stamp(pk) for pk in read.values()], ignore_index=True)
    pl.update(series=series, ledgers=ledgers, read_gates={s: GATE for s in ledgers})
    sc = {"tgt": TGT.scope_intervals(ledgers["tgt"])}
    plan = pl.plan(_merged(), full_run={"full", "c1", "c2"}, scopes=sc)
    r = plan["pairs"][f"{P[0]}|{P[1]}"]
    assert [p[:2] for p in r["picks"]] == [("tgt", TU.KIND_RERUN)]
    # a targeted file whose merge scope already searched P's m/z is not re-run
    plan = pl.plan(_merged(), full_run={"full", "c1", "c2"}, scopes={"tgt": [[MZ - 0.01, MZ + 0.01]]})
    assert plan["pairs"][f"{P[0]}|{P[1]}"]["picks"] == []
    assert plan["pairs"][f"{P[0]}|{P[1]}"]["stop"] == TU.STOP_EXHAUSTED


def test_a_file_tried_in_an_earlier_round_is_skipped():
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 400)), "u2": _peaks("u2", _p_lines(40000, 300))}
    _, plan = _plan(read, unread, tried={(f"{P[0]}|{P[1]}", "u1")})
    assert [p[0] for p in plan["pairs"][f"{P[0]}|{P[1]}"]["picks"]] == ["u2"]


def test_exhausted_when_no_further_file_can_test_the_line():
    """The next files' S/N puts the 13C line under DET_SNR: none is taken, the walk ends there."""
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 60)), "u2": _peaks("u2", _p_lines(40000, 30))}
    _, plan = _plan(read, unread)
    r = plan["pairs"][f"{P[0]}|{P[1]}"]
    assert r["picks"] == [] and r["stop"] == TU.STOP_EXHAUSTED and r["n_candidates"] == 0
    assert plan["files"] == {}


# --------------------------------------------------------------------------- grouping
def test_one_file_picked_by_many_lines_runs_once_with_every_span():
    spans = [[100.0 + i, 100.0 + i + 1e-4, 99.5 + i, 100.5 + i] for i in (3, 1, 4, 0, 2)]
    t = TU.target_rows(spans)
    assert t.shape == (5, 4) and list(t[:, 0]) == sorted(t[:, 0])


def test_span_limits_stop_halfway_to_the_neighbouring_merged_line():
    m = pd.DataFrame({"role": ["M0"] * 3, "neutral_formula": ["A", P[0], "B"], "adduct": [P[1]] * 3,
                      "mz": [MZ - 0.004, MZ, MZ + 0.010], "tier": ["Assigned"] * 3})
    cand = {P: pd.DataFrame({"mz": [MZ - 1e-4, MZ + 2e-4]})}
    lo, hi, lo_lim, hi_lim = TU.pair_spans(cand, m)[P]
    assert (lo, hi) == pytest.approx((MZ - 1e-4, MZ + 2e-4))
    assert lo_lim == pytest.approx(MZ - 0.002) and hi_lim == pytest.approx(MZ + 0.005)
    # the merge scope of a ledger on that target keeps P and its 13C child, never the neighbour 4 mDa below
    pk = _peaks("f", _p_lines(5e4, 300) + [(MZ - 0.004, 5e4, 300, "A")])
    led = L.new_ledger(pk[["peak_id", "mz", "height"]])
    for key, n in (("P", P[0]), ("A", "C11H18O5")):
        pid = pk.loc[pk["key"] == key, "peak_id"].iloc[0]
        L.commit_assignment(led, pid, neutral_formula=n, adduct=P[1], ion_score=0.9, compound_score=0.9,
                            ppm_error=0.1, pass_no=1, method="m", confidence="High", commentary="c")
    kid = pk.loc[pk["key"] == "P13", "peak_id"].iloc[0]
    led.loc[led["peak_id"] == kid, ["role", "parent_peak_id"]] = [L.ROLE_ISO,
                                                                   pk.loc[pk["key"] == "P", "peak_id"].iloc[0]]
    sc = TGT.merge_scope(led, TU.target_rows([[lo, hi, lo_lim, hi_lim]]))
    kept = set(pk.set_index("peak_id").loc[led.loc[sc, "peak_id"], "key"])
    assert kept == {"P", "P13"}


# --------------------------------------------------------------------------- re-runs: the splice
def test_a_rerun_keeps_its_old_scope_rows_and_takes_the_new_targets():
    pk = _peaks("t", _p_lines(5e4, 300) + [(400.0, 2e4, 100, "Q")])
    q_pid = pk.loc[pk["key"] == "Q", "peak_id"].iloc[0]

    def _led(read_q_as, targets):
        led = _ledger(pk)
        L.commit_assignment(led, q_pid, neutral_formula=read_q_as, adduct="[M+H]+", ion_score=0.9,
                            compound_score=0.9, ppm_error=0.1, pass_no=1, method="m", confidence="High",
                            commentary="c")
        led[TGT.TARGET_COL] = True
        TGT.finalize(led, targets=targets)
        return led
    old = _led("C20H33NO5", [[400.0, 400.0]])                 # targeted at Q before
    new = _led("C19H29N3O4", [[MZ, MZ]])                      # re-run on P: reads Q otherwise (out of scope)
    out, info = TU.splice_rerun(old, new)
    sc = out[TGT.MERGE_COL].astype(bool)
    keys = dict(zip(pk["peak_id"], pk["key"]))
    assert {keys[p] for p in out.loc[sc, "peak_id"]} == {"Q", "P"}
    assert out.loc[out["peak_id"] == q_pid, "neutral_formula"].iloc[0] == "C20H33NO5"   # the old reading stands
    assert info["n_taken"] == 1 and info["n_old_scope"] == 1
    v = TGT.merge_view(out)
    assert set(v.loc[v["role"] == "M0", "neutral_formula"]) == {"C20H33NO5", P[0]}
    assert len(out) == len(old)


# --------------------------------------------------------------------------- the crash guard
def test_the_memory_guard_trips_on_the_levels_term_and_is_off_without_a_limit():
    g = TU.MemoryGuard(lambda: (1_000, 10_000))
    r = g.check(n_new=2, n_rerun=1, n_read=10, per_file_held=100, per_file_levels=300, series_bytes=5_000)
    assert r["levels_part_bytes"] == 10 * 300 + 5_000 and r["added_bytes"] == 2 * 400 + 100
    assert r["projected_bytes"] == 1_000 + 8_000 + 900 and r["tripped"]          # > 0.92 x 10 000
    r = g.check(n_new=0, n_rerun=0, n_read=1, per_file_held=100, per_file_levels=300, series_bytes=0)
    assert not r["tripped"]
    assert TU.MemoryGuard(None).check(n_new=9, n_rerun=0, n_read=1, per_file_held=1, per_file_levels=1,
                                      series_bytes=1) is None
    assert TU.MemoryGuard(lambda: None).check(n_new=9, n_rerun=0, n_read=1, per_file_held=1, per_file_levels=1,
                                              series_bytes=1) is None
    got = TU.cgroup_memory()
    assert got is None or (len(got) == 2 and got[1] > 0)


# --------------------------------------------------------------------------- records
def test_table_rows_and_audit():
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 400))}
    _, plan = _plan(read, unread)
    pk = f"{P[0]}|{P[1]}"
    rows = TU.table_rows(plan["pairs"], {}, {pk: [("u1", "new", 400.0, 1)]}, {pk: 1}, set())
    assert rows[0]["stop"] == TU.STOP_UNMERGED and rows[0]["added"] == "u1:400.0:new:1"
    lv = pd.DataFrame({"neutral_formula": [P[0]], "adduct": [P[1]], "evidence_level": ["4a"], "n_files_obs": [3],
                       "competitors_left": [np.nan], "committed_reasons": [np.nan]})
    t = TU.audit_table(rows, lv)
    assert list(t.columns) == TU.TABLE_COLS and t["level_after"].iloc[0] == "4a"
    assert TU.audit_counts(t) == {TU.STOP_UNMERGED: {"4a": 1}}
    json.dumps(TU.constants())


def test_audit_n_files_obs_after_stays_an_integer_column_when_a_row_has_no_level():
    """A line the levels frame does not carry (e.g. a strip left it without a level) reads blank in
    n_files_obs_after, and the column stays an integer one (3, not 3.0)."""
    import io
    rows = [dict.fromkeys(TU.STAGE_COLS, ""), dict.fromkeys(TU.STAGE_COLS, "")]
    rows[0].update(neutral_formula="C9H9NO", adduct="[M+H]+")
    rows[1].update(neutral_formula="C8H8O2", adduct="[M+H]+")
    lv = pd.DataFrame({"neutral_formula": ["C9H9NO"], "adduct": ["[M+H]+"], "evidence_level": ["4a"],
                       "n_files_obs": [3]})
    t = TU.audit_table(rows, lv)
    assert str(t["n_files_obs_after"].dtype) == "Int64"
    buf = io.StringIO()
    t[["neutral_formula", "n_files_obs_after"]].to_csv(buf, index=False)
    assert buf.getvalue().splitlines()[1:] == ["C9H9NO,3", "C8H8O2,"]


def test_with_the_levels_context_the_competitors_are_the_levels_own():
    """`context_of` hands the planner a RunContext: hypotheses are competitors.build_candidates' (here a stub
    context whose space is checked to be used), its files / gates extended to unread files; None = ProbeCtx."""
    calls = []

    class _Ctx(TU.ProbeCtx):
        space = object()

    def ctx_of(ledgers, facts):
        calls.append(sorted(ledgers))
        c = _Ctx(TU.Planner(rp=RP), rp=RP)
        c.files, c.gates = {}, {}
        return c

    import peaky.assignment.levels.competitors as CPm
    seen = []
    orig = CPm.build_candidates

    def spy(ctx, pr, want_alts=True):
        seen.append(pr["key"])
        return ([dict(name=f"{P[0]} {P[1]}", kind="committed",
                      lines=ctx.lines({"C": 12, "H": 23, "O": 4}, ctx.fwhm(MZ), 0.0))], 0, None, 0)
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 400))}
    ledgers = {s: _ledger(pk) for s, pk in read.items()}
    series = pd.concat([_stamp(pk) for pk in list(read.values()) + list(unread.values())], ignore_index=True)
    pl = TU.Planner(rp=RP, gate_cps=GATE, context_of=ctx_of)
    pl.update(series=series, ledgers=ledgers, read_gates={s: GATE for s in read})
    CPm.build_candidates = spy
    try:
        plan = pl.plan(_merged())
    finally:
        CPm.build_candidates = orig
    assert calls == [["c1", "c2"]] and seen == [P] and pl.level_context
    assert [p[0] for p in plan["pairs"][f"{P[0]}|{P[1]}"]["picks"]] == ["u1"]
    pl2 = TU.Planner(rp=RP, gate_cps=GATE, context_of=lambda *a: None)
    pl2.update(series=series, ledgers=ledgers, read_gates={s: GATE for s in read})
    pl2.plan(_merged())
    assert not pl2.level_context and isinstance(pl2.ctx, TU.ProbeCtx)


def test_the_splice_counts_old_scope_rows_the_rerun_read_otherwise_only_where_it_searched():
    pk = _peaks("t", _p_lines(5e4, 300) + [(400.0, 2e4, 100, "Q")])
    q_pid = pk.loc[pk["key"] == "Q", "peak_id"].iloc[0]

    def _led(read_q_as, searched_q, targets):
        led = _ledger(pk)
        L.commit_assignment(led, q_pid, neutral_formula=read_q_as, adduct="[M+H]+", ion_score=0.9,
                            compound_score=0.9, ppm_error=0.1, pass_no=1, method="m", confidence="High",
                            commentary="c")
        led[TGT.TARGET_COL] = True
        if not searched_q:
            led.loc[led["peak_id"] == q_pid, TGT.TARGET_COL] = False
        TGT.finalize(led, targets=targets)
        return led
    old = _led("C20H33NO5", True, [[400.0, 400.0]])
    assert TU.splice_rerun(old, _led("C19H29N3O4", False, [[MZ, MZ]]))[1]["n_old_scope_read_otherwise"] == 0
    assert TU.splice_rerun(old, _led("C19H29N3O4", True, [[MZ, MZ]]))[1]["n_old_scope_read_otherwise"] == 1


# --------------------------------------------------------------------------- follow-up cases
def test_a_file_with_two_stamped_rows_of_the_line_is_one_candidate():
    """A split peak stamps the pair twice in one file: the file is one candidate (its tallest row)."""
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 400) + [(MZ + 2e-4, 30000.0, 300.0, "P")])}
    pl, _ = _plan(read, unread)
    rows = pl._candidates({P})[P]
    assert list(rows["sample_item_id"]).count("u1") == 1
    assert float(rows.loc[rows["sample_item_id"] == "u1", "height"].iloc[0]) == 40000.0


def test_the_probe_hands_the_pair_to_the_frozen_test(monkeypatch):
    """eval_candidate gets the pair record (its `own_pk`: a [M+^NO3]- reading's 14N twin is probed as free)."""
    got = []
    _ev = LN.eval_candidate

    def ev(ctx, cand, obs, pairkey, collect=False, pair=None):
        got.append(pair)
        return _ev(ctx, cand, obs, pairkey, collect=collect, pair=pair)
    monkeypatch.setattr(LN, "eval_candidate", ev)
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 400))}
    _plan(read, unread)
    assert got and all(isinstance(p, dict) and "own_pk" in p and p["pairkey"] == f"{P[0]}|{P[1]}" for p in got)


def _followup_setup(u1_reads: bool):
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 400)), "u2": _peaks("u2", _p_lines(40000, 300))}
    pl, plan = _plan(read, unread)
    pk = f"{P[0]}|{P[1]}"
    assert [p[0] for p in plan["pairs"][pk]["picks"]] == ["u1"]
    # u1 has run (targeted at P): the shared ledgers dict now holds its view
    pl.ledgers["u1"] = TGT.merge_view(_ledger(unread["u1"], commit=u1_reads, targets=[[MZ - 0.01, MZ + 0.01]]))
    pl.refresh(["u1"], {"u1": GATE})
    return pl, pk


def test_a_pick_that_did_not_read_its_line_is_followed_by_the_next_candidate():
    pl, pk = _followup_setup(u1_reads=False)
    chk = pl.read_check({pk: ["u1"]})
    obs, failed = chk[pk]
    assert failed == ["u1"] and sorted(o["sid"] for o in obs) == ["c1", "c2"]
    fu = pl.follow_up({pk: obs}, tried={(pk, "u1")})
    assert fu["short"] == [pk]                              # still short: the no-progress stop counts it
    assert [p[:2] for p in fu["picks"][pk]] == [("u2", TU.KIND_NEW)]
    assert list(fu["files"]) == ["u2"] and fu["files"]["u2"]["rows"].shape == (1, 4)


def test_a_pick_that_read_its_line_needs_no_follow_up():
    pl, pk = _followup_setup(u1_reads=True)
    obs, failed = pl.read_check({pk: ["u1"]})[pk]
    assert failed == [] and sorted(o["sid"] for o in obs) == ["c1", "c2", "u1"]
    fu = pl.follow_up({pk: obs}, tried={(pk, "u1")})
    assert fu == {"files": {}, "picks": {}, "short": []}


def test_a_still_short_pair_with_no_candidate_left_is_counted_short():
    """The no-progress stop counts a pair that is still short even when no file is left for it."""
    pl, pk = _followup_setup(u1_reads=False)
    obs, _ = pl.read_check({pk: ["u1"]})[pk]
    fu = pl.follow_up({pk: obs}, tried={(pk, "u1"), (pk, "u2")})
    assert fu == {"files": {}, "picks": {}, "short": [pk]}


def test_a_stalled_pair_is_counted_and_given_no_file():
    """A line an earlier round stalled (no progress / backstop) keeps its count and its stop, and gets no pick."""
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 400))}
    pk = f"{P[0]}|{P[1]}"
    _, free = _plan(read, unread)
    assert free["n_stalled"] == 0 and free["files"] and free["pairs"][pk]["picks"]
    for why in (TU.STOP_NO_PROGRESS, TU.STOP_CAP):
        _, plan = _plan(read, unread, stalled={pk: why})
        rec = plan["pairs"][pk]
        assert (plan["n_short"], plan["n_short_with_candidate"], plan["n_stalled"]) == (1, 0, 1)
        assert plan["files"] == {} and rec["picks"] == [] and rec["stop"] == why
        assert rec["before"]["short"] and rec["after"] == rec["before"]


def test_the_table_names_a_stalled_lines_stop():
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    pk = f"{P[0]}|{P[1]}"
    _, plan = _plan(read, {"u1": _peaks("u1", _p_lines(40000, 400))}, stalled={pk: TU.STOP_NO_PROGRESS})
    rows = TU.table_rows(plan["pairs"], plan["pairs"], {}, {}, set(), None, {pk: TU.STOP_NO_PROGRESS})
    assert [r["stop"] for r in rows] == [TU.STOP_NO_PROGRESS]
    rows = TU.table_rows(plan["pairs"], plan["pairs"], {}, {}, {pk}, None, {pk: TU.STOP_NO_PROGRESS})
    assert [r["stop"] for r in rows] == [TU.STOP_GUARD]     # the memory guard's hold is named first
    rows = TU.table_rows(plan["pairs"], plan["pairs"], {}, {}, set())
    assert [r["stop"] for r in rows] == [TU.STOP_EXHAUSTED]


def test_release_drops_the_stamp_and_the_plan_state():
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    pl, _ = _plan(read, {"u1": _peaks("u1", _p_lines(40000, 400))})
    assert pl.n_series_files() == 3
    pl.release()
    assert pl.n_series_files() == 0 and pl._ser is None and pl._cand is None and pl._recs is None


def test_the_guard_adds_the_plans_unread_arrays_and_names_its_step():
    g = TU.MemoryGuard(lambda: (100, 1000))
    r = g.check(n_new=0, n_rerun=0, n_read=2, per_file_held=10, per_file_levels=20, series_bytes=50,
                extra_bytes=800, at="plan")
    assert r["at"] == "plan" and r["added_bytes"] == 800 and r["projected_bytes"] == 100 + 2 * 20 + 50 + 800
    assert r["tripped"]                                    # 990 > 0.92 x 1000
    r = g.check(n_new=0, n_rerun=0, n_read=2, per_file_held=10, per_file_levels=20, series_bytes=50)
    assert r["at"] == "files" and not r["tripped"]



def test_a_pair_no_read_file_names_is_not_fed():
    """The merged ledger holds P, but no read file's view names it (the merge reads the ion under another
    pair's name): P is short with a candidate in the series, yet it gets no file (stop `unnamed`) -- a new file
    would name the ion the same way."""
    read = {"c1": _peaks("c1", _p_lines(60000, 300)), "c2": _peaks("c2", _p_lines(50000, 250))}
    unread = {"u1": _peaks("u1", _p_lines(40000, 400))}
    pk = f"{P[0]}|{P[1]}"
    pl, plan = _plan(read, unread)
    assert plan["pairs"][pk]["picks"]                       # named: fed
    ledgers = {s: _ledger(p, commit=False) for s, p in read.items()}
    series = pd.concat([_stamp(p) for p in list(read.values()) + list(unread.values())], ignore_index=True)
    pl2 = TU.Planner(rp=RP, x_edge=None, gate_cps=GATE)
    pl2.update(series=series, ledgers=ledgers, read_gates={s: GATE for s in read})
    plan2 = pl2.plan(_merged())
    rec = plan2["pairs"][pk]
    assert rec["n_read"] == 0 and rec["before"]["short"]
    assert rec["stop"] == TU.STOP_UNNAMED and rec["picks"] == [] and plan2["files"] == {}
    assert plan2["n_short_with_candidate"] == 0
    rows = TU.table_rows(plan2["pairs"], plan2["pairs"], {}, {}, set())
    assert [r["stop"] for r in rows] == [TU.STOP_UNNAMED]
