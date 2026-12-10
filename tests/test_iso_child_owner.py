"""An isotope line goes only to the formula it was predicted for (PassConfig.iso_child_owner).

commit_winners attaches the arbitration's isotope children after the commits. With the
switch off (the default) a child is attached whenever its parent peak holds ANY M0 row, so
a winner the commit gates refused still hands its lines to whatever formula an earlier pass
left on that peak, a later claim overwrites an earlier one, and the displacement step acts on
behalf of the refused winner. With the switch on a child is attached only where the parent
peak holds the winner's own ion formula, a child attached in one call keeps its parent, and
children are taken in the order of their parent's eff_score (best first).

Every spectrum, formula and score here is synthetic.

Run: pytest tests/test_iso_child_owner.py -q
"""
from __future__ import annotations

import random

import pandas as pd
import pytest

from peaky.assignment import ledger as L
from peaky.assignment import passes as P

COLS = ["peak_id", "role", "parent_peak_id", "iso_label", "iso_match_score", "neutral_formula",
        "adduct", "ion_formula", "ion_score", "confidence", "pass_no", "isotopologues"]


def _ledger() -> pd.DataFrame:
    """Nine synthetic peaks; three carry an earlier pass's formula."""
    ids = ["a", "a1", "b", "b1", "c", "d", "x", "e", "f"]
    led = L.new_ledger(pd.DataFrame({"peak_id": ids, "mz": [100.0 + i for i in range(len(ids))],
                                     "height": [1000.0 - 10 * i for i in range(len(ids))]}))
    for pid, neutral, ion, score in (("a", "C7H14O4", "C7H13O4-", 0.95), ("e", "C8H12O4", "C8H11O4-", 0.95),
                                     ("f", "C3H4O3", "C3H3O3-", 0.5)):
        L.commit_assignment(led, pid, neutral_formula=neutral, adduct="[M-H]-", ion_formula=ion,
                            ion_score=score, ppm_error=0.1, pass_no=1, method="earlier",
                            confidence="Good", commentary="an earlier pass")
    return led


def _w(pid, neutral, ion, score):
    return dict(peak_id=pid, neutral=neutral, ion_formula=ion, adduct="[M-H]-", raw_score=score,
                ion_score=score, compound_score=score, ion_score_massfree=score, eff_score=score,
                eff_margin=0.2, ppm_error=0.1, n_iso=1, tied=False, alternatives=[])


def _k(child, parent, ion, label, score):
    return dict(peak_id=child, parent_peak_id=parent, iso_label=label, iso_score=score,
                parent_ion_formula=ion)


WINNERS = [
    _w("a", "C6H10O5", "C6H9O5-", 0.6),     # refused (score floor); the peak holds C7H13O4-
    _w("b", "C5H8O4", "C5H7O4-", 0.9),      # committed
    _w("c", "C4H6O4", "C4H5O4-", 0.95),     # committed, the better claim on line x
    _w("d", "C9H14O4", "C9H13O4-", 0.8),    # committed, the weaker claim on line x
    _w("e", "C6H8O6", "C6H7O6-", 0.6),      # refused; its line f holds a weaker M0 of its own
]
KIDS = [
    _k("a1", "a", "C6H9O5-", "13C", 0.8),
    _k("b1", "b", "C5H7O4-", "13C", 0.8),
    _k("x", "c", "C4H5O4-", "18O", 0.7),
    _k("x", "d", "C9H13O4-", "13C", 0.6),
    _k("f", "e", "C6H7O6-", "13C", 0.8),
]


def _run(on: bool, kids=None):
    led = _ledger()
    cfg = P.PassConfig(height_cutoff_cps=1.0, iso_child_owner=on)
    arb = {"winners": pd.DataFrame(WINNERS), "iso_children": pd.DataFrame(kids if kids is not None else KIDS)}
    out = P.commit_winners(led, arb, pass_no=2, method="under-test", context="test", cfg=cfg,
                           lock=False, min_raw_score=0.7)
    return led.set_index("peak_id"), out


def test_the_switch_is_off_by_default():
    assert P.PassConfig().iso_child_owner is False


def test_a_refused_winners_line_is_not_given_to_another_formula():
    off, _ = _run(False)
    assert off.at["a", "ion_formula"] == "C7H13O4-"
    assert off.at["a1", "role"] == L.ROLE_ISO and off.at["a1", "parent_peak_id"] == "a"   # today
    on, _ = _run(True)
    assert on.at["a", "ion_formula"] == "C7H13O4-"
    assert on.at["a1", "role"] == L.ROLE_UNEXPLAINED and pd.isna(on.at["a1", "iso_label"])


def test_a_committed_winners_line_is_attached_in_both_modes():
    for on in (False, True):
        led, _ = _run(on)
        assert led.at["b", "ion_formula"] == "C5H7O4-"
        assert led.at["b1", "role"] == L.ROLE_ISO and led.at["b1", "parent_peak_id"] == "b", on
        assert led.at["b1", "iso_label"] == "13C"


def test_the_better_parent_keeps_a_contested_line_whatever_the_table_order():
    off, _ = _run(False)
    assert off.at["x", "parent_peak_id"] == "d"           # today: the later row of the table wins
    rev = list(reversed(KIDS))
    for kids in (KIDS, rev):
        on, _ = _run(True, kids)
        assert on.at["x", "role"] == L.ROLE_ISO
        assert on.at["x", "parent_peak_id"] == "c" and on.at["x", "iso_label"] == "18O"


def test_no_displacement_on_behalf_of_a_refused_winner():
    off, out_off = _run(False)
    assert off.at["f", "role"] == L.ROLE_ISO and off.at["f", "parent_peak_id"] == "e"   # today
    assert out_off["iso_displaced"] == 1
    on, out_on = _run(True)
    assert on.at["f", "role"] == L.ROLE_M0 and on.at["f", "ion_formula"] == "C3H3O3-"
    assert out_on["iso_displaced"] == 0


def test_a_child_table_without_the_winners_ion_reads_it_from_the_winners():
    """A children table built elsewhere, with no `parent_ion_formula`: the ion a child was predicted for is
    its parent peak's winner's, so the switch-on ledger is the one the full table gives; off reads as before."""
    bare = [{k: v for k, v in kid.items() if k != "parent_ion_formula"} for kid in KIDS]
    for on in (False, True):
        got, out = _run(on, bare)
        want, want_out = _run(on)
        pd.testing.assert_frame_equal(got, want)
        assert out == want_out
    # a parent NOT committed in the pass that holds the winner's ion (an earlier pass's better score)
    led = L.new_ledger(pd.DataFrame({"peak_id": ["q", "q1"], "mz": [100.0, 101.0], "height": [1000.0, 50.0]}))
    L.commit_assignment(led, "q", neutral_formula="C6H10O5", adduct="[M-H]-", ion_formula="C6H9O5-",
                        ion_score=0.95, ppm_error=0.1, pass_no=1, method="earlier", confidence="Good",
                        commentary="an earlier pass")
    out = P.commit_winners(led, {"winners": pd.DataFrame([_w("q", "C6H10O5", "C6H9O5-", 0.85)]),
                                 "iso_children": pd.DataFrame([dict(peak_id="q1", parent_peak_id="q",
                                                                    iso_label="13C", iso_score=0.8)])},
                           pass_no=2, method="under-test", context="test",
                           cfg=P.PassConfig(height_cutoff_cps=1.0, iso_child_owner=True), lock=False,
                           min_raw_score=0.7)
    assert out["committed"] == 0 and L.role_of(led, "q1") == L.ROLE_ISO


def test_without_any_predicted_ion_only_a_parent_committed_in_the_pass_qualifies():
    """No column and no winner ion: a parent committed in this pass takes its line, an earlier pass's
    formula on a parent does not."""
    kids = [dict(peak_id="b1", parent_peak_id="b", iso_label="13C", iso_score=0.8),
            dict(peak_id="a1", parent_peak_id="a", iso_label="13C", iso_score=0.8)]
    led = _ledger()
    winners = pd.DataFrame([_w("b", "C5H8O4", None, 0.9)])
    P.commit_winners(led, {"winners": winners, "iso_children": pd.DataFrame(kids)}, pass_no=2,
                     method="under-test", context="test", cfg=P.PassConfig(height_cutoff_cps=1.0, iso_child_owner=True),
                     lock=False, min_raw_score=0.7)
    led = led.set_index("peak_id")
    assert led.at["b", "role"] == L.ROLE_M0
    assert led.at["b1", "role"] == L.ROLE_ISO and led.at["b1", "parent_peak_id"] == "b"
    assert led.at["a1", "role"] == L.ROLE_UNEXPLAINED


# ------------------------------------------------------------------ one ion, two spellings
SPELT_HELD, SPELT_WINNER = "C5H8^NO6-", "C5H8O6^N-"     # C5H9^NO6 [M-H]- and C5H8O3 [M+^NO3]-


def test_same_ion_reads_unparsable_strings_as_written_signs_and_spaces():
    from peaky.assignment.passes import core
    # no element read: compared as written (two different unreadable strings of one sign differ)
    assert not core._same_ion("abc-", "xyz-") and core._same_ion("abc-", "abc-")
    assert not core._same_ion("abc-", "C5H8O6^N-")
    # one element count, opposite sign
    assert not core._same_ion("C5H8O6^N-", "C5H8O6^N+") and not core._same_ion("C6H9O5+", "C6H9O5-")
    # surrounding spaces do not count, on either side
    assert core._same_ion(" C5H8^NO6-", "C5H8O6^N- ") and core._same_ion("C6H9O5- ", " C6H9O5-")
    assert not core._same_ion(" C6H9O5+", "C6H9O5- ")


def test_one_ion_written_two_ways_is_the_winners_own():
    from peaky.assignment.passes import core
    assert core._same_ion(SPELT_HELD, SPELT_WINNER)
    assert not core._same_ion("C5H8NO6-", SPELT_WINNER)          # 14N is another ion
    assert not core._same_ion("C5H8^NO6+", SPELT_WINNER)         # another charge
    assert core._same_ion("", "") and not core._same_ion("", "C5H8O6^N-")
    led = L.new_ledger(pd.DataFrame({"peak_id": ["p", "p1"], "mz": [100.0, 101.0], "height": [1000.0, 50.0]}))
    L.commit_assignment(led, "p", neutral_formula="C5H9^NO6", adduct="[M-H]-", ion_formula=SPELT_HELD,
                        ion_score=0.9, ppm_error=0.1, pass_no=1, method="earlier", confidence="Good",
                        commentary="an earlier pass")
    w = dict(_w("p", "C5H8O3", SPELT_WINNER, 0.8), adduct="[M+^NO3]-")     # below the held score: not committed
    kid = _k("p1", "p", SPELT_WINNER, "13C", 0.8)
    out = P.commit_winners(led, {"winners": pd.DataFrame([w]), "iso_children": pd.DataFrame([kid])}, pass_no=2,
                           method="under-test", context="test",
                           cfg=P.PassConfig(height_cutoff_cps=1.0, iso_child_owner=True), lock=False,
                           min_raw_score=0.7)
    led = led.set_index("peak_id")
    assert out["committed"] == 0 and led.at["p", "ion_formula"] == SPELT_HELD
    assert led.at["p1", "role"] == L.ROLE_ISO and led.at["p1", "parent_peak_id"] == "p"


# the rows commit_winners left with the code before the switch existed, on the input above
def _row(pid, role, parent=None, label=None, iso=None, neutral=None, ion=None, score=None, conf=None,
         pass_no=None, isos=None):
    return dict(peak_id=pid, role=role, parent_peak_id=parent, iso_label=label, iso_match_score=iso,
                neutral_formula=neutral, adduct=None if neutral is None else "[M-H]-", ion_formula=ion,
                ion_score=score, confidence=conf, pass_no=pass_no, isotopologues=isos)


EXPECTED_OFF = [
    _row("a", "M0", neutral="C7H14O4", ion="C7H13O4-", score=0.95, conf="Good", pass_no=1, isos="[]"),
    _row("a1", "iso_child", "a", "13C", 0.8),
    _row("b", "M0", neutral="C5H8O4", ion="C5H7O4-", score=0.9, conf="High", pass_no=2,
         isos='[{"label": "13C", "score": 0.8, "peak_id": "b1"}]'),
    _row("b1", "iso_child", "b", "13C", 0.8),
    _row("c", "M0", neutral="C4H6O4", ion="C4H5O4-", score=0.95, conf="High", pass_no=2,
         isos='[{"label": "18O", "score": 0.7, "peak_id": "x"}]'),
    _row("d", "M0", neutral="C9H14O4", ion="C9H13O4-", score=0.8, conf="Good", pass_no=2,
         isos='[{"label": "13C", "score": 0.6, "peak_id": "x"}]'),
    _row("x", "iso_child", "d", "13C", 0.6),
    _row("e", "M0", neutral="C8H12O4", ion="C8H11O4-", score=0.95, conf="Good", pass_no=1, isos="[]"),
    _row("f", "iso_child", "e", "13C", 0.8),
]
EXPECTED_OFF_SUMMARY = {"committed": 3, "locked": 0, "iso_attached": 5, "iso_displaced": 1,
                        "rejected": {"nan_ppm": 0, "mass_gate": 0, "minor_channel": 0}}


def test_switch_off_ledger_is_the_one_before_the_switch():
    led, out = _run(False)
    got = led.reset_index()[COLS].astype(object).where(led.reset_index()[COLS].notna(), None)
    assert got.to_dict("records") == EXPECTED_OFF
    assert out == EXPECTED_OFF_SUMMARY


# ------------------------------------------------------------------ the children are built with the winner's ion
def test_arbitrate_carries_the_winners_ion_on_each_child():
    rows = []
    for pid, comp, ion, score in (("p", "C6H10O5", "C6H9O5-", 0.9), ("p", "C7H14O4", "C7H13O4-", 0.5)):
        rows.append(dict(sample_peak_id=pid, compound_formula=comp, ion_formula=ion, is_base=True,
                         iso_label="M0", iso_score=None, ion_score=score, compound_score=score, ppm_error=0.1))
        rows.append(dict(sample_peak_id=pid + "1", compound_formula=comp, ion_formula=ion, is_base=False,
                         iso_label="13C", iso_score=0.8, ion_score=score, compound_score=score, ppm_error=0.1))
    arb = P.arbitrate(pd.DataFrame(rows), P.PassConfig(height_cutoff_cps=1.0))
    assert arb["winners"]["ion_formula"].tolist() == ["C6H9O5-"]
    kids = arb["iso_children"]
    assert kids[["peak_id", "parent_peak_id", "parent_ion_formula"]].values.tolist() == [["p1", "p", "C6H9O5-"]]


# ------------------------------------------------------------------ the whole-cluster halogen route's commit
def test_halogen_cluster_route_gives_a_refused_winners_lines_to_no_other_ion():
    """The whole-cluster halogen route (directors._halcluster_winners, then commit_winners with
    claim_unexplained_only): a winner the commit refuses at a target peak that already holds another
    ion. Its children are built the route's way -- arbitrate's iso_children, kept for the route's
    winners only. Off, the held ion takes the refused winner's Br / 13C lines; on, it takes none."""
    held = ("C8H12O4", "C8H11O4-")                               # an earlier pass's reading on peak t
    win_neutral, win_ion = "C2H2Br2O2", "C2HBr2O2-"              # the halogen-cluster winner on t
    rows = [dict(sample_peak_id="t", compound_formula=win_neutral, ion_formula=win_ion, is_base=True,
                 iso_label="M0", iso_score=None, ion_score=0.9, compound_score=0.9, ppm_error=0.1)]
    for line, label, score in (("t2", "81Br", 0.85), ("t4", "81Br2", 0.8), ("t1", "13C", 0.7)):
        rows.append(dict(sample_peak_id=line, compound_formula=win_neutral, ion_formula=win_ion,
                         is_base=False, iso_label=label, iso_score=score, ion_score=0.9, compound_score=0.9,
                         ppm_error=0.1))
    arb = P.arbitrate(pd.DataFrame(rows), P.PassConfig(height_cutoff_cps=1.0))
    win = arb["winners"]
    assert win["peak_id"].tolist() == ["t"] and win["ion_formula"].tolist() == [win_ion]
    kids = arb["iso_children"]
    kids = kids[kids["parent_peak_id"].isin(set(win["peak_id"]))]        # the route keeps its winners' lines
    assert sorted(kids["peak_id"]) == ["t1", "t2", "t4"]
    assert set(kids["parent_ion_formula"]) == {win_ion}
    lines = ["t1", "t2", "t4"]
    for on in (False, True):
        led = L.new_ledger(pd.DataFrame({"peak_id": ["t", *lines], "mz": [250.0, 251.0, 252.0, 254.0],
                                         "height": [1000.0, 30.0, 900.0, 200.0]}))
        L.commit_assignment(led, "t", neutral_formula=held[0], adduct="[M-H]-", ion_formula=held[1],
                            ion_score=0.5, ppm_error=0.1, pass_no=1, method="earlier", confidence="Good",
                            commentary="an earlier pass")
        cfg = P.PassConfig(height_cutoff_cps=1.0, iso_child_owner=on)
        out = P.commit_winners(led, {"winners": win, "iso_children": kids}, pass_no=3,
                               method="contaminant:halogen_cluster", context="test", cfg=cfg, lock=False,
                               min_raw_score=cfg.tau_low, confidence_suffix="halogen_cluster",
                               claim_unexplained_only=True, line_gate="refuse")
        led = led.set_index("peak_id")
        assert out["committed"] == 0, on                                  # refused: t is not unexplained
        assert led.at["t", "ion_formula"] == held[1] and led.at["t", "pass_no"] == 1, on
        if on:
            assert out["iso_attached"] == 0
            for line in lines:
                assert led.at[line, "role"] == L.ROLE_UNEXPLAINED and pd.isna(led.at[line, "iso_label"]), line
        else:                                                             # the behaviour before the switch
            assert out["iso_attached"] == 3
            for line in lines:
                assert led.at[line, "role"] == L.ROLE_ISO and led.at[line, "parent_peak_id"] == "t", line


@pytest.mark.parametrize("seed", range(3))
def test_children_are_taken_best_parent_first(seed):
    """Shuffled children tables give one ledger with the switch on."""
    kids = list(KIDS)
    random.Random(seed).shuffle(kids)
    got, _ = _run(True, kids)
    want, _ = _run(True)
    pd.testing.assert_frame_equal(got, want)


# ------------------------------------------------------------------ the command line and the run's record
class _Stop(Exception):
    pass


def test_the_flag_is_registered_on_assign_batch_and_pool():
    from peaky import cli
    ap = cli.build_parser()
    assert ap.parse_args(["assign", "--sample-id", "s", "--iso-child-owner"]).iso_child_owner
    assert not ap.parse_args(["assign", "--sample-id", "s"]).iso_child_owner
    for cmd in (["batch", "--batch", "b"], ["pool", "--batches", "b.*"]):
        a = ap.parse_args(cmd + ["--iso-child-owner"])
        assert cli._sidelobe_cfg(a)["cfg"].iso_child_owner is True, cmd
        assert cli._sidelobe_cfg(ap.parse_args(cmd)) == {}, cmd
    assert "iso_child_owner" not in P.PassConfig.RUNTIME_FIELDS          # a knob: the manifest records it


def test_assign_sets_the_switch_on_its_cfg(monkeypatch, tmp_path):
    from peaky import cli
    from peaky.assignment import assign as A
    got = {}

    def stop(sid, context, **kw):
        got["cfg"] = kw["cfg"]
        raise _Stop

    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(A, "run", stop)
    base = ["assign", "--sample-id", "X", "--reagent", "Ur", "--output-dir", str(tmp_path), "--no-progress"]
    for extra, want in (([], False), (["--iso-child-owner"], True)):
        with pytest.raises(_Stop):
            cli.cmd_assign(cli.build_parser().parse_args(base + extra))
        assert got["cfg"].iso_child_owner is want


def test_batch_and_pool_hand_the_switch_to_the_pipeline(monkeypatch, tmp_path):
    from peaky import cli
    from peaky import pipeline as PL
    seen = {}

    def rec(name):
        def f(**kw):
            seen[name] = kw
            raise _Stop
        return f

    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(PL, "run_batch", rec("batch"))
    monkeypatch.setattr(PL, "run_pooled_batches", rec("pool"))
    p = cli.build_parser()
    out = ["--out-dir", str(tmp_path), "--no-progress"]
    for name, cmd, fn in (("batch", ["batch", "--batch", "B"], cli.cmd_batch),
                          ("pool", ["pool", "--batches", "B.*"], cli.cmd_pool)):
        with pytest.raises(_Stop):
            fn(p.parse_args(cmd + ["--iso-child-owner", *out]))
        assert seen[name]["cfg"].iso_child_owner is True, name
        with pytest.raises(_Stop):
            fn(p.parse_args(cmd + out))
        assert "cfg" not in seen[name], name


def test_the_run_records_the_switch_only_when_on():
    from tests.test_sidelobe_guard import _run as run_sample, _run_table
    table, _ = _run_table(lobes=False)
    assert run_sample(table, cfg=P.PassConfig(iso_child_owner=True))["stats"]["iso_child_owner"] is True
    assert "iso_child_owner" not in run_sample(table, cfg=P.PassConfig())["stats"]


# ------------------------------------------------------------------ the switch's counts
def _zero(**kw):
    return dict(dict(not_own_ion=0, no_ion_parent_not_committed=0, already_taken=0, parent_not_m0=0), **kw)


def test_the_call_counts_the_children_it_did_not_attach():
    """KIDS on: x (better parent c) attached, then x for d is already taken; a1 and f sit on peaks
    whose held ion is not the one they were predicted for."""
    _, out = _run(True)
    assert out["iso_child_owner_counts"] == _zero(not_own_ion=2, already_taken=1)
    _, off = _run(False)
    assert "iso_child_owner_counts" not in off


def test_a_parent_without_an_m0_is_counted():
    """A refused winner on a peak no earlier pass assigned: its line has no M0 parent."""
    led = _ledger()
    out = P.commit_winners(led, {"winners": pd.DataFrame([_w("d", "C9H14O4", "C9H13O4-", 0.6)]),
                                 "iso_children": pd.DataFrame([_k("x", "d", "C9H13O4-", "13C", 0.6)])},
                           pass_no=2, method="under-test", context="test",
                           cfg=P.PassConfig(height_cutoff_cps=1.0, iso_child_owner=True), lock=False,
                           min_raw_score=0.7)
    assert out["committed"] == 0 and L.role_of(led, "x") == L.ROLE_UNEXPLAINED
    assert out["iso_child_owner_counts"] == _zero(parent_not_m0=1)


def test_no_predicted_ion_and_a_parent_not_committed_is_its_own_count():
    kids = [dict(peak_id="b1", parent_peak_id="b", iso_label="13C", iso_score=0.8),
            dict(peak_id="a1", parent_peak_id="a", iso_label="13C", iso_score=0.8)]
    out = P.commit_winners(_ledger(), {"winners": pd.DataFrame([_w("b", "C5H8O4", None, 0.9)]),
                                       "iso_children": pd.DataFrame(kids)}, pass_no=2, method="under-test",
                           context="test", cfg=P.PassConfig(height_cutoff_cps=1.0, iso_child_owner=True),
                           lock=False, min_raw_score=0.7)
    assert out["iso_attached"] == 1
    assert out["iso_child_owner_counts"] == _zero(no_ion_parent_not_committed=1)


def test_the_file_record_sums_the_calls():
    from peaky.assignment.passes import core
    core.switch_counts_start(P.PassConfig(iso_child_owner=True))
    try:
        _run(True)
        _run(True)
        _run(False)                                     # a call with the switch off adds nothing
    finally:
        rec = core.switch_counts_stop()
    assert rec == {"iso_child_owner_counts": _zero(not_own_ion=4, already_taken=2)}
    assert core.switch_counts_stop() == {}              # cleared
    core.switch_counts_start(P.PassConfig())
    try:
        _run(True)                                      # the run's switch is off: no record to add to
    finally:
        assert core.switch_counts_stop() == {}


def test_counting_leaves_the_ledger_and_the_rest_of_the_summary_as_they_were(monkeypatch):
    """The same input with the switch on, counted and with the counting made a no-op: one ledger, one
    summary but the new key."""
    from peaky.assignment.passes import core
    core.switch_counts_start(P.PassConfig(iso_child_owner=True))
    try:
        counted, out_counted = _run(True)
    finally:
        core.switch_counts_stop()
    monkeypatch.setattr(core, "_switch_add", lambda key, counts: None)
    plain, out_plain = _run(True)
    pd.testing.assert_frame_equal(counted, plain)
    assert out_counted == out_plain
    out_counted.pop("iso_child_owner_counts")
    assert set(out_counted) == {"committed", "locked", "iso_attached", "iso_displaced", "rejected"}


def test_the_run_records_the_counts_only_when_on():
    from tests.test_sidelobe_guard import _run as run_sample, _run_table
    table, _ = _run_table(lobes=False)
    st = run_sample(table, cfg=P.PassConfig(iso_child_owner=True))["stats"]
    assert st["iso_child_owner"] is True
    assert set(st["iso_child_owner_counts"]) == set(_zero())
    assert all(isinstance(n, int) and n >= 0 for n in st["iso_child_owner_counts"].values())
    off = run_sample(table, cfg=P.PassConfig())["stats"]
    assert "iso_child_owner_counts" not in off and "stable_ties_counts" not in off
