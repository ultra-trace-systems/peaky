"""Exact eff_score ties keep their input order with PassConfig.stable_ties.

Arbitration sorts a peak's readings by eff_score (and re-sorts them after the 13C alias
term), and commit_winners sorts the winners by eff_score. The default quicksort is not
stable, so readings with exactly equal scores came out in an order set by the
sort's internals (even in small groups), which the installed pandas / numpy decide. With
`stable_ties` the sorts are stable: tied rows keep the order they came in, at every group
size. Off (the default) the sorts are the original calls.

Every formula and score here is synthetic.

Run: pytest tests/test_arbitrate_ties.py -q
"""
from __future__ import annotations

import random

import pandas as pd
import pytest

from peaky.assignment import ledger as L
from peaky.assignment import passes as P
from peaky.assignment.passes import core


def _rows(n, scores=(0.875, 0.75, 0.625)):
    """`n` CHO readings of one peak (no complexity penalty, so equal scores tie exactly)."""
    rows = []
    for i in range(n):
        c, o = 4 + i % 8, 3 + i // 8
        score = scores[i % len(scores)]
        rows.append(dict(sample_peak_id="p", compound_formula=f"C{c}H{2 * c}O{o}",
                         ion_formula=f"C{c}H{2 * c - 1}O{o}-", is_base=True, iso_label="M0", iso_score=None,
                         ion_score=score, compound_score=score, ppm_error=0.1))
    return rows


def _order(rows, stable=True, **kw):
    cfg = P.PassConfig(height_cutoff_cps=1.0, stable_ties=stable)
    w = P.arbitrate(pd.DataFrame(rows), cfg, **kw)["winners"].iloc[0]
    return [w["neutral"]] + [a["formula"] for a in w["alternatives"]]


def _stable(rows):
    """The readings by score, best first, tied ones in input order."""
    ranked = sorted(range(len(rows)), key=lambda i: -rows[i]["ion_score"])
    return [rows[i]["compound_formula"] for i in ranked]


@pytest.mark.parametrize("seed", range(20))
def test_a_large_tied_group_keeps_its_input_order(seed):
    rows = _rows(24)
    random.Random(seed).shuffle(rows)
    assert _order(rows) == _stable(rows)[:7]          # the winner and six alternatives


@pytest.mark.parametrize("n", [8, 12, 16])
def test_a_small_tied_group_keeps_its_input_order(n):
    """The default quicksort can reorder exact ties in small groups too."""
    rows = _rows(n)
    assert _order(rows) == _stable(rows)[:7]


@pytest.mark.parametrize("seed", range(10))
def test_the_13c_alias_resort_keeps_the_order_of_the_first_sort(seed, monkeypatch):
    """The 13C term charges the best-scored readings down to below the rest: the re-sort keeps each
    tied group in the first sort's order."""
    rows = _rows(24)
    random.Random(seed).shuffle(rows)

    monkeypatch.setattr(core.FL, "c13_alias_penalties", charge_the_best)
    first = sorted(range(len(rows)), key=lambda i: -rows[i]["ion_score"])
    after = {0.875: 0.5, 0.75: 0.75, 0.625: 0.625}
    resorted = sorted(first, key=lambda i: -after[rows[i]["ion_score"]])
    assert _order(rows, c13_alias={"p": None}) == [rows[i]["compound_formula"] for i in resorted][:7]


def charge_the_best(grp, line, cfg):
    return {i: 0.375 for i in grp.index if grp.at[i, "eff_score"] == 0.875}, None


def _ids(n, seed):
    ids = [f"k{i:02d}" for i in range(n)]
    random.Random(seed).shuffle(ids)
    return ids, {pid: (0.875, 0.8125, 0.75)[int(pid[1:]) % 3] for pid in ids}


def _win(ids, score):
    return pd.DataFrame([dict(peak_id=pid, neutral="C6H10O5", ion_formula="C6H9O5-", adduct="[M-H]-",
                              raw_score=score[pid], ion_score=score[pid], compound_score=score[pid],
                              ion_score_massfree=score[pid], eff_score=score[pid], eff_margin=0.2, ppm_error=0.1,
                              n_iso=1, tied=False, alternatives=[]) for pid in ids])


def _commit_order(ids, score, stable, monkeypatch):
    led = L.new_ledger(pd.DataFrame({"peak_id": ids, "mz": [100.0 + i for i in range(len(ids))],
                                     "height": [1000.0] * len(ids)}))
    seen = []
    real = core.L.commit_assignment

    def recorded(ledger, pid, **kw):
        seen.append(pid)
        return real(ledger, pid, **kw)

    monkeypatch.setattr(core.L, "commit_assignment", recorded)
    P.commit_winners(led, {"winners": _win(ids, score), "iso_children": pd.DataFrame()}, pass_no=2,
                     method="under-test", context="test",
                     cfg=P.PassConfig(height_cutoff_cps=1.0, stable_ties=stable), lock=False, min_raw_score=0.7)
    return seen


@pytest.mark.parametrize("seed", range(10))
def test_commit_winners_commits_tied_winners_in_input_order(seed, monkeypatch):
    ids, score = _ids(24, seed)
    seen = _commit_order(ids, score, True, monkeypatch)
    assert seen == sorted(ids, key=lambda pid: -score[pid])      # best first, tied winners in input order


# ------------------------------------------------------------------ off: the original sort calls
def test_the_switch_is_off_by_default():
    assert P.PassConfig().stable_ties is False


def _orig(frame):
    return frame.sort_values("eff_score", ascending=False)            # the call before the switch


@pytest.mark.parametrize("n", [8, 12, 24])
@pytest.mark.parametrize("seed", range(5))
def test_off_arbitrate_orders_as_the_original_sort(n, seed):
    rows = _rows(n)
    random.Random(seed).shuffle(rows)
    df = pd.DataFrame(rows)
    want = _orig(df.assign(eff_score=df["ion_score"]))["compound_formula"].tolist()[:7]
    assert _order(rows, stable=False) == want


@pytest.mark.parametrize("n", [8, 12, 24])
@pytest.mark.parametrize("seed", range(5))
def test_off_the_13c_alias_resort_is_the_original_sort(n, seed, monkeypatch):
    rows = _rows(n)
    random.Random(seed).shuffle(rows)
    df = pd.DataFrame(rows)
    first = _orig(df.assign(eff_score=df["ion_score"]))
    pen = charge_the_best(first, None, None)[0]
    second = _orig(first.assign(eff_score=first["eff_score"] - pd.Series(pen).reindex(first.index).fillna(0.0)))
    monkeypatch.setattr(core.FL, "c13_alias_penalties", charge_the_best)
    assert _order(rows, stable=False, c13_alias={"p": None}) == second["compound_formula"].tolist()[:7]


@pytest.mark.parametrize("n", [8, 12, 24])
@pytest.mark.parametrize("seed", range(5))
def test_off_commit_winners_commits_in_the_original_sorts_order(n, seed, monkeypatch):
    ids, score = _ids(n, seed)
    want = _win(ids, score).sort_values("eff_score", ascending=False, na_position="last")["peak_id"].tolist()
    assert _commit_order(ids, score, False, monkeypatch) == want


# ------------------------------------------------------------------ the command line and the run's record
class _Stop(Exception):
    pass


def test_the_flag_is_registered_on_assign_batch_and_pool():
    from peaky import cli
    ap = cli.build_parser()
    assert ap.parse_args(["assign", "--sample-id", "s", "--stable-ties"]).stable_ties
    assert not ap.parse_args(["assign", "--sample-id", "s"]).stable_ties
    for cmd in (["batch", "--batch", "b"], ["pool", "--batches", "b.*"]):
        assert cli._sidelobe_cfg(ap.parse_args(cmd + ["--stable-ties"]))["cfg"].stable_ties is True, cmd
        assert cli._sidelobe_cfg(ap.parse_args(cmd)) == {}, cmd
    assert "stable_ties" not in P.PassConfig.RUNTIME_FIELDS          # a knob: the manifest records it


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
    for extra, want in (([], False), (["--stable-ties"], True)):
        with pytest.raises(_Stop):
            cli.cmd_assign(cli.build_parser().parse_args(base + extra))
        assert got["cfg"].stable_ties is want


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
            fn(p.parse_args(cmd + ["--stable-ties", *out]))
        assert seen[name]["cfg"].stable_ties is True, name
        with pytest.raises(_Stop):
            fn(p.parse_args(cmd + out))
        assert "cfg" not in seen[name], name


def test_the_run_records_the_switch_only_when_on():
    from tests.test_sidelobe_guard import _run as run_sample, _run_table
    table, _ = _run_table(lobes=False)
    assert run_sample(table, cfg=P.PassConfig(stable_ties=True))["stats"]["stable_ties"] is True
    assert "stable_ties" not in run_sample(table, cfg=P.PassConfig())["stats"]


# ------------------------------------------------------------------ the switch's counts
def _zero(**kw):
    return dict(dict(tied_rows=0, arbitrate=0, arbitrate_c13_resort=0, commit_order=0), **kw)


def _counted(fn, stable=True):
    core.switch_counts_start(P.PassConfig(stable_ties=stable))
    try:
        got = fn()
    finally:
        rec = core.switch_counts_stop()
    return got, rec


def test_n_tied_counts_rows_sharing_a_value_and_never_nan():
    assert core._n_tied([0.5, 0.5, 0.4, 0.3, 0.3, 0.3]) == 5
    assert core._n_tied([0.5, 0.4]) == 0
    assert core._n_tied([float("nan"), float("nan"), 0.1]) == 0


def test_arbitrate_counts_the_tied_rows_within_a_peak():
    """Five readings of one peak, two share the top score; a second peak's lone reading ties with
    nothing in its own peak although its score equals the first peak's."""
    rows = _rows(5, scores=(0.875, 0.75, 0.625, 0.5))
    rows.append(dict(rows[1], sample_peak_id="q"))
    _, rec = _counted(lambda: P.arbitrate(pd.DataFrame(rows), P.PassConfig(height_cutoff_cps=1.0,
                                                                            stable_ties=True)))
    assert rec == {"stable_ties_counts": _zero(tied_rows=2, arbitrate=2)}


def test_the_13c_alias_resort_counts_its_own_ties(monkeypatch):
    """24 readings, eight per score: all tie in the first sort and again after the charge."""
    monkeypatch.setattr(core.FL, "c13_alias_penalties", charge_the_best)
    _, rec = _counted(lambda: _order(_rows(24), c13_alias={"p": None}))
    assert rec == {"stable_ties_counts": _zero(tied_rows=48, arbitrate=24, arbitrate_c13_resort=24)}


def test_commit_winners_counts_the_tied_winners(monkeypatch):
    """Seven winners on three scores (3 + 2 + 2): every row ties; then one lone score ties with nothing."""
    ids, score = _ids(7, 0)
    _, rec = _counted(lambda: _commit_order(ids, score, True, monkeypatch))
    assert rec == {"stable_ties_counts": _zero(tied_rows=7, commit_order=7)}
    ids, score = ["k0", "k1", "k2"], {"k0": 0.875, "k1": 0.875, "k2": 0.75}
    _, rec = _counted(lambda: _commit_order(ids, score, True, monkeypatch))
    assert rec == {"stable_ties_counts": _zero(tied_rows=2, commit_order=2)}


def test_nothing_is_counted_with_the_switch_off(monkeypatch):
    _, rec = _counted(lambda: _order(_rows(24), stable=False), stable=False)
    assert rec == {}
    # a run record started for the switch, a call with the switch off: still nothing added
    _, rec = _counted(lambda: _order(_rows(24), stable=False))
    assert rec == {"stable_ties_counts": _zero()}


@pytest.mark.parametrize("seed", range(5))
def test_counting_does_not_change_the_winners(seed, monkeypatch):
    """One input with the switch on, counted and with the counting made a no-op: one order."""
    rows = _rows(24)
    random.Random(seed).shuffle(rows)
    counted, rec = _counted(lambda: _order(rows))
    assert rec["stable_ties_counts"]["arbitrate"] == 24
    ids, score = _ids(24, seed)
    committed, _ = _counted(lambda: list(_commit_order(ids, score, True, monkeypatch)))
    monkeypatch.setattr(core, "_count_ties", lambda where, scores: None)
    assert _order(rows) == counted
    assert _commit_order(ids, score, True, monkeypatch) == committed


def test_the_run_records_the_counts_only_when_on():
    from tests.test_sidelobe_guard import _run as run_sample, _run_table
    table, _ = _run_table(lobes=False)
    st = run_sample(table, cfg=P.PassConfig(stable_ties=True))["stats"]
    assert st["stable_ties"] is True
    c = st["stable_ties_counts"]
    assert set(c) == set(_zero())
    assert c["tied_rows"] == c["arbitrate"] + c["arbitrate_c13_resort"] + c["commit_order"]
    off = run_sample(table, cfg=P.PassConfig())["stats"]
    assert "stable_ties_counts" not in off and "iso_child_owner_counts" not in off
