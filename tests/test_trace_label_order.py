"""Which label keeps a trace when several merged rows land on one (timeseries.collapse_trace_labels).

'files' (the default) ranks the merged row's n_files -- every file of its cluster -- first; 'vote'
ranks as the merge's vote (assign_batch._vote) ranks ions, from the winning ion's own keys align
writes on the row (timeseries.VOTE_ORDER_COLUMNS): a regular reading before an ion-only one, the
evidence class, the files carrying the ion, the files where it is Assigned, its best score, its
text. A missing number ranks last. Without the columns 'vote' falls back to 'files'. Synthetic only.

Run: pytest tests/test_trace_label_order.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from peaky.batch import assign_batch as AB
from peaky.batch import timeseries as TS

NAN = np.nan


def _two_labels(vote=None, **extra):
    """Two merged rows on ONE trace: X (cluster of 5 files, score 0.95), Y (cluster of 3, score 0.80).
    `vote` = per row (regular, class, n_files_ion, n_assigned, best_ion)."""
    d = {"mz": [300.1000, 300.1003], "mz_trace": [300.1001, 300.1002],
         "neutral_formula": ["C10H20O9", "C11H24O8"], "adduct": ["[M-H]-", "[M-H]-"],
         "tier": ["Candidate", "Candidate"], "ion_score": [0.95, 0.80], "n_files": [5, 3]}
    if vote is not None:
        (rx, cx, nx, ax, bx), (ry, cy, ny, ay, by) = vote
        d.update(win_regular=[rx, ry], win_vote_class=[cx, cy], n_files_ion=[nx, ny],
                 win_n_assigned=[ax, ay], win_best_ion=[bx, by],
                 win_ion=["C10H19O9-", "C11H23O8-"])
    d.update(extra)
    return pd.DataFrame(d)


def _winner(m, order="vote"):
    TS.collapse_trace_labels(m, tol_ppm=6.0, log=None, label_order=order)
    return m.loc[m["trace_role"] == TS.TRACE_WINNER, "neutral_formula"].tolist()


def test_files_order_is_the_default_and_unchanged():
    m = _two_labels(vote=((1, 0, 2, 0, 0.9), (1, 1, 3, 0, 0.9)))
    out = TS.collapse_trace_labels(m, tol_ppm=6.0, log=None)
    assert m.loc[m.trace_role == TS.TRACE_WINNER, "neutral_formula"].tolist() == ["C10H20O9"]
    assert out["trace_label_order"] == "files"


def test_vote_order_ranks_the_class_over_the_file_count():
    # class and count disagree: X is carried by more files, Y has the better class
    m = _two_labels(vote=((1, 0, 5, 5, 0.9), (1, 1, 2, 0, 0.5)))
    assert _winner(m.copy(), "files") == ["C10H20O9"]
    assert _winner(m) == ["C11H24O8"]


def test_vote_order_puts_a_regular_reading_before_an_ion_only_one():
    # an ion-only reading of class 2 in 2 files against a regular Assigned reading of class 0 in 5
    m = _two_labels(vote=((0, 2, 2, 0, 0.99), (1, 0, 5, 5, 0.80)), tier=["Candidate", "Assigned"])
    assert _winner(m) == ["C11H24O8"]


def test_vote_order_then_files_then_assigned_files_then_score_then_text():
    assert _winner(_two_labels(vote=((1, 1, 2, 0, 0.9), (1, 1, 3, 0, 0.9)))) == ["C11H24O8"]
    assert _winner(_two_labels(vote=((1, 1, 3, 0, 0.9), (1, 1, 3, 2, 0.9)))) == ["C11H24O8"]
    assert _winner(_two_labels(vote=((1, 1, 3, 2, 0.8), (1, 1, 3, 2, 0.9)))) == ["C11H24O8"]
    # a full tie of the vote's numbers: the ion's text, ascending (C10... before C11...)
    assert _winner(_two_labels(vote=((1, 1, 3, 2, 0.9), (1, 1, 3, 2, 0.9)))) == ["C10H20O9"]


def test_labels_equal_on_every_vote_number_are_ranked_by_the_ion_text():
    # only the ion text differs: the ascending text wins although the other label has the higher score
    m = _two_labels(vote=((1, 1, 3, 2, 0.9), (1, 1, 3, 2, 0.9)))
    m["win_ion"] = ["C11H19O9-", "C10H23O8-"]
    assert _winner(m) == ["C11H24O8"]


def test_a_missing_class_or_file_count_ranks_last():
    assert _winner(_two_labels(vote=((1, NAN, 5, 5, 0.9), (1, 0, 1, 0, 0.1)))) == ["C11H24O8"]
    assert _winner(_two_labels(vote=((1, 1, NAN, 5, 0.9), (1, 1, 1, 0, 0.1)))) == ["C11H24O8"]


def test_vote_order_without_the_vote_columns_falls_back_to_files():
    m = _two_labels()
    out = TS.collapse_trace_labels(m, tol_ppm=6.0, log=None, label_order="vote")
    assert m.loc[m.trace_role == TS.TRACE_WINNER, "neutral_formula"].tolist() == ["C10H20O9"]
    assert out["trace_label_order"] == "files"


def test_an_unknown_order_is_refused():
    with pytest.raises(ValueError):
        TS.collapse_trace_labels(_two_labels(), tol_ppm=6.0, log=None, label_order="score")


def test_align_writes_the_winning_ions_vote_keys():
    def rows(nf, cls, tier="Candidate", score=0.9):
        return pd.DataFrame({"mz": [250.0], "neutral_formula": [nf], "adduct": ["[M-H]-"],
                             "tier": [tier], "ion_score": [score], "vote_class": [cls]})
    per_file = {"f1": rows("C9H18O8", 0), "f2": rows("C9H18O8", 0), "f3": rows("C9H18O8", 0),
                "f4": rows("C12H14O6", 2, "Assigned", 0.7), "f5": rows("C12H14O6", 1, "Candidate", 0.8)}
    merged, _ = AB.align(per_file, tol_ppm=6.0)
    assert len(merged) == 1
    r = merged.iloc[0]
    # the class decides the ion before the count (the vote), and the row carries the ion's own keys
    assert r["neutral_formula"] == "C12H14O6" and int(r["win_vote_class"]) == 2 and int(r["win_regular"]) == 1
    assert int(r["n_files_ion"]) == 2 and int(r["win_n_assigned"]) == 1 and r["win_best_ion"] == pytest.approx(0.8)
    assert r["win_ion"] and int(r["n_files"]) == 5
    assert set(TS.VOTE_ORDER_COLUMNS) <= set(merged.columns)


def test_the_vote_docstring_no_longer_claims_the_two_orders_agree():
    doc = AB._vote.__doc__
    assert "The count-first order is the one" not in doc and "label_order='vote'" in doc


_DIFF_KEYS = {"n_label_differs", "label_differs", "label_differs_truncated"}


def _two_traces():
    """Trace A (m/z 300.1): the orders disagree (X has more files, Y the better class).
    Trace B (m/z 410.2): they agree (P has more files and the better class). Plus a single row."""
    return pd.DataFrame({
        "mz": [300.1000, 300.1003, 410.2000, 410.2004, 520.3000],
        "mz_trace": [300.1001, 300.1002, 410.2001, 410.2003, 520.3000],
        "neutral_formula": ["C10H20O9", "C11H24O8", "C15H24O9", "C16H28O8", "C20H30O9"],
        "adduct": ["[M-H]-", "[M-H]-", "[M+NO3]-", "[M-H]-", "[M-H]-"],
        "tier": ["Candidate"] * 5, "ion_score": [0.95, 0.80, 0.90, 0.85, 0.90],
        "n_files": [5, 3, 6, 2, 4],
        "win_regular": [1, 1, 1, 1, 1], "win_vote_class": [0, 1, 2, 0, 1],
        "n_files_ion": [5, 2, 6, 2, 4], "win_n_assigned": [5, 0, 3, 0, 1],
        "win_best_ion": [0.9, 0.5, 0.9, 0.85, 0.9],
        "win_ion": ["C10H19O9-", "C11H23O8-", "C15H24O9NO3-", "C16H27O8-", "C20H29O9-"]})


def test_vote_records_where_the_two_orders_disagree():
    m = _two_traces()
    out = TS.collapse_trace_labels(m, tol_ppm=6.0, log=None, label_order="vote")
    assert out["trace_label_order"] == "vote"
    assert out["n_multi_label_traces"] == 2
    assert out["n_label_differs"] == 1 and out["label_differs_truncated"] is False
    tid_a = int(m.loc[0, "trace_id"])
    assert out["label_differs"] == [{"trace_id": tid_a, "mz_trace": 300.1002,
                                     "kept": "C11H23O8- [M-H]-", "files_order": "C10H19O9- [M-H]-"}]
    import json
    json.dumps(out)        # plain types only


def test_vote_winners_are_unchanged_by_the_record():
    m = _two_traces()
    TS.collapse_trace_labels(m, tol_ppm=6.0, log=None, label_order="vote")
    assert m["trace_role"].tolist() == [TS.TRACE_COLLAPSED, TS.TRACE_WINNER,
                                        TS.TRACE_WINNER, TS.TRACE_COLLAPSED, TS.TRACE_SINGLE]
    f = _two_traces()
    TS.collapse_trace_labels(f, tol_ppm=6.0, log=None, label_order="files")
    assert f["trace_role"].tolist() == [TS.TRACE_WINNER, TS.TRACE_COLLAPSED,
                                        TS.TRACE_WINNER, TS.TRACE_COLLAPSED, TS.TRACE_SINGLE]


def test_the_record_keys_are_absent_under_files_and_on_the_fall_back():
    out = TS.collapse_trace_labels(_two_traces(), tol_ppm=6.0, log=None)
    assert out["trace_label_order"] == "files" and not (_DIFF_KEYS & set(out))
    assert set(out) == {"n_traces", "n_collapsed", "n_multi_label_traces", "trace_label_order"}
    fb = _two_traces().drop(columns=["win_vote_class"])
    out = TS.collapse_trace_labels(fb, tol_ppm=6.0, log=None, label_order="vote")
    assert out["trace_label_order"] == "files" and not (_DIFF_KEYS & set(out))


def test_a_missing_label_cell_is_written_as_a_question_mark():
    m = _two_traces()
    m.loc[1, "win_ion"] = NAN
    m = m.drop(columns=["adduct"])
    out = TS.collapse_trace_labels(m, tol_ppm=6.0, log=None, label_order="vote")
    assert out["label_differs"][0]["kept"] == "? ?"
    assert out["label_differs"][0]["files_order"] == "C10H19O9- ?"


def test_the_record_is_truncated_at_200_in_ascending_mz():
    n = 205
    base = 200.0 + 1.0 * np.arange(n)[::-1]          # generated in descending m/z
    mz = np.repeat(base, 2)
    m = pd.DataFrame({"mz": mz, "mz_trace": mz + np.tile([0.0, 1e-5], n),
                      "neutral_formula": [f"C{i}" for i in range(2 * n)], "adduct": ["[M-H]-"] * (2 * n),
                      "tier": ["Candidate"] * (2 * n), "ion_score": [0.9] * (2 * n),
                      "n_files": np.tile([5, 3], n), "win_regular": [1] * (2 * n),
                      "win_vote_class": np.tile([0, 1], n), "n_files_ion": np.tile([5, 2], n),
                      "win_n_assigned": [0] * (2 * n), "win_best_ion": [0.9] * (2 * n),
                      "win_ion": [f"I{i}-" for i in range(2 * n)]})
    out = TS.collapse_trace_labels(m, tol_ppm=6.0, log=None, label_order="vote")
    assert out["n_label_differs"] == n and out["label_differs_truncated"] is True
    assert len(out["label_differs"]) == TS.LABEL_DIFFERS_MAX == 200
    mzs = [e["mz_trace"] for e in out["label_differs"]]
    assert mzs == sorted(mzs) and mzs[0] == pytest.approx(200.0, abs=1e-4)
    assert out["label_differs"][0] == {"trace_id": 0, "mz_trace": 200.0,
                                       "kept": f"I{2 * n - 1}-" + " [M-H]-", "files_order": f"I{2 * n - 2}- [M-H]-"}


def test_the_command_line_takes_the_order_on_batch_and_pool():
    from peaky import cli
    p = cli.build_parser()
    for verb in ("batch", "pool"):
        acts = [a for a in p._subparsers._group_actions[0].choices[verb]._actions
                if "--trace-label-order" in a.option_strings]
        assert len(acts) == 1 and acts[0].default == "files" and tuple(acts[0].choices) == ("files", "vote")
