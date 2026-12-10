"""The end of a batch run: tables/evidence_levels.csv and the stamped series carry the FINAL tier.

A step after the levels (the merged isotope guard in its demote mode, the episode evidence) can
change a merged row's tier; the evidence table used to be written before those steps and the
series is stamped before them. The table is now written beside the merged ledger with the tier of
each pair whose merged tier changed refreshed, and the stamped series' tier label follows; the
levels do not move. Synthetic batch only.

Run: pytest tests/test_batch_write_order.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_evidence_outputs as EO  # noqa: E402

from peaky.batch import assign_batch as AB  # noqa: E402

FLIP = {"Assigned": "Candidate", "Candidate": "Assigned"}


def _run(tmp_path, monkeypatch, *, late_change: bool, **kw):
    with monkeypatch.context() as mp:        # each run patches the originals, never a previous run's patch
        return _run_in(tmp_path, mp, late_change=late_change, **kw)


def _run_in(tmp_path, monkeypatch, *, late_change: bool, **kw):
    seen = {}
    real = AB._merged_isotope_guard

    def guard(merged, levels, *a, **k):
        rec = real(merged, levels, *a, **k)
        if late_change:
            # a late step changes ONE tier on the merged ledger, after the levels were computed
            hit = merged.index[(merged["neutral_formula"] == "C10H16O4") & (merged["adduct"] == "[M-H]-")]
            i = hit[0] if len(hit) else merged.index[0]
            seen["key"] = (str(merged.at[i, "neutral_formula"]), str(merged.at[i, "adduct"]))
            seen["before"] = str(merged.at[i, "tier"])
            merged.at[i, "tier"] = FLIP[seen["before"]]
        return rec

    monkeypatch.setattr(AB, "_merged_isotope_guard", guard)
    # every spectrum also holds the two analyte lines of the synthetic ledger, so the series has stamps
    lines = [EO.C.ion_mz("C10H16O4", "[M-H]-"), EO.C.ion_mz("C7H12O4", "[M-H]-")]
    table = EO._batch_table
    monkeypatch.setattr(EO, "_batch_table", lambda spec, height=500.0: table(
        {k: list(v) + lines for k, v in spec.items()}, height))
    if kw:
        real_run = AB.run
        monkeypatch.setattr(AB, "run", lambda *a, **k: real_run(*a, **{**k, **kw}))
    EO._run_batch(tmp_path, monkeypatch)
    return seen


def _tables(tmp_path):
    merged = pd.read_csv(tmp_path / "merged_ledger.csv", keep_default_na=False)
    lv = pd.read_csv(tmp_path / "tables" / "evidence_levels.csv", keep_default_na=False)
    ts = pd.read_parquet(tmp_path / "per_file" / "_batch_ts.parquet")
    return merged, lv, ts


def test_a_late_tier_change_reaches_the_evidence_table_and_the_stamp_and_no_level_moves(tmp_path, monkeypatch):
    seen = _run(tmp_path / "late", monkeypatch, late_change=True)
    _run(tmp_path / "none", monkeypatch, late_change=False)
    m1, lv1, ts1 = _tables(tmp_path / "late")
    m0, lv0, ts0 = _tables(tmp_path / "none")
    n, a = seen["key"]
    new = FLIP[seen["before"]]
    row = m1[(m1.neutral_formula == n) & (m1.adduct == a)]
    assert row["tier"].tolist() == [new]
    is_pair = (lv1.neutral_formula == n) & (lv1.adduct == a)
    # the table's own (pooled) tier is untouched; merged_tier carries the final merged tier
    assert lv1[AB.MERGED_TIER][is_pair].tolist() == [new]
    assert lv0[AB.MERGED_TIER][is_pair].tolist() == [seen["before"]]
    other = lv0.drop(columns=AB.MERGED_TIER).columns
    pd.testing.assert_frame_equal(lv1[other], lv0[other])          # levels and the pooled tier do not move
    assert (lv1.loc[~is_pair, AB.MERGED_TIER] == lv0.loc[~is_pair, AB.MERGED_TIER]).all()
    # the stamped series: the identity's peaks carry the final tier
    st1 = ts1[(ts1.neutral_formula == n) & (ts1.adduct == a)]
    st0 = ts0[(ts0.neutral_formula == n) & (ts0.adduct == a)]
    assert len(st1) == len(st0) > 0 and set(st1["tier"]) == {new} and set(st0["tier"]) == {seen["before"]}
    oth1 = ts1[~((ts1.neutral_formula == n) & (ts1.adduct == a))]
    oth0 = ts0[~((ts0.neutral_formula == n) & (ts0.adduct == a))]
    assert oth1["tier"].fillna("<NA>").tolist() == oth0["tier"].fillna("<NA>").tolist()


def test_the_summary_names_the_trace_label_order_and_the_duplicate_mark(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, late_change=False)
    summ = json.load(open(tmp_path / "batch_summary.json"))
    assert summ["trace_label_order"] == "files" and summ["traces"]["trace_label_order"] == "files"
    assert summ["merge_gates"]["dup_identity"]["n_identities"] == 0
    assert summ["merge_gates"]["tier_refresh"] == {"n_pairs_tier_changed": 0, "n_stamped_peaks_retiered": 0,
                                                   "n_identities_same_stamp_position": 0}
    merged = pd.read_csv(tmp_path / "merged_ledger.csv")
    assert not [c for c in merged.columns if c.startswith("win_")]    # the default order does not read them
    assert "dup_identity_of" not in merged.columns


def test_the_vote_order_is_recorded_and_keeps_its_keys_on_the_ledger(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, late_change=False, trace_label_order="vote")
    summ = json.load(open(tmp_path / "batch_summary.json"))
    assert summ["trace_label_order"] == "vote" and summ["traces"]["trace_label_order"] == "vote"
    cols = pd.read_csv(tmp_path / "merged_ledger.csv").columns
    assert {"win_regular", "win_vote_class", "win_n_assigned", "win_best_ion", "win_ion"} <= set(cols)


def test_an_unknown_trace_label_order_stops_the_run_before_any_work():
    with pytest.raises(ValueError):
        AB.run(peaks=pd.DataFrame(), out_dir="unused", trace_label_order="score", log=lambda *a: None)


def _merged(nf, tiers, mz=None):
    return pd.DataFrame({"mz": mz or [200.0 + i for i in range(len(nf))], "neutral_formula": nf,
                         "adduct": ["[M-H]-"] * len(nf), "tier": tiers, "n_files": [2] * len(nf),
                         "ion_score": [0.9] * len(nf)})


def test_final_levels_table_adds_merged_tier_and_counts_only_changed_values():
    lv = pd.DataFrame({"neutral_formula": ["A1", "B2", "C3"], "adduct": ["[M-H]-"] * 3,
                       "tier": ["Assigned", "Assigned", "Candidate"], "evidence_level": ["3a", "4b", "5a"]})
    before = AB._tier_map(_merged(["A1", "B2"], ["Assigned", "Candidate"]))
    after = _merged(["A1", "B2"], ["Candidate", "Candidate"])
    out, rec = AB.final_levels_table(lv, before, after)
    assert out["tier"].tolist() == lv["tier"].tolist()                 # the pooled tier is never overwritten
    assert out[AB.MERGED_TIER].tolist()[:2] == ["Candidate", "Candidate"] and pd.isna(out[AB.MERGED_TIER].iloc[2])
    assert rec["n_pairs_tier_changed"] == 1                             # A1 only: B2's value did not change
    assert out["evidence_level"].tolist() == lv["evidence_level"].tolist()
    assert list(out.columns) == ["neutral_formula", "adduct", "tier", AB.MERGED_TIER, "evidence_level"]
    _, rec0 = AB.final_levels_table(lv, AB._tier_map(after), after)
    assert rec0["n_pairs_tier_changed"] == 0


def test_merged_tier_of_an_identity_on_two_rows_is_the_principal_rows():
    lv = pd.DataFrame({"neutral_formula": ["A1"], "adduct": ["[M-H]-"], "tier": ["Assigned"]})
    two = _merged(["A1", "A1"], ["Candidate", "Assigned"])
    two["n_files"] = [5, 1]
    out, _ = AB.final_levels_table(lv, {}, two)
    assert out[AB.MERGED_TIER].tolist() == ["Assigned"]                # the better tier, not the first row


def test_refresh_stamped_tiers_touches_only_the_merged_analyte_stamps():
    ts = pd.DataFrame({"neutral_formula": ["A1", "A1", None, "B2", "A1"],
                       "adduct": ["[M-H]-", "[M-H]-", None, "[M-H]-", "[M-H]-"],
                       "tier": ["Assigned", "Assigned", None, "Assigned", "Assigned"],
                       "stamp_source": ["M0", "M0", "observed", "M0", "predicted"],
                       "ion_mz": [200.0, 200.0, 150.0, 201.0, 201.0]})
    merged = _merged(["A1", "B2"], ["Candidate", "Assigned"])
    assert AB.refresh_stamped_tiers(ts, merged) == 2
    t = ts["tier"].tolist()
    # a non-M0 stamp that carries a reading keeps its tier
    assert t[:2] == ["Candidate", "Candidate"] and pd.isna(t[2]) and t[3] == "Assigned" and t[4] == "Assigned"
    assert AB.refresh_stamped_tiers(ts, merged) == 0


def test_refresh_stamped_tiers_without_stamp_source_does_nothing():
    ts = pd.DataFrame({"neutral_formula": ["A1"], "adduct": ["[M-H]-"], "tier": ["Assigned"], "ion_mz": [200.0]})
    assert AB.refresh_stamped_tiers(ts, _merged(["A1"], ["Candidate"])) == 0 and ts["tier"].tolist() == ["Assigned"]


def test_refresh_stamped_tiers_keys_each_stamp_to_its_own_row():
    # one identity on two merged rows with different tiers: each row's stamps keep that row's tier
    merged = _merged(["A1", "A1"], ["Assigned", "Candidate"], mz=[200.0, 200.004])
    merged["mz_trace"] = [200.0001, np.nan]
    ts = pd.DataFrame({"neutral_formula": ["A1"] * 4, "adduct": ["[M-H]-"] * 4,
                       "tier": ["Candidate", "Assigned", "Assigned", "Assigned"],
                       "stamp_source": ["M0"] * 4, "ion_mz": [200.0001, 200.0001, 200.004, 199.9]})
    assert AB.refresh_stamped_tiers(ts, merged) == 2
    # row 1 stamps (at its trace centre) -> Assigned; row 2 stamps (at its anchor) -> Candidate;
    # a stamp no single row claims keeps its tier
    assert ts["tier"].tolist() == ["Assigned", "Assigned", "Candidate", "Assigned"]


def test_two_rows_stamping_from_one_position_are_left_alone_and_counted():
    # one identity on two rows that stamp from the same position: no stamp can be tied to one row,
    # so none is refreshed (a late tier change stays in the series) and the identity is counted
    merged = _merged(["A1", "A1", "B2"], ["Assigned", "Candidate", "Candidate"], mz=[200.0, 200.0, 201.0])
    ts = pd.DataFrame({"neutral_formula": ["A1", "A1", "B2"], "adduct": ["[M-H]-"] * 3,
                       "tier": ["Candidate", "Assigned", "Assigned"], "stamp_source": ["M0"] * 3,
                       "ion_mz": [200.0, 200.0, 201.0]})
    stats = {}
    assert AB.refresh_stamped_tiers(ts, merged, stats=stats) == 1
    assert ts["tier"].tolist() == ["Candidate", "Assigned", "Candidate"]
    assert stats == {"n_identities_same_stamp_position": 1}
    stats = {}
    AB.refresh_stamped_tiers(ts, _merged(["A1"], ["Assigned"]), stats=stats)
    assert stats == {"n_identities_same_stamp_position": 0}


def test_the_evidence_table_is_written_next_to_the_merged_ledger():
    text = Path(AB.__file__).read_text()
    w_ev = text.rindex('os.path.join(TAB, "evidence_levels.csv"), index=False)')
    w_m = text.index('merged.to_csv(os.path.join(out_dir, "merged_ledger.csv"), index=False)')
    episode = text.index("ee_table, merge_gates[\"episode_evidence\"] = _EE.judge(")
    guard = text.index('merge_gates["isotope_guard"] = _merged_isotope_guard(')
    assert guard < w_ev and episode < w_ev < w_m
    # ... and the plain table is written first, as soon as the levels are made (a crashed run keeps one)
    w_early = text.index('os.path.join(TAB, "evidence_levels.csv"), index=False)')
    assert w_early < guard and w_early < w_ev


def test_a_run_that_fails_after_the_levels_still_leaves_the_plain_table(tmp_path, monkeypatch):
    # a normal run: the final table, merged_tier next to tier
    _run(tmp_path / "ok", monkeypatch, late_change=False)
    final = pd.read_csv(tmp_path / "ok" / "tables" / "evidence_levels.csv", keep_default_na=False)
    cols = list(final.columns)
    assert cols[cols.index("tier") + 1] == AB.MERGED_TIER
    # a step between the levels and the merged ledger fails: the table the levels made is on disk
    with monkeypatch.context() as mp:
        def boom(*a, **k):
            raise RuntimeError("a step after the levels failed")
        mp.setattr(AB, "_claims_summary", boom)
        with pytest.raises(RuntimeError, match="after the levels"):
            _run(tmp_path / "crash", monkeypatch, late_change=False)
    p = tmp_path / "crash" / "tables" / "evidence_levels.csv"
    assert p.is_file() and not (tmp_path / "crash" / "merged_ledger.csv").exists()
    early = pd.read_csv(p, keep_default_na=False)
    assert AB.MERGED_TIER not in early.columns
    # ... the final table less merged_tier (no tier moved in between)
    pd.testing.assert_frame_equal(early, final.drop(columns=AB.MERGED_TIER))


def test_the_isotope_guard_demoting_a_merged_row_after_the_levels_reaches_merged_tier(tmp_path, monkeypatch):
    """The case the late write exists for, through the run's own guard in its demote mode: the merged row of
    one reading is made Candidate after the levels; `tier` keeps the pooled tier, `merged_tier` the new one,
    and the summary counts the pair."""
    from peaky.assignment import isoguard as IG
    from peaky.assignment import passes as PA
    key = ("C10H16O4", "[M-H]-")
    # the levels' own isotope facts, stood in: this pair's 34S line is absent, and the gate is open
    monkeypatch.setattr(IG, "pair_facts", lambda pairs: {key: ["34S line absent in the pooled files"]})
    monkeypatch.setattr(IG, "reliability", lambda *a, **k: {"n_ref": 9, "n_agree": 9, "agreement": 1.0,
                                                            "reliable": True})
    _run(tmp_path, monkeypatch, late_change=False, cfg=PA.PassConfig(isotope_guard="demote"))
    summ = json.load(open(tmp_path / "batch_summary.json"))
    assert summ["merge_gates"]["isotope_guard"]["demoted"] == 1
    assert summ["merge_gates"]["tier_refresh"]["n_pairs_tier_changed"] > 0
    m = pd.read_csv(tmp_path / "merged_ledger.csv", keep_default_na=False)
    lv = pd.read_csv(tmp_path / "tables" / "evidence_levels.csv", keep_default_na=False)
    row = (m.neutral_formula == key[0]) & (m.adduct == key[1])
    pair = (lv.neutral_formula == key[0]) & (lv.adduct == key[1])
    assert m.loc[row, "tier"].tolist() == ["Candidate"]
    assert lv.loc[pair, AB.MERGED_TIER].tolist() == ["Candidate"]
    assert lv.loc[pair, "tier"].tolist() == ["Assigned"]                 # the pooled tier is kept


def test_merged_tier_is_in_the_header_whatever_the_table_carries():
    merged = _merged(["A1"], ["Candidate"])
    # no reading columns: the column is there, empty
    out, rec = AB.final_levels_table(pd.DataFrame({"tier": ["Assigned"], "evidence_level": ["4b"]}), {}, merged)
    assert list(out.columns) == ["tier", AB.MERGED_TIER, "evidence_level"] and pd.isna(out[AB.MERGED_TIER].iloc[0])
    assert rec["n_pairs_tier_changed"] == 0
    # no tier column: before the trailing mass-axis columns, which stay last
    from peaky.assignment.levels import axis as AXL
    lv = pd.DataFrame({"neutral_formula": ["A1"], "adduct": ["[M-H]-"], "evidence_level": ["4b"],
                       **{c: [np.nan] for c in AXL.LEVEL_COLUMNS}})
    out, _ = AB.final_levels_table(lv, {}, merged)
    assert list(out.columns) == ["neutral_formula", "adduct", "evidence_level", AB.MERGED_TIER,
                                 *AXL.LEVEL_COLUMNS]
    assert out[AB.MERGED_TIER].tolist() == ["Candidate"]
    # no tier and no axis columns: last
    out, _ = AB.final_levels_table(lv.drop(columns=list(AXL.LEVEL_COLUMNS)), {}, merged)
    assert list(out.columns)[-1] == AB.MERGED_TIER
    # an empty levels table keeps its header and gains the column
    empty = pd.DataFrame(columns=["neutral_formula", "adduct", "tier", "evidence_level"])
    out, rec = AB.final_levels_table(empty, {}, merged)
    assert list(out.columns) == ["neutral_formula", "adduct", "tier", AB.MERGED_TIER, "evidence_level"]
    assert not len(out) and rec["n_pairs_tier_changed"] == 0
    # a table that already carries the column (a re-level of a run made with it): recomputed in place
    lv2 = pd.DataFrame({"neutral_formula": ["A1"], "adduct": ["[M-H]-"], "tier": ["Assigned"],
                        AB.MERGED_TIER: ["Assigned"], "evidence_level": ["4b"]})
    out, _ = AB.final_levels_table(lv2, {}, merged)
    assert list(out.columns) == list(lv2.columns) and out[AB.MERGED_TIER].tolist() == ["Candidate"]
