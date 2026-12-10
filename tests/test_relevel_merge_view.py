"""An offline re-level reads each per-file ledger as the batch's level stage does (targeted.merge_view).

In a batch, the evidence levels read a TARGETED file only on its merge scope (assign_batch: `level_ledgers =
{sid: targeted.merge_view(...)}`); its own per_file/<sid>_ledger.csv keeps the readings outside that scope (they
served its calibration and its per-file evidence). `peaky relevel` and scripts/level_ledger.py read the run dir
through `levels.context.source_inputs_from_run_dir`, which must apply the same view, or an offline re-level counts
the out-of-scope rows: more files per pair, pairs only those rows read, and levels that move.

The pool (tests/fixtures/topup/topup_harness.py, the evidence top-up OFF): a06 is the residual pick, targeted at
Y = C9H10O2 [M+H]+. Its ledger also reads X = C10H19O6PS2 [M+H]+ (and Z) outside its merge scope. The batch reads X
in 2 files (a03, b05): its isotope test lacks files and X sits at 5a. Counting a06's out-of-scope reading gives X 3
files and moves it: so the parity below fails without the view (the counterfactual test shows it does).
"""
import json
import os
import sys

import pandas as pd
import pytest

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "topup")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import topup_harness as H  # noqa: E402
import level_ledger as LL  # noqa: E402
from peaky.assignment import calfile as CF  # noqa: E402
from peaky.assignment import evidence as EV  # noqa: E402
from peaky.assignment import targeted as TGT  # noqa: E402
from peaky.assignment.levels import context as CX  # noqa: E402

KEY = ["neutral_formula", "adduct"]


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        t = H.build_pool()
        H.patch(t, mp.setattr)
        return H.run_pool(str(tmp_path_factory.mktemp("relevel_mv")), t, evidence_topup=False)
    finally:
        mp.undo()


def _inrun(r):
    return pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_levels.csv"))


def _relevel(r, out):
    CF.relevel_run(r["out_dir"], None, out_dir=str(out), log=lambda *a, **k: None)
    return pd.read_csv(os.path.join(str(out), "tables", "evidence_levels.csv"))


def _keyed(df):
    return df.assign(neutral_formula=df["neutral_formula"].astype(str), adduct=df["adduct"].astype(str)) \
        .sort_values(KEY, kind="mergesort").reset_index(drop=True)


def test_the_fixture_has_a_targeted_file_whose_out_of_scope_rows_read_x(pool):
    led = pd.read_csv(os.path.join(pool["out_dir"], "per_file", "a06_ledger.csv"), low_memory=False)
    assert TGT.MERGE_COL in led.columns
    x = led[(led["neutral_formula"] == H.X[0]) & (led["role"] == "M0")]
    assert len(x) == 1 and not TGT._truthy(x[TGT.MERGE_COL].iloc[0])      # a reading outside the merge scope
    v = TGT.merge_view(led)
    assert not ((v["neutral_formula"] == H.X[0]) & (v["role"] == "M0")).any()   # the batch does not read it
    lv = _inrun(pool).set_index("neutral_formula")
    assert int(lv.loc[H.X[0], "n_files_obs"]) == 2 and lv.loc[H.X[0], "evidence_level"] == "5a"


def test_relevel_equals_the_in_run_levels(pool, tmp_path):
    a, b = _keyed(_inrun(pool)), _keyed(_relevel(pool, tmp_path / "rl"))
    assert list(a.columns) == list(b.columns)
    assert list(zip(a["neutral_formula"], a["adduct"])) == list(zip(b["neutral_formula"], b["adduct"]))
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_without_the_view_the_relevel_differs(pool, tmp_path, monkeypatch):
    """The counterfactual: a raw read of the per-file ledgers (the code before the fix) counts a06's
    out-of-scope reading of X: 3 files, and its level moves off the batch's."""
    monkeypatch.setattr(CX, "level_view", lambda led: led)
    b = _relevel(pool, tmp_path / "raw").set_index("neutral_formula")
    a = _inrun(pool).set_index("neutral_formula")
    assert int(b.loc[H.X[0], "n_files_obs"]) == 3 != int(a.loc[H.X[0], "n_files_obs"])
    assert b.loc[H.X[0], "evidence_level"] != a.loc[H.X[0], "evidence_level"]


def test_level_ledger_script_reads_the_batch_view(pool, monkeypatch):
    """scripts/level_ledger.py on the run dir: the script's own decision gives the in-run level on every pair,
    and the pair set and file counts the batch read; with a raw read X's file count and level move."""
    a = _keyed(_inrun(pool))
    s = _keyed(LL.run([pool["out_dir"]], log=lambda *a_, **k: None))
    assert list(zip(a["neutral_formula"], a["adduct"])) == list(zip(s["neutral_formula"], s["adduct"]))
    assert a["evidence_level"].tolist() == s["evidence_level"].astype(str).tolist()
    monkeypatch.setattr(CX, "level_view", lambda led: led)
    raw = LL.run([pool["out_dir"]], log=lambda *a_, **k: None).set_index("neutral_formula")
    assert raw.loc[H.X[0], "evidence_level"] != a.set_index("neutral_formula").loc[H.X[0], "evidence_level"]


def test_level_ledger_height_share_reads_the_batch_view(pool):
    """--vector's % of committed M0 height: a targeted file's out-of-scope readings carry no batch level."""
    rd = pool["out_dir"]
    lv = _inrun(pool)
    view = LL.per_file_view(rd)
    raw = {os.path.basename(p)[: -len("_ledger.csv")]: pd.read_csv(p, low_memory=False)
           for p in sorted(__import__("glob").glob(os.path.join(rd, "per_file", "*_ledger.csv")))}
    m0 = lambda d: float(pd.to_numeric(d.loc[d["role"] == "M0", "height"]).sum())   # noqa: E731
    assert m0(view["a06"]) < m0(raw["a06"])                 # a06's out-of-scope X / Z rows are not read
    assert all(view[s] is not None and len(view[s]) == len(raw[s]) for s in raw)
    sh = LL.height_share(lv, view, None)
    assert abs(sum(v for v in sh.values() if v == v) - 100.0) < 1e-9


def test_a_legacy_run_without_merge_scope_reads_its_ledgers_untouched(pool, tmp_path):
    """A run whose per-file ledgers carry no merge_scope column (made before the merge scope): the view is
    the ledger itself, so the run dir reads exactly as a raw read."""
    import shutil
    rd = tmp_path / "legacy"
    shutil.copytree(pool["out_dir"], rd)
    for f in os.listdir(rd / "per_file"):
        if f.endswith("_ledger.csv"):
            p = rd / "per_file" / f
            d = pd.read_csv(p, low_memory=False)
            d.drop(columns=[TGT.MERGE_COL], errors="ignore").to_csv(p, index=False)
    inp = CX.source_inputs_from_run_dir(str(rd))
    for sid, led in inp.per_file.items():
        raw = pd.read_csv(rd / "per_file" / f"{sid}_ledger.csv", low_memory=False)
        pd.testing.assert_frame_equal(led, raw)
        assert CX.level_view(raw) is raw
    with open(rd / "batch_summary.json") as fh:
        assert json.load(fh)


def test_the_relevel_lend_reads_the_receiving_files_full_ledgers(pool):
    """The calibration lend centres a receiving file on its WHOLE ledger (the batch's calpool does): a targeted
    file the lend can reach is read in full, the others stay the levels' views; no json, nothing is re-read."""
    rd = pool["out_dir"]
    inp = CX.source_inputs_from_run_dir(rd)
    summ = json.loads(json.dumps(inp.summary))
    for st in summ["per_file"]:
        if st["sample_id"] == "a06":
            st["degeneracy_cal"] = None
    got = CF._lend_ledgers(rd, summ, inp.per_file, {"width": {}})
    raw = pd.read_csv(os.path.join(rd, "per_file", "a06_ledger.csv"), low_memory=False)
    pd.testing.assert_frame_equal(got["a06"], raw)
    assert (got["a06"]["role"] == "M0").sum() > (inp.per_file["a06"]["role"] == "M0").sum()
    assert all(got[s] is inp.per_file[s] for s in got if s != "a06")
    assert CF._lend_ledgers(rd, summ, inp.per_file, None) is inp.per_file


def test_relevel_run_hands_the_lend_the_full_ledger_of_a_receiving_targeted_file(pool, tmp_path, monkeypatch):
    """End to end: `relevel_run` with a calibration json gives `lend_to_summary` a06's WHOLE ledger
    when a06 calibrated neither alone nor on the pool (its out-of-scope Assigned M0 rows count for its centre, as
    the batch's calpool reads them), and every other file its merge view."""
    import shutil
    rd = tmp_path / "uncal"
    shutil.copytree(pool["out_dir"], rd)
    with open(rd / "batch_summary.json") as fh:
        summ = json.load(fh)
    for st in summ["per_file"]:
        if st["sample_id"] == "a06":
            st["degeneracy_cal"] = None
    with open(rd / "batch_summary.json", "w") as fh:
        json.dump(summ, fh)
    seen = {}

    def lend(summary, per_file, record, **kw):
        seen.update(per_file)
        return json.loads(json.dumps(summary)), None, "captured by the test", {}
    monkeypatch.setattr(CF, "lend_to_summary", lend)
    CF.relevel_run(str(rd), {"width": {}}, out_dir=str(tmp_path / "rl"), log=lambda *a, **k: None)
    raw = pd.read_csv(rd / "per_file" / "a06_ledger.csv", low_memory=False)
    pd.testing.assert_frame_equal(seen["a06"], raw)
    views = CX.source_inputs_from_run_dir(str(rd)).per_file
    assert (seen["a06"]["role"] == "M0").sum() > (views["a06"]["role"] == "M0").sum()
    for s in views:
        if s != "a06":
            pd.testing.assert_frame_equal(seen[s], views[s])


def test_names_only_writes_merged_tier_as_the_full_relevel_does(pool, tmp_path):
    """`relevel --names-only` on a run whose evidence table has no merged_tier (a run made before the column)
    reads the run's merged ledger as the full re-level does: both write the column, next to `tier`, with the
    same values."""
    import shutil

    from peaky.assignment.levels import universe as UV
    from peaky.batch.assign_batch import MERGED_TIER
    rd = tmp_path / "old"
    shutil.copytree(pool["out_dir"], rd)
    lp = rd / "tables" / "evidence_levels.csv"
    old = pd.read_csv(lp, low_memory=False, keep_default_na=False, dtype=str)
    assert MERGED_TIER in old.columns
    old.drop(columns=[MERGED_TIER]).to_csv(lp, index=False)
    try:
        CF.relevel_run(str(rd), None, out_dir=str(tmp_path / "full"), universe="none", log=lambda *a, **k: None)
        CF.rename_run(str(rd), out_dir=str(tmp_path / "names"), universe="none", log=lambda *a, **k: None)
    finally:
        UV.configure()
    read = lambda d: pd.read_csv(os.path.join(str(d), "tables", "evidence_levels.csv"),   # noqa: E731
                                 keep_default_na=False, dtype=str)
    full, names = _keyed(read(tmp_path / "full")), _keyed(read(tmp_path / "names"))
    for t in (full, names):
        cols = list(t.columns)
        assert cols[cols.index("tier") + 1] == MERGED_TIER
    # the same header, column for column (the universe columns included)
    assert list(full.columns) == list(names.columns)
    assert list(zip(full["neutral_formula"], full["adduct"])) == list(zip(names["neutral_formula"], names["adduct"]))
    assert full[MERGED_TIER].tolist() == names[MERGED_TIER].tolist()
    assert (names[MERGED_TIER] != "").any()
    # ... and the run's own value where it had one
    assert names[MERGED_TIER].tolist() == _keyed(old)[MERGED_TIER].tolist()


@pytest.mark.parametrize("layout", ["as_written", "universe_last", "merged_tier_first", "merged_tier_after_universe"])
def test_names_only_header_is_the_full_relevel_header(pool, tmp_path, layout):
    """`relevel --names-only` writes tables/evidence_levels.csv with the full re-level's header (the universe
    columns right after the record, merged_tier beside `tier`) whether the run's own table holds the universe
    columns where the levels write them or last (an earlier re-name), and wherever the run's own table holds
    merged_tier (first, or after the universe block), every value unchanged: the same table, read by column
    name, as a re-name of the table as written; a re-name of its own output keeps that header.
    Open case, not covered here: a table the full re-level writes without the universe columns (no pair
    assessed, no window) still gains them under names-only, since the naming step adds them."""
    import shutil

    from peaky.assignment.levels import naming as NM
    from peaky.assignment.levels import universe as UV
    from peaky.batch.assign_batch import MERGED_TIER
    read = lambda d: pd.read_csv(os.path.join(str(d), "tables", "evidence_levels.csv"),   # noqa: E731
                                 keep_default_na=False, dtype=str)
    rd = tmp_path / "run"
    shutil.copytree(pool["out_dir"], rd)
    own = read(rd)
    assert set(NM.UNIVERSE_COLUMNS) <= set(own.columns)
    assert MERGED_TIER in own.columns
    cols = list(own.columns)
    if layout == "universe_last":
        cols = [c for c in cols if c not in NM.UNIVERSE_COLUMNS] + list(NM.UNIVERSE_COLUMNS)
    elif layout == "merged_tier_first":
        cols = [MERGED_TIER] + [c for c in cols if c != MERGED_TIER]
    elif layout == "merged_tier_after_universe":
        cols = [c for c in cols if c != MERGED_TIER]
        at = cols.index(NM.UNIVERSE_COLUMNS[-1]) + 1
        cols = cols[:at] + [MERGED_TIER] + cols[at:]
    assert cols.index("tier") + 1 != cols.index(MERGED_TIER) or layout in ("as_written", "universe_last")
    own[cols].to_csv(rd / "tables" / "evidence_levels.csv", index=False)
    try:
        CF.relevel_run(str(pool["out_dir"]), None, out_dir=str(tmp_path / "full"), universe="none",
                       log=lambda *a, **k: None)
        CF.rename_run(str(pool["out_dir"]), out_dir=str(tmp_path / "ref"), universe="none", log=lambda *a, **k: None)
        CF.rename_run(str(rd), out_dir=str(tmp_path / "names"), universe="none", log=lambda *a, **k: None)
        CF.rename_run(str(tmp_path / "names"), out_dir=str(tmp_path / "again"), universe="none",
                      log=lambda *a, **k: None)
    finally:
        UV.configure()
    full, ref, names, again = (read(tmp_path / d) for d in ("full", "ref", "names", "again"))
    assert list(names.columns) == list(full.columns) == list(ref.columns) == list(again.columns)
    # the universe columns are one block, in their own order, right after the record
    at = list(names.columns).index(NM.UNIVERSE_COLUMNS[0])
    assert list(names.columns)[at:at + len(NM.UNIVERSE_COLUMNS)] == list(NM.UNIVERSE_COLUMNS)
    assert list(names.columns)[at - 1] == "iterations"
    # only the order moved: the same columns as the run's own table, the same values by name
    assert set(names.columns) == set(own.columns)
    pd.testing.assert_frame_equal(_keyed(names), _keyed(ref))
    pd.testing.assert_frame_equal(_keyed(again), _keyed(ref))


def test_universe_columns_in_place_moves_only_the_block():
    """The reorder on a synthetic table: the universe block goes after the last record column, before the
    trailing fact columns; nothing is added or dropped; a table with no universe column is returned as is."""
    from peaky.assignment.levels import naming as NM
    U = list(NM.UNIVERSE_COLUMNS)
    head = ["neutral_formula", "adduct", "evidence_level", "claim", "iterations"]
    tail = ["n_files_obs", "tier", "merged_tier"]
    t = pd.DataFrame([[str(i) for i in range(len(head) + len(tail) + len(U))]], columns=head + tail + U)
    out = CF._universe_columns_in_place(t)
    assert list(out.columns) == head + U + tail
    assert out.iloc[0].to_dict() == t.iloc[0].to_dict()
    # a partial block keeps its own order and is not completed
    p = t.drop(columns=U[1:3])
    assert list(CF._universe_columns_in_place(p).columns) == head + [c for c in U if c not in U[1:3]] + tail
    bare = t.drop(columns=U)
    assert CF._universe_columns_in_place(bare) is bare
