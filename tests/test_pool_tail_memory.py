"""The pooled batch's tail memory: what is no longer read is not held.

  * the pooled pipeline cuts its time series to the columns read after the selection
    (`pipeline.pool_series_columns`): the loader's other columns are freed before the assignment,
    and every output is the one the full table gave;
  * THE COVERAGE RULE's record (selection['rule'], rule_not_held.csv, rule_units.csv) is taken right
    after the residual selection, before the residual files run; the rule and its per-row arrays and
    the cover's stamp are then dropped, so they are not alive through the residual per-file runs, the
    second merge and the batch checks; the record, the tables and the log read as before.

A pooled batch of 12 M rows over 198 files reached its memory cap in the record's table with the
whole loader table, the rule and both stamps alive. Offline: no network."""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from peaky import pipeline as PL
from peaky.assignment import assign as A
from peaky.batch import assign_batch as AB
from peaky.batch import sampling as SS
from tests.test_rowterm_memory import _alive_frames, _offline, _with_single_spectrum_lines


@pytest.fixture
def _orbi():
    from peaky.chem import reference_ions as RI
    from peaky.io import io_mascope as IO
    from tests.test_massqc import _orbi_batch
    IO.clear_axis_correction()
    yield _orbi_batch(np.random.default_rng(41), RI.nitrate())
    IO.clear_axis_correction()


def _rules_alive() -> int:
    gc.collect()
    return sum(1 for o in gc.get_objects() if isinstance(o, SS.BrightRule))


# --------------------------------------------------------------------------- the early record + the drops
def test_the_residual_files_run_without_the_rule_or_the_covers_stamp(tmp_path, monkeypatch, _orbi):
    ts = _with_single_spectrum_lines(_orbi)
    n = len(ts)
    order: list = []
    real_run, real_rec, real_rut = A.run, SS.coverage_rule_record, SS.rule_units_table

    def spy_run(sid, *a, **k):
        order.append(("run", str(sid), _rules_alive(), len(_alive_frames(n, with_col="ion_formula"))))
        return real_run(sid, *a, **k)

    made = {}
    real_uni, real_sel = SS.residual_universe, SS.select_residual_cover
    monkeypatch.setattr(SS, "residual_universe", lambda *a, **k: made.setdefault("bins", real_uni(*a, **k)))
    monkeypatch.setattr(SS, "select_residual_cover", lambda *a, **k: made.setdefault("rsel", real_sel(*a, **k)))

    def spy_rec(*a, **k):
        out = real_rec(*a, **k)
        order.append(("record", out[0]))
        made["rec_kw"] = dict(k)
        return out

    def spy_rut(*a, **k):
        order.append(("units",))
        made["rut_kw"] = dict(k)
        # the spans as they are AT the call: assign_batch adds to the same dict later
        made["spans_at_call"] = set(k["target_spans"] or ())
        return real_rut(*a, **k)

    monkeypatch.setattr(A, "run", spy_run)
    monkeypatch.setattr(SS, "coverage_rule_record", spy_rec)
    monkeypatch.setattr(SS, "rule_units_table", spy_rut)
    lines: list = []
    real_ab = AB.run
    monkeypatch.setattr(AB, "run", lambda **kw: real_ab(**{**kw, "log": lambda *a, **k: lines.append(
        " ".join(str(x) for x in a))}))
    res = _offline(ts, tmp_path)
    resid = res["summary"]["selection"]["residual"]["sample_ids"]
    assert resid                                                 # the residual stage ran (a second merge)
    runs = [o for o in order if o[0] == "run"]
    cover = [o for o in runs if o[1] not in set(resid)]
    later = [o for o in runs if o[1] in set(resid)]
    assert cover and later and all(o[2] >= 1 for o in cover)     # the cover runs beside the rule
    # the residual files: no rule, no stamp alive (the cover's was read by the selection, then dropped)
    assert all(o[2] == 0 for o in later), later
    assert all(o[3] == 0 for o in later), later
    # the record and its table were taken once, after the selection, before the first residual file
    kinds = [o[0] for o in order]
    i_rec, i_units, i_first = kinds.index("record"), kinds.index("units"), runs.index(later[0])
    assert kinds.count("record") == 1 and kinds.count("units") == 1
    assert i_rec < i_units < order.index(later[0])
    assert i_first == len(cover)
    # every input of the record is the final one: the residual stage's universe and picks, the cover's wall,
    # the targets of every pick (the residual picks' included)
    kw = made["rec_kw"]
    assert kw["residual_bins"] is made["bins"] and kw["residual_sel"] is made["rsel"]
    assert kw["residual_reason"] is None and kw["s_per_spectrum_job"] is not None
    assert set(resid) <= made["spans_at_call"] and made["rut_kw"]["peaks"] is not None
    # ... and filed as before: the summary's record is that record; the tables are written
    rec = [o for o in order if o[0] == "record"][0][1]
    summ = json.load(open(tmp_path / "batch_summary.json"))
    assert summ["selection"]["rule"] == json.loads(json.dumps(rec, default=str))
    assert list(summ["selection"]).index("rule") == list(summ["selection"]).index("targeted") - 1
    assert (tmp_path / "tables" / "rule_not_held.csv").exists() and (tmp_path / "tables" / "rule_units.csv").exists()
    # the log line where it always was: after the second merge, before the targeted record and the post-merge step
    i_line = [i for i, s in enumerate(lines) if "coverage rule:" in s and "held after" in s]
    assert len(i_line) == 1
    i_resid = max(i for i, s in enumerate(lines) if "residual stage:" in s and "more file" in s)
    i_last_done = max(i for i, s in enumerate(lines) if " done " in s or "done " in s.split("]")[-1][:6])
    assert i_line[0] > i_resid and i_line[0] > i_last_done


def test_without_residual_picks_the_record_is_taken_where_it_always_was(tmp_path, monkeypatch, _orbi):
    order: list = []
    real_rec = SS.coverage_rule_record
    monkeypatch.setattr(SS, "coverage_rule_record",
                        lambda *a, **k: (order.append(_rules_alive()), real_rec(*a, **k))[1])
    res = _offline(_orbi, tmp_path, residual=False)
    assert order and order[0] >= 1
    summ = json.load(open(tmp_path / "batch_summary.json"))
    assert summ["selection"]["rule"]["held"] and res["summary"]["selection"]["rule"] == summ["selection"]["rule"]
    assert (tmp_path / "tables" / "rule_units.csv").exists()


# --------------------------------------------------------------------------- the slim pooled table
SENTINELS = {"junk_float": 1.5, "junk_text": "loader column", "ionization_mechanism": "x"}


def test_the_kept_columns_are_every_later_reader_s():
    cols = ["sample_item_id", "mz", "height", "datetime_utc", "signal_to_noise", "zone", "sample_item_name",
            "sample_batch_name", "peak_id", *SENTINELS]
    ts_cols = [c for c in PL.TS_COLS if c in cols]
    assert PL.pool_series_columns(ts_cols, "zone", cols) == [*PL.TS_COLS, "zone", "sample_item_name"]
    # the group column IS a TS column, no name: no duplicate, nothing else
    assert PL.pool_series_columns(ts_cols, "sample_item_id", cols[:5]) == list(PL.TS_COLS)
    df = pd.DataFrame({c: [1, 2] for c in cols}, index=[7, 3])
    df.attrs["k"] = {"v": 1}
    got = PL._slim_pool_series(df, ts_cols, "zone")
    assert list(got.columns) == [*PL.TS_COLS, "zone", "sample_item_name"]
    assert got.index.tolist() == [7, 3] and got.attrs == df.attrs
    assert not np.shares_memory(got["mz"].to_numpy(), df["mz"].to_numpy())       # copied: the loader frame frees
    same = df[[*PL.TS_COLS, "zone"]]
    assert PL._slim_pool_series(same, ts_cols, "zone") is same


def _pool_table(ts):
    """The offline batch as a pooled loader table: two zones, two batches, names, and loader columns
    nothing reads after the selection."""
    ts = ts.copy()
    sids = sorted(ts["sample_item_id"].unique())
    zone_a = set(sids[: len(sids) // 2])
    ts["zone"] = np.where(ts["sample_item_id"].isin(zone_a), "zone A", "zone B")
    ts["sample_batch_name"] = "only batch"
    ts["sample_item_name"] = "name " + ts["sample_item_id"].astype(str)
    for c, v in SENTINELS.items():
        ts[c] = v
    return ts


def _run_pool(ts_path, base, monkeypatch, *, slim=True, during=None):
    from peaky.batch import tracefirst as TFT
    from peaky.io import io_mascope as IO
    ts = pd.read_parquet(ts_path)
    tabs = {}
    for sid, g in ts.groupby("sample_item_id"):
        t = pd.DataFrame({"sample_item_id": sid, "peak_id": [f"{sid}-{i}" for i in range(len(g))],
                          "mz": g["mz"].to_numpy(), "sparsity": 0.0,
                          "area": g["height"].to_numpy() * 1e-3, "height": g["height"].to_numpy()})
        for c in TFT.MATCH_COLS:
            t[c] = None
        tabs[sid] = t
    del ts
    for sid, t in tabs.items():
        IO.register_offline_sample(sid, t, ["[M-H]-", "[M+NO3]-"])
    monkeypatch.setattr(IO, "connect", lambda *a, **k: None)
    if not slim:
        monkeypatch.setattr(PL, "_slim_pool_series", lambda ts, ts_cols, group_by: ts)
    if during is not None:
        real = AB.run
        monkeypatch.setattr(AB, "run", lambda **kw: (during(), real(**kw))[1])
    try:
        return PL.run_pooled_batches(batches="only", reagent="NO3", base_out=str(base), ts=str(ts_path),
                                     group_by="zone", out_name="slim pool", do_report=False,
                                     per_group_reports=True, n_jobs=1, k_min=2, k_max=2, residual_k_max=2,
                                     episodes=True,   # the pooled episode stage is off by default: pinned on
                                     resolving_power=250000.0, log=lambda *a, **k: None,
                                     when=pd.Timestamp("2026-01-02T03:04:05Z").to_pydatetime())
    finally:
        monkeypatch.undo()
        for sid in tabs:
            IO.unregister_offline_sample(sid)


# wall-clock fields and the run's folder differ between two identical runs
# ... and "guard": the evidence top-up's crash-guard readings (this process's cgroup memory.current and limit),
# a reading of the run's environment like the wall times
_WALL = ("elapsed_s", "wall", "assign_wall_s", "est_extra_wall_s", "run_dir", "guard")


def _scrub(o):
    if isinstance(o, dict):
        return {k: ("<wall>" if k in _WALL else _scrub(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub(v) for v in o]
    return o


def _outputs(run_dir: Path) -> dict:
    out = {}
    for p in sorted(run_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(run_dir))
        if p.suffix == ".json":
            out[rel] = _scrub(json.loads(p.read_text()))
        elif p.suffix == ".jsonl":
            out[rel] = [_scrub(json.loads(x)) for x in p.read_text().splitlines() if x.strip()]
        else:
            out[rel] = p.read_bytes()
    return out


def test_the_slim_pool_reads_what_the_full_table_gave_and_frees_the_loader_columns(tmp_path, monkeypatch, _orbi):
    ts = _pool_table(_with_single_spectrum_lines(_orbi))
    path = tmp_path / "pooled.parquet"
    ts.to_parquet(path)
    n = len(ts)
    del ts                     # the pool reads its table from the parquet: no other holder of it here
    seen = {}

    def during():
        # the assignment starts: no table with the loader's columns is alive (nor its block of floats)
        seen["loader_frames"] = len(_alive_frames(n, with_col="junk_float"))
        seen["slim_frames"] = len(_alive_frames(n, with_col="zone"))

    full = _run_pool(path, tmp_path / "full", monkeypatch, slim=False)
    slim = _run_pool(path, tmp_path / "slim", monkeypatch, during=during)
    assert seen["loader_frames"] == 0, seen
    assert seen["slim_frames"] >= 1, seen
    assert full["assign"]["summary"]["selection"]["residual"]["sample_ids"]      # residual picks: names + groups
    a, b = _outputs(tmp_path / "full"), _outputs(tmp_path / "slim")
    assert sorted(a) == sorted(b)
    diff = [k for k in a if a[k] != b[k]]
    assert not diff, diff
    # the residual picks carry their names and groups (the slim table kept both)
    sel = pd.read_csv(Path(slim["ctx"].out_dir) / "tables" / "selected_samples.csv")
    res = sel[sel["role"] == "residual"] if "role" in sel.columns else sel.iloc[0:0]
    assert len(res) and res["sample_item_name"].str.startswith("name ").all()
    assert set(res["zone"]) <= {"zone A", "zone B"}
    for g in slim["group_runs"]:
        assert (Path(g) / "tables" / "selected_samples.csv").exists()
    assert [Path(g).name.split("_")[0] for g in slim["group_runs"]] == \
           [Path(g).name.split("_")[0] for g in full["group_runs"]]
