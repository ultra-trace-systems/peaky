"""The retro builder of batch/halclusters.py: the (sid, mz) area join and its refusals, offset reads that a
smooth lock correction leaves unchanged, the run refusals, the slab join's memory and an end-to-end table on a
planted run directory (urea-like reagent)."""
from __future__ import annotations

import json
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from peaky.batch import halclusters as HC
from tests.test_halclusters import BIOCIDE_CL2_LIKE, R, _row, ion_mz, series


def _series_cache(n=200, dup=True):
    rng = np.random.default_rng(3)
    S = pd.DataFrame(dict(sample_item_id=[f"s{i % 7}" for i in range(n)], mz=np.round(rng.uniform(50, 400, n), 6),
                          height=np.round(rng.uniform(100, 1e4, n), 1)))
    S = S.drop_duplicates(["sample_item_id", "mz"]).reset_index(drop=True)
    C = S.assign(area=S["height"] * 3.0)
    if dup:                                                         # match-expanded rows of one peak
        C = pd.concat([C, C.iloc[:15]], ignore_index=True).sample(frac=1.0, random_state=1).reset_index(drop=True)
    return S, C


def test_area_join_aligned_with_duplicates():
    S, C = _series_cache()
    a = HC.area_join(S, C)
    assert a.dtype == np.float32 and np.allclose(a, S["height"] * 3.0, rtol=1e-6)


def test_area_join_refusals():
    S, C = _series_cache()
    bad = C.copy()
    k = bad.duplicated(["sample_item_id", "mz"], keep="first").idxmax()
    bad.loc[k, "area"] += 1.0                                       # one duplicate group of unequal area
    with pytest.raises(HC.HC0Error, match="more than one"):
        HC.area_join(S, bad)
    with pytest.raises(HC.HC0Error, match="matches no cache row"):  # a series row missing from the cache
        HC.area_join(S, C[~((C["sample_item_id"] == S.at[0, "sample_item_id"]) & (C["mz"] == S.at[0, "mz"]))])
    extra = pd.concat([C, pd.DataFrame([dict(sample_item_id="s0", mz=999.0, height=1.0, area=1.0)])])
    with pytest.raises(HC.HC0Error, match="count"):                 # an extra duplicate-free cache row
        HC.area_join(S, extra)
    with pytest.raises(HC.HC0Error, match="heights differ"):
        HC.area_join(S, C.assign(height=C["height"] + 1.0))
    with pytest.raises(HC.HC0Error, match="series has a"):
        HC.area_join(pd.concat([S, S.iloc[:1]], ignore_index=True), C)


def test_a_lock_correction_leaves_offset_reads_unchanged():
    S = series([(BIOCIDE_CL2_LIKE, 200, ())])
    mz = ion_mz(BIOCIDE_CL2_LIKE)
    a = HC.build_table(S, [mz], resolution=R).lines.iloc[0]
    S2 = S.assign(mz=S["mz"] * (1 + 1.0e-6))                        # a 1.0 ppm smooth correction of the series
    b = HC.build_table(S2, [mz], resolution=R).lines.iloc[0]
    assert b["mz"] == mz                                            # line_mz is the unit's m/z, never the series'
    for k in (2, 4):                                                # an offset of k Da moves by <= k x 1 ppm
        assert abs(a[f"dapex{k}_mDa"] - b[f"dapex{k}_mDa"]) * 1e-3 <= k * 1.0e-6 * (1 + 1e-6) + 1e-9
    for c in ("req_Cl", "n_Cl", "hal_sets", "best", "n_null", "null_req_Cl"):
        assert a[c] == b[c]


def test_retro_refuses_slices_and_large_axis_corrections():
    HC.retro_checks({"selection": {"n_virtual_samples": None}, "mass_axis": {"applied": True, "max_abs_ppm": 1.9}})
    with pytest.raises(HC.HC0Error, match="virtual"):
        HC.retro_checks({"selection": {"n_virtual_samples": 1}})
    with pytest.raises(HC.HC0Error, match="2.50 ppm"):
        HC.retro_checks({"mass_axis": {"applied": True, "max_abs_ppm": 2.5}})


def test_slab_join_memory_on_two_million_rows():
    n = 2_000_000
    rng = np.random.default_rng(0)
    mz = np.round(rng.uniform(40, 600, n), 7)
    S = pd.DataFrame(dict(sample_item_id=pd.Categorical(np.repeat([f"s{i}" for i in range(50)], n // 50)), mz=mz,
                          height=np.ones(n)))
    S = S.drop_duplicates(["sample_item_id", "mz"]).reset_index(drop=True)
    C = S.assign(area=1.0)
    tracemalloc.start()
    try:
        HC.area_join(S, C)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= 120 * 2 ** 20


RUN_SWITCHES = {"gate_area": "1", "vk": "0", "tier": "0", "assoc": "0"}      # the state a default run records


def _run_dir(tmp_path, with_gate=True, switches=RUN_SWITCHES, selection=None):
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    (run / "tables").mkdir()
    S = series([(BIOCIDE_CL2_LIKE, 200, ())])
    S["sample_item_id"] = "sid" + S["sample_item_id"].astype(str)
    S["datetime_utc"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(S.index.map(lambda i: 0), unit="s")
    S.to_parquet(run / "data" / "Ur_ts.parquet", index=False)
    json.dump({"resolution": R, "reagent": "Ur", "sample_ids": sorted(S["sample_item_id"].unique()),
               "selection": selection if selection is not None else {"n_virtual_samples": None},
               "mass_axis": {"applied": False, "max_abs_ppm": 0.2},
               **({"halclusters": {"ran": True, "switches": dict(switches) if isinstance(switches, dict) else switches}}
                  if switches is not None else {})},
              open(run / "batch_summary.json", "w"))
    pd.DataFrame(dict(unit=[0], unit_mz=[ion_mz(BIOCIDE_CL2_LIKE)])).to_csv(run / "tables" / "rule_units.csv",
                                                                         index=False)
    pd.DataFrame([_row(ion_mz(BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+")]).to_csv(run / "merged_ledger.csv",
                                                                              index=False)
    if with_gate:
        pd.DataFrame(columns=["mz", "neutral_formula", "adduct", "verdict"]).to_csv(
            run / "tables" / "isotopologue_rows.csv", index=False)
    return run


def test_retro_end_to_end(tmp_path):
    run = _run_dir(tmp_path)
    out = tmp_path / "hc0"
    side = HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=HC.switches({}), log=lambda *_: None)
    assert side["builder"] == "retro" and side["run_key"] == "L1:k" and side["interface"] == "hc0-level/3"
    assert side["run_token"] is None
    L = pd.read_csv(out / "hc0_verdicts.csv", dtype=str, keep_default_na=False)
    assert list(L.columns) == HC.LINE_COLS and float(L["line_mz"].iloc[0]) == ion_mz(BIOCIDE_CL2_LIKE)
    ev = pd.read_csv(out / "hc0_row_evidence.csv", dtype=str, keep_default_na=False)
    assert ev["usable"].tolist() == ["Cl"]
    for f in ("hc0_detail.csv", "hc0_row_detail.csv", "hc0_null_detail.csv", "hc0_pairs.csv", "envelope_record.csv"):
        assert (out / f).is_file()
    ref = HC.Reference(sets=[HC.set_from_tables("one", str(out), str(run))])
    assert ref.sets[0].lines["n_null"].iloc[0] == int(pd.read_csv(out / "hc0_detail.csv")["n_null"].iloc[0])


def test_retro_without_a_gate_source_writes_nothing(tmp_path):
    run = _run_dir(tmp_path, with_gate=False)
    out = tmp_path / "hc0"
    with pytest.raises(HC.HC0Error, match="no table written"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=HC.switches({}), log=lambda *_: None)
    assert not out.exists()


def test_cli_never_writes_inside_the_run_dir(tmp_path):
    run = _run_dir(tmp_path)
    with pytest.raises(HC.HC0Error, match="inside the run dir"):
        HC.main(["retro", str(run), "--run-key", "L1:k", "--out", str(run / "tables")])


def test_cli_reference_needs_every_declared_switch():
    with pytest.raises(HC.HC0Error, match="every switch"):
        HC._parse_switches("vk=1,tier=1")
    assert HC._parse_switches("gate_area=1,vk=1,tier=1,assoc=1") == {"gate_area": "1", "vk": "1", "tier": "1",
                                                                     "assoc": "1"}


# --------------------------------------------------------------------------- the run's switch state, the slice record
REAL_SELECTION = {"rule": {"n_virtual_samples": 0}, "brightness": {"n_virtual_samples": 0},
                  "slices": {"n_slices": 0, "n_files_sliced": 0}}


@pytest.mark.parametrize("path, value", [(("rule", "n_virtual_samples"), 3), (("brightness", "n_virtual_samples"), 2),
                                         (("slices", "n_slices"), 4), (("slices", "n_files_sliced"), 1)])
def test_h1b_c_retro_refuses_a_run_whose_selection_records_slices_where_the_batch_writes_them(path, value):
    """The batch writes selection.rule / selection.brightness n_virtual_samples and selection.slices n_slices /
    n_files_sliced; it never writes a top-level selection.n_virtual_samples. Any of them > 0 refuses."""
    sel = json.loads(json.dumps(REAL_SELECTION))
    HC.retro_checks({"selection": sel})                                  # all zero: accepted
    sel[path[0]][path[1]] = value
    with pytest.raises(HC.HC0Error, match="time slices"):
        HC.retro_checks({"selection": sel})


def test_h1b_c_retro_accepts_absent_or_null_slice_records():
    HC.retro_checks({})
    HC.retro_checks({"selection": {"rule": {"n_virtual_samples": None}, "slices": {}}})
    HC.retro_checks({"selection": {"rule": None, "brightness": None, "slices": None}})


def test_h1b_c_a_sliced_run_writes_no_table(tmp_path):
    run = _run_dir(tmp_path, selection={**REAL_SELECTION, "slices": {"n_slices": 6, "n_files_sliced": 2}})
    out = tmp_path / "hc0"
    with pytest.raises(HC.HC0Error, match="time slices"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=HC.switches({}), log=lambda *_: None)
    assert not out.exists()


def test_h1b_c_retro_refuses_when_the_live_switch_state_differs_from_the_runs_recorded_one(tmp_path):
    run = _run_dir(tmp_path)
    out = tmp_path / "hc0"
    live = dict(HC.switches({}), assoc="1", vk="1")
    with pytest.raises(HC.HC0Error, match=r"switch state.*vk: live 1, run 0; assoc: live 1, run 0"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=live, log=lambda *_: None)
    assert not out.exists()
    side = HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(RUN_SWITCHES), log=lambda *_: None)
    assert side["switches"] == RUN_SWITCHES                             # stamped with the run's state


def test_h1b_c_retro_reads_the_shell_switches_as_the_live_state(tmp_path, monkeypatch):
    run = _run_dir(tmp_path, switches={**RUN_SWITCHES, "tier": "1"})
    out = tmp_path / "hc0"
    monkeypatch.delenv("PEAKY_HC0_TIER", raising=False)
    with pytest.raises(HC.HC0Error, match="tier: live 0, run 1"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), log=lambda *_: None)
    monkeypatch.setenv("PEAKY_HC0_TIER", "1")
    side = HC.retro(str(run), run_key="L1:k", out_dir=str(out), log=lambda *_: None)
    assert side["switches"] == {**RUN_SWITCHES, "tier": "1"}


def test_h1b_c_a_run_without_a_recorded_state_needs_a_declared_one(tmp_path):
    run = _run_dir(tmp_path, switches=None)
    out = tmp_path / "hc0"
    with pytest.raises(HC.HC0Error, match="recorded no HC0 switch state"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(RUN_SWITCHES), log=lambda *_: None)
    with pytest.raises(HC.HC0Error, match="gate_area: live 1, run 0"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(RUN_SWITCHES),
                 declared={**RUN_SWITCHES, "gate_area": "0"}, log=lambda *_: None)
    assert not out.exists()
    side = HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(RUN_SWITCHES), declared=dict(RUN_SWITCHES),
                    log=lambda *_: None)
    assert side["switches"] == RUN_SWITCHES


def test_h1b_c_a_declared_state_never_overrides_a_recorded_one(tmp_path):
    run = _run_dir(tmp_path)
    with pytest.raises(HC.HC0Error, match="declared.*differs from the state the run recorded"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(tmp_path / "hc0"), live=dict(RUN_SWITCHES, assoc="1"),
                 declared=dict(RUN_SWITCHES, assoc="1"), log=lambda *_: None)


def test_h1b_c_the_cli_refuses_a_mismatch_and_takes_a_declared_state(tmp_path, monkeypatch):
    run = _run_dir(tmp_path, switches=None)
    for k in HC.SWITCH_ENV.values():
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(HC.HC0Error, match="recorded no HC0 switch state"):
        HC.main(["retro", str(run), "--run-key", "L1:k", "--out", str(tmp_path / "a")])
    assert HC.main(["retro", str(run), "--run-key", "L1:k", "--out", str(tmp_path / "b"),
                    "--declared", "gate_area=1,vk=0,tier=0,assoc=0"]) == 0
    assert json.load(open(tmp_path / "b" / "hc0_verdicts.json"))["switches"] == RUN_SWITCHES
    monkeypatch.setenv("PEAKY_HC0_ASSOC", "1")
    with pytest.raises(HC.HC0Error, match="assoc: live 1, run 0"):
        HC.main(["retro", str(run), "--run-key", "L1:k", "--out", str(tmp_path / "c"),
                 "--declared", "gate_area=1,vk=0,tier=0,assoc=0"])
    assert not (tmp_path / "c").exists()


# --------------------------------------------------------------------------- the recorded state must be a full state
FULL_LIVE = {"gate_area": "1", "vk": "0", "tier": "0", "assoc": "0"}


@pytest.mark.parametrize("recorded", [{**FULL_LIVE, "extra": "1"},                    # a superset of the switches
                                      {"gate_area": "1", "vk": "0"}],                  # a partial state
                         ids=["superset", "partial"])
def test_h1b_fix1_a_recorded_state_that_is_not_the_full_switch_set_is_refused(tmp_path, recorded):
    """A superset is never accepted with its extra switch dropped, and a partial one never dies on a KeyError: both
    are refused, by run_switch_state and by retro, before anything is written."""
    with pytest.raises(HC.HC0Error, match="not a full state"):
        HC.run_switch_state({"halclusters": {"switches": recorded}})
    run = _run_dir(tmp_path, switches=recorded)
    out = tmp_path / "hc0"
    with pytest.raises(HC.HC0Error, match="not a full state"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(FULL_LIVE), log=lambda *_: None)
    assert not out.exists()


# --------------------------------------------------------------------------- declared= / live= validated as the CLI does
def test_h1b_fix1_api_declared_partial_raises_hc0error_not_keyerror(tmp_path):
    run = _run_dir(tmp_path, switches=None)
    with pytest.raises(HC.HC0Error, match="declared"):
        HC.run_switch_state({}, {"gate_area": "1"})
    with pytest.raises(HC.HC0Error, match="declared"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(tmp_path / "o"), live=dict(FULL_LIVE),
                 declared={"gate_area": "1"}, log=lambda *_: None)
    assert not (tmp_path / "o").exists()


BAD_STATES = [{**FULL_LIVE, "gate_area": "yes"}, {**FULL_LIVE, "vk": 2}, {**FULL_LIVE, "x": "0"},
              {**FULL_LIVE, "tier": None},
              {**FULL_LIVE, "gate_area": True}, {**FULL_LIVE, "vk": False}]       # a bool is not '0' / '1' (nor an int)


@pytest.mark.parametrize("bad", BAD_STATES)
def test_h1b_fix1_api_declared_or_live_with_a_bad_key_or_value_is_refused(tmp_path, bad):
    run = _run_dir(tmp_path, switches=None)
    out = tmp_path / "o"
    with pytest.raises(HC.HC0Error, match="declared"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(FULL_LIVE), declared=bad, log=lambda *_: None)
    with pytest.raises(HC.HC0Error, match="live"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=bad, declared=dict(FULL_LIVE), log=lambda *_: None)
    with pytest.raises(HC.HC0Error, match="live"):                     # the same live state on a recorded run
        HC.retro(str(_run_dir(tmp_path / "r", switches=FULL_LIVE)), run_key="L1:k", out_dir=str(out), live=bad,
                 log=lambda *_: None)
    assert not out.exists()


@pytest.mark.parametrize("bad", BAD_STATES)
def test_h1b_fix2_a_recorded_state_with_a_bad_key_or_value_is_refused(tmp_path, bad):
    """The recorded state is held to the same rule as declared= and live=: a bool (True / False), None, 'yes', 2 or a
    foreign key is never stamped; run_switch_state and retro refuse it before anything is written."""
    with pytest.raises(HC.HC0Error, match="recorded"):
        HC.run_switch_state({"halclusters": {"switches": bad}})
    with pytest.raises(HC.HC0Error, match="recorded"):
        HC.run_switch_state({"halclusters": {"switches": bad}}, dict(FULL_LIVE))
    run = _run_dir(tmp_path, switches=bad)
    out = tmp_path / "o"
    with pytest.raises(HC.HC0Error, match="recorded"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(FULL_LIVE), log=lambda *_: None)
    assert not out.exists()


@pytest.mark.parametrize("v", [True, False])
def test_h1b_fix2_switch_state_refuses_a_bool_where_it_takes_an_int(v):
    """An int 0 / 1 is normalised to its string; a bool (an int subclass) is refused, never stamped 'True' / '1'."""
    for k in HC.SWITCH_ENV:
        with pytest.raises(HC.HC0Error, match="not a full state"):
            HC.switch_state({**FULL_LIVE, k: v}, what="declared")
    assert HC.switch_state({**FULL_LIVE, "vk": int(v)}, what="declared")["vk"] == str(int(v))


# --------------------------------------------------------------------------- a state that is not a mapping
NOT_A_MAPPING = ["gate_area=1,vk=0,tier=0,assoc=0", 5, ["gate_area", "vk", "tier", "assoc"],
                 [["gate_area", "1"], ["vk", "0"], ["tier", "0"], ["assoc", "0"]],      # pairs dict() would take
                 (("gate_area", "1"), ("vk", "0"), ("tier", "0"), ("assoc", "0"))]


@pytest.mark.parametrize("state", NOT_A_MAPPING, ids=["text", "int", "list", "pairs-list", "pairs-tuple"])
def test_h1b_fix2_a_recorded_or_declared_state_that_is_not_a_mapping_is_refused(tmp_path, state):
    """A recorded or declared state that is not a mapping (the --declared text itself, an int, a list; a list or tuple
    of (name, value) pairs that dict() would take as the full state) raises HC0Error, never the TypeError / ValueError
    of dict() and never read as a state."""
    with pytest.raises(HC.HC0Error, match="not a full state"):
        HC.switch_state(state, what="declared")
    with pytest.raises(HC.HC0Error, match="recorded"):
        HC.run_switch_state({"halclusters": {"switches": state}})
    with pytest.raises(HC.HC0Error, match="declared"):
        HC.run_switch_state({}, state)
    out = tmp_path / "o"
    with pytest.raises(HC.HC0Error, match="recorded"):
        HC.retro(str(_run_dir(tmp_path / "r", switches=state)), run_key="L1:k", out_dir=str(out),
                 live=dict(FULL_LIVE), log=lambda *_: None)
    with pytest.raises(HC.HC0Error, match="declared"):
        HC.retro(str(_run_dir(tmp_path / "d", switches=None)), run_key="L1:k", out_dir=str(out),
                 live=dict(FULL_LIVE), declared=state, log=lambda *_: None)
    assert not out.exists()


@pytest.mark.parametrize("text", ["gate_area,vk=0,tier=0,assoc=0", "gate_area=1,vk,tier=0,assoc=0"])
def test_h1b_fix2_a_declared_token_without_an_equals_sign_is_refused_with_the_cli_message(tmp_path, text):
    with pytest.raises(HC.HC0Error, match=r"--declared needs every switch of .* as name=0\|1"):
        HC._parse_switches(text)
    run = _run_dir(tmp_path, switches=None)
    with pytest.raises(HC.HC0Error, match=r"--declared needs every switch"):
        HC.main(["retro", str(run), "--run-key", "L1:k", "--out", str(tmp_path / "o"), "--declared", text])
    assert not (tmp_path / "o").exists()


def test_h1b_fix1_int_states_are_normalised_and_the_sidecar_carries_the_runs_strings(tmp_path):
    ints = {"gate_area": 1, "vk": 0, "tier": 0, "assoc": 0}
    assert HC.run_switch_state({}, ints) == FULL_LIVE
    assert HC.run_switch_state({"halclusters": {"switches": FULL_LIVE}}, ints) == FULL_LIVE   # equal, not 'differs'
    run = _run_dir(tmp_path, switches=None)
    out = tmp_path / "o"
    side = HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(ints), declared=dict(ints),
                    log=lambda *_: None)
    assert side["switches"] == FULL_LIVE                                # strings, from the run's state
    assert all(type(v) is str for v in side["switches"].values())
    assert json.load(open(out / "hc0_verdicts.json"))["switches"] == FULL_LIVE


def test_h1b_fix1_parse_switches_and_the_api_share_one_rule():
    assert HC._parse_switches("gate_area=1,vk=0,tier=0,assoc=0") == HC.switch_state(FULL_LIVE, what="declared")
    for text in ("gate_area=1,vk=0,tier=0", "gate_area=1,vk=0,tier=0,assoc=2", "gate_area=1,vk=0,tier=0,assoc=0,x=1"):
        with pytest.raises(HC.HC0Error, match="every switch"):
            HC._parse_switches(text)


@pytest.mark.parametrize("v", ["many", "2.5", [1], {"n": 1}])
def test_h1b_fix1_a_non_numeric_slice_value_is_refused_not_read_as_zero(tmp_path, v):
    with pytest.raises(HC.HC0Error, match="not a count"):
        HC.retro_checks({"selection": {"slices": {"n_slices": v}}})
    run = _run_dir(tmp_path, selection={**REAL_SELECTION, "slices": {"n_slices": v, "n_files_sliced": 0}})
    with pytest.raises(HC.HC0Error, match="not a count"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(tmp_path / "o"), live=dict(FULL_LIVE), log=lambda *_: None)
    assert not (tmp_path / "o").exists()


def test_h1b_fix1_numeric_slice_values_still_read_as_counts():
    HC.retro_checks({"selection": {"slices": {"n_slices": "0", "n_files_sliced": 0.0}, "rule": {"n_virtual_samples": None}}})
    for v in (3, "3", 2.0):
        with pytest.raises(HC.HC0Error, match="time slices"):
            HC.retro_checks({"selection": {"rule": {"n_virtual_samples": v}}})


# --------------------------------------------------------------------------- the slice record's containers and counts
#: what the batch writes (sampling / assign_batch): selection null or a dict; rule / brightness / slices null or a dict;
#: each count a non-negative int (or null)
@pytest.mark.parametrize("sel", [None, {}, REAL_SELECTION, {"rule": None, "brightness": None, "slices": None},
                                 {"rule": {"n_virtual_samples": None}, "slices": {"n_slices": 0, "n_files_sliced": 0}}])
def test_h1b_fix2_the_record_the_batch_writes_is_accepted(sel):
    HC.retro_checks({"selection": sel})


@pytest.mark.parametrize("sel", [["x"], "garbled", 3, {"slices": "garbled"}, {"rule": ["n_virtual_samples", 3]},
                                 {"brightness": 0}, {"slices": []}],
                         ids=["sel-list", "sel-text", "sel-int", "slices-text", "rule-list", "brightness-int",
                              "slices-empty-list"])
def test_h1b_fix2_a_slice_record_that_is_not_a_dict_is_refused(tmp_path, sel):
    """selection, selection.rule / brightness / slices: a record that is not a dict is garbled and refuses (HC0Error),
    never skipped as 'no slices' and never an AttributeError."""
    with pytest.raises(HC.HC0Error, match="garbled slice record"):
        HC.retro_checks({"selection": sel})
    run = _run_dir(tmp_path, selection=sel)
    with pytest.raises(HC.HC0Error, match="garbled slice record"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(tmp_path / "o"), live=dict(FULL_LIVE), log=lambda *_: None)
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("v", [True, False, "", 0.5, -1, -1.0, "-1", float("inf"), float("nan"), "1.5", " ",
                               "\u0660", "\uff10", "\u00b2"],
                         ids=["true", "false", "empty", "half", "minus1", "minus1.0", "minus1-text", "inf", "nan",
                              "1.5-text", "blank", "arabic-indic-zero", "fullwidth-zero", "superscript-two"])
def test_h1b_fix2_a_slice_count_that_is_not_a_non_negative_integer_is_refused(v):
    for rec, key in (("rule", "n_virtual_samples"), ("brightness", "n_virtual_samples"), ("slices", "n_slices"),
                     ("slices", "n_files_sliced")):
        with pytest.raises(HC.HC0Error, match="not a count"):
            HC.retro_checks({"selection": {rec: {key: v}}})
    with pytest.raises(HC.HC0Error, match="not a count"):
        HC.retro_checks({"selection": {"n_virtual_samples": v}})


# --------------------------------------------------------------------------- a recorded {} is garbled
def test_h1b_fix2_a_recorded_empty_switch_state_is_refused_not_read_as_none_recorded(tmp_path):
    """No batch summary records switches = {} (the writer always records the full state; a run before the
    switches existed has no halclusters.switches key at all). A recorded {} is a garbled record: refused, even with a
    declared state, before anything is written. An absent key still takes the declared state."""
    with pytest.raises(HC.HC0Error, match="recorded"):
        HC.run_switch_state({"halclusters": {"switches": {}}}, dict(FULL_LIVE))
    with pytest.raises(HC.HC0Error, match="recorded"):
        HC.run_switch_state({"halclusters": {"switches": {}}})
    with pytest.raises(HC.HC0Error, match="recorded"):                 # a recorded null: garbled as well
        HC.run_switch_state({"halclusters": {"switches": None}}, dict(FULL_LIVE))
    run = _run_dir(tmp_path, switches={})
    out = tmp_path / "o"
    with pytest.raises(HC.HC0Error, match="recorded"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(FULL_LIVE), declared=dict(FULL_LIVE),
                 log=lambda *_: None)
    assert not out.exists()
    assert HC.run_switch_state({"halclusters": {"ran": True}}, dict(FULL_LIVE)) == FULL_LIVE
    assert HC.run_switch_state({}, dict(FULL_LIVE)) == FULL_LIVE


# ------------------------------------------------------------- a halclusters block that is not a dict
NOT_A_BLOCK = ["x", ["x"], "switches", ["switches"], 5, True, "", [], False, 0]


@pytest.mark.parametrize("hc", NOT_A_BLOCK, ids=["text", "list", "text-switches", "list-switches", "int", "bool",
                                                 "empty-text", "empty-list", "false", "zero"])
def test_h1b_fix3_a_halclusters_block_that_is_not_a_dict_is_refused(tmp_path, hc):
    """The batch writes summary.halclusters as a dict (or not at all). Any other value is a garbled record: HC0Error,
    with or without a declared state -- never a TypeError from a member test and never read as 'no state recorded'
    (which would take the declared state)."""
    for declared in (None, dict(FULL_LIVE)):
        with pytest.raises(HC.HC0Error, match="halclusters"):
            HC.run_switch_state({"halclusters": hc}, declared)
    run = _run_dir(tmp_path, switches=None)
    bs = json.load(open(run / "batch_summary.json"))
    bs["halclusters"] = hc
    json.dump(bs, open(run / "batch_summary.json", "w"))
    out = tmp_path / "o"
    with pytest.raises(HC.HC0Error, match="halclusters"):
        HC.retro(str(run), run_key="L1:k", out_dir=str(out), live=dict(FULL_LIVE), declared=dict(FULL_LIVE),
                 log=lambda *_: None)
    assert not out.exists()


def test_h1b_fix3_an_absent_or_null_halclusters_block_still_takes_the_declared_state():
    for s in ({}, {"halclusters": None}, {"halclusters": {}}, {"halclusters": {"ran": False}}):
        assert HC.run_switch_state(s, dict(FULL_LIVE)) == FULL_LIVE


# --------------------------------------------------------------------------- mappings that are not a dict
#: the standard library's read-only mapping type (its name is mappingproxy), taken from a class __dict__
READ_ONLY_MAPPING = type(type.__dict__)


def test_h1b_fix4_a_declared_or_recorded_state_given_as_a_read_only_mapping_is_accepted():
    """switch_state refuses a state that is not a Mapping; a read-only mapping (a mappingproxy) is one, so
    it is read as the state it holds."""
    ro = READ_ONLY_MAPPING(dict(FULL_LIVE))
    assert HC.switch_state(ro, what="declared") == FULL_LIVE
    assert HC.run_switch_state({}, ro) == FULL_LIVE
    assert HC.run_switch_state({"halclusters": {"switches": ro}}) == FULL_LIVE


def test_h1b_fix4_a_halclusters_block_given_as_a_read_only_mapping_is_refused():
    """run_switch_state reads a halclusters block only when it is absent, null or a dict (what the batch writes); a
    read-only mapping (a mappingproxy) is none of these and is refused like any other garbled block."""
    for declared in (None, dict(FULL_LIVE)):
        with pytest.raises(HC.HC0Error, match="halclusters"):
            HC.run_switch_state({"halclusters": READ_ONLY_MAPPING({"switches": dict(FULL_LIVE)})}, declared)
