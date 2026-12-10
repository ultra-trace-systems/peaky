"""The POOLED episode stage (batch/sampling.py, THE POOLED EPISODE STAGE; `peaky pool`).

The pool fixture (tests/fixtures/episodes/harness.py `build_pool`) is two groups of 40
spectra: group a = the episode batch (a 4-spectrum plume, ep20-ep23, peak ep21), group b =
the same batch without the plume, a day later. The pool's presence cover takes one plume
spectrum (ep20), as the batch's cover does; the pooled stage adds the peak (ep21) and a
neighbour (ep22). The small tables built here pin the scope (a plume no single group holds
in 3 spectra) and the two caps. The pool with the stage off is the code before it, byte for
byte (golden_pool_base/, cut on the parent commit by `harness.py <dir> pool_base`; re-cut with the stage off on
the name-universe merge, which only added the universe columns).

The pooled stage is OFF by default (sampling.EPISODE_POOL_DEFAULT; `peaky pool --episodes` opts in), while
`peaky batch` keeps its stage ON (sampling.EPISODE_DEFAULT): every stage-on pool run here passes
`episodes=True` explicitly, and a pool run without the switch is the stage-off golden.
"""
import filecmp
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "episodes")
sys.path.insert(0, HERE)

import harness as H  # noqa: E402
from peaky.batch import sampling as SS  # noqa: E402

GA, GB = H.POOL_GROUPS
PLUME_KEYS = {"E1", "E1_13C", "S1", "S1_13C", "K1"}
T0 = pd.Timestamp("2031-01-01", tz="UTC")


@pytest.fixture(scope="module")
def pool():
    return H.build_pool()


def _groups(t):
    return {str(s): str(g) for s, g in t.drop_duplicates("sample_item_id")[["sample_item_id", H.POOL_GROUP_COL]]
            .itertuples(index=False)}


def _cover(t):
    return SS.select_cover_samples(t.drop(columns=["key"], errors="ignore"), group_col=H.POOL_GROUP_COL,
                                   tol_ppm=SS.BATCH_TOL_PPM)["sample_item_id"].tolist()


# --------------------------------------------------------------------------- the stage on the fixture
def test_the_pool_cover_alone_gives_the_plume_one_file(pool):
    """Negative control: the pool's cover takes a single plume spectrum, as the batch's does."""
    t, _ = pool
    assert [s for s in _cover(t) if s in ("ep20", "ep21", "ep22", "ep23")] == ["ep20"]


def test_the_plume_group_gets_the_batch_episode(pool):
    t, _ = pool
    scope = SS.POOL_EPISODE_SCOPE
    assert scope == "group"
    u = SS.pool_episode_universe(t, groups=_groups(t))
    eps = u.attrs["episodes"]
    assert len(eps) == 1
    e = eps[0]
    assert (e["group"], e["scope"], e["episode"], e["peak_sample"], e["start"], e["end"]) == \
        (GA, SS.SCOPE_GROUP, 1, "ep21", "ep20", "ep23")
    assert e["wanted"] == ["ep21", "ep22", "ep20"]
    meta = u.attrs["episode_meta"]
    assert meta["by_group"][GB]["n_episodes"] == 0 and meta["by_group"][GA]["n_episodes"] == 1
    assert meta["n_samples"] == 80 and meta["scope"] == scope
    # the group's universe is the batch's own (group a alone = the episode batch)
    ub = SS.episode_universe(t[t[H.POOL_GROUP_COL] == GA])
    assert [x["wanted"] for x in ub.attrs["episodes"]] == [e["wanted"]]
    assert set(u["group"]) == {GA} and len(u) == len(ub)
    sel = SS.select_episode_samples(t, u, assigned=_cover(t), group_of=_groups(t))
    m = sel.attrs["selection"]
    assert list(sel["sample_item_id"]) == ["ep21", "ep22"] and set(sel["role"]) == {SS.ROLE_EPISODE}
    assert m["by_group"] == {GA: {"n_episodes": 1, "n_wanted": 3, "n_free": 1, "k": 2, "n_over_budget": 0},
                             GB: {"n_episodes": 0, "n_wanted": 0, "n_free": 0, "k": 0, "n_over_budget": 0}}
    assert m["k_group_max"] is None and m["stop_reason"] == SS.STOP_EXHAUSTED
    assert sel.attrs["flag_files"] == ["ep20", "ep21", "ep22"]
    assert "per group: " in SS.describe_episodes(m)


def test_the_pool_pass_counts_presence_over_the_pool(pool):
    """'both': the group pass's plume once (its units are held, the pool pass skips them), and
    the pool pass's own episodes: the fixture's pair lines, two spectra in each group, are in
    four spectra of the pool -- why 'group' is the default."""
    t, _ = pool
    u = SS.pool_episode_universe(t, groups=_groups(t), scope="both")
    eps = u.attrs["episodes"]
    assert [e["scope"] for e in eps] == [SS.SCOPE_GROUP] + [SS.SCOPE_POOL] * 6
    assert eps[0]["wanted"] == ["ep21", "ep22", "ep20"]
    plume_bins = set(eps[0]["bins"])
    assert not plume_bins & {b for e in eps[1:] for b in e["bins"]}
    assert all(e["n_spectra"] == 2 and e["group"] is None for e in eps[1:])
    assert u.attrs["episode_meta"]["n_episodes_by_scope"] == {SS.SCOPE_GROUP: 1, SS.SCOPE_POOL: 6}


def test_one_group_pooled_is_the_batch(pool):
    """A pool of one group picks what the batch's stage picks (same files, same record)."""
    t, _ = pool
    a = t[t[H.POOL_GROUP_COL] == GA]
    cover = SS.select_cover_sample_ids(a)
    sb = SS.select_episode_samples(a, SS.episode_universe(a), assigned=cover)
    up = SS.pool_episode_universe(a, groups=_groups(a), scope="group")
    sp = SS.select_episode_samples(a, up, assigned=cover, group_of=_groups(a))
    pd.testing.assert_frame_equal(sb.reset_index(drop=True), sp.reset_index(drop=True))
    mb, mp = sb.attrs["selection"], sp.attrs["selection"]
    for k in ("k", "n_wanted", "n_free", "n_over_budget", "stop_reason", "sample_ids", "n_qualifying_bins"):
        assert mb[k] == mp[k], k


def test_without_groups_the_selection_is_the_batch_one(pool):
    """select_episode_samples without group_of: no pooled keys, the batch's selection."""
    t, _ = pool
    a = t[t[H.POOL_GROUP_COL] == GA]
    sel = SS.select_episode_samples(a, SS.episode_universe(a), assigned=SS.select_cover_sample_ids(a))
    assert "by_group" not in sel.attrs["selection"] and "k_group_max" not in sel.attrs["selection"]
    assert list(SS.episodes_table(sel.attrs["selection"]).columns) == SS.EPISODE_TABLE_COLS


# --------------------------------------------------------------------------- small tables: scope and caps
def _pool_table(groups: dict, lines, *, noise=20, edge=100.0):
    """A pool: `groups` = {group: number of spectra}, the spectra in time order group after
    group (ids g<group index><n>); `noise` unique picks per spectrum at `edge`..2x`edge`;
    `lines` = [(mz, {(group index, spectrum index): height})]."""
    rows, k_ = [], 0
    ids = {}
    for gi, (g, n) in enumerate(groups.items()):
        for i in range(n):
            s = f"g{gi}s{i:03d}"
            ids[(gi, i)] = (s, g, k_)
            for j in range(noise):
                rows.append((s, g, k_, 50.0 + 11.0 * j + 0.013 * k_ + 0.0007 * gi, edge * (1 + j / noise)))
            k_ += 1
    for mz, hs in lines:
        for key, h in hs.items():
            s, g, kk = ids[key]
            rows.append((s, g, kk, mz, float(h)))
    t = pd.DataFrame(rows, columns=["sample_item_id", H.POOL_GROUP_COL, "k", "mz", "height"])
    t["datetime_utc"] = T0 + pd.to_timedelta(t["k"] * 10, unit="min")
    t["peak_id"] = [f"p{j}" for j in range(len(t))]
    return t.drop(columns=["k"])


def test_a_plume_across_two_groups_is_found_over_the_pool():
    """Two spectra at the end of group 0 and two at the start of group 1 (one time stretch):
    no group holds it in 3 spectra, the pool pass does."""
    plume = (777.123, {(0, 18): 4000, (0, 19): 9000, (1, 0): 7000, (1, 1): 3000})
    t = _pool_table({"ga": 20, "gb": 20}, [plume])
    gr = {str(s): str(g) for s, g in t.drop_duplicates("sample_item_id")[["sample_item_id", H.POOL_GROUP_COL]]
          .itertuples(index=False)}
    assert SS.pool_episode_universe(t, groups=gr, scope="group").attrs["episodes"] == []
    for scope in ("pool", "both"):
        u = SS.pool_episode_universe(t, groups=gr, scope=scope)
        eps = u.attrs["episodes"]
        assert len(eps) == 1 and eps[0]["scope"] == SS.SCOPE_POOL and eps[0]["group"] is None
        assert eps[0]["peak_sample"] == "g0s019"
        sel = SS.select_episode_samples(t, u, assigned=[], group_of=gr)
        m = sel.attrs["selection"]
        assert list(sel["sample_item_id"])[0] == "g0s019"
        # a pick counts for its own sample's group
        assert sum(r["k"] for r in m["by_group"].values()) == len(sel)
        assert set(SS.episodes_table(m)["scope"]) == {SS.SCOPE_POOL}


def _three_and_one():
    """Three separate plumes in group 0 and one in group 1, each 4 spectra (peak 2nd)."""
    lines = []
    for n, (gi, at) in enumerate([(0, 3), (0, 12), (0, 21), (1, 8)]):
        shape = {(gi, at): 3000, (gi, at + 1): 9000 + 1000 * n, (gi, at + 2): 6000, (gi, at + 3): 2500}
        lines.append((300.0 + 50 * n, shape))
    t = _pool_table({"ga": 30, "gb": 30}, lines)
    gr = {str(s): str(g) for s, g in t.drop_duplicates("sample_item_id")[["sample_item_id", H.POOL_GROUP_COL]]
          .itertuples(index=False)}
    return t, gr


def test_no_cap_by_default_every_group_as_its_batch():
    t, gr = _three_and_one()
    u = SS.pool_episode_universe(t, groups=gr)
    sel = SS.select_episode_samples(t, u, assigned=[], group_of=gr)
    m = sel.attrs["selection"]
    assert m["by_group"]["ga"]["n_episodes"] == 3 and m["by_group"]["gb"]["n_episodes"] == 1
    assert m["stop_reason"] == SS.STOP_EXHAUSTED and SS.episode_budget_warning(m) is None
    for g in ("ga", "gb"):
        sub = t[t[H.POOL_GROUP_COL] == g]
        sb = SS.select_episode_samples(sub, SS.episode_universe(sub), assigned=[])
        assert m["by_group"][g]["k"] == len(sb)
        assert set(sel["sample_item_id"]) >= set(sb["sample_item_id"])


@pytest.mark.parametrize("k_group, k_total, want", [(1, None, {"ga": 1, "gb": 1}),
                                                    (None, 2, None), (2, 3, {"ga": 2, "gb": 1})])
def test_the_caps_hold_and_are_flagged(k_group, k_total, want):
    t, gr = _three_and_one()
    u = SS.pool_episode_universe(t, groups=gr)
    sel = SS.select_episode_samples(t, u, assigned=[], group_of=gr, k_group_max=k_group, k_max=k_total)
    m = sel.attrs["selection"]
    ks = {g: r["k"] for g, r in m["by_group"].items()}
    if k_group is not None:
        assert all(v <= k_group for v in ks.values()), ks
    if k_total is not None:
        assert len(sel) <= k_total
    if want is not None:
        assert ks == want
    # every episode's peak sample before any neighbour: the brightest episodes first
    assert m["stop_reason"] == SS.STOP_KMAX and m["n_over_budget"] > 0
    assert sum(r["n_over_budget"] for r in m["by_group"].values()) == m["n_over_budget"]
    w = SS.episode_budget_warning(m)
    if k_group is not None:
        assert "k_episode_group_max" in w
    else:
        assert w.startswith("episode stage hit its cap k_episode_max=2")


def test_scope_is_checked(pool):
    t, _ = pool
    with pytest.raises(ValueError):
        SS.pool_episode_universe(t, groups=_groups(t), scope="zone")


# --------------------------------------------------------------------------- the pool, end to end
@pytest.fixture(scope="module")
def pool_run(tmp_path_factory, pool):
    t, comp = pool
    mp = pytest.MonkeyPatch()
    H.patch(t, comp, mp.setattr)
    d = tmp_path_factory.mktemp("pool_ep")
    r = H.run_pool(str(d), t, episodes=True)
    mp.undo()
    return r, t


def test_the_pool_assigns_the_episode_files_and_records_them(pool_run):
    r, _t = pool_run
    out = r["out_dir"]
    sel = pd.read_csv(os.path.join(out, "tables", "selected_samples.csv"))
    ep = sel[sel["role"] == SS.ROLE_EPISODE]
    assert list(ep["sample_item_id"]) == ["ep21", "ep22"] and list(ep["pick"]) == [8, 9]
    assert set(ep[H.POOL_GROUP_COL]) == {GA}
    summ = r["summary"]
    assert summ["sample_ids"][-2:] == ["ep21", "ep22"] and summ["n_files"] == 9
    e = summ["selection"]["episodes"]
    assert e["k"] == 2 and e["sample_ids"] == ["ep21", "ep22"] and e["k_group_max"] is None
    assert e["by_group"][GA]["k"] == 2 and e["by_group"][GB]["k"] == 0
    assert e["universe"]["scope"] == "group"
    assert summ["n_files_by_stage"] == {"cover": 7, "episode": 2, "residual": 0}
    tab = pd.read_csv(os.path.join(out, "tables", "episodes.csv"), keep_default_na=False)
    assert len(tab) == 1 and (tab.iloc[0]["group"], tab.iloc[0]["scope"]) == (GA, SS.SCOPE_GROUP)
    assert tab.iloc[0]["picked"] == "ep21;ep22"


def test_the_plume_line_is_searched_and_read_in_the_episode_files(pool_run):
    r, t = pool_run
    out = r["out_dir"]
    m = pd.read_csv(os.path.join(out, "merged_ledger.csv"))
    plume = m[m["neutral_formula"] == "C8H10N4O2"]
    assert len(plume) == 1
    assert set(str(plume.iloc[0]["srcs"]).split(",")) == {"ep20", "ep21", "ep22"}
    assert int(plume.iloc[0]["n_files"]) == 3                    # the cover-only pool read it in one
    key = dict(zip(t["peak_id"], t["key"]))
    for sid in ("ep20", "ep21", "ep22"):
        led = pd.read_csv(os.path.join(out, "per_file", f"{sid}_ledger.csv"))
        assert {key.get(p) for p in led.loc[led["episode"].astype(bool), "peak_id"]} == PLUME_KEYS, sid
    led = pd.read_csv(os.path.join(out, "per_file", "ep00_ledger.csv"))
    assert not led["episode"].astype(bool).any()


def test_the_caps_reach_the_pool(tmp_path, monkeypatch, pool):
    t, comp = pool
    H.patch(t, comp, monkeypatch.setattr)
    r = H.run_pool(str(tmp_path), t, episodes=True, k_episode_group_max=1)
    e = r["summary"]["selection"]["episodes"]
    assert e["k"] == 1 and e["sample_ids"] == ["ep21"] and e["by_group"][GA]["n_over_budget"] == 1
    assert e["stop_reason"] == SS.STOP_KMAX


def test_total_cap_scope_and_evidence_reach_the_pool_and_episode_rows_precede_residual_rows(tmp_path, monkeypatch,
                                                                                            pool):
    """One pool run with every pooled knob off its default: a 4-file cover (`k_max`) leaves pair lines
    for the stages after it; scope 'both' adds a pool-pass episode (ep32, a pair line) beside the
    plume's (ep21); the total cap (`k_episode_max=2`) stops the stage at 2 of its 3 picks; the
    residual stage then takes ep36. The episode rows come before the residual row in
    tables/selected_samples.csv, numbered on, and the evidence mode reaches the merge."""
    t, comp = pool
    H.patch(t, comp, monkeypatch.setattr)
    r = H.run_pool(str(tmp_path), t, episodes=True, k_max=4, k_episode_max=2, episode_scope="both",
                   episode_evidence="strict")
    summ = r["summary"]
    e = summ["selection"]["episodes"]
    assert e["universe"]["scope"] == "both"                          # the scope reached AB.run
    assert e["k_max"] == 2 and e["k"] == 2 and e["stop_reason"] == SS.STOP_KMAX   # the total cap did
    assert e["sample_ids"] == ["ep21", "ep32"]
    assert summ["episode_evidence_mode"] == "strict"                 # the evidence mode did
    assert summ["n_files_by_stage"] == {"cover": 4, "episode": 2, "residual": 1}
    sel = pd.read_csv(os.path.join(r["out_dir"], "tables", "selected_samples.csv"))
    assert list(sel["role"]) == ["cover"] * 4 + [SS.ROLE_EPISODE] * 2 + [SS.ROLE_RESIDUAL]
    assert list(sel["pick"]) == list(range(1, 8))
    assert list(sel["sample_item_id"].iloc[4:]) == ["ep21", "ep32", "ep36"]
    tab = pd.read_csv(os.path.join(r["out_dir"], "tables", "episodes.csv"), keep_default_na=False)
    assert set(tab["scope"]) == {SS.SCOPE_GROUP, SS.SCOPE_POOL}


def _episode_targets(summ):
    return [p["sample_id"] for p in ((summ["selection"].get("targeted") or {}).get("picks") or [])
            if p.get("stage") == "episodes"]


def test_the_episode_picks_are_targeted_as_the_batch_unless_full_search(tmp_path, monkeypatch, pool_run, pool):
    r, _t = pool_run
    assert _episode_targets(r["summary"]) == ["ep21", "ep22"]       # the batch's way: targeted runs
    t, comp = pool
    H.patch(t, comp, monkeypatch.setattr)
    rf = H.run_pool(str(tmp_path), t, episodes=True, episode_full_search=True)
    assert _episode_targets(rf["summary"]) == []                    # full runs, as cover files
    assert rf["summary"]["selection"]["episodes"]["sample_ids"] == ["ep21", "ep22"]
    m = pd.read_csv(os.path.join(rf["out_dir"], "merged_ledger.csv"))
    assert int(m.loc[m["neutral_formula"] == "C8H10N4O2", "n_files"].iloc[0]) == 3


def test_a_pool_without_the_switch_runs_without_the_stage(tmp_path, monkeypatch, pool):
    """The pooled stage is off by default: a pool run given no `episodes` is the `episodes=False` pool --
    the stage-off golden byte for byte, every per-file ledger and batch_summary's selection identical,
    no episode record, table or row flag."""
    import inspect
    from peaky import pipeline as PL
    assert inspect.signature(PL.run_pooled_batches).parameters["episodes"].default is SS.EPISODE_POOL_DEFAULT
    assert SS.EPISODE_POOL_DEFAULT is False
    t, comp = pool
    H.patch(t, comp, monkeypatch.setattr)
    r = H.run_pool(str(tmp_path / "default"), t)
    off = H.run_pool(str(tmp_path / "off"), t, episodes=False)
    for f, g in H.POOL_GOLDEN_FILES.items():
        assert filecmp.cmp(os.path.join(r["out_dir"], f), os.path.join(H.POOL_GOLDEN_DIR, g), shallow=False), f
    pf, pf_off = (sorted(os.listdir(os.path.join(x["out_dir"], "per_file"))) for x in (r, off))
    assert pf == pf_off and pf
    for f in pf:
        assert filecmp.cmp(os.path.join(r["out_dir"], "per_file", f),
                           os.path.join(off["out_dir"], "per_file", f), shallow=False), f
    assert _no_clock(r["summary"]["selection"]) == _no_clock(off["summary"]["selection"])
    assert r["summary"]["sample_ids"] == off["summary"]["sample_ids"]
    assert "episodes" not in r["summary"]["selection"]
    assert not os.path.exists(os.path.join(r["out_dir"], "tables", "episodes.csv"))


def _no_clock(d):
    """`d` without its wall-clock fields (information only: `*_wall_s`, `elapsed*`)."""
    if isinstance(d, dict):
        return {k: _no_clock(v) for k, v in d.items() if "wall" not in str(k) and not str(k).startswith("elapsed")}
    if isinstance(d, list):
        return [_no_clock(v) for v in d]
    return d


def test_the_pool_switch_on_reproduces_the_stage(tmp_path, monkeypatch, pool_run, pool):
    """`episodes=True` (`peaky pool --episodes`) is the stage-on pool: the same picks, record and merged
    ledger as the module's stage-on run."""
    r0, _t = pool_run
    t, comp = pool
    H.patch(t, comp, monkeypatch.setattr)
    r = H.run_pool(str(tmp_path), t, episodes=True)
    assert r["summary"]["selection"]["episodes"]["sample_ids"] == ["ep21", "ep22"]
    assert _no_clock(r["summary"]["selection"]) == _no_clock(r0["summary"]["selection"])
    for f in ("merged_ledger.csv", "tables/selected_samples.csv", "tables/episodes.csv"):
        assert filecmp.cmp(os.path.join(r["out_dir"], f), os.path.join(r0["out_dir"], f), shallow=False), f


def test_the_pool_without_the_stage_is_the_pool_before_it(tmp_path, monkeypatch, pool):
    """`episodes=False`: the selection, its provenance and the merged ledger the code before the
    stage gave, byte for byte; no episode record, table or row flag."""
    t, comp = pool
    H.patch(t, comp, monkeypatch.setattr)
    r = H.run_pool(str(tmp_path), t, episodes=False)
    for f, g in H.POOL_GOLDEN_FILES.items():
        assert filecmp.cmp(os.path.join(r["out_dir"], f), os.path.join(H.POOL_GOLDEN_DIR, g), shallow=False), f
    assert "episodes" not in r["summary"]["selection"]
    assert not os.path.exists(os.path.join(r["out_dir"], "tables", "episodes.csv"))
    led = pd.read_csv(os.path.join(r["out_dir"], "per_file", "ep20_ledger.csv"))
    assert "episode" not in led.columns


# --------------------------------------------------------------------------- the CLI
def test_pool_cli_flags_and_forwarding(monkeypatch):
    from peaky import cli
    from peaky import pipeline as PL
    p = cli.build_parser()
    a = p.parse_args(["pool", "--batches", "B"])
    assert (a.episodes, a.k_episode_max, a.k_episode_group_max, a.episode_scope) == \
        (SS.EPISODE_POOL_DEFAULT, None, None, SS.POOL_EPISODE_SCOPE)
    assert a.episodes is False
    a = p.parse_args(["pool", "--batches", "B", "--no-episodes", "--k-episode-max", "40",
                      "--k-episode-group-max", "8", "--episode-scope", "group", "--episode-full-search",
                      "--no-progress"])
    got = {}

    class _Stop(Exception):
        pass

    def fake(**kw):
        got.update(kw)
        raise _Stop

    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(PL, "run_pooled_batches", fake)
    with pytest.raises(_Stop):
        cli.cmd_pool(a)
    assert (got["episodes"], got["k_episode_max"], got["k_episode_group_max"], got["episode_scope"],
            got["episode_full_search"]) == (False, 40, 8, "group", True)
    assert p.parse_args(["pool", "--batches", "B"]).episode_full_search is False


def test_pool_sample_groups():
    from peaky import pipeline as PL
    t = pd.DataFrame({"sample_item_id": ["b", "a", "a", "c"], "g": ["y", "x", "x", np.nan]})
    assert PL.pool_sample_groups(t, "g") == {"a": "x", "b": "y", "c": SS.UNGROUPED}


def test_a_pool_wide_episode_pass_on_a_big_pool_is_called_out():
    """'pool' / 'both' run one episode universe over every pool row (about 5x 'group' at that step):
    the run log warns above POOL_SCOPE_ROWS_WARN rows; 'group', the stage off or a small pool: silent."""
    from peaky import pipeline as PL
    big = PL.POOL_SCOPE_ROWS_WARN + 1
    for scope in ("pool", "both"):
        note = PL.pool_episode_scope_note(big, scope)
        assert note and scope in note and f"{big:,}" in note
    assert PL.pool_episode_scope_note(big, "group") is None
    assert PL.pool_episode_scope_note(big, "both", episodes=False) is None
    assert PL.pool_episode_scope_note(PL.POOL_SCOPE_ROWS_WARN, "both") is None


def test_pool_episodes_switch_opts_in_and_out(monkeypatch):
    """`peaky pool` leaves the stage off unless `--episodes`; `--no-episodes` stays valid; the switch the
    parser resolves is the one run_pooled_batches is given."""
    from peaky import cli
    from peaky import pipeline as PL
    p = cli.build_parser()
    got = {}

    class _Stop(Exception):
        pass

    def fake(**kw):
        got.update(kw)
        raise _Stop

    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(PL, "run_pooled_batches", fake)
    for argv, want in ((["pool", "--batches", "B"], False), (["pool", "--batches", "B", "--episodes"], True),
                       (["pool", "--batches", "B", "--no-episodes"], False)):
        a = p.parse_args(argv + ["--no-progress"])
        assert a.episodes is want, argv
        got.clear()
        with pytest.raises(_Stop):
            cli.cmd_pool(a)
        assert got["episodes"] is want, argv


def test_the_batch_keeps_its_episode_stage_on_by_default():
    """`peaky batch` is not the pool: its stage stays ON (sampling.EPISODE_DEFAULT) in the parser,
    pipeline.run_batch and assign_batch.run."""
    import inspect
    from peaky import cli
    from peaky import pipeline as PL
    from peaky.batch import assign_batch as AB
    assert SS.EPISODE_DEFAULT is True
    assert inspect.signature(PL.run_batch).parameters["episodes"].default is True
    assert inspect.signature(AB.run).parameters["episodes"].default is True
    p = cli.build_parser()
    assert p.parse_args(["batch", "--batch", "B"]).episodes is True
    assert p.parse_args(["batch", "--batch", "B", "--no-episodes"]).episodes is False


def _episodes_help(sub, capsys):
    from peaky import cli
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([sub, "--help"])
    text = " ".join(capsys.readouterr().out.split())
    i = text.index("--episodes, --no-episodes")
    return text[i:text.index("--k-episode-max", i)]


def test_the_episodes_help_states_each_subcommands_default(capsys):
    pool, batch = _episodes_help("pool", capsys), _episodes_help("batch", capsys)
    assert "OFF by default" in pool and "ON by default" not in pool and "--episodes opts in" in pool
    assert "ON by default" in batch and "OFF by default" not in batch
