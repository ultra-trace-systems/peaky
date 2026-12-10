"""THE EVIDENCE TOP-UP stage end to end (`peaky pool`; batch/topup.py, assign_batch.run).

The pool (tests/fixtures/topup/topup_harness.py): line X = C10H19O6PS2 [M+H]+ is held by the cover in 2
files (a03, b05) and stamped in 6 more; its isotope test needs 3 files, so its silicon competitors
survive and it sits at 5a. The stage adds X's brightest unread file (a01, S/N 500; not the pool's
highest-TIC file b11, where X is dimmest) and re-runs the residual pick a06 for Z = C12H22O4 [M+H]+
(its brightest file, targeted at Y before). X reaches 3 testable files and leaves 5a. With the
stage off the pool is the code before the stage (golden_off/, cut on 828748ff, the commit before the stage;
re-cut with the stage off on the name universe, which added only its columns and summary keys).
"""
import filecmp
import hashlib
import json
import os
import sys

import pandas as pd
import pytest

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "topup")
sys.path.insert(0, HERE)

import topup_harness as H  # noqa: E402
from peaky.batch import topup as TU  # noqa: E402

XK = f"{H.X[0]}|{H.X[1]}"
ZK = f"{H.Z[0]}|{H.Z[1]}"
YK = f"{H.Y[0]}|{H.Y[1]}"


def _run(tmp, mp, **kw):
    t = H.build_pool()
    H.patch(t, mp.setattr)
    logs: list = []
    r = H.run_pool(str(tmp), t, log=lambda m, **k: logs.append(str(m)), **kw)
    r["logs"] = logs
    return r


@pytest.fixture(scope="module")
def on(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        return _run(tmp_path_factory.mktemp("topup_on"), mp, topup_memory_reader=None)   # the pool default: on
    finally:
        mp.undo()


def _merged(r):
    m = pd.read_csv(os.path.join(r["out_dir"], "merged_ledger.csv"))
    return m[m["neutral_formula"].notna()].set_index("neutral_formula")


def _levels(r):
    return pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_levels.csv")).set_index("neutral_formula")


# --------------------------------------------------------------------------- (a) the files it adds
def test_the_stage_adds_the_lines_brightest_unread_file_and_reruns_the_next_in_order(on):
    rec = on["summary"]["selection"]["evidence_topup"]
    assert rec["sample_ids"] == ["a01"]                    # X's brightest unread file (S/N 500), not b11 (top TIC)
    assert rec["rerun_sample_ids"] == ["a06"]              # Z's brightest file: the residual pick, re-run
    assert rec["lines_by_file"] == {"a01": [XK], "a06": [ZK]}
    assert on["summary"]["n_files_by_stage"] == {"cover": 2, "residual": 1, "topup": 1}
    assert on["summary"]["sample_ids"] == ["a03", "b05", "a06", "a01"]


def test_without_the_stage_the_cover_reads_x_in_two_files_and_x_is_5a():
    m = pd.read_csv(os.path.join(H.GOLDEN_DIR, "merged.golden.csv")).set_index("neutral_formula")
    assert int(m.loc[H.X[0], "n_files"]) == 2
    lv = pd.read_csv(os.path.join(H.GOLDEN_DIR, "evidence_levels.csv")).set_index("neutral_formula")
    assert lv.loc[H.X[0], "evidence_level"] == "5a"
    assert H.X_ALT[0] in str(lv.loc[H.X[0], "competitors_left"])


# --------------------------------------------------------------------------- (b) the test gets its files
def test_x_reaches_the_tests_count_and_leaves_5a(on):
    m = _merged(on)
    assert int(m.loc[H.X[0], "n_files"]) == 3 and set(str(m.loc[H.X[0], "srcs"]).split(",")) == {"a01", "a03", "b05"}
    assert int(m.loc[H.Z[0], "n_files"]) == 3 and set(str(m.loc[H.Z[0], "srcs"]).split(",")) == {"a03", "a06", "b05"}
    lv = _levels(on)
    assert int(lv.loc[H.X[0], "n_files_obs"]) == 3
    assert lv.loc[H.X[0], "evidence_level"] != "5a"
    assert pd.isna(lv.loc[H.X[0], "competitors_left"])     # the silicon readings are excluded now
    assert not str(lv.loc[H.X[0], "evidence_level"]).startswith("5")


def test_the_rerun_keeps_its_old_target_and_reads_the_new_one(on):
    led = pd.read_csv(os.path.join(on["out_dir"], "per_file", "a06_ledger.csv"))
    sc = led["merge_scope"].astype(str).str.lower() == "true"
    m0 = led[sc & (led["role"] == "M0")]
    assert set(m0["neutral_formula"]) == {H.Y[0], H.Z[0]}  # Y (its residual target) and Z (the top-up's)
    st = next(p for p in on["summary"]["per_file"] if p["sample_id"] == "a06")
    assert len(st["topup_rerun"]) == 1 and st["topup_rerun"][0]["round"] == 1
    assert st["topup_rerun"][0]["n_taken"] >= 1 and st["topup_rerun"][0]["n_old_scope_read_otherwise"] == 0


# --------------------------------------------------------------------------- (c) the records
def test_the_records(on):
    out = on["out_dir"]
    sel = pd.read_csv(os.path.join(out, "tables", "selected_samples.csv"))
    assert list(sel["role"]) == ["cover", "cover", "residual", TU.TOPUP_ROLE]
    assert list(sel["pick"]) == [1, 2, 3, 4]
    tu = sel.set_index("sample_item_id")
    assert tu.loc["a01", "topup_lines"] == XK and tu.loc["a06", "topup_lines"] == ZK
    assert tu.loc["a01", H.GROUP_COL] == H.GROUPS[0]
    # a top-up row carries the sample columns the other stages' rows carry, its own line count
    pool = H.build_pool()
    a01 = pool[pool["sample_item_id"] == "a01"]
    assert int(tu.loc["a01", "n_peaks"]) == len(a01)
    assert float(tu.loc["a01", "tic"]) == pytest.approx(round(float(a01["height"].sum()), 3))
    assert pd.Timestamp(tu.loc["a01", "datetime_utc"]) == a01["datetime_utc"].iloc[0]
    assert int(tu.loc["a01", "n_topup_lines"]) == 1 and pd.isna(tu.loc["a01", "bins_new"])
    stages = {p["sample_id"]: p.get("stage") for p in on["summary"]["per_file"]}
    assert stages["a01"] == TU.TOPUP_STAGE and stages["a06"] == "residual"
    rec = on["summary"]["selection"]["evidence_topup"]
    assert (rec["enabled"], rec["mode"], rec["nmin"], rec["stop_reason"]) == (True, "level context", 3, "done")
    assert (rec["n_short"], rec["n_short_with_candidate"], rec["n_reached"], rec["n_exhausted"]) == (3, 2, 2, 1)
    assert (rec["n_files_new"], rec["n_files_rerun"], rec["n_line_reads"]) == (1, 1, 2)
    assert len(rec["rounds"]) == 1 and rec["guard"] is None
    assert (rec["rounds"][0]["n_followups"], rec["rounds"][0]["n_failed_reads"], rec["n_failed_reads"]) == (0, 0, 0)
    assert (rec["rounds"][0]["followup_stop"], rec["rounds"][0]["short_trace"]) == (None, [0])
    assert (rec["n_no_progress"], rec["n_cap"]) == (0, 0)
    assert rec["n_short_ever"] == 3 and len(rec["wall"]["round_s"]) == 1
    assert rec["level_after"][TU.STOP_REACHED] and rec["level_after"][TU.STOP_EXHAUSTED] == {"4b": 1}
    tab = pd.read_csv(os.path.join(out, "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert list(tab.reset_index().columns) == TU.TABLE_COLS
    assert tab.loc[H.X[0], "added"] == "a01:500.0:new:1" and tab.loc[H.X[0], "stop"] == TU.STOP_REACHED
    assert (tab.loc[H.X[0], "n_testable_before"], tab.loc[H.X[0], "n_testable_after"]) == (2, 3)
    assert tab.loc[H.Z[0], "added"] == "a06:400.0:rerun:1"
    assert tab.loc[H.Y[0], "stop"] == TU.STOP_EXHAUSTED            # Y is in one file only
    assert tab.loc[H.X[0], "level_after"] == _levels(on).loc[H.X[0], "evidence_level"]
    picks = {p["sample_id"]: p["stage"] for p in on["summary"]["selection"]["targeted"]["picks"]}
    assert picks["a01"] == TU.TOPUP_STAGE
    logs = on["logs"]
    assert any(ln.startswith("[assign_batch] evidence top-up round 1: 2 of 3 short lines have a pool file")
               for ln in logs)
    assert any(ln.startswith("[assign_batch] evidence top-up: 2 line(s) reached 3 testable files") for ln in logs)
    assert any(ln.startswith("[pool] evidence top-up: 3 short line(s)") for ln in logs)
    with open(os.path.join(out, "run_manifest.json")) as fh:
        man = json.load(fh)
    assert "evidence_topup" in json.dumps(man)


# --------------------------------------------------------------------------- (d) off = the code before it
def test_the_pool_without_the_stage_is_the_pool_before_it(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, evidence_topup=False)
    for f, g in H.GOLDEN_FILES.items():
        diff = H.golden_differences(os.path.join(r["out_dir"], f), os.path.join(H.GOLDEN_DIR, g))
        assert not diff, (f, diff)
    with open(os.path.join(H.GOLDEN_DIR, H.SUMMARY_GOLDEN)) as fh:
        gold = json.load(fh)
    got = json.loads(json.dumps(H.summary_view(r["summary"], r["out_dir"]), sort_keys=True, default=str))
    assert got == gold
    assert not os.path.exists(os.path.join(r["out_dir"], "tables", "evidence_topup.csv"))
    assert not any("evidence top-up" in ln for ln in r["logs"])


def test_the_stage_off_golden_holds_no_copy_of_the_roles_data():
    """The run records the universe roles it read (list_roles.universe_roles: the committed sources.toml); the golden
    names them, compared with schema.load() when the view is made, instead of embedding the data file."""
    from peaky.lists.universe import schema as SCH
    raw = open(os.path.join(H.GOLDEN_DIR, H.SUMMARY_GOLDEN)).read()
    assert "[source." not in raw and SCH.load().sha256 not in raw
    rec = SCH.load().as_record()
    assert H.summary_view({"list_roles": {"universe_roles": rec}})["list_roles"]["universe_roles"] == {
        **rec, "roles_toml": H.COMMITTED_ROLES, "roles_sha256": H.COMMITTED_ROLES}
    other = SCH.load({"source": {"keller2008": {"citation": "edited"}}}).as_record()
    assert H.summary_view({"list_roles": {"universe_roles": other}})["list_roles"]["universe_roles"] == other


def test_an_edit_of_the_roles_data_does_not_break_the_stage_off_golden(tmp_path, monkeypatch):
    """A citation edit in sources.toml changes what the run records but not the stage-off pool: the golden holds."""
    from peaky.lists.universe import schema as SCH
    edited = tmp_path / "sources.toml"
    edited.write_text(open(SCH.default_path()).read().replace('"Anal. Chim. Acta 2008',
                                                              '"(edited) Anal. Chim. Acta 2008', 1))
    monkeypatch.setattr(SCH, "default_path", lambda: str(edited))
    assert SCH.load().sources["keller2008"]["citation"].startswith("(edited)")
    r = _run(tmp_path / "run", monkeypatch, evidence_topup=False)
    with open(os.path.join(H.GOLDEN_DIR, H.SUMMARY_GOLDEN)) as fh:
        gold = json.load(fh)
    assert json.loads(json.dumps(H.summary_view(r["summary"], r["out_dir"]), sort_keys=True, default=str)) == gold


def test_the_documented_cutter_reproduces_the_committed_stage_off_golden(tmp_path, monkeypatch):
    """`python topup_harness.py <dir>` (cut_golden) cuts the stage-OFF pool: re-run on this tree it writes the
    committed golden_off/ (byte for byte; under pandas >= 3.1 the level table's committed_z_med within 1e-9, see
    topup_harness.golden_differences) (the pool default turns the stage on)."""
    g = tmp_path / "golden"
    H.cut_golden(str(tmp_path / "out"), golden_dir=str(g), setattr_=monkeypatch.setattr, log=lambda *a: None)
    for name in H.GOLDEN_FILES.values():
        diff = H.golden_differences(str(g / name), os.path.join(H.GOLDEN_DIR, name))
        assert not diff, (name, diff)
    assert filecmp.cmp(g / H.SUMMARY_GOLDEN, os.path.join(H.GOLDEN_DIR, H.SUMMARY_GOLDEN), shallow=False)


def test_the_golden_comparison_lets_only_the_z_median_digits_move(tmp_path):
    """golden_differences: the committed golden matches itself; with the tolerance on (pandas >= 3.1, or forced here)
    the level table's committed_z_med may move by <= 1e-9 (the level stage's default-parser re-read); a level, a text,
    a one-ulp move of another float column, an empty or NaN z, a z move just over the bound, a quoting or line-ending
    change, or the same move against another golden still fail; under pandas < 3.1 the comparison is byte for byte."""
    import csv as _csv
    import math as _math
    from pathlib import Path
    gold = os.path.join(H.GOLDEN_DIR, "evidence_levels.csv")
    with open(gold, newline="") as fh:
        rows = list(_csv.reader(fh))
    hdr = rows[0]

    def variant(name, edits, quoting=_csv.QUOTE_MINIMAL, crlf=False):
        out = tmp_path / name
        out.mkdir()
        rr = [list(r) for r in rows]
        for col, fn in edits:
            rr[2][hdr.index(col)] = fn(rr[2][hdr.index(col)])
        with open(out / "evidence_levels.csv", "w", newline="") as fh:
            _csv.writer(fh, quoting=quoting, lineterminator="\r\n" if crlf else "\n").writerows(rr)
        return str(out / "evidence_levels.csv")

    def z_plus(d):
        return ("committed_z_med", lambda v: repr(float(v) + d))

    diff = H.golden_differences
    assert diff(gold, gold) == [] and diff(gold, gold, tolerate=True) == []
    assert diff(variant("z_moved", [z_plus(3.1e-10)]), gold, tolerate=True) == []
    assert diff(variant("z_over", [z_plus(2e-9)]), gold, tolerate=True)
    assert diff(variant("z_real", [z_plus(1e-3)]), gold, tolerate=True)
    assert diff(variant("z_empty", [("committed_z_med", lambda v: "")]), gold, tolerate=True)
    assert diff(variant("z_nan", [("committed_z_med", lambda v: "nan")]), gold, tolerate=True)
    assert diff(variant("level", [("evidence_level", lambda v: "4b")]), gold, tolerate=True)
    assert diff(variant("text", [("anchor_why", lambda v: v + " ")]), gold, tolerate=True)
    assert diff(variant("mz_1ulp", [("mz", lambda v: repr(_math.nextafter(float(v), _math.inf)))]), gold, tolerate=True)
    assert diff(variant("crlf", [z_plus(3.1e-10)], crlf=True), gold, tolerate=True)
    assert diff(variant("quoted", [z_plus(3.1e-10)], quoting=_csv.QUOTE_ALL), gold, tolerate=True)
    assert diff(variant("z_strict", [z_plus(3.1e-10)]), gold, tolerate=False)
    # the tolerance belongs to the committed level table only: the same move against a copy of it elsewhere fails
    strict = tmp_path / "strict"
    strict.mkdir()
    (strict / "evidence_levels.csv").write_bytes(Path(gold).read_bytes())
    assert diff(variant("z_moved2", [z_plus(3.1e-10)]), str(strict / "evidence_levels.csv"), tolerate=True)
    # the default follows the installed parser: byte for byte before pandas 3.1
    import re as _re
    m = _re.match(r"(\d+)\.(\d+)", pd.__version__)
    if m and (int(m.group(1)), int(m.group(2))) < (3, 1):
        assert diff(variant("z_moved3", [z_plus(3.1e-10)]), gold)


#: sha256 of the stage-off summary golden as the cutter wrote it before the HC0 build: the test below proves the re-cut
#: golden differs from it by the keys the build added and nothing else
PRE_HC0_SUMMARY_SHA256 = "8739e1f41cb4c10ece2284186c877ec5c853f012c7051308bcb516f48c8a54f8"
HC0_SUMMARY_KEYS = ("halclusters",)
HC0_LEVEL_OPTIONS = ("hc0_routes", "hc0_vk", "hc0_step1", "hc0_rownull")
#: level options added after the HC0 build (own_line_open, series_name_hold, br_own_line_open, label_alone_4b,
#: cluster_partner and its three settings), dropped from the comparison too
LATER_LEVEL_OPTIONS = ("own_line_open", "series_name_hold", "br_own_line_open", "label_alone_4b", "cluster_partner",
                       "cluster_partner_min_r", "cluster_partner_min_points", "cluster_partner_r")
#: the retired level option the pre-HC0 golden recorded (levels.naming.RETIRED_OPTIONS: no rule read it; a run no
#: longer records it), put back for the comparison
RETIRED_LEVEL_OPTIONS = {"cluster_split": "open"}
#: levels.axis version the summary records (axis_bound.version) before a later axis change; the comparison reads it
PRE_HC0_AXIS_VERSION = "0.1.5"
#: keys the golden gained after the HC0 build, dropped as the HC0 keys are: the trace-label order that ran
#: (traces), the duplicate-identity mark and the tier refresh (merge_gates) and the trace-label order asked for
#: (top level, None)
LATER_KEYS = {"traces": ("trace_label_order",), "merge_gates": ("dup_identity", "tier_refresh"),
              None: ("trace_label_order",)}


def test_t22_the_golden_differs_from_the_one_before_hc0_by_the_added_keys_only():
    """The fixture is Orbitrap-class: the HC0 read ran and batch_summary gained `halclusters` (the live switch
    state at its defaults); level_options may gain the four HC0 level options and the later ones
    (LATER_LEVEL_OPTIONS) and lose the retired one (RETIRED_LEVEL_OPTIONS). Undoing exactly those (and reading the
    levels.axis version the pre-HC0 golden recorded), the golden is the pre-HC0 golden byte for byte (the cutter's
    own json.dump)."""
    from peaky.assignment.levels import naming as NM
    assert set(RETIRED_LEVEL_OPTIONS) <= set(NM.RETIRED_OPTIONS)
    with open(os.path.join(H.GOLDEN_DIR, H.SUMMARY_GOLDEN)) as fh:
        gold = json.load(fh)
    hc = gold["halclusters"]
    assert hc["ran"] is True and hc["switches"] == {"gate_area": "1", "vk": "0", "tier": "0", "assoc": "0"}
    assert hc["interface"]["written"] is True and hc["interface"]["g6"] == "not run"
    prev = {k: v for k, v in gold.items() if k not in HC0_SUMMARY_KEYS}
    drop = HC0_LEVEL_OPTIONS + LATER_LEVEL_OPTIONS
    assert not set(RETIRED_LEVEL_OPTIONS) & set(prev["level_options"])
    prev["level_options"] = {**{k: v for k, v in prev["level_options"].items() if k not in drop},
                             **RETIRED_LEVEL_OPTIONS}
    prev["axis_bound"] = dict(prev["axis_bound"], version=PRE_HC0_AXIS_VERSION)
    for blk, keys in LATER_KEYS.items():
        if blk is None:
            prev = {k: v for k, v in prev.items() if k not in keys}
        else:
            prev[blk] = {k: v for k, v in prev[blk].items() if k not in keys}
    txt = json.dumps(prev, indent=1, sort_keys=True, default=str)
    assert hashlib.sha256(txt.encode()).hexdigest() == PRE_HC0_SUMMARY_SHA256


def test_the_cutters_entry_point_drops_the_shells_universe_switches_from_the_in_process_settings(tmp_path):
    """`python topup_harness.py <dir>` levels as the test session does whatever the shell holds: peaky (imported
    with the harness) read $PEAKY_UNIVERSE / $PEAKY_UNIVERSE_ROLES / $PEAKY_LEVEL_OPTIONS at import, so the entry
    point's scrub also resets levels.universe's in-process settings."""
    import subprocess
    roles = tmp_path / "roles.toml"
    roles.write_text('[rule]\nshow_source_names = true\n')
    env = dict(os.environ, PEAKY_UNIVERSE="none", PEAKY_LEVEL_OPTIONS="tof_3c_base=4b", PEAKY_UNIVERSE_ROLES=str(roles),
               PYTHONDONTWRITEBYTECODE="1")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import topup_harness as H; "
            "from peaky.assignment.levels import universe as UV; "
            "before = [k for k in ('spec', 'roles', 'options') if UV.CONFIG[k] is not None]; "
            "H.as_the_test_session(); "
            "print(before, [k for k in ('spec', 'roles', 'options', 'recorded') if UV.CONFIG[k] is not None])")
    p = subprocess.run([sys.executable, "-c", code, HERE], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.split("\n")[-2] == "['spec', 'roles', 'options'] []"


def test_the_cutters_script_entry_point_scrubs_before_it_cuts():
    """The script's own `__main__` block calls as_the_test_session() before cut_golden(argv[1]). The block is
    run as written, with both helpers recorded (a real cut would write the committed golden dir)."""
    import ast
    tree = ast.parse(open(H.__file__, encoding="utf-8").read())
    main = [n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    assert len(main) == 1
    calls = []
    ns = {"__name__": "__main__", "sys": type("S", (), {"argv": ["topup_harness.py", "<out>"]}),
          "as_the_test_session": lambda: calls.append("scrub"),
          "cut_golden": lambda out, **kw: calls.append(("cut", out, kw))}
    exec(compile(ast.Module(body=main, type_ignores=[]), H.__file__, "exec"), ns)
    assert calls == ["scrub", ("cut", "<out>", {})]


# --------------------------------------------------------------------------- (e) TOF: skipped, said once
def test_a_tof_pool_skips_the_stage_and_differs_only_by_its_record(tmp_path, monkeypatch):
    mp = monkeypatch
    r_on = _run(tmp_path / "on", mp, resolving_power=8_000, topup_memory_reader=None)
    r_off = _run(tmp_path / "off", mp, resolving_power=8_000, evidence_topup=False)
    rec = r_on["summary"]["selection"]["evidence_topup"]
    assert rec["skipped"] == "tof" and rec["stop_reason"] == "skipped: tof"
    for f in ("tables/selected_samples.csv", "selection_provenance.csv", "merged_ledger.csv",
              "tables/evidence_levels.csv"):
        assert filecmp.cmp(os.path.join(r_on["out_dir"], f), os.path.join(r_off["out_dir"], f), shallow=False), f
    a = H.summary_view(r_on["summary"], r_on["out_dir"])
    b = H.summary_view(r_off["summary"], r_off["out_dir"])
    a["selection"].pop("evidence_topup")
    assert json.loads(json.dumps(a, default=str)) == json.loads(json.dumps(b, default=str))
    assert [ln for ln in r_on["logs"] if "evidence top-up" in ln] == \
        ["[assign_batch] evidence top-up: skipped (tof)", "[pool] evidence top-up: skipped (tof)"]


# --------------------------------------------------------------------------- (f) the batch path
def test_the_batch_path_runs_the_same_stage_and_is_off_by_default(tmp_path, monkeypatch):
    import inspect

    from peaky import pipeline as PL
    from peaky.batch import assign_batch as AB
    assert inspect.signature(PL.run_batch).parameters["evidence_topup"].default is TU.BATCH_DEFAULT is False
    assert inspect.signature(PL.run_pooled_batches).parameters["evidence_topup"].default is TU.POOL_DEFAULT is True
    assert inspect.signature(AB.run).parameters["evidence_topup"].default is False
    t = H.build_pool()
    H.patch(t, monkeypatch.setattr)
    tt = t.drop(columns=["key", H.GROUP_COL])
    AB.run(peaks=tt, ts_peaks=tt, reagent="Ur", batch="topup test batch", out_dir=str(tmp_path), n_jobs=1,
           resolving_power=H.RESOLVING_POWER, k_min=2, episodes=False, evidence_topup=True,
           topup_memory_reader=None, log=lambda *a, **k: None)
    with open(os.path.join(tmp_path, "batch_summary.json")) as fh:
        summ = json.load(fh)
    rec = summ["selection"]["evidence_topup"]
    assert rec["n_files_new"] >= 1 and XK in {k for v in rec["lines_by_file"].values() for k in v}
    sel = pd.read_csv(os.path.join(tmp_path, "tables", "selected_samples.csv"))
    assert TU.TOPUP_ROLE in set(sel["role"]) and "topup_lines" in sel.columns
    assert list(sel["pick"]) == list(range(1, len(sel) + 1))


# --------------------------------------------------------------------------- the memory guard, injected
def test_the_guard_checks_before_the_plan_builds_the_level_context(tmp_path, monkeypatch):
    """The plan's context build and its unread peak arrays are projected before they are built."""
    calls = []
    _plan = TU.Planner.plan
    monkeypatch.setattr(TU.Planner, "plan", lambda self, *a, **k: calls.append(1) or _plan(self, *a, **k))
    r = _run(tmp_path, monkeypatch, topup_memory_reader=lambda: (10**12, 10**12))
    rec = r["summary"]["selection"]["evidence_topup"]
    assert calls == []                                      # tripped before any plan
    assert rec["stop_reason"] == TU.STOP_GUARD and rec["n_files_new"] == 0 and rec["guard"]["tripped"]
    assert rec["guard"]["at"] == "plan" and rec["n_pairs"] == 0
    assert rec["rounds"][0]["guard"]["plan"]["at"] == "plan"
    assert any(ln.startswith("[assign_batch] WARNING: evidence top-up stopped by the memory guard before the plan "
                             "of round 1") for ln in r["logs"])


def test_a_tripped_guard_stops_the_stage_and_says_so(tmp_path, monkeypatch):
    """The plan passes the guard, its files do not."""
    seen = []

    def reader():
        seen.append(1)
        return (0, 10**12) if len(seen) == 1 else (10**12, 10**12)
    r = _run(tmp_path, monkeypatch, topup_memory_reader=reader)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["stop_reason"] == TU.STOP_GUARD and rec["n_files_new"] == 0 and rec["guard"]["tripped"]
    assert rec["guard"]["at"] == "files"
    assert rec["n_memory_guard"] == 2
    tab = pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert tab.loc[H.X[0], "stop"] == TU.STOP_GUARD
    assert any(ln.startswith("[assign_batch] WARNING: evidence top-up stopped by the memory guard before the files")
               for ln in r["logs"])


# --------------------------------------------------------------------------- the CLI
def test_cli_flags_and_forwarding(monkeypatch):
    from peaky import cli
    from peaky import pipeline as PL
    p = cli.build_parser()
    a = p.parse_args(["pool", "--batches", "B"])
    assert (a.evidence_topup, a.evidence_topup_tof) == (True, False)
    assert p.parse_args(["batch", "--batch", "B"]).evidence_topup is False
    a = p.parse_args(["pool", "--batches", "B", "--no-evidence-topup", "--evidence-topup-tof", "--no-progress"])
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
    assert (got["evidence_topup"], got["evidence_topup_tof"]) == (False, True)
    b = p.parse_args(["batch", "--batch", "B", "--evidence-topup", "--no-progress"])
    monkeypatch.setattr(PL, "run_batch", fake)
    got.clear()
    with pytest.raises(_Stop):
        cli.cmd_batch(b)
    assert got["evidence_topup"] is True and got["evidence_topup_tof"] is False


# --------------------------------------------------------------------------- one stamp at a time
def test_each_round_frees_the_previous_rounds_stamp(tmp_path, monkeypatch):
    """The stage's re-merge builds the next stamp only after the last reference to the old one is gone."""
    import gc
    import weakref
    refs, alive = [], []
    _upd = TU.Planner.update

    def upd(self, *, series, ledgers, read_gates):
        gc.collect()
        alive.append([r() is not None for r in refs])
        refs.append(weakref.ref(series))
        return _upd(self, series=series, ledgers=ledgers, read_gates=read_gates)
    monkeypatch.setattr(TU.Planner, "update", upd)
    _run(tmp_path, monkeypatch, topup_memory_reader=lambda: (0, 10**15))    # the guard on: it reads the stamp
    assert len(alive) >= 2
    assert alive[1:] == [[False] * len(a) for a in alive[1:]]


# --------------------------------------------------------------------------- follow-ups
def _failing_engine(t, sids, line="X"):
    """The stand-in engine, except that `sids` do not read `line` (its rows there are an unknown line)."""
    full = H.fake_engine(t)
    t2 = t.copy()
    t2.loc[t2["sample_item_id"].isin(sids) & (t2["key"] == line), "key"] = "noise"
    part = H.fake_engine(t2)
    return lambda sid, **kw: (part if sid in sids else full)(sid, **kw)


def _vote_counter():
    """evidence.vote_classes stand-in: every row of a file's n-th class reading gets class n (a re-run's rows
    are told apart from the run before it)."""
    n: dict = {}

    def vc(led, **kw):
        sid = str(led["peak_id"].iloc[0]).split("-")[0] if len(led) else ""
        n[sid] = n.get(sid, 0) + 1
        return pd.Series(n[sid], index=led.index)
    return vc


@pytest.fixture(scope="module")
def two_reruns(tmp_path_factory):
    """a01 does not read X: the round's follow-up re-runs a06 (re-run for Z before) for X, before the merge."""
    from peaky.assignment import assign as A
    from peaky.assignment import evidence as EV
    from peaky.batch import iso_checks as IC
    mp = pytest.MonkeyPatch()
    cap = {}
    try:
        t = H.build_pool()
        H.patch(t, mp.setattr)
        mp.setattr(A, "run", _failing_engine(t, {"a01"}))
        mp.setattr(EV, "vote_classes", _vote_counter())
        _meas = IC.measure

        def meas(ts, frames, *a, **k):
            cap["frames"] = {s_: set(f_.loc[f_["role"] == "M0", "neutral_formula"].dropna()) for s_, f_ in frames.items()}
            return _meas(ts, frames, *a, **k)
        mp.setattr(IC, "measure", meas)
        logs: list = []
        r = H.run_pool(str(tmp_path_factory.mktemp("topup_2rr")), t, topup_memory_reader=None,
                       log=lambda m, **k: logs.append(str(m)))
        r["logs"], r["cap"] = logs, cap
        return r
    finally:
        mp.undo()


def test_a_failed_read_is_followed_up_inside_the_round(two_reruns):
    rec = two_reruns["summary"]["selection"]["evidence_topup"]
    assert len(rec["rounds"]) == 1                          # no re-merge per failed read
    rnd = rec["rounds"][0]
    assert (rnd["n_followups"], rnd["n_failed_reads"], rnd["n_new"], rnd["n_rerun"], rnd["n_line_reads"]) == \
        (1, 1, 1, 2, 3)
    # the first follow-up always runs (the retry of the plan's failed read); it shrank the short set 1 -> 0
    assert (rnd["followup_stop"], rnd["short_trace"], rec["stop_reason"]) == (None, [1, 0], "done")
    assert rec["sample_ids"] == ["a01"] and rec["rerun_sample_ids"] == ["a06"]
    assert rec["lines_by_file"] == {"a01": [XK], "a06": [XK, ZK]}
    assert any(ln.startswith("[assign_batch] evidence top-up round 1 follow-up 1: 1 line(s) still short")
               for ln in two_reruns["logs"])
    m = _merged(two_reruns)
    assert set(str(m.loc[H.X[0], "srcs"]).split(",")) == {"a03", "a06", "b05"}
    tab = pd.read_csv(os.path.join(two_reruns["out_dir"], "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert tab.loc[H.X[0], "added"] == "a01:500.0:new:1;a06:450.0:rerun:1" and tab.loc[H.X[0], "stop"] == TU.STOP_REACHED


def test_both_splices_of_a_twice_rerun_file_are_recorded(two_reruns):
    rec = two_reruns["summary"]["selection"]["evidence_topup"]
    assert [x["n_taken"] for x in rec["reruns"]["a06"]] == [1, 1] and [x["round"] for x in rec["reruns"]["a06"]] == [1, 1]
    st = next(p for p in two_reruns["summary"]["per_file"] if p["sample_id"] == "a06")
    assert [x["n_old_scope"] for x in st["topup_rerun"]] == [2, 3]
    led = pd.read_csv(os.path.join(two_reruns["out_dir"], "per_file", "a06_ledger.csv"))
    sc = led["merge_scope"].astype(str).str.lower() == "true"
    assert set(led.loc[sc & (led["role"] == "M0"), "neutral_formula"]) == {H.X[0], H.Y[0], H.Z[0]}


def test_a_rerun_moves_only_its_new_rows_vote_class(two_reruns):
    """Y (the residual target) keeps the class of a06's first run; Z and X take their re-run's."""
    j = pd.read_csv(os.path.join(two_reruns["out_dir"], "tables", "jitter.csv"))
    a06 = j[j["src"] == "a06"].set_index("neutral_formula")["vote_class"]
    assert (int(a06[H.Y[0]]), int(a06[H.Z[0]]), int(a06[H.X[0]])) == (1, 2, 3)


def test_the_batch_checks_read_the_rerun_files_new_frame(two_reruns):
    assert two_reruns["cap"]["frames"]["a06"] == {H.X[0], H.Y[0], H.Z[0]}
    assert two_reruns["cap"]["frames"]["a01"] == set()


def _never_reads_x(tmp_path, monkeypatch, **kw):
    from peaky.assignment import assign as A
    t = H.build_pool()
    H.patch(t, monkeypatch.setattr)
    monkeypatch.setattr(A, "run", _failing_engine(t, {s for s in H.spectra() if s not in ("a03", "b05")}))
    logs: list = []
    kw.setdefault("topup_memory_reader", None)
    r = H.run_pool(str(tmp_path), t, log=lambda m, **k: logs.append(str(m)), **kw)
    r["logs"] = logs
    return r


def test_no_topup_file_reads_x_the_no_progress_stop_ends_the_walk(tmp_path, monkeypatch):
    """No candidate reads X (a campaign pool's non-convergence in small): the plan's
    pick a01 fails, the first follow-up (a06) runs as the retry and fails too, the short set did not shrink
    (1 -> 1), so no further follow-up runs and X stalls; the next round gives it no file and the stage ends
    `no_progress`. Before the stop the follow-ups walked all six of X's files (b02, a08, b08, b11 as well)."""
    r = _never_reads_x(tmp_path, monkeypatch)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert len(rec["rounds"]) == 1 and rec["n_failed_reads"] == 2
    rnd = rec["rounds"][0]
    assert (rnd["n_followups"], rnd["followup_stop"], rnd["short_trace"]) == (1, TU.STOP_NO_PROGRESS, [1, 1])
    assert (rec["stop_reason"], rec["n_no_progress"], rec["n_cap"], rec["n_reached"]) == (TU.STOP_NO_PROGRESS, 1, 0, 1)
    tab = pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert [a.split(":")[0] for a in tab.loc[H.X[0], "added"].split(";")] == ["a01", "a06"]
    assert tab.loc[H.X[0], "stop"] == TU.STOP_NO_PROGRESS and tab.loc[H.Z[0], "stop"] == TU.STOP_REACHED
    assert rec["sample_ids"] == ["a01"] and rec["rerun_sample_ids"] == ["a06"]
    m = _merged(r)
    assert int(m.loc[H.X[0], "n_files_searched"]) == 4      # a03, b05 (cover), a01 and a06's re-run window
    assert any(ln.startswith("[assign_batch] evidence top-up round 1: follow-up 1 did not shrink the short set "
                             "(1 -> 1 line(s)); no further follow-up, 1 line(s) stall: ") for ln in r["logs"])
    assert any("1 stalled (no progress), 0 at the loop backstop, 0 unnamed; " in ln and ln.endswith("stop=no_progress")
               for ln in r["logs"])


def test_the_follow_up_backstop_stops_the_round_and_is_named(tmp_path, monkeypatch):
    """topup.MAX_FOLLOWUPS = 0: the first follow-up is the backstop's; X keeps a01 only and its stop is `cap`."""
    monkeypatch.setattr(TU, "MAX_FOLLOWUPS", 0)
    r = _never_reads_x(tmp_path, monkeypatch)
    rec = r["summary"]["selection"]["evidence_topup"]
    rnd = rec["rounds"][0]
    assert (rnd["n_followups"], rnd["followup_stop"], rnd["short_trace"]) == (0, TU.STOP_CAP, [1])
    assert (rec["stop_reason"], rec["n_cap"], rec["n_no_progress"], rec["n_failed_reads"]) == (TU.STOP_CAP, 1, 0, 1)
    tab = pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert tab.loc[H.X[0], "added"].split(":")[0] == "a01" and tab.loc[H.X[0], "stop"] == TU.STOP_CAP
    assert any("stopped by the loop backstop after 0 follow-up(s)" in ln for ln in r["logs"])


def test_the_round_backstop_stops_before_the_round_and_is_named(tmp_path, monkeypatch):
    """topup.MAX_ROUNDS = 0: round 1 is planned (the lines it would feed are recorded) and nothing runs."""
    monkeypatch.setattr(TU, "MAX_ROUNDS", 0)
    r = _never_reads_x(tmp_path, monkeypatch)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["rounds"] == [] and rec["stop_reason"] == TU.STOP_CAP
    assert (rec["n_files_new"], rec["n_files_rerun"], rec["n_cap"]) == (0, 0, 2)
    tab = pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert tab.loc[H.X[0], "stop"] == TU.STOP_CAP and tab.loc[H.Z[0], "stop"] == TU.STOP_CAP
    assert tab.loc[H.Y[0], "stop"] == TU.STOP_EXHAUSTED
    assert any("stopped by the loop backstop before round 1" in ln for ln in r["logs"])


def test_a_file_run_in_full_is_never_a_candidate(tmp_path, monkeypatch):
    """b05 (a cover file, run in full) holds X brightest but read it otherwise: the vote's business."""
    from peaky.assignment import assign as A
    t = H.build_pool()
    on_b05 = (t["sample_item_id"] == "b05") & t["key"].astype(str).str.startswith("X")
    t.loc[on_b05, ["height", "signal_to_noise"]] *= 6.0
    H.patch(t, monkeypatch.setattr)
    monkeypatch.setattr(A, "run", _failing_engine(t, {"b05"}))
    r = H.run_pool(str(tmp_path), t, topup_memory_reader=None)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert "b05" not in rec["lines_by_file"] and "b05" not in rec["rerun_sample_ids"]
    tab = pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert tab.loc[H.X[0], "added"].split(";")[0].startswith("a01:")


# --------------------------------------------------------------------------- errors
def test_an_error_in_the_plan_does_not_fail_the_pool(tmp_path, monkeypatch):
    def boom(self, *a, **k):
        raise RuntimeError("planted")
    monkeypatch.setattr(TU.Planner, "plan", boom)
    r = _run(tmp_path, monkeypatch, topup_memory_reader=None)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["stop_reason"] == "error" and rec["error"] == "RuntimeError: planted" and rec["n_files_new"] == 0
    assert any(ln.startswith("[assign_batch] WARNING: evidence top-up stopped by an error in round 1") for ln in r["logs"])
    assert filecmp.cmp(os.path.join(r["out_dir"], "merged_ledger.csv"),
                       os.path.join(H.GOLDEN_DIR, H.GOLDEN_FILES["merged_ledger.csv"]), shallow=False)


def test_an_error_after_a_fold_keeps_the_folded_file_in_the_merge(tmp_path, monkeypatch):
    """a01 is folded, then a06's splice fails: the stage re-merges once and the run goes on."""
    def boom(*a, **k):
        raise RuntimeError("planted")
    monkeypatch.setattr(TU, "splice_rerun", boom)
    r = _run(tmp_path, monkeypatch, topup_memory_reader=None)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["stop_reason"] == "error" and rec["sample_ids"] == ["a01"]
    assert r["summary"]["n_files_by_stage"] == {"cover": 2, "residual": 1, "topup": 1}
    m = _merged(r)
    assert set(str(m.loc[H.X[0], "srcs"]).split(",")) == {"a01", "a03", "b05"}


# --------------------------------------------------------------------------- gates and context
def test_without_a_width_model_the_stage_is_skipped(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, resolving_power=None, topup_memory_reader=None)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["skipped"].startswith("no width model") and "sample_ids" not in rec


def test_the_stage_counts_with_the_levels_measured_efficiency(tmp_path, monkeypatch):
    from peaky.assignment.levels import context as CX
    monkeypatch.setattr(CX, "efficiency", lambda *a, **k: {"C": (0.5, 3), "S": (0.75, 3)})
    r = _run(tmp_path, monkeypatch, topup_memory_reader=None)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["mode"] == "level context" and rec["eff_counted"] == {"C": 0.5, "S": 0.75}


def test_a_tof_pool_with_a_fitted_axis_runs_the_stage_when_asked(tmp_path, monkeypatch):
    from peaky.batch import assign_batch as AB
    axis = {"fitted": True, "a": 0.0, "sigma": 3.0, "first": 50.0, "last": 600.0, "n": 40, "model": "constant"}
    monkeypatch.setattr(AB, "_levels_mass_axis", lambda ai: {"tof_axis": dict(axis)})
    seen = []
    _upd = TU.Planner.update
    monkeypatch.setattr(TU.Planner, "update", lambda self, **k: seen.append(self.tof_axis) or _upd(self, **k))
    r = _run(tmp_path, monkeypatch, resolving_power=8_000, evidence_topup_tof=True, topup_memory_reader=None)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert "skipped" not in rec and rec["mode"] == "level context" and rec["stop_reason"] == "done"
    assert seen and all(a is not None and a.sigma == 3.0 for a in seen)
    assert rec["sample_ids"] == ["a01"] and XK in rec["lines_by_file"]["a01"]


# --------------------------------------------------------------------------- mutants that survived
def test_a_line_first_short_in_a_later_round_gets_its_table_row(tmp_path, monkeypatch):
    """A pair that turns short only at round 2's plan (a top-up file's reading can open one) is recorded with
    the round it turned short in: the audit table covers every pair ever short, not only round 1's."""
    import copy
    W = ("C8H8O2", "[M+H]+")
    wk = f"{W[0]}|{W[1]}"
    _plan, n = TU.Planner.plan, []

    def plan(self, *a, **k):
        out = _plan(self, *a, **k)
        n.append(1)
        if len(n) == 2:                                    # round 2: W short, no candidate (as Y)
            rec = copy.deepcopy(out["pairs"][YK])
            rec["key"], rec["pairkey"] = W, wk
            out["pairs"][wk] = rec
        return out
    monkeypatch.setattr(TU.Planner, "plan", plan)
    r = _run(tmp_path, monkeypatch, topup_memory_reader=None)
    assert len(n) == 2
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["n_short_ever"] == 4
    tab = pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert W[0] in tab.index and int(tab.loc[W[0], "round_short"]) == 2
    assert tab.loc[W[0], "stop"] == TU.STOP_EXHAUSTED
    assert int(tab.loc[H.X[0], "round_short"]) == 1


def test_a_rerun_leaves_the_pooled_calibrations_ledger_alone(tmp_path, monkeypatch):
    """a06 is re-run (for Z, then for X) before b02, the first file that cannot calibrate alone, is assigned:
    the pooled calibration is built from a06's full ledger and own width, never from its re-run's.
    (No file but the cover reads X, and a06 does not read Z: follow-up 1 re-runs a06 for X and a01 for Z, a01
    reads Z, the short set shrinks 2 -> 1, so follow-up 2 runs and takes b02 for X -- the no-progress stop
    allows the walk only while it shrinks the set.)"""
    from peaky.assignment import assign as A
    from peaky.assignment import calpool as CP
    t = H.build_pool()
    H.patch(t, monkeypatch.setattr)
    full = H.fake_engine(t)
    t2 = t.copy()
    t2.loc[~t2["sample_item_id"].isin(["a03", "b05"]) & (t2["key"] == "X"), "key"] = "noise"
    t2.loc[(t2["sample_item_id"] == "a06") & (t2["key"] == "Z"), "key"] = "noise"
    part = H.fake_engine(t2)

    def eng(sid, **kw):
        return (full if sid in ("a03", "b05") else part)(sid, **kw)
    first: dict = {}

    def run(sid, **kw):
        res = eng(sid, **kw)
        if sid == "b02":
            res["stats"]["degeneracy_cal"] = None
        elif sid == "a06":
            if sid in first:                               # a re-run: its own (different) width
                res["stats"]["degeneracy_cal"] = {"mu": 0.0, "sigma": 0.9}
            else:
                first[sid] = res["ledger"]
        return res
    monkeypatch.setattr(A, "run", run)
    seen = []
    _pc = CP.pool_calibration

    def pc(ledgers, *a, **k):
        seen.append(dict(ledgers))
        return _pc(ledgers, *a, **k)
    monkeypatch.setattr(CP, "pool_calibration", pc)
    r = H.run_pool(str(tmp_path), t, topup_memory_reader=None)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert "a06" in rec["rerun_sample_ids"] and "b02" in rec["sample_ids"]
    # the walk went on because follow-up 1 shrank the set (2 -> 1); follow-up 2 (b02, which does not read X
    # either) did not (1 -> 1), measured against ITS plan's count, not follow-up 1's: the round stops there
    assert rec["rounds"][0]["short_trace"] == [2, 1, 1]
    assert rec["rounds"][0]["followup_stop"] == TU.STOP_NO_PROGRESS and rec["rounds"][0]["n_followups"] == 2
    assert len(seen) == 1 and seen[0]["a06"] is first["a06"]


def test_a_rerun_files_known_evidence_is_pooled_once_from_its_new_view(tmp_path, monkeypatch):
    """The batch's known-species lock reads each file's evidence once: a re-run replaces its file's entries
    (from the spliced view, which now reads Z) instead of adding a second copy of them."""
    from peaky.batch import assign_batch as AB
    monkeypatch.setattr(AB, "known_evidence",
                        lambda mv, src=None: [{"src": src, "reads_z": bool((mv["neutral_formula"] == H.Z[0]).any())}])
    pools = []
    _lock = AB.lock_known_species

    def lock(merged, pool, **k):
        pools.append(list(pool))
        return _lock(merged, [], **k)
    monkeypatch.setattr(AB, "lock_known_species", lock)
    r = _run(tmp_path, monkeypatch, topup_memory_reader=None)
    assert r["summary"]["selection"]["evidence_topup"]["rerun_sample_ids"] == ["a06"]
    last = pools[-1]
    srcs = [e["src"] for e in last]
    assert sorted(srcs) == sorted(set(srcs)) == ["a01", "a03", "a06", "b05"]
    assert next(e for e in last if e["src"] == "a06")["reads_z"]


# --------------------------------------------------------------------------- the stop's edges
def test_the_stops_decisions():
    """short_after: a pair that left the follow-ups (no candidate left, so not checked) stays short -- running
    out of files is no progress; follow_up_stop compares with the count when the LAST follow-up was planned."""
    assert TU.short_after({"X", "Y"}, {"X"}, ["X"]) == {"X", "Y"}       # Y ran out earlier: still short
    assert TU.short_after({"X", "Y"}, {"X", "Y"}, ["X"]) == {"X"}       # Y reached
    assert TU.follow_up_stop(5, None, 0) is None                        # the first follow-up always runs
    assert TU.follow_up_stop(3, 5, 1) is None                           # 5 -> 3: it shrank
    assert TU.follow_up_stop(3, 3, 2) == TU.STOP_NO_PROGRESS            # 3 -> 3, though 3 < 5 (follow-up 1's)
    assert TU.follow_up_stop(4, 3, 2) == TU.STOP_NO_PROGRESS            # grew (a newly short pair counted)
    assert TU.follow_up_stop(2, 3, TU.MAX_FOLLOWUPS) == TU.STOP_CAP     # shrinking, but at the backstop
    assert TU.follow_up_stop(2, 3, TU.MAX_FOLLOWUPS - 1) is None


def test_the_backstops_are_eight_loop_passes():
    assert (TU.MAX_FOLLOWUPS, TU.MAX_ROUNDS) == (8, 8)


def test_a_round_backstop_of_one_lets_round_one_run(tmp_path, monkeypatch):
    """MAX_ROUNDS = 1: round 1 runs whole (X stalls in it); round 2 has no file to plan, so the stage ends
    `no_progress`, not `cap` (the backstop counts rounds run, `k > MAX_ROUNDS`)."""
    monkeypatch.setattr(TU, "MAX_ROUNDS", 1)
    r = _never_reads_x(tmp_path, monkeypatch)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert len(rec["rounds"]) == 1 and rec["stop_reason"] == TU.STOP_NO_PROGRESS and rec["n_cap"] == 0


def test_the_pool_log_line_names_the_stalled_and_capped_lines():
    from peaky import pipeline as PL
    ln = PL.pool_topup_line({"n_short": 3, "n_short_with_candidate": 2, "n_files_new": 1, "n_files_rerun": 1,
                             "n_line_reads": 2, "rounds": [{}], "n_reached": 1, "nmin": 3, "n_exhausted": 0,
                             "n_memory_guard": 0, "n_no_progress": 1, "n_cap": 2, "stop_reason": TU.STOP_CAP})
    assert ln.endswith("0 held by the memory guard, 1 stalled (no progress), 2 at the loop backstop, 0 unnamed "
                       "(stop=cap)")


def test_the_guard_before_a_plan_never_names_a_stalled_line(tmp_path, monkeypatch):
    """X stalls in round 1's follow-up; the memory guard then trips before round 2's plan: X keeps its stop
    `no_progress` (the guard names only lines it actually held back), and followup_stop is unchanged."""
    n = [0]

    def reader():
        n[0] += 1
        return (10**12, 10**12) if n[0] == 4 else (0, 10**15)
    r = _never_reads_x(tmp_path, monkeypatch, topup_memory_reader=reader)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["stop_reason"] == TU.STOP_GUARD and rec["n_no_progress"] == 1
    assert rec["rounds"][0]["followup_stop"] == TU.STOP_NO_PROGRESS
    tab = pd.read_csv(os.path.join(r["out_dir"], "tables", "evidence_topup.csv")).set_index("neutral_formula")
    assert tab.loc[H.X[0], "stop"] == TU.STOP_NO_PROGRESS


def test_a_guard_that_stops_the_follow_ups_is_named_in_the_round(tmp_path, monkeypatch):
    """The guard's check before follow-up 1 (its 3rd check: plan, files, follow-up) trips: the round says so."""
    n = [0]

    def reader():
        n[0] += 1
        return (10**12, 10**12) if n[0] == 3 else (0, 10**15)
    r = _never_reads_x(tmp_path, monkeypatch, topup_memory_reader=reader)
    rec = r["summary"]["selection"]["evidence_topup"]
    assert rec["stop_reason"] == TU.STOP_GUARD
    assert rec["rounds"][0]["followup_stop"] == TU.STOP_GUARD and rec["rounds"][0]["n_followups"] == 0


def test_every_round_records_its_guard_readings_and_where_the_guard_stopped_it(tmp_path, monkeypatch):
    """Each round's record holds every guard reading (plan, files, each follow-up check) and `stop` (None, 'plan',
    'files' or 'follow-up <j>'), so two runs (the gate arms) can be compared reading by reading."""
    n = [0]

    def reader():
        n[0] += 1
        return (10**12 if n[0] == 3 else n[0], 10**12 if n[0] == 3 else 10**15)
    r = _never_reads_x(tmp_path, monkeypatch, topup_memory_reader=reader)
    g = r["summary"]["selection"]["evidence_topup"]["rounds"][0]["guard"]
    assert g["plan"]["at"] == "plan" and g["plan"]["current_bytes"] == 1
    assert g["files"]["at"] == "files" and g["files"]["current_bytes"] == 2
    assert [x["current_bytes"] for x in g["followups"]] == [10**12] and g["stop"] == "follow-up 1"
    assert "tripped" not in g["followups"][0]
    n[0] = 0

    def reader2():
        n[0] += 1
        return (n[0], 10**15)
    r = _never_reads_x(tmp_path / "b", monkeypatch, topup_memory_reader=reader2)
    for rnd in r["summary"]["selection"]["evidence_topup"]["rounds"]:
        g = rnd["guard"]
        assert g["stop"] is None and len(g["followups"]) == rnd["n_followups"]
