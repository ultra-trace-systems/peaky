"""Row reviews. A synthetic run dir and its relevelled copy; the store in tmp."""
import hashlib
import json
import multiprocessing as mp
import os

import pandas as pd
import pytest

from peaky.reporting import reviews as RV
from peaky.reporting import run_identity as RID


def _run(tmp_path, name="run", level="4b"):
    d = tmp_path / name
    (d / "tables").mkdir(parents=True)
    pd.DataFrame([dict(neutral_formula="C10H16O4", adduct="[M-H]-", evidence_level=level, mz="199.09758",
                       ion="C10H15O4-")]).to_csv(d / "tables" / "evidence_levels.csv", index=False)
    (d / "batch_summary.json").write_text(json.dumps({"universe": {"version": "t.1", "roles_sha256": "r"},
                                                      "level_options": {"tof_3c_base": "4a"}}))
    (d / "run_manifest.json").write_text(json.dumps({"created_utc": "x", "input": {"d": 1}, "config": {}}))
    return str(d)


def _copy(tmp_path, src, name="copy", level=None):
    import shutil
    d = tmp_path / name
    shutil.copytree(src, d)
    RID.copy_for_relevel(src, str(d))
    if level:
        p = d / "tables" / "evidence_levels.csv"
        lv = pd.read_csv(p, dtype=str)
        lv["evidence_level"] = level
        lv.to_csv(p, index=False)
    return str(d)


def _rev(**kw):
    base = dict(line_mz=199.09758, ion="C10H15O4-", neutral_formula="C10H16O4", adduct="[M-H]-",
                reviewer_kind="human", reviewer_id="reviewer-a", decision="lift", reviewed_level="3c",
                justification="MS2 spectrum matches", seen={"rule_level": "4b", "universe_version": "t.1",
                                                            "roles_sha256": "r",
                                                            "level_options": {"tof_3c_base": "4a"}})
    base.update(kw)
    return base


def _hashes(d):
    out = {}
    for root, _dirs, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f)
            out[os.path.relpath(p, d)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def test_t_e1_add_and_export_never_touch_the_run_dir(tmp_path):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    before = _hashes(run)
    RV.add(run, _rev(), store=store)
    summ = RV.export(run, str(tmp_path / "exp"), store=store)
    assert _hashes(run) == before
    assert summ["store"].startswith(store) and len(summ["store_sha256"]) == 64 and summ["n_applied"] == 1
    with pytest.raises(RV.ReviewError, match="inside the run dir"):
        RV.export(run, os.path.join(run, "x"), store=store)


def test_t_e2_copies_share_one_store_and_a_level_change_makes_it_stale_there_only(tmp_path):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    same = _copy(tmp_path, run, "same")
    RV.add(run, _rev(), store=store)                               # added to the original after the copy exists
    a, b = RV.reported(run, store=store), RV.reported(same, store=store)
    assert a.reported_level.tolist() == b.reported_level.tolist() == ["3c"]
    r2 = RV.add(same, _rev(decision="lower", reviewed_level="4c", justification="isomer not excluded",
                           supersedes=RV.load(RID.run_key(run), store=store)[0]["review_id"]), store=store)
    assert RV.reported(run, store=store).reported_level.tolist() == ["4c"]       # seen by the original too
    moved = _copy(tmp_path, run, "moved", level="4a")
    m = RV.reported(moved, store=store)
    assert m.reported_level.tolist() == ["4a"] and bool(m.stale.iloc[0])
    assert m.review_why.iloc[0] == "stale (rule level now 4a)"
    assert RV.reported(run, store=store).review_id.tolist() == [r2["review_id"]]


def test_t_e3_a_review_may_lift_and_may_lower(tmp_path):
    run = _run(tmp_path)
    store = str(tmp_path / "s")
    RV.add(run, _rev(decision="lower", reviewed_level="4c", justification="split contradicted"), store=store)
    r = RV.reported(run, store=store).iloc[0]
    assert r.rule_level == "4b" and r.reported_level == "4c" and r.review.startswith("human · reviewer-a")
    with pytest.raises(RV.ReviewError, match="lacks"):
        RV.add(run, _rev(justification=""), store=store)
    with pytest.raises(RV.ReviewError, match="no row"):
        RV.add(run, _rev(neutral_formula="C9H14O4"), store=store)
    with pytest.raises(RV.ReviewError, match="keyed to run"):
        RV.add(run, _rev(run_key="L1:other"), store=store)


def _adder(args):
    run, store, i = args
    RV.add(run, _rev(justification=f"j{i}"), store=store)


def test_t_e4_concurrent_adds_leave_a_valid_jsonl(tmp_path):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    with mp.get_context("fork").Pool(4) as pool:
        pool.map(_adder, [(run, store, i) for i in range(16)])
    recs = RV.load(RID.run_key(run), store=store)
    assert len(recs) == 16 and {r["justification"] for r in recs} == {f"j{i}" for i in range(16)}


def test_a_review_added_without_seen_records_the_run_as_it_stands_and_goes_stale(tmp_path):
    """add() fills every SEEN_KEYS entry not given from the run itself: a lift added with no `seen` is applied
    while the run stands as reviewed, and goes stale when the rule level, the universe or the roles move."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    rec = _rev()
    del rec["seen"]
    stored = RV.add(run, rec, store=store)
    assert set(stored["seen"]) == set(RV.SEEN_KEYS) and stored["seen"]["rule_level"] == "4b"
    assert RV.reported(run, store=store).reported_level.tolist() == ["3c"]
    moved = _copy(tmp_path, run, "moved", level="5b")
    m = RV.reported(moved, store=store)
    assert m.reported_level.tolist() == ["5b"] and bool(m.stale.iloc[0])
    other = _copy(tmp_path, run, "other_universe")
    (tmp_path / "other_universe" / "batch_summary.json").write_text(json.dumps(
        {"universe": {"version": "t.2", "roles_sha256": "r2"}, "level_options": {"tof_3c_base": "4a"}}))
    assert RV.reported(other, store=store).reported_level.tolist() == ["4b"]


def test_a_stored_record_lacking_a_seen_key_is_stale(tmp_path):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    RV.add(run, _rev(), store=store)
    path = RV.store_file(RID.run_key(run), store)
    recs = [json.loads(ln) for ln in open(path)]
    recs[0]["seen"] = {"rule_level": "4b"}                       # a record written before add() filled the keys
    open(path, "w").write("".join(json.dumps(r) + "\n" for r in recs))
    r = RV.reported(run, store=store).iloc[0]
    assert bool(r.stale) and r.reported_level == "4b"


def test_the_reviewed_level_is_a_scale_code_and_the_store_lies_outside_the_run(tmp_path):
    run = _run(tmp_path)
    with pytest.raises(RV.ReviewError, match="reviewed_level"):
        RV.add(run, _rev(reviewed_level="9z"), store=str(tmp_path / "s"))
    with pytest.raises(RV.ReviewError, match="inside the run dir"):
        RV.add(run, _rev(), store=os.path.join(run, "reviews"))
    assert not os.path.exists(os.path.join(run, "reviews"))


def test_superseded_and_proposed_reviews_are_never_applied(tmp_path):
    """Neither the newest timestamp nor order wins over `supersedes` and `status`: a superseded review stamped
    later than its successor, and a newer proposed one, are both skipped."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    r1 = RV.add(run, _rev(timestamp_utc="2026-01-02T00:00:00+00:00"), store=store)
    r2 = RV.add(run, _rev(decision="lower", reviewed_level="4c", justification="isomer not excluded",
                          supersedes=r1["review_id"], timestamp_utc="2026-01-01T00:00:00+00:00"), store=store)
    RV.add(run, _rev(decision="lift", reviewed_level="3b", status="proposed",
                     timestamp_utc="2026-01-03T00:00:00+00:00"), store=store)
    rep = RV.reported(run, store=store)
    assert rep.review_id.tolist() == [r2["review_id"]] and rep.reported_level.tolist() == ["4c"]


def test_the_answer_schema_names_the_scale_and_the_seen_keys():
    from peaky.assignment.levels import scale as SC
    sch = json.load(open(os.path.join(os.path.dirname(RV.__file__), "..", "data", "universe", "review.schema.json")))
    assert sch["properties"]["reviewed_level"]["enum"] == SC.LEVEL_ORDER
    assert sorted(sch["properties"]["seen"]["properties"]) == sorted(RV.SEEN_KEYS)


# --------------------------------------------------------------------------- further cases
def _summ(run, **kw):
    d = {"universe": {"version": "t.1", "roles_sha256": "r"}, "level_options": {"tof_3c_base": "4a"}}
    d.update(kw)
    open(os.path.join(run, "batch_summary.json"), "w").write(json.dumps(d))


def test_what_the_reviewer_says_it_saw_is_kept_not_overwritten_by_the_run(tmp_path):
    """A review that saw an older universe is stored with what it saw (and so reads stale), never stamped with
    the run's current values."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    seen = {"rule_level": "4b", "universe_version": "t.0", "roles_sha256": "r", "level_options": {"tof_3c_base": "4a"}}
    stored = RV.add(run, _rev(seen=seen), store=store)
    assert stored["seen"] == seen
    r = RV.reported(run, store=store).iloc[0]
    assert bool(r.stale) and r.reported_level == "4b"


@pytest.mark.parametrize("key,now", [("level_options", {"tof_3c_base": "4b"}), ("roles_sha256", "r2"),
                                     ("universe_version", "t.2")])
def test_each_seen_key_alone_makes_a_review_stale(tmp_path, key, now):
    """Every SEEN_KEYS entry, moved alone, makes the review stale."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    RV.add(run, _rev(), store=store)
    assert RV.reported(run, store=store).reported_level.tolist() == ["3c"]
    moved = _copy(tmp_path, run, "moved")
    uv = {"version": "t.1", "roles_sha256": "r"}
    lo = {"tof_3c_base": "4a"}
    if key == "level_options":
        lo = now
    else:
        uv[{"roles_sha256": "roles_sha256", "universe_version": "version"}[key]] = now
    _summ(moved, universe=uv, level_options=lo)
    r = RV.reported(moved, store=store).iloc[0]
    assert bool(r.stale) and r.reported_level == "4b", key


def test_a_symlinked_store_into_the_run_dir_is_refused(tmp_path):
    """The store check resolves symlinks: a store path outside the run that links into it is inside it."""
    run = _run(tmp_path)
    os.makedirs(os.path.join(run, "reviews"))
    link = tmp_path / "store_link"
    os.symlink(os.path.join(run, "reviews"), link)
    with pytest.raises(RV.ReviewError, match="inside the run dir"):
        RV.add(run, _rev(), store=str(link))
    assert os.listdir(os.path.join(run, "reviews")) == []


def test_an_export_through_a_symlink_into_the_run_dir_is_refused(tmp_path):
    """Export resolves symlinks as add() does: --out linking to <run>/tables never writes into the run."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    RV.add(run, _rev(), store=store)
    before = _hashes(run)
    link = tmp_path / "out_link"
    os.symlink(os.path.join(run, "tables"), link)
    with pytest.raises(RV.ReviewError, match="inside the run dir"):
        RV.export(run, str(link), store=store)
    assert _hashes(run) == before


def test_the_newest_review_wins_in_utc_not_by_text(tmp_path):
    """The newest accepted review applies, ordered by the parsed UTC time: 10:00+02:00 (08:00Z) is older
    than 09:00Z although its text sorts later; an unparseable time is refused."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    RV.add(run, _rev(reviewed_level="3c", timestamp_utc="2026-01-02T10:00:00+02:00"), store=store)
    late = RV.add(run, _rev(decision="lower", reviewed_level="4c", justification="isomer not excluded",
                            timestamp_utc="2026-01-02T09:00:00+00:00"), store=store)
    rep = RV.reported(run, store=store)
    assert rep.review_id.tolist() == [late["review_id"]] and rep.reported_level.tolist() == ["4c"]
    newer = RV.add(run, _rev(reviewed_level="3c", timestamp_utc="2026-01-03T00:00:00Z"), store=store)
    assert RV.reported(run, store=store).review_id.tolist() == [newer["review_id"]]
    with pytest.raises(RV.ReviewError, match="timestamp_utc"):
        RV.add(run, _rev(timestamp_utc="yesterday"), store=store)
    assert RV.utc("2026-01-02T10:00:00+02:00").isoformat() == "2026-01-02T08:00:00+00:00"


def test_a_newer_stale_review_does_not_hide_an_older_one_that_still_matches(tmp_path):
    """The newest accepted review whose `seen` still matches applies: a later review that saw another universe (made
    on a relevelled copy, which shares the store) is stale here and leaves the matching one applied; with no
    matching review the newest shows as stale and the rule's level is reported."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    old = RV.add(run, _rev(decision="lower", reviewed_level="4c", justification="isomer not excluded",
                           timestamp_utc="2026-01-01T00:00:00Z"), store=store)
    seen2 = dict(_rev()["seen"], universe_version="t.2")
    late = RV.add(run, _rev(timestamp_utc="2026-01-02T00:00:00Z", seen=seen2), store=store)
    r = RV.reported(run, store=store).iloc[0]
    assert r.review_id == old["review_id"] and r.reported_level == "4c" and not bool(r.stale)
    moved = _copy(tmp_path, run, "moved")
    _summ(moved, universe={"version": "t.2", "roles_sha256": "r"})
    r = RV.reported(moved, store=store).iloc[0]
    assert r.review_id == late["review_id"] and r.reported_level == "3c" and not bool(r.stale)
    gone = _copy(tmp_path, run, "gone")
    _summ(gone, universe={"version": "t.3", "roles_sha256": "r"})
    r = RV.reported(gone, store=store).iloc[0]
    assert r.review_id == late["review_id"] and r.reported_level == "4b" and bool(r.stale)


def test_a_proposed_review_never_withdraws_an_accepted_one(tmp_path):
    """Only an accepted review supersedes; a proposed 'lower' naming the accepted lift leaves it applied."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    r1 = RV.add(run, _rev(), store=store)
    RV.add(run, _rev(decision="lower", reviewed_level="4c", justification="draft", status="proposed",
                     supersedes=r1["review_id"]), store=store)
    rep = RV.reported(run, store=store)
    assert rep.review_id.tolist() == [r1["review_id"]] and rep.reported_level.tolist() == ["3c"]


def test_seen_roles_fall_back_to_the_assignment_record_without_a_universe(tmp_path):
    """Nit: a run with no universe (universe null) still records the roles it assigned with
    (list_roles.universe_roles): a roles change makes its reviews stale."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    _summ(run, universe=None, list_roles={"preset": "on", "universe_roles": {"roles_sha256": "r"}})
    rec = _rev()
    del rec["seen"]
    stored = RV.add(run, rec, store=store)
    assert stored["seen"]["roles_sha256"] == "r"
    other = _copy(tmp_path, run, "other_roles")
    _summ(other, universe=None, list_roles={"preset": "on", "universe_roles": {"roles_sha256": "r2"}})
    assert bool(RV.reported(other, store=store).stale.iloc[0])


def test_on_equal_utc_times_the_last_appended_review_wins(tmp_path):
    """A tie: two reviews at the same instant (the same text, or one instant written with two offsets) -- the
    later appended applies, as a correction with a second-precision time must beat the review it corrects."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    RV.add(run, _rev(reviewed_level="3c", timestamp_utc="2026-01-02T10:00:00Z"), store=store)
    b = RV.add(run, _rev(decision="lower", reviewed_level="4c", justification="isomer not excluded",
                         timestamp_utc="2026-01-02T10:00:00Z"), store=store)
    rep = RV.reported(run, store=store)
    assert rep.review_id.tolist() == [b["review_id"]] and rep.reported_level.tolist() == ["4c"]
    c = RV.add(run, _rev(reviewed_level="3c", timestamp_utc="2026-01-02T12:00:00+02:00"), store=store)
    assert RV.reported(run, store=store).review_id.tolist() == [c["review_id"]]


def test_a_none_time_is_stamped_at_add_and_the_review_applies(tmp_path):
    """add(timestamp_utc=None) stores a parseable UTC time (never a None that reported() would drop)."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    rec = RV.add(run, _rev(timestamp_utc=None), store=store)
    assert RV.utc(rec["timestamp_utc"]) is not None
    assert RV.load(RID.run_key(run), store=store)[0]["timestamp_utc"] == rec["timestamp_utc"]
    rep = RV.reported(run, store=store)
    assert rep.review_id.tolist() == [rec["review_id"]] and rep.reported_level.tolist() == ["3c"]


def _append_raw(run, store, rec):
    path = RV.store_file(RID.run_key(run), store)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")


def test_a_stored_record_with_an_unparseable_time_is_never_applied_and_never_supersedes(tmp_path):
    """A record written into the store by hand with a time that does not parse is skipped by reported(),
    whether it is the only newer record or it names a good review in ``supersedes`` (the good one stays applied)."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    good = RV.add(run, _rev(reviewed_level="3c", timestamp_utc="2026-01-02T10:00:00Z"), store=store)
    bad = dict(good, review_id="bad-1", decision="lower", reviewed_level="4c", timestamp_utc="yesterday",
               supersedes=None)
    _append_raw(run, store, bad)
    rep = RV.reported(run, store=store)
    assert rep.review_id.tolist() == [good["review_id"]] and rep.reported_level.tolist() == ["3c"]
    _append_raw(run, store, dict(bad, review_id="bad-2", supersedes=good["review_id"]))
    rep = RV.reported(run, store=store)
    assert rep.review_id.tolist() == [good["review_id"]] and rep.reported_level.tolist() == ["3c"]


def test_an_offset_free_time_reads_as_utc_whatever_the_local_zone():
    """An ISO time without an offset is UTC, not the host's local time."""
    import time
    if not hasattr(time, "tzset"):
        pytest.skip("no tzset")
    old = os.environ.get("TZ")
    os.environ["TZ"] = "Asia/Kolkata"
    time.tzset()
    try:
        assert RV.utc("2026-01-02T10:00:00").isoformat() == "2026-01-02T10:00:00+00:00"
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()


def test_add_keeps_a_caller_supplied_time(tmp_path):
    """A backdated or corrected review keeps the time its author gave; add() stamps only an absent or None time."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    rec = RV.add(run, _rev(timestamp_utc="2026-01-02T10:00:00+02:00"), store=store)
    assert rec["timestamp_utc"] == "2026-01-02T10:00:00+02:00"
    assert RV.load(RID.run_key(run), store=store)[0]["timestamp_utc"] == "2026-01-02T10:00:00+02:00"
    later = RV.add(run, _rev(reviewed_level="4c", decision="lower", timestamp_utc="2026-01-01T09:00:00Z"), store=store)
    rep = RV.reported(run, store=store)
    assert rep.review_id.tolist() == [rec["review_id"]] and later["timestamp_utc"] == "2026-01-01T09:00:00Z"


def test_a_boundary_date_never_crashes_the_store():
    """utc() returns None (never raises) for a time that overflows on conversion to UTC; validate() refuses it."""
    assert RV.utc("0001-01-01T00:00:00+01:00") is None
    with pytest.raises(RV.ReviewError):
        RV.validate(_rev(run_key="k", timestamp_utc="0001-01-01T00:00:00+01:00"))



# --------------------------------------------------------------------------- the full ladder and its evidence
from peaky.assignment.levels import levelmap as LM  # noqa: E402

SETS = {"1": [["authentic_standard", "single_structure_formula"], ["authentic_standard", "introduced_compound"],
              ["authentic_standard", "orthogonal_property"]],
        "2a": [["reference_spectrum_own"], ["reference_spectrum_public"]], "2b": [["ms2_diagnostic"]],
        "3a": [["ms2_class_loss", "list_name"], ["exchange_count", "list_name"]], "3d": [["homologue_series"]]}
EXTRA = {"orthogonal_property": {"property": "retention time"}, "homologue_series": {"anchor": "C9H14O4"}}


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv(LM.ENV_OVERRIDE, raising=False)


def _cite(kind, ref="doi:10.0000/example"):
    return {"kind": kind, "ref": ref, **EXTRA.get(kind, {})}


@pytest.mark.parametrize("code,kinds", [(c, s) for c, sets in SETS.items() for s in sets])
def test_each_review_only_code_is_accepted_with_each_shipped_set(tmp_path, no_env, code, kinds):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    rec = RV.add(run, _rev(reviewed_level=code, evidence=[_cite(k) for k in kinds]), store=store)
    assert rec["evidence_kinds_sha256"] == LM.load().sha256 and "evidence_kinds_override" not in rec
    r = RV.reported(run, store=store).iloc[0]
    assert r.reported_level == code and r.level_source == "review" and not bool(r.stale)


@pytest.mark.parametrize("code", list(SETS))
def test_each_review_only_code_is_refused_without_its_evidence(tmp_path, no_env, code):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    full = [_cite(k) for k in SETS[code][0]]
    cases = {"no evidence": None, "empty list": [], "other alone": [_cite("other")],
             "unknown kind": [_cite("no_such_kind")] + full[1:],
             "missing kind": full[:-1] if len(full) > 1 else [_cite("list_name")],
             "missing ref": [dict(full[0], ref="")] + full[1:]}
    for what, ev in cases.items():
        rec = _rev(reviewed_level=code)
        if ev is not None:
            rec["evidence"] = ev
        with pytest.raises(RV.ReviewError) as e:
            RV.add(run, rec, store=store)
        assert f"reviewed_level {code}" in str(e.value) or "citation" in str(e.value), (what, str(e.value))
    with pytest.raises(RV.ReviewError, match="needs evidence covering one of its sets"):
        RV.add(run, _rev(reviewed_level=code, evidence=[_cite("other")]), store=store)
    assert RV.load(RID.run_key(run), store=store) == []


def test_a_refusal_names_the_code_its_sets_and_what_was_cited(tmp_path, no_env):
    run = _run(tmp_path)
    with pytest.raises(RV.ReviewError) as e:
        RV.add(run, _rev(reviewed_level="1", evidence=[_cite("authentic_standard")]), store=str(tmp_path / "s"))
    msg = str(e.value)
    assert "reviewed_level 1" in msg and "authentic_standard + single_structure_formula" in msg
    assert "cited: authentic_standard" in msg
    with pytest.raises(RV.ReviewError) as e:
        RV.add(run, _rev(reviewed_level="1", evidence=[{"kind": "authentic_standard", "ref": "x"},
                                                       {"kind": "orthogonal_property", "ref": "y"}]),
               store=str(tmp_path / "s"))
    assert "citation 2 (orthogonal_property) lacks 'property'" in str(e.value)


def test_an_emitted_code_takes_evidence_optionally_and_checks_it(tmp_path, no_env):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    a = RV.add(run, _rev(reviewed_level="3c"), store=store)
    assert "evidence" not in a and "evidence_kinds_sha256" not in a           # the table was not read for it
    b = RV.add(run, _rev(reviewed_level="3c", evidence=[_cite("list_name", "list:v1:123")]), store=store)
    r = RV.reported(run, store=store).iloc[0]
    assert r.review_id == b["review_id"] and r.review_evidence == "list_name[list:v1:123]"
    for bad in ([_cite("no_such_kind")], [{"kind": "list_name"}], [dict(_cite("list_name"), x="y")]):
        with pytest.raises(RV.ReviewError):
            RV.add(run, _rev(reviewed_level="3c", evidence=bad), store=store)


def test_reported_columns_for_a_row_lifted_to_level_1_and_for_an_unreviewed_row(tmp_path, no_env):
    run = _run(tmp_path)
    p = os.path.join(run, "tables", "evidence_levels.csv")
    lv = pd.read_csv(p, dtype=str)
    lv = pd.concat([lv, pd.DataFrame([dict(neutral_formula="C5H8O3", adduct="[M-H]-", evidence_level="4a",
                                           mz="115.04007", ion="C5H7O3-")])])
    lv.to_csv(p, index=False)
    store = str(tmp_path / "store")
    RV.add(run, _rev(reviewed_level="1", reviewer_id="reviewer-b",
                     evidence=[_cite("single_structure_formula", "enum:1"), _cite("authentic_standard", "std:7")]),
           store=store)
    rep = RV.reported(run, store=store)
    assert len(rep) == 1
    r = rep.iloc[0]
    assert (r.rule_level, r.reported_level, r.level_source) == ("4b", "1", "review")
    assert r.review_evidence == "authentic_standard[std:7] + single_structure_formula[enum:1]"
    assert (r.reviewer_kind, r.reviewer_id) == ("human", "reviewer-b")
    allr = RV.reported(run, store=store, all_rows=True)
    assert len(allr) == 2
    u = allr[allr.ion == "C5H7O3-"].iloc[0]
    assert (u.rule_level, u.reported_level, u.level_source, u.review_evidence) == ("4a", "4a", "rule", "")
    summ = RV.export(run, str(tmp_path / "exp"), store=store, all_rows=True)
    assert summ["n_applied"] == 1 and summ["evidence_kinds_sha256"] == LM.load().sha256
    log = pd.read_csv(tmp_path / "exp" / "review_log.csv", dtype=str, keep_default_na=False)
    assert {"level_source", "review_evidence", "reviewer_kind", "reviewer_id"} <= set(log.columns)
    assert sorted(log.level_source) == ["review", "rule"]


def test_a_run_without_reviews_reports_its_rule_levels(tmp_path, no_env):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    assert RV.reported(run, store=store).empty
    a = RV.reported(run, store=store, all_rows=True)
    assert a.reported_level.tolist() == a.rule_level.tolist() == ["4b"] and a.level_source.tolist() == ["rule"]


def test_a_changed_kinds_table_that_no_longer_admits_a_review_makes_it_stale(tmp_path, no_env):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    RV.add(run, _rev(reviewed_level="2a", evidence=[_cite("reference_spectrum_public", "lib:42")]), store=store)
    assert RV.reported(run, store=store).reported_level.tolist() == ["2a"]
    same_sets = tmp_path / "more.toml"                      # a table that still admits it: the review applies
    same_sets.write_text('[levels."2b"]\nadd_any_of = [["exchange_count"]]\n')
    r = RV.reported(run, store=store, kinds=LM.load(override=str(same_sets))).iloc[0]
    assert r.reported_level == "2a" and not bool(r.stale)
    narrower = tmp_path / "narrow.toml"
    narrower.write_text('[levels."2a"]\nany_of = [["reference_spectrum_own"]]\n')
    k = LM.load(override=str(narrower))
    r = RV.reported(run, store=store, kinds=k).iloc[0]
    assert bool(r.stale) and r.reported_level == "4b" and r.level_source == "rule"
    assert r.review_why == "stale (evidence kinds changed)"
    summ = RV.export(run, str(tmp_path / "exp"), store=store, kinds=k)
    assert summ["n_applied"] == 0


def test_an_override_used_at_add_is_recorded_by_path_not_text(tmp_path, no_env, monkeypatch):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    over = tmp_path / "study.toml"
    over.write_text('[kinds.retention_index]\nlabel = "retention index"\nshows = "A retention index agrees."\n'
                    'needs = ["ref"]\n[levels."1"]\nadd_any_of = [["authentic_standard", "retention_index"]]\n')
    monkeypatch.setenv(LM.ENV_OVERRIDE, str(over))
    rec = RV.add(run, _rev(reviewed_level="1", evidence=[_cite("authentic_standard"), _cite("retention_index")]),
                 store=store)
    assert rec["evidence_kinds_override"] == str(over)
    assert rec["evidence_kinds_sha256"] == LM.load().sha256 != LM.load(override={}).sha256
    stored = RV.load(RID.run_key(run), store=store)[0]
    assert "retention index agrees" not in json.dumps(stored)
    assert RV.reported(run, store=store).reported_level.tolist() == ["1"]
    monkeypatch.delenv(LM.ENV_OVERRIDE)                     # read without the study's table: no longer admitted
    r = RV.reported(run, store=store).iloc[0]
    assert bool(r.stale) and r.review_why == "stale (evidence kinds changed)"


def test_an_old_review_record_applies_as_before(tmp_path, no_env):
    """A record stored before evidence existed (no evidence, no evidence_kinds_sha256; an emitted code) applies
    exactly as before, under any kinds table."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    old = dict(_rev(), run_key=RID.run_key(run), review_id="old-1", supersedes=None,
               timestamp_utc="2026-01-01T00:00:00Z", status="accepted", evidence=["free text of an older answer"])
    os.makedirs(store, exist_ok=True)
    _append_raw(run, store, old)
    narrower = tmp_path / "narrow.toml"
    narrower.write_text('[levels."2a"]\nany_of = [["reference_spectrum_own"]]\n')
    for k in (None, LM.load(override=str(narrower))):
        r = RV.reported(run, store=store, kinds=k).iloc[0]
        assert (r.review_id, r.reported_level, bool(r.stale), r.level_source) == ("old-1", "3c", False, "review")
        assert r.review_why == "MS2 spectrum matches" and r.review_evidence == "free-form (1 item)"


# --------------------------------------------------------------------------- the CLI
def test_parse_evidence_flags():
    from peaky.lists.universe import cli as UC
    assert UC.parse_evidence("authentic_standard:std-7") == {"kind": "authentic_standard", "ref": "std-7"}
    assert UC.parse_evidence("list_name:L1:abc:note=see: table 2") == {"kind": "list_name", "ref": "L1:abc",
                                                                         "note": "see: table 2"}
    assert UC.parse_evidence("orthogonal_property:https://doi.org/10.0/x:property=retention time") == {
        "kind": "orthogonal_property", "ref": "https://doi.org/10.0/x", "property": "retention time"}
    for bad in ("authentic_standard", ":x", "list_name:x:note=a:note=b"):
        with pytest.raises(ValueError):
            UC.parse_evidence(bad)


def test_the_review_cli_round_trips_evidence_through_the_store(tmp_path, no_env, capsys):
    from peaky import cli
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    f = tmp_path / "review.json"
    rec = _rev(reviewed_level="1")
    rec["evidence"] = [_cite("authentic_standard", "std:7")]
    f.write_text(json.dumps(rec))
    ej = tmp_path / "ev.json"
    ej.write_text(json.dumps([{"kind": "orthogonal_property", "ref": "rt:1", "property": "retention time"}]))
    args = cli.build_parser().parse_args(["review", "add", run, "--file", str(f), "--review-store", store,
                                          "--evidence-json", str(ej),
                                          "--evidence", "single_structure_formula:enum:H2SO4:note=by enumeration"])
    args.func(args)
    assert "[review]" in capsys.readouterr().out
    stored = RV.load(RID.run_key(run), store=store)[0]
    assert [c["kind"] for c in stored["evidence"]] == ["authentic_standard", "orthogonal_property",
                                                       "single_structure_formula"]
    assert stored["evidence"][2] == {"kind": "single_structure_formula", "ref": "enum:H2SO4", "note": "by enumeration"}
    args = cli.build_parser().parse_args(["review", "show", run, "--review-store", store, "--all-rows"])
    args.func(args)
    out = capsys.readouterr().out
    assert "authentic_standard[std:7] + orthogonal_property[rt:1] + single_structure_formula[enum:H2SO4]" in out
    # refused without its evidence: a clear exit, nothing stored
    f.write_text(json.dumps(_rev(reviewed_level="3d")))
    args = cli.build_parser().parse_args(["review", "add", run, "--file", str(f), "--review-store", store])
    with pytest.raises(SystemExit) as e:
        args.func(args)
    assert "reviewed_level 3d" in str(e.value)
    # a store inside the run dir is still refused
    f.write_text(json.dumps(rec))
    args = cli.build_parser().parse_args(["review", "add", run, "--file", str(f), "--evidence",
                                          "introduced_compound:inj:1", "--review-store",
                                          os.path.join(run, "reviews")])
    with pytest.raises(SystemExit) as e:
        args.func(args)
    assert "inside the run dir" in str(e.value) and not os.path.exists(os.path.join(run, "reviews"))
    assert len(RV.load(RID.run_key(run), store=store)) == 1


def test_the_review_cli_takes_an_evidence_kinds_flag(tmp_path, no_env, monkeypatch):
    from peaky import cli
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    over = tmp_path / "study.toml"
    over.write_text('[levels."2b"]\nadd_any_of = [["exchange_count"]]\n')
    bad = tmp_path / "bad.toml"
    bad.write_text('[levels."3c"]\nany_of = [["list_name"]]\n')
    monkeypatch.setenv(LM.ENV_OVERRIDE, str(bad))                # the flag takes precedence over the environment
    f = tmp_path / "review.json"
    f.write_text(json.dumps(_rev(reviewed_level="2b", evidence=[_cite("exchange_count")])))
    args = cli.build_parser().parse_args(["review", "add", run, "--file", str(f), "--review-store", store,
                                          "--evidence-kinds", str(over)])
    args.func(args)
    stored = RV.load(RID.run_key(run), store=store)[0]
    assert stored["evidence_kinds_override"] == str(over)
    assert stored["evidence_kinds_sha256"] == LM.load(override=str(over)).sha256


# --------------------------------------------------------------------------- the answer schema
def _schema():
    return json.load(open(os.path.join(os.path.dirname(RV.__file__), "..", "data", "universe", "review.schema.json")))


def _check(sch, inst, root=None) -> list:
    """The subset of JSON Schema the answer schema uses (type, enum, required, properties, items, minItems,
    minLength, additionalProperties, allOf, if/then, anyOf, not, $ref to #/$defs): the errors of ``inst``. No
    validator dependency."""
    root = root if root is not None else sch
    if "$ref" in sch:
        sch = root["$defs"][sch["$ref"].split("/")[-1]]
    errs = []
    types = {"object": dict, "array": list, "string": str, "number": (int, float), "null": type(None)}
    t = sch.get("type")
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(isinstance(inst, types[x]) and not (x == "number" and isinstance(inst, bool)) for x in ts):
            return [f"type {ts}"]
    if "enum" in sch and inst not in sch["enum"]:
        errs.append(f"enum {inst!r}")
    if isinstance(inst, str) and len(inst) < sch.get("minLength", 0):
        errs.append("minLength")
    if isinstance(inst, list):
        if len(inst) < sch.get("minItems", 0):
            errs.append("minItems")
        for x in inst:
            errs += _check(sch.get("items", {}), x, root)
    if isinstance(inst, dict):
        errs += [f"required {k}" for k in sch.get("required", []) if k not in inst]
        props = sch.get("properties", {})
        for k, v in inst.items():
            if k in props:
                errs += _check(props[k], v, root)
            elif isinstance(sch.get("additionalProperties"), dict):
                errs += _check(sch["additionalProperties"], v, root)
    if "anyOf" in sch and not any(not _check(sub, inst, root) for sub in sch["anyOf"]):
        errs.append("anyOf")
    if "not" in sch and not _check(sch["not"], inst, root):
        errs.append("not")
    for sub in sch.get("allOf", []):
        if "if" in sub:
            if not _check(sub["if"], inst, root):
                errs += _check(sub.get("then", {}), inst, root)
        else:
            errs += _check(sub, inst, root)
    return errs


def test_the_answer_schema_takes_a_full_ladder_answer_and_keeps_old_ones():
    from peaky.assignment.levels import scale as SC
    sch = _schema()
    assert sch["properties"]["reviewed_level"]["enum"] == SC.LEVEL_ORDER
    gated = sch["allOf"][0]["if"]["properties"]["reviewed_level"]["enum"]
    assert gated == list(LM.REVIEW_ONLY)
    old = dict(_rev(), run_key="k")                                   # an answer as written before
    assert _check(sch, old) == []
    assert _check(sch, dict(old, evidence=[])) == []
    new = dict(old, reviewed_level="1", evidence=[_cite("authentic_standard"), _cite("orthogonal_property")])
    assert _check(sch, new) == []
    assert _check(sch, dict(new, evidence_kinds_sha256="0" * 64, evidence_kinds_override="study.toml")) == []
    assert _check(sch, dict(old, reviewed_level="3d"))                # no evidence: refused
    assert _check(sch, dict(old, reviewed_level="3d", evidence=[]))
    assert _check(sch, dict(old, reviewed_level="3d", evidence=[{"kind": "homologue_series"}]))   # no ref
    assert _check(sch, dict(old, reviewed_level="9z"))



# --------------------------------------------------------------------------- the fix round
def _broken_env(tmp_path, monkeypatch):
    bad = tmp_path / "broken.toml"
    bad.write_text("kinds = 5\n")
    monkeypatch.setenv(LM.ENV_OVERRIDE, str(bad))


def test_an_inadmissible_record_never_withdraws_a_good_review(tmp_path, no_env):
    """A hand-written record that can never apply (level 1 without evidence, a bucket, an integer level) names a good
    review in `supersedes`: the good review stays applied."""
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    good = RV.add(run, _rev(timestamp_utc="2026-01-01T00:00:00Z"), store=store)
    for i, lvl in enumerate(("1", "reagent", 1, None)):
        _append_raw(run, store, dict(good, review_id=f"bad-{i}", reviewed_level=lvl, supersedes=good["review_id"],
                                     timestamp_utc="2026-01-02T00:00:00Z"))
        r = RV.reported(run, store=store).iloc[0]
        assert (r.review_id, r.reported_level, bool(r.stale)) == (good["review_id"], "3c", False), lvl
    ok = RV.add(run, _rev(reviewed_level="2a", evidence=[_cite("reference_spectrum_own")], supersedes=good["review_id"],
                          timestamp_utc="2026-01-03T00:00:00Z"), store=store)
    r = RV.reported(run, store=store).iloc[0]                  # an admissible record does withdraw it
    assert (r.review_id, r.reported_level) == (ok["review_id"], "2a")


def test_an_inadmissible_record_reads_so_and_a_changed_table_reads_so(tmp_path, no_env):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    base = dict(_rev(), run_key=RID.run_key(run), supersedes=None, status="accepted")
    cases = {"1": "inadmissible record: reviewed_level 1 is assigned by no automatic rule",
             "reagent": "inadmissible record: reviewed_level 'reagent' is not a string code",
             "9z": "inadmissible record: reviewed_level '9z'", None: "inadmissible record: no reviewed_level"}
    os.makedirs(store, exist_ok=True)
    for i, (lvl, want) in enumerate(cases.items()):
        path = RV.store_file(RID.run_key(run), store)
        if os.path.exists(path):
            os.remove(path)
        rec = dict(base, review_id=f"h-{i}", timestamp_utc="2026-01-01T00:00:00Z")
        if lvl is None:
            rec.pop("reviewed_level")
        else:
            rec["reviewed_level"] = lvl
        _append_raw(run, store, rec)
        r = RV.reported(run, store=store).iloc[0]
        assert bool(r.stale) and r.reported_level == "4b" and r.level_source == "rule", lvl
        assert r.review_why.startswith(want), (lvl, r.review_why)
    # a level-1 record stamped with this very table but without its evidence: inadmissible, not "kinds changed"
    os.remove(RV.store_file(RID.run_key(run), store))
    _append_raw(run, store, dict(base, review_id="h-x", reviewed_level="1", timestamp_utc="2026-01-01T00:00:00Z",
                                 evidence_kinds_sha256=LM.load().sha256))
    assert RV.reported(run, store=store).iloc[0].review_why.startswith("inadmissible record")
    # stamped with another table's sha and no longer admitted: kinds changed
    os.remove(RV.store_file(RID.run_key(run), store))
    _append_raw(run, store, dict(base, review_id="h-y", reviewed_level="2a", timestamp_utc="2026-01-01T00:00:00Z",
                                 evidence=[_cite("reference_spectrum_public")], evidence_kinds_sha256="0" * 64))
    narrow = tmp_path / "narrow.toml"
    narrow.write_text('[levels."2a"]\nany_of = [["reference_spectrum_own"]]\n')
    r = RV.reported(run, store=store, kinds=str(narrow)).iloc[0]
    assert r.review_why == "stale (evidence kinds changed)"


def test_the_reviewed_level_must_be_a_string(tmp_path, no_env):
    run = _run(tmp_path)
    for lvl in (1, 3.0, ["1"]):
        with pytest.raises(RV.ReviewError, match="must be a string code"):
            RV.add(run, _rev(reviewed_level=lvl, evidence=[_cite("authentic_standard"),
                                                            _cite("single_structure_formula")]),
                   store=str(tmp_path / "s"))


def test_the_stamp_fields_are_set_by_add_only(tmp_path, no_env):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    a = RV.add(run, _rev(evidence_kinds_sha256="f" * 64, evidence_kinds_override="spoof.toml"), store=store)
    assert "evidence_kinds_sha256" not in a and "evidence_kinds_override" not in a
    b = RV.add(run, _rev(reviewed_level="2b", evidence=[_cite("ms2_diagnostic")], evidence_kinds_sha256="f" * 64,
                         evidence_kinds_override="spoof.toml"), store=store)
    assert b["evidence_kinds_sha256"] == LM.load().sha256 and "evidence_kinds_override" not in b
    stored = RV.load(RID.run_key(run), store=store)
    assert all(r.get("evidence_kinds_override") is None for r in stored)


@pytest.mark.parametrize("ev", [["a note", "another"], "free text", {"where": "lab book"}, [1, None], None, []])
def test_free_form_evidence_on_an_emitted_code_is_kept_as_given(tmp_path, no_env, ev):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    rec = RV.add(run, _rev(evidence=ev), store=store)
    assert RV.load(RID.run_key(run), store=store)[0]["evidence"] == ev and "evidence_kinds_sha256" not in rec
    r = RV.reported(run, store=store).iloc[0]
    n = len(ev) if isinstance(ev, list) else (0 if ev is None else 1)
    assert r.reported_level == "3c" and r.review_evidence == ("" if not n else
                                                              f"free-form ({n} item{'s' if n != 1 else ''})")


def test_mixed_evidence_checks_the_citations_only(tmp_path, no_env):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    RV.add(run, _rev(evidence=["lab book p. 4", _cite("list_name", "list:1")]), store=store)
    assert RV.reported(run, store=store).iloc[0].review_evidence == "list_name[list:1] + free-form (1 item)"
    with pytest.raises(RV.ReviewError, match="lacks 'ref'"):
        RV.add(run, _rev(evidence=["lab book p. 4", {"kind": "list_name"}]), store=store)
    with pytest.raises(RV.ReviewError):                      # a review-only code still needs citations
        RV.add(run, _rev(reviewed_level="2b", evidence=["diagnostic fragments seen"]), store=store)


def test_a_broken_override_breaks_only_what_needs_the_table(tmp_path, no_env, monkeypatch):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    _broken_env(tmp_path, monkeypatch)
    rec = RV.add(run, _rev(evidence=["free text"]), store=store)
    assert "evidence_kinds_sha256" not in rec
    assert RV.reported(run, store=store).reported_level.tolist() == ["3c"]
    summ = RV.export(run, str(tmp_path / "exp"), store=store)
    assert summ["evidence_kinds_sha256"] is None and "kinds must be a table" in summ["evidence_kinds_error"]
    assert summ["n_applied"] == 1
    with pytest.raises(RV.ReviewError, match="evidence kinds refused"):
        RV.add(run, _rev(reviewed_level="2b", evidence=[_cite("ms2_diagnostic")]), store=store)
    with pytest.raises(RV.ReviewError, match="evidence kinds refused"):
        RV.add(run, _rev(evidence=[_cite("list_name")]), store=store)
    monkeypatch.delenv(LM.ENV_OVERRIDE)
    RV.add(run, _rev(reviewed_level="2b", evidence=[_cite("ms2_diagnostic")],
                     timestamp_utc="2030-01-01T00:00:00Z"), store=store)
    _broken_env(tmp_path, monkeypatch)                        # now a review the export must judge needs the table
    with pytest.raises(RV.ReviewError, match="evidence kinds refused"):
        RV.export(run, str(tmp_path / "exp2"), store=store)


def test_the_review_cli_exits_cleanly_on_a_broken_override_and_bad_files(tmp_path, no_env, capsys):
    from peaky import cli
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    bad = tmp_path / "broken.toml"
    bad.write_text("levels = [1]\n")
    f = tmp_path / "review.json"
    f.write_text(json.dumps(_rev()))
    # a command that needs no table works with a broken flag
    for argv in (["review", "add", run, "--file", str(f)], ["review", "show", run]):
        args = cli.build_parser().parse_args(argv + ["--review-store", store, "--evidence-kinds", str(bad)])
        args.func(args)
    f.write_text(json.dumps(_rev(reviewed_level="2b", evidence=[_cite("ms2_diagnostic")])))
    args = cli.build_parser().parse_args(["review", "add", run, "--file", str(f), "--review-store", store,
                                          "--evidence-kinds", str(bad)])
    with pytest.raises(SystemExit) as e:
        args.func(args)
    assert isinstance(e.value.code, str) and "evidence kinds refused" in e.value.code
    f.write_text(json.dumps([_rev()]))                         # a list, not one review
    args = cli.build_parser().parse_args(["review", "add", run, "--file", str(f), "--review-store", store])
    with pytest.raises(SystemExit) as e:
        args.func(args)
    assert "expected one review" in e.value.code
    f.write_text(json.dumps(_rev(evidence="free text")))       # evidence not a list + --evidence: refused
    args = cli.build_parser().parse_args(["review", "add", run, "--file", str(f), "--review-store", store,
                                          "--evidence", "list_name:list:1"])
    with pytest.raises(SystemExit) as e:
        args.func(args)
    assert "not a list" in e.value.code
    assert len(RV.load(RID.run_key(run), store=store)) == 1


def test_duplicate_citations_are_stored_once(tmp_path, no_env):
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    c = _cite("authentic_standard", "std:7")
    rec = RV.add(run, _rev(reviewed_level="1", evidence=[c, _cite("single_structure_formula"), dict(c)]), store=store)
    assert rec["evidence"] == [c, _cite("single_structure_formula")]
    assert RV.load(RID.run_key(run), store=store)[0]["evidence"] == rec["evidence"]
    d = _cite("list_name", "list:1")                      # free-form items are kept as given, repeats included
    rec = RV.add(run, _rev(evidence=[d, "x", dict(d), "x"]), store=store)
    assert rec["evidence"] == [d, "x", "x"]


def test_all_rows_keeps_the_runs_row_order(tmp_path, no_env):
    run = _run(tmp_path)
    p = os.path.join(run, "tables", "evidence_levels.csv")
    first = pd.DataFrame([dict(neutral_formula="C5H8O3", adduct="[M-H]-", evidence_level="4a", mz="115.04007",
                               ion="C5H7O3-")])
    last = pd.DataFrame([dict(neutral_formula="C3H4O3", adduct="[M-H]-", evidence_level="4c", mz="87.00877",
                              ion="C3H3O3-")])
    pd.concat([first, pd.read_csv(p, dtype=str), last]).to_csv(p, index=False)
    store = str(tmp_path / "store")
    RV.add(run, _rev(), store=store)
    a = RV.reported(run, store=store, all_rows=True)
    assert a.ion.tolist() == ["C5H7O3-", "C10H15O4-", "C3H3O3-"]
    assert a.level_source.tolist() == ["rule", "review", "rule"]


def test_the_packet_carries_the_review_routes_requirements(tmp_path, no_env):
    run = _run(tmp_path)
    rows = [RV.row_key(_rev())]
    (p,) = RV.packet(run, rows, str(tmp_path / "pk"))
    pk = json.load(open(p))
    assert {"run_key", "row", "seen", "answer_schema"} <= set(pk)
    route = pk["review_route"]
    k = LM.load()
    assert route["evidence_kinds_sha256"] == k.sha256 and route["evidence_kinds_override"] is None
    assert set(route["review_only_codes"]) == {"1", "2a", "2b", "3a", "3d"}
    assert ["authentic_standard", "single_structure_formula"] in route["review_only_codes"]["1"]
    assert route["kinds"]["homologue_series"]["needs"] == ["ref", "anchor"]
    assert set(route["kinds"]["list_name"]) == {"label", "shows", "needs"}
    over = tmp_path / "study.toml"
    over.write_text('[levels."2b"]\nadd_any_of = [["exchange_count"]]\n')
    (p,) = RV.packet(run, rows, str(tmp_path / "pk2"), kinds=str(over))
    route = json.load(open(p))["review_route"]
    assert route["evidence_kinds_override"] == str(over) and ["exchange_count"] in route["review_only_codes"]["2b"]


def test_a_ref_may_hold_an_equals_sign_and_the_help_says_how():
    from peaky import cli
    from peaky.lists.universe import cli as UC
    assert UC.parse_evidence("reference_spectrum_public:https://lib.example.org/rec?id=42") == {
        "kind": "reference_spectrum_public", "ref": "https://lib.example.org/rec?id=42"}
    import argparse

    def sub(parser):
        return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    add = sub(sub(cli.build_parser()).choices["review"]).choices["add"]
    h = " ".join(next(a.help for a in add._actions if a.dest == "evidence").split())
    assert "A ref may hold ':' and '='" in h and "name=value" in h and "--evidence-json" in h


def test_the_answer_schema_agrees_with_the_code():
    sch = _schema()
    assert sch["title"] == "peaky row review" and "evidence-kinds table" in sch["description"]
    assert sch["properties"]["reviewed_level"]["type"] == "string"
    old = dict(_rev(), run_key="k")
    assert _check(sch, dict(old, reviewed_level=1))                    # an integer level: refused, as by the code
    for ev in (None, ["free text"], [1, None]):                         # free-form on an emitted code: accepted
        assert _check(sch, dict(old, evidence=ev)) == [], ev
    assert _check(sch, dict(old, evidence=[{"kind": "list_name"}]))     # a citation without its ref: refused
    assert _check(sch, dict(old, reviewed_level="2b", evidence=["free text"]))
    assert _check(sch, dict(old, reviewed_level="2b", evidence=None))
