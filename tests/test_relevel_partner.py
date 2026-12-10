"""`peaky relevel` and the run's partner (a --corroborate run dir its levels read).

A batch hands its levels the partner (assign_batch: `_corroborate_partners` -> `level_batch(partners=, same_air=,
axis_table=)`): a TOF's same-air partner calibrates the same-air cross fact and registers the axis span on the
partner's anchors; an Orbitrap-class partner gives other-source partners. A relevel that does not hand the levels the
same partner must say so: a stderr warning, the note in the relevel's batch_summary, and the run's own partner keys
never carried forward at the top level as if applied. A run without a partner relevels exactly as before.

A relevel re-attaches the recorded partner as the batch does (the same sources rebuilt by `_corroborate_partners`,
the levels handed partners / same_air / the run's tables/tof_axis.csv) and compares the rebuilt registration with the
run's record; a recorded partner that is gone refuses unless --without-partner; --partner names a moved one. The
re-attach tests stand the rebuild and the registration in with fakes (the synthetic run is Orbitrap-class): they
check what the relevel hands the levels and what it records, not the same-air science (tests/test_levels_sameair.py).

A synthetic finished batch (tests/test_tier_calibration_input.py `_run`); its summary is edited to record a partner.
"""
import json
import os
import re

import pandas as pd
import pytest

from peaky.assignment import calfile as CF

PARTNER_NAME = "partner-run_2026-01-01T000000Z"


def _finished(tmp_path, monkeypatch, name="run"):
    from tests.test_tier_calibration_input import _run as finished_batch
    run = tmp_path / name
    run.mkdir()
    finished_batch(run, monkeypatch, calibrated=True)
    return run


def _edit_summary(run, **ev_keys):
    p = run / "batch_summary.json"
    s = json.load(open(p))
    ev = dict(s.get("evidence_levels") or {})
    for k, v in ev_keys.items():
        if v is None and k.startswith("drop_"):
            ev.pop(k[5:], None)
        else:
            ev[k] = v
    s["evidence_levels"] = ev
    json.dump(s, open(p, "w"), indent=2)
    return s


def _same_air_record(name=PARTNER_NAME, n_used=2, last_after=272.4):
    return {"partner": name, "reagent": "NO3",
            "registered": {"partner": name, "n_anchors": 5, "n_used": n_used, "last_before": 250.0,
                           "last_after": last_after, "anchors": "C5H8O4 [M+Br]-; C6H10O4 [M+Br]-"}}


def _quiet(*a, **k):
    return None


def _levels(d):
    return pd.read_csv(os.path.join(str(d), "tables", "evidence_levels.csv"), dtype=str, keep_default_na=False)


# ---------------------------------------------------------------------------
# the record: which source the levels read
# ---------------------------------------------------------------------------
def test_recorded_partner_reads_the_summary_and_names_only_the_level_sources(tmp_path):
    srcs = [str(tmp_path / "votes_only.csv"), str(tmp_path / PARTNER_NAME)]
    summ = {"evidence_levels": {"cross_source": srcs, "n_corroborate": 3, "partners": {},
                                "same_air": _same_air_record()}}
    rp = CF.recorded_partner(str(tmp_path), summ)
    assert rp["sources"] == srcs and rp["level_sources"] == [srcs[1]]
    assert rp["from"] == "batch_summary evidence_levels.cross_source"
    # an Orbitrap-class partner that gave neutrals counts; one that gave none, beside no same-air, does not
    summ = {"evidence_levels": {"cross_source": srcs, "partners": {PARTNER_NAME: 4}, "same_air": None}}
    assert CF.recorded_partner(str(tmp_path), summ)["level_sources"] == [srcs[1]]
    summ = {"evidence_levels": {"cross_source": srcs, "partners": {PARTNER_NAME: 0}, "same_air": None}}
    assert CF.recorded_partner(str(tmp_path), summ) is None


def test_recorded_partner_none_without_sources_and_run_args_fallback(tmp_path):
    assert CF.recorded_partner(str(tmp_path), {"evidence_levels": {"cross_source": []}}) is None
    assert CF.recorded_partner(str(tmp_path), {}) is None
    # a summary without the key: the run's readable argument copy
    (tmp_path / "replay").mkdir()
    (tmp_path / "replay" / "run_args.json").write_text(json.dumps(
        {"fn": "peaky.pipeline.run_batch", "kwargs": {"corroborate": ["/x/" + PARTNER_NAME]}, "dropped": []}))
    rp = CF.recorded_partner(str(tmp_path), {"evidence_levels": {}})
    assert rp["level_sources"] == ["/x/" + PARTNER_NAME] and rp["from"] == "replay/run_args.json corroborate"
    # the summary's own (empty) key wins over the argument copy
    assert CF.recorded_partner(str(tmp_path), {"evidence_levels": {"cross_source": []}}) is None


def test_the_not_applied_text_names_only_what_the_run_recorded(tmp_path):
    """An Orbitrap-class run whose only partner gave other-source partners lost no same-air fact or registered
    span; a TOF run with a same-air partner lost no other-source partners; a record without either names all."""
    src = [str(tmp_path / PARTNER_NAME)]
    orbi = CF.recorded_partner(str(tmp_path), {"evidence_levels": {"cross_source": src, "partners": {PARTNER_NAME: 4},
                                                                   "same_air": None}})
    text = CF.partner_not_reattached(orbi, "not re-attached")["not_applied"]
    assert "other-source partners" in text and "same-air" not in text and "span" not in text
    assert "same-air" not in CF.partner_warning(orbi, "not re-attached")
    tof = CF.recorded_partner(str(tmp_path), {"evidence_levels": {"cross_source": src, "partners": {},
                                                                  "same_air": _same_air_record()}})
    text = CF.partner_not_reattached(tof, "not re-attached")["not_applied"]
    assert "same-air cross fact" in text and "span" in text and "other-source" not in text
    bare = {"sources": src, "level_sources": src, "from": "replay/run_args.json corroborate", "same_air": None,
            "partners": None}
    assert CF.partner_not_reattached(bare, "not re-attached")["not_applied"] == CF.PARTNER_NOT_APPLIED


def test_recorded_partner_matches_the_run_dir_a_source_resolves_to_and_never_names_a_ledger_csv(tmp_path):
    """The batch keys partners on the run dir a source resolves to (an out dir holding one run reads as that run);
    a ledger CSV feeds the merge vote only, also when the summary records no partner keys."""
    out = tmp_path / "out"
    run = out / PARTNER_NAME
    (run / "per_file").mkdir(parents=True)
    (run / "batch_summary.json").write_text(json.dumps({"reagent": "NO3"}))
    votes = tmp_path / "votes.csv"
    votes.write_text("neutral_formula\n")
    srcs = [str(votes), str(out)]
    rp = CF.recorded_partner(str(tmp_path), {"evidence_levels": {"cross_source": srcs, "partners": {},
                                                                 "same_air": _same_air_record()}})
    assert rp["level_sources"] == [str(out)] and rp["sources"] == srcs
    # no partners / same_air key (an older summary): every source that can be a run dir, a moved one included
    gone = str(tmp_path / "gone" / PARTNER_NAME)
    rp = CF.recorded_partner(str(tmp_path), {"evidence_levels": {"cross_source": [str(votes), gone]}})
    assert rp["level_sources"] == [gone]
    assert CF.recorded_partner(str(tmp_path), {"evidence_levels": {"cross_source": [str(votes)]}}) is None
    assert CF.recorded_partner(str(tmp_path), {"evidence_levels": {"cross_source": ["/moved/votes.csv"]}}) is None


# ---------------------------------------------------------------------------
# a run without a partner: nothing changes
# ---------------------------------------------------------------------------
def test_a_run_without_a_partner_relevels_as_before(tmp_path, monkeypatch, capsys):
    run = _finished(tmp_path, monkeypatch)
    s0 = json.load(open(run / "batch_summary.json"))
    capsys.readouterr()
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet)
    err = capsys.readouterr().err
    assert "partner" not in rec and "WARNING" not in err
    s1 = json.load(open(tmp_path / "rl" / "batch_summary.json"))
    ev0, ev1 = s0["evidence_levels"], s1["evidence_levels"]
    assert CF.PARTNER_AS_RUN_KEY not in ev1
    for k in CF.PARTNER_RECORD_KEYS:
        assert ev1.get(k) == ev0.get(k)
    man = json.load(open(tmp_path / "rl" / "run_manifest.json"))
    assert "partner" not in man["relevel"]


def test_a_vote_only_source_is_no_partner(tmp_path, monkeypatch, capsys):
    """A --corroborate ledger CSV (or a run dir that gave no neutral) fed the merge vote only: the levels read no
    partner, so the relevel writes no note and keeps the keys where they were."""
    run = _finished(tmp_path, monkeypatch)
    _edit_summary(run, cross_source=[str(tmp_path / "votes.csv")], n_corroborate=2, partners={}, same_air=None)
    capsys.readouterr()
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet)
    assert "partner" not in rec and "WARNING" not in capsys.readouterr().err
    ev = json.load(open(tmp_path / "rl" / "batch_summary.json"))["evidence_levels"]
    assert ev["cross_source"] == [str(tmp_path / "votes.csv")] and ev["n_corroborate"] == 2


# ---------------------------------------------------------------------------
# a run with a partner the relevel does not re-attach (--without-partner): the record tells the truth
# ---------------------------------------------------------------------------
def _partner_run(tmp_path, monkeypatch, partner_path):
    run = _finished(tmp_path, monkeypatch)
    _edit_summary(run, cross_source=[str(partner_path)], n_corroborate=7, partners={},
                  same_air=_same_air_record(), cross_set_strict={"on": True, "scope": "row"})
    return run


def _relevel_not_reattached(run, out, **kw):
    return CF.relevel_run(str(run), None, out_dir=str(out), log=_quiet, without_partner=True, **kw)


def test_a_partner_not_re_attached_is_warned_noted_and_its_old_block_moved(tmp_path, monkeypatch, capsys):
    partner = tmp_path / "gone" / PARTNER_NAME
    run = _partner_run(tmp_path, monkeypatch, partner)
    s0 = json.load(open(run / "batch_summary.json"))
    capsys.readouterr()
    rec = _relevel_not_reattached(run, tmp_path / "rl")
    err = [ln for ln in capsys.readouterr().err.splitlines() if "WARNING" in ln]
    assert len(err) == 1 and str(partner) in err[0] and "not applied" in err[0]
    note = rec["partner"]
    assert note["re_attached"] is False and note["recorded_partner"] == [str(partner)]
    assert note["recorded_in"] == "batch_summary evidence_levels.cross_source" and note["why"]
    ev = json.load(open(tmp_path / "rl" / "batch_summary.json"))["evidence_levels"]
    assert ev["same_air"] == note
    for k in ("cross_source", "partners"):
        assert k not in ev                                          # never carried as if applied
    # the merge-vote keys describe the vote whose tiers the dir keeps: they stay at the top level
    assert ev["n_corroborate"] == 7 and ev["cross_set_strict"] == s0["evidence_levels"]["cross_set_strict"]
    old = ev[CF.PARTNER_AS_RUN_KEY]
    assert old["same_air"] == s0["evidence_levels"]["same_air"]
    assert "n_corroborate" not in old and "cross_set_strict" not in old
    assert old["cross_source"] == [str(partner)] and old["note"] == CF.PARTNER_AS_RUN_NOTE
    assert json.load(open(tmp_path / "rl" / "batch_summary.json"))["relevel"]["partner"] == note
    assert json.load(open(tmp_path / "rl" / "run_manifest.json"))["relevel"]["partner"] == note


def test_a_relevel_dir_is_read_as_a_record_not_relevelled(tmp_path, monkeypatch):
    """A relevel copies the run's top-level files only (no per_file/, no series): its dir is no run dir to level
    again, but its summary is read again as the run's record -- `recorded_partner` reads partner_record_of_run,
    and `_evidence_levels_without_partner` moves the block only once."""
    partner = tmp_path / "gone" / PARTNER_NAME
    run = _partner_run(tmp_path, monkeypatch, partner)
    _relevel_not_reattached(run, tmp_path / "rl")
    assert not (tmp_path / "rl" / "per_file").exists()
    s1 = json.load(open(tmp_path / "rl" / "batch_summary.json"))
    rp = CF.recorded_partner(str(tmp_path / "rl"), s1)
    assert rp["level_sources"] == [str(partner)] and rp["same_air"] == _same_air_record()
    assert rp["from"] == f"batch_summary evidence_levels.{CF.PARTNER_AS_RUN_KEY}.cross_source"
    note = CF.partner_not_reattached(rp, "not re-attached")
    assert note["recorded_partner"] == [str(partner)]
    ev2 = CF._evidence_levels_without_partner(s1["evidence_levels"], note)
    assert ev2[CF.PARTNER_AS_RUN_KEY] == s1["evidence_levels"][CF.PARTNER_AS_RUN_KEY] and ev2["same_air"] == note
    assert ev2["n_corroborate"] == 7 and "cross_source" not in ev2


def test_the_note_changes_no_level(tmp_path, monkeypatch):
    """The note is a record only: the tables are those of the same relevel with no partner recorded."""
    partner = tmp_path / "gone" / PARTNER_NAME
    run = _partner_run(tmp_path, monkeypatch, partner)
    _relevel_not_reattached(run, tmp_path / "with_note")
    _edit_summary(run, cross_source=[], n_corroborate=0, partners={}, same_air=None, drop_cross_set_strict=None)
    CF.relevel_run(str(run), None, out_dir=str(tmp_path / "plain"), log=_quiet)
    pd.testing.assert_frame_equal(_levels(tmp_path / "with_note"), _levels(tmp_path / "plain"))
    assert (open(tmp_path / "with_note" / "merged_ledger.csv").read()
            == open(tmp_path / "plain" / "merged_ledger.csv").read())


def test_a_re_attach_puts_back_the_run_record_an_earlier_relevel_moved(tmp_path, monkeypatch):
    """A relevel without the partner moved the run's partner record (the record read again:
    test_a_relevel_dir_is_read_as_a_record_not_relevelled); a later re-attach puts it back beside the rebuilt
    partner."""
    partner = tmp_path / "gone" / PARTNER_NAME
    run = _partner_run(tmp_path, monkeypatch, partner)
    _relevel_not_reattached(run, tmp_path / "rl")
    s1 = json.load(open(tmp_path / "rl" / "batch_summary.json"))
    prec = {"sources": [str(partner)], "partners": {}, "same_air": None, "matches_run": True, "mismatch": {}}
    ev3 = CF._evidence_levels_reattached(s1["evidence_levels"], prec)
    assert CF.PARTNER_AS_RUN_KEY not in ev3 and ev3["n_corroborate"] == 7 and ev3["cross_source"] == [str(partner)]
    assert ev3["cross_set_strict"] == {"on": True, "scope": "row"}


# ---------------------------------------------------------------------------
# re-attach: the recorded partner rebuilt as the batch rebuilds it
# ---------------------------------------------------------------------------
class _SameAir:
    """Stands in for levels.sameair.SameAir (only what the relevel's record reads)."""

    def __init__(self, name=PARTNER_NAME, reagent="NO3"):
        self.name, self.reagent = name, reagent


def _partner_dir(tmp_path, where="partners", name=PARTNER_NAME):
    """A small synthetic partner run dir: what assign_batch._run_dir_of needs to call it a batch run dir."""
    d = tmp_path / where / name
    (d / "per_file").mkdir(parents=True)
    (d / "batch_summary.json").write_text(json.dumps({"reagent": "NO3", "evidence_levels": {}}))
    return d


#: a decimal pandas' default float parser reads one ulp off and round_trip reads exactly (the float_precision
#: example of the pandas IO docs): the probe table must reach the levels as written
ULP_SENSITIVE = "0.3066101993807095471566981359501369297504425048828125"


def _axis_table(run):
    (run / "tables" / "tof_axis.csv").write_text(
        f"mz_theory,offset_ppm,source\n96.96,0.12,reagent\n158.97,{ULP_SENSITIVE},reagent\n250.0,-0.31,reagent\n")
    return pd.DataFrame({"mz_theory": [96.96, 158.97, 250.0], "offset_ppm": [0.12, float(ULP_SENSITIVE), -0.31],
                         "source": ["reagent", "reagent", "reagent"]})


def _patch_rebuild(monkeypatch, *, registered, partners=None, counts=None, same_air=True):
    """assign_batch._corroborate_partners -> a fake same-air partner (the sources it was given are kept); the
    levels -> the real levels of the synthetic run, then the registration the fake partner gives, written where
    levels.source.attach_same_air writes it (the levels' summary mass_axis.tof_axis.registered), the source read as
    TOF-class (the synthetic run is Orbitrap-class)."""
    from peaky.assignment import evidence as EV
    from peaky.batch import assign_batch as AB
    seen = {"sources": [], "levels": []}

    def rebuild(sources, *, log=print):
        seen["sources"].append(list(sources))
        return dict(partners or {}), dict(counts or {}), (_SameAir() if same_air else None)

    real = EV.level_source

    def levels(src, partners=None, same_air=None, axis_table=None, axis_fallback=True):
        seen["levels"].append({"partners": partners, "same_air": same_air, "axis_table": axis_table,
                               "axis_fallback": axis_fallback, "summary": src.inputs.summary})
        lv = real(src)
        if same_air is not None:
            ma = src.inputs.summary.setdefault("mass_axis", {})
            ma["tof_axis"] = dict(ma.get("tof_axis") or {}, registered=dict(registered))
            src.instrument = lambda: ("tof", 9000.0)
        return lv

    monkeypatch.setattr(AB, "_corroborate_partners", rebuild)
    monkeypatch.setattr(EV, "level_source", levels)
    return seen


def test_a_recorded_partner_that_is_missing_refuses(tmp_path, monkeypatch):
    partner = tmp_path / "gone" / PARTNER_NAME
    run = _partner_run(tmp_path, monkeypatch, partner)
    with pytest.raises(CF.CalibrationError) as e:
        CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet)
    msg = str(e.value)
    assert str(partner) in msg and CF.PARTNER_FLAG in msg and CF.WITHOUT_PARTNER_FLAG in msg
    assert not (tmp_path / "rl").exists()                           # refused before anything is written


def test_partner_and_without_partner_exclude_each_other(tmp_path, monkeypatch):
    run = _partner_run(tmp_path, monkeypatch, tmp_path / "gone" / PARTNER_NAME)
    with pytest.raises(CF.CalibrationError, match="exclude each other"):
        CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet,
                       partner=[str(_partner_dir(tmp_path))], without_partner=True)
    with pytest.raises(CF.CalibrationError, match="not a batch run dir"):
        CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet,
                       partner=[str(tmp_path / "nowhere")])


def test_only_an_absent_partner_or_a_dir_without_a_run_refuses(tmp_path):
    """An out dir holding the one partner run resolves to it; a vote-only ledger CSV that exists is never refused;
    an absent source and a dir that holds no run are."""
    votes = tmp_path / "votes.csv"
    votes.write_text("neutral_formula\n")
    out = tmp_path / "out"
    _partner_dir(tmp_path, where="out")

    def plan(srcs, sa_name=PARTNER_NAME):
        return CF.partner_plan(str(tmp_path), {"evidence_levels": {
            "cross_source": srcs, "partners": {}, "same_air": _same_air_record(name=sa_name)}})

    p = plan([str(votes), str(out)])
    assert p["how"] == "recorded" and p["sources"] == [str(votes), str(out)]
    # names that match no source: the sources that can be run dirs (none here), else every source -- the CSV exists
    assert plan([str(votes)], sa_name="another-run")["how"] == "recorded"
    with pytest.raises(CF.CalibrationError, match="not a batch run dir here"):
        plan([str(votes), str(tmp_path / "gone" / PARTNER_NAME)])
    (tmp_path / "empty" / PARTNER_NAME).mkdir(parents=True)
    with pytest.raises(CF.CalibrationError, match="not a batch run dir here"):
        plan([str(tmp_path / "empty" / PARTNER_NAME)])


def test_a_dir_without_a_summary_is_refused_as_such_before_the_partner(tmp_path):
    (tmp_path / "replay").mkdir()
    (tmp_path / "replay" / "run_args.json").write_text(json.dumps(
        {"kwargs": {"corroborate": [str(tmp_path / "gone" / PARTNER_NAME)]}}))
    with pytest.raises(CF.CalibrationError, match="no batch_summary.json"):
        CF.relevel_run(str(tmp_path), None, out_dir=str(tmp_path / "rl"), log=_quiet)


def test_a_present_partner_is_re_attached_and_its_registration_compared(tmp_path, monkeypatch, capsys):
    partner = _partner_dir(tmp_path)
    run = _partner_run(tmp_path, monkeypatch, partner)
    table = _axis_table(run)
    s0 = json.load(open(run / "batch_summary.json"))
    reg = _same_air_record()["registered"]
    seen = _patch_rebuild(monkeypatch, registered=reg)
    capsys.readouterr()
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet)
    assert "WARNING" not in capsys.readouterr().err
    # rebuilt from the recorded sources, exactly as recorded; the levels got the partner and the run's probe table
    assert seen["sources"] == [[str(partner)]]
    lv = seen["levels"][0]
    assert isinstance(lv["same_air"], _SameAir) and lv["partners"] is None
    assert lv["axis_fallback"] is False                             # the run's table or none, as the batch had
    pd.testing.assert_frame_equal(lv["axis_table"], table, check_exact=True)
    # the fixture can tell an inexact read where pandas' default CSV parser is not round-trip: before pandas 3.1 it
    # reads the written table one ulp off, so the exact match above proves the relevel's exact read; from pandas 3.1
    # the default parser is exact and the exact match above is the whole check
    if tuple(int(x) for x in re.match(r"(\d+)\.(\d+)", pd.__version__).groups()) < (3, 1):
        assert pd.read_csv(run / "tables" / "tof_axis.csv")["offset_ppm"][1] != table["offset_ppm"][1]
    p = rec["partner"]
    assert p["re_attached"] is True and p["how"] == "recorded" and p["sources"] == [str(partner)]
    assert p["same_air"] == {"partner": PARTNER_NAME, "reagent": "NO3", "registered": reg}
    assert p["matches_run"] is True and p["mismatch"] == {}
    assert p["axis_table"] == os.path.join(str(run), "tables", "tof_axis.csv")
    s1 = json.load(open(tmp_path / "rl" / "batch_summary.json"))
    ev = s1["evidence_levels"]
    assert ev["cross_source"] == [str(partner)] and ev["partners"] == {} and ev["n_corroborate"] == 7
    assert ev["same_air"]["re_attached"] is True and ev["same_air"]["registered"] == reg
    assert ev["same_air"]["run_record"] == _same_air_record() and CF.PARTNER_SOURCES_KEY not in ev
    assert ev["cross_set_strict"] == s0["evidence_levels"]["cross_set_strict"]
    assert CF.PARTNER_AS_RUN_KEY not in ev
    # the registration lived in the levels' private copy of the summary: the written axis is the run's
    assert s1.get("mass_axis") == s0.get("mass_axis")
    assert lv["summary"] is not None and (lv["summary"].get("mass_axis") or {}).get("tof_axis", {}).get("registered")
    assert json.load(open(tmp_path / "rl" / "run_manifest.json"))["relevel"]["partner"]["re_attached"] is True


def test_a_mixed_source_list_is_rebuilt_whole_in_the_run_order(tmp_path, monkeypatch):
    """The batch rebuilt the partner from every --corroborate source in its order (a vote-only ledger CSV first
    included): the relevel hands the rebuild the run's whole list, not only the level sources."""
    partner = _partner_dir(tmp_path)
    votes = tmp_path / "votes.csv"
    votes.write_text("neutral_formula\n")
    run = _finished(tmp_path, monkeypatch)
    _edit_summary(run, cross_source=[str(votes), str(partner)], n_corroborate=7, partners={},
                  same_air=_same_air_record())
    _axis_table(run)
    seen = _patch_rebuild(monkeypatch, registered=_same_air_record()["registered"])
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet)
    assert seen["sources"] == [[str(votes), str(partner)]]
    assert rec["partner"]["recorded_partner"] == [str(partner)] and rec["partner"]["matches_run"] is True
    ev = json.load(open(tmp_path / "rl" / "batch_summary.json"))["evidence_levels"]
    assert ev["cross_source"] == [str(votes), str(partner)]


def test_a_partner_count_that_differs_from_the_run_is_recorded(tmp_path, monkeypatch, capsys):
    """An Orbitrap-class partner: the run recorded 4 neutrals with an other-source partner, the rebuild gives 3."""
    partner = _partner_dir(tmp_path)
    run = _finished(tmp_path, monkeypatch)
    _edit_summary(run, cross_source=[str(partner)], n_corroborate=7, partners={PARTNER_NAME: 4}, same_air=None)
    parts = {"C5H8O4": {"route": [f"{PARTNER_NAME} C5H8O4 [M+NO3]- route"]}}
    seen = _patch_rebuild(monkeypatch, registered={}, partners=parts, counts={PARTNER_NAME: 3}, same_air=False)
    capsys.readouterr()
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet)
    assert seen["levels"][0]["partners"] == parts and seen["levels"][0]["same_air"] is None
    err = [ln for ln in capsys.readouterr().err.splitlines() if "WARNING" in ln]
    assert len(err) == 1 and f"partners.{PARTNER_NAME}" in err[0]
    p = rec["partner"]
    assert p["re_attached"] is True and p["matches_run"] is False
    assert p["mismatch"] == {f"partners.{PARTNER_NAME}": {"run": 4, "relevel": 3}}
    assert p["axis_table"] is None                                  # no same-air partner: the probe table not read
    ev = json.load(open(tmp_path / "rl" / "batch_summary.json"))["evidence_levels"]
    assert ev["partners"] == {PARTNER_NAME: 3} and ev["same_air"] is None


def test_a_registration_that_differs_from_the_run_is_warned_and_recorded(tmp_path, monkeypatch, capsys):
    partner = _partner_dir(tmp_path)
    run = _partner_run(tmp_path, monkeypatch, partner)
    _axis_table(run)
    reg = dict(_same_air_record()["registered"], n_used=3, last_after=280.5)
    _patch_rebuild(monkeypatch, registered=reg)
    capsys.readouterr()
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet)
    err = [ln for ln in capsys.readouterr().err.splitlines() if "WARNING" in ln]
    assert len(err) == 1 and "n_used" in err[0] and "last_after" in err[0]
    m = rec["partner"]["mismatch"]
    assert m == {"same_air.registered.n_used": {"run": 2, "relevel": 3},
                 "same_air.registered.last_after": {"run": 272.4, "relevel": 280.5}}
    assert rec["partner"]["matches_run"] is False
    ev = json.load(open(tmp_path / "rl" / "batch_summary.json"))["evidence_levels"]
    assert ev["same_air"]["mismatch"] == m and ev["same_air"]["matches_run"] is False


def test_a_later_re_attach_compares_with_and_keeps_the_run_record(tmp_path):
    """The run's own same-air record is kept as same_air.run_record on a re-attach: a relevel of that dir compares
    with the run's record, not with the first relevel's, and keeps it."""
    p = str(tmp_path / PARTNER_NAME)
    run_sa = _same_air_record()
    ev = {"cross_source": [p], "n_corroborate": 7, "partners": {}, "same_air": run_sa}
    first = _same_air_record(n_used=3, last_after=280.5)
    m1 = CF._partner_mismatch(CF.recorded_partner(str(tmp_path), {"evidence_levels": ev}), first, {})
    assert set(m1) == {"same_air.registered.n_used", "same_air.registered.last_after"}
    prec = {"how": "recorded", "sources": [p], "partners": {}, "same_air": first, "matches_run": False,
            "mismatch": m1}
    ev1 = CF._evidence_levels_reattached(ev, prec)
    assert ev1["same_air"]["run_record"] == run_sa and ev1["same_air"]["registered"] == first["registered"]
    rp = CF.recorded_partner(str(tmp_path), {"evidence_levels": ev1})
    assert CF._partner_mismatch(rp, run_sa, {}) == {}                # the run's record, not the first relevel's
    assert set(CF._partner_mismatch(rp, first, {})) == set(m1)
    ev2 = CF._evidence_levels_reattached(ev1, dict(prec, same_air=run_sa, matches_run=True, mismatch={}))
    assert ev2["same_air"]["run_record"] == run_sa and ev2["cross_source"] == [p]


def test_a_rebuild_that_gives_the_levels_nothing_is_noted_not_claimed(tmp_path, monkeypatch, capsys):
    partner = _partner_dir(tmp_path)
    run = _partner_run(tmp_path, monkeypatch, partner)
    _patch_rebuild(monkeypatch, registered={}, same_air=False)
    capsys.readouterr()
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet)
    assert sum("WARNING" in ln for ln in capsys.readouterr().err.splitlines()) == 1
    p = rec["partner"]
    assert p["re_attached"] is False and p["why"] == CF.PARTNER_WHY_GAVE_NOTHING
    assert "same_air" in p["mismatch"]
    ev = json.load(open(tmp_path / "rl" / "batch_summary.json"))["evidence_levels"]
    assert ev["same_air"]["re_attached"] is False and "cross_source" not in ev


def test_the_partner_flag_on_a_run_without_a_partner_says_so(tmp_path, monkeypatch, capsys):
    """--partner on a run whose levels read no partner: one stderr line that the relevel adds one; a partner that
    then gives nothing is said to give nothing, never that the run's levels read it."""
    run = _finished(tmp_path, monkeypatch)
    _axis_table(run)
    s0 = json.load(open(run / "batch_summary.json"))
    moved = _partner_dir(tmp_path, where="moved")
    _patch_rebuild(monkeypatch, registered=_same_air_record()["registered"])
    capsys.readouterr()
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl"), log=_quiet, partner=[str(moved)])
    err = [ln for ln in capsys.readouterr().err.splitlines() if "WARNING" in ln]
    assert len(err) == 1 and "read no partner; this relevel adds one" in err[0] and str(moved) in err[0]
    assert rec["partner"]["re_attached"] is True and rec["partner"]["matches_run"] is None
    _patch_rebuild(monkeypatch, registered={}, same_air=False)
    rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / "rl2"), log=_quiet, partner=[str(moved)])
    err = [ln for ln in capsys.readouterr().err.splitlines() if "WARNING" in ln]
    assert len(err) == 1 and "read no partner either" in err[0] and "the run's levels read the partner" not in err[0]
    assert rec["partner"]["re_attached"] is False and rec["partner"]["recorded_partner"] is None
    ev0, ev1 = s0["evidence_levels"], json.load(open(tmp_path / "rl2" / "batch_summary.json"))["evidence_levels"]
    assert CF.PARTNER_AS_RUN_KEY not in ev1
    for k in CF.PARTNER_RECORD_KEYS:
        assert ev1.get(k) == ev0.get(k)


def test_the_partner_flag_replaces_a_moved_partner(tmp_path, monkeypatch):
    """The recorded path is gone; --partner names where the run dir is now (the CLI, and its --corroborate
    spelling)."""
    from peaky import cli
    run = _partner_run(tmp_path, monkeypatch, tmp_path / "gone" / PARTNER_NAME)
    _axis_table(run)
    moved = _partner_dir(tmp_path, where="moved")
    seen = _patch_rebuild(monkeypatch, registered=_same_air_record()["registered"])
    for i, flag in enumerate(("--partner", "--corroborate")):
        out = tmp_path / f"rl{i}"
        cli.main(["relevel", str(run), "--out", str(out), flag, str(moved)])
        assert seen["sources"][-1] == [str(moved)]
        p = json.load(open(out / "batch_summary.json"))["relevel"]["partner"]
        assert p["re_attached"] is True and p["how"] == CF.PARTNER_FLAG and p["sources"] == [str(moved)]
        assert p["recorded_partner"] == [str(tmp_path / "gone" / PARTNER_NAME)] and p["matches_run"] is True
        # the run's vote record stays the run's; the run dirs the levels read are recorded beside it
        ev = json.load(open(out / "batch_summary.json"))["evidence_levels"]
        assert ev["cross_source"] == [str(tmp_path / "gone" / PARTNER_NAME)]
        assert ev[CF.PARTNER_SOURCES_KEY] == [str(moved)]


def test_the_cli_refuses_a_missing_partner_and_takes_without_partner(tmp_path, monkeypatch):
    from peaky import cli
    run = _partner_run(tmp_path, monkeypatch, tmp_path / "gone" / PARTNER_NAME)
    with pytest.raises(SystemExit) as e:
        cli.main(["relevel", str(run), "--out", str(tmp_path / "rl")])
    assert CF.WITHOUT_PARTNER_FLAG in str(e.value.code)
    cli.main(["relevel", str(run), "--out", str(tmp_path / "rl"), "--without-partner"])
    p = json.load(open(tmp_path / "rl" / "batch_summary.json"))["evidence_levels"]["same_air"]
    assert p["re_attached"] is False and p["why"] == CF.PARTNER_WHY_WITHOUT
    with pytest.raises(SystemExit) as e:
        cli.main(["relevel", str(run), "--out", str(tmp_path / "rn"), "--names-only", "--without-partner"])
    assert "re-derives no level" in str(e.value.code)


# ---------------------------------------------------------------------------
# the real registration on the run's written probe table (the TOF fixtures of tests/test_levels_sameair.py)
# ---------------------------------------------------------------------------
def _tof_source_and_partner():
    """A fresh TOF-class source whose reference axis ends below its [M+NO3]- pairs, its same-air partner and the
    probe table (tests/test_levels_sameair.py, test_registration_refits_the_source_axis_with_the_partner_anchors);
    the probe offsets carry every digit a written float can."""
    import numpy as np

    from peaky.assignment import evidence as EV
    from peaky.assignment.levels import sameair as SA
    from peaky.assignment.levels import source as SRC
    from peaky.batch import tofaxis as TA
    from tests.test_levels_sameair import ACIDS, _ledgers, _ts, _walks
    from tests.test_levels_tof import TOF, _summary
    neu = ACIDS[4:]
    own = _walks(neu, seed=31)
    me_ts = _ts(neu, ["[M+NO3]-"], seed=32, own=own, mz_ppm=0.4)
    levels = pd.DataFrame(dict(neutral_formula=neu, adduct="[M+Br]-", evidence_level="4b"))
    partner = SA.SameAir.from_frames("bromide run", "Br", _ts(neu, ["[M+Br]-"], seed=33, own=own), levels=levels)
    rng = np.random.default_rng(34)
    table = pd.DataFrame(dict(mz_theory=np.linspace(80, 200, 8), offset_ppm=0.4 + rng.normal(0, 0.05, 8),
                              sigma_ppm=0.5, occurrence=1.0, height=1.0, found=True, source="reagent"))
    s = _summary(TOF)
    s["mass_axis"] = {"tof_axis": {"fitted": True, **TA.fit_from_table(table)[0].as_dict()}}
    src = EV.source_from_frames(_ledgers([(n, "[M+NO3]-") for n in neu], ppm=0.4),
                                run_inputs=SRC.RunInputs(summary=s, ts=me_ts), mode="run")
    return src, partner, table, len(neu)


def test_the_written_probe_table_registers_as_the_batch_frame_did(tmp_path):
    """The relevel reads the run's tables/tof_axis.csv (`_run_axis_table`, round_trip) where the batch had the frame
    in memory: the registration and the refitted axis are the same."""
    from peaky.assignment import evidence as EV
    src_mem, partner, table, n = _tof_source_and_partner()
    (tmp_path / "tables").mkdir()
    table.to_csv(tmp_path / "tables" / "tof_axis.csv", index=False)
    read, path = CF._run_axis_table(str(tmp_path))
    assert path == os.path.join(str(tmp_path), "tables", "tof_axis.csv")
    EV.level_source(src_mem, same_air=partner, axis_table=table)
    src_csv, partner2, _t, _n = _tof_source_and_partner()
    EV.level_source(src_csv, same_air=partner2, axis_table=read, axis_fallback=False)
    a, b = src_mem.summary["mass_axis"]["tof_axis"], src_csv.summary["mass_axis"]["tof_axis"]
    assert a["registered"]["n_used"] == n and a == b


def test_without_the_fallback_the_levels_never_look_in_the_run_dir(tmp_path):
    """A run that wrote no tables/tof_axis.csv: the batch registered on no table (its frame source had no dir), so
    the relevel turns the levels' own look in the run dir off; with the look on, a table there would register."""
    from peaky.assignment import evidence as EV
    src, partner, table, _n = _tof_source_and_partner()
    (tmp_path / "tables").mkdir()
    table.to_csv(tmp_path / "tables" / "mass_axis.csv", index=False)
    src.path = str(tmp_path)
    EV.level_source(src, same_air=partner, axis_fallback=False)
    assert "registered" not in src.summary["mass_axis"]["tof_axis"]
    src2, partner2, _t, _n = _tof_source_and_partner()
    src2.path = str(tmp_path)
    EV.level_source(src2, same_air=partner2)
    assert src2.summary["mass_axis"]["tof_axis"]["registered"]["n_used"] > 0
