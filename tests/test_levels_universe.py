"""3c by name through the decision and the record,
on the hand-built sources of test_levels_decide. Invented source ids and compound names."""
import pandas as pd

from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import lists as LS
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import universe as UV
from tests.test_levels_decide import ACID, NITROPHENOL, _level, _one, _prepared
from tests.universe_fixtures import uv_count_only, uv_incomplete, uv_many, uv_named, uv_r2, with_universe

NOFACT = dict(committed_matched="", committed_matched_lines="")


# --------------------------------------------------------------------------- 3c by name on a pinned split
def test_t_l1a_pinned_no_fact_lifting_is_3c_on_4b(monkeypatch):
    with_universe(monkeypatch, uv_named({"C10H16O4": "test acid"}))
    r = _one(dict(ACID, **NOFACT))
    assert r.evidence_level == "3c" and r.claim == "identified"
    assert r.rung_facts == "3c: single named compound" and r.rung_base == "4b"
    assert r.fact_kind == "" and r.fact_family == "" and r.evidence.startswith(SC.LEVEL_TEXT_3C_ON_4B)
    assert r.would_lift.startswith(DC.ORBI_4A_LIFT) and r.universe_name == "test acid"
    assert r.rule_3c_why.startswith("single named compound: test acid")


def test_t_l1b_pinned_with_a_fact_lifting_is_3c_on_4a(monkeypatch):
    with_universe(monkeypatch, uv_named({"C10H16O4": "test acid"}))
    r = _one(ACID)
    assert r.evidence_level == "3c" and r.rung_facts == "4a: own isotope line | 3c: single named compound"
    assert r.rung_base == "4a" and r.fact_family == "ion"


def test_t_l1f_a_formula_with_two_compounds_keeps_its_4a_and_lists_both(monkeypatch):
    with_universe(monkeypatch, uv_many("C10H16O4", 2))
    r = _one(ACID)
    assert r.evidence_level == "4a" and r.universe_n == 2 and not r.universe_lift
    assert r.universe_candidates == "isomer 0 (s_lift) | isomer 1 (s_lift)"
    assert r.rule_3c_why == "2 compounds for this formula"


PRE_UNIVERSE_3C = ("3c needs a NAMED context-list entry", "3c needs a named context-list entry",
                   DC.LIFT_3C_NEEDS_FACT, DC.LIFT_3C_CITABLE)


def _no_pre_universe_3c_text(r):
    assert not any(t in r.would_lift for t in PRE_UNIVERSE_3C), r.would_lift
    assert not any(t.startswith(NM._LEGACY_TAG_PREFIXES) for t in r.tags.split(" | ")), r.tags
    assert not set(NM._LEGACY_TAG_KINDS) & set(r.tag_kinds.split("|")), r.tag_kinds


def test_t_l1_unchanged_rows_keep_the_decisions_bytes_but_not_its_pre_universe_3c_texts(monkeypatch):
    """A row whose level the rule leaves alone keeps evidence / rungs / facts / tags as the decision wrote them; the
    would_lift that explained the PRE-universe 3c ('3c needs a NAMED context-list entry ...') says the rule's own."""
    base = _one(ACID)                                       # no universe: 4a
    assert base.evidence_level == "4a" and base.would_lift.startswith(NM.would_lift_3c(None, False))
    _no_pre_universe_3c_text(base)
    with_universe(monkeypatch, uv_many("C10H16O4", 3))
    r = _one(ACID)
    for c in ("evidence_level", "evidence", "tags", "tag_kinds", "rung_facts", "fact_kind"):
        assert r[c] == base[c], c
    assert r.would_lift.startswith("3c needs exactly one compound for the formula, named by a lifting source: "
                                   "3 compounds for this formula")
    assert r.would_lift.endswith("; " + DC.LIFT_SPLIT_FACT)          # the decision's other segments kept
    _no_pre_universe_3c_text(r)


def test_t_l1_a_4b_with_a_listed_name_reads_the_universe_rule_not_a_missing_fact(monkeypatch):
    """A pinned 4b whose formula a list names: under the universe rule a positive fact gives 4a, not 3c (3c needs
    exactly one named compound) -- its would_lift and tags no longer say '3c needs a positive fact beside the named
    entry' or 'listed candidate (not 3c: no positive fact ...)'. The registry names it with a citation (_cited), so
    the decision wrote both pre-universe texts and the rule must replace them."""
    from tests.test_levels_decide import _cited
    lists = _cited(monkeypatch)
    with_universe(monkeypatch, uv_many("C6H5NO3", 2))
    r = _one(dict(NITROPHENOL, **NOFACT), lists=lists)
    assert r.named_list == "registry:nitroaromatic = nitrophenol"
    assert r.evidence_level == "4b" and r.rule_3c_why == "2 compounds for this formula"
    assert r.would_lift == DC.ORBI_4A_LIFT + "; 3c needs exactly one compound for the formula, named by a lifting " \
                                             "source: 2 compounds for this formula (candidates: isomer 0 (s_lift) | " \
                                             "isomer 1 (s_lift))"
    _no_pre_universe_3c_text(r)


def _quoted_tags(ev: str) -> str:
    """The tags an evidence cell quotes (its ' · tags: ' segment, up to a ' · universe: ' segment)."""
    return ev.split(" · tags: ", 1)[1].split(" · universe: ", 1)[0]


def test_a_cited_4b_quotes_no_listed_candidate_tag_in_its_evidence(monkeypatch):
    """The evidence cell quotes the decision's tags: on a row the rule decides, the legacy 'listed candidate (not 3c:
    no positive fact ...)' line goes from it as from the tags column."""
    from tests.test_levels_decide import _cited
    lists = _cited(monkeypatch)
    with_universe(monkeypatch, uv_many("C6H5NO3", 2))
    r = _one(dict(NITROPHENOL, **NOFACT), lists=lists)
    assert r.evidence_level == "4b"
    assert DC.NAMED_NO_FACT_TAG not in r.evidence and _quoted_tags(r.evidence) == (r.tags or "none")


def test_a_3c_on_4b_quotes_no_listed_candidate_tag_in_its_evidence(monkeypatch):
    from tests.test_levels_decide import _cited
    lists = _cited(monkeypatch)                                   # one compound, named by a lifting source
    r = _one(dict(NITROPHENOL, **NOFACT), lists=lists)
    assert r.evidence_level == "3c" and r.rung_base == "4b"
    assert DC.NAMED_NO_FACT_TAG not in r.evidence and "not 3c" not in r.evidence


def test_a_named_list_not_used_line_goes_from_a_decided_rows_evidence_and_stays_where_true():
    """'named list (not used: ion not established)' on a pinned 4a the rule decides is untrue: it goes from the
    evidence's quoted tags as from the tags column; on a split-open row (not decided) it is true and stays."""
    nl = "named list (not used: ion not established): reflist:x = test acid"
    row = dict(neutral_formula="C10H16O4", adduct="[M-H]-", evidence_level="4a", split_pinned=True,
               positive_fact="ion: own in-band isotope line(s) 13C (C of the neutral)", would_lift="w",
               evidence=f"4a (ion confirmed by a measured line, split by exclusion) · named list: reflist:x = test acid"
                        f" · tags: {nl} | other tag", tags=f"{nl} | other tag", tag_kinds="named list, not 3c|other",
               rung_facts="4a: own isotope line", claim="neutral")
    out = NM.apply(pd.DataFrame([row]), uv_many("C10H16O4", 2)).iloc[0]
    assert out.evidence_level == "4a" and out.tags == "other tag" and out.tag_kinds == "other"
    assert out.evidence == row["evidence"].replace(f"{nl} | ", "")
    only = NM.apply(pd.DataFrame([dict(row, evidence=row["evidence"].replace(" | other tag", ""), tags=nl)]),
                    uv_many("C10H16O4", 2)).iloc[0]
    assert only.evidence.endswith(" · tags: none") and only.tags == ""
    open_ = dict(row, evidence_level="4c", split_pinned=False, tags=f"named list (not used: split open): x = y",
                 evidence="4c (ion formula only) · tags: named list (not used: split open): x = y")
    kept = NM.apply(pd.DataFrame([open_]), uv_many("C10H16O4", 2)).iloc[0]
    assert kept.evidence == open_["evidence"] and kept.tags == open_["tags"]


def test_t_l1e_c47_withheld_stays_on_its_facts(monkeypatch):
    with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
    lists = LS.ContextLists("negative", "ambient-air", [])
    r = _one(NITROPHENOL, lists=lists, lead_by={("C6H5NO3", "[M-H]-"): "reflist_dim"})
    assert r.evidence_level == "4a" and r.rule_3c_why.startswith("3c withheld")


def test_t_l1h_chain_ok():
    assert DC.chain_ok("3c", [("3c", {DC.RUNG_3C_KIND})])
    assert DC.chain_ok("3c", [("4a", {"own isotope line"}), ("3c", {DC.RUNG_3C_KIND})])
    assert not DC.chain_ok("2c", [("2c", {"enumeration"})])
    assert not DC.chain_ok("3c", [("3c", set())])
    assert DC.chain_ok("3c", [("4a", {"route fact"}), ("3c", {DC.RUNG_3C_LEGACY_KIND})])   # older ledgers read


# --------------------------------------------------------------------------- not evaluated
def test_t_l5_no_universe_incomplete_or_count_only_never_3c(monkeypatch):
    r = _one(dict(ACID, **NOFACT))
    assert r.evidence_level == "4b" and r.rule_3c_why == "not evaluated: no universe installed"
    with_universe(monkeypatch, uv_incomplete("C10H16O4"))
    r = _one(dict(ACID, **NOFACT))
    assert r.evidence_level == "4b" and r.rule_3c_why.startswith("not evaluated: universe synthetic lacks")
    assert r.universe_evaluable is False or str(r.universe_evaluable) == "False"
    with_universe(monkeypatch, uv_count_only("C10H16O4"))
    r = _one(ACID)
    assert r.evidence_level == "4a" and "named only by counting sources" in r.rule_3c_why
    with_universe(monkeypatch, uv_r2("C10H16O4"))
    r = _one(ACID)
    assert r.evidence_level == "4a" and r.universe_r2 == "s_r2" and r.rule_3c_why.startswith("R2: on s_r2")


def test_t_l5_a_legacy_named_3c_without_a_universe_reads_4a(monkeypatch):
    """The pre-universe rule made this 3c (a citable registry name on 4a); with no universe it reads 4a."""
    from peaky.assignment.levels import citations as CI
    monkeypatch.setitem(CI.REGISTRY_CITATIONS, ("nitroaromatic", "C6H5NO3"), "test citation")
    lists = LS.ContextLists("negative", "ambient-air", [])
    r = _one(NITROPHENOL, lists=lists)
    assert r.evidence_level == "4a" and r.rung_facts == "4a: own isotope line" and r.rung_base == "4a"
    assert not r.evidence.startswith("3c")


# --------------------------------------------------------------------------- in-pass listed
def test_t_l4_a_count_or_record_list_hit_makes_no_listed_token(monkeypatch):
    """Only a lift-role list's hit (or the registry's) makes the in-pass listed token."""
    class _Lists:
        def __init__(self, lid):
            self.lid = lid

        def hits(self, nn):
            return [dict(id=f"reflist:{self.lid}", named=True, name="x", how="", kind="named")]

        def __getattr__(self, k):
            return getattr(LS.ContextLists("negative", "ambient-air", []), k)
    for lid, want in (("contaminants_keller2008", "3c"), ("norman_sle_s22_epacons", "4a"),
                      ("monoterpene_hom_kang2024", "4a"), ("not_in_sources", "4a")):
        S = _prepared([ACID], lists=_Lists(lid))
        res = DC.inpass(S, None)
        assert res["level"][0] == want, (lid, res["level"][0])


def test_t_l6_option_inpass_listed_all_restores_every_hit():
    class _Lists:
        def hits(self, nn):
            return [dict(id="reflist:norman_sle_s22_epacons", named=True, name="x", how="", kind="named")]

        def __getattr__(self, k):
            return getattr(LS.ContextLists("negative", "ambient-air", []), k)
    S = _prepared([ACID], lists=_Lists())
    S.level_options = {"inpass_listed": "all"}
    assert DC.inpass(S, None)["level"][0] == "3c"


# --------------------------------------------------------------------------- tof_3c_base
def test_t_l7_tof_base_4a_holds_a_no_fact_tof_row_at_4b():
    uv = uv_named({"C10H16O4": "test acid"})
    rec = pd.DataFrame([dict(neutral_formula="C10H16O4", adduct="[M-H]-", evidence_level="4b", split_pinned=True,
                             positive_fact="", evidence="4b (split pinned, no positive fact) · ion: x",
                             would_lift="w", tags="", tag_kinds="", rung_facts="", claim="neutral")])
    held = NM.apply(rec, uv, tof=True, opts={"tof_3c_base": "4a"}).iloc[0]
    assert held.evidence_level == "4b" and held.rule_3c_why == NM.TOF_3C_NEEDS_FACT_TAG
    open_ = NM.apply(rec, uv, tof=True, opts={"tof_3c_base": "4b"}).iloc[0]
    assert open_.evidence_level == "3c" and open_.rung_base == "4b"
    orbi = NM.apply(rec, uv, tof=False).iloc[0]
    assert orbi.evidence_level == "3c"
    # the held row says the rule's reason (the decision's pre-universe 3c texts replaced, its other segments kept)
    legacy = rec.assign(would_lift=DC.TOF_4A_LIFT + "; 3c needs a named context-list entry",
                        tags=DC.NAMED_NO_FACT_TAG + "test acid (s_lift) | other tag",
                        tag_kinds=DC.NAMED_NO_FACT_KIND + "|other")
    held = NM.apply(legacy, uv, tof=True, opts={"tof_3c_base": "4a"}).iloc[0]
    assert held.evidence_level == "4b" and held.would_lift == DC.TOF_4A_LIFT + "; " + NM.TOF_3C_NEEDS_FACT_TAG
    assert held.tags == "other tag | " + NM.TOF_3C_NEEDS_FACT_TAG and DC.NAMED_NO_FACT_KIND not in held.tag_kinds


# --------------------------------------------------------------------------- a re-name (relevel --names-only)
def _read_back(row) -> pd.DataFrame:
    """A levelled row as `relevel --names-only` reads it back from tables/evidence_levels.csv (calfile.rename_run:
    every cell a string, the universe columns dropped)."""
    df = pd.DataFrame([row]).drop(columns=[c for c in NM.UNIVERSE_COLUMNS if c in row.index])
    return df.astype(str).replace({"nan": "", "None": ""})


def test_a_re_name_with_a_universe_replaces_the_no_universe_text_of_an_unchanged_row():
    """A no-universe run re-named with a universe (the documented way to add one to a finished run): a row whose level
    stays reads the new universe's 3c text, not 'none installed'."""
    base = _one(ACID)                                                   # no universe: 4a
    assert base.would_lift == NM.would_lift_3c(None, False) + "; " + DC.LIFT_SPLIT_FACT
    uv = uv_many("C10H16O4", 2)
    out = NM.apply(_read_back(base), uv).iloc[0]
    assert out.evidence_level == "4a" and out.rule_3c_why == "2 compounds for this formula"
    assert out.would_lift == NM.would_lift_3c(uv.hit("C10H16O4"), True) + "; " + DC.LIFT_SPLIT_FACT


def test_a_re_name_with_another_universe_replaces_the_previous_universes_text(monkeypatch):
    with_universe(monkeypatch, uv_many("C10H16O4", 2))
    base = _one(ACID)
    assert "2 compounds for this formula" in base.would_lift
    uv3 = uv_many("C10H16O4", 3)
    out = NM.apply(_read_back(base), uv3).iloc[0]
    assert out.evidence_level == "4a" and out.rule_3c_why == "3 compounds for this formula"
    assert out.would_lift == NM.would_lift_3c(uv3.hit("C10H16O4"), True) + "; " + DC.LIFT_SPLIT_FACT


def test_a_re_name_refreshes_the_universe_segment_and_tag_an_earlier_naming_wrote(monkeypatch):
    """A pre-universe 3c that the no-universe naming moved to 4a carries that naming's ' · universe: ' segment; a
    re-name with a universe that leaves it at 4a says what this universe reads, in the evidence and the tag."""
    from peaky.assignment.levels import citations as CI
    monkeypatch.setitem(CI.REGISTRY_CITATIONS, ("nitroaromatic", "C6H5NO3"), "test citation")
    base = _one(NITROPHENOL, lists=LS.ContextLists("negative", "ambient-air", []))
    assert base.evidence_level == "4a" and base.evidence.endswith(" · universe: not evaluated: no universe installed")
    assert not [t for t in NM._split_tags(base.tags) if t.startswith("universe: ")]
    uv = uv_many("C6H5NO3", 2)
    out = NM.apply(_read_back(base), uv).iloc[0]
    assert out.evidence_level == "4a" and out.evidence.endswith(" · universe: 2 compounds for this formula")
    assert out.evidence[:-len("2 compounds for this formula")] == \
        base.evidence[:-len("not evaluated: no universe installed")]
    assert [t for t in NM._split_tags(out.tags) if t.startswith("universe: ")] == \
        ["universe: 2 compounds for this formula (candidates: isomer 0 (s_lift) | isomer 1 (s_lift))"]
    again = NM.apply(_read_back(out), uv_many("C6H5NO3", 3)).iloc[0]
    assert [t for t in NM._split_tags(again.tags) if t.startswith("universe: ")] == \
        ["universe: 3 compounds for this formula (candidates: isomer 0 (s_lift) | isomer 1 (s_lift) | isomer 2 "
         "(s_lift))"]
    assert again.evidence.endswith(" · universe: 3 compounds for this formula")
    assert not [t for t in NM._split_tags(again.tags) if t.startswith("isomer")]      # no stray candidate fragment
    lifted = NM.apply(_read_back(again), uv_named({"C6H5NO3": "nitrophenol"})).iloc[0]      # re-written: 3c
    assert lifted.evidence_level == "3c" and not [t for t in lifted.tags.split(" | ") if "isomer" in t]
    gone = NM.apply(_read_back(again), None).iloc[0]                  # re-named with no universe
    assert not [t for t in NM._split_tags(gone.tags) if t.startswith("universe: ")]
    assert NM.UNIVERSE_TAG_KIND not in gone.tag_kinds.split("|")
    assert gone.evidence == base.evidence and gone.would_lift == base.would_lift


def test_a_re_name_writes_the_tof_hold_tag_once_and_drops_it_when_the_hold_is_gone():
    uv = uv_named({"C10H16O4": "test acid"})
    rec = pd.DataFrame([dict(neutral_formula="C10H16O4", adduct="[M-H]-", evidence_level="4b", split_pinned=True,
                             positive_fact="", evidence="4b (split pinned, no positive fact) · ion: x",
                             would_lift=DC.TOF_4A_LIFT + "; 3c needs a named context-list entry", tags="",
                             tag_kinds="", rung_facts="", claim="neutral")])
    once = NM.apply(rec, uv, tof=True, opts={"tof_3c_base": "4a"})
    twice = NM.apply(_read_back(once.iloc[0]), uv, tof=True, opts={"tof_3c_base": "4a"}).iloc[0]
    for r in (once.iloc[0], twice):
        assert r.evidence_level == "4b" and r.tags == NM.TOF_3C_NEEDS_FACT_TAG
        assert r.tag_kinds == "TOF 3c needs a fact" and r.would_lift == DC.TOF_4A_LIFT + "; " + NM.TOF_3C_NEEDS_FACT_TAG
    lifted = NM.apply(_read_back(twice), uv, tof=True, opts={"tof_3c_base": "4b"}).iloc[0]
    assert lifted.evidence_level == "3c" and NM.TOF_3C_NEEDS_FACT_TAG not in lifted.tags.split(" | ")
    assert "TOF 3c needs a fact" not in lifted.tag_kinds.split("|")
    # the hold gone with the level unchanged (a universe of two compounds: no lift, the row stays 4b)
    gone = NM.apply(_read_back(twice), uv_many("C10H16O4", 2), tof=True, opts={"tof_3c_base": "4a"}).iloc[0]
    assert gone.evidence_level == "4b" and NM.TOF_3C_NEEDS_FACT_TAG not in gone.tags.split(" | ")
    assert "TOF 3c needs a fact" not in gone.tag_kinds.split("|")
    assert NM.TOF_3C_NEEDS_FACT_TAG not in gone.would_lift


# --------------------------------------------------------------------------- membership
def test_t_m1_every_row_carries_its_lists_and_the_membership_table_one_column_per_source():
    roles = {"source": {"s_lift": {"role": "lift"}, "s_count": {"role": "count"},
                        "s_rec": {"role": "record", "r2_extra": True}}}
    uv = UV.Universe.from_members([("s_lift", "C10H16O4", "C10H16O4|K", "test acid", "compound"),
                                   ("s_rec", "C10H16O4", "C10H16O4|formula-only:s_rec", "", "formula_only"),
                                   ("s_count", "C5H8O4", "C5H8O4|K", "other", "compound")], roles)
    rec = pd.DataFrame([dict(neutral_formula=n, adduct="[M-H]-", evidence_level="5a", split_pinned=False,
                             mz=200.0, ion="x") for n in ("C10H16O4", "C5H8O4", "C5H8^NO4")])
    out = NM.apply(rec, uv)
    assert out.universe_lists.tolist() == ["s_lift;s_rec", "s_count", ""]
    mt = NM.membership_table(out, uv)
    assert list(mt.columns) == ["line_mz", "ion", "neutral_formula", "adduct", "s_lift", "s_count", "s_rec",
                                "universe_version"]
    assert mt[["s_lift", "s_count", "s_rec"]].values.tolist() == [[1, 0, 1], [0, 1, 0], ["", "", ""]]
    assert NM.membership_table(out, None) is None


def test_t_m3_no_universe_blank_columns_that_say_why():
    rec = pd.DataFrame([dict(neutral_formula="C10H16O4", adduct="[M-H]-", evidence_level="4b", split_pinned=True,
                             positive_fact="", named_list="reflist:x = y")])
    out = NM.apply(rec, None).iloc[0]
    assert out.universe_version == "" and out.universe_lists == "" and out.universe_candidates == "reflist:x = y"
    assert out.rule_3c_why == "not evaluated: no universe installed"


def test_t_l1_an_open_split_never_reaches_3c_by_name():
    """3c needs a pinned split: a 4a / 4b row whose split_pinned is false keeps its level and bytes
    though its formula is a lifting single compound (the guard is the rule's, not an accident of 4a/4b rows being
    pinned today)."""
    uv = uv_named({"C10H16O4": "test acid"})
    base = dict(neutral_formula="C10H16O4", adduct="[M-H]-", positive_fact="", would_lift="w", tags="",
                tag_kinds="", rung_facts="", claim="neutral")
    for lv, fact in (("4b", ""), ("4a", "own isotope line")):
        rec = pd.DataFrame([dict(base, evidence_level=lv, split_pinned=False, positive_fact=fact,
                                 evidence=f"{lv} (split open) · ion: x")])
        out = NM.apply(rec, uv).iloc[0]
        assert out.evidence_level == lv and out.universe_lift and out.evidence == rec.evidence.iloc[0], lv
    pinned = NM.apply(pd.DataFrame([dict(base, evidence_level="4b", split_pinned=True,
                                         evidence="4b (split pinned, no positive fact) · ion: x")]), uv).iloc[0]
    assert pinned.evidence_level == "3c"


def test_the_in_pass_listed_token_reads_the_registry_only_while_its_source_is_active():
    from types import SimpleNamespace
    from peaky.lists.universe import schema as SCH
    on = SCH.load()
    assert DC._lift_hit_filter(SimpleNamespace(roles=on, level_options={}))({"id": "registry:x"}) is \
        (on.active("registry") and on.role("registry") == "lift")
    off = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"registry": {"role": "lift", "status": "reserved"}}}))
    assert DC._lift_hit_filter(SimpleNamespace(roles=off, level_options={}))({"id": "registry:x"}) is False
    lift = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"registry": {"role": "lift", "status": "active"}}}))
    assert DC._lift_hit_filter(SimpleNamespace(roles=lift, level_options={}))({"id": "registry:x"}) is True


# --------------------------------------------------------------------------- the Hill key (merge-gate H)
def _hill_bundle(path, members):
    """A minimal bundle as lists.universe.build writes one: members keyed by their Hill formula."""
    import csv
    import gzip
    import json
    import os
    os.makedirs(path)
    srcs = sorted({m[0] for m in members})
    with open(os.path.join(path, "lock.json"), "w") as fh:
        json.dump({"version": "t.hill"}, fh)
    with open(os.path.join(path, "sources.json"), "w") as fh:
        json.dump({"sources": {s: {"present": True, "n_members": 1} for s in srcs}, "order": srcs}, fh)
    with gzip.open(os.path.join(path, "members.csv.gz"), "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_id", "formula", "cid", "scope", "show_name", "show_from", "name", "dtxsid"])
        for sid, f, nm in members:
            w.writerow([sid, f, f"{f}|K1", "compound", nm, "dsstox", nm, ""])


def test_a_ledger_formula_not_in_hill_order_finds_its_hill_keyed_members(tmp_path):
    """The universe is keyed by the Hill formula (H2O4S, ClI, BrI, CIN); a ledger writes H2SO4, ICl, IBr, CNI. The
    lookup normalises at the boundary: the pinned H2SO4 [M-H]- 4b row lifts to 3c, and the membership cells of
    ICl / IBr / CNI are filled -- through an in-memory universe and through a bundle read for those formulas only."""
    members = [("s_lift", "H2O4S", "sulfuric acid"), ("s_lift", "ClI", "iodine chloride"),
               ("s_lift", "BrI", "iodine bromide"), ("s_lift", "CIN", "cyanogen iodide")]
    _hill_bundle(str(tmp_path / "u"), members)
    raw = ["H2SO4", "ICl", "IBr", "CNI"]
    roles = {"source": {"s_lift": {"role": "lift"}}}
    from peaky.lists.universe import schema as SCH
    R = SCH.Roles(SCH.merge({"source": {}, "rule": {}}, roles), how="synthetic")
    R0 = UV.Universe.from_members([(s, f, f"{f}|K1", nm, "compound") for s, f, nm in members], roles)
    for uv in (R0, UV.Universe.load(str(tmp_path / "u"), R, formulas=raw)):
        rec = pd.DataFrame([dict(neutral_formula="H2SO4", adduct="[M-H]-", evidence_level="4b", split_pinned=True,
                                 positive_fact="", evidence="4b (split pinned, no positive fact) · ion: x",
                                 would_lift="w", tags="", tag_kinds="", rung_facts="", claim="neutral", mz=96.96,
                                 ion="HSO4-")]
                           + [dict(neutral_formula=n, adduct="[M+NO3]-", evidence_level="5a", split_pinned=False,
                                   mz=200.0, ion="x") for n in raw[1:]])
        out = NM.apply(rec, uv)
        r = out.iloc[0]
        assert r.evidence_level == "3c" and r.universe_name == "sulfuric acid" and r.rung_base == "4b"
        assert out.universe_lists.tolist() == ["s_lift"] * 4
        mt = NM.membership_table(out, uv)
        assert mt["s_lift"].tolist() == [1, 1, 1, 1]
        assert uv.lists("ICl") == ("s_lift",) and uv.hit("IBr").name == "iodine bromide"
    assert UV.formula_key("H2SO4") == "H2O4S" and UV.formula_key("C5H8^NO4") == "C5H8^NO4"


def test_the_in_pass_listed_fallback_reads_the_roles_in_force(monkeypatch):
    """A Prepared without ``roles`` (the production path) reads the roles in force -- a --universe-roles
    override that makes a lift list count-only stops its listed token, and gives it back the other way."""
    from types import SimpleNamespace
    from peaky.assignment import reflists as RL
    from peaky.lists.universe import schema as SCH
    base = SCH.load()
    sid = RL.source_of_snapshot("contaminants_keller2008", base)
    hit = {"id": "reflist:contaminants_keller2008", "named": True, "kind": "named"}
    S = SimpleNamespace(level_options={}, roles=None)
    assert DC._lift_hit_filter(S)(hit) is (base.active(sid) and base.role(sid) == "lift")
    over = SCH.Roles(SCH.merge(base.data, {"source": {sid: {"role": "count"}}}), how="flag")
    monkeypatch.setitem(UV.CONFIG, "roles", over)
    assert DC._lift_hit_filter(S)(hit) is False
    lift = SCH.Roles(SCH.merge(base.data, {"source": {sid: {"role": "lift", "status": "active"}}}), how="flag")
    monkeypatch.setitem(UV.CONFIG, "roles", lift)
    assert DC._lift_hit_filter(S)(hit) is True


def test_a_class_scope_registry_label_makes_no_listed_token():
    """Nit 1: a pass-0 registry family of class scope carries a generic label (named False, kind class): it names no
    compound and makes no in-pass listed token; a compound-scope entry still does."""
    from types import SimpleNamespace
    from peaky.lists.universe import schema as SCH
    lift = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"registry": {"role": "lift", "status": "active"}}}))
    ok = DC._lift_hit_filter(SimpleNamespace(roles=lift, level_options={}))
    assert ok(dict(id="registry:perfluoroacid", named=False, name="", kind="class")) is False
    assert ok(dict(id="registry:organothiophosphate", named=True, name="x", kind="named")) is True


def test_a_class_entry_of_a_lift_reflist_makes_no_listed_token():
    """Nit: the reflist branch reads named / kind as the registry branch does: a class (unnamed) entry of a lift
    source's snapshot makes no in-pass listed token; a named entry of the same snapshot does."""
    from types import SimpleNamespace
    from peaky.assignment import reflists as RL
    from peaky.lists.universe import schema as SCH
    base = SCH.load()
    sid = RL.source_of_snapshot("contaminants_keller2008", base)
    lift = SCH.Roles(SCH.merge(base.data, {"source": {sid: {"role": "lift", "status": "active"}}}), how="flag")
    ok = DC._lift_hit_filter(SimpleNamespace(roles=lift, level_options={}))
    assert ok(dict(id="reflist:contaminants_keller2008", named=True, name="x", kind="named")) is True
    assert ok(dict(id="reflist:contaminants_keller2008", named=False, name="", kind="class")) is False


def test_from_members_coverage_is_hill_keyed():
    """Nit: ``coverage`` formulas are keyed as the members are (Hill): a partial count source that queried H2SO4
    leaves no coverage gap for H2SO4 (or for its Hill spelling), and still one for a formula it did not query."""
    roles = {"source": {"s_count": {"role": "count"}}}
    uv = UV.Universe.from_members([("s_count", "H2SO4", "K1", "sulfuric acid", "compound")], roles,
                                  coverage={"s_count": ["H2SO4"]})
    assert uv.hit("H2SO4").coverage_gap == () and uv.hit("H2O4S").coverage_gap == ()
    assert uv.hit("HNO3").coverage_gap == ("s_count",)


# --------------------------------------------------------------------------- the product texts
PRE_UNIVERSE_WORDS = ("named context-list entry", "a named entry is a listed candidate",
                      "a positive fact and a named", "a named candidate on a 4a")
#: 3c is not the top level: 2c (one structure) ranks above it
TOP_LEVEL_WORDS = ("3c best", "1 and 2 (an authentic standard")


def test_the_report_and_scoreboard_texts_explain_the_universe_3c():
    """The PDF's 'Reading this page' boxes and the scoreboard's claim sentences explain 3c by the universe rule
    (exactly one compound for the formula, named by a lifting source), not by a named list entry on a fact."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in ("peaky/reporting/pdf_report.py", "scripts/scorecard.py"):
        src = open(os.path.join(root, rel), encoding="utf-8").read()
        assert not [w for w in PRE_UNIVERSE_WORDS if w in src], rel
        assert "exactly one compound" in src, rel
    pdf = open(os.path.join(root, "peaky/reporting/pdf_report.py"), encoding="utf-8").read()
    assert not [w for w in TOP_LEVEL_WORDS if w in pdf]
    assert "(3c: one known compound, on 4b or 4a)" in pdf and "Evidence levels (2c best .. 5b)" in pdf
    # the levels page names the one exception to "no universe, no 3c by name"
    assert "nothing reaches 3c by name, but the level option rule = legacy " in pdf


# --------------------------------------------------------------------------- the scale release
def test_the_universe_3c_is_a_scale_release_of_its_own_and_the_identified_claim_reads_it():
    """3c's meaning changed (exactly one compound in the universe; on 4b or 4a; no fact needed): a new SCALE_RELEASE,
    so a board row's `scale` key keeps rows of the two 3c rules apart (no delta across them); the code set and the
    claims schema are unchanged. The identified claim's meaning reads the rule."""
    from peaky.assignment import evidence as EV
    assert SC.SCALE_RELEASE == EV.SCALE_RELEASE == "0.13.0" and SC.PREVIOUS_SCALE_RELEASE == "0.11.0"
    ide = SC.CLAIM_MEANING["identified"]
    assert EV.CLAIM_MEANING["identified"] == ide
    assert "exactly one compound" in ide and "lifting source" in ide and "(4b or 4a)" in ide
    assert "citable context list" not in ide and "on top of an established neutral (4a): a named entry" not in ide
