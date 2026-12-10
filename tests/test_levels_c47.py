"""The three rule changes of the evidence scale accepted on 2026-10-05 (C47).

1. `lowconf` alone is a 5a ceiling, not a rejection ("not established", where
   5b says "refuted"); with any other rejection the pair is still 5b, and the
   pair still anchors nothing.
2. A contaminant family opens the run's space only from >= 2 files
   (`context.family_union`, FAMILY_MIN_FILES), as the other 2-file minima.
3. A reference list that rescued a dim reading (a tentative lead, setter
   `reflist_dim`) may not also certify it at 3c: the pair takes the level its
   other facts give, with the tag `3c withheld (list rescued the lead)`.

Offline; the decision helpers of tests/test_levels_decide.py.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_levels_decide as TD  # noqa: E402

from peaky.assignment.levels import context as CX  # noqa: E402
from peaky.assignment.levels import decide as DC  # noqa: E402
from peaky.assignment.levels import lists as LS  # noqa: E402
from peaky.assignment.levels import routes as RT  # noqa: E402
from tests.universe_fixtures import uv_named, with_universe  # noqa: E402


# --------------------------------------------------------------------------- 1. the lowconf ceiling

@pytest.fixture(autouse=True)
def _nitrophenol_cited(monkeypatch):
    """A registry name makes 3c only with a citation; these cases are about the list-rescue withholding, so nitrophenol gets one."""
    from peaky.assignment.levels import citations as CI
    monkeypatch.setitem(CI.REGISTRY_CITATIONS, ("nitroaromatic", "C6H5NO3"), "test citation")

class TestLowconfCeiling:
    def test_lowconf_alone_reads_5a_not_5b(self):
        r = TD._one(dict(TD.ACID, lowconf=True))
        assert r.evidence_level == "5a" and r.claim != "refuted"
        assert r.would_lift == DC.LOWCONF_CEILING_WHY
        assert r.evidence.startswith("5a · " + DC.LOWCONF_CEILING_WHY + " · ion: ")
        assert "lowconf 5a ceiling" in r.tag_kinds.split("|")
        # its step-1 / step-2 facts stand in the record
        assert r.split_pinned

    def test_lowconf_with_a_veto_is_still_refuted(self):
        r = TD._one(dict(TD.ACID, lowconf=True, iso_veto=True))
        assert r.evidence_level == "5b" and r.would_lift == "refuted: iso_veto; lowconf"
        r = TD._one(dict(TD.ACID, lowconf=True, label_veto=True))
        assert r.evidence_level == "5b"

    def test_untestable_or_competitors_decide_before_the_ceiling(self):
        r = TD._one(dict(TD.ACID, lowconf=True, no_comp_info=True))
        assert r.evidence_level == "5b" and r.would_lift == "nothing could be enumerated or tested"
        comps = [("C10H16O4", "[M-H]-", "C9H12N2O4", "[M-H]-", "left")]
        r = TD._one(dict(TD.ACID, lowconf=True), comps=comps)
        assert r.evidence_level == "5a" and r.would_lift.startswith("competitors left: C9H12N2O4")
        assert "lowconf 5a ceiling" in r.tag_kinds.split("|")

    def test_the_ceiling_caps_a_would_be_3c_too(self, monkeypatch):
        with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
        lists = LS.ContextLists("negative", "ambient-air", [])
        assert TD._one(TD.NITROPHENOL, lists=lists).evidence_level == "3c"
        r = TD._one(dict(TD.NITROPHENOL, lowconf=True), lists=lists)
        assert r.evidence_level == "5a" and r.would_lift == DC.LOWCONF_CEILING_WHY

    def test_a_lowconf_pair_anchors_nothing(self):
        """The pair is no member of the series exclusion: a competitor it would
        have excluded for another pair stays."""
        S = TD._prepared([dict(TD.ACID, lowconf=True)])
        res = DC.inpass(S)
        assert bool(res["lowconf_only"][0]) and bool(res["rej"][0])
        assert res["level"][0] == "5a" and res["why"][0] == DC.LOWCONF_CEILING_WHY

    def test_lowconf_reason_text_and_the_lead_helper(self):
        assert DC.LOWCONF_REASON == "lowconf"
        assert DC.lead_rescued("reflist_dim") and DC.lead_rescued("off_budget,reflist_dim")
        assert DC.lead_rescued("spec_n3|reflist_dim") and not DC.lead_rescued("off_budget")
        assert not DC.lead_rescued("") and not DC.lead_rescued(None) and not DC.lead_rescued(float("nan"))


# --------------------------------------------------------------------------- 3. 3c withheld
class TestThreeCWithheld:
    LEAD = {("C6H5NO3", "[M-H]-"): "reflist_dim"}

    def test_the_list_that_rescued_the_reading_cannot_certify_it(self, monkeypatch):
        with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))     # the universe would lift it
        lists = LS.ContextLists("negative", "ambient-air", [])
        r = TD._one(TD.NITROPHENOL, lists=lists, lead_by=self.LEAD)
        assert r.evidence_level == "4a"                      # its other facts: pinned + an own 13C line
        assert "3c withheld (list rescued the lead)" in r.tag_kinds.split("|")
        assert r.would_lift == DC.LIFT_3C_WITHHELD + "; " + DC.LIFT_SPLIT_FACT     # an isotope-only 4a
        assert r.named_list == "registry:nitroaromatic = nitrophenol"   # the entry is still printed

    def test_without_a_positive_fact_it_reads_4b(self, monkeypatch):
        with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
        lists = LS.ContextLists("negative", "ambient-air", [])
        r = TD._one(dict(TD.NITROPHENOL, committed_matched="", committed_matched_lines=""), lists=lists,
                    lead_by=self.LEAD)
        assert r.evidence_level == "4b"
        assert "3c withheld (list rescued the lead)" in r.tag_kinds.split("|")

    def test_the_remedy_says_what_moves_the_row(self, monkeypatch):
        """levels.naming withholds the universe lift once a list rescued the lead, whatever list names the
        neutral -- an independent, citable list naming it moves nothing. The would-lift says what does: MS2 /
        standards, or a run in which no list rescues the lead (--list-roles off, the CLI default)."""
        from test_levels_citable import _Snap
        from peaky.assignment.levels import naming as NM
        assert "independent named list" not in DC.LIFT_3C_WITHHELD
        assert "MS2 / standards" in DC.LIFT_3C_WITHHELD and "--list-roles off" in DC.LIFT_3C_WITHHELD
        uv = with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
        cat = {"expert_names": _Snap("C6H5NO3", "nitrophenol")}          # an independent, citable list naming it
        lists = LS.ContextLists("negative", "ambient-air", [["expert_names", "1.0"]], catalog=cat)
        r = TD._one(TD.NITROPHENOL, lists=lists, lead_by=self.LEAD)
        assert r.evidence_level == "4a" and r.would_lift.startswith(DC.LIFT_3C_WITHHELD)
        # a re-name of a run written before the reword: the older remedy text reads the current one
        old = ("3c withheld: the named entry is on the list that rescued this reading -- an independent named list, "
               "or MS2 / standards")
        legacy = r.to_frame().T.drop(columns=list(NM.UNIVERSE_COLUMNS)).assign(
            would_lift=old + "; " + DC.LIFT_SPLIT_FACT)
        again = NM.apply(legacy, uv).iloc[0]
        assert again.evidence_level == "4a" and again.would_lift == DC.LIFT_3C_WITHHELD + "; " + DC.LIFT_SPLIT_FACT

    def test_a_re_name_replaces_the_previous_wording(self, monkeypatch):
        """A run recorded with the previous would-lift and rule_3c_why texts (each naming the rule by a label):
        a re-name (relevel --names-only) writes the current texts, one 3c segment, nothing else moved."""
        from peaky.assignment.levels import naming as NM
        old_lift = ("3c withheld: a list rescued this reading (C47) -- what moves it: MS2 / standards, or a run in "
                    "which no list rescues the lead (--list-roles off, the CLI default)")
        old_why = "C47: 3c withheld (the list that rescued the reading may not certify it)"
        assert old_lift != DC.LIFT_3C_WITHHELD and old_why != NM.WITHHELD_WHY
        uv = with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
        lists = LS.ContextLists("negative", "ambient-air", [])
        r = TD._one(TD.NITROPHENOL, lists=lists, lead_by=self.LEAD)
        assert r.evidence_level == "4a" and r.rule_3c_why == NM.WITHHELD_WHY
        rec = r.to_frame().T.drop(columns=list(NM.UNIVERSE_COLUMNS)).assign(
            would_lift=old_lift + "; " + DC.LIFT_SPLIT_FACT, rule_3c_why=old_why)
        again = NM.apply(rec, uv).iloc[0]
        assert again.evidence_level == "4a"
        assert again.would_lift == DC.LIFT_3C_WITHHELD + "; " + DC.LIFT_SPLIT_FACT
        assert again.rule_3c_why == NM.WITHHELD_WHY and "C47" not in again.would_lift + again.rule_3c_why

    def test_a_lifted_lead_keeps_the_withholding_on_every_3c_route(self, monkeypatch):
        """A reflist_dim lead that a halogen lock lifted leaves no 'lead:' tag (lead_fact False), and an
        uncited list writes no cited-hit C47 tag. The first naming withholds the lift (decide hands it the lead);
        the row's tag kinds must keep that, so a re-name (relevel --names-only, which reads the row back) with the
        same universe and an MS2 release hold it below 3c too."""
        from test_levels_citable import _Snap
        from test_levels_ms2 import _fact, _facts, _ms2, _rows
        from peaky.assignment.levels import naming as NM
        uv = with_universe(monkeypatch, uv_named({"C10H16O4": "test acid"}))
        cat = {"expert_names": _Snap("C10H16O4", "test acid", version="", doi="")}          # uncited
        lists = LS.ContextLists("negative", "ambient-air", [["expert_names", ""]], catalog=cat)
        kw = dict(lists=lists, lead_by={("C10H16O4", "[M+NO3]-"): "reflist_dim"}, decomp=["[M+NO3]-"])

        def back(r):        # what rename_run reads: the levels csv as strings, the universe columns dropped
            df = r.to_frame().T.drop(columns=[c for c in NM.UNIVERSE_COLUMNS if c in r.index])
            return df.astype(str).replace({"nan": "", "None": ""})

        for fact in ({"committed_matched": "", "committed_matched_lines": ""}, {}):      # 4b, then 4a
            row = dict(TD.ACID, adduct="[M+NO3]-", lead_fact=False, **fact)
            first = _rows([row], **kw).iloc[0]
            assert first.evidence_level in ("4a", "4b") and first.rule_3c_why == NM.WITHHELD_WHY
            assert not any(t.startswith("lead: ") for t in str(first.tags).split(" | "))
            assert "3c withheld (list rescued the lead)" in first.tag_kinds.split("|")
            again = NM.apply(back(first), uv).iloc[0]
            assert again.evidence_level == first.evidence_level and again.rule_3c_why == NM.WITHHELD_WHY
        row = dict(TD.ACID, adduct="[M+NO3]-", lead_fact=False, committed_matched="", committed_matched_lines="")
        rel = _ms2([row], _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True)), **kw).iloc[0]
        assert rel.evidence_level != "3c" and rel.rule_3c_why == NM.WITHHELD_WHY

    def test_a_re_name_that_moves_an_older_3c_down_writes_the_withheld_kind(self, monkeypatch):
        """An older ledger's pinned row read back at 3c with the 'lead: ... reflist_dim' tag and no withheld
        kind (written before decide wrote it). The re-name withholds the lift and moves the row down (the
        changed-level path); it must write the kind there too, so a later MS2 step reads the withholding."""
        from test_levels_citable import _Snap
        from peaky.assignment.levels import naming as NM
        from test_levels_ms2 import _rows
        uv = with_universe(monkeypatch, uv_named({"C10H16O4": "test acid"}))
        cat = {"expert_names": _Snap("C10H16O4", "test acid", version="", doi="")}          # uncited
        lists = LS.ContextLists("negative", "ambient-air", [["expert_names", ""]], catalog=cat)
        kw = dict(lists=lists, lead_by={("C10H16O4", "[M+NO3]-"): "reflist_dim"}, decomp=["[M+NO3]-"])
        row = dict(TD.ACID, adduct="[M+NO3]-", lead_fact=True, committed_matched="", committed_matched_lines="")
        first = _rows([row], **kw).iloc[0]
        assert first.evidence_level == "4b" and any("reflist_dim" in t for t in str(first.tags).split(" | "))
        df = first.to_frame().T.drop(columns=[c for c in NM.UNIVERSE_COLUMNS if c in first.index])
        df = df.astype(str).replace({"nan": "", "None": ""})
        df["evidence_level"] = "3c"
        df["tag_kinds"] = "|".join(k for k in str(first.tag_kinds).split("|") if k != DC.WITHHELD_KIND)
        again = NM.apply(df, uv).iloc[0]
        assert again.evidence_level == "4b" and again.rule_3c_why == NM.WITHHELD_WHY
        assert DC.WITHHELD_KIND in again.tag_kinds.split("|")

    def test_another_lead_setter_leaves_3c_alone(self, monkeypatch):
        with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
        lists = LS.ContextLists("negative", "ambient-air", [])
        r = TD._one(TD.NITROPHENOL, lists=lists, lead_by={("C6H5NO3", "[M-H]-"): "off_budget"})
        assert r.evidence_level == "3c"
        assert "3c withheld (list rescued the lead)" not in r.tag_kinds.split("|")


# --------------------------------------------------------------------------- 2. the family union
class TestFamilyUnion:
    def test_a_family_opens_from_two_files_not_one(self):
        win = {"f1": {"fams": ("fluorinated", "siloxane")}, "f2": {"fams": ("siloxane",)}, "f3": {"fams": ()}}
        kept, dropped = CX.family_union(win)
        assert kept == ("siloxane",) and dropped == ("fluorinated",)

    def test_a_one_file_source_keeps_every_family(self):
        kept, dropped = CX.family_union({"f1": {"fams": ("fluorinated", "siloxane")}})
        assert kept == ("fluorinated", "siloxane") and dropped == ()
        assert CX.family_union({}) == ((), ())

    def test_first_seen_order_and_no_duplicates(self):
        win = {"f1": {"fams": ("b", "a", "b")}, "f2": {"fams": ("a", "b")}}
        assert CX.family_union(win) == (("b", "a"), ())

    def test_the_minimum_is_the_scales_two_file_minimum(self):
        assert CX.FAMILY_MIN_FILES == 2 == RT.ROUTE_COFILES == RT.LADDER_MIN_FILES


# --------------------------------------------------------------------------- unconfirmed fluorine (2026-10-28)
class TestFluorineCeiling:
    K = ("C10H16O4", "[M-H]-")

    def test_unconfirmed_fluorine_alone_reads_5a_not_5b(self):
        below = {self.K: dict(setters=["unconfirmed fluorine"])}
        r = TD._one(dict(TD.ACID, below=True), below=below)
        assert r.evidence_level == "5a" and r.would_lift == DC.FLUORINE_CEILING_WHY
        assert "fluorine 5a ceiling" in r.tag_kinds.split("|")
        r = TD._one(dict(TD.ACID, below=True, lowconf=True), below=below)      # with lowconf: still the ceiling
        assert r.evidence_level == "5a" and r.would_lift == DC.FLUORINE_CEILING_WHY

    def test_with_a_veto_or_another_setter_it_is_still_refuted(self):
        below = {self.K: dict(setters=["unconfirmed fluorine"])}
        assert TD._one(dict(TD.ACID, below=True, iso_veto=True), below=below).evidence_level == "5b"
        both = {self.K: dict(setters=["carbon cluster", "unconfirmed fluorine"])}
        assert TD._one(dict(TD.ACID, below=True), below=both).evidence_level == "5b"

    def test_a_reading_whose_cf2_ladder_a_line_refutes_is_refuted_not_capped(self):
        """The fluorine ceiling meets the CF2 ladder: a ladder its own 13C line refutes
        (fluorine.verdicts' veto) keeps the unconfirmed-fluorine flag, and its refusal note
        is a second setter, so the reading is refuted (5b), not only unconfirmed (5a). The
        same reading with the flag alone stays at the ceiling."""
        import test_fluorine as TF
        from peaky.assignment import cleanup as CL
        from peaky.assignment import fluorine as FL
        from peaky.assignment import ledger as L
        h0 = 400.0
        led = TF._ledger(TF.SERIES, {"C6H5F7O2", "C7H5F9O2", "C8H5F11O2"},
                         extra=[("c13", TF._mz("C8H5F11O2") + FL.IR.D13C, h0 * 0.0107 * 3)])
        L.attach_isotopologue(led, "c13", "C8H5F11O2", iso_label="13C")
        TF.T.apply_tiers(led, cfg=TF._cfg(floor=5.0))
        CL.demote_unconfirmed_fluorine(led, cfg=TF._cfg(floor=5.0), log=lambda *a: None)
        assert bool(TF._row(led, "C8H5F11O2")["below_assignability"])
        k = ("C8H5F11O2", TF.ADD)
        setters = DC.below_classes({"s01": led})[k]["setters"]
        assert setters == ["refuted fluorine ladder", "unconfirmed fluorine"]
        K = self.K
        assert TD._one(dict(TD.ACID, below=True), below={K: dict(setters=setters)}).evidence_level == "5b"
        assert TD._one(dict(TD.ACID, below=True),
                       below={K: dict(setters=["unconfirmed fluorine"])}).evidence_level == "5a"

    def test_a_lifted_but_incomplete_cf2_ladder_takes_the_fluorine_ceiling(self):
        """A CF2 ladder that lifts the fluorine refusal but has fewer than 3 committed members
        keeps the reading at Candidate with the lift note: its F count is not confirmed, so the
        evidence scale reads it at main's fluorine 5a ceiling (the stricter outcome where the
        ladder admits the reading). A full ladder's note does not; nor does the bare fact off."""
        import sys
        from pathlib import Path
        import test_fluorine as TF
        from peaky.assignment import cleanup as CL
        from peaky.assignment import evidence as EV
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import level_ledger as LLG
        led = TF._ledger(TF.SERIES, {"C6H5F7O2"})                    # one committed member: lifted, not full
        TF.T.apply_tiers(led, cfg=TF._cfg())
        led.loc[led["peak_id"] == "C6H5F7O2", "tier"] = "Assigned"
        CL.demote_unconfirmed_fluorine(led, cfg=TF._cfg(), log=lambda *a: None)
        assert not bool(TF._row(led, "C6H5F7O2")["below_assignability"])          # not refused
        held = EV.trim(led).set_index("peak_id")[EV.LADDER_HELD]
        assert bool(held["C6H5F7O2"])
        facts = EV._measure(EV.trim(led).assign(__file="s01"), halogen=None).set_index("neutral_formula")
        assert bool(facts.loc["C6H5F7O2", "f_ladder_lift"])                      # the pair fact the scale reads
        full = TF._ledger(TF.SERIES, {"C6H5F7O2", "C7H5F9O2", "C8H5F11O2"})       # a full ladder
        TF.T.apply_tiers(full, cfg=TF._cfg())
        CL.demote_unconfirmed_fluorine(full, cfg=TF._cfg(), log=lambda *a: None)
        assert not EV.ladder_held(full).any()
        base = TD._one(dict(TD.ACID))
        assert base.evidence_level != "5a"
        r = TD._one(dict(TD.ACID, f_ladder_lift=True))
        assert r.evidence_level == "5a" and r.would_lift == DC.FLUORINE_CEILING_WHY
        assert "fluorine 5a ceiling" in r.tag_kinds.split("|")
        # beside another rejection it is still refuted
        assert TD._one(dict(TD.ACID, f_ladder_lift=True, iso_veto=True)).evidence_level == "5b"
        # the executable reference reads the same fact the same way
        rej, _o11 = LLG.rejections({"f_ladder_lift": True}, {})
        assert rej == [DC.FLUORINE_LADDER_REASON] and LLG.lowconf_alone(rej)
        assert LLG.ceiling_why(rej) == DC.FLUORINE_CEILING_WHY

    def test_every_non_full_lift_note_carries_the_mark_and_any_file_sets_the_pair_fact(self):
        """Both lift notes of a ladder that is not full -- fewer than 3 committed members, and
        enough members but an untested 15N alias -- carry fluorine.LIFT_HELD_MARK (a full ladder's
        does not), and the pair fact f_ladder_lift is set when ANY file's row carries one."""
        import pandas as pd
        from peaky.assignment import evidence as EV
        from peaky.assignment import fluorine as FL
        from peaky.chem import chemistry as C
        steps = ((-1, True), (1, True), (2, False))
        alias = FL.Ladder(4, 3, steps, None, "its 14N twin would read under the floor")
        short = FL.Ladder(3, 1, ((-1, False), (1, False)), None, None)
        full = FL.Ladder(4, 3, steps, None, None)
        assert alias.lift and not alias.full and short.lift and not short.full and full.full
        assert "while its 15N alias" in FL.lift_note(alias) and "until 3 members" in FL.lift_note(short)
        assert FL.LIFT_HELD_MARK in FL.lift_note(alias) and FL.LIFT_HELD_MARK in FL.lift_note(short)
        assert FL.LIFT_HELD_MARK not in FL.lift_note(full)
        nf, ad = "C8H5F11O2", "[M-H]-"

        def row(pid, sid, why):
            return dict(role="M0", peak_id=pid, neutral_formula=nf, adduct=ad, ion_formula="C8H4F11O2-",
                        mz=C.ion_mz(nf, ad), height=1e4, tier="Candidate", tier_reason=why, method="x",
                        confidence="Good", __file=sid)
        for lad in (alias, short):
            frame = pd.DataFrame([row("a", "s01", "partially-fluorinated reading: " + FL.lift_note(lad)),
                                  row("b", "s02", "")])
            facts = EV._measure(EV.trim(frame.drop(columns="__file")).assign(__file=["s01", "s02"]),
                                halogen=None).set_index("neutral_formula")
            assert bool(facts.loc[nf, "f_ladder_lift"])                      # one file of the two is enough
        frame = pd.DataFrame([row("a", "s01", "partially-fluorinated reading: " + FL.lift_note(full)),
                              row("b", "s02", "")])
        facts = EV._measure(EV.trim(frame.drop(columns="__file")).assign(__file=["s01", "s02"]),
                            halogen=None).set_index("neutral_formula")
        assert not bool(facts.loc[nf, "f_ladder_lift"])
