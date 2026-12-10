"""The strict cross set (--cross-set-strict, off by default). A TOF-class --corroborate run dir puts a neutral in
the merge vote's cross set by what its own TOF vote would count, and that vote reads every in-band 37Cl / 81Br line,
the adduct's included: the reagent's 81Br line on an [M+Br]- ion confirms the Br in the ion and nothing about the
formula, yet it made the neutral 'corroborated' in the other reagent's run, where the class then beat the file
count. With the switch on, the strict set only narrows the default one: a partner neutral the default rule holds
counts only by a fact of its own on a merged row the partner holds
Assigned: a line of an element the neutral itself carries, or a curated-list identity of the merged row (a
named 'reflist:' / 'registry:' entry of the merged ledger's `context` column that the levels lift, on a pair
with no Assigned 5b row; never a
per-file level). By default (scope 'row') the line must sit on that same Assigned row;
scope 'neutral' lets it sit on any pair of a neutral held Assigned on some adduct. The run's own vote is unchanged.
What the strict set takes away from the default set is recorded per neutral with its reason.
Synthetic, offline."""
import json
import os
import random
import re

import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.batch import assign_batch as AB
from tests.test_evidence import child, ledger, m0, pooled
from tests.test_levels_tof import ORBI, TOF

REAGENT_LINE = "C8H14O2"     # in the partner only as an [M+Br]- ion with the reagent's 81Br line
OWN_LINE = "C8H13ClO2"       # in the partner with its own 37Cl line, Assigned in the merged ledger
OWN_CANDIDATE = "C9H15ClO2"  # its own 37Cl line too, but Candidate in the merged ledger

#: the column set a TOF batch run of this release writes to merged_ledger.csv (copied from a run's header; the
#: values in these tests are synthetic)
MERGED_COLUMNS = (
    "mz", "neutral_formula", "adduct", "tier", "ion_score", "admitted_by", "occurrence", "ion_only_of",
    "resolvability", "sep_hwhm", "ts_disposition", "ts_cv_norm", "n_files", "n_files_ion", "n_files_winner",
    "alternatives", "tier_reason", "srcs", "stage", "tier_calibration", "single_spectrum", "ion_agree",
    "formula_agree", "mz_jitter_ppm_raw", "mz_jitter_ppm_caldj", "n_files_searched", "n_files_targeted",
    "intensity_suspect", "sidelobe_parent_mz", "mz_anchor", "mz_trace", "trace_offset_ppm", "trace_cov_anchor",
    "trace_cov", "trace_moved", "trace_guarded", "trace_id", "trace_role", "isotopologue_lines", "evidence_level",
    "evidence", "would_lift", "competitors_left", "tags", "context", "context_source", "test_set", "rejected_by",
    "rejected_note", "untested", "untested_why", "ceilings", "ion_only_why", "fact_kind", "fact_family", "claim",
    "universe_version", "universe_evaluable", "universe_n", "universe_lift", "rule_3c_why", "universe_name",
    "universe_name_from", "universe_candidates", "universe_r2", "universe_lists", "universe_coverage", "rung_base",
    "element_opened", "mass_only", "mass_only_reason", "axis_ambiguity", "axis_alternatives")


def _merged_csv(rows, path, *, level="5a", drop=()):
    """Write `rows` (dicts) as a merged ledger of the real column set (`MERGED_COLUMNS`, extra keys kept after
    them): a row without an evidence_level gets `level` (the merged ledger's commonest, 5a); the columns in `drop`
    are left out."""
    mg = pd.DataFrame([{"evidence_level": level, **r} for r in rows])
    cols = [c for c in MERGED_COLUMNS if c not in drop] + [c for c in mg.columns if c not in MERGED_COLUMNS]
    mg.reindex(columns=cols).to_csv(path, index=False)


def _partner(tmp_path, tiers=None, merged=True):
    """A TOF-class bromide-reagent run dir: one per-file ledger, a merged ledger, the width model."""
    run = tmp_path / "partner"
    (run / "per_file").mkdir(parents=True)
    rows = [m0("p", REAGENT_LINE, adduct="[M+Br]-", ion="C8H14O2Br"), child("p1", "p", "81Br+1", 950.0),
            m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0),
            m0("r", OWN_CANDIDATE, ion="C9H14ClO2"), child("r1", "r", "37Cl", 320.0)]
    ledger(rows).to_csv(run / "per_file" / "f1_ledger.csv", index=False)
    tiers = tiers or {REAGENT_LINE: "Assigned", OWN_LINE: "Assigned", OWN_CANDIDATE: "Candidate"}
    if merged:
        _merged_csv([{"neutral_formula": n, "adduct": "[M+Br]-" if n == REAGENT_LINE else "[M-H]-", "tier": t}
                     for n, t in tiers.items()], run / "merged_ledger.csv")
    (run / "batch_summary.json").write_text(json.dumps({"resolution": TOF}))
    return str(run)


def test_the_reagent_line_puts_a_partner_neutral_in_the_default_set_only(tmp_path):
    src = _partner(tmp_path)
    assert REAGENT_LINE in EV.vote_cross_neutrals([src])                    # today: the reagent's 81Br holds it
    members = []
    strict = EV.vote_cross_neutrals([src], strict=True, members=members)
    assert REAGENT_LINE not in strict                                       # Assigned, but no line of its own
    assert REAGENT_LINE not in {m["neutral"] for m in members}


def test_a_partner_neutral_assigned_with_its_own_37cl_line_is_in_the_strict_set(tmp_path):
    members = []
    strict = EV.vote_cross_neutrals([_partner(tmp_path)], strict=True, members=members)
    assert OWN_LINE in strict
    rec = [m for m in members if m["neutral"] == OWN_LINE]
    assert rec == [{"source": "partner", "neutral": OWN_LINE, "partner_adduct": "[M-H]-",
                    "partner_tier": "Assigned", "fact": "37Cl line of the neutral on [M-H]-"}]


def test_a_partner_neutral_at_candidate_with_its_own_line_is_not_in_the_strict_set(tmp_path):
    src = _partner(tmp_path)
    assert OWN_CANDIDATE in EV.vote_cross_neutrals([src])
    members = []
    assert OWN_CANDIDATE not in EV.vote_cross_neutrals([src], strict=True, members=members)
    assert [m["neutral"] for m in members] == [OWN_LINE]


def test_the_switch_off_is_the_default_set_and_records_nothing(tmp_path):
    src = _partner(tmp_path)
    members = []
    assert EV.vote_cross_neutrals([src], strict=False, members=members) == EV.vote_cross_neutrals([src])
    assert members == []
    # a ready frame (no width model) and a class-less source are untouched by the switch
    led = ledger([m0("a", "C10H16O4", ion="C10H15O4"), child("a1", "a", "13C+1", 107.0)])
    assert EV.vote_cross_neutrals([led], strict=True) == EV.vote_cross_neutrals([led])


def test_a_tof_partner_without_a_merged_ledger_is_refused_under_the_switch(tmp_path):
    src = _partner(tmp_path, merged=False)
    EV.vote_cross_neutrals([src])                                           # off: read as before
    with pytest.raises(ValueError, match="merged_ledger"):
        EV.vote_cross_neutrals([src], strict=True)


def test_own_line_elements_reads_only_the_neutrals_heavy_lines():
    maj = {"Cl": ("majority", 1, 0)}
    assert EV._own_line_elements("4b", maj) == "Cl"
    assert EV._own_line_elements("5a", {"Br": ("beyond", 2, 1), "Cl": ("majority", 1, 0)}) == "Br|Cl"
    assert EV._own_line_elements("5a", {}) == ""                          # a 13C / 34S line is never read
    assert EV._own_line_elements("4b", {"Br": ("reagent", 1, 1)}) == ""   # a line the reagent could have made
    assert EV._own_line_elements("5b", maj) == ""                         # refuted
    assert EV._own_line_elements(None, maj) == ""
    assert EV._own_line_elements("4b", None) == ""


def test_own_line_read_is_the_majority_or_more_atoms_than_the_reagent_supplies():
    R = EV._own_line_read
    # mono-bromo neutral on [M+Br]- (Br2 ion, the reagent supplies 1): only a line with 2 heavy Br is its own
    assert R("C3H5BrO2", "[M+Br]-", "C3H5Br2O2", "Br", {"Br": 2}) == {"Br": ("beyond", 2, 1)}
    assert R("C3H5BrO2", "[M+Br]-", "C3H5Br2O2", "Br", {"Br": 1}) == {"Br": ("reagent", 1, 1)}
    assert R("C3H5BrO2", "[M+Br]-", "C3H5Br2O2", "Br", None) == {"Br": ("reagent", 0, 1)}
    # dibromo neutral on [M+Br]- (2 of 3 Br): the majority rule, whatever the line
    assert R("C3H4Br2O2", "[M+Br]-", "C3H4Br3O2", "Br", {"Br": 1}) == {"Br": ("majority", 1, 1)}
    # chloro neutral on [M+Br]-: all the ion's Cl is the neutral's
    assert R("C7H11ClO3", "[M+Br]-", "C7H11BrClO3", "Br|Cl", {"Cl": 1, "Br": 1}) == {
        "Cl": ("majority", 1, 0)}
    # a Br-free neutral's reagent 81Br line: the neutral does not carry the element -- not listed
    assert R("C8H14O2", "[M+Br]-", "C8H14O2Br", "Br", {"Br": 1}) == {}
    assert R("C8H14O2", "[M-H]-", "C8H13O2", "C", None) == {}        # outside the vote elements


def _class_of(neutral, cross):
    led = ledger([m0("p", neutral, ion=None)])
    cls = EV.vote_classes(led, resolution=TOF, cross=cross)
    return int(cls.iloc[0])


def _frames(cross):
    """The other reagent's TOF run: the partner neutral as [M-H]- in 2 files, a rival reading of the same peak
    in 5; each reading's vote class as the run computes it from the cross set."""
    c_x, c_y = _class_of(REAGENT_LINE, cross), _class_of("C7H10O3", cross)
    cols = ["mz", "neutral_formula", "adduct", "tier", "ion_score", "vote_class"]
    out = {f"x{i}": pd.DataFrame([(141.0920 + 1e-4 * i, REAGENT_LINE, "[M-H]-", "Candidate", 0.95, c_x)],
                                 columns=cols) for i in range(2)}
    out.update({f"y{i}": pd.DataFrame([(141.0922 + 1e-4 * i, "C7H10O3", "[M-H]-", "Candidate", 0.93, c_y)],
                                      columns=cols) for i in range(5)})
    return out


def test_the_file_count_winner_keeps_the_ion_when_the_partner_had_only_the_reagent_line(tmp_path):
    src = _partner(tmp_path)
    loose, strict = EV.vote_cross_neutrals([src]), EV.vote_cross_neutrals([src], strict=True)
    m_loose, _ = AB.align(_frames(loose), tol_ppm=12.0, tof=True)
    m_strict, _ = AB.align(_frames(strict), tol_ppm=12.0, tof=True)
    assert len(m_loose) == len(m_strict) == 1
    assert m_loose.iloc[0]["neutral_formula"] == REAGENT_LINE               # today: the class beats 5 files
    assert "evidence outranks the count" in str(m_loose.iloc[0]["tier_reason"])
    assert m_strict.iloc[0]["neutral_formula"] == "C7H10O3"                 # strict: the 5-file count keeps it


def _one_pair_run(tmp_path, rows, neutral, adduct, tier="Assigned"):
    """A TOF-class run dir of one per-file ledger whose merged ledger holds `neutral` on `adduct` at `tier`."""
    run = tmp_path / "partner"
    (run / "per_file").mkdir(parents=True)
    ledger(rows).to_csv(run / "per_file" / "f1_ledger.csv", index=False)
    _merged_csv([{"neutral_formula": neutral, "adduct": adduct, "tier": tier}], run / "merged_ledger.csv")
    (run / "batch_summary.json").write_text(json.dumps({"resolution": TOF}))
    return str(run)


def _pair_facts(src, neutral, adduct):
    led = pd.read_csv(os.path.join(src, "per_file", "f1_ledger.csv"), low_memory=False)
    return pooled({"f": led}, resolution=TOF)[(neutral, adduct)]


def _own_of(src, neutral, adduct):
    """The pair's own heavy line elements as the strict rule reads them (`_own_line_read`, `_own_line_elements`)."""
    pf = os.path.join(src, "per_file")
    per = {f: pd.read_csv(os.path.join(pf, f), low_memory=False) for f in sorted(os.listdir(pf))}
    f = pooled(per, resolution=TOF)[(neutral, adduct)]
    hv = EV._pair_heavy_lines({k: EV.trim(v) for k, v in per.items()}, TOF)
    read = EV._own_line_read(neutral, adduct, f.ion, f.lined_elements,
                             hv.get((neutral, adduct)))
    return EV._own_line_elements(f.evidence_level, read)


def test_a_chloride_reagent_line_on_a_cl_free_neutral_is_out_of_the_strict_set(tmp_path):
    """[M+Cl]- of a Cl-free neutral with a 37Cl line: the line is the reagent's, and the pair is not flagged as
    reagent-only, so only the element-of-the-neutral test keeps it out."""
    nf = "C8H14O2"
    src = _one_pair_run(tmp_path, [m0("p", nf, adduct="[M+Cl]-", ion="C8H14O2Cl"), child("p1", "p", "37Cl", 320.0)],
                        nf, "[M+Cl]-")
    f = _pair_facts(src, nf, "[M+Cl]-")
    assert "Cl" in str(f.lined_elements).split("|") and not EV.truthy(f.reagent_only_iso)
    assert "Cl" not in str(f.multiline_elements).split("|")
    assert nf in EV.vote_cross_neutrals([src])
    members = []
    assert nf not in EV.vote_cross_neutrals([src], strict=True, members=members)
    assert members == []


def test_a_polybrominated_neutral_on_its_bromide_adduct_is_in_by_the_majority_rule(tmp_path):
    """CHBr3 as [M+Br]-: the neutral holds 3 of the ion's 4 Br, so its in-band 81Br line is the neutral's (the
    majority rule) although the pair's satellite is flagged as possibly the reagent halogen's own."""
    nf = "CHBr3"
    src = _one_pair_run(tmp_path, [m0("p", nf, adduct="[M+Br]-", ion="CHBr4"), child("p1", "p", "81Br+1", 2900.0)],
                        nf, "[M+Br]-")
    f = _pair_facts(src, nf, "[M+Br]-")
    assert "Br" in str(f.multiline_elements).split("|") and EV.truthy(f.reagent_only_iso)
    assert nf in EV.vote_cross_neutrals([src])
    got, members = _strict(src)
    assert nf in got and members[0]["fact"] == "81Br line of the neutral on [M+Br]-"


def test_a_refuted_reading_with_its_own_line_is_out_of_the_strict_set(tmp_path):
    """A 5b reading (engine confidence Low) of a Cl neutral with its own 37Cl line, Assigned in the merged ledger."""
    nf = "C8H13ClO2"
    src = _one_pair_run(tmp_path, [m0("q", nf, ion="C8H12ClO2", confidence="Low"), child("q1", "q", "37Cl", 320.0)],
                        nf, "[M-H]-")
    f = _pair_facts(src, nf, "[M-H]-")
    assert str(f.evidence_level).startswith("5b") and "Cl" in str(f.multiline_elements).split("|")
    assert not EV.truthy(f.reagent_only_iso)
    assert nf not in EV.vote_cross_neutrals([src], strict=True)


def test_sources_the_strict_rule_cannot_class_are_recorded(tmp_path):
    src = _partner(tmp_path)
    csv = os.path.join(src, "per_file", "f1_ledger.csv")            # a per-file ledger CSV: no width model
    legacy = tmp_path / "legacy"                                    # a TOF run dir with a merged ledger only
    legacy.mkdir()
    pd.DataFrame([{"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned", "role": None,
                   "evidence_level": "4b", "evidence_axes": "files:3"}]).drop(columns="role").to_csv(
        legacy / "merged_ledger.csv", index=False)
    (legacy / "batch_summary.json").write_text(json.dumps({"resolution": TOF}))
    unclassed = []
    got = EV.vote_cross_neutrals([src, csv, str(legacy)], strict=True, unclassed=unclassed)
    assert got == EV.vote_cross_neutrals([src], strict=True) | EV.vote_cross_neutrals([csv, str(legacy)])
    assert [(u["source"], u["reason"]) for u in unclassed] == [
        ("f1_ledger", EV.CROSS_STRICT_UNCLASSED["no_width_model"]),
        ("legacy", EV.CROSS_STRICT_UNCLASSED["merged_only"])]
    assert [u["read_by"] for u in unclassed] == ["default rule", "stored levels"]
    off = []
    EV.vote_cross_neutrals([csv, str(legacy)], unclassed=off)
    assert off == []                                                # nothing recorded with the switch off


def test_the_switch_without_a_corroborate_source_is_refused(tmp_path):
    with pytest.raises(ValueError, match="corroborate"):
        AB.run(out_dir=str(tmp_path), cross_set_strict=True)
    with pytest.raises(ValueError, match="corroborate"):
        AB.run(out_dir=str(tmp_path), cross_set_strict=True, corroborate=[])
    assert list(tmp_path.iterdir()) == []                          # refused before any work


# --------------------------------------------------------------------------- the decided rule: a curated identity of
# the merged verdict counts; the line (or the identity) and the Assigned tier sit on the same merged row by default


def _run(tmp_path, rows, merged_rows, name="partner", levels=True, drop=()):
    """A TOF-class run dir of one per-file ledger (`rows`) and a merged ledger of the real column set
    (`merged_rows`: dicts of neutral_formula / adduct / tier and, optionally, evidence_level -- 5a when not given --
    and context; `levels` False writes no evidence_level column at all, `drop` leaves out further columns)."""
    run = tmp_path / name
    (run / "per_file").mkdir(parents=True)
    ledger(rows).to_csv(run / "per_file" / "f1_ledger.csv", index=False)
    _merged_csv(merged_rows, run / "merged_ledger.csv",
                drop=tuple(drop) + (() if levels else ("evidence_level",)))
    (run / "batch_summary.json").write_text(json.dumps({"resolution": TOF}))
    return str(run)


def _strict(src, scope="row"):
    members = []
    got = EV.vote_cross_neutrals([src], strict=True, members=members, scope=scope)
    assert got <= EV.vote_cross_neutrals([src])                     # the strict set never exceeds the default
    return got, members


CURATED = "C6H5NO3"            # a curated identity in the per-file reading (known:nitroaromatic)


def _curated_rows():
    return [m0("p", CURATED, ion="C6H4NO3", method="known:nitroaromatic")]


#: the curated-list identity of a merged row as the levels write it to the merged `context` column (synthetic
#: entries in the real forms): a registry named entry of a compound-scope family (the registry source lifts), a
#: reference-list named entry of a snapshot whose source lifts in the committed roles (keller2008) beside a bare one
CTX_NAMED = "registry:nitroaromatic = 4-nitrophenol"
CTX_REFLIST = "reflist:contaminants_keller2008 = Some acid, SA (anion); reflist:other_list"
#: entries the strict route never counts: a registry class entry (formula-only tag, whatever its family: the
#: perfluoroacid series, the chlorinated-paraffin grid), a bare reference list, a generic registry label (counts,
#: never lifts), a named entry of a count-role snapshot (S22 via --lists, Wennberg by keyword) or an unmapped one
CTX_CLASS = "registry:perfluoroacid"
CTX_CP_CLASS = "registry:chlorinated_paraffin"
CTX_BARE_REFLIST = "reflist:other_list"
CTX_GENERIC = "registry:nitroaromatic = nitrophenol"
CTX_COUNT = "reflist:norman_sle_s22_epacons = Some listed chemical"
CTX_WENNBERG = "reflist:isoprene_ox_wennberg2018 = ISOPOOH"
CTX_UNMAPPED = "reflist:contaminants_x = Some acid, SA (anion)"
CTX_NOT_COUNTED = (CTX_CLASS, CTX_CP_CLASS, CTX_BARE_REFLIST, CTX_GENERIC, CTX_COUNT, CTX_WENNBERG, CTX_UNMAPPED,
                   "registry:nitroaromatic = dinitrocresol", "registry:nitroaromatic = nitrocatechol",
                   f"{CTX_CLASS}; {CTX_GENERIC}; {CTX_COUNT}")


def _listed(tier="Assigned", level="5a", context=CTX_NAMED, adduct="[M-H]-", neutral=None):
    return {"neutral_formula": neutral or CURATED, "adduct": adduct, "tier": tier, "evidence_level": level,
            "context": context, "context_source": "registry:nitroaromatic: pass-0 registry (negative)",
            "tags": "suspect match", "claim": "tentative"}


@pytest.mark.parametrize("context, fact", [
    (CTX_NAMED, "curated list registry:nitroaromatic = 4-nitrophenol (named) on [M-H]-"),
    (CTX_REFLIST, "curated list reflist:contaminants_keller2008 = Some acid, SA (anion) (named) on [M-H]-")])
@pytest.mark.parametrize("level", ["5a", "4c", "2c"])
def test_a_curated_list_identity_on_an_assigned_merged_row_puts_the_neutral_in_without_a_line(tmp_path, context,
                                                                                              fact, level):
    """The merged row records the list in `context` (the levels never write 1 / 2a / 2b / 3a to a merged ledger);
    any unrefuted level of an Assigned row carries it."""
    src = _run(tmp_path, _curated_rows(), [_listed(level=level, context=context)])
    assert _own_of(src, CURATED, "[M-H]-") == ""                                  # no own line
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED in got and dropped == []
        assert members == [{"source": "partner", "neutral": CURATED, "partner_adduct": "[M-H]-",
                            "partner_tier": "Assigned", "fact": fact}]


def test_a_curated_identity_only_as_a_per_file_private_level_is_out(tmp_path):
    """The per-file reading is curated (private class 2, in the default set); the merged row carries no list."""
    src = _run(tmp_path, _curated_rows(), [_listed(level="4a", context=None)])
    f = _pair_facts(src, CURATED, "[M-H]-")
    assert f.known_fam == "nitroaromatic" and EV._tof_vote_class_of(f.evidence_level, f.evidence_axes,
                                                                    f.lined_elements) == 2
    assert CURATED in EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members = _strict(src, scope)
        assert CURATED not in got and members == []


def test_a_curated_list_identity_on_a_candidate_row_is_out(tmp_path):
    src = _run(tmp_path, _curated_rows(), [_listed(tier="Candidate")])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED not in got and members == []
        assert _drop(dropped, CURATED)["reason_codes"] == ["not_assigned"]


@pytest.mark.parametrize("other", ["5b", "4b"])
def test_a_curated_list_identity_on_a_pair_with_an_assigned_5b_row_is_out(tmp_path, other):
    """The listed row itself at 5b, or a listed 5a row beside an Assigned 5b row of the same pair (and a listed 4b
    row beside it): the per-pair 5b veto holds the curated route too."""
    rows = [_listed(level="5b")] if other == "5b" else [_listed(), _listed(level="5b", context=None),
                                                        _listed(level="4b")]
    src = _run(tmp_path, _curated_rows(), rows)
    view = EV._merged_strict_view(pd.read_csv(os.path.join(src, "merged_ledger.csv"), low_memory=False))
    assert view["curated"] == {} and view["refuted"] == {(CURATED, "[M-H]-")}
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED not in got and members == []
        assert _drop(dropped, CURATED)["reason_codes"] == ["merged_refuted"]


def test_the_curated_view_reads_the_context_column_not_the_merged_level(tmp_path):
    def view(**kw):
        return EV._merged_strict_view(pd.DataFrame([_listed(**kw)]).reindex(columns=MERGED_COLUMNS))

    for lv in ("1", "2a", "2b", "3a", "2c", "3b", "3c", "4a", "4b", "4c", "5a", "reagent"):
        v = view(level=lv, context=None)                                  # a level alone is never the identity
        assert v["curated"] == {} and v["rows"] == {(CURATED, "[M-H]-")} and v["refuted"] == set()
    for cx in ("", "suspect match: C6H5NO3 [M-H]-", "known:nitroaromatic", "dsstox"):
        assert view(context=cx)["curated"] == {}                          # not a list entry of the context column
    assert view(context=CTX_NAMED)["curated"] == {CURATED: [("[M-H]-", CTX_NAMED + " (named)")]}
    assert view(context=CTX_REFLIST, level="4b")["curated"] == {
        CURATED: [("[M-H]-", "reflist:contaminants_keller2008 = Some acid, SA (anion) (named)")]}
    for cx in CTX_NOT_COUNTED:                                            # listed, but not counted: recorded
        v = view(context=cx)
        assert v["curated"] == {} and v["listed_uncounted"] == {CURATED: ["[M-H]-"]}, cx
    # a merged row at 5b backs nothing: it is in no row, tier or curated set of the view
    assert view(level="5b") == {"at_tier": {}, "rows": set(), "curated": {}, "listed_uncounted": {},
                                "refuted": {(CURATED, "[M-H]-")}, "no_levels": False, "no_context": False}


def test_curated_entries_reads_the_list_ids_as_the_levels_write_them():
    E = EV.curated_entries
    assert E("registry:perfluoroacid") == ["registry:perfluoroacid"]
    assert E("registry:atmospheric = nitric acid") == ["registry:atmospheric = nitric acid"]
    assert E("reflist:a = Name; with a semicolon; registry:b") == ["reflist:a = Name; with a semicolon",
                                                                   "registry:b"]
    for blank in ("", None, float("nan"), pd.NA, "suspect match: X", "dsstox"):
        assert E(blank) == []


SPLIT = "C8H13ClO2"            # Assigned only as [M+Br]- (the reagent's 81Br line); its own 37Cl line on [M-H]-


def _split_rows():
    return [m0("b", SPLIT, adduct="[M+Br]-", ion="C8H13ClO2Br"), child("b1", "b", "81Br+1", 950.0),
            m0("h", SPLIT, ion="C8H12ClO2"), child("h1", "h", "37Cl", 320.0)]


def test_the_line_on_a_candidate_row_of_a_neutral_assigned_on_another_adduct_needs_the_neutral_scope(tmp_path):
    src = _run(tmp_path, _split_rows(),
               [{"neutral_formula": SPLIT, "adduct": "[M+Br]-", "tier": "Assigned"},
                {"neutral_formula": SPLIT, "adduct": "[M-H]-", "tier": "Candidate"}])
    assert _own_of(src, SPLIT, "[M+Br]-") == ""
    assert _own_of(src, SPLIT, "[M-H]-") == "Cl"
    got, members = _strict(src, "row")
    assert SPLIT not in got and members == []
    got, members = _strict(src, "neutral")
    assert SPLIT in got
    assert members == [{"source": "partner", "neutral": SPLIT, "partner_adduct": "[M+Br]-",
                        "partner_tier": "Assigned", "fact": "37Cl line of the neutral on [M-H]-"}]


def test_the_line_and_the_assigned_tier_on_the_same_row_count_under_both_scopes(tmp_path):
    src = _run(tmp_path, _split_rows(),
               [{"neutral_formula": SPLIT, "adduct": "[M+Br]-", "tier": "Candidate"},
                {"neutral_formula": SPLIT, "adduct": "[M-H]-", "tier": "Assigned"}])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members = _strict(src, scope)
        assert SPLIT in got
        assert members == [{"source": "partner", "neutral": SPLIT, "partner_adduct": "[M-H]-",
                            "partner_tier": "Assigned", "fact": "37Cl line of the neutral on [M-H]-"}]


def test_a_line_of_an_element_outside_the_vote_set_puts_no_neutral_in_the_strict_set(tmp_path):
    """A 34S line of C8H14O4S and a 13C line of C8H14O4, both the neutral's own and both Assigned in the merged
    ledger: only the {Cl, Br} filter keeps them out."""
    s_nf, c_nf = "C8H14O4S", "C8H14O4"
    src = _run(tmp_path, [m0("s", s_nf, ion="C8H13O4S"), child("s1", "s", "34S", 45.0),
                          m0("c", c_nf, ion="C8H13O4"), child("c1", "c", "13C+1", 89.0)],
               [{"neutral_formula": s_nf, "adduct": "[M-H]-", "tier": "Assigned"},
                {"neutral_formula": c_nf, "adduct": "[M-H]-", "tier": "Assigned"}])
    fs, fc = _pair_facts(src, s_nf, "[M-H]-"), _pair_facts(src, c_nf, "[M-H]-")
    assert "S" in str(fs.multiline_elements).split("|") and "C" in str(fc.multiline_elements).split("|")
    assert not str(fs.evidence_level).startswith("5b") and not str(fc.evidence_level).startswith("5b")
    assert not EV.truthy(fs.reagent_only_iso) and not EV.truthy(fc.reagent_only_iso)
    for scope in EV.CROSS_STRICT_SCOPES:
        # the set alone first (no member records asked for), so the set itself decides the case
        assert not {s_nf, c_nf} & EV.vote_cross_neutrals([src], strict=True, scope=scope)
        got, members = _strict(src, scope)
        assert s_nf not in got and c_nf not in got and members == []


def test_every_partner_of_this_file_gives_a_strict_set_inside_the_default_set(tmp_path):
    src = _partner(tmp_path)
    for scope in EV.CROSS_STRICT_SCOPES:
        got, _ = _strict(src, scope)
        assert got == {OWN_LINE}


def test_the_scope_is_checked(tmp_path):
    with pytest.raises(ValueError, match="scope"):
        EV.vote_cross_neutrals([_partner(tmp_path)], strict=True, scope="adduct")
    with pytest.raises(ValueError, match="cross_set_strict_scope"):
        AB.run(out_dir=str(tmp_path / "a"), corroborate=["x"], cross_set_strict_scope="neutral")
    with pytest.raises(ValueError, match="cross_set_strict_scope"):
        AB.run(out_dir=str(tmp_path / "b"), corroborate=["x"], cross_set_strict=True, cross_set_strict_scope="adduct")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_the_scope_is_recorded_in_the_manifest_and_kept_as_a_run_argument():
    from peaky import pipeline as PL
    from peaky.io import replay as RP
    assert "cross_set_strict" not in PL._switch_record({"evidence_levels": {"n_corroborate": 0}})
    rec = PL._switch_record({"evidence_levels": {"cross_set_strict": {"on": True, "scope": "neutral"}}})
    assert rec["cross_set_strict"] == {"on": True, "scope": "neutral"}
    rec = PL._switch_record({"evidence_levels": {"cross_set_strict": {"on": True}}})
    assert rec["cross_set_strict"] == {"on": True, "scope": "row"}                 # absent = row
    kept, dropped = RP._accepted({"cross_set_strict": True, "cross_set_strict_scope": "neutral"})
    assert kept == {"cross_set_strict": True, "cross_set_strict_scope": "neutral"} and dropped == []


# --------------------------------------------------------------------------- the strict rule only narrows: a neutral
# enters the strict set only if the default rule holds it too; the curated merged route is one of the strict criteria,
# never a way in. Every strict call in this file is checked against the default set of the same sources.

_VOTE = EV.vote_cross_neutrals


@pytest.fixture(autouse=True)
def _every_strict_set_is_inside_the_default_set(monkeypatch):
    def checked(sources, *, strict=False, **kw):
        got = _VOTE(sources, strict=strict, **kw)
        if strict:
            default = _VOTE(sources)
            assert got <= default, f"strict adds {sorted(got - default)} to the default set"
        return got

    monkeypatch.setattr(EV, "vote_cross_neutrals", checked)


def _strict_with_dropped(src, scope="row"):
    members, dropped = [], []
    got = EV.vote_cross_neutrals([src], strict=True, members=members, dropped=dropped, scope=scope)
    default = EV.vote_cross_neutrals([src])
    # the record names exactly what the strict rule takes away from the default set
    assert {d["neutral"] for d in dropped} == default - got
    assert {m["neutral"] for m in members} == got
    return got, members, dropped


def test_a_curated_list_identity_over_a_class_0_per_file_reading_is_out(tmp_path):
    """A listed merged 5a row (Assigned) over a per-file 4b with no heavy line and no curated per-file level (vote
    class 0): the default rule does not hold it, so the curated-list identity cannot bring it in."""
    src = _run(tmp_path, [m0("p", CURATED, ion="C6H4NO3")],
               [_listed()])
    f = _pair_facts(src, CURATED, "[M-H]-")
    assert str(f.evidence_level).startswith("4b")
    assert EV._tof_vote_class_of(f.evidence_level, f.evidence_axes, f.lined_elements) == 0
    assert CURATED not in EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED not in got and members == [] and dropped == []


def test_a_curated_list_identity_with_no_per_file_pair_is_out(tmp_path):
    """A listed Assigned merged row for a neutral no per-file ledger of the run carries."""
    nf = "C7H6O2"
    src = _run(tmp_path, [m0("q", "C8H14O4", ion="C8H13O4")],
               [_listed(neutral=nf, context=CTX_NAMED),
                {"neutral_formula": "C8H14O4", "adduct": "[M-H]-", "tier": "Assigned", "evidence_level": "4b"}])
    assert EV._merged_strict_view(pd.read_csv(os.path.join(src, "merged_ledger.csv")))["curated"] == {
        nf: [("[M-H]-", CTX_NAMED + " (named)")]}
    assert nf not in EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert nf not in got and members == [] and dropped == []


def test_a_curated_list_identity_over_a_refuted_per_file_reading_is_out(tmp_path):
    """A listed Assigned merged row over a per-file 5b (engine confidence Low) of a curated reading."""
    src = _run(tmp_path, [m0("p", CURATED, ion="C6H4NO3", method="known:nitroaromatic", confidence="Low")],
               [_listed()])
    f = _pair_facts(src, CURATED, "[M-H]-")
    assert str(f.evidence_level).startswith("5b")
    assert CURATED not in EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED not in got and members == [] and dropped == []


# --------------------------------------------------------------------------- the attribution record: every neutral
# the default set holds and the strict set leaves out, with its reason


def _drop(dropped, nf):
    rec = [d for d in dropped if d["neutral"] == nf]
    assert len(rec) == 1, dropped
    return rec[0]


def test_the_dropped_record_names_the_reagent_line_and_the_unassigned_neutral(tmp_path):
    src = _partner(tmp_path)
    got, _, dropped = _strict_with_dropped(src)
    assert got == {OWN_LINE}
    R = EV.CROSS_STRICT_DROP_REASONS
    assert dropped == [
        {"source": "partner", "neutral": REAGENT_LINE, "partner_adduct": "[M+Br]-",
         "reason": R["reagent_line_only"], "reason_codes": ["reagent_line_only"]},
        {"source": "partner", "neutral": OWN_CANDIDATE, "partner_adduct": "[M-H]-",
         "reason": R["not_assigned"], "reason_codes": ["not_assigned"]}]
    assert R["not_assigned"] == "not Assigned in the partner's merged ledger"
    assert R["reagent_line_only"] == "reagent line only"


def test_the_chloride_reagents_37cl_line_on_a_cl_free_neutral_reads_as_the_bromide_analogue(tmp_path):
    """[M+Cl]- of a Cl-free neutral with the reagent's 37Cl line: the same reason code as the reagent's 81Br line on
    [M+Br]- of a Br-free neutral ('reagent line only'), although the file did not flag the chloride line."""
    nf = "C8H14O2"
    src = _one_pair_run(tmp_path, [m0("p", nf, adduct="[M+Cl]-", ion="C8H14O2Cl"), child("p1", "p", "37Cl", 320.0)],
                        nf, "[M+Cl]-")
    assert not EV.truthy(_pair_facts(src, nf, "[M+Cl]-").reagent_only_iso)
    _, _, dropped = _strict_with_dropped(src)
    rec = _drop(dropped, nf)
    assert rec["partner_adduct"] == "[M+Cl]-" and rec["reason_codes"] == ["reagent_line_only"]
    assert rec["reason"] == "reagent line only"
    br = _one_pair_run(tmp_path / "br", [m0("p", nf, adduct="[M+Br]-", ion="C8H14O2Br"),
                                         child("p1", "p", "81Br+1", 950.0)], nf, "[M+Br]-")
    _, _, dropped_br = _strict_with_dropped(br)
    assert _drop(dropped_br, nf)["reason_codes"] == rec["reason_codes"]


def test_the_dropped_record_names_an_element_neither_the_neutral_nor_the_ion_carries():
    """A heavy line of an element neither in the neutral nor in the ion (a Cl line on a Cl-free [M+Br]- ion) is
    'element not the neutral's'; the same element on the chloride adduct is the reagent's."""
    def table(adduct, ion):
        return pd.DataFrame({"neutral_formula": ["C8H14O2"], "evidence_level": ["4b"], "lined_elements": ["Cl"],
                             "reagent_only_iso": [False], "ion": [ion]})

    view = {"at_tier": {"C8H14O2": ["x"]}, "rows": set(), "curated": {}, "refuted": set()}
    for adduct, ion, code in (("[M+Br]-", "C8H14O2Br-", "element_not_the_neutrals"),
                              ("[M+Br]-", None, "element_not_the_neutrals"),
                              ("[M+Cl]-", "C8H14O2Cl-", "reagent_line_only"),
                              ("[M+Cl]-", None, "reagent_line_only")):
        rec, = EV._strict_dropped(table(adduct, ion), [1], [""], [{}], [False], [adduct], {"C8H14O2"}, view)
        assert rec["reason_codes"] == [code], (adduct, ion)


def test_the_dropped_record_names_a_curated_level_held_only_per_file(tmp_path):
    src = _run(tmp_path, _curated_rows(),
               [{"neutral_formula": CURATED, "adduct": "[M-H]-", "tier": "Assigned", "evidence_level": "4a"}])
    for scope in EV.CROSS_STRICT_SCOPES:
        _, _, dropped = _strict_with_dropped(src, scope)
        rec = _drop(dropped, CURATED)
        assert rec["partner_adduct"] == "[M-H]-" and rec["reason_codes"] == ["curated_per_file_only"]
        assert rec["reason"] == "curated only per-file"


def test_the_dropped_record_names_the_own_line_on_a_row_that_is_not_assigned(tmp_path):
    src = _run(tmp_path, _split_rows(),
               [{"neutral_formula": SPLIT, "adduct": "[M+Br]-", "tier": "Assigned"},
                {"neutral_formula": SPLIT, "adduct": "[M-H]-", "tier": "Candidate"}])
    _, _, dropped = _strict_with_dropped(src, "row")
    rec = _drop(dropped, SPLIT)
    assert rec["partner_adduct"] == "[M+Br]-|[M-H]-"
    assert "line_not_on_assigned_row" in rec["reason_codes"]
    assert "own-element line not on an Assigned row (scope row)" in rec["reason"]
    got, _, dropped = _strict_with_dropped(src, "neutral")           # the neutral scope keeps it
    assert SPLIT in got and dropped == []


def test_the_dropped_record_names_a_refuted_own_line(tmp_path):
    """The neutral is held by default through the reagent's 81Br line on [M+Br]-; its own 37Cl line on [M-H]-
    sits on a refuted (5b) reading, so the strict rule has nothing of its own to count."""
    rows = [m0("b", SPLIT, adduct="[M+Br]-", ion="C8H13ClO2Br"), child("b1", "b", "81Br+1", 950.0),
            m0("h", SPLIT, ion="C8H12ClO2", confidence="Low"), child("h1", "h", "37Cl", 320.0)]
    src = _run(tmp_path, rows, [{"neutral_formula": SPLIT, "adduct": "[M+Br]-", "tier": "Assigned"},
                                {"neutral_formula": SPLIT, "adduct": "[M-H]-", "tier": "Assigned"}])
    fh = _pair_facts(src, SPLIT, "[M-H]-")
    assert str(fh.evidence_level).startswith("5b") and "Cl" in str(fh.lined_elements).split("|")
    for scope in EV.CROSS_STRICT_SCOPES:
        _, _, dropped = _strict_with_dropped(src, scope)
        rec = _drop(dropped, SPLIT)
        assert rec["partner_adduct"] == "[M+Br]-"                    # the only pair the default rule holds
        assert "refuted" in rec["reason_codes"] and "5b" in rec["reason"].split("; ")


def test_nothing_is_dropped_or_recorded_with_the_switch_off(tmp_path):
    src = _partner(tmp_path)
    dropped = []
    EV.vote_cross_neutrals([src], dropped=dropped)
    assert dropped == []


def test_the_batch_summary_records_the_dropped_neutrals_only_with_the_switch_on(tmp_path, monkeypatch):
    from peaky.assignment import assign as A
    from peaky.assignment import cleanup as CL
    from peaky.assignment.passes import postprocess as PP
    from peaky.io import io_mascope as IO
    from tests.test_ion_only import MZ_PARENT, _batch_table, _cfg, _ledger

    def fake_assign(sid, context="ambient-air", **kw):
        led = _ledger()
        CL.commit_ion_only_electron_attachment(led, _cfg(), log=lambda *a: None)
        PP.complete_isotope_envelopes(led, _cfg(), log=lambda *a: None)
        EV.apply_levels(led)
        return {"ledger": led, "stats": {"noise_edge_cps": 4.0, "height_gate_cps": 10.0,
                                         "degeneracy_cal": {"mu": 0.0, "sigma": 0.3}},
                "plausibility_audit": [], "summaries": {}, "problems": []}

    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pd.DataFrame(
        {"peak_id": ["A"], "mz": [MZ_PARENT], "height": [1.0e5]}))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A, "run", fake_assign)
    src = _partner(tmp_path)
    pk = _batch_table({f"a{i}": list(range(100, 120)) + list(range(200 + 20 * i, 220 + 20 * i)) for i in range(4)})
    kw = dict(peaks=pk, ts_peaks=pk, reagent="NO3", batch="test batch", k_min=2, k_max=3, min_gain=0.0, n_jobs=1,
              corroborate=[src], log=lambda *a: None)
    AB.run(out_dir=str(tmp_path / "on"), cross_set_strict=True, **kw)
    rec = json.load(open(tmp_path / "on" / "batch_summary.json"))["evidence_levels"]["cross_set_strict"]
    assert rec["n_dropped"] == 2 and [d["neutral"] for d in rec["dropped"]] == [REAGENT_LINE, OWN_CANDIDATE]
    assert {d["source"] for d in rec["dropped"]} == {"partner"}
    assert [d["reason"] for d in rec["dropped"]] == [EV.CROSS_STRICT_DROP_REASONS["reagent_line_only"],
                                                      EV.CROSS_STRICT_DROP_REASONS["not_assigned"]]
    assert rec["n_members"] == 1 and rec["members"][0]["neutral"] == OWN_LINE
    assert rec["n_member_neutrals"] == 1 and rec["n_dropped_neutrals"] == 2
    assert rec["members_not_judged"] == [] and rec["n_not_judged_neutrals"] == 0
    from peaky.assignment import reflists as RL
    assert rec["list_roles_used"] == [{"source": "partner", "list_roles": "in_force",
                                       "roles_sha256": RL.roles_in_force().sha256}]
    AB.run(out_dir=str(tmp_path / "off"), **kw)
    off = json.load(open(tmp_path / "off" / "batch_summary.json"))["evidence_levels"]
    assert "cross_set_strict" not in off


# --------------------------------------------------------------------------- a seeded randomised property: on random
# synthetic TOF partners the strict set is the default set narrowed by the rule, and the records match it

# (neutral, adduct, ion, satellite label, satellite height)
_PROP_PAIRS = [("C8H14O2", "[M+Br]-", "C8H14O2Br", "81Br+1", 950.0),      # the reagent's 81Br only
               ("C8H13ClO2", "[M-H]-", "C8H12ClO2", "37Cl", 320.0),       # its own 37Cl
               ("C8H13ClO2", "[M+Br]-", "C8H13ClO2Br", "81Br+1", 950.0),
               ("C9H15ClO2", "[M-H]-", "C9H14ClO2", "37Cl", 320.0),
               ("C8H14O2", "[M+Cl]-", "C8H14O2Cl", "37Cl", 320.0),        # a Cl line on a Cl-free neutral
               ("CHBr3", "[M+Br]-", "CHBr4", "81Br+1", 2900.0),
               ("C6H5NO3", "[M-H]-", "C6H4NO3", None, None),              # curated per-file when the method says so
               ("C8H14O4", "[M-H]-", "C8H13O4", None, None)]
_PROP_EXTRA = [("C7H6O2", "[M-H]-"), ("C8H13ClO2", "[M+Cl]-")]           # merged rows with no per-file pair
_PROP_TIERS = ["Assigned", "Assigned", "Candidate", "assigned"]
_PROP_LEVELS = ["", "", "1", "2a", "2b", "3a", "3c", "4a", "4b", "4c", "5a", "5a", "5b", "reagent"]
_PROP_CONTEXTS = ["", "", "", CTX_CLASS, CTX_NAMED, CTX_REFLIST, CTX_CP_CLASS, CTX_BARE_REFLIST, CTX_GENERIC, CTX_COUNT,
                  CTX_WENNBERG, CTX_UNMAPPED,
                  "suspect match: X", "dsstox"]


def _prop_partner(tmp_path, rng, name):
    run = tmp_path / name
    (run / "per_file").mkdir(parents=True)
    files, present = [[], []], []
    for j, (nf, ad, ion, lab, h) in enumerate(_PROP_PAIRS):
        if rng.random() > 0.65:
            continue
        kw = {}
        if rng.random() < 0.2:
            kw["confidence"] = "Low"
        if nf == CURATED and rng.random() < 0.6:
            kw["method"] = "known:nitroaromatic"
        if rng.random() < 0.15:
            kw["tier"] = "Candidate"
        rows = [m0(f"p{j}", nf, adduct=ad, ion=ion, **kw)]
        if lab and rng.random() < 0.8:
            rows.append(child(f"p{j}c", f"p{j}", lab, h))
        files[rng.randrange(2)].extend(rows)
        present.append((nf, ad))
    if not any(files):
        files[0] = [m0("z", "C8H14O4", ion="C8H13O4")]
        present.append(("C8H14O4", "[M-H]-"))
    for k, rows in enumerate(files):
        if rows:
            ledger(rows).to_csv(run / "per_file" / f"f{k}_ledger.csv", index=False)
    merged = [{"neutral_formula": nf, "adduct": ad, "tier": rng.choice(_PROP_TIERS),
               "evidence_level": rng.choice(_PROP_LEVELS), "context": rng.choice(_PROP_CONTEXTS)}
              for nf, ad in sorted(set(present)) + [e for e in _PROP_EXTRA if rng.random() < 0.5]
              if rng.random() < 0.9]
    _merged_csv(merged or [{"neutral_formula": "C1", "adduct": "[M-H]-", "tier": "Candidate",
                            "evidence_level": ""}], run / "merged_ledger.csv")
    (run / "batch_summary.json").write_text(json.dumps({"resolution": TOF}))
    return str(run)


def _prop_expected(src, scope):
    """The rule restated from the pooled facts: the default set (vote class >= 1 on a pair that is not ion-only)
    AND (an own heavy line held under `scope` OR a curated-list entry in the context of an Assigned row, when the
    ledger has a level on some row); a merged row at 5b
    backs nothing."""
    pf = os.path.join(src, "per_file")
    per = {f: pd.read_csv(os.path.join(pf, f), low_memory=False) for f in sorted(os.listdir(pf))}
    pairs = EV._series_pooled({k: EV.trim(f) for k, f in per.items()}, cross=None, resolution=TOF)
    hv = EV._pair_heavy_lines({k: EV.trim(f) for k, f in per.items()}, TOF)
    mg = pd.read_csv(os.path.join(src, "merged_ledger.csv"), low_memory=False).fillna("")
    assigned = mg["tier"] == "Assigned"
    is_5b = mg["evidence_level"].astype(str) == "5b"
    r5 = mg[assigned & is_5b]
    refuted = {(str(n), str(d)) for n, d in zip(r5["neutral_formula"], r5["adduct"])}
    a = mg[assigned & ~is_5b]
    # one Assigned 5b row of a pair vetoes the pair (its other Assigned rows back nothing either)
    rows = {(str(n), str(d)) for n, d in zip(a["neutral_formula"], a["adduct"])} - refuted
    at = {n for n, _ in rows}
    # levels read on the Assigned rows (on every row when none is Assigned)
    lv_rows = mg[assigned] if assigned.any() else mg
    any_level = bool((lv_rows["evidence_level"].astype(str).str.strip() != "").any())

    def counts(cx):
        # a named entry ('<id> = <name>') of a lift-role source in the committed roles (the registry, the keller2008
        # snapshot), not a generic registry label; a class entry, a count-role or unmapped snapshot never counts
        ents = [e.strip() for e in re.split(r";\s*(?=(?:reflist|registry):)", str(cx))]
        lift = ("registry:", "reflist:contaminants_keller2008 = ")
        generic = {"nitrophenol", "nitrocatechol", "dinitrocresol"}
        return any(e.startswith(lift) and " = " in e and e.split(" = ", 1)[1].strip() not in generic for e in ents)
    cur = {str(n) for n, d, cx, lv in zip(a["neutral_formula"], a["adduct"], a["context"], a["evidence_level"])
           if any_level and str(lv).strip() not in ("", "reagent") and counts(cx)
           and (str(n), str(d)) not in refuted}
    default, own_held = set(), set()
    for r in pairs.itertuples(index=False):
        if bool(r.ion_only):
            continue
        nf, ad = str(r.neutral_formula), ("" if pd.isna(r.adduct) else str(r.adduct))
        if EV._tof_vote_class_of(r.evidence_level, r.evidence_axes, r.lined_elements) >= 1:
            default.add(nf)
        read = EV._own_line_read(nf, ad, r.ion, r.lined_elements, hv.get((nf, ad)))
        if EV._own_line_elements(r.evidence_level, read):
            if (scope == "neutral" and nf in at and (nf, ad) not in refuted) or (scope == "row" and (nf, ad) in rows):
                own_held.add(nf)
    return default, default & (own_held | cur), at


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("scope", ["row", "neutral"])
def test_random_partners_give_a_strict_set_inside_the_default_set_with_matching_records(tmp_path, seed, scope):
    rng = random.Random(seed)
    srcs = [_prop_partner(tmp_path, rng, f"partner{i}") for i in range(rng.choice([1, 2]))]
    vote = EV.vote_cross_neutrals
    default = vote(srcs)
    members, dropped = [], []
    strict = vote(srcs, strict=True, members=members, dropped=dropped, scope=scope)
    assert strict <= default
    kept, gone = set(), []
    for s in srcs:
        d1, k1, at = _prop_expected(s, scope)
        assert vote([s]) == d1
        m1, dr1 = [], []
        s1 = vote([s], strict=True, members=m1, dropped=dr1, scope=scope)
        assert s1 == k1, (seed, scope, s1, k1)
        assert {m["neutral"] for m in m1} == s1 and len(m1) == len(s1)
        assert [d["neutral"] for d in dr1] == sorted(d1 - s1)
        for d in dr1:
            codes = d["reason_codes"]
            assert codes and set(codes) <= set(EV.CROSS_STRICT_DROP_REASONS)
            assert codes == [c for c in EV.CROSS_STRICT_DROP_REASONS if c in codes]
            assert d["reason"] == EV.cross_strict_reason_text(codes, d.get("reagent_supplies"))
            assert ("line_could_be_reagents" in codes) == bool(d.get("reagent_supplies"))
            assert d["partner_adduct"]
            if d["neutral"] not in at:                # not held at the tier at all: that reason alone
                assert codes in (["not_assigned"], ["merged_refuted"])
            else:
                assert "not_assigned" not in codes
            if scope == "neutral":
                assert "line_not_on_assigned_row" not in codes
        kept |= s1
        gone += [(os.path.basename(s), n) for n in sorted(d1 - s1)]
    assert strict == kept
    # one record per (source, neutral) a source drops, only for a neutral no source keeps
    assert sorted((d["source"], d["neutral"]) for d in dropped) == sorted(
        (src, n) for src, n in gone if n not in strict)
    assert not {d["neutral"] for d in dropped} & strict


# --------------------------------------------------------------------------- ion-only pairs on the strict path: a
# neutral whose only per-file pair is ion-only is in neither set, whatever its merged row says

ION_ONLY_CURATED = "C10H17ClO2"  # per file only as an ion-only [M]-. with its 37Cl line; merged Assigned, listed
ION_ONLY_PLAIN = "C11H19ClO2"    # per file only as an ion-only [M]-. with its 37Cl line; merged Assigned, no level
BOTH_KINDS = "C8H13ClO2"         # an ion-only [M]-. and an [M-H]- pair, each with its 37Cl line


def _partner_ion_only(tmp_path):
    run = tmp_path / "partner"
    (run / "per_file").mkdir(parents=True)
    io = {"adduct": "[M]-.", "method": "ion_only:electron_attachment"}
    rows = [m0("a", ION_ONLY_CURATED, ion=ION_ONLY_CURATED, **io), child("a1", "a", "37Cl", 320.0),
            m0("b", ION_ONLY_PLAIN, ion=ION_ONLY_PLAIN, **io), child("b1", "b", "37Cl", 320.0),
            m0("c", BOTH_KINDS, ion=BOTH_KINDS, **io), child("c1", "c", "37Cl", 320.0),
            m0("d", BOTH_KINDS, ion="C8H12ClO2"), child("d1", "d", "37Cl", 320.0),
            m0("e", REAGENT_LINE, adduct="[M+Br]-", ion="C8H14O2Br"), child("e1", "e", "81Br+1", 950.0)]
    ledger(rows).to_csv(run / "per_file" / "f1_ledger.csv", index=False)
    _merged_csv([{"neutral_formula": ION_ONLY_CURATED, "adduct": "[M-H]-", "tier": "Assigned", "context": CTX_NAMED},
                 {"neutral_formula": ION_ONLY_PLAIN, "adduct": "[M-H]-", "tier": "Assigned"},
                 {"neutral_formula": BOTH_KINDS, "adduct": "[M-H]-", "tier": "Assigned"},
                 {"neutral_formula": REAGENT_LINE, "adduct": "[M+Br]-", "tier": "Assigned"}],
                run / "merged_ledger.csv")
    (run / "batch_summary.json").write_text(json.dumps({"resolution": TOF}))
    return str(run)


@pytest.mark.parametrize("scope", ["row", "neutral"])
def test_an_ion_only_pair_neither_enters_the_strict_set_nor_leaves_an_empty_drop_record(tmp_path, scope):
    src = _partner_ion_only(tmp_path)
    default = EV.vote_cross_neutrals([src])
    assert ION_ONLY_CURATED not in default and ION_ONLY_PLAIN not in default
    assert {BOTH_KINDS, REAGENT_LINE} <= default
    members, dropped = [], []
    strict = EV.vote_cross_neutrals([src], strict=True, members=members, dropped=dropped, scope=scope)
    assert strict == {BOTH_KINDS}
    assert {m["neutral"] for m in members} == strict and len(members) == len(strict)
    assert [m["partner_adduct"] for m in members] == ["[M-H]-"]
    assert [d["neutral"] for d in dropped] == sorted(default - strict) == [REAGENT_LINE]
    assert all(d["partner_adduct"] for d in dropped)
    assert dropped[0]["partner_adduct"] == "[M+Br]-"


# --------------------------------------------------------------------------- the element of the neutral: a matched
# line of E is the neutral's when the neutral holds more than half of the ion's atoms of E, or when the line
# substitutes more atoms of E than the reagent adduct supplies

MONO_BR = "C3H5BrO2"           # [M+Br]- = Br2: the reagent supplies one Br, the neutral one
DI_BR = "C3H4Br2O2"            # [M+Br]- = Br3: the neutral holds two of three
CL_NEUTRAL = "C7H11ClO3"       # a chloro neutral on [M+Br]-: all the ion's Cl is the neutral's


def _mono_br_rows(two_heavy: bool):
    rows = [m0("p", MONO_BR, adduct="[M+Br]-", ion="C3H5Br2O2", height=1e4), child("p1", "p", "81Br", 19456.0)]
    if two_heavy:
        rows.append(child("p2", "p", "81Br2", 9463.0))
    return rows


def test_a_mono_bromo_neutral_with_its_two_heavy_bromine_line_is_in(tmp_path):
    src = _run(tmp_path, _mono_br_rows(True), [{"neutral_formula": MONO_BR, "adduct": "[M+Br]-", "tier": "Assigned"}])
    f = _pair_facts(src, MONO_BR, "[M+Br]-")
    assert "Br" not in str(f.multiline_elements).split("|")              # the majority rule alone would drop it
    assert _own_of(src, MONO_BR, "[M+Br]-") == "Br"
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert MONO_BR in got and dropped == []
        assert members == [{"source": "partner", "neutral": MONO_BR, "partner_adduct": "[M+Br]-",
                            "partner_tier": "Assigned",
                            "fact": "2x81Br line of the neutral on [M+Br]- (the reagent supplies 1 of Br)"}]


def test_a_mono_bromo_neutral_with_only_the_single_81br_line_is_out_as_a_possible_reagent_line(tmp_path):
    src = _run(tmp_path, _mono_br_rows(False), [{"neutral_formula": MONO_BR, "adduct": "[M+Br]-", "tier": "Assigned"}])
    assert MONO_BR in EV.vote_cross_neutrals([src])
    assert _own_of(src, MONO_BR, "[M+Br]-") == ""
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert MONO_BR not in got and members == []
        rec = _drop(dropped, MONO_BR)
        assert rec["reason_codes"] == ["line_could_be_reagents"]
        assert rec["reason"] == "line could be the reagent's (the reagent supplies 1 of Br)"
        assert rec["reagent_supplies"] == {"Br": 1}


def test_a_dibromo_neutral_on_its_bromide_adduct_is_in_by_the_majority_rule(tmp_path):
    src = _run(tmp_path, [m0("p", DI_BR, adduct="[M+Br]-", ion="C3H4Br3O2", height=1e4),
                          child("p1", "p", "81Br", 29184.0)],
               [{"neutral_formula": DI_BR, "adduct": "[M+Br]-", "tier": "Assigned"}])
    f = _pair_facts(src, DI_BR, "[M+Br]-")
    assert "Br" in str(f.multiline_elements).split("|")
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, _ = _strict_with_dropped(src, scope)
        assert DI_BR in got and members[0]["fact"] == "81Br line of the neutral on [M+Br]-"


def test_a_chloro_neutral_on_a_bromide_adduct_with_its_37cl_line_is_in(tmp_path):
    src = _run(tmp_path, [m0("p", CL_NEUTRAL, adduct="[M+Br]-", ion="C7H11BrClO3", height=1e4),
                          child("p1", "p", "37Cl", 3196.0)],
               [{"neutral_formula": CL_NEUTRAL, "adduct": "[M+Br]-", "tier": "Assigned"}])
    f = _pair_facts(src, CL_NEUTRAL, "[M+Br]-")
    assert "Cl" in str(f.lined_elements).split("|")
    assert _own_of(src, CL_NEUTRAL, "[M+Br]-") == "Cl"
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, _ = _strict_with_dropped(src, scope)
        assert CL_NEUTRAL in got and members[0]["fact"] == "37Cl line of the neutral on [M+Br]-"


def test_the_strict_help_states_the_element_rule():
    from peaky import cli
    sp = cli.build_parser()._subparsers._group_actions[0].choices["batch"]
    text = " ".join(next(a.help for a in sp._actions if "--cross-set-strict" in a.option_strings).split())
    assert "more than half of the ion's atoms" in text
    assert "more atoms of E than the reagent adduct supplies" in text
    assert "5b" in text


# --------------------------------------------------------------------------- the record across several sources and
# the sources the strict rule cannot class


def _two_tof_partners(tmp_path):
    rows = [m0("p", REAGENT_LINE, adduct="[M+Br]-", ion="C8H14O2Br"), child("p1", "p", "81Br+1", 950.0),
            m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0)]
    keep = _run(tmp_path, rows, [{"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned"},
                                 {"neutral_formula": REAGENT_LINE, "adduct": "[M+Br]-", "tier": "Assigned"}],
                name="keeps")
    drop = _run(tmp_path, rows, [{"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Candidate"},
                                 {"neutral_formula": REAGENT_LINE, "adduct": "[M+Br]-", "tier": "Assigned"}],
                name="drops")
    return keep, drop


def test_a_neutral_one_source_keeps_is_never_listed_as_dropped(tmp_path):
    keep, drop = _two_tof_partners(tmp_path)
    for order in ([keep, drop], [drop, keep]):
        dropped = []
        got = EV.vote_cross_neutrals(order, strict=True, dropped=dropped)
        assert OWN_LINE in got
        assert OWN_LINE not in {d["neutral"] for d in dropped}
        # dropped by every source that held it: one record per source, each with its reason
        assert sorted((d["source"], d["neutral"], d["reason_codes"][0]) for d in dropped) == [
            ("drops", REAGENT_LINE, "reagent_line_only"), ("keeps", REAGENT_LINE, "reagent_line_only")]
    alone = []
    EV.vote_cross_neutrals([drop], strict=True, dropped=alone)              # alone, the dropping source lists it
    assert sorted(d["neutral"] for d in alone) == sorted([REAGENT_LINE, OWN_LINE])


def _orbitrap_partner(tmp_path, neutral="C9H16O3"):
    run = tmp_path / "orbi"
    (run / "per_file").mkdir(parents=True)
    ledger([m0("q", neutral, ion="C9H15O3"), child("q1", "q", "13C", 107.0)]).to_csv(
        run / "per_file" / "f1_ledger.csv", index=False)
    pd.DataFrame([{"neutral_formula": neutral, "adduct": "[M-H]-", "tier": "Assigned"}]).to_csv(
        run / "merged_ledger.csv", index=False)
    (run / "batch_summary.json").write_text(json.dumps({"resolution": ORBI}))
    return str(run)


def test_an_orbitrap_partner_under_the_switch_is_recorded_with_the_neutrals_the_default_rule_gave(tmp_path):
    orbi = _orbitrap_partner(tmp_path)
    assert EV.vote_cross_neutrals([orbi]) == {"C9H16O3"}
    unclassed, dropped = [], []
    assert EV.vote_cross_neutrals([orbi], strict=True, unclassed=unclassed, dropped=dropped) == {"C9H16O3"}
    assert dropped == []
    assert unclassed == [{"source": "orbi", "reason": EV.CROSS_STRICT_UNCLASSED["not_tof"].format(klass="Orbitrap"),
                          "reason_code": "not_tof", "read_by": "default rule", "n_neutrals": 1}]
    assert unclassed[0]["reason"].startswith("Orbitrap-class width model")
    off = []
    EV.vote_cross_neutrals([orbi], unclassed=off)
    assert off == []


def test_a_neutral_a_tof_partner_drops_and_an_orbitrap_partner_holds_is_not_listed_as_dropped(tmp_path):
    nf = "C9H16O3"
    tof = _run(tmp_path, [m0("p", nf, adduct="[M+Br]-", ion="C9H16O3Br"), child("p1", "p", "81Br+1", 950.0)],
               [{"neutral_formula": nf, "adduct": "[M+Br]-", "tier": "Assigned"}])
    orbi = _orbitrap_partner(tmp_path, nf)
    dropped, unclassed = [], []
    got = EV.vote_cross_neutrals([tof, orbi], strict=True, dropped=dropped, unclassed=unclassed)
    assert nf in got and dropped == []
    assert [(u["source"], u["reason_code"], u["n_neutrals"]) for u in unclassed] == [("orbi", "not_tof", 1)]
    alone = []
    EV.vote_cross_neutrals([tof], strict=True, dropped=alone)
    assert [d["neutral"] for d in alone] == [nf]


# --------------------------------------------------------------------------- the merged ledger: a 5b row never backs;
# an empty or malformed one is refused like a missing one (read by the default rule it would undo the switch)


def test_a_merged_row_at_5b_never_backs_a_neutral(tmp_path):
    src = _run(tmp_path, [m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0)],
               [{"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned", "evidence_level": "5b"}])
    assert _own_of(src, OWN_LINE, "[M-H]-") == "Cl" and OWN_LINE in EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert OWN_LINE not in got and members == []
        rec = _drop(dropped, OWN_LINE)
        assert rec["reason_codes"] == ["merged_refuted"]
        assert rec["reason"] == "the Assigned merged row is refuted (5b)"


def test_a_line_on_a_5b_merged_row_does_not_count_under_the_neutral_scope_either(tmp_path):
    """Assigned (4b) on [M+Br]- through the reagent's 81Br line; its own 37Cl line sits on the [M-H]- pair whose
    merged row is Assigned at 5b."""
    src = _run(tmp_path, _split_rows(),
               [{"neutral_formula": SPLIT, "adduct": "[M+Br]-", "tier": "Assigned", "evidence_level": "4b"},
                {"neutral_formula": SPLIT, "adduct": "[M-H]-", "tier": "Assigned", "evidence_level": "5b"}])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, _, dropped = _strict_with_dropped(src, scope)
        assert SPLIT not in got
        assert "merged_refuted" in _drop(dropped, SPLIT)["reason_codes"]


# a partner whose default rule holds two bromine-free neutrals through the reagent's 81Br line alone and one with its
# own 37Cl line: the default set holds all three, the strict set only the 37Cl one
_FALLBACK_BR = [("C5H8O3", "C5H8O3Br"), ("C6H10O3", "C6H10O3Br")]


def _fallback_partner(tmp_path, damage, name="partner"):
    rows = [m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0)]
    for i, (nf, ion) in enumerate(_FALLBACK_BR):
        rows += [m0(f"z{i}", nf, adduct="[M+Br]-", ion=ion), child(f"z{i}c", f"z{i}", "81Br+1", 950.0)]
    src = _run(tmp_path, rows, [{"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned",
                                 "evidence_level": "4b"}] +
               [{"neutral_formula": nf, "adduct": "[M+Br]-", "tier": "Assigned", "evidence_level": "4b"}
                for nf, _ in _FALLBACK_BR], name=name)
    path = os.path.join(src, "merged_ledger.csv")
    if damage == "zero_bytes":
        open(path, "w").close()
    elif damage == "header_only":
        pd.DataFrame(columns=["neutral_formula", "adduct", "tier", "evidence_level", "context"]).to_csv(path,
                                                                                                         index=False)
    elif damage:
        pd.read_csv(path).drop(columns=damage).to_csv(path, index=False)
    return src


_DAMAGE = ["zero_bytes", "header_only", "tier", "neutral_formula", "adduct"]


def test_the_fallback_partner_reads_as_the_switch_intends_when_its_merged_ledger_is_whole(tmp_path):
    src = _fallback_partner(tmp_path, None)
    assert EV.vote_cross_neutrals([src]) == {OWN_LINE, *(nf for nf, _ in _FALLBACK_BR)}
    for scope in EV.CROSS_STRICT_SCOPES:
        assert EV.vote_cross_neutrals([src], strict=True, scope=scope) == {OWN_LINE}


@pytest.mark.parametrize("damage", _DAMAGE)
def test_an_empty_or_malformed_merged_ledger_is_refused_like_a_missing_one(tmp_path, damage):
    """Read by the default rule, such a partner would bring back the reagent-line-only neutrals the switch removes:
    it is refused, the partner named, under both scopes; with the switch off it is read as before."""
    src = _fallback_partner(tmp_path, damage)
    assert {nf for nf, _ in _FALLBACK_BR} <= EV.vote_cross_neutrals([src])      # off: as before
    for scope in EV.CROSS_STRICT_SCOPES:
        unclassed, members, dropped = [], [], []
        with pytest.raises(ValueError, match="merged_ledger.csv") as exc:
            EV.vote_cross_neutrals([src], strict=True, scope=scope, unclassed=unclassed, members=members,
                                   dropped=dropped)
        assert "'partner'" in str(exc.value) and "--cross-set-strict" in str(exc.value)
        assert unclassed == members == dropped == []
    problem = EV.cross_strict_source_problem(src)
    if damage in ("zero_bytes", "header_only"):
        assert problem == EV.cross_strict_refusal("partner", "merged_empty")
    else:
        assert problem == EV.cross_strict_refusal("partner", "merged_malformed", columns=damage)
        assert damage in problem
    assert "merged_empty" not in EV.CROSS_STRICT_UNCLASSED and "merged_malformed" not in EV.CROSS_STRICT_UNCLASSED


def test_a_missing_merged_ledger_gives_the_same_refusal_before_any_ledger_is_read(tmp_path, monkeypatch):
    src = _fallback_partner(tmp_path, None)
    os.remove(os.path.join(src, "merged_ledger.csv"))
    assert EV.cross_strict_source_problem(src) == EV.cross_strict_refusal("partner", "merged_missing")
    read = []
    real = pd.read_csv
    monkeypatch.setattr(EV.pd, "read_csv", lambda *a, **k: read.append(a[0]) or real(*a, **k))
    with pytest.raises(ValueError, match="no merged_ledger.csv"):
        EV.vote_cross_neutrals([src], strict=True)
    assert not any(str(p).endswith("_ledger.csv") and "per_file" in str(p) for p in read), read


@pytest.mark.parametrize("damage", ["zero_bytes", "tier"])
def test_the_batch_run_refuses_a_damaged_partner_before_any_work(tmp_path, monkeypatch, damage):
    from peaky.io import io_mascope as IO

    def no_server(*a, **k):
        raise AssertionError("the server was reached")

    monkeypatch.setattr(IO, "connect", no_server)
    src = _fallback_partner(tmp_path, damage)
    out = tmp_path / "o"
    with pytest.raises(ValueError, match="'partner'") as exc:
        AB.run(out_dir=str(out), corroborate=[src], cross_set_strict=True, batch="B", log=lambda *a: None)
    assert str(exc.value) == EV.cross_strict_source_problem(src)
    assert not out.exists()


@pytest.mark.parametrize("damage", ["header_only", "adduct"])
def test_the_cli_refuses_a_damaged_partner_with_its_own_message_before_any_work(tmp_path, monkeypatch, damage):
    from peaky import cli
    from peaky import pipeline as PL
    reached = []
    monkeypatch.setattr(cli, "_require_creds", lambda *a, **k: reached.append("creds"))

    def run_batch(**k):
        reached.append("run")
        raise _Reached

    monkeypatch.setattr(PL, "run_batch", run_batch)
    src = _fallback_partner(tmp_path, damage)
    args = cli.build_parser().parse_args(["batch", "--batch", "B", "--corroborate", src, "--cross-set-strict"])
    with pytest.raises(SystemExit) as exc:
        cli.cmd_batch(args)
    assert str(exc.value.code) == f"peaky batch: {EV.cross_strict_source_problem(src)}"
    assert reached == []
    # without the switch the partner is not checked here
    with pytest.raises(_Reached):
        cli.cmd_batch(cli.build_parser().parse_args(["batch", "--batch", "B", "--corroborate", src]))
    assert reached == ["creds", "run"]


# --------------------------------------------------------------------------- the scope on its way from the batch run
# (and the CLI) to the rule


class _Reached(Exception):
    pass


def _offline_batch(tmp_path, monkeypatch):
    """The offline batch harness (a fake per-file assign, no server) and a recorder on vote_cross_neutrals that
    stops the run once the cross set is asked for."""
    from peaky.assignment import assign as A
    from peaky.io import io_mascope as IO
    from tests.test_ion_only import MZ_PARENT, _batch_table, _ledger

    def fake_assign(sid, context="ambient-air", **kw):
        led = _ledger()
        EV.apply_levels(led)
        return {"ledger": led, "stats": {"noise_edge_cps": 4.0, "height_gate_cps": 10.0,
                                         "degeneracy_cal": {"mu": 0.0, "sigma": 0.3}},
                "plausibility_audit": [], "summaries": {}, "problems": []}

    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pd.DataFrame(
        {"peak_id": ["A"], "mz": [MZ_PARENT], "height": [1.0e5]}))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A, "run", fake_assign)
    seen = []

    def recorder(sources, *, strict=False, scope=EV.CROSS_STRICT_SCOPE_DEFAULT, **kw):
        seen.append({"sources": list(sources), "strict": strict, "scope": scope})
        raise _Reached

    monkeypatch.setattr(EV, "vote_cross_neutrals", recorder)
    pk = _batch_table({f"a{i}": list(range(100, 120)) + list(range(200 + 20 * i, 220 + 20 * i)) for i in range(4)})
    kw = dict(peaks=pk, ts_peaks=pk, reagent="NO3", batch="test batch", k_min=2, k_max=3, min_gain=0.0, n_jobs=1,
              log=lambda *a: None)
    return kw, seen


@pytest.mark.parametrize("given, expected", [({"cross_set_strict_scope": "neutral"}, (True, "neutral")),
                                              ({"cross_set_strict_scope": "row"}, (True, "row")),
                                              ({}, (True, "row"))])
def test_the_batch_run_hands_the_scope_to_the_rule(tmp_path, monkeypatch, given, expected):
    kw, seen = _offline_batch(tmp_path, monkeypatch)
    with pytest.raises(_Reached):
        AB.run(out_dir=str(tmp_path / "o"), corroborate=["runs/partner"], cross_set_strict=True, **given, **kw)
    assert [(s["strict"], s["scope"]) for s in seen] == [expected]
    assert seen[0]["sources"] == ["runs/partner"]


def test_the_batch_run_without_the_switch_asks_for_the_default_set(tmp_path, monkeypatch):
    kw, seen = _offline_batch(tmp_path, monkeypatch)
    with pytest.raises(_Reached):
        AB.run(out_dir=str(tmp_path / "o"), corroborate=["runs/partner"], **kw)
    assert [(s["strict"], s["scope"]) for s in seen] == [(False, "row")]


@pytest.mark.parametrize("argv, expected", [(["--cross-set-strict-scope", "neutral"], (True, "neutral")),
                                             (["--cross-set-strict-scope", "row"], (True, "row")),
                                             ([], (True, "row"))])
def test_the_cli_scope_reaches_the_rule_through_the_batch_run(tmp_path, monkeypatch, argv, expected):
    """peaky batch -> pipeline.run_batch's keywords -> assign_batch.run -> vote_cross_neutrals; the series fetch
    and run folder of run_batch are replaced by the offline harness, the hand-off keywords are the CLI's own."""
    from peaky import cli
    from peaky import pipeline as PL
    kw, seen = _offline_batch(tmp_path, monkeypatch)
    handed = {}

    def run_batch(**bkw):
        handed.update(bkw)
        cross = {k: bkw[k] for k in ("corroborate", "cross_set_strict", "cross_set_strict_scope") if k in bkw}
        return AB.run(out_dir=str(tmp_path / "o"), **cross, **kw)

    monkeypatch.setattr(PL, "run_batch", run_batch)
    monkeypatch.setattr(cli, "_require_creds", lambda *a, **k: None)
    args = cli.build_parser().parse_args(["batch", "--batch", "B", "--corroborate", "runs/partner",
                                          "--cross-set-strict", *argv])
    with pytest.raises(_Reached):
        cli.cmd_batch(args)
    assert handed["corroborate"] == ["runs/partner"]
    assert [(s["strict"], s["scope"]) for s in seen] == [expected]


# --------------------------------------------------------------------------- a merged ledger without levels, one 5b
# row of a pair, the in-band heavy count, the ion read once, the record of a pair with no level


def test_a_merged_ledger_without_a_level_column_is_read_on_its_lines_and_recorded(tmp_path):
    rows = _curated_rows() + [m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0)]
    src = _run(tmp_path, rows, [{"neutral_formula": CURATED, "adduct": "[M-H]-", "tier": "Assigned"},
                                {"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned"}], levels=False)
    assert {CURATED, OWN_LINE} <= EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        unclassed, dropped = [], []
        got = EV.vote_cross_neutrals([src], strict=True, unclassed=unclassed, dropped=dropped, scope=scope)
        assert got == {OWN_LINE}                                            # the lines are still read
        rec = _drop(dropped, CURATED)
        assert rec["reason_codes"] == ["merged_no_levels"]                  # never 'curated only per-file'
        assert rec["reason"] == EV.CROSS_STRICT_DROP_REASONS["merged_no_levels"]
        assert unclassed == [{"source": "partner", "reason": EV.CROSS_STRICT_UNCLASSED["merged_no_levels"],
                              "reason_code": "merged_no_levels", "read_by": "strict rule, lines only",
                              "n_neutrals": 1}]
    # the same ledger with the level column: the curated per-file level reads as such
    path = os.path.join(src, "merged_ledger.csv")
    pd.read_csv(path).assign(evidence_level="4a").to_csv(path, index=False)
    unclassed, dropped = [], []
    EV.vote_cross_neutrals([src], strict=True, unclassed=unclassed, dropped=dropped)
    assert unclassed == [] and _drop(dropped, CURATED)["reason_codes"] == ["curated_per_file_only"]


def test_a_pair_with_one_5b_and_one_4b_assigned_merged_row_is_refuted_under_both_scopes(tmp_path):
    src = _run(tmp_path, [m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0)],
               [{"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned", "evidence_level": "4b"},
                {"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned", "evidence_level": "5b"}])
    view = EV._merged_strict_view(pd.read_csv(os.path.join(src, "merged_ledger.csv")))
    assert view["rows"] == set() and view["at_tier"] == {} and view["refuted"] == {(OWN_LINE, "[M-H]-")}
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert OWN_LINE not in got and members == []
        assert _drop(dropped, OWN_LINE)["reason_codes"] == ["merged_refuted"]


def test_an_out_of_band_two_heavy_bromine_line_does_not_make_the_line_the_neutrals(tmp_path):
    rows = _mono_br_rows(False) + [child("p2", "p", "81Br2", 300.0)]       # expected ~9.5e3: out of band
    src = _run(tmp_path, rows, [{"neutral_formula": MONO_BR, "adduct": "[M+Br]-", "tier": "Assigned"}])
    per = {"f1_ledger.csv": pd.read_csv(os.path.join(src, "per_file", "f1_ledger.csv"), low_memory=False)}
    assert EV._pair_heavy_lines({k: EV.trim(v) for k, v in per.items()}, TOF)[(MONO_BR, "[M+Br]-")] == {"Br": 1}
    assert MONO_BR in EV.vote_cross_neutrals([src])
    assert _own_of(src, MONO_BR, "[M+Br]-") == ""
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert MONO_BR not in got and members == []
        rec = _drop(dropped, MONO_BR)
        assert rec["reason_codes"] == ["line_could_be_reagents"] and rec["reagent_supplies"] == {"Br": 1}


@pytest.mark.parametrize("ion", [None, "nan", "C3H5Br2O2-"])
def test_the_majority_reads_the_ion_composition_whatever_the_stored_ion(tmp_path, ion):
    """A stored ion without a charge sign (the neutral, by the fixture's default, or 'nan') reads as neutral +
    adduct for the majority as for the reagent's supply: a mono-bromo neutral's single 81Br line on [M+Br]-
    stays out, its in-band 2x81Br line puts it in."""
    for two in (False, True):
        rows = _mono_br_rows(two)
        rows[0] = m0("p", MONO_BR, adduct="[M+Br]-", ion=ion, height=1e4)
        sub = tmp_path / f"{two}"
        sub.mkdir()
        src = _run(sub, rows, [{"neutral_formula": MONO_BR, "adduct": "[M+Br]-", "tier": "Assigned"}])
        assert MONO_BR in EV.vote_cross_neutrals([src])
        for scope in EV.CROSS_STRICT_SCOPES:
            got, _, dropped = _strict_with_dropped(src, scope)
            assert (MONO_BR in got) == two
            if not two:
                assert _drop(dropped, MONO_BR)["reagent_supplies"] == {"Br": 1}
    R = EV._own_line_read
    for stored in ("C3H5BrO2", None, float("nan"), "nan"):
        assert R("C3H5BrO2", "[M+Br]-", stored, "Br", {"Br": 1}) == {"Br": ("reagent", 1, 1)}
    assert R("C3H5BrO2", "[M+Br]-", "C3H5Br2O2-", "Br", {"Br": 1}) == {"Br": ("reagent", 1, 1)}
    assert R("C3H4Br2O2", "[M+Br]-", "C3H4Br2O2", "Br", {"Br": 1}) == {"Br": ("majority", 1, 1)}


def _pair_table(level, lined="Br"):
    return pd.DataFrame({"neutral_formula": ["X"], "evidence_level": [level], "lined_elements": [lined],
                         "reagent_only_iso": [False]})


_VIEW_X = {"at_tier": {"X": ["[M+Br]-"]}, "rows": {("X", "[M+Br]-")}, "curated": {}, "refuted": set()}


def test_the_dropped_record_gives_what_the_reagent_supplies_not_the_line_count():
    rec, = EV._strict_dropped(_pair_table("4b"), [1], [""], [{"Br": ("reagent", 1, 2)}], [False], ["[M+Br]-"],
                              {"X"}, _VIEW_X)
    assert rec["reason_codes"] == ["line_could_be_reagents"] and rec["reagent_supplies"] == {"Br": 2}
    assert rec["reason"] == "line could be the reagent's (the reagent supplies 2 of Br)"


@pytest.mark.parametrize("read", [("majority", 1, 0), ("beyond", 2, 1)])
def test_the_dropped_record_of_the_neutrals_own_line_with_no_level_names_no_supply(read):
    assert EV._own_line_elements("", {"Br": read}) == ""
    rec, = EV._strict_dropped(_pair_table(""), [1], [""], [{"Br": read}], [False], ["[M+Br]-"], {"X"}, _VIEW_X)
    assert rec["reason_codes"] == ["no_level"] and "reagent_supplies" not in rec
    assert rec["reason"] == EV.CROSS_STRICT_DROP_REASONS["no_level"]
    # a line the reagent could have made alone still reads as such with no level
    rec, = EV._strict_dropped(_pair_table(""), [1], [""], [{"Br": ("reagent", 1, 1)}], [False], ["[M+Br]-"],
                              {"X"}, _VIEW_X)
    assert rec["reason_codes"] == ["line_could_be_reagents"] and rec["reagent_supplies"] == {"Br": 1}


def test_the_pipeline_batch_run_hands_the_strict_keywords_to_the_batch_run(tmp_path, monkeypatch):
    """pipeline.run_batch passes cross_set_strict / cross_set_strict_scope through its keywords to
    assign_batch.run (the server, the series and the run folder replaced offline)."""
    import types
    from peaky import pipeline as PL
    from peaky.io import io_mascope as IO

    seen = {}

    def fake_run(**kw):
        seen.update(kw)
        raise _Reached

    ts = pd.DataFrame({"sample_item_id": ["a"], "mz": [100.0], "height": [1.0]})
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "resolve_batch", lambda client, batch, dataset=None: types.SimpleNamespace(
        name=batch, id="bid"))
    monkeypatch.setattr(PL.TS, "collapse_peak_matches", lambda t, log=None: t)
    monkeypatch.setattr(AB, "restore_axis", lambda t, log=None: t)
    monkeypatch.setattr(AB, "_release_heap", lambda: None)
    monkeypatch.setattr(PL.P, "resolve", lambda *a, **k: types.SimpleNamespace(name="NO3"))
    for name in ("apply_height_cutoff_x_edge", "apply_ion_only_channels"):
        monkeypatch.setattr(PL.P, name, lambda *a, **k: None)
    monkeypatch.setattr(PL.P, "apply_side_channels", lambda *a, **k: None)
    monkeypatch.setattr(PL, "make_run_context", lambda *a, **k: types.SimpleNamespace(
        out_dir=str(tmp_path / "o"), run_id="r", ts_path=None))
    monkeypatch.setattr(PL.RP, "bind_run_dir", lambda *a, **k: None)
    monkeypatch.setattr(AB, "run", fake_run)
    with pytest.raises(_Reached):
        PL.run_batch(batch="B", base_out=str(tmp_path), ts=ts, corroborate=["runs/partner"],
                     cross_set_strict=True, cross_set_strict_scope="neutral", log=lambda *a: None)
    assert seen["corroborate"] == ["runs/partner"]
    assert seen["cross_set_strict"] is True and seen["cross_set_strict_scope"] == "neutral"


# --------------------------------------------------------------------------- the curated route on the merged ledger a
# run writes: a ledger without the context column, a level column blank everywhere, the ion read for the element rule


def test_a_merged_ledger_without_the_context_column_is_read_on_its_lines_and_levels_and_recorded(tmp_path):
    rows = _curated_rows() + [m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0)]
    src = _run(tmp_path, rows, [_listed(context=None), {"neutral_formula": OWN_LINE, "adduct": "[M-H]-",
                                                        "tier": "Assigned"}], drop=("context",))
    assert "context" not in pd.read_csv(os.path.join(src, "merged_ledger.csv")).columns
    for scope in EV.CROSS_STRICT_SCOPES:
        unclassed, dropped = [], []
        got = EV.vote_cross_neutrals([src], strict=True, unclassed=unclassed, dropped=dropped, scope=scope)
        assert got == {OWN_LINE}
        rec = _drop(dropped, CURATED)
        assert rec["reason_codes"] == ["merged_no_context"]
        assert rec["reason"] == EV.CROSS_STRICT_DROP_REASONS["merged_no_context"]
        assert unclassed == [{"source": "partner", "reason": EV.CROSS_STRICT_UNCLASSED["merged_no_context"],
                              "reason_code": "merged_no_context", "read_by": "strict rule, no curated lists",
                              "n_neutrals": 1}]


def test_a_level_column_blank_on_every_row_reads_as_no_levels_even_with_a_listed_row(tmp_path):
    rows = _curated_rows() + [m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0)]
    src = _run(tmp_path, rows, [_listed(level=""), {"neutral_formula": OWN_LINE, "adduct": "[M-H]-",
                                                    "tier": "Assigned", "evidence_level": ""}])
    view = EV._merged_strict_view(pd.read_csv(os.path.join(src, "merged_ledger.csv"), low_memory=False))
    assert view["no_levels"] and view["curated"] == {}
    for scope in EV.CROSS_STRICT_SCOPES:
        unclassed, dropped = [], []
        got = EV.vote_cross_neutrals([src], strict=True, unclassed=unclassed, dropped=dropped, scope=scope)
        assert got == {OWN_LINE}                                            # the lines are still read
        assert _drop(dropped, CURATED)["reason_codes"] == ["merged_no_levels"]
        assert [(u["reason_code"], u["read_by"]) for u in unclassed] == [("merged_no_levels",
                                                                          "strict rule, lines only")]
    # one level on one row: the column is read, but the listed row's OWN level is blank -- it shows no 5b, so its
    # context backs nothing (pinned)
    path = os.path.join(src, "merged_ledger.csv")
    mg = pd.read_csv(path, low_memory=False, dtype={"evidence_level": object})
    mg.loc[mg["neutral_formula"] == OWN_LINE, "evidence_level"] = "4b"
    mg.to_csv(path, index=False)
    unclassed, dropped = [], []
    assert EV.vote_cross_neutrals([src], strict=True, unclassed=unclassed, dropped=dropped) == {OWN_LINE}
    assert unclassed == [] and _drop(dropped, CURATED)["reason_codes"] == ["curated_entry_not_counted"]
    # a level on the listed row itself: it backs
    mg.loc[mg["neutral_formula"] == CURATED, "evidence_level"] = "5a"
    mg.to_csv(path, index=False)
    assert EV.vote_cross_neutrals([src], strict=True) == {OWN_LINE, CURATED}


def test_the_signed_stored_ion_decides_the_majority_and_the_supply():
    R = EV._own_line_read
    # the adduct says [M+Br]- (Br2: the reagent supplies one), the signed stored ion holds one Br: the majority
    assert R("C3H5BrO2", "[M+Br]-", None, "Br", {"Br": 1}) == {"Br": ("reagent", 1, 1)}
    assert R("C3H5BrO2", "[M+Br]-", "C3H4BrO2-", "Br", {"Br": 1}) == {"Br": ("majority", 1, 0)}
    # the signed stored ion holds three Br: the reagent supplies two, so a 2x81Br line no longer goes beyond it
    assert R("C3H5BrO2", "[M+Br]-", "C3H5BrO2", "Br", {"Br": 2}) == {"Br": ("beyond", 2, 1)}
    assert R("C3H5BrO2", "[M+Br]-", "C3H5Br3O2-", "Br", {"Br": 2}) == {"Br": ("reagent", 2, 2)}
    rec, = EV._strict_dropped(_pair_table("4b"), [1], [""], [R("C3H5BrO2", "[M+Br]-", "C3H5Br3O2-", "Br", {"Br": 2})],
                              [False], ["[M+Br]-"], {"X"}, _VIEW_X)
    assert rec["reagent_supplies"] == {"Br": 2}


@pytest.mark.parametrize("ion", [None, float("nan"), "", "C3H5BrO2", "C3H5Br2O2"])
def test_an_ion_whose_atoms_cannot_be_read_is_never_a_majority(ion):
    """An adduct the grammar cannot read and no signed ion: the ion's atoms are unknown. `ion_composition` would
    read the unsigned string (or nothing) in their place and make the neutral's one Br a majority; the strict read
    records the element as unreadable instead, never the neutral's line."""
    bad = "M+Br-"                                     # not an [M...] label: the adduct grammar reads None
    assert EV._strict_ion_atoms("C3H5BrO2", bad, ion) is None
    read = EV._own_line_read("C3H5BrO2", bad, ion, "Br", {"Br": 1})
    assert read == {"Br": ("unreadable", 1, None)}
    assert EV._own_line_elements("4b", read) == ""
    rec, = EV._strict_dropped(_pair_table("4b"), [1], [""], [read], [False], [bad], {"X"}, _VIEW_X)
    assert rec["reason_codes"] == ["ion_unreadable"] and "reagent_supplies" not in rec
    assert rec["reason"] == EV.CROSS_STRICT_DROP_REASONS["ion_unreadable"]
    # a signed ion is read whatever the adduct
    assert EV._own_line_read("C3H5BrO2", bad, "C3H4BrO2-", "Br", {"Br": 1}) == {"Br": ("majority", 1, 0)}


def test_the_strict_help_names_every_read_by_value():
    from peaky import cli
    sp = cli.build_parser()._subparsers._group_actions[0].choices["batch"]
    text = " ".join(next(a.help for a in sp._actions if "--cross-set-strict" in a.option_strings).split())
    assert set(EV.CROSS_STRICT_READ_BY.values()) | {"default rule"} == set(EV.CROSS_STRICT_READ_BY_VALUES)
    for value in EV.CROSS_STRICT_READ_BY_VALUES:
        assert f"'{value}'" in text, value
    assert "context column" in text and "'reflist:'" in text and "'registry:'" in text
    # the route counts what the levels lift: no class entry, generic label or count-role list counts
    assert "perfluoroacid" not in text and "one compound per formula" not in text
    assert "lift-role" in text and "generic registry label" in text and "count-role" in text


# --------------------------------------------------------------------------- the curated route counts what the levels'
# listed-token rule counts: a NAMED entry of an active lift-role source, not a generic registry label; never a class
# entry, a count-role or unmapped list, a row at 'reagent' or a row with no level of its own


def test_curated_identity_is_the_levels_lift_rule_on_named_entries_only():
    from peaky.lists.universe.build import REGISTRY_GENERIC_LABELS
    I = EV.curated_identity
    assert not hasattr(EV, "CROSS_STRICT_CURATED_CLASS_ALLOW")
    assert I("registry:atmospheric = nitric acid") == "named"
    assert I(CTX_NAMED) == "named"
    assert I("reflist:contaminants_keller2008 = Some acid, SA (anion)") == "named"
    for tag in ("registry:perfluoroacid", "registry:chlorinated_paraffin", "reflist:other_list",
                "registry:nitroaromatic", "registry:perfluoroacid = Some perfluoro acid",
                "reflist:contaminants_keller2008", "reflist:x = ", "registry:y =  ", "suspect match: X", "", None,
                CTX_COUNT, CTX_WENNBERG, CTX_UNMAPPED):
        assert I(tag) is None, tag
    for label in sorted(REGISTRY_GENERIC_LABELS):                       # they count, never lift
        assert I(f"registry:nitroaromatic = {label}") is None, label
    assert EV.curated_identities(f"{CTX_CP_CLASS}; {CTX_BARE_REFLIST}; {CTX_GENERIC}; {CTX_COUNT}") == []
    assert EV.curated_identities("reflist:contaminants_keller2008 = Name; with a semicolon; registry:perfluoroacid; "
                                 "reflist:b") == ["reflist:contaminants_keller2008 = Name; with a semicolon (named)"]


@pytest.mark.parametrize("context", CTX_NOT_COUNTED)
def test_an_entry_the_levels_never_lift_never_backs_a_neutral(tmp_path, context):
    """A class entry (the perfluoroacid series included: a branched isomer shares the formula), a generated grid, a
    bare reference list, a generic registry label, a named entry of a count-role or unmapped snapshot: on an
    Assigned 5a row of the real column set it backs nothing, and the record says the row's entry did not count."""
    src = _run(tmp_path, _curated_rows(), [_listed(context=context)])
    assert len(pd.read_csv(os.path.join(src, "merged_ledger.csv"), nrows=0).columns) == len(MERGED_COLUMNS) == 73
    view = EV._merged_strict_view(pd.read_csv(os.path.join(src, "merged_ledger.csv"), low_memory=False))
    assert view["curated"] == {} and view["rows"] == {(CURATED, "[M-H]-")}
    assert view["listed_uncounted"] == {CURATED: ["[M-H]-"]}
    assert CURATED in EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED not in got and members == []
        rec = _drop(dropped, CURATED)
        assert rec["reason_codes"] == ["curated_entry_not_counted"]
        assert rec["reason"] == EV.CROSS_STRICT_DROP_REASONS["curated_entry_not_counted"]


def test_the_perfluoro_acid_class_row_of_the_partner_backs_nothing(tmp_path):
    """The partner's merged row as written: C6HF11O2 [M-H]- Assigned 5a, a class entry only, three compounds in
    the universe for the formula, no lift. Neither the class entry nor the universe columns back it."""
    nf = "C6HF11O2"
    row = {**_listed(neutral=nf, context=CTX_CLASS), "context_source": "registry:perfluoroacid: pass-0 registry "
           "(negative)", "universe_evaluable": True, "universe_n": 3, "universe_lift": False, "universe_name": ""}
    src = _run(tmp_path, [m0("p", nf, ion="C6F11O2", method="known:perfluoroacid")], [row])
    assert nf in EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert nf not in got and members == []
        assert _drop(dropped, nf)["reason_codes"] == ["curated_entry_not_counted"]


@pytest.mark.parametrize("context, fact", [
    (CTX_NAMED, "curated list registry:nitroaromatic = 4-nitrophenol (named) on [M-H]-"),
    (f"{CTX_CP_CLASS}; {CTX_GENERIC}; reflist:contaminants_keller2008 = Some name",
     "curated list reflist:contaminants_keller2008 = Some name (named) on [M-H]-")])
def test_a_lifting_named_entry_backs_and_the_fact_names_it_alone(tmp_path, context, fact):
    src = _run(tmp_path, _curated_rows(), [_listed(context=context)])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED in got and dropped == []
        assert [m["fact"] for m in members] == [fact]


def _with_roles(src, over):
    """Record universe roles (the committed ones with `over`) in the partner's batch_summary, as a run does."""
    from peaky.lists.universe import schema as SCH
    path = os.path.join(src, "batch_summary.json")
    bs = json.loads(open(path).read())
    bs["list_roles"] = {"universe_roles": SCH.load(over).as_record()}
    with open(path, "w") as fh:
        json.dump(bs, fh)


@pytest.mark.parametrize("context, over, backs", [
    (CTX_REFLIST, None, True),
    (CTX_REFLIST, {"source": {"keller2008": {"role": "count"}}}, False),
    (CTX_NAMED, {"source": {"registry": {"role": "count"}}}, False),
    (CTX_NAMED, {"source": {"registry": {"status": "reserved"}}}, False)])
def test_the_partner_runs_recorded_roles_decide_which_lists_lift(tmp_path, context, over, backs):
    src = _run(tmp_path, _curated_rows(), [_listed(context=context)])
    _with_roles(src, over)
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert (CURATED in got) is backs
        if not backs:
            assert _drop(dropped, CURATED)["reason_codes"] == ["curated_entry_not_counted"]


def test_a_reagent_level_row_never_backs_through_its_context(tmp_path):
    """A merged row at the evidence level 'reagent' is the reagent's own species: its list entry backs nothing
    (the pair is not refuted -- it stays held at the tier for a line)."""
    src = _run(tmp_path, _curated_rows(), [_listed(level="reagent", context=CTX_NAMED)])
    view = EV._merged_strict_view(pd.read_csv(os.path.join(src, "merged_ledger.csv"), low_memory=False))
    assert view["curated"] == {} and view["rows"] == {(CURATED, "[M-H]-")} and view["refuted"] == set()
    assert EV.CROSS_STRICT_CURATED_LEVEL_EXCLUDED == ("reagent", "NA")
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED not in got and members == []
        assert _drop(dropped, CURATED)["reason_codes"] == ["curated_entry_not_counted"]


def test_no_levels_is_judged_on_the_assigned_rows(tmp_path):
    """Every Assigned row blank-level while a Candidate row carries a level: no 5b is readable where it decides, so
    the ledger reads as no levels and no curated entry counts."""
    other = "C9H16O4"
    src = _run(tmp_path, _curated_rows(), [_listed(level="", context=CTX_NAMED),
                                           {"neutral_formula": other, "adduct": "[M-H]-", "tier": "Candidate",
                                            "evidence_level": "5a"}])
    view = EV._merged_strict_view(pd.read_csv(os.path.join(src, "merged_ledger.csv"), low_memory=False))
    assert view["no_levels"] and view["curated"] == {}
    for scope in EV.CROSS_STRICT_SCOPES:
        unclassed, dropped = [], []
        got = EV.vote_cross_neutrals([src], strict=True, unclassed=unclassed, dropped=dropped, scope=scope)
        assert CURATED not in got
        assert _drop(dropped, CURATED)["reason_codes"] == ["merged_no_levels"]
        assert [u["reason_code"] for u in unclassed] == ["merged_no_levels"]


def test_a_blank_own_level_backs_nothing_when_other_rows_have_levels(tmp_path):
    """The column is not blank everywhere (another Assigned row at 4b), but the listed row's own level is blank."""
    other = "C9H16O4"
    src = _run(tmp_path, _curated_rows(), [_listed(level="", context=CTX_NAMED),
                                           {"neutral_formula": other, "adduct": "[M-H]-", "tier": "Assigned",
                                            "evidence_level": "4b"}])
    view = EV._merged_strict_view(pd.read_csv(os.path.join(src, "merged_ledger.csv"), low_memory=False))
    assert not view["no_levels"] and view["curated"] == {} and (CURATED, "[M-H]-") in view["rows"]
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED not in got
        assert _drop(dropped, CURATED)["reason_codes"] == ["curated_entry_not_counted"]


def test_an_assigned_ion_only_merged_row_with_a_lifting_entry_backs_nothing(tmp_path):
    """The merged ledger's ion-only row ([M]-. with an ion_only_of link) is Assigned and carries a lifting named
    entry; the neutral's per-file [M-H]- pair is curated (default set). The ion-only row is not read: no row of the
    neutral is held, so it is out as not Assigned."""
    row = {**_listed(adduct="[M]-.", context=CTX_NAMED), "ion_only_of": "C6H4NO3-"}
    src = _run(tmp_path, _curated_rows(), [row])
    mg = pd.read_csv(os.path.join(src, "merged_ledger.csv"), low_memory=False)
    assert bool(EV.is_ion_only(mg).all())
    view = EV._merged_strict_view(mg)
    assert view["curated"] == {} and view["rows"] == set() and view["at_tier"] == {}
    assert CURATED in EV.vote_cross_neutrals([src])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert CURATED not in got and members == []
        assert _drop(dropped, CURATED)["reason_codes"] == ["not_assigned"]


@pytest.mark.parametrize("ion", ["-", "??-", "[M+Br]-", "C3H4O2-", "C3H4Cl2O2-"])
def test_a_signed_stored_ion_without_the_neutrals_atoms_is_unreadable_never_a_majority(ion):
    """A signed stored ion that is not a formula, or a signed formula with fewer Br than the neutral: no reading of
    the ion, so neither the majority nor the supply rule applies."""
    R = EV._own_line_read
    assert R("C3H5BrO2", "[M+Br]-", ion, "Br", {"Br": 1}) == {"Br": ("unreadable", 1, None)}
    assert EV._own_line_elements("4b", R("C3H5BrO2", "[M+Br]-", ion, "Br", {"Br": 1})) == ""
    # a signed formula that holds the neutral's atoms is still read
    assert R("C3H5BrO2", "[M+Br]-", "C3H4BrO2-", "Br", {"Br": 1}) == {"Br": ("majority", 1, 0)}


# --------------------------------------------------------------------------- every neutral of the set named in the
# record; distinct counts; the list roles used; spellings folded; the level code 'NA'; damaged roles records refused


def test_the_neutrals_of_a_source_the_strict_rule_does_not_judge_are_named(tmp_path):
    """An Orbitrap partner and a frame give their neutrals by the default rule: each is named with its source and
    rule, so every neutral of the set is in `members` or `not_judged`."""
    keep, _ = _two_tof_partners(tmp_path)
    orbi = _orbitrap_partner(tmp_path, OWN_LINE)
    frame = ledger([m0("a", "C10H16O4", ion="C10H15O4"), child("a1", "a", "13C+1", 107.0)])
    members, unclassed, not_judged = [], [], []
    got = EV.vote_cross_neutrals([keep, orbi, frame], strict=True, members=members, unclassed=unclassed,
                                 not_judged=not_judged)
    by_frame = EV.vote_cross_neutrals([frame])
    assert {(d["source"], d["neutral"], d["read_by"], d["reason_code"]) for d in not_judged} == {
        ("orbi", OWN_LINE, "default rule", "not_tof")} | {("<frame>", n, "default rule", "no_width_model")
                                                           for n in by_frame}
    assert got == {m["neutral"] for m in members} | {d["neutral"] for d in not_judged}
    # a source the strict rule judges on its lines only is in members / dropped, not here
    off = []
    EV.vote_cross_neutrals([keep, orbi], not_judged=off)
    assert off == []


def test_a_merged_only_partner_names_its_neutrals_as_read_by_its_stored_levels(tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    pd.DataFrame([{"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned", "evidence_level": "4b",
                   "evidence_axes": "files:3"}]).to_csv(legacy / "merged_ledger.csv", index=False)
    (legacy / "batch_summary.json").write_text(json.dumps({"resolution": TOF}))
    not_judged = []
    got = EV.vote_cross_neutrals([str(legacy)], strict=True, not_judged=not_judged)
    assert [(d["neutral"], d["read_by"]) for d in not_judged] == [(n, "stored levels") for n in sorted(got)]


def test_the_record_counts_distinct_neutrals_beside_the_per_source_records(tmp_path):
    """Three partners keeping one neutral give three member records and one neutral."""
    rows = [m0("q", OWN_LINE, ion="C8H12ClO2"), child("q1", "q", "37Cl", 320.0)]
    srcs = [_run(tmp_path, rows, [{"neutral_formula": OWN_LINE, "adduct": "[M-H]-", "tier": "Assigned"}],
                 name=f"p{i}") for i in range(3)]
    members = []
    assert EV.vote_cross_neutrals(srcs, strict=True, members=members) == {OWN_LINE}
    assert len(members) == 3 and len({m["neutral"] for m in members}) == 1


def test_the_list_roles_each_judged_source_was_read_with_are_recorded(tmp_path):
    from peaky.assignment import reflists as RL
    from peaky.lists.universe import schema as SCH
    a = _run(tmp_path, _curated_rows(), [_listed(context=CTX_REFLIST)], name="recorded")
    over = {"source": {"keller2008": {"role": "count"}}}
    _with_roles(a, over)
    b = _run(tmp_path, _curated_rows(), [_listed(context=CTX_REFLIST)], name="unrecorded")
    orbi = _orbitrap_partner(tmp_path)
    used = []
    EV.vote_cross_neutrals([a, b, orbi], strict=True, roles_used=used)
    assert used == [{"source": "recorded", "list_roles": "recorded", "roles_sha256": SCH.load(over).sha256},
                    {"source": "unrecorded", "list_roles": "in_force", "roles_sha256": RL.roles_in_force().sha256}]
    assert SCH.load(over).sha256 != RL.roles_in_force().sha256


@pytest.mark.parametrize("entry", [
    "registry:Perfluoroacid = Some perfluoro acid", "registry: perfluoroacid = Some perfluoro acid",
    "REGISTRY:perfluoroacid = Some perfluoro acid", "registry:Chlorinated_Paraffin = C10 chain",
    "registry:not_a_family = Some compound", "registry:  = Some compound",
    "registry:nitroaromatic = NITROPHENOL", "registry:nitroaromatic =  Nitrocatechol ",
    "registry:Nitroaromatic = DINITROCRESOL"])
def test_spellings_a_run_never_writes_never_fail_open(entry):
    """Case and blanks are folded before the class tags are matched; a registry family this release does not know
    is a class tag; a generic label counts in any case (never lifts)."""
    assert EV.curated_identity(entry) is None, entry


@pytest.mark.parametrize("entry", ["registry:Nitroaromatic = 4-nitrophenol",
                                   " registry : nitroaromatic = 4-nitrophenol",
                                   "Registry:atmospheric = nitric acid"])
def test_a_compound_family_named_entry_reads_the_same_in_any_case(entry):
    assert EV.curated_identity(entry) == "named"
    assert EV.curated_entries(f"{CTX_CLASS}; {entry}") == [CTX_CLASS, entry.strip()]


@pytest.mark.parametrize("level, backs, refuted", [("5B", False, True), (" 5b ", False, True),
                                                   ("Reagent", False, False), (" REAGENT", False, False),
                                                   ("NA", False, False), ("na", False, False), ("4B", True, False)])
def test_merged_levels_are_read_with_case_and_blanks_folded(tmp_path, level, backs, refuted):
    other = "C9H16O4"
    src = _run(tmp_path, _curated_rows(), [_listed(level=level, context=CTX_NAMED),
                                           {"neutral_formula": other, "adduct": "[M-H]-", "tier": "Assigned",
                                            "evidence_level": "4b"}])
    for scope in EV.CROSS_STRICT_SCOPES:
        got, members, dropped = _strict_with_dropped(src, scope)
        assert (CURATED in got) is backs
        if not backs:
            assert _drop(dropped, CURATED)["reason_codes"] == (["merged_refuted"] if refuted
                                                               else ["curated_entry_not_counted"])


def test_the_level_code_na_is_a_code_not_a_missing_value(tmp_path):
    """A merged ledger whose Assigned rows are all at 'NA' has levels: it is not 'merged_no_levels'; the NA row's
    list entry does not count (no level of its own on this instrument class)."""
    src = _run(tmp_path, _curated_rows(), [_listed(level="NA", context=CTX_NAMED)])
    assert pd.read_csv(os.path.join(src, "merged_ledger.csv"))["evidence_level"].isna().all()     # pandas' default
    assert list(EV._read_merged_ledger(os.path.join(src, "merged_ledger.csv"))["evidence_level"]) == ["NA"]
    for scope in EV.CROSS_STRICT_SCOPES:
        unclassed, dropped = [], []
        got = EV.vote_cross_neutrals([src], strict=True, unclassed=unclassed, dropped=dropped, scope=scope)
        assert CURATED not in got and unclassed == []
        assert _drop(dropped, CURATED)["reason_codes"] == ["curated_entry_not_counted"]
    assert "NA" in EV.CROSS_STRICT_CURATED_LEVEL_EXCLUDED


def _damage_roles(src, how):
    from peaky.lists.universe import schema as SCH
    path = os.path.join(src, "batch_summary.json")
    bs = json.loads(open(path).read())
    rec = SCH.load(None).as_record()
    if how == "sha":
        bs["list_roles"] = {"universe_roles": {**rec, "roles_sha256": "0" * 64}}
    elif how == "list_roles_list":
        bs["list_roles"] = [rec]
    elif how == "list_roles_str":
        bs["list_roles"] = "lift"
    elif how == "universe_roles_str":
        bs["list_roles"] = {"universe_roles": "roles.toml"}
    elif how == "universe_roles_list":
        bs["list_roles"] = {"universe_roles": [rec]}
    elif how == "toml_garbled":
        txt = "[source.x\nrole = "
        import hashlib
        bs["list_roles"] = {"universe_roles": {"roles_toml": txt,
                                               "roles_sha256": hashlib.sha256(txt.encode()).hexdigest()}}
    with open(path, "w") as fh:
        json.dump(bs, fh)


@pytest.mark.parametrize("how", ["sha", "list_roles_list", "list_roles_str", "universe_roles_str",
                                 "universe_roles_list", "toml_garbled"])
def test_a_damaged_list_roles_record_is_refused_with_the_partner_named(tmp_path, how):
    src = _run(tmp_path, _curated_rows(), [_listed(context=CTX_NAMED)])
    _damage_roles(src, how)
    EV.vote_cross_neutrals([src])                                           # off: the roles are not read
    problem = EV.cross_strict_source_problem(src)
    assert problem.startswith("--cross-set-strict: the TOF-class --corroborate source 'partner' has a damaged "
                              "list-roles record"), problem
    for scope in EV.CROSS_STRICT_SCOPES:
        with pytest.raises(ValueError) as exc:
            EV.vote_cross_neutrals([src], strict=True, scope=scope)
        assert str(exc.value) == problem


def test_the_ion_unreadable_text_names_every_case_the_reader_refuses():
    text = EV.CROSS_STRICT_DROP_REASONS["ion_unreadable"]
    assert "unsigned stored ion" in text and "signed stored ion that is not a formula" in text
    assert "fewer atoms of the element than the neutral" in text
    # the three cases the text names all read 'unreadable'
    R = EV._own_line_read
    assert R("C3H5BrO2", "M+Br-", "C3H5BrO2", "Br", {"Br": 1})["Br"][0] == "unreadable"
    assert R("C3H5BrO2", "[M+Br]-", "??-", "Br", {"Br": 1})["Br"][0] == "unreadable"
    assert R("C3H5BrO2", "[M+Br]-", "C3H4O2-", "Br", {"Br": 1})["Br"][0] == "unreadable"
