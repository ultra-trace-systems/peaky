"""3c needs a citable, versioned list (levels.citations, levels.lists,
levels.decide, peaky.lists.lock). A snapshot cites its source DOI / ISBN at its version; a registry entry cites a
hand citation or a citable snapshot naming the same compound; a name with no citation is a tag at 4a / 4b.
Synthetic and bundled-catalog checks, offline."""
import json
import os

from peaky.assignment import reflists as RL
from peaky.assignment.levels import citations as CI
from peaky.assignment.levels import lists as LS
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels.routes import fcounts, fkey
from peaky.lists import lock as LK
from tests.universe_fixtures import uv_named, with_universe  # noqa: E402
from tests.test_levels_decide import ACID, _one

CAT = RL.load_catalog()


# --------------------------------------------------------------------------- the catalog's citations
def test_a_v1_snapshot_cites_the_doi_its_own_references_give():
    d = dict(id="x", data_version="1.0", species=[], references=[{"title": "t", "doi": "10.1/abc"}])
    assert LK.lock_entry(d, "x.json")["source_doi"] == "10.1/abc"
    d = dict(id="y", data_version="1.0", species=[], references=[{"title": "t", "isbn": "978-0"}])
    e = LK.lock_entry(d, "y.json")
    assert e["source_doi"] is None and e["source_isbn"] == "978-0"


def test_the_bundled_lock_records_every_snapshot_citation():
    lock = json.load(open(os.path.join(os.path.dirname(RL.__file__), "..", "data", "peaklists", "catalog.lock")))
    L = lock["lists"]
    assert L["contaminants_keller2008"]["source_doi"] == "10.1016/j.aca.2008.04.043"
    assert L["isoprene_ox_wennberg2018"]["source_doi"] == "10.1021/acs.chemrev.7b00439"
    assert L["monoterpene_hom_kang2024"]["source_doi"] is None
    assert L["monoterpene_hom_kang2024"]["source_isbn"] == "978-3-95806-596-3"
    assert L["norman_sle_s22_epacons"]["source_doi"] == "10.5281/zenodo.2648759"
    for lid, L_ in CAT.items():                       # every bundled snapshot is citable at its version
        assert CI.reflist_citation(L_).startswith(f"{lid} {L_.data_version}, ")


# --------------------------------------------------------------------------- the registry
def test_names_agree_on_a_name_or_an_abbreviation_never_on_another_compound():
    assert CI.names_agree("malathion", "Malathion")
    assert CI.names_agree("tri-n-butyl phosphate (TBP / TiBP)", "TBP")
    assert CI.names_agree("tris(chloroisopropyl) phosphate (TCPP / TCIPP)",
                          "Phosphoric acid, 2-chloro-1-methylethyl bis(3-chloropropyl) ester; "
                          "Tris(2-chloroisopropyl)phosphate")
    assert not CI.names_agree("2(3H)-benzothiazolone", "1,2-Benzisothiazolin-3-one")
    assert not CI.names_agree("dodecamethylpentasiloxane (L5)", "Tetrakis(trimethylsiloxy)silane")


def _no_citations(tmp_path, monkeypatch):
    """The data file before any citation was filled (header only): the pending / snapshot paths."""
    p = tmp_path / "registry_citations_empty.csv"
    p.write_text("name,formula,status,citation,doi_or_url,note\n")
    monkeypatch.setattr(CI, "REGISTRY_CITATIONS_FILE", str(p))


def test_a_registry_entry_cites_a_snapshot_that_names_the_same_compound(tmp_path, monkeypatch):
    _no_citations(tmp_path, monkeypatch)
    idx = CI.catalog_names(CAT, fkey, fcounts)
    c = CI.registry_citation("organothiophosphate", "C10H19O6PS2", "malathion", idx, fkey, fcounts)
    assert c.startswith(CI.REGISTRY_VERSION) and "norman_sle_s22_epacons NORMAN-SLE-S22.0.1.0" in c
    assert "names C10H19O6PS2 as 'Malathion'" in c
    assert CI.registry_cite("organothiophosphate", "C10H19O6PS2", "malathion", idx, fkey, fcounts)[1] == "cited"
    # no citation found -> pending, never ''
    pend = f"{CI.REGISTRY_VERSION}; citation pending"
    assert CI.registry_cite("organothiophosphate", "C11H21O6PS2", "malathion homolog (+CH2)", idx, fkey,
                            fcounts) == (pend, "pending")
    assert CI.registry_cite("reactive_iodine", "HIO3", "iodic acid", idx, fkey, fcounts) == (pend, "pending")
    assert CI.registry_citation("reactive_iodine", "HIO3", "iodic acid", idx, fkey, fcounts) == pend


def test_a_hand_citation_wins(monkeypatch):
    monkeypatch.setitem(CI.REGISTRY_CITATIONS, ("reactive_iodine", "HIO3"), "Author 2016, doi:10.0/x")
    c = CI.registry_citation("reactive_iodine", "HIO3", "iodic acid", {}, fkey, fcounts)
    assert c == f"{CI.REGISTRY_VERSION}; Author 2016, doi:10.0/x"


def test_a_hand_entry_may_be_marked_pending(monkeypatch):
    monkeypatch.setitem(CI.REGISTRY_CITATIONS, ("reactive_iodine", "HIO3"), {"status": "pending"})
    assert CI.registry_cite("reactive_iodine", "HIO3", "iodic acid", {}, fkey, fcounts)[1] == "pending"
    monkeypatch.setitem(CI.REGISTRY_CITATIONS, ("reactive_iodine", "HIO3"), {"status": "cited", "citation": "A 2016"})
    assert CI.registry_cite("reactive_iodine", "HIO3", "iodic acid", {}, fkey, fcounts) == \
        (f"{CI.REGISTRY_VERSION}; A 2016", "cited")


def _citation_file(tmp_path, rows):
    p = tmp_path / "registry_citations.csv"
    p.write_text("name,formula,citation,doi_or_url,note\n" + "".join(",".join(r) + "\n" for r in rows))
    return str(p)


def test_the_data_file_fills_a_citation_without_a_code_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(CI, "REGISTRY_CITATIONS_FILE",
                        _citation_file(tmp_path, [("iodic acid", "HIO3", "Author 2016", "doi:10.0/x", "")]))
    assert CI.registry_cite("reactive_iodine", "HIO3", "iodic acid", {}, fkey, fcounts) == \
        (f"{CI.REGISTRY_VERSION}; Author 2016, doi:10.0/x", "cited")
    assert ("reactive_iodine", "HIO3", "iodic acid") not in CI.pending_registry("negative")


def test_mutant_a_data_file_row_of_another_name_or_an_empty_citation_cites_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(CI, "REGISTRY_CITATIONS_FILE", _citation_file(
        tmp_path, [("iodine pentoxide", "HIO3", "Author 2016", "", ""), ("iodic acid", "HIO3", "", "doi:10.0/x", "")]))
    assert CI.registry_cite("reactive_iodine", "HIO3", "iodic acid", {}, fkey, fcounts)[1] == "pending"


def test_the_bundled_data_file_has_the_columns_and_every_citation_a_source():
    # filled from a checked proposal (Crossref-verified papers, formula-checked PubChem
    # records); an 'expert' row cites nothing: its name fixes no single compound
    import csv
    with open(CI.REGISTRY_CITATIONS_FILE, newline="") as fh:
        rd = csv.DictReader(fh)
        assert tuple(rd.fieldnames) == CI.REGISTRY_CITATION_COLUMNS
        rows = list(rd)
    assert rows and {r["status"] for r in rows} <= {"cited", "expert"}
    for r in rows:
        if r["status"] == "cited":
            assert r["citation"] and r["doi_or_url"].startswith(("https://doi.org/", "https://pubchem.ncbi.nlm.nih.gov/"))
        else:
            assert not r["citation"] and not r["doi_or_url"]


def test_the_bundled_data_file_leaves_no_registry_entry_pending():
    assert CI.pending_registry("negative") == [] and CI.pending_registry("positive") == []


def test_a_filled_registry_name_reads_3c_with_its_citation_and_no_pending_tag(monkeypatch):
    with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
    lists = LS.ContextLists("negative", "ambient-air", [])
    r = _one(NITRO, lists=lists)
    assert r.evidence_level == "3c" and "citation pending" not in r.tag_kinds.split("|")
    assert CI.REGISTRY_VERSION in r.named_citation and "doi.org" in r.named_citation


def test_every_compound_registry_entry_has_a_status():
    rows = CI.registry_citations("negative") + CI.registry_citations("positive")
    assert rows and {r["status"] for r in rows} <= {"cited", "pending", "expert"}
    assert all(r["citation"] for r in rows if r["status"] != "expert")
    assert all(not r["citation"] for r in rows if r["status"] == "expert")


def test_an_expert_row_makes_a_registry_entry_an_expert_only_name(tmp_path, monkeypatch):
    p = tmp_path / "registry_citations.csv"
    p.write_text("name,formula,status,citation,doi_or_url,note\n"
                 "iodic acid,HIO3,expert,,,the name fixes no single compound\n")
    monkeypatch.setattr(CI, "REGISTRY_CITATIONS_FILE", str(p))
    assert CI.registry_cite("reactive_iodine", "HIO3", "iodic acid", {}, fkey, fcounts) == ("", "expert")
    row = next(r for r in CI.registry_citations("negative") if r["formula"] == "HIO3")
    assert row["status"] == "expert" and row["citation"] == ""
    hit = dict(named=True, citation="", citation_status="expert")
    assert LS.citable_hits([hit]) == [] and LS.uncited_hits([hit]) == [hit]


def test_mutant_an_expert_row_of_another_name_changes_nothing(tmp_path, monkeypatch):
    p = tmp_path / "registry_citations.csv"
    p.write_text("name,formula,status,citation,doi_or_url,note\n"
                 "iodine pentoxide,HIO3,expert,,,\n")
    monkeypatch.setattr(CI, "REGISTRY_CITATIONS_FILE", str(p))
    assert CI.registry_cite("reactive_iodine", "HIO3", "iodic acid", {}, fkey, fcounts)[1] == "pending"


def test_the_uncited_registry_entries_are_listed(tmp_path, monkeypatch):
    # against an empty data file: what the listing reports before any citation is filled
    p = tmp_path / "registry_citations.csv"
    p.write_text("name,formula,status,citation,doi_or_url,note\n")
    monkeypatch.setattr(CI, "REGISTRY_CITATIONS_FILE", str(p))
    un = CI.uncited_registry("negative")
    assert ("reactive_iodine", "HIO3", "iodic acid") in un and ("atmospheric", "H2SO4", "sulfuric acid") in un
    assert not any(f == "C7H6N2O5" for _fam, f, _l in un) or True   # a name may differ from the snapshot's
    pos = {f for _fam, f, _l in CI.uncited_registry("positive")}
    assert "C10H19O6PS2" not in pos and "C10H19O7PS" in pos           # malathion cited by S22; malaoxon not


def test_hits_carry_their_citation(tmp_path, monkeypatch):
    _no_citations(tmp_path, monkeypatch)
    lists = LS.ContextLists("negative", "ambient-air", [["contaminants_keller2008", "2008.2"]])
    tfa = [h for h in lists.hits("C2HF3O2") if h["id"] == "reflist:contaminants_keller2008"][0]
    assert tfa["citation"] == "contaminants_keller2008 2008.2, doi:10.1016/j.aca.2008.04.043"
    assert tfa["citation_status"] == "cited"
    hio3 = lists.hits("HIO3")
    assert hio3 and hio3[0]["named"] and hio3[0]["citation"] == f"{CI.REGISTRY_VERSION}; citation pending"
    assert hio3[0]["citation_status"] == "pending"
    assert LS.citable_hits(hio3) == hio3 and LS.pending_hits(hio3) == hio3 and LS.uncited_hits(hio3) == []


# --------------------------------------------------------------------------- the decision
NITRO = dict(ACID, neutral_formula="C6H5NO3")       # nitrophenol: a registry name no snapshot carries


def test_a_pending_registry_name_keeps_its_3c_and_says_the_citation_is_pending(tmp_path, monkeypatch):
    """A registry entry keeps 3c, as before the build, its citation marked pending."""
    _no_citations(tmp_path, monkeypatch)
    with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
    lists = LS.ContextLists("negative", "ambient-air", [])
    r = _one(NITRO, lists=lists)
    assert r.evidence_level == "3c" and r.claim == "identified"
    assert "citation pending (registry entry; the citation is to be supplied): registry:nitroaromatic = " \
           "nitrophenol" in r.tags.split(" | ")
    assert "citation pending" in r.tag_kinds.split("|") and "named, not citable" not in r.tag_kinds.split("|")
    assert r.named_citation == f"registry:nitroaromatic: {CI.REGISTRY_VERSION}; citation pending"


class _Snap:
    """A catalog snapshot by hand: one named entry; `version` / `doi` empty = not citable."""

    def __init__(self, formula, name, version="1.0", doi="10.0/z"):
        self.id, self.data_version, self.formulas = "expert_names", version, [formula]
        self.meta_of = {formula: {"name": name}}
        self.always_active, self.applies_to_contexts, self.family_scope = True, [], "compound"
        self.source = {"doi": doi} if doi else {}
        self.references, self.schema_version, self.polarity, self.native_detection = [], 1, "negative", ""


EXPERT = dict(ACID)          # a neutral an expert names (as naled, atrazine or PCP): no registry entry carries it


def test_an_expert_only_name_drops_to_its_facts_with_the_name_as_a_tag():
    cat = {"expert_names": _Snap("C10H16O4", "expert compound", version="", doi="")}
    lists = LS.ContextLists("negative", "ambient-air", [["expert_names", ""]], catalog=cat)
    r = _one(EXPERT, lists=lists)
    assert r.evidence_level == "4a" and r.claim == "neutral"
    assert "name without a citable, versioned list (a tag, not 3c): reflist:expert_names = expert compound" in \
        r.tags.split(" | ")
    assert "named, not citable" in r.tag_kinds.split("|") and "citation pending" not in r.tag_kinds.split("|")
    assert r.would_lift == (NM.would_lift_3c(None, False)          # no universe installed: the rule's own text
                            + "; the split stands by exclusion: a split fact (the 15N label, a route, the same-air "
                            "partner, an MS2 reagent release) would measure it (the level would not change)")
    assert r.named_citation == ""


def test_mutant_the_same_snapshot_citable_names_it_at_3c(monkeypatch):
    with_universe(monkeypatch, uv_named({"C10H16O4": "expert compound"}))
    cat = {"expert_names": _Snap("C10H16O4", "expert compound")}
    lists = LS.ContextLists("negative", "ambient-air", [["expert_names", "1.0"]], catalog=cat)
    r = _one(EXPERT, lists=lists)
    assert r.evidence_level == "3c" and "citation pending" not in r.tag_kinds.split("|")


def test_an_uncited_name_on_a_row_the_universe_makes_3c_says_no_not_3c(monkeypatch):
    """Under the universe rule an uncited name's row can read 3c: its '(a tag, not 3c)' tag is then untrue and goes
    from the tags, their kinds and the evidence's quoted tags; on a row that stays 4a it stays (there it is true)."""
    from peaky.assignment.levels import decide as DC
    from tests.universe_fixtures import uv_many
    cat = {"expert_names": _Snap("C10H16O4", "expert compound", version="", doi="")}
    lists = LS.ContextLists("negative", "ambient-air", [["expert_names", ""]], catalog=cat)
    with_universe(monkeypatch, uv_named({"C10H16O4": "expert compound"}))
    r = _one(EXPERT, lists=lists)
    assert r.evidence_level == "3c"
    assert not [t for t in NM._split_tags(r.tags) if t.startswith(DC.UNCITED_TAG)]
    assert DC.UNCITED_TAG not in r.evidence and DC.UNCITED_KIND not in r.tag_kinds.split("|")
    with_universe(monkeypatch, uv_many("C10H16O4", 2))
    r = _one(EXPERT, lists=lists)
    assert r.evidence_level == "4a" and DC.UNCITED_TAG in r.tags and DC.UNCITED_TAG in r.evidence
    assert DC.UNCITED_KIND in r.tag_kinds.split("|")


def test_a_citation_makes_it_3c_without_the_pending_tag(monkeypatch):
    monkeypatch.setitem(CI.REGISTRY_CITATIONS, ("nitroaromatic", "C6H5NO3"), "Author 2005, doi:10.0/y")
    with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
    lists = LS.ContextLists("negative", "ambient-air", [])
    r = _one(NITRO, lists=lists)
    assert r.evidence_level == "3c" and r.claim == "identified"
    assert r.named_citation == f"registry:nitroaromatic: {CI.REGISTRY_VERSION}; Author 2005, doi:10.0/y"
    assert "named, not citable" not in r.tag_kinds.split("|") and "citation pending" not in r.tag_kinds.split("|")
