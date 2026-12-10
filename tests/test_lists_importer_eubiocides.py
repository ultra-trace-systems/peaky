"""The NORMAN-SLE S28 EUBIOCIDES importer, offline: parsing, exclusion, the exact
header contract, the product-type columns, the built snapshot, and the bundled
copy's pin.

The fixture is four real rows of the source file (header + DCOIT, the Kathon 886
mixture with no formula, MIT with a note in its acronym cell, and a potassium
salt the mass table cannot hold), in the source's UTF-8.
"""
import csv
import io
import json
import os
import warnings

import pytest

from peaky.assignment import reflists as RL
from peaky.lists import lock as LK
from peaky.lists import snapshot as SN
from peaky.lists.importers import IMPORTERS, eubiocides as B
from peaky.paths import pkg_data

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "lists", "eubiocides_head.csv")
BUNDLED = os.path.join(pkg_data("peaklists"), f"{B.LIST_ID}.json")


def test_the_importer_is_registered():
    assert IMPORTERS[B.SOURCE_ID] is B


def test_parse_keeps_neutrals_with_their_product_types_and_excludes_the_rest_with_a_reason():
    species, excluded, warn = B.parse_csv(FIX)
    by = {s["acronym"]: s for s in species}
    d = by["DCOIT"]
    assert d["formula"] == "C11H17Cl2NOS" and d["name"].startswith("4,5-Dichloro-2-octyl")
    assert d["cas"] == "64359-81-5" and d["ids"] == {"dtxsid": "DTXSID5032315"} and d["radical"] is False
    assert d["inchikey_block"] == "PORQOHRXAJJKGK"
    assert d["product_types"]["approved"] == [8, 21] and d["product_types"]["in_review"] == [7, 9, 10, 11]
    assert d["product_types"]["approved_labels"] == ["wood preservatives", "antifouling products"]
    assert d["phase_out"] is None and d["n_products_2018"] == {"de": 304, "eu": 0}
    m = by["MIT"]                                   # the note after the acronym is dropped
    assert m["formula"] == "C4H5NOS" and m["cas"] == "2682-20-4"
    reasons = {e["name"]: e["reason"] for e in excluded}
    assert any("K" in r for n, r in reasons.items() if "sorbate" in n.lower())   # not a neutral over the mass table
    assert reasons["Bio-Perge"].startswith("no formula")   # the CMIT/MIT mixture (Kathon 886), the list's '-'
    assert warn == []                                # source masses agree with peaky's


def test_display_keys_stay_out_of_the_content_hash():
    species, _, _ = B.parse_csv(FIX)
    stripped = [{k: v for k, v in s.items() if k in SN.SPECIES_KEYS} for s in species]
    assert SN.species_sha256(species) == SN.species_sha256(stripped)
    assert "product_types" not in SN.canonical_species(species)[0]


def test_a_changed_header_fails_loudly():
    text = open(FIX, encoding=B.ENCODING).read().replace("MOLECULAR_FORMULA", "MOL FORMULA", 1)
    with pytest.raises(B.HeaderMismatch, match="MOLECULAR_FORMULA"):
        B.parse_text(text)
    # a reordered header fails too: the parser is positional by name, never by guess
    rows = list(csv.reader(io.StringIO(open(FIX, encoding=B.ENCODING).read())))
    rows[0] = rows[0][1:] + rows[0][:1]
    with pytest.raises(B.HeaderMismatch):
        B.parse_rows(rows[1:], header=rows[0])


def test_product_type_cells_parse_defensively():
    assert B._pt_list("8,21") == [8, 21] and B._pt_list("") == [] and B._pt_list(None) == []
    assert B._pt_list("7, 9,x,10") == [7, 9, 10]
    assert B._acronym("CMI (also as part of mixture with CAS no. 55965-84-9)") == "CMI"
    assert B._acronym(None) is None and B._acronym("DCOIT") == "DCOIT"
    assert B._cell({"a": "-"}, "a") is None and B._cell({"a": " x "}, "a") == "x"


def test_build_snapshot_validates_and_pins(tmp_path):
    species, excluded, warn = B.parse_csv(FIX)
    d = B.build_snapshot(species, excluded, warn, retrieved_utc="2026-11-05T00:00:00Z")
    assert SN.validate_snapshot(d) == []
    assert d["id"] == B.LIST_ID and d["roles"] == ["name"] and d["family_scope"] == "compound"
    assert d["source"]["md5"] == B.MD5 and d["source"]["licence"] == "CC-BY-4.0" and d["source"]["encoding"] == "utf-8"
    assert d["provenance"]["n_excluded"] == 2 and "CC-BY-4.0" in d["provenance"]["attribution"]
    assert d["provenance"]["product_types"]["21"] == "antifouling products"
    p = SN.write_snapshot(str(tmp_path / f"{B.LIST_ID}.json"), d)
    LK.write_lock(str(tmp_path), LK.update_lock(LK.read_lock(str(tmp_path)), d, p))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat = RL.load_catalog(str(tmp_path))
    L = cat[B.LIST_ID]
    assert L.pinned is True and L.data_version == B.VERSION and L.roles == ("name",)
    assert L.meta_of["C11H17Cl2NOS"]["name"].startswith("4,5-Dichloro-2-octyl")
    assert L.meta_of["C11H17Cl2NOS"]["cas"] == "64359-81-5"


def test_run_from_file_refuses_a_file_that_is_not_the_published_one(tmp_path):
    with pytest.raises(B.ChecksumMismatch):
        B.run(dest_dir=str(tmp_path), from_file=FIX)


# ---------------------------------------------------------------- the bundled copy
def test_the_bundled_snapshot_is_the_published_list_pinned():
    d = json.load(open(BUNDLED, encoding="utf-8"))
    assert SN.validate_snapshot(d) == []
    assert d["source"]["md5"] == B.MD5 and d["source"]["bytes"] == B.BYTES and d["source"]["version"] == B.VERSION
    assert d["importer"] == {"name": "peaky.lists.importers.eubiocides", "version": B.__version__}
    lock = LK.read_lock(pkg_data("peaklists"))
    assert lock["lists"][B.LIST_ID]["sha256"] == d["sha256"] == SN.species_sha256(d["species"])
    by = {s["formula"]: s for s in d["species"]}
    assert by["C11H17Cl2NOS"]["acronym"] == "DCOIT" and 21 in by["C11H17Cl2NOS"]["product_types"]["approved"]
    for f in ("C4H4ClNOS", "C4H5NOS", "C7H5NOS", "C11H19NOS", "C12H17NO", "C10H19O6PS2", "C8H12INO2"):
        assert f in by, f                            # CMIT, MIT, BIT, OIT, DEET, malathion, IPBC
    assert d["n_species"] == len(d["species"]) == 124 and d["provenance"]["n_excluded"] == 36


def test_the_bundled_list_is_not_active_unless_asked(monkeypatch, tmp_path):
    monkeypatch.setenv(LK.LISTS_DIR_ENV, str(tmp_path / "none"))
    RL.clear_catalog_cache()
    lists, _ = RL.activate("Ur 122-600 field batch", "field campaign 2026", "uronium")
    assert B.LIST_ID not in {L.id for L in lists}
    lists, _, rec = RL.activate("Ur 122-600 field batch", "field campaign 2026", "uronium", record=True,
                                include=B.LIST_ID)
    assert B.LIST_ID in {L.id for L in lists}
    me = next(r for r in RL.lists_record(lists, rec) if r["id"] == B.LIST_ID)
    assert me["pinned"] is True and me["how_activated"] == "explicit (--lists)" and me["version"] == B.VERSION
