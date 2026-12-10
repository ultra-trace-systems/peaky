"""NORMAN-SLE S28 EUBIOCIDES: biocidal active substances from the NORMAN priority list.

Source: Rüdel, H. (Fraunhofer IME) for the NORMAN network (2018), "S28 | EUBIOCIDES |
Biocides from the NORMAN Priority List", distributed by the NORMAN Suspect List
Exchange (Zenodo record 3542001, concept DOI 10.5281/zenodo.2648819, licence
CC-BY-4.0). 160 substances used in the EU as biocides (some also as plant-protection
products or industrial chemicals) or recently banned as biocides, with the ECHA
Biocidal Products Regulation status of January 2018: the product types (PT) each
substance is approved for or under review for, the number of authorised products,
and phase-out notes.

Why this list: the isothiazolinone preservatives (MIT, CMIT, BIT, OIT, DCOIT), the
antifoulants (DCOIT, tolylfluanid, dichlofluanid, cybutryne), repellents (DEET,
p-menthane-3,8-diol) and material preservatives (IPBC, carbendazim, propiconazole)
are what a urea or ammonium CIMS sees downwind of a built or marine environment,
and none of them is on the consumer-product list (S22) except malathion, MIT, BIT
and DEET. The product-type columns are kept per species (display-only keys, outside
the content hash) so a named hit can say what the substance is registered for.
"""
from __future__ import annotations

import csv
import io
import json
import os
from datetime import datetime, timezone

from peaky.chem import chemistry as C
from peaky.lists.importers.epacons import (  # the shared contract of a Zenodo importer
    MASS_WARN_DA, ChecksumMismatch, HeaderMismatch, ImporterError, _clean_name, md5_of,
)

__version__ = "0.1.0"

SOURCE_ID = "norman_sle_s28_eubiocides"
LIST_ID = SOURCE_ID

RECORD_ID = 3542001
CONCEPT_DOI = "10.5281/zenodo.2648819"
DOI = "10.5281/zenodo.3542001"
VERSION = "NORMAN-SLE-S28.0.1.1"
FILE = "EUBIOCIDES_30072018.csv"
BYTES = 60870
MD5 = "9345c6be8f0c996cac228ad5270d1012"
LICENCE = "CC-BY-4.0"
ZENODO_API = "https://zenodo.org/api/records/{id}"
URL = f"https://zenodo.org/api/records/{RECORD_ID}/files/{FILE}/content"

#: the file is UTF-8 (no byte-order mark); recorded in source.encoding
ENCODING = "utf-8"

#: the exact header the parser was written for; any difference is a HeaderMismatch
HEADER = ("Individual_substance", "Acronym", "CAS_nr", "DTXSID", "PREFERRED_NAME", "CASRN", "INCHIKEY",
          "IUPAC_NAME", "SMILES", "INCHI_STRING", "MOLECULAR_FORMULA", "MONOISOTOPIC_MASS",
          "MS_READY_SMILES", "MS_READY_InChIKeys",
          "Biocide_in_review_program_for_PT_(January_2018)", "Biocide_approved_for_PT_(January_2018)",
          "Number_of_products_authorised_in_Germany_by_BAuA_(January_2018)",
          "Number_of_products_authorised_in_Europe_by_ECHA_(January_2018)", "Biocide_status_phase_out")

ATTRIBUTION = ("NORMAN Suspect List Exchange, S28 | EUBIOCIDES | Biocides from the NORMAN Priority List "
               "(H. Rüdel, Fraunhofer IME, 2018), https://doi.org/10.5281/zenodo.2648819, CC-BY-4.0. "
               "Formulas re-derived in Hill notation; masses recomputed by peaky; entries that are not "
               "a neutral molecule over peaky's mass table are listed under provenance.excluded.")

REFERENCES = [
    {"authors": "Rüdel, H.",
     "title": "S28 | EUBIOCIDES | Biocides from the NORMAN Priority List",
     "publisher": "NORMAN Suspect List Exchange, Zenodo", "year": 2018,
     "doi": CONCEPT_DOI, "version": VERSION},
    {"authors": "Mohammed Taha, H.; Aalizadeh, R.; Alygizakis, N.; et al.",
     "title": "The NORMAN Suspect List Exchange (NORMAN-SLE): facilitating European and worldwide "
              "collaboration on suspect screening in high resolution mass spectrometry",
     "publisher": "Environ. Sci. Eur. 34, 104", "year": 2022,
     "doi": "10.1186/s12302-022-00680-6"},
]

#: the EU Biocidal Products Regulation product types named in the list (Annex V, BPR 528/2012)
PRODUCT_TYPES = {
    1: "human hygiene", 2: "disinfectants not for direct human/animal use", 3: "veterinary hygiene",
    4: "food and feed area", 5: "drinking water", 6: "preservatives for products during storage",
    7: "film preservatives", 8: "wood preservatives", 9: "fibre, leather, rubber and polymerised materials",
    10: "construction material preservatives", 11: "liquid-cooling and processing systems",
    12: "slimicides", 13: "working or cutting fluids", 14: "rodenticides", 15: "avicides",
    16: "molluscicides, vermicides", 17: "piscicides", 18: "insecticides, acaricides",
    19: "repellents and attractants", 20: "other vertebrates", 21: "antifouling products",
    22: "embalming and taxidermist fluids",
}


# ------------------------------------------------------------------ fetch (network; importer only)
def fetch(dest_dir: str, *, log=print) -> tuple[str, dict]:
    """Download the record's file into `dest_dir` and verify it against BOTH the
    constants above and the record's own file entry (size + md5). Returns
    (path, record_json). The only network code of this importer."""
    import urllib.request
    os.makedirs(dest_dir, exist_ok=True)
    with urllib.request.urlopen(ZENODO_API.format(id=RECORD_ID), timeout=60) as r:
        record = json.loads(r.read().decode("utf-8"))
    files = {f.get("key"): f for f in record.get("files", [])}
    if FILE not in files:
        raise ImporterError(f"record {RECORD_ID} has no file {FILE!r}; files: {sorted(files)}")
    entry = files[FILE]
    rec_md5 = str(entry.get("checksum", "")).split(":")[-1]
    if rec_md5 != MD5 or int(entry.get("size", -1)) != BYTES:
        raise ChecksumMismatch(f"record {RECORD_ID}/{FILE}: Zenodo says md5 {rec_md5} size {entry.get('size')}, "
                               f"this importer was written for md5 {MD5} size {BYTES} -- a new version? "
                               "update the constants deliberately")
    path = os.path.join(dest_dir, FILE)
    log(f"[lists import] fetching {URL} -> {path}")
    with urllib.request.urlopen(URL, timeout=120) as r, open(path, "wb") as fh:
        fh.write(r.read())
    verify_file(path)
    return path, record


def verify_file(path: str) -> None:
    size = os.path.getsize(path)
    got = md5_of(path)
    if size != BYTES or got != MD5:
        raise ChecksumMismatch(f"{path}: size {size} md5 {got}; expected size {BYTES} md5 {MD5}")


# ------------------------------------------------------------------ parse (pure)
def _cell(row: dict, key: str) -> str | None:
    """A cell with the list's '-' (not given) read as None."""
    v = str(row.get(key) or "").strip()
    return None if v in ("", "-") else v


def _pt_list(v: str | None) -> list[int]:
    """'8,21' -> [8, 21]; anything that is not an integer is dropped."""
    out = []
    for tok in (v or "").replace(";", ",").split(","):
        tok = tok.strip()
        if tok.isdigit():
            out.append(int(tok))
    return out


def _int_or_none(v: str | None):
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def _acronym(v: str | None) -> str | None:
    """The acronym column also carries notes ('MIT (also as part of mixture ...)'):
    keep the token before the first ' ('."""
    if not v:
        return None
    head = v.split(" (", 1)[0].strip()
    return head or None


def parse_rows(rows, *, header) -> tuple[list, list, list]:
    """(species, excluded, mass_warnings) from an iterable of CSV rows whose first
    row is the header. The header must equal `HEADER` exactly."""
    from peaky.assignment import reflists as RL
    header = [h.strip() for h in header]
    if tuple(header) != HEADER:
        missing = [h for h in HEADER if h not in header]
        extra = [h for h in header if h not in HEADER]
        raise HeaderMismatch(f"{FILE}: header differs from the one this importer was written for; "
                             f"missing {missing}, unexpected {extra}, order {header}")
    species, excluded, warn = [], [], []
    for raw in rows:
        if not raw or all(not str(x).strip() for x in raw):
            continue
        row = dict(zip(HEADER, raw))
        fraw = _cell(row, "MOLECULAR_FORMULA")
        name = _clean_name(_cell(row, "PREFERRED_NAME") or _cell(row, "Individual_substance") or "")
        dtxsid = _cell(row, "DTXSID")
        if not fraw:
            # the list writes '-' for a mixture or a substance without one structure
            # (Kathon 886 = CMIT/MIT; quaternary ammonium blends; polymers)
            excluded.append({"formula_raw": fraw or "-", "name": name, "dtxsid": dtxsid,
                             "reason": "no formula (mixture / UVCB, no single structure)"})
            continue
        cnt = C.parse_formula(fraw)
        formula = C.format_formula(cnt)
        reason = RL._not_a_neutral(formula) if formula else "unparseable formula"
        if reason:
            excluded.append({"formula_raw": fraw, "name": name, "dtxsid": dtxsid, "reason": reason})
            continue
        try:
            src_mass = float(_cell(row, "MONOISOTOPIC_MASS") or "nan")
        except ValueError:
            src_mass = float("nan")
        own = C.neutral_mass(formula)
        if src_mass == src_mass and abs(src_mass - own) > MASS_WARN_DA:
            warn.append({"formula": formula, "name": name, "source_mass": src_mass, "peaky_mass": round(own, 6)})
        ik = _cell(row, "INCHIKEY")
        approved = _pt_list(_cell(row, "Biocide_approved_for_PT_(January_2018)"))
        review = _pt_list(_cell(row, "Biocide_in_review_program_for_PT_(January_2018)"))
        species.append({
            # the canonical (hashed) keys
            "formula": formula,
            "name": name,
            "inchikey": ik,
            "inchikey_block": ik.split("-")[0] if ik else None,
            "cas": _cell(row, "CASRN") or _cell(row, "CAS_nr"),
            "ids": {"dtxsid": dtxsid},
            "radical": bool(C.odd_electron(formula)),
            # display-only keys (snapshot.SPECIES_KEYS leaves them out of the hash)
            "acronym": _acronym(_cell(row, "Acronym")),
            "product_types": {"approved": approved, "in_review": review,
                              "approved_labels": [PRODUCT_TYPES.get(p, str(p)) for p in approved]},
            "phase_out": _cell(row, "Biocide_status_phase_out"),
            "n_products_2018": {
                "de": _int_or_none(_cell(row, "Number_of_products_authorised_in_Germany_by_BAuA_(January_2018)")),
                "eu": _int_or_none(_cell(row, "Number_of_products_authorised_in_Europe_by_ECHA_(January_2018)"))},
        })
    return species, excluded, warn


def parse_csv(path: str) -> tuple[list, list, list]:
    with open(path, encoding=ENCODING, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        return parse_rows(reader, header=header)


def parse_text(text: str) -> tuple[list, list, list]:
    reader = csv.reader(io.StringIO(text))
    return parse_rows(reader, header=next(reader))


# ------------------------------------------------------------------ build (pure)
def build_snapshot(species, excluded, mass_warnings, *, retrieved_utc: str | None = None,
                   record: dict | None = None, source_path: str | None = None) -> dict:
    from peaky.lists import snapshot as SN
    retrieved_utc = retrieved_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    d = {
        "schema_version": SN.SCHEMA_V2,
        "id": LIST_ID,
        "system": "biocides",
        "label": "EU biocidal active substances, NORMAN priority list (NORMAN-SLE S28 EUBIOCIDES, Rüdel 2018)",
        "data_version": VERSION,
        "polarity": "both",
        "native_detection": "regulatory list (ECHA Biocidal Products Regulation status, January 2018); not a measurement",
        "always_active": False,
        "applies_to_contexts": ["biocides", "antifouling", "marine", "consumer_products", "indoor_air", "urban_air"],
        "roles": ["name"],
        "family_scope": "compound",
        "source": {
            "kind": "norman-sle",
            "doi": DOI,
            "concept_doi": CONCEPT_DOI,
            "record_id": RECORD_ID,
            "version": VERSION,
            "file": FILE,
            "bytes": BYTES,
            "md5": MD5,
            "retrieved_utc": retrieved_utc,
            "licence": LICENCE,
            "url": URL,
            "encoding": ENCODING,
            "publication_date": (record or {}).get("metadata", {}).get("publication_date"),
        },
        "importer": {"name": "peaky.lists.importers.eubiocides", "version": __version__},
        "references": REFERENCES,
        "provenance": {
            "attribution": ATTRIBUTION,
            "extracted_from": source_path or FILE,
            "verification": "Zenodo record file entry (size + md5) and the importer's constants; exact header asserted",
            "excluded": excluded,
            "n_excluded": len(excluded),
            "mass_warnings": mass_warnings,
            "n_mass_warnings": len(mass_warnings),
            "product_types": {str(k): v for k, v in PRODUCT_TYPES.items()},
            "caveat": "a regulatory list of biocidal active substances: a name is a context-list entry "
                      "(level 3c at most), never evidence by itself; isomers are open, and one formula may "
                      "carry two names (the list holds both 2-phenoxyethanol and benzyl methyl ether, C8H10O2); "
                      "the product-type and product-count columns are the January 2018 EU status",
        },
        "n_species": len(species),
        "species": species,
    }
    d["sha256"] = SN.species_sha256(species)
    return d


# ------------------------------------------------------------------ run (the CLI verb)
def run(*, dest_dir: str, from_file: str | None = None, raw_dir: str | None = None, log=print) -> str:
    """Import into `dest_dir` (snapshot JSON + lock entry). `from_file` skips the
    download (an already-fetched CSV; still checksum-verified). Returns the
    snapshot path."""
    from peaky.lists import lock as LK
    from peaky.lists import snapshot as SN
    record = None
    if from_file:
        path = from_file
        verify_file(path)
    else:
        path, record = fetch(raw_dir or os.path.join(dest_dir, "_raw"), log=log)
    species, excluded, warn = parse_csv(path)
    d = build_snapshot(species, excluded, warn, record=record, source_path=os.path.basename(path))
    errs = SN.validate_snapshot(d)
    if errs:
        raise ImporterError("built snapshot is invalid: " + "; ".join(errs))
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, f"{LIST_ID}.json")
    SN.write_snapshot(out, d)
    LK.write_lock(dest_dir, LK.update_lock(LK.read_lock(dest_dir), d, out))
    log(f"[lists import] {LIST_ID}: {len(species)} species ({len(excluded)} excluded, "
        f"{len(warn)} mass warnings) -> {out}; sha256 {d['sha256'][:12]}; lock updated")
    return out
