"""Citations of the context lists (scale 0.11.0): 3c needs a citable, versioned list.

A reference-list snapshot is citable when it carries a version and a citation of its source: the lock's
``source_doi``, else the first of its own ``references`` with a DOI or an ISBN (`reflist_citation`).

The pass-0 registry (passes.directors._known_species) is versioned by REGISTRY_VERSION. An entry of a compound-scope
family names its compound, and its citation is one of (`registry_cite`, in this order):

- a hand citation in REGISTRY_CITATIONS ({(family, formula): text, or {"status": "cited" | "pending", "citation":
  text}}): a test or an override;
- a filled row of the citation data file (REGISTRY_CITATIONS_FILE, peaky/data/registry_citations.csv: name, formula,
  citation, doi_or_url, note): the literature that names the compound in its family's context, matched by formula
  and an agreeing name (`names_agree`). Citations are supplied by the maintainer -- a literature reference is never written
  from memory -- and are added to the file without a code edit;
- a citable catalog snapshot that names the same compound: the same formula under a name that agrees with the
  registry's (`names_agree`: a name or abbreviation equal after keeping letters only, or one name containing the
  other at >= NAME_MIN_LETTERS letters). The citation names the snapshot, its version and DOI, and the name it gives.
  The snapshot need not be active in the run: it is the citation, the registry is the context;
- a data-file row with status 'expert': the entry's name fixes no single compound (a homologue, a transformation
  product, an unnamed ion, an isomer-unspecified name); it is an expert-only name (below), never 3c;
- else the citation is PENDING (the registry entry keeps its 3c, as before the build,
  with the tag 'citation pending'; `registry_citations` lists every entry with its status, `pending_registry` the
  pending ones, for the user to fill).

An expert-only name -- one no registry entry and no citable catalog snapshot carries (a named entry of a snapshot
with no version or no source citation) -- names the neutral as a TAG, never 3c: the pair keeps the level its facts
give (4a / 4b). Formula-only and class entries are tags, as before.
"""
from __future__ import annotations

import csv
import os
import re

__version__ = "0.3.0"  # an 'expert' row of the data file makes a registry entry an expert-only name (tag, never 3c); 0.2.0: an uncited registry entry is 'citation pending' (keeps 3c); citations from a data file

#: the pass-0 registry's version (bumped whenever an entry or a citation changes)
REGISTRY_VERSION = "registry 2026.11.17"
#: {(family, formula): citation text | {"status": STATUS_CITED | STATUS_PENDING, "citation": text}} -- hand
#: citations (tests, overrides). The literature naming a registry compound in its family's context lives in
#: REGISTRY_CITATIONS_FILE; supplied by the maintainer, never written from memory.
REGISTRY_CITATIONS: dict = {}
#: the citation data file: one row per registry compound the user has a citation for (name, formula, citation,
#: doi_or_url, note); a row with an empty citation is no citation
REGISTRY_CITATIONS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                                       "registry_citations.csv")
REGISTRY_CITATION_COLUMNS = ("name", "formula", "status", "citation", "doi_or_url", "note")
STATUS_CITED = "cited"
STATUS_PENDING = "pending"
#: a registry entry whose name fixes no single compound (a homologue, a transformation product, an unnamed ion, an
#: isomer-unspecified name): an expert-only name -- a tag at the level its facts give, never 3c
STATUS_EXPERT = "expert"
#: the citation text of a registry entry whose citation is pending (it still names the compound at 3c)
PENDING_TEXT = "citation pending"
NAME_MIN_LETTERS = 5


def _letters(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


def _name_tokens(name: str) -> list[str]:
    """The names a label gives: its parts split at ';', its main name before '(' and each abbreviation inside the
    parentheses (split at '/' and ','), letters only."""
    out = []
    for part in str(name).split(";"):
        part = part.strip()
        if not part:
            continue
        out.append(_letters(part))
        main = part.split("(")[0]
        out.append(_letters(main))
        for inner in re.findall(r"\(([^)]*)\)", part):
            out += [_letters(x) for x in re.split(r"[/,]", inner)]
    return [x for x in dict.fromkeys(out) if x]


def names_agree(a: str, b: str) -> bool:
    """Two compound names agree: a name or abbreviation of one equals one of the other's (letters only), or one
    name contains the other at >= NAME_MIN_LETTERS letters."""
    ta, tb = _name_tokens(a), _name_tokens(b)
    if set(ta) & set(tb):
        return True
    return any(len(x) >= NAME_MIN_LETTERS and len(y) >= NAME_MIN_LETTERS and (x in y or y in x)
               for x in ta for y in tb)


def reflist_citation(L, lock_doi: str | None = None) -> str:
    """'<id> <version>, doi:<doi>' (or isbn:) of a catalog snapshot; '' when it has no version or no citation."""
    ver = str(getattr(L, "data_version", "") or "")
    if not ver:
        return ""
    src = getattr(L, "source", None) or {}
    doi = lock_doi or (src.get("doi") if isinstance(src, dict) else None)
    isbn = None
    for r in getattr(L, "references", ()) or ():
        if not isinstance(r, dict):
            continue
        doi = doi or r.get("doi")
        isbn = isbn or r.get("isbn")
    cite = f"doi:{doi}" if doi else f"isbn:{isbn}" if isbn else ""
    return f"{L.id} {ver}, {cite}" if cite else ""


_INDEX: dict = {}


def catalog_names(cat, fkey, fcounts) -> dict:
    """{formula key: [(snapshot id, name, citation)]} over the NAMED entries of every citable snapshot of ``cat``
    (cached per catalog object)."""
    k = id(cat)
    hit = _INDEX.get(k)
    if hit is not None and hit[0] is cat:
        return hit[1]
    idx: dict = {}
    for lid, L in (cat or {}).items():
        cite = reflist_citation(L)
        if not cite or str(getattr(L, "family_scope", "compound")) == "class":
            continue
        meta = L.meta_of or {}
        has_names = any((meta.get(f) or {}).get("name") for f in L.formulas)
        for f in L.formulas:
            mf = meta.get(f) or {}
            nm = mf.get("name") or (str(mf.get("origin") or "") if has_names else "")
            key = fkey(fcounts(f)) if fcounts(f) else None
            if key and nm:
                idx.setdefault(key, []).append((lid, str(nm), cite))
    _INDEX.clear()
    _INDEX[k] = (cat, idx)
    return idx


_FILE_CACHE: dict = {}


def read_citation_file(path: str | None = None) -> list[dict]:
    """The filled rows of the citation data file (REGISTRY_CITATIONS_FILE, or `path`): [{name, formula, status,
    citation, doi_or_url, note}] -- a 'cited' row (status empty = cited) with a non-empty citation, or an 'expert' row
    (the entry is an expert-only name). A missing file reads as no row; cached per path and mtime."""
    p = os.path.abspath(path or REGISTRY_CITATIONS_FILE)
    try:
        mt = os.path.getmtime(p)
    except OSError:
        return []
    hit = _FILE_CACHE.get(p)
    if hit is not None and hit[0] == mt:
        return hit[1]
    rows = []
    with open(p, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r = {c: str(r.get(c) or "").strip() for c in REGISTRY_CITATION_COLUMNS}
            r["status"] = r["status"].lower() or (STATUS_CITED if r["citation"] else "")
            if r["formula"] and (r["status"] == STATUS_EXPERT or (r["status"] == STATUS_CITED and r["citation"])):
                rows.append(r)
    _FILE_CACHE[p] = (mt, rows)
    return rows


def _file_row(formula: str, label: str, fkey, fcounts, path: str | None = None) -> dict | None:
    """The data file's row of a registry entry (None = none): a row of the same formula whose name agrees with the
    registry's label (a row with no name matches on the formula alone)."""
    c = fcounts(formula)
    if not c:
        return None
    k = fkey(c)
    for r in read_citation_file(path):
        rc = fcounts(r["formula"])
        if not rc or fkey(rc) != k or (r["name"] and not names_agree(label, r["name"])):
            continue
        return r
    return None


def _file_citation(formula: str, label: str, fkey, fcounts, path: str | None = None) -> str:
    """The data file's citation of a registry entry ('' = none, or an expert row)."""
    r = _file_row(formula, label, fkey, fcounts, path)
    if r is None or r["status"] != STATUS_CITED:
        return ""
    return r["citation"] + (f", {r['doi_or_url']}" if r["doi_or_url"] else "")


def registry_cite(family: str, formula: str, label: str, index: dict, fkey, fcounts) -> tuple[str, str]:
    """(citation text, status) of one compound-scope registry entry: its hand citation, else the data file's, else
    the first citable snapshot naming the same compound (`names_agree`) -- status STATUS_CITED -- else the
    pending text, status STATUS_PENDING (the entry keeps its 3c, tagged 'citation pending'). A data-file row with
    status 'expert' gives ('', STATUS_EXPERT): the name fixes no single compound, so it is a tag, never 3c."""
    hand = REGISTRY_CITATIONS.get((str(family), str(formula)))
    if isinstance(hand, dict):
        if hand.get("status") == STATUS_PENDING:
            return f"{REGISTRY_VERSION}; {PENDING_TEXT}", STATUS_PENDING
        hand = hand.get("citation")
    if hand:
        return f"{REGISTRY_VERSION}; {hand}", STATUS_CITED
    row = _file_row(formula, label, fkey, fcounts)
    if row is not None and row["status"] == STATUS_EXPERT:
        return "", STATUS_EXPERT          # an expert-only name: no citation, so a tag (lists.citable_hits), never 3c
    filed = _file_citation(formula, label, fkey, fcounts)
    if filed:
        return f"{REGISTRY_VERSION}; {filed}", STATUS_CITED
    c = fcounts(formula)
    for lid, nm, cite in (index.get(fkey(c)) if c else None) or ():
        if names_agree(label, nm):
            return f"{REGISTRY_VERSION}; {cite} names {formula} as '{nm}'", STATUS_CITED
    return f"{REGISTRY_VERSION}; {PENDING_TEXT}", STATUS_PENDING


def registry_citation(family: str, formula: str, label: str, index: dict, fkey, fcounts) -> str:
    """The citation text of one registry entry (`registry_cite`; a pending citation reads 'citation pending')."""
    return registry_cite(family, formula, label, index, fkey, fcounts)[0]


def registry_citations(polarity: str, context=None, cat=None) -> list[dict]:
    """Every compound-scope registry entry of a polarity (and context) that can name a neutral (radicals are never
    a context-list hit) with its citation: [{family, formula, name, status, citation}] (status STATUS_CITED or
    STATUS_PENDING)."""
    from peaky.assignment import evidence as EV
    from peaky.assignment import reflists as RL
    from peaky.assignment.levels.routes import fcounts, fkey
    from peaky.assignment.passes.directors import _known_species
    cat = RL.load_catalog() if cat is None else cat
    idx = catalog_names(cat, fkey, fcounts)
    out = []
    for fam, table in _known_species(polarity, context).items():
        if str(fam).startswith("contaminant:") or EV.family_scope(fam) != "compound":
            continue
        for f, label in table.items():
            if RL.is_radical(f):
                continue          # a radical is never a context-list hit (levels.lists)
            text, status = registry_cite(fam, f, str(label), idx, fkey, fcounts)
            out.append(dict(family=fam, formula=f, name=str(label), status=status, citation=text))
    return out


def pending_registry(polarity: str, context=None, cat=None) -> list[tuple[str, str, str]]:
    """[(family, formula, label)] of the compound-scope registry entries whose citation is pending (what the pending rule still
    needs from the user)."""
    return [(r["family"], r["formula"], r["name"]) for r in registry_citations(polarity, context, cat)
            if r["status"] == STATUS_PENDING]


#: the name the list had before the pending status (an uncited registry entry is a pending one)
uncited_registry = pending_registry
