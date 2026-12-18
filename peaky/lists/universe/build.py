"""Build the local name universe: one importer per source, a grouper that turns list entries into
compounds, and a byte-deterministic bundle written to a local directory.

Nothing a build writes is committed (the bundle dir carries a .gitignore of '*'). Inputs are named in the local
overlay TOML (paths + md5); every input's md5 is checked before it is read. The bundle:

  members.csv.gz    one row per kept source entry (source_id, entry_id, formula, scope, cid, name, dtxsid, ik14,
                    key_how, citation_status, show_name, show_from)
  compounds.csv.gz  one row per compound (cid)
  sources.json      the build's roles, per-importer counts (read / kept / refused by reason), present / coverage
  coverage.csv.gz   (source_id, formula) for partial-coverage sources only
  lock.json         version, provisional, sha256 of every file, roles sha256, peaky and builder versions, input md5s

Completeness is NOT frozen here: the level recomputes it at load from the roles in force x ``sources.json``
(levels.universe), so a roles override can never make an absent source look present-but-empty.
"""
from __future__ import annotations

import csv
import fnmatch
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tomllib
import zipfile
from collections import Counter, defaultdict

from peaky.lists.universe import schema as SCH

__version__ = "1.0.6"   # 1.0.6: imp_registry leaves out a context's known species for a profile-only channel (directors.PROFILE_CHANNEL_SPECIES); 1.0.5: a kept .gitignore that misses the list-derived files is warned about (stderr)
#                          1.0.4: the .gitignore only when absent; 1.0.3: check_bundle_roles (install, verify, by path)
#                          1.0.2: a bundle writes a .gitignore of everything; 1.0.1: a build and an install refuse
#                          roles that redistribute without a licence

MEMBER_COLUMNS = ("source_id", "entry_id", "formula", "scope", "cid", "name", "dtxsid", "ik14", "key_how",
                  "citation_status", "show_name", "show_from")
COMPOUND_COLUMNS = ("cid", "formula", "ik14", "dtxsid", "show_name", "show_from", "n_members", "sources")

#: peaky's own pass-0 registry labels that name a family member generically, not one compound (they count, never
#: lift: the name universe excludes generic labels)
REGISTRY_GENERIC_LABELS = frozenset({
    "malathion homolog (+CH2)", "malathion homolog (-CH2)", "malathion transformation product (-C2H6O)",
    "organothiophosphate (C16 N-dithioate; Cl2 isobar)", "nitrophenol", "nitrocatechol", "dinitrocresol",
    "methylthiazole", "methylthiophene", "dithiocarbamate methyl ester (methyl dimethyldithiocarbamate-type)"})
#: registry families whose entries name a class, not a compound (membership only, never counted)
REGISTRY_CLASS_FAMILIES = frozenset({"perfluoroacid", "chlorinated_paraffin", "contaminant:silanediol"})
#: registry families that are no neutral list (a pseudo-formula ion)
REGISTRY_SKIP_FAMILIES = frozenset({"easyic_hydride"})
#: registry labels whose parenthetical slash lists two compounds (split) or synonyms (kept one)
REGISTRY_SPLIT = {"tri-n-butyl phosphate (TBP / TiBP)": ["tributyl phosphate (TBP)", "triisobutyl phosphate (TiBP)"],
                  "tricresyl phosphate (TMPP / TCrP)": ["tricresyl phosphate (TMPP; TCrP)"],
                  "tris(chloroisopropyl) phosphate (TCPP / TCIPP)": ["tris(chloroisopropyl) phosphate (TCPP; TCIPP)"]}

#: the fields of a kept entry, as a compact tuple between import and grouping (memory)
_KEPT = ("source_id", "entry_id", "formula", "scope", "name", "dtxsid", "ik14", "key_how", "citation_status",
         "acronym", "synonyms", "dsstox_name")
_EL = re.compile(r"([A-Z][a-z]?)(\d*)")
_OK_FORMULA = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")


class BuildError(RuntimeError):
    """A build that must not produce a bundle (digest mismatch, missing input of an active required source)."""


# ---------------------------------------------------------------------------
# normalisation
# ---------------------------------------------------------------------------
def hill(formula) -> str | None:
    """A neutral formula in Hill order, or None for anything that is not one (charges, salts '.', isotopes,
    brackets, deuterium, empty)."""
    if not isinstance(formula, str):
        return None
    f = formula.strip().replace(" ", "")
    if not f or not _OK_FORMULA.match(f) or "D" in re.findall(r"[A-Z][a-z]?", f):
        return None
    cnt: dict = {}
    for el, n in _EL.findall(f):
        cnt[el] = cnt.get(el, 0) + (int(n) if n else 1)
    from peaky.chem import chemistry as C
    if any(el not in C.M for el in cnt):
        return None
    return C.format_formula(cnt) or None


def norm(s) -> str:
    """Name normalisation: lower case, stereo / racemate words dropped, only [a-z0-9] kept."""
    s = str(s).lower().replace("′", "'").replace("α", "alpha").replace("β", "beta")
    s = re.sub(r"\b(cis|trans|dl|rs|\(\+/-\)|\(±\))\b", "", s)
    s = s.replace("-n-", "").replace("tri-n-", "tri")
    return re.sub(r"[^a-z0-9]", "", s)


def split_compounds(name: str, source_id: str = "") -> list[tuple[str, list]]:
    """One entry name -> [(primary name, aliases)]: 'X / Y' outside parentheses is two compounds; aliases are the
    parenthetical items."""
    name = str(name or "").strip()
    if not name or name == "nan":
        return []
    if source_id == "registry" and name in REGISTRY_SPLIT:
        parts = REGISTRY_SPLIT[name]
    else:
        depth, buf, parts, i = 0, "", [], 0
        while i < len(name):
            ch = name[i]
            depth = depth + 1 if ch == "(" else max(0, depth - 1) if ch == ")" else depth
            if depth == 0 and name[i:i + 3] == " / ":
                parts.append(buf)
                buf, i = "", i + 3
                continue
            buf += ch
            i += 1
        parts.append(buf)
    out = []
    for p in parts:
        al = [a.strip() for par in re.findall(r"\(([^()]*)\)", p) for a in re.split(r"[;/,]| or ", par) if a.strip()]
        prim = re.sub(r"\s*\([^()]*\)\s*$", "", p).strip() or p
        out.append((prim, al))
    return out


_ACR = re.compile(r"^(?=(?:.*[A-Z]){2})[A-Za-z0-9-]{2,8}$")


class Names:
    """The synonym canon (local overlay CSV of normalised pairs ``a,b``; none by default)."""

    def __init__(self, pairs=()):
        self.canon = {a: b for a, b in pairs}

    def c(self, x) -> str:
        n = norm(x)
        return self.canon.get(n, n)

    def tokens(self, prim, aliases=(), acronym="", keyed=False, synonyms=()) -> set:
        toks = {self.c(prim)}
        m = re.match(r"^(.*?),\s*([A-Za-z0-9-]{2,8})$", prim)
        if m and _ACR.match(m.group(2)):
            toks |= {self.c(m.group(1)), self.c(m.group(2))}
        if acronym:
            toks.add(self.c(acronym))
        if not keyed:
            toks |= {self.c(a) for a in aliases if _ACR.match(a.strip())}
        toks |= {self.c(s) for s in synonyms if len(norm(s)) >= 4}
        return {t for t in toks if len(t) >= 2}


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Overlay:
    """The local overlay: ``[inputs.<key>] path = ..., md5 = ...``, ``[filters.<name>] formula = [...]``,
    ``synonyms = <path>`` (optional), ``coverage.<source_id> = <path>`` (provisional partial coverage)."""

    def __init__(self, data: dict, path: str | None = None):
        self.data, self.path = data, path
        self.inputs = data.get("inputs") or {}
        self.filters = data.get("filters") or {}
        self.checked: dict = {}

    @classmethod
    def load(cls, path: str | None) -> "Overlay":
        if not path:
            return cls({}, None)
        with open(os.path.expanduser(path), "rb") as fh:
            return cls(tomllib.load(fh), os.path.abspath(os.path.expanduser(path)))

    def file(self, key: str) -> str | None:
        """The path of input ``key`` after its md5 check (BuildError on a mismatch); None when not named."""
        e = self.inputs.get(key)
        if not e:
            return None
        p = os.path.expanduser(e["path"])
        if key not in self.checked:
            if not os.path.isfile(p):
                raise BuildError(f"input {key}: {p} does not exist")
            got = md5_file(p)
            if e.get("md5") and got != e["md5"]:
                raise BuildError(f"input {key}: md5 {got} != overlay {e['md5']}")
            self.checked[key] = got
        return p


# ---------------------------------------------------------------------------
# importers: each yields raw entries (dict) and counts refusals by reason
# ---------------------------------------------------------------------------
def _entry(sid, eid, formula, *, scope="compound", name="", dtxsid="", ik14="", key_how="none", citation_status="",
           acronym="", synonyms=()):
    return dict(source_id=sid, entry_id=str(eid), formula=formula, scope=scope, name=str(name or "").strip(),
                dtxsid=dtxsid or "", ik14=(ik14 or "")[:14], key_how=key_how if (ik14 or dtxsid) else key_how,
                citation_status=citation_status, acronym=acronym or "", synonyms=tuple(synonyms))


def _ik_ok(ik: str) -> bool:
    """A standard InChIKey whose protonation flag is N (neutral); keys with another flag are refused."""
    ik = (ik or "").strip()
    return len(ik) == 27 and ik[14] == "-" and ik[25] == "-" and ik[26] == "N"


def imp_peaky_snapshot(sid, src, inp, ov, cnt):
    """A bundled catalog snapshot. Scope from the source (``formula_level`` / ``formula_only``) or compound.
    A formula-only source (no names) keeps every formula: such entries are exempt from the no-name-no-key drop."""
    from peaky.assignment import reflists as RL
    lid = inp["snapshot"]
    cat = RL.load_catalog(user_dir=None)
    L = cat.get(lid)
    if L is None:
        raise BuildError(f"{sid}: snapshot {lid} not in the bundled catalog")
    path = os.path.join(os.path.dirname(RL.__file__), "..", "data", "peaklists", f"{lid}.json")
    with open(os.path.normpath(path)) as fh:
        species = json.load(fh).get("species") or []
    scope = src.get("scope") or "compound"
    for i, s in enumerate(species):
        cnt["read"] += 1
        f = hill(s.get("formula"))
        if f is None:
            cnt["refused: not a neutral formula"] += 1
            continue
        if scope == "formula_only":
            yield _entry(sid, i, f, scope="formula_only", key_how="formula-only")
            continue
        if s.get("radical") and scope == "compound":
            cnt["refused: radical"] += 1
            continue
        nm = s.get("name") or ""
        if not nm and s.get("origin"):
            nm = re.split(r"\s*\(|,", str(s["origin"]))[0].strip()
        ik = s.get("inchikey") or ""
        if ik and not _ik_ok(ik):
            cnt["refused: charged InChIKey"] += 1
            continue
        yield _entry(sid, i, f, scope=scope, name=nm, ik14=(s.get("inchikey_block") or ik)[:14],
                     key_how="source-key" if ik else "none", acronym=s.get("acronym") or "")


def imp_registry(sid, src, inp, ov, cnt):
    """peaky's pass-0 registry, every polarity x context; scope compound / generic / expert / class_tag;
    radicals dropped."""
    from peaky.assignment import reflists as RL
    from peaky.assignment.passes.directors import PROFILE_CHANNEL_SPECIES, _known_species
    from peaky.chem import contexts as X
    cit = {}
    p = os.path.join(os.path.dirname(RL.__file__), "..", "data", "registry_citations.csv")
    with open(os.path.normpath(p)) as fh:
        for r in csv.DictReader(fh):
            f = hill(r.get("formula"))
            if f:
                cit[(f, norm(r.get("name")))] = r.get("status") or ""
    seen = set()
    for pol in ("negative", "positive"):
        for ctx in [None] + sorted(X.CONTEXTS):
            # a context's additions for a profile-only channel stay out: every profile reads the universe
            skip = PROFILE_CHANNEL_SPECIES.get(X.CONTEXTS[ctx].label if ctx else "", {})
            for fam, table in _known_species(pol, ctx).items():
                if fam in REGISTRY_SKIP_FAMILIES:
                    continue
                for formula, label in table.items():
                    if fam == "atmospheric" and skip.get(formula) == label:
                        continue
                    key = (fam, formula, label)
                    if key in seen:
                        continue
                    seen.add(key)
                    cnt["read"] += 1
                    f = hill(formula)
                    if f is None:
                        cnt["refused: not a neutral formula"] += 1
                        continue
                    if RL.is_radical(f):
                        cnt["refused: radical"] += 1
                        continue
                    if fam in REGISTRY_CLASS_FAMILIES:
                        scope = "class_tag"
                    elif label in REGISTRY_GENERIC_LABELS:
                        scope = "generic"
                    else:
                        scope = "compound"
                    st = cit.get((f, norm(label)), "")
                    if scope == "compound" and st == "expert":
                        scope = "expert"
                    yield _entry(sid, f"{fam}|{formula}|{label}", f, scope=scope, name=label, citation_status=st)


def _comptox_rows(ov):
    p = ov.file("comptox_membership")
    if p is None:
        return None
    rows = defaultdict(list)
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            rows[r["list"].strip()].append(r["dtxsid"].strip())
    return rows


def imp_comptox_list(sid, src, inp, ov, cnt, *, _cache={}):
    """A CompTox list's DTXSID membership joined to DSSTox (formula, key, name come from the DSSTox map)."""
    key = ov.path
    if key not in _cache:
        _cache.clear()
        _cache[key] = _comptox_rows(ov)
    rows = _cache[key]
    if rows is None:
        return
    acr = inp["comptox_list"]
    if acr not in rows:
        raise BuildError(f"{sid}: CompTox list {acr} is not in the membership file")
    for i, d in enumerate(rows[acr]):
        cnt["read"] += 1
        yield (sid, d)


def imp_dtxsid_list(sid, src, inp, ov, cnt):
    p = ov.file(inp["file"])
    if p is None:
        return
    with open(p) as fh:
        for ln in fh:
            d = ln.strip()
            if not d.startswith("DTXSID"):
                continue
            cnt["read"] += 1
            yield (sid, d)


def imp_cpdat(sid, src, inp, ov, cnt):
    """CPDat chemicals by DTXSID (formula / key from DSSTox; rows with neither are mixtures, dropped)."""
    p = ov.file(inp["file"])
    if p is None:
        return
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            cnt["read"] += 1
            d = (r.get("dtxsid") or "").strip()
            if not d:
                cnt["refused: no DTXSID"] += 1
                continue
            yield (sid, d)


def imp_mcm_tsv(sid, src, inp, ov, cnt):
    """MCM species: radicals, excited species and stabilised Criegee intermediates dropped; must carry a key."""
    p = ov.file(inp["file"])
    if p is None:
        return
    with open(p, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("*") or ln.startswith("Name\t"):
                continue
            q = ln.rstrip("\n").split("\t")
            if len(q) < 8:
                continue
            cnt["read"] += 1
            name, smi, _inchi, ik, f, _m, exc, rad = q[:8]
            if rad.strip() == "true" or exc.strip() == "true" or "[O]" in smi or "[C]" in smi or "[CH" in smi:
                cnt["refused: radical / excited"] += 1
                continue
            if "[O-][O+]=" in smi or "[O+][O-]" in smi:
                cnt["refused: Criegee intermediate"] += 1
                continue
            if not ik.strip():
                cnt["refused: no InChIKey"] += 1
                continue
            if not _ik_ok(ik):
                cnt["refused: charged InChIKey"] += 1
                continue
            ff = hill(f.strip())
            if ff is None:
                cnt["refused: not a neutral formula"] += 1
                continue
            syn = [s.strip() for s in (q[8] if len(q) > 8 else "").split(";") if s.strip()]
            yield _entry(sid, name, ff, name=name, ik14=ik.strip()[:14], key_how="source-key", synonyms=syn)


def imp_norman_csv(sid, src, inp, ov, cnt):
    p = ov.file(inp["norman_csv"])
    if p is None:
        return
    with open(p, encoding="latin-1", newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            cnt["read"] += 1
            f = hill((r.get("Molecular_Formula") or "").strip())
            ik = (r.get("InChIKey") or "").strip()
            if f is None:
                cnt["refused: not a neutral formula"] += 1
                continue
            if ik and not _ik_ok(ik):
                cnt["refused: charged InChIKey"] += 1
                continue
            nm = (r.get("Preferred_Name") or r.get("Name") or "").strip()
            yield _entry(sid, i, f, name=nm, ik14=ik[:14], dtxsid=(r.get("DTXSID") or "").strip(),
                         key_how="source-key" if ik else "none", acronym=(r.get("Abbreviation") or "").strip())


def imp_mascope_export(sid, src, inp, ov, cnt):
    """A Mascope shipped-list export (the inventory's entries table, rows of ``mascope:<list>``); an optional
    overlay filter keeps only named formulas. Generic labels count and never lift."""
    p = ov.file("mascope_entries")
    if p is None:
        return
    want = "mascope:" + inp["mascope_list"]
    flt = set((ov.filters.get(inp.get("entry_filter") or "") or {}).get("formula") or ())
    with open(p, newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            if r.get("source") != want:
                continue
            cnt["read"] += 1
            f = hill(r.get("formula"))
            if f is None:
                cnt["refused: not a neutral formula"] += 1
                continue
            if inp.get("entry_filter") and f not in flt:
                cnt["refused: outside the overlay entry filter"] += 1
                continue
            if str(r.get("radical")) == "True":
                cnt["refused: radical"] += 1
                continue
            role = r.get("role") or "compound"
            scope = {"compound": "compound", "compound_generic": "generic", "formula_level": "formula_level"}.get(role)
            if scope is None:
                cnt[f"refused: entry role {role}"] += 1
                continue
            yield _entry(sid, r.get("idx") or i, f, scope=scope, name=r.get("name") or "",
                         acronym=r.get("acronym") or "")


IMPORTERS = {"peaky_snapshot": imp_peaky_snapshot, "registry": imp_registry, "comptox_list": imp_comptox_list,
             "dtxsid_list": imp_dtxsid_list, "cpdat": imp_cpdat, "mcm_tsv": imp_mcm_tsv,
             "norman_csv": imp_norman_csv, "mascope_export": imp_mascope_export}


# ---------------------------------------------------------------------------
# DSSTox: DTXSID -> (formula, key, name); key block -> records; names of keyless formulas
# ---------------------------------------------------------------------------
def dsstox_scan(path: str, dtxsids: set, ik14s: set, name_formulas: set, member: str | None = None):
    """Stream the DSSTox dump once (the zip's full CSV, never extracted). Returns (by_dtxsid, by_ik14, by_name,
    syn_of): by_dtxsid {dtxsid: (formula, ik14, preferred_name)} for ``dtxsids``; by_ik14 {ik14: [(formula, dtxsid,
    name)]} for ``ik14s``; by_name {(formula, norm(name)): (dtxsid, ik14, name, how)} over preferred names and
    synonyms of records whose formula is in ``name_formulas``; syn_of {dtxsid: synonyms} for those records."""
    by_d, by_k, by_n, syn_of = {}, defaultdict(list), {}, {}
    zf = zipfile.ZipFile(path)
    name = member or next(n for n in zf.namelist() if n.endswith("DSSToxCCDdump.csv"))
    with zf.open(name) as raw:
        rd = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline=""))
        hdr = next(rd)
        ix = {h: i for i, h in enumerate(hdr)}
        iD, iN, iK, iF, iI = ix["DTXSID"], ix["PREFERRED_NAME"], ix["INCHIKEY"], ix["MOLECULAR_FORMULA"], \
            ix["IDENTIFIER"]
        for r in rd:
            if len(r) <= iI:
                continue
            d = r[iD]
            ik = r[iK].strip()
            k14 = ik[:14] if _ik_ok(ik) else ""
            want_d = d in dtxsids
            want_k = k14 and k14 in ik14s
            f_raw = r[iF]
            if not (want_d or want_k or name_formulas):
                continue
            f = hill(f_raw) if (want_d or want_k or f_raw) else None
            if want_d:
                by_d[d] = (f or "", k14, r[iN].strip(), "charged" if (ik and not k14) else "")
            if want_k and f:
                by_k[k14].append((f, d, r[iN].strip()))
            if f and f in name_formulas:
                syn = [s.strip() for s in r[iI].split("|") if s.strip()]
                syn_of[d] = syn
                by_n.setdefault((f, norm(r[iN])), (d, k14, r[iN].strip(), "dsstox-name-exact"))
                for s in syn:
                    by_n.setdefault((f, norm(s)), (d, k14, r[iN].strip(), "dsstox-synonym"))
    return by_d, dict(by_k), by_n, syn_of


# ---------------------------------------------------------------------------
# grouping
# ---------------------------------------------------------------------------
def group_formula(items: list, names: Names) -> list:
    """Items of ONE formula (formula-only items excluded) -> list of groups. Different key blocks never join; a
    keyless item joins another only by exact normalised name; a group never holds two key blocks."""
    par = list(range(len(items)))
    gkey = [it["ik14"] for it in items]

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a == b:
            return
        ka, kb = gkey[a], gkey[b]
        if ka and kb and ka != kb:
            return
        par[a] = b
        gkey[b] = kb or ka
    first = {}
    for i, it in enumerate(items):
        if it["ik14"]:
            if it["ik14"] in first:
                union(i, first[it["ik14"]])
            else:
                first[it["ik14"]] = i
    for i, a in enumerate(items):
        if a["ik14"]:
            continue
        for j, b in enumerate(items):
            if j != i and a["toks"] & b["toks"]:
                union(i, j)
    groups = defaultdict(list)
    for i, it in enumerate(items):
        groups[find(i)].append(it)
    return [groups[k] for k in sorted(groups)]


# ---------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------
def _gz_csv(path: str, columns, rows) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow([r.get(c, "") if isinstance(r, dict) else r[i] for i, c in enumerate(columns)])
    with open(path, "wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(buf.getvalue().encode("utf-8"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


#: the bundle files that carry list-derived data (names, identifiers, memberships): a kept .gitignore must ignore them
LIST_DERIVED_FILES = ("members.csv.gz", "compounds.csv.gz", "coverage.csv.gz")


def unignored(gitignore: str, files=LIST_DERIVED_FILES) -> list[str]:
    """The ``files`` (names in the .gitignore's own dir) that ``gitignore`` does not ignore: its patterns read in order
    as git does for a file in that dir (the last match wins, '!' re-includes; a dir-only or nested pattern matches no
    bundle file)."""
    pats = []
    with open(gitignore, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            neg = s.startswith("!")
            s = s[1:] if neg else s
            s = s[3:] if s.startswith("**/") else s[1:] if s.startswith("/") else s
            if s and "/" not in s:
                pats.append((neg, s))
    out = []
    for fn in files:
        ign = False
        for neg, p in pats:
            if fnmatch.fnmatchcase(fn, p):
                ign = not neg
        if not ign:
            out.append(fn)
    return out


def build(out_dir: str, *, version: str, overlay: str | dict | None = None, roles=None,
          provisional: bool = False, log=print, dsstox_member: str | None = None) -> dict:
    """Build the bundle into ``out_dir``. ``roles``: a schema.Roles (default: the committed sources.toml). Returns
    the lock record. Raises BuildError on a digest mismatch."""
    roles = roles or SCH.load()
    SCH.check_redistribution(roles)       # no list data leaves under a source without its licence (before any write)
    ov = overlay if isinstance(overlay, Overlay) else (Overlay(overlay) if isinstance(overlay, dict)
                                                     else Overlay.load(overlay))
    names = Names()
    sp = ov.file("synonyms")
    if sp:
        with open(sp, newline="") as fh:
            names = Names([(r[0], r[1]) for r in csv.reader(fh) if len(r) >= 2 and not r[0].startswith("#")])
    os.makedirs(out_dir, exist_ok=True)
    gi = os.path.join(out_dir, ".gitignore")
    if os.path.exists(gi):
        miss = unignored(gi)
        if miss:        # a kept .gitignore (a project's own) is never rewritten: say what it lets git see
            print(f"[universe] warning: {gi} does not ignore the bundle's list-derived files; add these lines to it: "
                  + ", ".join(miss), file=sys.stderr)
    else:
        # list-derived data (names, identifiers, memberships): git ignores all of it wherever it is built (an --out
        # DIR inside a checkout too), as a replay record does -- written only when absent (a project's own is kept);
        # lock.json does not list it (verify is unchanged)
        with open(os.path.join(out_dir, ".gitignore"), "w") as fh:
            fh.write("# a peaky name-universe bundle (list-derived data): never commit it\n*\n")
    raw, counts, present = [], {}, {}
    for sid in roles.member_sources():
        src = roles.sources[sid]
        imp = IMPORTERS.get(src["importer"])
        cnt = Counter()
        if imp is None:
            raise BuildError(f"source {sid}: unknown importer {src['importer']!r}")
        got_input = False
        try:
            for inp in src["inputs"]:
                if src["importer"] != "peaky_snapshot" and "snapshot" in inp:
                    continue
                if src["importer"] == "peaky_snapshot" and "snapshot" not in inp:
                    continue      # a CompTox copy of a bundled snapshot: the snapshot is the source of record
                if src["importer"] == "registry" or src["importer"] == "peaky_snapshot":
                    got_input = True
                elif src["importer"] == "comptox_list":
                    got_input = got_input or ov.inputs.get("comptox_membership") is not None
                elif src["importer"] == "mascope_export":
                    got_input = got_input or ov.inputs.get("mascope_entries") is not None
                else:
                    k = inp.get("file") or inp.get("norman_csv")
                    got_input = got_input or ov.inputs.get(k) is not None
                for e in imp(sid, src, inp, ov, cnt):
                    raw.append(e)
        except KeyError as e:
            raise BuildError(f"source {sid}: input field {e} missing") from e
        present[sid] = got_input
        counts[sid] = cnt
        log(f"[universe] {sid}: read {cnt['read']}" + ("" if got_input else " (no input: absent)"))
    # DSSTox: resolve every DTXSID entry, every key block (names), keyless names in their formula
    need_d = {e[1] if isinstance(e, tuple) else e["dtxsid"] for e in raw}
    need_d.discard("")
    need_k = {e["ik14"] for e in raw if not isinstance(e, tuple) and e["ik14"]}
    keyless_f = {e["formula"] for e in raw if not isinstance(e, tuple) and e["formula"] and not e["ik14"]
                 and not e["dtxsid"] and e["scope"] != "formula_only" and e["name"]}
    dpath = ov.file("dsstox")
    if dpath:
        by_d, by_k, by_n, _syn = dsstox_scan(dpath, need_d, need_k, keyless_f, dsstox_member)
        log(f"[universe] dsstox: {len(by_d)} DTXSIDs, {len(by_k)} key blocks, {len(by_n)} names resolved")
    else:
        by_d, by_k, by_n = {}, {}, {}
        log("[universe] dsstox: no input (DTXSID entries cannot be resolved; names come from sources only)")
    kept = []
    raw.reverse()
    while raw:
        e = raw.pop()
        if isinstance(e, tuple):
            sid, d = e
            cnt = counts[sid]
            rec = by_d.get(d)
            if rec is None:
                cnt["refused: DTXSID not in DSSTox"] += 1
                continue
            f, k14, pname, flag = rec
            if flag == "charged":
                cnt["refused: charged InChIKey"] += 1
                continue
            if not f:
                cnt["refused: no neutral formula (mixture / salt)"] += 1
                continue
            cnt["kept"] += 1
            kept.append((sid, d, f, "compound", pname, d, k14, "dsstox-dtxsid", "", "", (), pname))
            continue
        cnt = counts[e["source_id"]]
        if True:
            e["dsstox_name"] = ""
            if e["dtxsid"] and e["dtxsid"] in by_d and by_d[e["dtxsid"]][0] == e["formula"]:
                e["dsstox_name"] = by_d[e["dtxsid"]][2]
            elif e["ik14"]:
                recs = [x for x in by_k.get(e["ik14"], []) if x[0] == e["formula"]]
                if len({x[1] for x in recs}) == 1:
                    e["dtxsid"], e["dsstox_name"] = recs[0][1], recs[0][2]
                    if e["key_how"] == "none":
                        e["key_how"] = "dsstox-inchikey"
            elif e["name"] and e["scope"] != "formula_only":
                hit = None
                for prim, _al in split_compounds(e["name"], e["source_id"]) or [(e["name"], [])]:
                    hit = by_n.get((e["formula"], norm(prim)))
                    if hit:
                        break
                if hit:
                    e["dtxsid"], e["ik14"], e["dsstox_name"], e["key_how"] = hit
        if e["scope"] != "formula_only" and not e["name"] and not e["ik14"]:
            cnt["refused: no name and no key"] += 1
            continue
        cnt["kept"] += 1
        kept.append(tuple(e[k] for k in _KEPT))
    del by_d, by_k, by_n
    # group per formula
    byf = defaultdict(list)
    for t in kept:
        byf[t[2]].append(t)
    del kept
    members, compounds = [], []
    order = roles.order()
    for f in sorted(byf):
        items, fonly = [], []
        for e in (dict(zip(_KEPT, t)) for t in byf.pop(f)):
            if e["scope"] == "formula_only":
                fonly.append(e)
                continue
            parts = split_compounds(e["name"], e["source_id"]) if not e["ik14"] else [(e["name"], [])]
            for k, (prim, al) in enumerate(parts or [(e["name"], [])]):
                it = dict(e, display=prim, part=k if len(parts) > 1 else None,
                          toks=names.tokens(prim, al, e.get("acronym"), bool(e["ik14"]),
                                            e.get("synonyms", ()) + ((e["dsstox_name"],) if e["dsstox_name"] else ())))
                items.append(it)
        for g in group_formula(items, names):
            ks = sorted({m["ik14"] for m in g if m["ik14"]})
            cid = f"{f}|{ks[0]}" if ks else f"{f}|n:{sorted(names.c(m['display']) for m in g)[0]}"
            for m in g:
                sn, sf = show_of(m)
                members.append(dict(source_id=m["source_id"], entry_id=m["entry_id"] + (
                    f"#{m['part']}" if m["part"] is not None else ""), formula=f, scope=m["scope"], cid=cid,
                    name=m["display"], dtxsid=m["dtxsid"], ik14=m["ik14"], key_how=m["key_how"],
                    citation_status=m["citation_status"], show_name=sn, show_from=sf))
        for e in fonly:
            members.append(dict(source_id=e["source_id"], entry_id=e["entry_id"], formula=f, scope="formula_only",
                                cid=f"{f}|formula-only:{e['source_id']}", name="", dtxsid="", ik14="",
                                key_how="formula-only", citation_status="", show_name="", show_from=""))
    members.sort(key=lambda m: (m["formula"], m["cid"], order.get(m["source_id"], 1 << 20), m["entry_id"]))
    # dedupe exact repeats (one list naming a compound twice)
    dedup, last = [], None
    for m in members:
        k = (m["source_id"], m["cid"], m["entry_id"])
        if k != last:
            dedup.append(m)
        last = k
    members = dedup
    byc = defaultdict(list)
    for m in members:
        byc[m["cid"]].append(m)
    for cid in sorted(byc):
        g = byc[cid]
        best = sorted(g, key=lambda m: ({"dsstox": 0, "registry": 1}.get(m["show_from"], 2) if m["show_name"] else 9,
                                        order.get(m["source_id"], 1 << 20)))[0]
        compounds.append(dict(cid=cid, formula=g[0]["formula"], ik14=next((m["ik14"] for m in g if m["ik14"]), ""),
                              dtxsid=next((m["dtxsid"] for m in g if m["dtxsid"]), ""), show_name=best["show_name"],
                              show_from=best["show_from"], n_members=len(g),
                              sources=";".join(sorted({m["source_id"] for m in g}, key=lambda s: order.get(s, 0)))))
    _gz_csv(os.path.join(out_dir, "members.csv.gz"), MEMBER_COLUMNS, members)
    _gz_csv(os.path.join(out_dir, "compounds.csv.gz"), COMPOUND_COLUMNS, compounds)
    cov_rows = []
    coverage = {}
    for sid in roles.member_sources():
        cp = (ov.data.get("coverage") or {}).get(sid)
        if cp:
            with open(os.path.expanduser(cp), newline="") as fh:
                fs = sorted({hill(r[0]) for r in csv.reader(fh) if r and hill(r[0])})
            coverage[sid] = "partial"
            cov_rows += [dict(source_id=sid, formula=x) for x in fs]
        else:
            coverage[sid] = "full" if present.get(sid) else "absent"
    _gz_csv(os.path.join(out_dir, "coverage.csv.gz"), ("source_id", "formula"), cov_rows)
    n_mem = Counter(m["source_id"] for m in members)
    srcs = {}
    for sid in roles.member_sources():
        c = counts[sid]
        srcs[sid] = {"present": bool(present.get(sid)), "coverage": coverage[sid], "n_members": n_mem.get(sid, 0),
                     "n_formulas": len({m["formula"] for m in members if m["source_id"] == sid}),
                     "read": c.get("read", 0), "kept": c.get("kept", 0),
                     "refused": {k[len("refused: "):]: v for k, v in sorted(c.items()) if k.startswith("refused: ")}}
    sj = {"schema": 1, "order": roles.member_sources(), "sources": srcs, "roles_sha256": roles.sha256}
    with open(os.path.join(out_dir, "sources.json"), "w") as fh:
        json.dump(sj, fh, indent=1, sort_keys=True)
    with open(os.path.join(out_dir, "roles.toml"), "w") as fh:
        fh.write(roles.toml)
    files = ["members.csv.gz", "compounds.csv.gz", "coverage.csv.gz", "sources.json", "roles.toml"]
    lock = {"schema": 1, "version": version, "provisional": bool(provisional),
            "files": {fn: sha256_file(os.path.join(out_dir, fn)) for fn in files},
            "roles_sha256": roles.sha256, "builder": __version__, "peaky_version": _peaky_version(),
            "inputs": {k: ov.checked.get(k) for k in sorted(ov.checked)},
            "size": {"members": len(members), "compounds": len(compounds),
                     "formulas": len({m["formula"] for m in members})}}
    with open(os.path.join(out_dir, "lock.json"), "w") as fh:
        json.dump(lock, fh, indent=1, sort_keys=True)
    log(f"[universe] {version}: {len(members)} members, {len(compounds)} compounds, "
        f"{lock['size']['formulas']} formulas -> {out_dir}")
    return lock


def show_of(m: dict) -> tuple[str, str]:
    """(showable DSSTox / registry name, where it comes from) of one member at build time; a source's own text is
    decided at load (it depends on the roles in force)."""
    if m.get("dsstox_name"):
        return m["dsstox_name"], "dsstox"
    if m["source_id"] == "registry" and m.get("display"):
        return m["display"], "registry"
    return "", ""


def _peaky_version() -> str:
    try:
        return __import__("peaky").__version__
    except Exception:  # noqa: BLE001
        return ""


def verify(bundle_dir: str) -> list[str]:
    """Files whose sha256 differs from lock.json (empty = intact)."""
    with open(os.path.join(bundle_dir, "lock.json")) as fh:
        lock = json.load(fh)
    return [fn for fn, h in lock["files"].items() if sha256_file(os.path.join(bundle_dir, fn)) != h]


def data_home() -> str:
    """$PEAKY_UNIVERSE_DIR, else $XDG_DATA_HOME/peaky/universe (~/.local/share/peaky/universe)."""
    d = os.environ.get("PEAKY_UNIVERSE_DIR")
    if d:
        return os.path.expanduser(d)
    xdg = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(xdg, "peaky", "universe")


def check_bundle_roles(bundle_dir: str) -> None:
    """Refuse (schema.RolesError) a bundle whose recorded roles.toml breaks the licence rule
    (schema.check_redistribution): install, verify and a bundle given by path (levels.universe.resolve) call it."""
    rp = os.path.join(bundle_dir, "roles.toml")
    if os.path.isfile(rp):
        with open(rp) as fh:
            SCH.check_redistribution(SCH.from_toml_text(fh.read()))


def install(bundle_dir: str, *, dest: str | None = None) -> str:
    import shutil
    bad = verify(bundle_dir)
    if bad:
        raise BuildError(f"bundle damaged: {bad}")
    check_bundle_roles(bundle_dir)
    with open(os.path.join(bundle_dir, "lock.json")) as fh:
        version = json.load(fh)["version"]
    out = os.path.join(dest or data_home(), version)
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(bundle_dir, out)
    return out
