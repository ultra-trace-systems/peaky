"""The level map: for every code of the scale, how a row can reach it -- by which automatic rule(s), and by a review
citing which kinds of evidence.

Two parts:

- the evidence kinds, as DATA: ``peaky/data/levels/evidence_kinds.toml`` merged with an optional override file (a
  study's own kinds and sets; ``--evidence-kinds FILE`` or ``$PEAKY_EVIDENCE_KINDS``), validated with one error that
  names every problem, and recorded by its canonical TOML text and sha256 (as the universe roles are,
  ``peaky.lists.universe.schema``);
- ``AUTOMATIC``: the automatic rules that assign each code the pipeline emits (``scale.LEVELS``) and the two buckets,
  each with the section of docs/EVIDENCE_LEVELS.md that defines it and the level options that change it.

``level_map`` joins them with the scale's own texts (meaning, claim, role, off reason); ``render_markdown`` and
``render_json`` print it (``peaky levels map``). Nothing here changes a level: the rules live in their own modules,
and the review route (``peaky.reporting.reviews``) reads the evidence sets from here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tomllib
import unicodedata

from peaky.assignment.levels import scale as SC

__version__ = "1.1.0"  # 1.1.0: every wrong type, an unreadable / undecodable / missing file or a directory refused with
# one EvidenceKindsError; reducing a shipped kind's needs and a duplicate set refused; label / shows without control
# characters; canonical text independent of set and needs order; AUTOMATIC per code (rules with their sections and
# heading text, options, note) and the shared pinning options (PINNING_OPTIONS)

#: the environment variable naming an override file of evidence kinds (a CLI flag takes precedence; blank = none)
ENV_OVERRIDE = "PEAKY_EVIDENCE_KINDS"
#: the kind that never satisfies an evidence set (no set may name it)
OTHER_KIND = "other"
#: the field every kind's `needs` carries: where the evidence is
REF_FIELD = "ref"
#: the free field any citation may carry
NOTE_FIELD = "note"
KIND_KEYS = ("label", "shows", "needs")
_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: the codes no automatic rule assigns: reachable by a review citing one of their evidence sets
REVIEW_ONLY = tuple(c for c in SC.LEVEL_ORDER if c not in SC.LEVELS)

#: the cluster partner option and its three settings (levels.clusterpartner)
_CPT = ("cluster_partner", "cluster_partner_r", "cluster_partner_min_r", "cluster_partner_min_points")
#: the level options that decide whether a split is pinned (the per-row element openings and the HC0 table, §7.0 and
#: §6): they feed every code from 2c to 4c and 5a, so the map names them once, not per code
PINNING_OPTIONS = ("row_open", "own_line_open", "br_own_line_open", "hc0_g6", "hc0_routes", "hc0_rownull", "hc0_vk",
                   "hc0_step1")
PINNING_SECTIONS = (("6", "the split"), ("7.0", "The name universe"))

#: the automatic rules that assign each emitted code and bucket: ``rules`` -- (short name, ((section of
#: docs/EVIDENCE_LEVELS.md, a distinctive piece of that heading's text), ...)); ``options`` -- the level options
#: (naming.LEVEL_OPTION_VALUES) that act on that code's own rule, beside the shared PINNING_OPTIONS; ``note``.
_S7 = ("7", "level 3 (3c by name; 3b from MS2)")
_S70 = ("7.0", "The name universe")
_S71 = ("7.1", "Citable, versioned lists")
_S72 = ("7.2", "the formula permits one structure")
_S74 = ("7.4", "MS2 on the scale")
_S8 = ("8", "4a / 4b / 4c")
_S4 = ("4", "sort out")
_S5 = ("5", "the ion formula")
_S65 = ("6.5", "The amine gate and the NH4 admissibility rule")
_S102 = ("10.2", "the pooled levels, stamped on the merged ledger")
_S27 = ("2.7", "The 5b reason fields")
AUTOMATIC = {
    "2c": {"rules": (("a pinned split with a positive fact (4a) whose neutral formula permits one structure, by "
                      "enumeration", (_S72,)),
                     ("an MS2-made 4a whose formula permits one structure", (_S74,))),
           "options": ("label_alone_4b", *_CPT),
           "note": "cluster_partner: a settled urea cluster can enter here"},
    "3b": {"rules": (("an MS2 class loss above its own mass decoys, on a 4a, where MS2 facts are passed",
                      (_S74,)),
                     ("the naming step: a legacy 3c that no longer names, with an MS2 class loss", (_S7, _S74))),
           "options": ("rule", "series_name_hold", "label_alone_4b"), "note": ""},
    "3c": {"rules": (("the name rule: one compound for the neutral formula in the name universe, named by a lifting "
                      "source, on a pinned split", (_S7, _S70)),
                     ("under rule = legacy: a citable named list entry on a 4a", (_S71,))),
           "options": ("rule", "tof_3c_base", "series_name_hold", "label_alone_4b", *_CPT),
           "note": "cluster_partner: a settled urea cluster can enter here"},
    "4a": {"rules": (("a pinned split with a positive fact: the 15N label, an own in-band isotope line, a route, the "
                      "same-air partner, the batch 13C reading (rule C), the MS2 reagent release", (_S8,)),),
           "options": ("label_alone_4b", "rule", "series_name_hold", *_CPT),
           "note": "cluster_partner: a settled urea cluster can enter here"},
    "4b": {"rules": (("the neutral formula by exclusion: a pinned split, no positive fact", (_S8,)),
                     ("MS2 precedence onto a pinned split with no positive fact and no name", (_S74,))),
           "options": ("label_alone_4b", "tof_3c_base", "series_name_hold", "rule", *_CPT),
           "note": "cluster_partner: a settled urea cluster can enter here"},
    "4c": {"rules": (("the ion formula only, or the split open (an ion-only channel, an acid cluster)", (_S8,)),
                     ("the amine gate and the NH4 admissibility rule", (_S65,)),
                     ("a record-made row; the batch-level re-read of an established pair", (_S102,)),
                     ("MS2 precedence over a 5a onto an open split, and over a 5b", (_S74,))),
           "options": _CPT,
           "note": "cluster_partner: a settled urea cluster leaves 4c"},
    "5a": {"rules": (("a competitor ion left in the calibrated window", (_S5,)),
                     ("a 5a ceiling: lowconf, unconfirmed fluorine, the incomplete fluorine ladder; on a TOF the "
                      "extrapolated stretch, unresolved silicon, the off-window reading", (_S4, _S27)),
                     ("the batch-level re-read of a pair that left a competitor", (_S102,))),
           "options": ("hc0_step1",), "note": ""},
    "5b": {"rules": (("rejected by a check, or nothing could be enumerated or tested", (_S4,)),),
           "options": (), "note": ""},
    "reagent": {"rules": (("the reagent bucket: a reagent ion or reagent cluster", (_S4,)),), "options": (),
                "note": ""},
    "NA": {"rules": (("not assessed on this instrument class", (("1.2", "not assessed"),)),), "options": (),
           "note": ""},
}


class EvidenceKindsError(ValueError):
    """An evidence-kinds table that cannot be used; the message names every problem."""


def default_path() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "levels",
                        "evidence_kinds.toml")


def _read(path: str, what: str) -> dict:
    """A TOML file as a dict; any reason it cannot be read (missing, a directory, not UTF-8, not TOML) is one
    EvidenceKindsError."""
    try:
        with open(os.path.expanduser(path), "rb") as fh:
            return tomllib.load(fh)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValueError) as e:
        raise EvidenceKindsError(f"evidence kinds refused: {what} {path!r} cannot be read: "
                                 f"{type(e).__name__}: {e}") from e


def _tname(v) -> str:
    return type(v).__name__


def _bad_text(v) -> bool:
    """Not a one-line text: not a string, blank, or holding a control character."""
    return not isinstance(v, str) or not v.strip() or any(unicodedata.category(c) == "Cc" for c in v)


def _set_key(s) -> tuple:
    return tuple(sorted(s))


def merge(base: dict, over) -> tuple[dict, list[str]]:
    """``over`` merged over ``base``: a new kind is added whole; a shipped kind keeps its label and `shows` (a
    different one is a problem) and its `needs` may only grow (a given list must hold every shipped field); a level's
    `any_of` replaces its sets, `add_any_of` appends sets (one that is already a set of the level is a problem).
    Every wrong type is a problem, never an exception. Returns (merged, problems)."""
    out = copy.deepcopy(base) if isinstance(base, dict) else {}
    problems: list[str] = []
    for part in ("kinds", "levels"):
        if not isinstance(out.setdefault(part, {}), dict):
            problems.append(f"{part} must be a table, got {_tname(out[part])}")
            out[part] = {}
    if over is None:
        return out, problems
    if not isinstance(over, dict):
        return out, [f"override: expected a table, got {_tname(over)}"]
    for top in sorted(set(over) - {"kinds", "levels"}, key=str):
        problems.append(f"override: unknown table [{top}] (only [kinds.<id>] and [levels.\"<code>\"])")
    okinds = over.get("kinds", {})
    if not isinstance(okinds, dict):
        problems.append(f"override: kinds must be a table of [kinds.<id>] tables, got {_tname(okinds)}")
        okinds = {}
    shipped_kinds = base.get("kinds") if isinstance(base, dict) and isinstance(base.get("kinds"), dict) else {}
    for kid, tab in okinds.items():
        if not isinstance(tab, dict):
            problems.append(f"override: kind {kid!r} must be a table, got {_tname(tab)}")
            continue
        if kid not in shipped_kinds or not isinstance(out["kinds"].get(kid), dict):
            out["kinds"][kid] = copy.deepcopy(tab)
            continue
        shipped = out["kinds"][kid]
        for k in ("label", "shows"):
            if k in tab and tab[k] != shipped.get(k):
                problems.append(f"override: kind {kid!r} is shipped; its {k} cannot change "
                                f"(the meaning of a shipped kind id is fixed)")
        extra = set(tab) - set(KIND_KEYS)
        if extra:
            problems.append(f"override: kind {kid!r}: unknown key(s) {sorted(extra)}")
        if "needs" in tab:
            nd = tab["needs"]
            if not isinstance(nd, list) or not all(isinstance(f, str) for f in nd):
                problems.append(f"override: kind {kid!r}: needs must be a list of field names, got {nd!r}")
            else:
                dropped = [f for f in shipped.get("needs", []) if f not in nd]
                if dropped:
                    problems.append(f"override: kind {kid!r} is shipped; its needs cannot drop {dropped} (a "
                                    f"study may only add fields)")
                else:
                    shipped["needs"] = list(dict.fromkeys(nd))
    olevels = over.get("levels", {})
    if not isinstance(olevels, dict):
        problems.append(f"override: levels must be a table of [levels.\"<code>\"] tables, got {_tname(olevels)}")
        olevels = {}
    for code, tab in olevels.items():
        if not isinstance(tab, dict):
            problems.append(f"override: level {code!r} must be a table, got {_tname(tab)}")
            continue
        extra = set(tab) - {"any_of", "add_any_of"}
        if extra:
            problems.append(f"override: level {code!r}: unknown key(s) {sorted(extra)}")
        cur = out["levels"].get(code)
        if not isinstance(cur, dict):
            cur = out["levels"][code] = {}
        if "any_of" in tab:
            cur["any_of"] = copy.deepcopy(tab["any_of"])
        if "add_any_of" in tab:
            add = tab["add_any_of"]
            if not isinstance(add, list) or not all(isinstance(s, list) and all(isinstance(k, str) for k in s)
                                                    for s in add):
                problems.append(f"override: level {code!r}: add_any_of must be a list of sets (lists of kind ids), "
                                f"got {add!r}")
                continue
            have = cur.get("any_of") if isinstance(cur.get("any_of"), list) else []
            keys = {_set_key(s) for s in have if isinstance(s, list) and all(isinstance(k, str) for k in s)}
            for s in add:
                if _set_key(s) in keys:
                    problems.append(f"override: level {code!r}: add_any_of set {' + '.join(sorted(s))} is already "
                                    f"a set of the level")
                keys.add(_set_key(s))
            cur["any_of"] = list(have) + copy.deepcopy(add)
    return out, problems


def problems_of(data) -> list[str]:
    """Every problem of a merged table (empty when it can be used); never raises on a wrong type."""
    if not isinstance(data, dict):
        return [f"the table must be a TOML table, got {_tname(data)}"]
    out: list[str] = []
    for top in sorted(set(data) - {"kinds", "levels"}, key=str):
        out.append(f"unknown table [{top}] (only [kinds.<id>] and [levels.\"<code>\"])")
    kinds = data.get("kinds", {})
    if not isinstance(kinds, dict):
        out.append(f"kinds must be a table, got {_tname(kinds)}")
        kinds = {}
    for kid in sorted(kinds, key=str):
        tab = kinds[kid]
        if not _FIELD_RE.match(str(kid)):
            out.append(f"kind id {kid!r} is not a plain name (letters, digits, '_')")
        if not isinstance(tab, dict):
            out.append(f"kind {kid!r} must be a table, got {_tname(tab)}")
            continue
        for k in ("label", "shows"):
            if k not in tab or (isinstance(tab[k], str) and not tab[k].strip()):
                out.append(f"kind {kid!r} has no {k}")
            elif _bad_text(tab[k]):
                out.append(f"kind {kid!r}: {k} must be one line of text without control characters")
        extra = set(tab) - set(KIND_KEYS)
        if extra:
            out.append(f"kind {kid!r}: unknown key(s) {sorted(extra)}")
        needs = tab.get("needs")
        if not isinstance(needs, list) or not needs:
            out.append(f"kind {kid!r} has no needs (a list of field names, at least {REF_FIELD!r})")
            continue
        if REF_FIELD not in needs:
            out.append(f"kind {kid!r}: needs lacks {REF_FIELD!r} (where the evidence is)")
        for f in needs:
            if not isinstance(f, str) or not _FIELD_RE.match(f) or f in ("kind", NOTE_FIELD):
                out.append(f"kind {kid!r}: needs field {f!r} is not a plain field name other than 'kind' / 'note'")
        if len({repr(f) for f in needs}) != len(needs):
            out.append(f"kind {kid!r}: needs names a field twice")
    if OTHER_KIND not in kinds:
        out.append(f"kind {OTHER_KIND!r} is missing")
    levels = data.get("levels", {})
    if not isinstance(levels, dict):
        out.append(f"levels must be a table, got {_tname(levels)}")
        levels = {}
    for code in sorted(levels, key=str):
        tab = levels[code]
        if code not in SC.LEVEL_ORDER:
            out.append(f"level {code!r} is not a code of the scale ({', '.join(SC.LEVEL_ORDER)})")
            continue
        if code in SC.LEVELS:
            out.append(f"level {code!r} is assigned by an automatic rule (scale.LEVELS) and takes no evidence set")
            continue
        sets = tab.get("any_of") if isinstance(tab, dict) else None
        if not isinstance(sets, list) or not sets:
            out.append(f"level {code!r} has no evidence set (any_of: a non-empty list of sets)")
            continue
        seen: dict = {}
        for i, s in enumerate(sets, 1):
            if not isinstance(s, list) or not s or not all(isinstance(k, str) for k in s):
                out.append(f"level {code!r} set {i} is not a non-empty list of kind ids")
                continue
            for k in s:
                if k == OTHER_KIND:
                    out.append(f"level {code!r} set {i} names {OTHER_KIND!r}, which never satisfies a set")
                elif k not in kinds:
                    out.append(f"level {code!r} set {i} names an unknown kind {k!r}")
            if len(set(s)) != len(s):
                out.append(f"level {code!r} set {i} names a kind twice")
            if _set_key(s) in seen:
                out.append(f"level {code!r} sets {seen[_set_key(s)]} and {i} are the same set")
            seen.setdefault(_set_key(s), i)
    for code in REVIEW_ONLY:
        if code not in levels:
            out.append(f"level {code!r} (no automatic rule assigns it) has no evidence set")
    return out


def _val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_val(x) for x in v) + "]"
    raise EvidenceKindsError(f"cannot write {v!r}")


def canonical_toml(data: dict) -> str:
    """A deterministic TOML text of a merged table: kinds and their keys sorted, each kind's needs sorted, a level's
    sets sorted and each set's kinds sorted -- the order a file writes them in never moves the sha256, any content
    change does."""
    lines: list[str] = []
    for kid in sorted(data["kinds"]):
        tab = dict(data["kinds"][kid])
        tab["needs"] = sorted(tab["needs"])
        lines += [f"[kinds.{kid}]"] + [f"{k} = {_val(tab[k])}" for k in sorted(tab)] + [""]
    for code in [c for c in SC.LEVEL_ORDER if c in data["levels"]]:
        sets = sorted(sorted(s) for s in data["levels"][code]["any_of"])
        lines += [f'[levels."{code}"]', f"any_of = {_val(sets)}", ""]
    return "\n".join(lines).rstrip("\n") + "\n"


class EvidenceKinds:
    """The merged evidence kinds: ``kinds`` ({id: {label, shows, needs}}), ``levels`` ({code: [set, ...]}, each set
    a sorted tuple of kind ids, the sets sorted), ``toml`` (canonical text), ``sha256``, ``how`` (default | env |
    flag | recorded) and ``override_path`` (as given)."""

    def __init__(self, data: dict, *, how: str = "default", override_path: str | None = None):
        bad = problems_of(data)
        if bad:
            raise EvidenceKindsError("evidence kinds refused: " + "; ".join(bad))
        self.data = data
        self.kinds = data["kinds"]
        self.levels = {c: sorted(_set_key(s) for s in data["levels"][c]["any_of"])
                       for c in SC.LEVEL_ORDER if c in data["levels"]}
        self.toml = canonical_toml(data)
        self.sha256 = hashlib.sha256(self.toml.encode()).hexdigest()
        self.how = how
        self.override_path = override_path

    def sets(self, code: str) -> list[tuple]:
        """The evidence sets of ``code`` (empty for a code without sets: the codes the rules assign)."""
        return list(self.levels.get(str(code), []))

    def needs_evidence(self, code: str) -> bool:
        """Whether a review giving ``code`` must cite evidence covering one of its sets."""
        return str(code) not in SC.LEVELS

    def covers(self, code: str, cited) -> bool:
        """Whether the cited kind ids cover at least one set of ``code`` (`other` never counts)."""
        got = {k for k in cited if k != OTHER_KIND}
        return any(set(s) <= got for s in self.sets(code))

    def citation_problems(self, evidence) -> list[str]:
        """Every problem of a list of citations: each a mapping with a known `kind`, that kind's `needs` fields
        non-empty, an optional `note`, nothing else."""
        if not isinstance(evidence, list):
            return ["evidence must be a list of citations"]
        out = []
        for i, c in enumerate(evidence, 1):
            if not isinstance(c, dict):
                out.append(f"citation {i} is not a mapping (kind, its needs fields, optional note)")
                continue
            kid = c.get("kind")
            if not isinstance(kid, str) or kid not in self.kinds:
                out.append(f"citation {i}: unknown kind {kid!r} (known: {', '.join(sorted(self.kinds))})")
                continue
            needs = self.kinds[kid]["needs"]
            for f in needs:
                v = c.get(f)
                if not isinstance(v, str) or not v.strip():
                    out.append(f"citation {i} ({kid}) lacks {f!r}")
            extra = set(c) - {"kind", NOTE_FIELD, *needs}
            if extra:
                out.append(f"citation {i} ({kid}): unknown field(s) {sorted(extra)} (it takes "
                           f"{', '.join(needs)} and an optional note)")
            if NOTE_FIELD in c and not isinstance(c[NOTE_FIELD], str):
                out.append(f"citation {i} ({kid}): note is not text")
        return out

    def review_problems(self, code: str, evidence) -> list[str]:
        """Every reason a review giving ``code`` with ``evidence`` (None = none given) is refused; empty = accepted.
        For a code the rules assign only the structured citations (mappings with a `kind`) are checked; any other
        evidence is free-form and passes."""
        code = str(code)
        if not self.needs_evidence(code):
            cited = structured(evidence)
            return self.citation_problems(cited) if cited else []
        given = evidence is not None and evidence != []
        want = " | ".join(" + ".join(s) for s in self.sets(code)) or "(no evidence set)"
        if not given:
            return [f"reviewed_level {code} is assigned by no automatic rule: the review must cite evidence "
                    f"covering one of its sets ({want}); cited: nothing"]
        out = self.citation_problems(evidence)
        if not isinstance(evidence, list):
            return out
        cited = sorted({c.get("kind") for c in evidence if isinstance(c, dict) and isinstance(c.get("kind"), str)})
        ok = [c["kind"] for c in evidence if isinstance(c, dict) and c.get("kind") in self.kinds]
        if not self.covers(code, ok):
            out.append(f"reviewed_level {code} needs evidence covering one of its sets ({want}); cited: "
                       f"{', '.join(cited) or 'nothing'}")
        return out

    def requirements(self) -> dict:
        """What the review route asks, for a reviewer (a packet): the table's sha256 and override, the evidence sets
        of each code no rule assigns, and the kinds with label / shows / needs."""
        return {"evidence_kinds_sha256": self.sha256, "evidence_kinds_override": self.override_path,
                "review_only_codes": {c: [list(s) for s in self.sets(c)] for c in REVIEW_ONLY},
                "kinds": {k: {"label": t["label"], "shows": t["shows"], "needs": list(t["needs"])}
                          for k, t in sorted(self.kinds.items())}}

    def as_record(self) -> dict:
        return {"evidence_kinds_toml": self.toml, "evidence_kinds_sha256": self.sha256,
                "evidence_kinds_how": self.how, "override": self.override_path}


def structured(evidence) -> list:
    """The structured citations of an evidence value: the mapping items with a `kind` of a list (a non-list value,
    and every other item, is free-form evidence)."""
    if not isinstance(evidence, list):
        return []
    return [c for c in evidence if isinstance(c, dict) and "kind" in c]


def load(path: str | None = None, override: str | dict | None = None, *, how: str | None = None) -> EvidenceKinds:
    """The shipped table (or ``path``) merged with ``override`` (a TOML path or an already-parsed dict); with no
    override given, ``$PEAKY_EVIDENCE_KINDS`` names one (blank = none). A CLI flag passes its file as ``override``,
    so it takes precedence over the environment. Any problem is one EvidenceKindsError naming every problem."""
    base = _read(path or default_path(), "evidence kinds table")
    opath, over, kind = None, None, "default"
    env = (os.environ.get(ENV_OVERRIDE) or "").strip()
    if override is None and env:
        override, kind = env, "env"
    elif override is not None:
        kind = "flag"
    if isinstance(override, str):
        opath = override
        over = _read(override, "evidence kinds override")
    elif override is not None:
        over = override
    merged, bad = merge(base, over)
    bad += problems_of(merged)
    if bad:
        raise EvidenceKindsError("evidence kinds refused: " + "; ".join(bad))
    return EvidenceKinds(merged, how=how or kind, override_path=opath)


def from_toml_text(text: str, *, how: str = "recorded") -> EvidenceKinds:
    """A table recorded by its canonical text, read back as recorded."""
    try:
        data = tomllib.loads(text)
    except (tomllib.TOMLDecodeError, TypeError) as e:
        raise EvidenceKindsError(f"evidence kinds refused: the recorded text is no TOML: {e}") from e
    return EvidenceKinds(data, how=how)


# ---------------------------------------------------------------------------
# the level map
# ---------------------------------------------------------------------------
STATUS_RULE = "rule"
STATUS_REVIEW = "review"
STATUS_BOTH = "rule+review"


def level_map(kinds: EvidenceKinds | None = None) -> list[dict]:
    """One entry per code of scale.LEVEL_ORDER, in order, then the two buckets: code, meaning, claim (scale's claim
    rule on the code), role, status (rule | review | rule+review), automatic (the rules that assign it, each with
    its sections: [{rule, sections: [{section, heading}]}]), options (the level options acting on the code's own
    rule; PINNING_OPTIONS act on every code from 2c to 4c and 5a and are listed once, `pinning_options`), note,
    review_sets (the evidence sets a review must cover; empty where none is needed or no review can give the code),
    off_why (scale.OFF_CODES)."""
    kinds = kinds if kinds is not None else load()
    out = []
    for code in list(SC.LEVEL_ORDER) + list(SC.BUCKETS):
        if code in SC.BUCKETS:
            status = STATUS_RULE
        elif code in SC.LEVELS:
            status = STATUS_BOTH
        else:
            status = STATUS_REVIEW
        a = AUTOMATIC.get(code, {"rules": (), "options": (), "note": ""})
        out.append({"code": code, "meaning": SC.LEVEL_MEANING[code], "claim": SC.claim_class(code),
                    "role": SC.LEVEL_ROLE.get(code, ""), "status": status,
                    "automatic": [{"rule": r, "sections": [{"section": n, "heading": h} for n, h in secs]}
                                  for r, secs in a["rules"]],
                    "options": list(a["options"]), "note": a["note"],
                    "review_sets": [list(s) for s in kinds.sets(code)],
                    "off_why": SC.OFF_CODES.get(code, "")})
    return out


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|")


def render_markdown(entries: list[dict]) -> str:
    """The level map as a Markdown table (one row per entry, in order), then the shared pinning options."""
    lines = ["| code | claim | status | automatic rule (section) | level options of the rule | "
             "review: evidence (any one set) | off for the rules |",
             "|---|---|---|---|---|---|---|"]
    for e in entries:
        auto = "; ".join(f"{a['rule']} (" + ", ".join(f"§{s['section']}" for s in a["sections"]) + ")"
                         for a in e["automatic"]) or "none"
        opts = ", ".join(e["options"]) + (f" ({e['note']})" if e["note"] else "")
        if e["status"] == STATUS_RULE:
            rev = "no review gives a bucket"
        elif e["review_sets"]:
            rev = " or ".join(" + ".join(s) for s in e["review_sets"])
        else:
            rev = "any review (no evidence set needed)"
        lines.append(f"| `{e['code']}` | {e['claim']} | {e['status']} | {_cell(auto)} | {_cell(opts)} | {_cell(rev)} "
                     f"| {_cell(e['off_why'])} |")
    lines += ["", "Shared by every code from 2c to 4c and 5a (they decide whether a split is pinned; "
              + ", ".join(f"§{n}" for n, _h in PINNING_SECTIONS) + "): " + ", ".join(PINNING_OPTIONS) + "."]
    return "\n".join(lines) + "\n"


def render_json(entries: list[dict], kinds: EvidenceKinds | None = None) -> str:
    """The level map as JSON (with the shared pinning options); with ``kinds``, also the kinds table (its sha256
    and the kinds)."""
    body: dict = {"levels": entries, "pinning_options": list(PINNING_OPTIONS)}
    if kinds is not None:
        body["evidence_kinds"] = {"sha256": kinds.sha256, "override": kinds.override_path, "kinds": kinds.kinds}
    return json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
