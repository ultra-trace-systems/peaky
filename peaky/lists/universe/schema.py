"""Universe source roles as data: the committed ``data/universe/sources.toml`` merged with an optional
``--universe-roles FILE`` override.

Pure functions apart from reading the TOML files. The merged roles are recorded per run as their canonical TOML
text and its sha256, so a relevel can reapply exactly the roles a run was levelled with.
"""
from __future__ import annotations

import copy
import hashlib
import os
import tomllib

__version__ = "1.0.1"   # 1.0.1: check_redistribution (the licence guard of a build / install)

ROLES = ("lift", "count", "record", "none", "names")
STATUSES = ("active", "reserved")
ASSIGN = ("may", "never")
SCOPES = ("compound", "generic", "expert", "formula_level", "formula_only", "class_tag")
REDISTRIBUTE = ("names", "counts", "omit")
GAP_POLICIES = ("not_evaluated", "tag")
#: keys every source table carries (T-U6 checks them)
SOURCE_KEYS = ("label", "status", "role", "r2_extra", "assign", "licence", "licence_evidence", "redistribute",
               "citation", "importer", "inputs")
RULE_DEFAULTS = {"counted_scopes": ["compound", "generic", "expert", "formula_level"], "lift_scopes": ["compound"],
                 "expert_lifts": False, "r2_one_extra": True, "gap_policy": "not_evaluated",
                 "show_source_names": False}


class RolesError(ValueError):
    """A roles file that cannot be used (unknown key value, a source without its required keys)."""


def default_path() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "universe",
                        "sources.toml")


def _load(path: str) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def merge(base: dict, over: dict | None) -> dict:
    """``over``'s ``[source.<id>]`` / ``[rule]`` keys over ``base`` (a new source id is added whole)."""
    out = copy.deepcopy(base)
    if not over:
        return out
    for sid, tab in (over.get("source") or {}).items():
        out.setdefault("source", {}).setdefault(sid, {}).update(copy.deepcopy(tab))
    out.setdefault("rule", {}).update(copy.deepcopy(over.get("rule") or {}))
    return out


def validate(roles: dict) -> dict:
    """Fill rule defaults and check every source's enumerated keys; raise RolesError on a bad value. A source added
    by an override needs at least ``role``; its other keys default (status active, assign may, no licence)."""
    rule = dict(RULE_DEFAULTS)
    rule.update(roles.get("rule") or {})
    if rule["gap_policy"] not in GAP_POLICIES:
        raise RolesError(f"rule.gap_policy {rule['gap_policy']!r} is not one of {GAP_POLICIES}")
    roles["rule"] = rule
    for sid, s in (roles.get("source") or {}).items():
        s.setdefault("status", "active")
        s.setdefault("r2_extra", False)
        s.setdefault("assign", "may")
        s.setdefault("licence", "")
        s.setdefault("licence_evidence", "")
        s.setdefault("redistribute", "omit")
        s.setdefault("citation", "")
        s.setdefault("label", sid)
        s.setdefault("importer", "")
        s.setdefault("inputs", [])
        if "role" not in s:
            raise RolesError(f"source {sid!r} has no role")
        for k, allowed in (("role", ROLES), ("status", STATUSES), ("assign", ASSIGN), ("redistribute", REDISTRIBUTE)):
            if s[k] not in allowed:
                raise RolesError(f"source {sid!r}: {k} = {s[k]!r} is not one of {allowed}")
        if s.get("scope") and s["scope"] not in SCOPES:
            raise RolesError(f"source {sid!r}: scope {s['scope']!r} is not one of {SCOPES}")
    return roles


def redistribution_problems(roles) -> list[str]:
    """Source ids that would redistribute list data (``redistribute`` names | counts) without BOTH a licence and the
    evidence for it (the README's licence rule). ``roles``: a Roles or its validated dict."""
    srcs = roles.sources if isinstance(roles, Roles) else (roles.get("source") or {})
    return [sid for sid, s in srcs.items()
            if s.get("redistribute", "omit") != "omit" and not (s.get("licence") and s.get("licence_evidence"))]


def check_redistribution(roles) -> None:
    """Refuse (RolesError) roles that would redistribute a source's data without its licence and licence evidence;
    a universe build and install call it before anything is written."""
    bad = redistribution_problems(roles)
    if bad:
        raise RolesError(f"source(s) {', '.join(bad)}: redistribute is not 'omit' but the licence or the "
                         "licence_evidence is empty (a source's data is redistributed only under a recorded licence)")


def canonical_toml(roles: dict) -> str:
    """A deterministic TOML text of the merged roles (sorted keys), the content recorded per run."""
    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, str):
            return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if isinstance(v, list):
            return "[" + ", ".join(val(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{k} = {val(v[k])}" for k in sorted(v)) + " }"
        raise RolesError(f"cannot write {v!r}")
    lines = ["[rule]"] + [f"{k} = {val(roles['rule'][k])}" for k in sorted(roles.get("rule") or {})]
    for sid in sorted(roles.get("source") or {}):
        lines += ["", f"[source.{sid}]"] + [f"{k} = {val(v)}" for k, v in sorted(roles["source"][sid].items())]
    return "\n".join(lines) + "\n"


class Roles:
    """The merged roles: ``sources`` ({id: table}), ``rule``, ``toml`` (canonical text), ``sha256``, ``how``
    (default | flag | recorded) and ``override_path``."""

    def __init__(self, data: dict, *, how: str = "default", override_path: str | None = None):
        self.data = validate(data)
        self.sources = self.data["source"]
        self.rule = self.data["rule"]
        self.toml = canonical_toml(self.data)
        self.sha256 = hashlib.sha256(self.toml.encode()).hexdigest()
        self.how = how
        self.override_path = override_path

    # ---- role queries ----
    def role(self, sid: str) -> str | None:
        s = self.sources.get(sid)
        return None if s is None else s["role"]

    def active(self, sid: str) -> bool:
        s = self.sources.get(sid)
        return s is not None and s["status"] == "active"

    def counting(self, sid: str) -> bool:
        """Counts toward n (role lift / count, active)."""
        return self.active(sid) and self.role(sid) in ("lift", "count")

    def r2(self, sid: str) -> bool:
        return self.active(sid) and bool(self.sources[sid].get("r2_extra"))

    def required(self) -> list[str]:
        """Sources whose absence makes the universe incomplete: active and (lift | count | r2_extra)."""
        return sorted(sid for sid, s in self.sources.items()
                      if s["status"] == "active" and (s["role"] in ("lift", "count") or s.get("r2_extra")))

    def member_sources(self) -> list[str]:
        """Sources that contribute members (every role but `names` and `none`), in file order."""
        return [sid for sid, s in self.sources.items() if s["role"] not in ("names", "none")]

    def order(self) -> dict:
        return {sid: i for i, sid in enumerate(self.sources)}

    def as_record(self) -> dict:
        return {"roles_toml": self.toml, "roles_sha256": self.sha256, "roles_how": self.how,
                "override": self.override_path}


def load(override: str | dict | None = None, *, base_path: str | None = None, how: str | None = None) -> Roles:
    """The committed defaults merged with ``override`` (a TOML path or an already-parsed dict)."""
    base = _load(base_path or default_path())
    over, opath = None, None
    if isinstance(override, str):
        opath = os.path.abspath(os.path.expanduser(override))
        over = _load(opath)
    elif isinstance(override, dict):
        over = override
    if over is not None and (over.get("meta") or {}).get("merge") is False:
        # a complete roles set ([meta] merge = false): used as written, not merged over the committed defaults
        over = {k: v for k, v in over.items() if k != "meta"}
        return Roles(merge({"source": {}, "rule": {}}, over), how=how or "flag", override_path=opath)
    return Roles(merge(base, over), how=how or ("flag" if override is not None else "default"), override_path=opath)


def from_toml_text(text: str, *, how: str = "recorded") -> Roles:
    """Roles recorded by a run (its canonical TOML text), reapplied as recorded."""
    return Roles(tomllib.loads(text), how=how)
