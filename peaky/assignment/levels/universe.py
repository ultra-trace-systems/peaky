"""The name universe as the level reads it (scale 0.13.0).

3c by name: a row reads 3c when its split is pinned (4b or better), the universe is evaluable for its neutral
formula, exactly ONE compound is known for that formula across all integrated lists, and that compound has a
showable name from a LIFTING source. Otherwise the row keeps its 4a / 4b and every known name is a candidate.

A ``Universe`` is loaded from a local bundle (lists.universe.build) or built in memory (``from_members``, the test
hook). Roles are applied at load, never frozen at build time: completeness is recomputed from the roles in force x
the bundle's ``sources.json`` (a required source that is absent -> not evaluated; a member of a source the roles do
not know -> not evaluated: never silently ignored).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field

from peaky.lists.universe import schema as SCH

__version__ = "1.0.5"  # 1.0.5: every level option value checked against naming.LEVEL_OPTION_VALUES, every problem named at once (check_options; text_problems also names an option given twice); a retired option is refused on every route
# 1.0.4: level options checked before any work (check_options: configure and $PEAKY_LEVEL_OPTIONS refuse an unknown key, a retired option, a refused value)
# 1.0.3: the licence guard at use: configure, load and a bundle given by path refuse roles that break it
# 1.0.2: every lookup by the Hill key (formula_key), from_members coverage too

NOT_INSTALLED = "no universe installed"
#: a Source attribute not set (levels.source.universe_of resolves CONFIG)
UNSET = object()
#: the process's universe settings (CLI: --universe / --universe-roles / --level-options): ``spec`` ('none', a
#: version, a bundle path, or None = newest installed), ``roles`` (schema.Roles or None = committed defaults),
#: ``options`` (level options), ``recorded`` (a relevel's recorded version)
CONFIG: dict = {"spec": None, "roles": None, "options": None, "recorded": None}
#: the CLI's universe flags as environment (spawned batch workers inherit them; read once at import)
ENV_SPEC, ENV_ROLES, ENV_OPTIONS = "PEAKY_UNIVERSE", "PEAKY_UNIVERSE_ROLES", "PEAKY_LEVEL_OPTIONS"


def parse_options(text: str | None) -> dict:
    """'k=v,k=v' -> {k: v} (level options)."""
    out = {}
    for item in (text or "").split(","):
        if "=" in item:
            k, v = (x.strip() for x in item.split("=", 1))
            out[k] = v
    return out


class LevelOptionsError(ValueError):
    """A level option refused before any work: an item that is not k=v, an unknown key, a retired option or a
    refused value."""


#: the refusal of $PEAKY_LEVEL_OPTIONS read at import (_from_env), None when it was accepted or unset. It is raised
#: by check_env_options (a batch worker's start, a batch run's start, every read of the options in force) until
#: configure() replaces the process's settings (the CLI sets or clears the variable before it configures)
_ENV_OPTIONS_ERROR: str | None = None


def check_options(opts: dict | None) -> dict:
    """The level options ``opts`` checked as a whole, before any work, against the one table (naming.option_problems:
    an unknown key, a retired option, a value outside naming.LEVEL_OPTION_VALUES): LevelOptionsError naming every
    problem at once. Returns ``opts`` (a copy)."""
    from peaky.assignment.levels import naming as NM
    opts = dict(opts or {})
    probs = NM.option_problems(opts)
    if probs:
        raise LevelOptionsError("; ".join(probs))
    return opts


def text_problems(text: str | None) -> tuple[dict, list[str]]:
    """A 'k=v,...' text (--level-options, $PEAKY_LEVEL_OPTIONS) parsed and checked: ``(options, problems)``, the
    problems in one order (an item that is not k=v, an option given twice with different values, then
    naming.option_problems), every one named; [] when there is none."""
    from peaky.assignment.levels import naming as NM
    probs = [f"{i.strip()!r} is not k=v" for i in (text or "").split(",") if i.strip() and "=" not in i]
    seen: dict = {}
    for item in (text or "").split(","):
        if "=" in item:
            k, v = (x.strip() for x in item.split("=", 1))
            seen.setdefault(k, []).append(v)
    probs += [f"level option {k} given twice ({', '.join(repr(v) for v in vs)})"
              for k, vs in seen.items() if len(set(vs)) > 1]
    opts = parse_options(text)
    return opts, probs + NM.option_problems(opts)


def check_env_options() -> None:
    """LevelOptionsError when $PEAKY_LEVEL_OPTIONS, read at import, was refused (an unknown key, a retired option,
    a refused value, an item that is not k=v): a batch worker or a library call fails before any work instead of
    running on options other than the ones given."""
    if _ENV_OPTIONS_ERROR:
        raise LevelOptionsError(_ENV_OPTIONS_ERROR)


def options_in_force() -> dict | None:
    """CONFIG["options"], after check_env_options."""
    check_env_options()
    return CONFIG.get("options")


def _from_env() -> None:
    global _ENV_OPTIONS_ERROR
    _ENV_OPTIONS_ERROR = None
    if os.environ.get(ENV_SPEC):
        CONFIG["spec"] = os.environ[ENV_SPEC]
    if os.environ.get(ENV_ROLES):
        CONFIG["roles"] = SCH.load(os.environ[ENV_ROLES])
    if os.environ.get(ENV_OPTIONS):
        text = os.environ[ENV_OPTIONS]
        opts, probs = text_problems(text)
        if probs:
            _ENV_OPTIONS_ERROR = f"${ENV_OPTIONS}={text!r} refused: " + "; ".join(probs)
        else:
            CONFIG["options"] = opts
_CACHE: dict = {}
_KEYS: dict = {}


def formula_key(formula):
    """The universe's key of a neutral formula: its Hill order (lists.universe.build.hill; a bundle is keyed so),
    else the text as given (a labelled, charged or unreadable formula). Every lookup goes through it, so a ledger's
    'H2SO4' finds the members of 'H2O4S'."""
    if not isinstance(formula, str):
        return formula
    k = _KEYS.get(formula)
    if k is None:
        from peaky.lists.universe.build import hill
        k = hill(formula) or formula
        if len(_KEYS) < 1 << 17:
            _KEYS[formula] = k
    return k


@dataclass
class Hit:
    """The universe's verdict for one neutral formula (memoised per formula)."""
    formula: str
    evaluable: bool = False
    why_not_evaluated: str = ""
    n: int | None = None
    n_counted: int | None = None                        # compounds counted from lists (n without the R2 extra)
    lift: bool = False
    name: str = ""
    name_from: str = ""
    lift_sources: tuple = ()
    candidates: list = field(default_factory=list)     # [(show name or '', (sources,))]
    unnamed: int = 0
    r2_from: str = ""
    lists: tuple = ()
    coverage_gap: tuple = ()
    count_only_single: str = ""                         # the single compound's name when only count sources name it
    no_show_single: bool = False                        # single compound, lifting member(s) without a showable name

    def why(self) -> str:
        """The one-line rule_3c_why for a pinned row (formula level)."""
        if not self.evaluable:
            return f"not evaluated: {self.why_not_evaluated}"
        if self.lift:
            return f"single named compound: {self.name} ({', '.join(self.lift_sources)}; name from {self.name_from})"
        if self.r2_from and self.n_counted == 1:
            return f"R2: on {self.r2_from}: one further compound counted"
        if self.count_only_single:
            return f"single compound named only by counting sources: {self.count_only_single}"
        if self.no_show_single:
            return "single compound with no showable name from a lifting source"
        if not self.n:
            return "no compound known for the formula"
        return f"{self.n} compounds for this formula"

    def candidates_text(self, cap: int = 40) -> str:
        named = [f"{nm} ({';'.join(ss)})" for nm, ss in self.candidates if nm]
        unn = [ss for nm, ss in self.candidates if not nm]
        out = named[:cap]
        if len(named) > cap:
            out.append(f"+{len(named) - cap}")
        if unn:
            srcs = sorted({s for ss in unn for s in ss})
            out.append(f"{len(unn)} without a showable name ({';'.join(srcs)})")
        if self.r2_from:
            out.append(f"1 unnamed compound counted by R2 ({self.r2_from})")
        return " | ".join(out)


class Universe:
    """Members by formula + the roles in force. ``version``, ``sha256`` (lock), ``provisional``, ``present``
    ({source: bool}), ``coverage`` ({source: full | partial | absent}), ``cov`` ({source: set of formulas} for
    partial sources), ``order`` (source order of sources.json)."""

    def __init__(self, members_by_f: dict, roles: SCH.Roles, *, version: str, sha256: str = "",
                 provisional: bool = False, present: dict | None = None, coverage: dict | None = None,
                 cov: dict | None = None, order: list | None = None, path: str | None = None,
                 member_sources=()):
        self.by_f = members_by_f
        self.roles = roles
        self.version, self.sha256, self.provisional, self.path = version, sha256, provisional, path
        self.order = list(order or roles.member_sources())
        self.present = dict(present) if present is not None else {s: True for s in self.order}
        self.coverage = dict(coverage) if coverage is not None else {s: "full" for s in self.order}
        self.cov = cov or {}
        self.member_sources = tuple(member_sources or ())
        self._memo: dict = {}
        self.complete, self.absent, self.unknown = self._completeness()

    # ---- completeness at load ----
    def _completeness(self):
        absent = [s for s in self.roles.required() if not self.present.get(s)]
        known = set(self.roles.sources)
        held = {m[0] for ms in self.by_f.values() for m in ms} | set(getattr(self, "member_sources", ()))
        unknown = sorted(s for s in held if s not in known)
        return (not absent and not unknown), absent, unknown

    def not_evaluated_reason(self) -> str:
        if self.unknown:
            return f"universe {self.version} holds members of sources the roles do not know: {', '.join(self.unknown)}"
        if self.absent:
            return f"universe {self.version} lacks {', '.join(self.absent)}"
        return ""

    # ---- construction ----
    @classmethod
    def from_members(cls, members, roles=None, *, version: str = "synthetic", complete: bool = True,
                     coverage: dict | None = None, present: dict | None = None):
        """An in-memory universe from tuples (source_id, formula, cid, name, scope[, dtxsid[, show_from]]).
        ``name`` is the showable name (as a DSSTox name; '' = none). ``roles``: a schema.Roles, a dict override
        merged over the committed defaults, or None (a synthetic roles set: every source in ``members`` with role
        from a ``s_lift`` / ``s_count`` / ``s_record`` / ``s_r2`` prefix, lift otherwise). ``complete=False`` marks the
        first required source absent."""
        members = [tuple(m) for m in members]
        if roles is None:
            srcs = {}
            for m in members:
                sid = m[0]
                role = ("count" if sid.startswith("s_count") else "record" if sid.startswith("s_record")
                        else "count" if sid.startswith("s_r2") else "lift")
                srcs[sid] = {"role": role, "r2_extra": sid.startswith(("s_r2", "s_record")), "label": sid}
            roles = SCH.Roles({"source": srcs, "rule": {}}, how="synthetic")
        elif isinstance(roles, dict):
            roles = SCH.Roles(SCH.merge({"source": {}, "rule": {}}, roles), how="synthetic")
        by_f = defaultdict(list)
        for m in members:
            sid, f, cid, nm, scope = m[:5]
            f = formula_key(f)
            dtx = m[5] if len(m) > 5 else ""
            sf = m[6] if len(m) > 6 else ("dsstox" if nm else "")
            by_f[f].append((sid, cid, scope, nm, sf, nm, dtx))
        pres = present or {s: True for s in roles.member_sources()}
        if not complete:
            req = roles.required()
            if req:
                pres[req[0]] = False
        cov_state, cov = {}, {}
        for s, fs in (coverage or {}).items():
            cov_state[s] = "partial"
            cov[s] = {formula_key(f) for f in fs}      # Hill-keyed, as the members
        return cls(dict(by_f), roles, version=version, present=pres,
                   coverage={**{s: "full" for s in roles.member_sources()}, **cov_state}, cov=cov)

    @classmethod
    def load(cls, path: str, roles=None, *, formulas=None):
        """A bundle dir; ``roles`` (schema.Roles; default: the committed sources.toml); ``formulas`` (an iterable of
        Hill formulas: only their members are kept in memory; None = all). Roles that break the licence rule are
        refused (schema.check_redistribution: whatever route brought them, a source's names never show without it)."""
        roles = roles or SCH.load()
        SCH.check_redistribution(roles)
        with open(os.path.join(path, "lock.json")) as fh:
            lock = json.load(fh)
        with open(os.path.join(path, "sources.json")) as fh:
            sj = json.load(fh)
        want = None if formulas is None else {formula_key(f) for f in formulas}
        by_f = defaultdict(list)
        with gzip.open(os.path.join(path, "members.csv.gz"), "rt", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                f = r["formula"]
                if want is not None and f not in want:
                    continue
                by_f[f].append((r["source_id"], r["cid"], r["scope"], r["show_name"], r["show_from"], r["name"],
                                r["dtxsid"]))
        cov = defaultdict(set)
        cp = os.path.join(path, "coverage.csv.gz")
        if os.path.isfile(cp):
            with gzip.open(cp, "rt", encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    cov[r["source_id"]].add(r["formula"])
        srcs = sj.get("sources") or {}
        return cls(dict(by_f), roles, version=lock["version"], sha256=_lock_sha(path),
                   provisional=bool(lock.get("provisional")),
                   present={s: bool(v.get("present")) for s, v in srcs.items()},
                   coverage={s: v.get("coverage", "full") for s, v in srcs.items()}, cov=dict(cov),
                   order=sj.get("order") or list(srcs), path=path,
                   member_sources=[s for s, v in srcs.items() if v.get("n_members")])

    # ---- the rule ----
    def scope_of(self, sid: str, scope: str) -> str:
        s = self.roles.sources.get(sid) or {}
        return s.get("scope") or scope

    def show(self, m) -> tuple[str, str]:
        """(showable name, from): DSSTox > registry > the source's own text (only with rule.show_source_names or
        the source's redistribute = names)."""
        sid, _cid, _sc, sn, sf, raw = m[:6]
        if sn:
            return sn, sf
        src = self.roles.sources.get(sid) or {}
        if raw and (self.roles.rule.get("show_source_names") or src.get("redistribute") == "names"):
            return raw, sid
        return "", ""

    def lists(self, formula: str) -> tuple:
        """Every integrated list holding the formula (record and reserved sources included), source order."""
        have = {m[0] for m in self.by_f.get(formula_key(formula), ())}
        rank = {s: i for i, s in enumerate(self.order)}
        return tuple(sorted(have, key=lambda s: rank.get(s, 1 << 20)))

    def hit(self, formula) -> Hit | None:
        """The Hit of one neutral formula, looked up by its Hill key (``formula_key``; None for a labelled or
        unreadable neutral)."""
        if not isinstance(formula, str) or not formula or "^" in formula:
            return None
        f = formula_key(formula)
        h = self._memo.get(f)
        if h is None:
            h = self._memo[f] = self._eval(f)
        return h

    def _eval(self, f: str) -> Hit:
        R = self.roles
        rule = R.rule
        ms = self.by_f.get(f, [])
        h = Hit(formula=f, lists=self.lists(f))
        gap = tuple(s for s, st in self.coverage.items() if st == "partial" and R.counting(s)
                    and f not in self.cov.get(s, set()))
        h.coverage_gap = gap
        if not self.complete:
            h.why_not_evaluated = self.not_evaluated_reason()
            h.candidates = self._candidates(ms)
            return h
        if gap and rule.get("gap_policy", "not_evaluated") == "not_evaluated":
            h.why_not_evaluated = f"{', '.join(gap)} not queried for this formula"
            h.candidates = self._candidates(ms)
            return h
        counted = set(rule.get("counted_scopes") or ())
        G = defaultdict(list)
        for m in ms:
            sid, cid, scope = m[0], m[1], self.scope_of(m[0], m[2])
            if scope == "formula_only":
                continue
            if R.counting(sid) and scope in counted:
                G[cid].append(m)
        r2_src = [s for s in self.order if R.r2(s) and any(m[0] == s for m in ms)]
        extra = False
        if r2_src:
            if len(G) == 1:
                cid0 = next(iter(G))
                # a formula-only member never "holds a member of G's one cid"
                extra = not all(any(m[0] == s and m[1] == cid0 for m in ms) for s in r2_src)
            else:
                extra = True
        h.evaluable = True
        h.n = len(G) + (1 if extra else 0)
        h.n_counted = len(G)
        h.r2_from = ";".join(r2_src) if extra else ""
        h.candidates = self._candidates([m for ms_ in G.values() for m in ms_])
        h.unnamed = sum(1 for nm, _ in h.candidates if not nm)
        if h.n == 1 and len(G) == 1:
            g = next(iter(G.values()))
            lift_scopes = set(rule.get("lift_scopes") or ())
            rank = {s: i for i, s in enumerate(self.order)}
            L = []
            for m in g:
                sc = self.scope_of(m[0], m[2])
                if R.role(m[0]) != "lift":
                    continue
                if not (sc in lift_scopes or (sc == "expert" and rule.get("expert_lifts"))):
                    continue
                nm, frm = self.show(m)
                if nm:
                    L.append((nm, frm, m[0]))
            if L:
                L.sort(key=lambda x: ({"dsstox": 0, "registry": 1}.get(x[1], 2), rank.get(x[2], 1 << 20)))
                h.lift, h.name, h.name_from = True, L[0][0], L[0][1]
                h.lift_sources = tuple(sorted({x[2] for x in L}, key=lambda s: rank.get(s, 1 << 20)))
            else:
                lifting = [m for m in g if R.role(m[0]) == "lift"]
                shown = [self.show(m)[0] for m in g if self.show(m)[0]]
                if lifting:
                    h.no_show_single = True
                elif shown:
                    h.count_only_single = shown[0] + " (" + ", ".join(sorted({m[0] for m in g})) + ")"
        return h

    def _candidates(self, ms) -> list:
        by = defaultdict(list)
        for m in ms:
            if self.scope_of(m[0], m[2]) in ("formula_only", "class_tag"):
                continue
            by[m[1]].append(m)
        out = []
        for cid in sorted(by):
            g = by[cid]
            names = [self.show(m) for m in g]
            nm = next((n for n, frm in sorted(names, key=lambda x: {"dsstox": 0, "registry": 1}.get(x[1], 2)) if n), "")
            out.append((nm, tuple(sorted({m[0] for m in g}))))
        return out

    def record(self) -> dict:
        return {"version": self.version, "sha256": self.sha256, "provisional": self.provisional,
                "complete": self.complete, "absent": self.absent, "unknown_sources": self.unknown,
                "gap_policy": self.roles.rule.get("gap_policy"), "path": self.path,
                "coverage": {s: c for s, c in self.coverage.items() if c != "full"}, **self.roles.as_record()}


def _lock_sha(path: str) -> str:
    import hashlib
    with open(os.path.join(path, "lock.json"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ---------------------------------------------------------------------------
# resolution: which universe a run / relevel uses
# ---------------------------------------------------------------------------
def installed() -> list[str]:
    """Installed bundle versions, oldest first (version strings sort as YYYY.MM.N[.pN] / YYYY.MM.pN)."""
    from peaky.lists.universe import build as B
    d = B.data_home()
    if not os.path.isdir(d):
        return []
    vs = [v for v in os.listdir(d) if os.path.isfile(os.path.join(d, v, "lock.json"))]
    return sorted(vs, key=_vkey)


def _vkey(v: str):
    out = []
    for p in v.split("."):
        out.append((0, int(p)) if p.isdigit() else (1, p))
    return out


def resolve(spec: str | None = None, roles=None, *, formulas=None, recorded: str | None = None):
    """(Universe | None, how). ``spec``: 'none' | a version | a bundle path | None. None -> ``recorded`` (a relevel's
    recorded version; refused when it is not installed) -> the newest installed build."""
    from peaky.lists.universe import build as B
    if spec == "none":
        return None, "flag-none"
    if spec:
        p = os.path.expanduser(spec)
        if os.path.isfile(os.path.join(p, "lock.json")):
            B.check_bundle_roles(p)           # a bundle given by path may never have been installed: its install guard
            return Universe.load(p, roles, formulas=formulas), "flag"
        q = os.path.join(B.data_home(), spec)
        if os.path.isfile(os.path.join(q, "lock.json")):
            return Universe.load(q, roles, formulas=formulas), "flag"
        raise FileNotFoundError(f"universe {spec!r} is neither a bundle dir nor an installed version")
    if recorded:
        q = os.path.join(B.data_home(), recorded)
        if not os.path.isfile(os.path.join(q, "lock.json")):
            raise FileNotFoundError(f"the run's recorded universe {recorded!r} is not installed (give --universe)")
        return Universe.load(q, roles, formulas=formulas), "recorded"
    vs = installed()
    if not vs:
        return None, "none-installed"
    return Universe.load(os.path.join(B.data_home(), vs[-1]), roles, formulas=formulas), "newest-local"


def configure(spec=None, roles=None, options=None, recorded=None) -> None:
    """Set the process's universe settings (module CONFIG) and drop the cache. Roles that break the licence rule are
    refused here, before a run starts (schema.check_redistribution: --universe-roles at batch, pool, assign and
    relevel). Level options are checked too (check_options: an unknown key, a retired option, a value outside
    naming.LEVEL_OPTION_VALUES raise LevelOptionsError naming every problem); the settings set here replace the
    environment's, so a refused $PEAKY_LEVEL_OPTIONS no longer stands once this returns."""
    global _ENV_OPTIONS_ERROR
    if roles is not None:
        SCH.check_redistribution(roles)
    if options is not None:
        options = check_options(options)
    _ENV_OPTIONS_ERROR = None
    CONFIG.update(spec=spec, roles=roles, options=options, recorded=recorded)
    _CACHE.clear()


def configured(formulas=None, roles=None):
    """The universe CONFIG names, restricted to ``formulas`` when given (memory: only those members are read);
    None when none is installed or CONFIG says 'none'. Cached per (spec, roles, formulas)."""
    roles = roles or CONFIG.get("roles")
    fs = None if formulas is None else frozenset(str(f) for f in formulas)
    key = (CONFIG.get("spec"), CONFIG.get("recorded"), getattr(roles, "sha256", None), fs)
    if key in _CACHE:
        return _CACHE[key]
    uv, how = resolve(CONFIG.get("spec"), roles, formulas=fs, recorded=CONFIG.get("recorded"))
    if uv is not None:
        uv.how = how
    if len(_CACHE) > 8:
        _CACHE.clear()
    _CACHE[key] = uv
    return uv


_from_env()
