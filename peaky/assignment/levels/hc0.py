"""Element opening for ONE row by its own isotope pattern.

An element (Cl, Br, S, Si) counts as plausible for one row only when that ion's own isotope pattern is measured and
separable: the run's HC0 whole-cluster verdict table says so. The level reads the table if the run has one, else
nothing opens. It imports nothing from the halogen build: this module defines the input interface.

Interfaces read: ``hc0-level/2`` and ``hc0-level/3`` (a superset of /2). The writer is the halogen-cluster stage
(batch/halclusters.py); its field list is this docstring.

``tables/hc0_verdicts.json`` (the sidecar)
    /2: interface, hc0_version, run_key (``peaky run-key`` of the run levelled; null in an in-run sidecar until the
    run-key stamp), builder (in-run | retro), untestable_as_pass (bool: untestable hypotheses counted as passing),
    g6 (passed | failed | not run), row_level_ub95 {el: float | null}, target_null {trials, hits, ub95},
    lines_carrying {el: int}
    /3 adds: route_null {"SP2_Cl" | "SP2_Br" | "V4": {trials, hits, ub95, bar, prereg_sha256, basis, ...}} (V4 also
    n_indep, per_pair; SP2_* also secondary, per_line); row_null {el: {"a_class": {"<n_null>": {lines, trials,
    hits, ub95}}, "r_class": {"<n_null>": {lines, trials, hits, ub95}}, "r_tw": {trials, hits, ub95 | null}}} for
    el in Cl, S, Si, Br (Br recorded, never read for an opening); row_null_reading (the writer's default reading, a
    record only); row_null_basis {set: own | carried | carried+own | "refused: switch mismatch (<names>)", ...};
    reference {sha256_12, rows_tree, switches}; switches (the run's live switch state); run_token. On /3,
    row_level_ub95 carries the R-tw value (null when undefined).
``tables/hc0_verdicts.csv`` (one row per HC0 line of THIS run)
    /2: line_mz, n20, req_<el>, n_<el> (pinned count on the ion; blank = not pinned), child_of, lighter_sibling,
    testable6, p6, gate_verdict, null_req_<el>, is_target_b, hal_separable
    /3 adds: n_null (the line's kept inline decoy offsets: its offset class), sp2, v4_partner (the partner line's
    m/z in a real V4 pair, else blank), associated_with ("<parent mz>-<loss>" for an associated line, else blank)
``tables/hc0_row_evidence.csv`` (one row per merged row on a line that requires an element)
    /2: line_mz, neutral_formula, adduct, own_pass, own_m2_testable, c_v, c_vi, usable (';'-joined elements)
    /3 adds: routes (e.g. 'Br:SP2;Cl:SP2', 'Cl:V4', 'Cl:row'; a record: the consumer decides the route itself)

THE ROUTES (on /3 with the level option ``hc0_routes=on``; per needed element X of one row, the first route whose
condition holds is the route and its bar decides)
    SP2   X in {Cl, Br}, the line is SP2 and requires X: route_null.SP2_X.ub95 <= 1e-3
    V4    X = Cl, the line has a V4 partner in the same table that requires Cl, is separable and pins the same n_Cl:
          route_null.V4.ub95 <= 1e-3
    weak  X in {Cl, S, Si} otherwise: the reading chosen by the level option ``hc0_rownull`` --
          a_class: the A-class bound of the line's own offset class (n_null) <= 0.01;
          r_class: the R-class bound of that class <= 0.01;
          r_tw: the R-tw value <= 0.01 (undefined at k > 0: closed).
          The R-readings are refused when row_null_basis.set reads "refused: ..." (the switch guard).
    Br    never on the weak route, in every reading.
    Kept on every route: n20 >= 5, null_req_X == 0, the M0 clause, the row evidence, testable6 for >= 4 halogens
    above m/z 450. A line with associated_with opens nothing (on any table that carries the column). With
    ``hc0_routes=off`` a /3 table is read by the /2 logic (row_level_ub95; Br on a whole-cluster target only).
    ``ROW_NULL_READING_DEFAULT`` is the consumer's default reading (``a_class``: the chosen default;
    it was named after the r_class and r_tw values had been seen).

Retro tables (stamped after the run with ``peaky run-key``) are read by `load`; the in-run table, before the run-key
stamp, only by `load_in_run` with the run's own token. A sidecar whose run_key differs from the run's is an error.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import pandas as pd

__version__ = "2.0.2"  # 2.0.2: the unstamped / unkeyable refusal covers the run's own tables/ only (a foreign in-run sidecar handed by --hc0-table raises again); 2.0.1: an unkeyable (no run identity) or unstamped in-run table is refused with its reason, not an error

INTERFACE = "hc0-level/2"
INTERFACES = ("hc0-level/2", "hc0-level/3")
FILES = ("hc0_verdicts.csv", "hc0_verdicts.json", "hc0_row_evidence.csv")
OPENABLE = ("Cl", "Br", "S", "Si")
ROW_UB95_MAX = 0.01
TARGET_UB95_MAX = 1e-3
ROUTE_UB95_MAX = 1e-3
TOL_PPM = 1.0
#: the weak-route readings (level option ``hc0_rownull``) and the consumer's default (the chosen default)
ROW_NULL_READINGS = ("a_class", "r_class", "r_tw")
ROW_NULL_READING_DEFAULT = "a_class"
#: a V4 partner is the table's line within this many Da of the partner m/z the writer recorded (4 decimals)
V4_PARTNER_TOL_DA = 1e-3
WEAK_ELEMENTS = ("Cl", "S", "Si")
BR_NO_WEAK = "Br opening held: Br opens on SP2 only (no weak route for Br)"


class HC0Error(ValueError):
    """A table that may not be read for this run (another run's key, an unknown interface)."""


@dataclass(frozen=True)
class Opened:
    """The element set opened for one row: ``els`` sorted (element, neutral count); ``min_c`` the row's neutral C;
    ``text`` the split_how clause; ``set_text`` e.g. 'Br2Cl2'. On /3 with the routes on: ``route`` per element
    ('Br:SP2;Cl:SP2', 'Cl:V4', 'Cl:weak/a_class') and ``via_text`` (element_opened: '<set> via <route>[/<reading>]',
    every count written, e.g. 'Cl1 via weak/a_class'); both '' under the /2 logic. ``ion_hal`` the line's pinned
    (n_Br, n_Cl) when it is separable, else (); ``vk_sets`` {(n_Br, n_Cl)} of the neutral when the opened set
    carries Br or Cl and ``hc0_vk`` is on (levels.space.Space.opened lifts the (H+X)/C upper bound for it)."""
    els: tuple
    min_c: int
    text: str
    set_text: str
    route: str = ""
    ion_hal: tuple = ()
    vk_sets: frozenset = field(default_factory=frozenset)
    via_text: str = ""


def _b(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _on(v) -> bool:
    return str(v).strip().lower() in ("on", "true", "1", "yes")


def _n(v):
    try:
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


def _g(v) -> str:
    """A bound as text ('4.18e-05'), 'None' when absent."""
    x = _n(v)
    return "None" if x is None else f"{x:.2e}"


class Table:
    """One run's HC0 tables (verdicts, sidecar, row evidence) and the run-level refusal, if any. ``token`` (from
    `load_in_run`): the run's own unstamped in-run table, read before the run-key stamp. Keyed (no token): a table
    whose sidecar run_key differs from the run's is an error; an in-run table that cannot be keyed (the run has no
    identity) or was never stamped (S6 skips the stamp without run_manifest.json) loads REFUSED with that reason
    (`refused`, `record["refused"]`) when it is the run's OWN table (``own``: `load` decides); it opens nothing, as a
    missing table, and the levels run as without one. Not own (handed by --hc0-table from elsewhere), the same
    sidecar is keyed as any table: a null run_key there is another run's table, a null run key an error."""

    def __init__(self, directory: str, run_key: str | None, *, token: str | None = None, own: bool = False):
        with open(os.path.join(directory, "hc0_verdicts.json")) as fh:
            self.side = json.load(fh)
        self.interface = self.side.get("interface")
        if self.interface not in INTERFACES:
            raise HC0Error(f"HC0 sidecar interface {self.interface!r} is not one of {', '.join(INTERFACES)}")
        self.v3 = self.interface == "hc0-level/3"
        if token is not None:
            if self.side.get("builder") != "in-run":
                raise HC0Error(f"not an in-run HC0 table (builder {self.side.get('builder')!r})")
            if self.side.get("run_key") is not None:
                raise HC0Error("in-run HC0 table already stamped with a run key: load it by the run's key")
            if self.side.get("run_token") != token:
                raise HC0Error(f"in-run HC0 table of another run (token {self.side.get('run_token')}, run {token})")
        unkeyed = ""
        if token is None:
            sk = self.side.get("run_key")
            if own and self.side.get("builder") == "in-run" and (run_key is None or sk is None):
                # the run's OWN in-run table (its tables/, not one handed by --hc0-table from elsewhere) that cannot
                # be keyed to it (no run identity) or was never stamped (S6 skips the stamp without
                # run_manifest.json): refused with its reason, nothing opens
                unkeyed = ("run has no identity: the in-run HC0 table cannot be keyed to it" if run_key is None
                           else "in-run HC0 table not stamped with the run key")
            elif run_key is None:
                raise HC0Error("run has no identity: an HC0 table cannot be keyed to it")
            elif sk != run_key:                 # a real key mismatch: an error, whatever the builder
                raise HC0Error(f"HC0 table of another run (sidecar run_key {sk}, run {run_key})")
        self.dir = directory
        self.lines = pd.read_csv(os.path.join(directory, "hc0_verdicts.csv"), dtype=str, keep_default_na=False)
        rp = os.path.join(directory, "hc0_row_evidence.csv")
        try:
            self.rows = pd.read_csv(rp, dtype=str, keep_default_na=False) if os.path.isfile(rp) else pd.DataFrame()
        except pd.errors.EmptyDataError:
            self.rows = pd.DataFrame()
        self.line_mz = pd.to_numeric(self.lines.get("line_mz", pd.Series(dtype=str)), errors="coerce").to_numpy()
        self.refused = unkeyed
        if not self.refused and not self.side.get("untestable_as_pass"):
            self.refused = "untestable_as_pass"
        self.record = {"version": self.side.get("hc0_version"), "builder": self.side.get("builder"),
                       "g6": self.side.get("g6"), "refused": self.refused, "opened": {}}

    def refusal(self, g6_mode: str = "require") -> str:
        if self.refused:
            return self.refused
        if g6_mode != "ignore" and self.side.get("g6") != "passed":
            return "g6"
        return ""


def _same_dir(a: str | None, b: str | None) -> bool:
    try:
        return bool(a and b and os.path.samefile(a, b))
    except OSError:
        return False


def load(run_dir: str | None, run_key: str | None, *, table_dir: str | None = None):
    """The run's HC0 Table (``table_dir``, else run_dir/tables) or None when it has none. The
    unstamped / unkeyable refusal (Table) covers the run's OWN table only: run_dir/tables, read without ``table_dir`` or
    with ``table_dir`` naming that same directory. A table handed from elsewhere (relevel --hc0-table) must carry the
    run's key: an in-run sidecar with a null run_key there is another run's table (an error)."""
    d = table_dir or (os.path.join(run_dir, "tables") if run_dir else None)
    if not d or not os.path.isfile(os.path.join(d, "hc0_verdicts.json")):
        return None
    own = table_dir is None or _same_dir(table_dir, os.path.join(run_dir, "tables") if run_dir else None)
    return Table(d, run_key, own=own)


def load_in_run(table_dir: str | None, token: str):
    """The run's own in-run HC0 Table before the run-key stamp (builder in-run, run_key null, run_token equal to
    ``token``: halclusters.run_token of the run's out dir); None when the directory has no sidecar. Any other
    sidecar is an error."""
    if not table_dir or not os.path.isfile(os.path.join(table_dir, "hc0_verdicts.json")):
        return None
    return Table(table_dir, None, token=str(token))


def supply(adduct: str, el: str) -> int:
    from peaky.assignment.levels import space as SP
    return int(SP.reagent_supply([adduct], el) or 0)


def _line_at(T: Table, mz: float, tol: float):
    near = [i for i, x in enumerate(T.line_mz) if x == x and abs(x - mz) <= tol]
    return near


def _sp2_route(T: Table, L, el: str):
    """(text, '') when SP2's bar holds for element el, else (None, why)."""
    rn = (T.side.get("route_null") or {}).get(f"SP2_{el}") or {}
    ub = _n(rn.get("ub95"))
    if ub is None or ub > ROUTE_UB95_MAX:
        return None, f"{el} SP2 route null ub95 {ub if ub is not None else None} > {ROUTE_UB95_MAX:g}"
    return f"{el}: SP2 null {rn.get('hits')}/{rn.get('trials')} ub95 {_g(ub)}", ""


def _v4_partner(T: Table, L) -> bool:
    p = _n(L.get("v4_partner", ""))
    if p is None:
        return False
    idx = [i for i, x in enumerate(T.line_mz) if x == x and abs(x - p) <= V4_PARTNER_TOL_DA]
    if not idx:
        return False
    Q = T.lines.iloc[idx[0]]
    nq, nl = _n(Q.get("n_Cl")), _n(L.get("n_Cl"))
    return bool(_b(Q.get("req_Cl")) and _b(Q.get("hal_separable")) and nq is not None and nl is not None
                and int(nq) == int(nl))


def _v4_route(T: Table):
    rn = (T.side.get("route_null") or {}).get("V4") or {}
    ub = _n(rn.get("ub95"))
    if ub is None or ub > ROUTE_UB95_MAX:
        return None, f"Cl V4 route null ub95 {ub} > {ROUTE_UB95_MAX:g}"
    return f"Cl: V4 null {rn.get('hits')}/{rn.get('trials')} ub95 {_g(ub)}", ""


def _weak_route(T: Table, L, el: str, reading: str):
    """(text, '') when the weak route's selected reading opens element el on line L, else (None, why)."""
    rn = ((T.side.get("row_null") or {}).get(el) or {}).get(reading)
    who = f"{el} weak route ({reading})"
    if reading in ("r_class", "r_tw"):
        bs = str((T.side.get("row_null_basis") or {}).get("set", "") or "")
        if bs.startswith("refused"):
            return None, f"row null {bs}"
    if reading == "r_tw":
        rn = rn or {}
        ub = _n(rn.get("ub95"))
        if ub is None:
            return None, (f"{who}: {rn.get('note') or 'R-tw undefined at k > 0 (as defined)'}"
                          if int(_n(rn.get("hits")) or 0) > 0 else f"{who}: no carrying trials")
        if ub > ROW_UB95_MAX:
            return None, f"{who}: ub95 {ub:.3g} > {ROW_UB95_MAX:g}"
        return f"{el}: weak/r_tw {rn.get('hits')}/{rn.get('trials')} ub95 {_g(ub)}", ""
    c = _n(L.get("n_null", ""))
    if c is None:
        return None, f"{who}: the line has no offset class"
    c = int(c)
    ent = (rn or {}).get(str(c))
    ub = _n((ent or {}).get("ub95"))
    if not ent or ub is None or int(_n(ent.get("trials")) or 0) <= 0:
        return None, f"{who}: no trials in offset class {c}"
    if ub > ROW_UB95_MAX:
        return None, f"{who}: class {c} ub95 {ub:.3g} > {ROW_UB95_MAX:g}"
    return f"{el}: weak/{reading} class {c} {ent.get('hits')}/{ent.get('trials')} ub95 {_g(ub)}", ""


def _route(T: Table, L, el: str, reading: str):
    """The route of element el (§4.2: the first route whose condition holds; its bar decides):
    (route name, basis text, '') or (None, None, why)."""
    if el in ("Cl", "Br") and _b(L.get("sp2")):
        txt, why = _sp2_route(T, L, el)
        return ("SP2", txt, "") if txt else (None, None, why)
    if el == "Cl" and _v4_partner(T, L):
        txt, why = _v4_route(T)
        return ("V4", txt, "") if txt else (None, None, why)
    if el == "Br":
        return None, None, BR_NO_WEAK
    txt, why = _weak_route(T, L, el, reading)
    return (f"weak/{reading}", txt, "") if txt else (None, None, why)


def open_row(T: Table | None, *, mz: float, neutral: str, adduct: str, ion_counts: dict, neutral_counts: dict,
             g6_mode: str = "require", routes: str = "off", vk: str = "off",
             rownull: str = ROW_NULL_READING_DEFAULT) -> tuple[Opened | None, str]:
    """(Opened | None, tag) for one row whose unopened split found its committed neutral not plausible (the
    opening's rules, applied in this function's order; the identity rule is Table's). ``routes`` (level option hc0_routes): on a /3 table, the
    routes SP2 / V4 / weak with the reading ``rownull`` (hc0_rownull); off (or a /2 table) the /2 logic. ``vk``
    (hc0_vk): the opened set's halogen counts go to Opened.vk_sets."""
    if rownull not in ROW_NULL_READINGS:
        raise ValueError(f"hc0_rownull={rownull!r}: one of {', '.join(ROW_NULL_READINGS)}")
    if T is None:
        return None, "no HC0 record"
    ref = T.refusal(g6_mode)
    if ref:
        return None, f"HC0 table refused ({ref}): nothing opens"
    if not len(T.lines) or mz != mz:
        return None, "no HC0 line"
    use_routes = bool(T.v3 and _on(routes))
    T.record["routes"] = "on" if use_routes else "off"
    T.record["reading"] = rownull
    tol = max(TOL_PPM * 1e-6 * mz, 0.0)
    near = _line_at(T, mz, tol)
    if len(near) != 1:
        return None, ("no HC0 line at the ion" if not near else "two or more HC0 lines in the window: no opening")
    L = T.lines.iloc[near[0]]
    if (_n(L.get("n20")) or 0) < 5:
        return None, "HC0 line below 5 spectra at S/N >= 20"
    if str(L.get("child_of", "")).strip() or _b(L.get("lighter_sibling", "")):
        return None, "HC0 line is a child or has a lighter sibling (M0 clause)"
    assoc = str(L.get("associated_with", "") or "").strip()
    if assoc:
        return None, f"HC0 line is an associated line ({assoc}): it opens nothing"
    carried = [el for el in OPENABLE if ion_counts.get(el, 0) and neutral_counts.get(el, 0)]
    if not carried:
        return None, "no openable element on the neutral (P, N, F and I never open)"
    # an element the line does not require is not opened (it stays as the space has it)
    need = [el for el in carried if _b(L.get(f"req_{el}"))]
    if not need:
        return None, f"HC0 line requires none of {', '.join(carried)}"
    ev = T.rows[(T.rows.get("neutral_formula", pd.Series(dtype=str)) == neutral)
                & (T.rows.get("adduct", pd.Series(dtype=str)) == adduct)] if len(T.rows) else pd.DataFrame()
    ev = ev[(pd.to_numeric(ev["line_mz"], errors="coerce") - float(L["line_mz"])).abs() <= tol] if len(ev) else ev
    if not len(ev):
        return None, "own-ion test absent (no HC0 row evidence)"
    E = ev.iloc[0]
    if not (_b(E.get("own_pass")) and _b(E.get("own_m2_testable"))):
        return None, "own ion fails its HC0 test"
    if not _b(E.get("c_v")):
        return None, "HC0 partner position occupied"
    if "c_vi" in E.index and not _b(E.get("c_vi")):
        return None, "HC0 gate fallback fails"
    usable = {x for x in str(E.get("usable", "")).split(";") if x}
    side, opened, basis, rt = T.side, [], [], {}
    halogens = sum(ion_counts.get(el, 0) for el in ("Cl", "Br"))
    for el in need:
        if not _b(L.get(f"req_{el}")):
            return None, f"HC0 line does not require {el}"
        nx = _n(L.get(f"n_{el}"))
        if nx is None:
            return None, f"HC0 {el} count not pinned"
        if int(nx) != int(ion_counts.get(el, 0)):
            return None, f"own pattern reads {el}{int(nx)}, row commits {el}{int(ion_counts.get(el, 0))}"
        if el not in usable:
            return None, "HC0 row evidence inconsistent"
        if (_n(L.get(f"null_req_{el}")) or 0) != 0:
            return None, f"HC0 null hit for {el}"
        if use_routes:
            name, txt, why = _route(T, L, el, rownull)
            if name is None:
                return None, why
            rt[el] = name
            basis.append(txt)
        elif el == "Br":
            if not _b(L.get("is_target_b")):
                return None, (f"Br opening held: row-level null ub95 {(side.get('row_level_ub95') or {}).get('Br')} > "
                              f"{ROW_UB95_MAX} (not a whole-cluster target)")
            tn = side.get("target_null") or {}
            if int(tn.get("hits", 1)) != 0 or float(tn.get("ub95", 1.0)) > TARGET_UB95_MAX:
                return None, "Br target null not clean"
            basis.append("Br: target null 0/" + str(tn.get("trials")))
        else:
            raw = (side.get("row_level_ub95") or {}).get(el, 1.0)
            ub = _n(raw)
            if ub is None or ub > ROW_UB95_MAX:
                return None, f"{el} row-level null ub95 {raw} > {ROW_UB95_MAX}"
            basis.append(f"{el}: row null ub95 {ub}")
        if el in ("Cl", "Br") and halogens >= 4 and mz > 450 and not _b(L.get("testable6")):
            return None, "4+ halogens above m/z 450 without a testable M+6"
        k = int(neutral_counts.get(el, 0))
        if int(nx) - supply(adduct, el) > 0 and k:
            opened.append((el, k))
    if not opened:
        return None, "the reagent supplies the element: nothing to open"
    els = tuple(sorted(opened))
    st = "".join(f"{el}{k if k > 1 else ''}" for el, k in els)
    ion_hal = ()
    if _b(L.get("hal_separable")):
        ion_hal = (int(_n(L.get("n_Br")) or 0), int(_n(L.get("n_Cl")) or 0))
        ion_hal = () if ion_hal == (0, 0) else ion_hal
    vk_sets = frozenset()
    if _on(vk) and any(el in ("Br", "Cl") for el, _k in els):
        vk_sets = frozenset({(int(neutral_counts.get("Br", 0) or 0), int(neutral_counts.get("Cl", 0) or 0))})
    route = via = ""
    if use_routes:
        names = [rt[el] for el, _k in els]
        route = ";".join(f"{el}:{rt[el]}" for el, _k in els)
        full = "".join(f"{el}{k}" for el, k in els)
        via = f"{full} via " + (names[0] if len(set(names)) == 1 else ", ".join(f"{el}:{rt[el]}" for el, _k in els))
    txt = (f"element opened by its own pattern: {st} (HC0 {side.get('hc0_version')}, line "
           f"{float(L['line_mz']):.4f}, {side.get('builder')}, {'; '.join(basis)})")
    if use_routes:
        txt = (f"element opened by its own pattern: {via} (HC0 {side.get('hc0_version')}, line "
               f"{float(L['line_mz']):.4f}, {side.get('builder')}, {'; '.join(basis)})")
    key = via or st
    T.record["opened"][key] = T.record["opened"].get(key, 0) + 1
    return Opened(els=els, min_c=int(neutral_counts.get("C", 0)), text=txt, set_text=st, route=route,
                  ion_hal=ion_hal, vk_sets=vk_sets, via_text=via), ""


#: the level columns a ladder step compares exactly (by design, L1 changes no S or Si row); element_opened is
#: compared as opened / not opened (its text names the route under hc0_routes=on, the set alone under the /2 logic)
LADDER_COLUMNS = ("evidence_level", "competitors_left")


def ladder_s_si_changes(l0: pd.DataFrame, l1: pd.DataFrame, columns=LADDER_COLUMNS) -> pd.DataFrame:
    """The rows of ladder step ``l0`` whose committed neutral carries S or Si and that differ in ``l1`` (keyed by
    (neutral_formula, adduct); a row absent from l1 is listed as 'row missing'): neutral_formula, adduct, columns
    (';'-joined names of what differs: ``columns`` exactly, element_opened as opened / not opened). By design,
    the step L0 -> L1 (the routes on) changes none. Empty when none changed."""
    from peaky.chem import chemistry as C
    cols = [c for c in columns if c in l0.columns and c in l1.columns]
    eo = "element_opened" in l0.columns and "element_opened" in l1.columns

    def recs(df):
        out = df[cols].astype(str).to_dict("records")
        if eo:
            for r, v in zip(out, df["element_opened"]):
                r["element_opened"] = str(bool(str(v) not in ("", "nan", "None")))
        return out

    names = cols + (["element_opened"] if eo else [])
    right = {(str(n), str(a)): r for n, a, r in zip(l1["neutral_formula"], l1["adduct"], recs(l1))}
    out = []
    for n, a, r in zip(l0["neutral_formula"].astype(str), l0["adduct"].astype(str), recs(l0)):
        try:
            cnt = C.parse_formula(n)
        except Exception:  # noqa: BLE001 -- an unreadable formula carries no element
            cnt = {}
        if not (cnt.get("S", 0) or cnt.get("Si", 0)):
            continue
        o = right.get((n, a))
        diff = "row missing" if o is None else ";".join(sorted(c for c in names if r[c] != o[c]))
        if diff:
            out.append(dict(neutral_formula=n, adduct=a, columns=diff))
    return pd.DataFrame(out, columns=["neutral_formula", "adduct", "columns"])
