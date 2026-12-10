"""Element opening for ONE row by its own isotope pattern (design v4 7.2-7.5, user decision 4 of 2026-11-22).

An element (Cl, Br, S, Si) counts as plausible for one row only when that ion's own isotope pattern is measured and
separable: the run's HC0 whole-cluster verdict table says so. The level reads the table if the run has one, else
nothing opens. It imports nothing from the halogen build: this module defines the input interface.

Interface ``hc0-level/2`` (v5 clauses; the writer is the halogen lane's -- its field list is this docstring):

``tables/hc0_verdicts.json`` (the sidecar)
    interface ("hc0-level/2"), hc0_version, run_key (``peaky run-key`` of the run levelled), builder (in-run |
    retro), untestable_as_pass (bool: untestable hypotheses counted as passing), g6 (passed | failed | not run),
    row_level_ub95 {el: float}, target_null {trials, hits, ub95}, lines_carrying {el: int}
``tables/hc0_verdicts.csv`` (one row per HC0 line of THIS run)
    line_mz, n20, req_<el>, n_<el> (pinned count on the ion; blank = not pinned), child_of, lighter_sibling,
    testable6, p6, gate_verdict, null_req_<el>, is_target_b, hal_separable
``tables/hc0_row_evidence.csv`` (one row per merged row on a line that requires an element)
    line_mz, neutral_formula, adduct, own_pass, own_m2_testable, c_v, c_vi, usable (';'-joined elements)

Retro tables (stamped after the run with ``peaky run-key``) are the supported route: an in-run sidecar cannot carry
a key that ``run_identity`` reproduces on a legacy run. A sidecar whose run_key differs from the run's is an error.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import pandas as pd

__version__ = "1.0.0"

INTERFACE = "hc0-level/2"
FILES = ("hc0_verdicts.csv", "hc0_verdicts.json", "hc0_row_evidence.csv")
OPENABLE = ("Cl", "Br", "S", "Si")
ROW_UB95_MAX = 0.01
TARGET_UB95_MAX = 1e-3
TOL_PPM = 1.0


class HC0Error(ValueError):
    """A table that may not be read for this run (another run's key, an unknown interface)."""


@dataclass(frozen=True)
class Opened:
    """The element set opened for one row: ``els`` sorted (element, neutral count); ``min_c`` the row's neutral C;
    ``text`` the split_how clause; ``set_text`` e.g. 'Br2Cl2'."""
    els: tuple
    min_c: int
    text: str
    set_text: str


def _b(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _n(v):
    try:
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


class Table:
    """One run's HC0 tables (verdicts, sidecar, row evidence) and the run-level refusal, if any."""

    def __init__(self, directory: str, run_key: str | None):
        with open(os.path.join(directory, "hc0_verdicts.json")) as fh:
            self.side = json.load(fh)
        if self.side.get("interface") != INTERFACE:
            raise HC0Error(f"HC0 sidecar interface {self.side.get('interface')!r} is not {INTERFACE}")
        if run_key is None:
            raise HC0Error("run has no identity: an HC0 table cannot be keyed to it")
        if self.side.get("run_key") != run_key:
            raise HC0Error(f"HC0 table of another run (sidecar run_key {self.side.get('run_key')}, run {run_key})")
        self.dir = directory
        self.lines = pd.read_csv(os.path.join(directory, "hc0_verdicts.csv"), dtype=str, keep_default_na=False)
        rp = os.path.join(directory, "hc0_row_evidence.csv")
        try:
            self.rows = pd.read_csv(rp, dtype=str, keep_default_na=False) if os.path.isfile(rp) else pd.DataFrame()
        except pd.errors.EmptyDataError:
            self.rows = pd.DataFrame()
        self.line_mz = pd.to_numeric(self.lines.get("line_mz", pd.Series(dtype=str)), errors="coerce").to_numpy()
        self.refused = ""
        if not self.side.get("untestable_as_pass"):
            self.refused = "untestable_as_pass"
        self.record = {"version": self.side.get("hc0_version"), "builder": self.side.get("builder"),
                       "g6": self.side.get("g6"), "refused": self.refused, "opened": {}}

    def refusal(self, g6_mode: str = "require") -> str:
        if self.refused:
            return self.refused
        if g6_mode != "ignore" and self.side.get("g6") != "passed":
            return "g6"
        return ""


def load(run_dir: str | None, run_key: str | None, *, table_dir: str | None = None):
    """The run's HC0 Table (``table_dir``, else run_dir/tables) or None when it has none."""
    d = table_dir or (os.path.join(run_dir, "tables") if run_dir else None)
    if not d or not os.path.isfile(os.path.join(d, "hc0_verdicts.json")):
        return None
    return Table(d, run_key)


def supply(adduct: str, el: str) -> int:
    from peaky.assignment.levels import space as SP
    return int(SP.reagent_supply([adduct], el) or 0)


def open_row(T: Table | None, *, mz: float, neutral: str, adduct: str, ion_counts: dict, neutral_counts: dict,
             g6_mode: str = "require") -> tuple[Opened | None, str]:
    """(Opened | None, tag) for one row whose unopened split found its committed neutral not plausible (rules 0-13
    of design v4 7.3; rule 0, the identity, is Table's)."""
    if T is None:
        return None, "no HC0 record"
    ref = T.refusal(g6_mode)
    if ref:
        return None, f"HC0 table refused ({ref}): nothing opens"
    if not len(T.lines) or mz != mz:
        return None, "no HC0 line"
    tol = max(TOL_PPM * 1e-6 * mz, 0.0)
    near = [i for i, x in enumerate(T.line_mz) if x == x and abs(x - mz) <= tol]
    if len(near) != 1:
        return None, ("no HC0 line at the ion" if not near else "two or more HC0 lines in the window: no opening")
    L = T.lines.iloc[near[0]]
    if (_n(L.get("n20")) or 0) < 5:
        return None, "HC0 line below 5 spectra at S/N >= 20"
    if str(L.get("child_of", "")).strip() or _b(L.get("lighter_sibling", "")):
        return None, "HC0 line is a child or has a lighter sibling (M0 clause)"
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
    side, opened, basis = T.side, [], []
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
        if el == "Br":
            if not _b(L.get("is_target_b")):
                return None, (f"Br opening held: row-level null ub95 {(side.get('row_level_ub95') or {}).get('Br')} > "
                              f"{ROW_UB95_MAX} (not a whole-cluster target)")
            tn = side.get("target_null") or {}
            if int(tn.get("hits", 1)) != 0 or float(tn.get("ub95", 1.0)) > TARGET_UB95_MAX:
                return None, "Br target null not clean"
            basis.append("Br: target null 0/" + str(tn.get("trials")))
        else:
            ub = float((side.get("row_level_ub95") or {}).get(el, 1.0))
            if ub > ROW_UB95_MAX:
                return None, f"{el} row-level null ub95 {ub} > {ROW_UB95_MAX}"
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
    txt = (f"element opened by its own pattern: {st} (HC0 {side.get('hc0_version')}, line "
           f"{float(L['line_mz']):.4f}, {side.get('builder')}, {'; '.join(basis)})")
    T.record["opened"][st] = T.record["opened"].get(st, 0) + 1
    return Opened(els=els, min_c=int(neutral_counts.get("C", 0)), text=txt, set_text=st), ""
