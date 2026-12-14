"""Step 1 of the evidence scale (the ion formula): every pair's competitors
and their isotope evidence (pass A), and the per-pair fact columns and
competitor rows the decision reads (pass B).

Pass A (`q1_pass`), per pair:

- `build_candidates`: the committed reading and its competitors -- every ion
  the run's space proposes inside the calibrated window, probed at the pooled
  m/z in the run window AND at each file's m/z in that file's window (the
  union; a competitor's ppm is reported at the pooled m/z), plus the engine's
  alternatives (a TIED alternative always; an untied one inside the run's or
  its file's window). The committed ion itself and any reading with the same
  element counts (the same ion read another way) are not competitors. A
  committed neutral the space cannot produce through any channel is
  enumerated in the space widened to admit its class (D5); when no widening
  admits it, nothing can be enumerated (``enum_ok`` False). Where the run
  opened a family without real evidence, or the level space drops a
  cross-family mixture (D4), the ions only the SHADOW space (every opened
  family, with mixtures: ``ctx.space_shadow``) proposes -- and an engine
  alternative only it admits -- are kept on the committed reading as
  ``uncounted``: listed in the record, never a competitor. A committed
  neutral the level space does not admit (a curated one judged by its
  heteroatoms) is levelled in the shadow, as before (`space.space_of`).
- `lines.q1_isotopes` on the committed reading, every competitor and every
  uncounted reading (tests (a), (b), (c), (k); the matched elements),
  `lines.isoline_competitors`. A committed neutral carrying a heteroatom
  (S, P, Si, F, Cl, Br, I) none of its own in-band lines confirms (a line of
  an element its adduct adds is no own line) takes no competitor away: its
  uncounted readings count (`unconfirmed_heteroatoms`;
  D4 -- an Si2 reading whose silicon nothing confirms is no better evidenced
  than the fluorine reading beside it).
- The alias rule (`alias_rule`): a competitor is an ION. One ion met as
  several readings of the same element counts (a nitrate cluster X [M+NO3]-
  and its covalent reading X+HNO3 [M-H]-) is one competitor, named by the
  reading that sorts first; the tests that read the ion alone (a), (b), (c)
  hold for every reading, and the test that reads the adduct, (k) the label
  twin, is run on each reading. The ion is excluded only when EVERY reading is
  excluded: a test that rules out one reading says nothing about the other,
  and the ion stays a rival while one reading stands. The rule can only keep a
  competitor (`alias_readings` records each reading's outcome).

Pass B (`pass_b`): the competitor rows (excluded by isotopes, or left; the
isotope-line competitors appended) and the fact columns (committed reading
contradicted / matched, no_comp_info, the space notes, the committed reading's
plausibility as its own decomposition, its per-file window z ...).

The reference's joint (route) exclusion of competitors is NOT ported: the
scale counts a route-excluded competitor as left, so it never changed a level
(``n_excl_routes`` is always 0).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np
import pandas as pd

from peaky.assignment.levels import context as CX
from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import space as SP
from peaky.assignment.levels.context import FileArr, pairs_from_files, parse_alts  # noqa: F401 -- re-exported
from peaky.chem import chemistry as C

__version__ = "0.7.7"  # 0.7.7: the single-spectrum form of (a) (lines.single_spectrum_a, switch PEAKY_ISO_SINGLE): a competitor's a1 excludes it ('iso(a), single-spectrum form'), its stay1 joins the why it stays, the committed reading's a1 (lowering sub-option only) joins committed_reasons; off: nothing moves; 0.7.6: the alias rule (alias_rule): a competitor ion met as several readings of the same element counts is excluded only when every reading is excluded (the label twin, which reads the adduct, is run on each reading); COMP_COLUMNS += alias_readings (each reading and its outcome; '' for an ion met as one reading); 0.7.5: PASS_B_INTERNAL (committed_halo_lines, in memory only); 0.7.4: the engine alternatives are read in one fixed order (alt_order: formula, adduct, file id), so an ion met as two alias readings takes the name of the one that sorts first and its kind is the same in every file order; counted competitors with equal sort keys are ordered by ion key; 0.7.3: an uncounted (shadow-only) engine reading writes its ppm and ppm_file by the 0.7.2 rule, and the uncounted readings are ordered by that ppm then by ion key (neither depends on the files' order); an uncounted row's kind is its source (mass / alt / tie, as a counted competitor's), no longer always 'mass'; 0.7.2: an alt / tie competitor writes the ppm of the score file's own alternative whenever it is tied or in window, else of the first tied or in-window alternative in the file whose id sorts first (ppm and ppm_file never depend on the files' order); 0.7.1: equal best ion_score in several files: an alt / tie competitor writes the ppm of the score file's own alternative (tied or in window), so ppm and ppm_file do not depend on the files' order; 0.7.0: PASS_B_COLUMNS += committed_tested_lines (the committed reading's lines testable in >= nmin files); COMP_COLUMNS += ion_score, ion_score_file, ppm_file (the engine's best ion_score of a competitor over the pair's per-file alternatives and that alternative's file; the file of the alternative whose ppm an alt / tie competitor writes; None / '' for a mass-only or isoline reading; two files with the same best ion_score: the file whose id sorts first); 0.6.0: committed_c13_c_range (the carbon range the stamped-series 13C reading admits); 0.5.0: committed_c13_c_resolved (the stamped-series 13C fact excludes +-2 C?); 0.4.0: c13_band_source (own / fixed: the fixed-band fallback)
# 0.3.0: committed_c13_test (the 13C gate); 0.2.0: no_comp_why, committed_tests, committed_test_notes (the 5b reason fields read them)
# 0.1.0: per-file probes, alternatives, the committed z and the candidate order on the carried windows

K_SIGMA = CX.K_SIGMA          # the calibrated half-window, in sigma
ANCHOR_SHIFT_MIN_DA = 0.3     # the committed peak is not the mono line when it sits >= 0.3 Da from it
NO_KEY_ORDER = 9              # competitors without a finite ppm sort after |ppm - mu| (the reference's literal)
STAY_PARTS = 3                # "why it stays": the first three line records
OFFWIN_Z = 3.0                # the committed reading's own median per-file |z| > 3: "off its own window"
OFFWIN_E_MAX_PPM = 50.0       # a per-file error beyond 50 ppm from the mono ion is read from the row's ppm_error
NO_ENUM_NOTE = "committed neutral outside the enumerable space (no widening admits it)"
NO_ION_OUTSIDE = "its adduct has no ion composition"
#: D4: a competitor row the shadow space proposes and the level space does not (status; never left, never counted)
UNCOUNTED = "uncounted"
UNCOUNTED_WHY = "element family not open on evidence (or a cross-family mixture)"


def _ev():
    from peaky.assignment import evidence as EV
    return EV


# ---------------------------------------------------------------------------
# pass A
# ---------------------------------------------------------------------------
def build_candidates(ctx, pair: dict, want_alts: bool = True):
    """The committed reading (``cands[0]``) and its competitors, each with its
    predicted lines. Returns (cands, n engine alternatives added, the committed
    neutral's space reason (``outside``), n ties with the same ion)."""
    n, a = pair["key"]
    # D4: a committed neutral the level space does not admit is levelled in the shadow, as before (no uncounted list)
    sp = SP.space_of(ctx, n)
    shadow = getattr(ctx, "space_shadow", None) if sp is ctx.space else None
    mz = pair["mz"]
    counts0 = SP.ion_counts_of(n, a, pair.get("ion"))
    try:
        mono = C.ion_mz(n, a)
        ashift = mz - mono
    except Exception:  # noqa: BLE001
        ashift = 0.0
    if abs(ashift) < ANCHOR_SHIFT_MIN_DA:
        ashift = 0.0
    fw = ctx.fwhm(mz)
    ion_key0 = sp.canon(n, a)
    if ion_key0 is None and counts0:
        # an adduct the canonical key cannot read (a decoy's wrong adduct): the key from the ion counts, ^N folded
        fold = Counter()
        for el, v in counts0.items():
            fold["N" if el == "^N" else el] += v
        ion_key0 = "".join(f"{el}{fold[el]}" for el in sorted(fold))
    committed = dict(name=f"{n} {a}", neutral=n, adduct=a, counts=counts0, kind="committed",
                     ion_key=ion_key0, ppm=pair.get("ppm", np.nan),
                     lines=ctx.lines(counts0, fw, ashift) if counts0 else [])
    # a TOF: the axis's window at mz, widened by the pair's own position uncertainty (context.pair_window)
    mu, sg = ctx.pair_window(mz, pair.get("obs", ()), pair.get("ts_mz")) if hasattr(ctx, "pair_window") \
        else ctx.run_window
    lo, hi = mu - K_SIGMA * sg, mu + K_SIGMA * sg
    tof = getattr(ctx, "tof_axis", None) is not None
    chans = list(ctx.channels) + ([a] if a in C.ADDUCT_SHIFTS and a not in ctx.channels else [])
    # D5: a committed ion the space cannot produce through ANY channel would read 'unique by mass' vacuously (the
    # filter that dropped it also drops its same-class competitors): enumerate in the space widened to admit it
    relax_note = ""
    reachable = (a in chans and a in C.ADDUCT_SHIFTS and sp.space_reason(n) is None) or any(
        d["ok"] for d in ctx.decompositions(counts0, n, a, adducts=[x for x in chans if x not in SP.ION_ONLY] + [a]))
    if ion_key0 is not None and counts0 and not reachable:
        rs = sp.relaxed(n)
        if rs is not None:
            sp_enum, relax_note = rs, rs.relaxed_note
        else:
            sp_enum, relax_note = None, NO_ENUM_NOTE
    else:
        sp_enum = sp
    # the pooled m/z in the run window, plus every file's m/z in that file's window; the competitors are the union
    found = {}
    win_src = {}
    probes = []
    # the alias rule: every reading an ion was met as (the enumeration's reading, every engine alternative of it)
    readings: dict = {}
    if sp_enum is not None:
        probes = [(mz, lo, hi, "run")] if np.isfinite(mz) else []
        for o in ([] if tof else pair.get("obs", [])):     # a TOF peak's per-file position wanders: pooled only
            mu_f, sg_f = _file_window(ctx, o["sid"], o["mz"])
            probes.append((o["mz"], mu_f - K_SIGMA * sg_f, mu_f + K_SIGMA * sg_f, o["sid"]))
        for pmz, plo, phi, src in probes:
            for ion, v in sp_enum.enumerate(pmz, plo, phi, chans).items():
                win_src.setdefault(ion, []).append(src)
                readings.setdefault(ion, set()).add((str(v[0]), str(v[1])))
                if ion not in found:
                    found[ion] = _at_pooled(v, mz)
    # D4: the shadow space (every opened family, with cross-family mixtures) proposes more: listed, never counted
    # (the level space admits the committed neutral here, so the shadow, a superset, does too)
    uncounted, unc_src = {}, {}
    if shadow is not None and sp_enum is not None:
        for pmz, plo, phi, src in probes:
            for ion, v in shadow.enumerate(pmz, plo, phi, chans).items():
                if ion in found or ion == committed["ion_key"]:
                    continue
                unc_src.setdefault(ion, []).append(src)
                readings.setdefault(ion, set()).add((str(v[0]), str(v[1])))
                if ion not in uncounted:
                    uncounted[ion] = tuple(_at_pooled(v, mz))[:3] + ("mass",)
    comps = {}
    for ion, (cn, ca, ppm) in found.items():
        if ion == committed["ion_key"]:
            continue
        comps[ion] = dict(neutral=cn, adduct=ca, ppm=ppm, src="mass", win=_win_text(win_src.get(ion, [])))
    n_alt_added = 0
    n_tie_same = 0
    obs_mz = {o["sid"]: o["mz"] for o in pair.get("obs", ())}
    # the engine's best ion_score of an ion over the pair's per-file alternatives, with its file: (score, sid).
    # The competitor rows write it with its file (ion_score_file) and, for an 'alt' / 'tie' competitor, the file of
    # the alternative whose ppm they write (ppm_file; a mass reading's ppm is at the pooled m/z: no file)
    best = {}       # {ion: (the best ion_score, its file, that alternative's ppm when tied or in window, else None)}
    seen = {}       # {ion: {file: the ppm of its first tied or in-window alternative in that file}}
    if want_alts:
        # the alternatives are read in ONE fixed order (`alt_order`: formula, adduct, file id), not the order the files
        # met them: an ion met as two alias readings (a cluster and its covalent reading) takes the name of the one
        # that sorts first, and its kind ('alt' / 'tie' / '+tie' ...) is the same in every file order
        for item in sorted(pair["alts"], key=alt_order):
            alt, tied = item[0], item[1]
            asid = item[2] if len(item) > 2 else None
            ion = sp.canon(alt["formula"], alt["adduct"])
            if ion is None or ion == committed["ion_key"]:
                if tied and ion is not None:
                    n_tie_same += 1   # a tie with the SAME ion is a split tie, not a competitor
                continue
            readings.setdefault(ion, set()).add((str(alt["formula"]), str(alt["adduct"])))
            ppm = float(alt.get("ppm", np.nan))
            mu_f, sg_f = _file_window(ctx, asid, obs_mz.get(asid, mz)) if (asid and not tof) else (mu, sg)
            inwin = np.isfinite(ppm) and ((lo <= ppm <= hi) or (mu_f - K_SIGMA * sg_f <= ppm <= mu_f + K_SIGMA * sg_f))
            sc = _score(alt)
            # equal scores in two files: the file whose id sorts first (a stable key, not the files' order)
            if sc is not None and (ion not in best or sc > best[ion][0]
                                   or (sc == best[ion][0] and str(asid or "") < str(best[ion][1] or ""))):
                best[ion] = (sc, asid, ppm if (tied or inwin) else None)
            if tied or inwin:
                seen.setdefault(ion, {}).setdefault(asid, ppm)
            if ion in comps:
                if tied:
                    comps[ion]["src"] += "+tie"
                continue
            if (tied or inwin) and shadow is not None \
                    and (sp_enum or sp).space_reason(str(alt["formula"])) is not None \
                    and shadow.space_reason(str(alt["formula"])) is None:
                # D4: the engine's reading needs a family the level space (as enumerated for this pair: D5-widened
                # when the committed neutral needed it) does not open, or a cross-family mixture
                if ion not in uncounted:
                    uncounted[ion] = (str(alt["formula"]), str(alt["adduct"]), ppm, "tie" if tied else "alt")
                elif tied:            # as a counted competitor's src (one '+tie' per tied file)
                    uncounted[ion] = uncounted[ion][:3] + (uncounted[ion][3] + "+tie",)
                continue
            if tied or inwin:
                comps[ion] = dict(neutral=str(alt["formula"]), adduct=str(alt["adduct"]), ppm=ppm,
                                  src="tie" if tied else "alt", pfile=asid)
                n_alt_added += 1
    # an alt / tie competitor writes the ppm of the score file's own (best-scoring) alternative whenever that one is
    # tied or in window, else of the first tied or in-window alternative in the file whose id sorts first: its ppm
    # and ppm_file never depend on the files' order. An uncounted engine reading ('alt' / 'tie') follows the
    # same rule; an uncounted mass reading keeps its ppm at the pooled m/z (no file)
    def _ppm_of(ion):
        files = seen.get(ion, {})
        if not files:
            return None
        b = best.get(ion)
        if b is not None and b[2] is not None:
            return b[2], b[1]
        first = min(files, key=lambda f: str(f or ""))
        return files[first], first

    for ion, v in comps.items():
        pf = _ppm_of(ion) if "pfile" in v else None
        if pf is not None:
            v["ppm"], v["pfile"] = pf
    for ion, u in list(uncounted.items()):
        pf = _ppm_of(ion) if not u[3].startswith("mass") else None
        uncounted[ion] = (u[0], u[1], pf[0] if pf else u[2], u[3], pf[1] if pf else None)
    cands = [committed]
    # ordered by |ppm - centre|, equal keys (two readings without a ppm, or at centre +x and -x) by the ion key
    for ion, v in sorted(comps.items(), key=lambda kv: (
            abs(kv[1]["ppm"] - mu) if np.isfinite(kv[1]["ppm"]) else NO_KEY_ORDER, str(kv[0]))):
        cnt = SP.ion_counts_of(v["neutral"], v["adduct"])
        if cnt and cnt == counts0:
            # the SAME ion read another way (a labelled atom the canonical key folds): a split question
            if "tie" in v["src"]:
                n_tie_same += 1
            continue
        sf = best.get(ion, (None, None))
        cands.append(dict(name=f"{v['neutral']} {v['adduct']}", neutral=v["neutral"], adduct=v["adduct"], counts=cnt,
                          kind=v["src"], ion_key=ion, ppm=v["ppm"], win=v.get("win", ""),
                          score=sf[0], score_file=str(sf[1] or "") if sf[0] is not None else "",
                          ppm_file=str(v.get("pfile") or ""), aliases=_aliases(readings, ion, v, cnt),
                          lines=ctx.lines(cnt, fw, 0.0) if cnt else []))
    outside = sp.space_reason(n) if committed["ion_key"] is not None else NO_ION_OUTSIDE
    committed["relax_note"] = relax_note
    committed["enum_ok"] = sp_enum is not None
    unc = []
    # ordered by |ppm - centre|, equal keys by the ion key (not by the order the files met them)
    for ion, (cn, ca, ppm, src, pfile) in sorted(uncounted.items(), key=lambda kv: (
            abs(kv[1][2] - mu) if np.isfinite(kv[1][2]) else NO_KEY_ORDER, str(kv[0]))):
        if ion in comps:
            continue
        cnt = SP.ion_counts_of(cn, ca)
        if cnt and cnt == counts0:
            continue
        unc.append(dict(name=f"{cn} {ca}", neutral=cn, adduct=ca, counts=cnt, kind=UNCOUNTED, ion_key=ion, ppm=ppm,
                        src=src, ppm_file=str(pfile or ""), win=_win_text(unc_src.get(ion, [])),
                        aliases=_aliases(readings, ion, dict(neutral=cn, adduct=ca), cnt),
                        lines=ctx.lines(cnt, fw, 0.0) if cnt else []))
    # the uncounted readings: still a hypothesis whose in-band line can refute another reading (test (b)),
    # never a competitor -- unless the committed reading's own heteroatom is unconfirmed (q1_pass)
    committed["uncounted"] = unc
    return cands, n_alt_added, outside, n_tie_same


def alt_order(item) -> tuple:
    """The fixed order pass A reads a pair's engine alternatives in: (formula, adduct, file id, untied first, ppm).
    An ion met as several alias readings is named by the one that sorts first, whatever the files' order."""
    alt, tied = item[0], item[1]
    asid = item[2] if len(item) > 2 else None
    try:
        p = float(alt.get("ppm", np.nan))
    except (TypeError, ValueError):
        p = np.nan
    return (str(alt.get("formula", "")), str(alt.get("adduct", "")), str(asid or ""), bool(tied),
            p if np.isfinite(p) else np.inf)


#: the alias rule's per-reading outcomes, as `alias_readings` writes them ('<reading>: <outcome>', ' | '-joined)
ALIAS_STANDS = "stands"
ALIAS_EXCLUDED = "excluded"
ALIAS_SEP = " | "


def _aliases(readings: dict, ion, named: dict, counts: dict) -> list:
    """The OTHER readings ``ion`` was met as, with the named reading's element counts (one ion formula read two ways,
    e.g. X [M+NO3]- and X+HNO3 [M-H]-), sorted; a reading with other counts (a labelled atom the key folds) is none."""
    me = (str(named["neutral"]), str(named["adduct"]))
    out = []
    for r in sorted(readings.get(ion, ())):
        if r != me and counts and SP.ion_counts_of(*r) == counts:
            out.append(r)
    return out


def alias_rule(ctx, pair: dict, c: dict, nmin: int) -> None:
    """The alias rule on one competitor ``c`` (after `lines.q1_isotopes`), in place. A competitor is an ION: it is
    excluded only when EVERY reading it was met as is excluded. The tests that read the ion alone -- (a), (b), (c):
    its lines and its carbon -- hold for every reading of the same element counts; the label twin (k) reads the
    adduct as well and is run on each reading. When the named reading's twin excludes it and another reading stands,
    the competitor is kept: its ``k`` moves to ``k_alias`` and ``alias_kept`` names the reading that keeps it.
    ``alias_readings`` = '<reading>: stands | <reading>: excluded (label twin)' ('' for an ion met as one reading)."""
    al = c.get("aliases") or []
    c["alias_readings"], c["alias_kept"], c["k_alias"] = "", "", ""
    if not al:
        return
    shared = bool(c.get("a") or c.get("b") or c.get("c") or c.get("a1"))
    out = [(c["name"], c.get("k") or "")]
    for n2, a2 in al:
        k2 = LN.twin_test(ctx, pair, dict(counts=c["counts"], neutral=n2, adduct=a2), nmin) if pair.get("obs") else ""
        out.append((f"{n2} {a2}", k2))
    parts = []
    for name, k in out:
        parts.append(f"{name}: {ALIAS_EXCLUDED}" if shared else
                     f"{name}: {ALIAS_EXCLUDED} (label twin)" if k else f"{name}: {ALIAS_STANDS}")
    c["alias_readings"] = ALIAS_SEP.join(parts)
    if shared or not c.get("k"):
        return
    keep = [name for name, k in out[1:] if not k]
    if keep:
        c["k_alias"], c["k"] = c["k"], ""
        c["alias_kept"] = keep[0]
        c["contradicted"] = bool(c.get("a") or c.get("b") or c.get("c") or c.get("k") or c.get("a1"))


def _score(alt) -> float | None:
    """An engine alternative's ion_score, None when it has none or it is not finite."""
    try:
        v = float(alt.get("ion_score"))
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _file_window(ctx, sid, mz):
    """File ``sid``'s window at its m/z (context.RunContext.file_window: its centre carried by an Orbitrap lock
    model's edge carry where the scorer carried that line); a context without it reads ``windows`` as before."""
    if hasattr(ctx, "file_window"):
        return ctx.file_window(sid, mz)
    return ctx.windows.get(sid, ctx.run_window)


def _win_text(w) -> str:
    """Where an enumerated competitor was found: 'run', '<n> file windows' or both."""
    return ("run" if "run" in w else "") + (
        f"{'+' if 'run' in w else ''}{sum(1 for x in w if x != 'run')} file windows"
        if any(x != "run" for x in w) else "")


def _at_pooled(v, mz):
    """An enumerated (neutral, adduct, ppm) with the error re-read at the POOLED
    m/z (comparable across files); as enumerated when the ion has no m/z."""
    try:
        th = C.ion_mz(v[0], v[1])
        return (v[0], v[1], (mz - th) / th * 1e6)
    except Exception:  # noqa: BLE001
        return v


def slim_q1(c: dict, nmin: int) -> dict:
    """A candidate's pass-A facts without its line / per-file records:
    ``has_testable`` and ``stay`` (why it stays: the first STAY_PARTS lines'
    in-band counts, or why they are untestable)."""
    out = {k: v for k, v in c.items() if k not in ("lines", "recs")}
    out["has_testable"] = bool(c.get("lines")) and any(L["testable"] for L in c["lines"])
    parts = []
    for r in c.get("recs", []):
        L = r["L"]
        if r["n_test"] < nmin:
            parts.append(f"{L['label']} {L['ratio']:.2g}x testable in {r['n_test']} files")
        else:
            parts.append(f"{L['label']} {L['ratio']:.2g}x ok in {r['n_ok']}+{r.get('n_occ', 0)}occ/{r['n_test']}")
    out["stay"] = "; ".join(parts[:STAY_PARTS]) if out["has_testable"] else "no testable isotope line"
    return out


def unconfirmed_heteroatoms(neutral, matched_els, adduct=None) -> frozenset:
    """D4: the committed neutral's heteroatoms (`space.heteroatoms`) none of
    its own in-band isotope lines confirms (``matched_els``, the lines in band
    in >= MATCH_FRAC of the testable files). A line of an element ``adduct``
    adds confirms nothing of the neutral's (`space.own_heteroatoms`, the rule
    a family's evidence reads): the 81Br line of a Br reading as [M+Br]- is
    there whatever the neutral carries. F, P and I have no minor line, so they
    are never confirmed."""
    return SP.heteroatoms(neutral) - (set(matched_els or ()) & SP.own_heteroatoms(neutral, adduct))


#: pass A in parallel: worker processes (``jobs`` > 1, or PEAKY_LEVEL_JOBS) fork off the built context and level
#: chunks of pairs (each pair's pass A reads only the context and its own pair); fewer pairs than this run serially
PAR_MIN_PAIRS = 2000
PAR_CHUNK = 200
_FORKED: dict = {}


def _q1_chunk(keys):
    pairs = _FORKED["pairs"]
    return _q1_serial(_FORKED["ctx"], {k: pairs[k] for k in keys}, _FORKED["nmin"])


def q1_jobs(jobs=None) -> int:
    """The worker count: ``jobs`` if given, else PEAKY_LEVEL_JOBS, else 1."""
    if jobs is None:
        try:
            jobs = int(os.environ.get("PEAKY_LEVEL_JOBS", "1"))
        except ValueError:
            jobs = 1
    return max(1, int(jobs))


def q1_pass(ctx, pairs: dict, nmin: int, *, progress=None, jobs=None) -> dict:
    """Pass A over every pair: {(n, a): dict(cands = [slim candidates,
    committed first], n_alt, outside, n_tie_same, isolines, iso_explained =
    sorted sids)}. A pair seen in no file gets no isotope tests and no isoline
    competitors. ``progress(i, n, seconds)`` is called every 500 pairs
    (serially) or after every chunk (in parallel). With ``jobs`` > 1 (`q1_jobs`)
    and >= PAR_MIN_PAIRS pairs, chunks of pairs run in forked workers; the result
    is the same dict, in the same order."""
    n_jobs = q1_jobs(jobs)
    if n_jobs <= 1 or len(pairs) < PAR_MIN_PAIRS or "fork" not in mp.get_all_start_methods():
        return _q1_serial(ctx, pairs, nmin, progress=progress)
    keys = list(pairs)
    chunks = [keys[i:i + PAR_CHUNK] for i in range(0, len(keys), PAR_CHUNK)]
    t0 = time.time()
    res: dict = {}
    _FORKED.update(ctx=ctx, pairs=pairs, nmin=nmin)
    try:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            done = 0
            for part in pool.imap(_q1_chunk, chunks):
                res.update(part)
                done += len(part)
                if progress is not None:
                    progress(done, len(keys), time.time() - t0)
    finally:
        _FORKED.clear()
    return {k: res[k] for k in keys}


def _q1_serial(ctx, pairs: dict, nmin: int, *, progress=None) -> dict:
    """`q1_pass` in this process."""
    t0 = time.time()
    res = {}
    for i, (k, pr) in enumerate(pairs.items()):
        cands, n_alt, outside, n_tie_same = build_candidates(ctx, pr)
        # D4: an uncounted reading vouches for its lines in test (b) exactly as it did as a competitor; it is
        # never one (kept on the committed reading as a name only)
        unc = cands[0].pop("uncounted", [])
        # the window centre the candidates are ordered by: the run's, or an Orbitrap's carried centre (lockreach)
        mu = ctx.window_at(pr["mz"])[0] if getattr(ctx, "lock_reach", None) is not None else ctx.run_window[0]
        by_ppm = (lambda c: abs(c["ppm"] - mu) if np.isfinite(c["ppm"]) else NO_KEY_ORDER)
        if pr["obs"]:
            LN.q1_isotopes(ctx, pr, cands[:1] + sorted(cands[1:] + unc, key=by_ppm), nmin)
        else:
            for c in cands + unc:
                c.update(recs=[], a=[], b=[], c="", c_agree="", k="", matched_els=set(), matched_labels=[],
                         tested_labels=[], contradicted=False, c13_test="", c13_band_source="", c13_c_resolved=None,
                         c13_c_range="")
        if unc and unconfirmed_heteroatoms(pr["key"][0], cands[0]["matched_els"], pr["key"][1]):
            # D4: a committed reading whose own heteroatom (S, P, Si, F, Cl, Br, I) no own in-band line confirms
            # takes no competitor away -- its family is no better evidenced than theirs: the readings only the
            # shadow space proposes count, as before (tested above with the rest)
            cands = cands[:1] + sorted(cands[1:] + [dict(u, kind=u["src"]) for u in unc], key=by_ppm)
            n_alt += sum(1 for u in unc if not u["src"].startswith("mass"))
            unc = []
        for c in cands[1:]:
            # a competitor is an ion: excluded only when every reading it was met as is excluded (`alias_rule`)
            alias_rule(ctx, pr, c, nmin)
        cands[0]["uncounted"] = [dict(name=u["name"], neutral=u["neutral"], adduct=u["adduct"], ppm=u["ppm"],
                                      src=u["src"], ppm_file=u.get("ppm_file", ""))
                                 for u in unc]
        isol, iso_expl = LN.isoline_competitors(ctx, pr, nmin) if pr["obs"] else ([], set())
        res[k] = dict(cands=[slim_q1(c, nmin) for c in cands], n_alt=n_alt, outside=outside, n_tie_same=n_tie_same,
                      isolines=isol, iso_explained=sorted(iso_expl))
        if progress is not None and (i + 1) % 500 == 0:
            progress(i + 1, len(pairs), time.time() - t0)
    return res


def skip_m0_of(q1: dict) -> frozenset:
    """{(sid, neutral, adduct)}: the M0s some committed reading's isotope line explains (no route from them)."""
    return frozenset((sid, k[0], k[1]) for k, v in q1.items() for sid in v.get("iso_explained", ()))


# ---------------------------------------------------------------------------
# pass B
# ---------------------------------------------------------------------------
COMP_COLUMNS = ("neutral_formula", "adduct", "competitor", "kind", "ppm", "status", "how", "why", "window",
                "comp_neutral", "comp_adduct", "ion_score", "ion_score_file", "ppm_file", "alias_readings")
#: pass B's per-pair columns (in order; a source with no pair gives an empty frame with them)
PASS_B_COLUMNS = ("neutral_formula", "adduct", "n_files_obs", "committed_contradicted", "committed_reasons",
                  "committed_matched", "committed_matched_lines", "committed_c13", "strong_isotope", "n_competitors",
                  "n_comp_mass", "n_comp_mass_engine", "n_comp_alt", "n_excl_iso", "n_excl_routes", "n_left",
                  "competitors_left", "competitors_excluded", "n_decomp_plausible", "committed_plausible",
                  "plaus_decomps", "outside_space", "space_note", "n_tie_same", "committed_z_med",
                  "committed_files_off_window", "off_own_window", "n_comp_isoline", "n_isoline_left",
                  "iso_explained_files", "n_comp_file_window_only", "no_comp_info", "ion_only_reading", "lead_fact",
                  "no_comp_why", "committed_tests", "committed_test_notes", "committed_c13_test", "c13_band_source",
                  "committed_c13_c_resolved", "committed_c13_c_range", "committed_tested_lines")
#: pass B's in-memory columns -- on the decision's frame (S.P), never written to a table (source.level_source drops
#: them): committed_halo_lines, the committed ion's merged 81Br / 37Cl lines judged on their merged heights
#: (lines.halo_joint; '' where pass A wrote none), read by the Br own-line opening (split.own_line_open)
PASS_B_INTERNAL = ("committed_halo_lines",)
#: why nothing could be enumerated (`no_comp_why`, the three causes behind `no_comp_info`): why_code tokens
#: (levels.vocab group 4) -- the adduct gives no ion composition, the ion has no element counts, or the committed
#: neutral lies outside the enumerable space (no widening admits it)
NO_COMP_NO_ION, NO_COMP_NO_COUNTS, NO_COMP_OUTSIDE = "nothing_enumerable", "no_counts", "outside_enumerable_space"
#: the committed reading's own-line tests (levels/lines.py) in the order `committed_tests` lists them
OWN_LINE_TESTS = ("a", "b", "c")


def _tri(v):
    """True / False, or '' for None (no M10 13C fact to judge)."""
    return "" if v is None else bool(v)


def no_comp_why(com: dict) -> str:
    """The first cause that holds of a committed reading's empty enumeration ('' when it enumerates)."""
    if com.get("ion_key") is None:
        return NO_COMP_NO_ION
    if not com.get("counts"):
        return NO_COMP_NO_COUNTS
    if not com.get("enum_ok", True):
        return NO_COMP_OUTSIDE
    return ""


def own_line_failures(com: dict) -> tuple[str, str]:
    """('a|c', 'note a || note c'): the own-line tests that contradict the committed reading and their notes, in
    OWN_LINE_TESTS order (test a / b list several reasons, '; '-joined)."""
    tests, notes = [], []
    for t in OWN_LINE_TESTS:
        # test a: the nmin-file form and its single-spectrum form (a1; only with the lowering sub-option)
        v = (list(com.get("a") or []) + list(com.get("a1") or [])) if t == "a" and com.get("a1") else com.get(t)
        if not v:
            continue
        tests.append(t)
        notes.append("; ".join(v) if isinstance(v, (list, tuple)) else str(v))
    return "|".join(tests), " || ".join(notes)


def _committed_z(ctx, pr: dict, n: str, a: str) -> list:
    """The committed reading's per-file error (vs its mono ion; the row's
    ppm_error when that is not finite or >= OFFWIN_E_MAX_PPM) in units of the
    file's window: (e - mu_f) / sigma_f."""
    zs = []
    try:
        th = C.ion_mz(n, a)
    except Exception:  # noqa: BLE001
        th = np.nan
    for o in pr["obs"]:
        e = (o["mz"] - th) / th * 1e6 if np.isfinite(th) else np.nan
        if not (np.isfinite(e) and abs(e) < OFFWIN_E_MAX_PPM):
            e = o.get("ppm", np.nan)
        mu_f, sg_f = ctx.window_at(th) if getattr(ctx, "tof_axis", None) is not None \
            else _file_window(ctx, o["sid"], o["mz"])
        if np.isfinite(e) and sg_f > 0:
            zs.append((e - mu_f) / sg_f)
    return zs


def pass_b(ctx, facts: pd.DataFrame, pairs: dict, q1: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The per-pair step-1 facts and the competitor rows, from pass A.

    ``facts`` = the pair table (neutral_formula, adduct + the B-series facts
    ``ion_only`` and ``lead``); ``pairs`` = `pairs_from_files`; ``q1`` =
    `q1_pass`. Returns (one row per pair, in ``facts`` order; the competitor
    rows: COMP_COLUMNS, status 'excluded' (how 'isotopes') | 'left' |
    'uncounted' (D4: only the shadow space proposes it; no level effect))."""
    truthy = _ev().truthy
    F = {(str(r.neutral_formula), str(r.adduct)): r
         for r in facts[["neutral_formula", "adduct", "ion_only", "lead"]].itertuples(index=False)}
    engine_ch = set(ctx.engine_channels)
    rows = []
    comp_out = []
    for k, pr in pairs.items():
        f = F[(str(k[0]), str(k[1]))]
        n, a = k
        v = q1[k]
        cands = v["cands"]
        com = cands[0]
        ion_only = bool(truthy(f.ion_only)) or a in SP.ION_ONLY
        comp_rows = []
        for c in cands[1:]:
            why = []
            if c["a"]:
                why.append("iso(a): " + "; ".join(c["a"]))
            if c.get("a1"):
                why.append("iso(a): " + "; ".join(c["a1"]))
            if c["b"]:
                why.append("iso(b): " + "; ".join(c["b"]))
            if c["c"]:
                why.append("iso(c): " + c["c"])
            if c.get("k"):
                why.append("label twin: " + c["k"])
            stay = c.get("stay", "")
            if not why and c.get("stay1"):
                stay = (f"{stay}; " if stay else "") + "; ".join(c["stay1"])
            if not why and c.get("alias_kept"):
                # the alias rule: the named reading's label twin excludes it, another reading of the ion stands
                stay = (f"{stay}; " if stay else "") + (f"the ion stays as {c['alias_kept']} (the label twin "
                                                        f"excludes {c['name']} only: {c.get('k_alias', '')})")
            comp_rows.append(dict(name=c["name"], kind=c["kind"], ppm=c["ppm"], adduct=c["adduct"],
                                  excluded=bool(why), how="isotopes" if why else "",
                                  why=" | ".join(why) if why else stay,
                                  alias=c.get("alias_readings", "") or "",
                                  win=c.get("win", ""), neutral=c.get("neutral", ""), score=c.get("score"),
                                  score_file=c.get("score_file", ""), ppm_file=c.get("ppm_file", "")))
        for c in v.get("isolines", []):
            # 'this peak is line L of committed reading P': no neutral of its own (never series-testable)
            comp_rows.append(dict(name=c["name"], kind="isoline", ppm=c["ppm"], adduct=c["adduct"],
                                  excluded=c["excluded"], how="isotopes" if c["excluded"] else "", why=c["why"],
                                  win="", neutral="", score=None, score_file="", ppm_file="", alias=""))
        left = [c for c in comp_rows if not c["excluded"]]
        n_iso = sum(1 for c in comp_rows if c["excluded"])
        committed_bad = com["contradicted"]
        enum_ok = com.get("enum_ok", True)
        no_comp_info = com["ion_key"] is None or not com["counts"] or not enum_ok
        tests_failed, test_notes = own_line_failures(com)
        decs = ctx.decompositions(com["counts"], n, a) if com["counts"] else []
        plaus = [d for d in decs if d["ok"]]
        self_ok = any(d["adduct"] == a and d["neutral"] and SP.same_formula(d["neutral"], n) and d["ok"]
                      for d in decs)
        zs = _committed_z(ctx, pr, n, a)
        z_med = float(np.median(zs)) if zs else np.nan
        for c in comp_rows:
            comp_out.append(dict(neutral_formula=n, adduct=a, competitor=c["name"], kind=c["kind"], ppm=c["ppm"],
                                 status="excluded" if c["excluded"] else "left", how=c["how"], why=c["why"],
                                 window=c["win"], comp_neutral=c["neutral"], comp_adduct=c["adduct"],
                                 ion_score=c["score"], ion_score_file=c["score_file"],
                                 ppm_file=c["ppm_file"], alias_readings=c["alias"]))
        for c in com.get("uncounted", ()):
            # kind: where the reading came from (mass / alt / tie, as a counted competitor writes it)
            comp_out.append(dict(neutral_formula=n, adduct=a, competitor=c["name"], kind=c.get("src", "mass"),
                                 ppm=c["ppm"],
                                 status=UNCOUNTED, how="level space", why=UNCOUNTED_WHY, window="",
                                 comp_neutral=c["neutral"], comp_adduct=c["adduct"], ion_score=None,
                                 ion_score_file="", ppm_file=c.get("ppm_file", ""), alias_readings=""))
        rows.append(dict(
            neutral_formula=n, adduct=a,
            n_files_obs=len(pr["obs"]),
            committed_contradicted=committed_bad,
            committed_reasons=" | ".join(com["a"] + com.get("a1", []) + com["b"] + ([com["c"]] if com["c"] else [])),
            committed_matched=",".join(sorted(com["matched_els"])),
            committed_matched_lines="|".join(com["matched_labels"]),
            committed_c13=com["c_agree"] or com["c"],
            strong_isotope=len(com["matched_els"]) >= 2,
            n_competitors=len(comp_rows),
            n_comp_mass=sum(1 for c in cands[1:] if c["kind"].startswith("mass")),
            n_comp_mass_engine=sum(1 for c in cands[1:] if c["kind"].startswith("mass")
                                   and (c["adduct"] in engine_ch or c["adduct"] == a)),
            n_comp_alt=v["n_alt"], n_excl_iso=n_iso, n_excl_routes=0, n_left=len(left),
            competitors_left="; ".join(c["name"] for c in left),
            competitors_excluded=" || ".join(f"{c['name']}: {c['why']}" for c in comp_rows if c["excluded"]),
            n_decomp_plausible=len(plaus), committed_plausible=self_ok,
            plaus_decomps="; ".join(f"{d['neutral']}|{d['adduct']}" for d in plaus if d["neutral"]),
            outside_space=v["outside"] or "", space_note=com.get("relax_note", ""),
            n_tie_same=v.get("n_tie_same", 0),
            committed_z_med=z_med, committed_files_off_window=int(sum(1 for z in zs if abs(z) > OFFWIN_Z)),
            off_own_window=bool(np.isfinite(z_med) and abs(z_med) > OFFWIN_Z),
            n_comp_isoline=sum(1 for c in comp_rows if c["kind"] == "isoline"),
            n_isoline_left=sum(1 for c in comp_rows if c["kind"] == "isoline" and not c["excluded"]),
            iso_explained_files="|".join(v.get("iso_explained", [])),
            n_comp_file_window_only=sum(1 for c in cands[1:] if c.get("win") and "run" not in c.get("win", "")),
            no_comp_info=no_comp_info, ion_only_reading=ion_only, lead_fact=bool(truthy(f.lead)),
            no_comp_why=no_comp_why(com), committed_tests=tests_failed, committed_test_notes=test_notes,
            committed_c13_test=com.get("c13_test", ""), c13_band_source=com.get("c13_band_source", ""),
            committed_c13_c_resolved=_tri(com.get("c13_c_resolved")),
            committed_c13_c_range=com.get("c13_c_range", "") or "",
            committed_tested_lines="|".join(com.get("tested_labels") or ()),
            committed_halo_lines=com.get("halo_joint", "") or "",
        ))
    return (pd.DataFrame(rows, columns=list(PASS_B_COLUMNS) + list(PASS_B_INTERNAL)),
            pd.DataFrame(comp_out, columns=list(COMP_COLUMNS)))
