"""The isotope-line model of the evidence scale (Orbitrap class) and the
per-file evaluation of a candidate's lines.

`cand_lines` predicts a candidate ion's observable isotope lines (count-aware
fine structure merged within the width model's FWHM); `eval_candidate` probes
each testable line in every file the pair was seen in (detectability against the
file's height gate, the width-model position window, the ratio band, occupied /
shadowed / off-scan files). On those records: test (a) (`contradiction_a`: a
line absent / off its band), the matched elements (`matched_elements`: the
positive fact), test (c) (`carbon_test`: the observed carbon count), test (b)
(`q1_isotopes`: another candidate's observed line this one cannot explain) and
test (k) (`twin_test`: the labelled run's 15N twin), and the isotope-line
competitors (`isoline_competitors`: the peak is another reading's line).
On an Orbitrap batch with a stamped time series the positive fact of the full
lines comes from `isoseries.line_facts` (the level gradient step 3: pooled over
the series files at predicted line S/N >= 10, band per label and S/N bin)
instead of `matched_elements` and `c13_gate`; test (a) stays the vote here.

On a TOF (`tof_lines`) a nominal line is testable only when 34S / 37Cl / 81Br
carry at least TOF_HEAVY_SHARE of it and it reaches MAJOR_RATIO of the anchor
(the M+1 line and an 18O / 13C-dominated M+2 sit inside the +H / +H2 homologue's
width and cannot test anything), and only a line 37Cl / 81Br dominate at
>= TOF_FACT_RATIO gives a positive fact (`matched_elements`): an M+2 another
reading's M0 inflates can fake a 4 % 34S line, not a 32 % or 97 % one.
"""
from __future__ import annotations

import numpy as np

from peaky.assignment.levels import scale as SC
from peaky.batch import iso_checks as IC
from peaky.chem import isotopes as ISO

__version__ = "0.4.9"  # 0.4.9: carbon_test judges a single-spectrum count at the single form's own tolerance (isosingle.c13_tol: max(2.5, 0.35 nC, 3 sigma)), not test (c)'s max(1.5, 0.25 nC, 3 se); 0.4.8: test (c) on a single-spectrum carbon count excludes competitors, never the committed reading (_single_count_held); single_spectrum_a (the single-spectrum form of test (a) on a heavy line testable in fewer than nmin files; switch PEAKY_ISO_SINGLE, batch/isosingle.py; off: no key added, nothing moves); 0.4.7: halo_joint_wanted: only a run in the own-line scope (a pair committed on a non-mono line is closed by the guard every own-line route shares, levels.split.anchor_shift_closed); 0.4.6: halo_joint (the committed ion's merged 81Br / 37Cl lines at M+2 / M+4 / M+6 against their merged heights; pass B in-memory column committed_halo_lines); 0.4.5: tested_labels (the lines testable in >= nmin files); 0.4.4: a merged line with no component at SPAN_SHARE spans its largest one (was a crash); 0.4.3: memory: cand_lines / fine-structure memos LRU-bounded (10000 / 5000 entries); no level moves
# 0.4.2: C13_OPEN_KIND reads '13C line in band (count not resolved)'; c13_gate leaves c13_c_range ''; 0.4.1: C13_OPEN_KIND; c13_gate leaves c13_c_resolved None; 0.4.0: gradient step 3: an Orbitrap batch's matched lines come from isoseries (M10), not the vote
# 0.3.0: test (b): the committed reading's in-band line excludes a competitor at > 2x its prediction
# 0.2.0: the 13C own-line vote: a C-only line's miss counts only at predicted S/N >= DET_SNR (Orbitrap)

DET_X = 3.0                   # detectable: predicted height >= 3 x the file's height gate
# ... and, where the file's row carries the server S/N, a predicted line S/N >= DET_SNR: the gate is one number
# per file and a composite file's windows report down to floors 2-14x apart, so a line "3x the gate" can sit
# under its own window's floor (the per-file 13C audit's PassConfig.audit_min_snr13 and rule C's C_MIN_SNR13).
# A file under DET_SNR cannot refute (test (a)); the positive fact (matched_elements) keeps the 3x-gate count,
# where such a file's missing line still counts against the match -- except for the C-only lines (13C, 2x13C) on an
# Orbitrap (the 13C clamp's gate extended to the vote): there a file under DET_SNR whose
# line is missing is untested, not a miss; a line seen in band counts at the 3x gate alone, as before
DET_SNR = 10.0
DET_X_MINOR = 5.0             # composite lines (>= 2 substitutions) and the light 15N / 18O lines need 5 x the gate
DET_SINGLE_ISO = frozenset({"13C", "37Cl", "81Br", "34S", "29Si", "30Si"})   # single substitutions that keep DET_X
BAND = (0.5, 2.0)             # a line is in band at 0.5 - 2 x its predicted height
SPAN_SHARE = 0.1              # a merged line spans its components carrying >= 10 % of it
SHADOW_FWHM = 1.5             # an absent line with a peak >= SHADOW_FRAC x its expected height within
SHADOW_FRAC = 0.5             # SHADOW_FWHM x FWHM is "shadowed" (untestable), not absent
MAJOR_RATIO = 0.03            # a line >= 0.03 x the anchor may test by its height; a minor line by its absence only
ALLOWED_ISO = frozenset({"13C", "15N", "18O", "34S", "37Cl", "81Br", "29Si", "30Si"})   # testable added isotopes
HEAVY_ISO = frozenset({"37Cl", "81Br", "34S", "29Si", "30Si"})
TOF_HEAVY_ISO = frozenset({"37Cl", "81Br", "34S"})   # the heavy lines a TOF can test (by the nominal line's height)
TOF_HALO_ISO = frozenset({"37Cl", "81Br"})           # ... and the ones dominant enough to confirm an element
TOF_HEAVY_SHARE = 0.5         # a TOF line is testable when TOF_HEAVY_ISO carry >= half of it ...
TOF_FACT_RATIO = 0.25         # ... and a positive fact when TOF_HALO_ISO carry >= half and it is >= 0.25 x the anchor
ISO_EL = {"13C": "C", "2H": "H", "15N": "N", "17O": "O", "18O": "O", "33S": "S", "34S": "S", "37Cl": "Cl",
          "81Br": "Br", "29Si": "Si", "30Si": "Si"}
MIN_LINE_RATIO = 1e-5         # a predicted line below 1e-5 x the anchor is not a line
MAX_NOMINAL = 6               # a testable line lies 1 - 6 nominal Da from the anchor
MAX_D13C = 2                  # ... and adds at most two 13C
CL37_FIX = True               # a 37Cl-bearing line is tested at its exact position (probe_exact_37cl)
CL37_NEIGHBOUR_FWHM = 1.0     # a peak within 1 FWHM of a 37Cl line is not resolved from it
REAGENT14N_LABEL = "14N (reagent impurity)"

# the two memos below are least-recently-used, bounded by entry count (memory: an entry is a ~11 KB
# fine-structure frame / a ~7 KB line list; the old caps -- 100000 / 400000, cleared when full -- let a large
# composite's competitor pass grow past 4 GB). A memo returns the value computed for its key, so the bound changes
# no output; it only decides what is recomputed.
_LINES: dict = {}
_LINES_MAX = 10000
_FS: dict = {}
_FS_MAX = 5000


def _memo_get(memo: dict, key):
    """The memoised value (moved to the most recently used end), or None."""
    hit = memo.pop(key, None)
    if hit is not None:
        memo[key] = hit
    return hit


def _memo_put(memo: dict, key, value, cap: int) -> None:
    """Store a value; past ``cap`` entries the least recently used go."""
    memo[key] = value
    while len(memo) > cap:
        del memo[next(iter(memo))]


def _fine_structure(cc: dict) -> "pd.DataFrame":
    """iso_checks.fine_structure, memoised on the element counts (it does not depend on the width: a TOF's
    per-m/z FWHM keeps `cand_lines`' own key from hitting while the same formula recurs)."""
    key = tuple(sorted(cc.items()))
    hit = _memo_get(_FS, key)
    if hit is None:
        hit = IC.fine_structure(cc)
        _memo_put(_FS, key, hit, _FS_MAX)
    return hit


def tag_text(tags: dict) -> str:
    """'13C', '2x13C', '13C+18O' ...; 'all-light' for none."""
    if not tags:
        return "all-light"
    return "+".join(f"{k}" if v == 1 else f"{v}x{k}" for k, v in sorted(tags.items()))


def cand_lines(counts: dict, fwhm: float, anchor_shift: float, purity: float) -> list[dict]:
    """The candidate ion's observable isotope lines relative to the line the
    observed peak represents (its mono line for a competitor; for the committed
    reading the line at ``anchor_shift`` Da from the mono line). One dict per
    line: d (Da from the anchor centroid), dpure (its main component), span (the
    components >= SPAN_SHARE of the line, else its largest one), ratio (merged, to the anchor),
    ratio_main (main component), label, elements, testable, mode ('full' |
    'reagent14N'), nominal, heavy, det_x. An ion with ^N adds the labelled
    reagent's 14N impurity line at n15 (1 - purity) / purity. Memoised."""
    ck = tuple(sorted((k, int(v)) for k, v in counts.items() if v))
    key = (ck, round(float(fwhm), 6), round(float(anchor_shift), 2), float(purity))
    hit = _memo_get(_LINES, key)
    if hit is not None:
        return hit
    cc = {k: int(v) for k, v in counts.items() if k in IC._ISO and v > 0}
    fs = _fine_structure(cc)
    fs, cen, rel = IC._lines(fs, fwhm)
    # the components as arrays (positional order = the frame's): the per-line loop indexes these, not the frame
    line = fs["line"].to_numpy()
    frel = fs["rel"].to_numpy(dtype=float)
    fshift = fs["shift"].to_numpy(dtype=float)
    ftags = fs["tags"].tolist()
    is_heavy = np.array([any(t in HEAVY_ISO for t in tg) for tg in ftags], dtype=bool)
    is_hvy = np.array([any(t in TOF_HEAVY_ISO for t in tg) for tg in ftags], dtype=bool)
    is_hal = np.array([any(t in TOF_HALO_ISO for t in tg) for tg in ftags], dtype=bool)
    an = int(np.argmin(np.abs(cen - anchor_shift)))
    a_idx = np.flatnonzero(line == an)
    a_tags = dict(ftags[a_idx[int(np.argmax(frel[a_idx]))]])
    has_m2_owner = any(counts.get(e, 0) for e in ("Br", "Cl"))
    out = []
    for li in range(len(cen)):
        if li == an:
            continue
        idx = np.flatnonzero(line == li)
        g_rel = frel[idx]
        m = idx[int(np.argmax(g_rel))]
        tags = dict(ftags[m])
        ratio = float(rel[li] / rel[an])
        if ratio < MIN_LINE_RATIO:
            continue
        d = float(cen[li] - cen[an])
        diff = {k: tags.get(k, 0) - a_tags.get(k, 0) for k in set(tags) | set(a_tags)}
        diff = {k: v for k, v in diff.items() if v}
        isos = set(diff)
        els = sorted({ISO_EL[i] for i in isos if i in ISO_EL})
        heavy = float(g_rel[is_heavy[idx]].sum() / rel[li])
        hvy = float(g_rel[is_hvy[idx]].sum() / rel[li])
        hal = float(g_rel[is_hal[idx]].sum() / rel[li])
        nominal = int(round(d))
        testable = bool(isos) and isos <= ALLOWED_ISO and abs(diff.get("13C", 0)) <= MAX_D13C \
            and not ("18O" in isos and has_m2_owner) and 0 < abs(nominal) <= MAX_NOMINAL
        # the components >= SPAN_SHARE of the line. A line merged from many small components (none reaching the
        # share) spans its largest one: the limit of the same rule as the largest component falls below the share
        # (just above it, the selection is that component alone), so the span does not jump. The threshold is
        # unchanged whenever any component reaches the share. Every consumer unions the span with d, so the
        # line's centroid stays inside its window even when the largest component sits off-centre.
        sig = fshift[idx][g_rel >= min(SPAN_SHARE * rel[li], g_rel.max())]
        span = (float(sig.min() - cen[an]), float(sig.max() - cen[an]))
        ratio_main = float(frel[m] / rel[an])
        single = sum(abs(v) for v in diff.values()) == 1 and isos <= DET_SINGLE_ISO
        out.append(dict(d=d, dpure=float(fshift[m] - cen[an]), span=span, ratio_main=ratio_main,
                        ratio=ratio, label=tag_text(diff) if diff else tag_text(tags),
                        elements=els, testable=bool(testable), mode="full", nominal=nominal, heavy=heavy,
                        det_x=DET_X if single else DET_X_MINOR, hvy=hvy, hal=hal))
    n15 = int(counts.get("^N", 0))
    if n15 > 0:
        p = float(purity)
        d14 = float(ISO.ISOTOPE_SPACING["14N"])
        r14 = n15 * (1 - p) / p
        out.append(dict(d=d14, dpure=d14, span=(d14, d14), ratio_main=r14, ratio=r14, label=REAGENT14N_LABEL,
                        elements=["^N"], testable=True, mode="reagent14N", nominal=-1, heavy=0.0, det_x=DET_X))
    _memo_put(_LINES, key, out, _LINES_MAX)
    return out


def tof_lines(lines: list[dict]) -> list[dict]:
    """A TOF's view of `cand_lines`' lines (copies): testable only where the heavy lines a TOF resolves by height
    dominate a nominal line >= MAJOR_RATIO of the anchor (never an M+1 line), and ``fact`` (a positive fact may rest
    on it) only where 37Cl / 81Br dominate at >= TOF_FACT_RATIO."""
    out = []
    for L in lines:
        x = dict(L)
        hv, hl, r = L.get("hvy", 0.0), L.get("hal", 0.0), L.get("ratio", 0.0)
        x["testable"] = bool(L["testable"]) and abs(L["nominal"]) >= 2 and hv >= TOF_HEAVY_SHARE and r >= MAJOR_RATIO
        x["fact"] = x["testable"] and hl >= TOF_HEAVY_SHARE and r >= TOF_FACT_RATIO
        out.append(x)
    return out


def labelled_line_at(ctx, sid: str, j: int):
    """The m/z of the LABELLED-REAGENT line peak ``j`` of file ``sid`` sits on,
    else None: the peak is the M0 of a committed, unrefuted reading whose ion
    carries ^N, or it lies within the position window (by the peak's height) of
    a predicted isotope line of such a reading."""
    fa = ctx.files[sid]
    if not ctx.labelled:
        return None
    if fa.role[j] == "M0" and "^" in fa.pk[j] and fa.pk[j] not in fa.refuted:
        return float(fa.mz[j])
    ix = ctx.isolines.get(sid) or {}
    cs = ix.get("c", np.array([]))
    if not len(cs):
        return None
    x, h = float(fa.mz[j]), float(fa.h[j])
    tol = ctx.tol_da(x, h)
    a = np.searchsorted(cs, x - tol - 0.01, "left")
    b = np.searchsorted(cs, x + tol + 0.01, "right")
    for i in range(a, b):
        pk = ix["pk"][i]
        if "^" not in pk:
            continue
        pmz = ix["pos"][pk][0]
        if pmz + ix["lo"][i] - tol <= x <= pmz + ix["hi"][i] + tol:
            return float(cs[i])
    return None


def probe_exact_37cl(ctx, sid: str, span, tol: float, anchor_pid: str, own=(), h_exp: float = 0.0):
    """A 37Cl-bearing line tested at its exact position, the resolution taken
    into account: the tallest peak within the position window ``tol`` of the
    span (no 25 ppm neighbour reach); a peak at a labelled-reagent position more
    than CL37_NEIGHBOUR_FWHM from the span is resolved from it and ignored;
    nothing in the window but a peak >= SHADOW_FRAC x the expected height within
    1 FWHM -> 'shadowed'. An artifact row (FileArr.art) is never the line: in
    the window, or tall enough within 1 FWHM, it leaves the line 'shadowed'.
    Returns FileArr.probe's (status, height, index)."""
    fa = ctx.files[sid]
    fw = CL37_NEIGHBOUR_FWHM * ctx.fwhm(0.5 * (span[0] + span[1]))
    reach = max(tol, fw)
    lo = np.searchsorted(fa.mz, span[0] - reach, "left")
    hi = np.searchsorted(fa.mz, span[1] + reach, "right")

    def dist(x):
        return span[0] - x if x < span[0] else (x - span[1] if x > span[1] else 0.0)

    keep = []
    blend = False
    for j in range(lo, hi):
        if fa.art[j]:
            # an artifact (side lobe, ringing) is no line: in the window it leaves the line untestable
            blend = blend or dist(float(fa.mz[j])) <= tol or float(fa.h[j]) >= SHADOW_FRAC * h_exp
            continue
        pos = labelled_line_at(ctx, sid, j)
        if pos is not None and dist(pos) > fw:
            ctx.cl37_flips += 1          # a resolved labelled-reagent line: not the 37Cl line
            continue
        if dist(float(fa.mz[j])) <= tol:
            keep.append(j)
        elif float(fa.h[j]) >= SHADOW_FRAC * h_exp:
            blend = True                 # an unresolved neighbour within 1 FWHM
    if not keep:
        if blend:
            ctx.cl37_blend += 1
            return "shadowed", 0.0, -1
        return "absent", 0.0, -1
    best = max(keep, key=lambda j: fa.h[j])
    r = fa.role[best]
    if r == "M0" and (fa.pk[best] in fa.refuted or fa.pk[best] in own):
        return "free", float(fa.h[best]), best
    if r in ("M0", "reagent") or (r == "iso_child" and fa.parent[best] != anchor_pid):
        return "occupied", float(fa.h[best]), best
    return "free", float(fa.h[best]), best



def _outcome(st: str, hobs: float, exp_h: float, exp_lo: float, ok: bool, high_ok: bool, major: bool) -> str | None:
    """One detectable file's result for a line (not the labelled reagent's 14N line): 'ok', 'occ' (an occupant
    in band: the line is there, not bad, not matched), 'abs', 'hi', 'lo' or None (untestable there)."""
    if st == "shadowed":
        return None
    if st == "occupied":
        if hobs > BAND[1] * exp_h:
            return None       # an occupant above the band: another reading's peak can only ADD height
        if hobs >= BAND[0] * exp_lo:
            return "occ"
        return "lo" if major else None   # a too-small occupant is too low; a minor line tests by its absence only
    if st == "free" and not ok and hobs > BAND[1] * exp_h and not high_ok:
        return None           # too high on an unexplained peak (or a minor line): untestable
    if st == "free" and not ok and not major:
        return None           # a minor line tests by its absence only
    if ok:
        return "ok"
    if st == "absent":
        return "abs"
    return "hi" if hobs > BAND[1] * exp_h else "lo"

def eval_candidate(ctx, cand: dict, obs: list, pairkey: str, collect=False, pair=None) -> list[dict]:
    """Every testable line of one candidate over the pair's files (``obs``: per
    file dicts sid, mz, h, area, pid). One record per line: L, n_det, n_test,
    n_ok, n_bad, n_abs, n_hi, n_lo, n_occ (files at DET_X and DET_SNR), n_test_x
    and n_ok_x (the same at DET_X alone; on an Orbitrap a C-only line's miss
    counts in n_test_x only at DET_SNR) and ``per`` = one (status, h_obs,
    exp_h, detectable, ok, peak index) per file.

    A line is detectable at L['det_x'] x the gate; an OCCUPIED line whose
    occupant is in band counts as present (tested, neither bad nor matched); an
    occupant above the band leaves the file untestable, one below it is too low
    (a major line only); a too-high free line counts only on an iso child of
    the anchor; a minor line tests by its absence only. On the labelled
    reagent's 14N line any peak at >= half the impurity level is present; only
    the engine's own twin / child (or the M0 of a reading the levels already
    refuted) matches it. ``pairkey`` and
    ``collect`` are kept for the reference's signature (unused)."""
    recs = []
    pair = pair or {}
    lines = cand["lines"]
    for L in lines:
        if not L["testable"]:
            continue
        n_det = 0
        cnt = dict(ok=0, occ=0, abs=0, hi=0, lo=0)
        n_test_x = n_ok_x = 0
        per = []
        det_x = L.get("det_x", DET_X)
        # the 13C own-line vote: a C-only line's miss counts only at predicted S/N >= DET_SNR
        miss_needs_snr = (L["mode"] != "reagent14N" and _c_only_label(L["label"])
                          and getattr(ctx, "tof_axis", None) is None)
        for o in obs:
            fa = ctx.files[o["sid"]]
            eff = min([ctx.eff.get(e, 1.0) for e in L["elements"]] or [1.0])
            exp_h = o["h"] * L["ratio"] * eff
            at_x = exp_h >= det_x * ctx.gates[o["sid"]]
            sn = o.get("snr", np.nan)
            det = at_x and not (np.isfinite(sn) and o["h"] > 0 and sn * exp_h / o["h"] < DET_SNR)
            tol = ctx.tol_da(o["mz"], exp_h)
            span = (o["mz"] + min(L["span"][0], L["d"]), o["mz"] + max(L["span"][1], L["d"]))
            if not fa.in_scan(span[0] - tol, span[1] + tol):
                per.append(("offscan", 0.0, exp_h, False, False, -1))    # outside the scan: untestable
                continue
            if CL37_FIX and "37Cl" in L["label"]:
                st, hobs, j = probe_exact_37cl(ctx, o["sid"], span, tol, o["pid"], pair.get("own_pk", ()), exp_h)
            else:
                st, hobs, j = fa.probe(span, tol, o["pid"], SHADOW_FWHM * ctx.fwhm(o["mz"]), exp_h,
                                       pair.get("own_pk", ()))
            # in band against the merged line OR its main component alone (a partly resolved blend)
            exp_lo = o["h"] * L["ratio_main"] * eff
            if L["mode"] == "reagent14N":
                # the labelled reagent's 14N line: at least half the impurity level; a 14N reagent ion in the
                # source adds to it (no upper bound); only the engine's own twin / child (or a refuted
                # reading's M0, which probe() returns as 'free') matches. Any other peak there at >= half the
                # level -- an unrefuted reading's M0 or a real ion the engine left unexplained -- leaves the
                # line present (tested, neither bad nor matched), never 'too low'
                ok = st == "free" and exp_h > 0 and hobs >= BAND[0] * exp_lo and fa.role[j] in ("iso_child", "M0")
                occ_ok = st in ("occupied", "free") and exp_h > 0 and hobs >= BAND[0] * exp_lo
                per.append((st, hobs, exp_h, det, ok, j))
                if st == "shadowed":
                    continue
                kind = "ok" if ok else "occ" if occ_ok else "abs" if st == "absent" else "lo"
            else:
                ok = (st == "free" and exp_h > 0 and BAND[0] * exp_lo <= hobs <= BAND[1] * exp_h)
                # a too-high line counts against the reading only where the engine itself hung that peak on this
                # parent (an iso child of the anchor); an unexplained peak may carry a coincident compound
                major = L["ratio"] >= MAJOR_RATIO
                high_ok = st == "free" and exp_h > 0 and hobs / exp_h > BAND[1] and fa.role[j] == "iso_child" \
                    and L["mode"] == "full" and major
                per.append((st, hobs, exp_h, det, ok, j))
                kind = _outcome(st, hobs, exp_h, exp_lo, ok, high_ok, major)
            if at_x and kind and (kind == "ok" or det or not miss_needs_snr):
                n_test_x += 1
                n_ok_x += kind == "ok"
            if det:
                n_det += 1
                if kind:
                    cnt[kind] += 1
        n_test = sum(cnt.values())
        n_bad = cnt["abs"] + cnt["lo"] + cnt["hi"]
        recs.append(dict(L=L, n_det=n_det, n_test=n_test, n_ok=cnt["ok"], n_bad=n_bad, n_abs=cnt["abs"],
                         n_hi=cnt["hi"], n_lo=cnt["lo"], n_occ=cnt["occ"], n_test_x=n_test_x, n_ok_x=n_ok_x, per=per))
    return recs


# ---------------------------------------------------------------------------
# the verdicts on a candidate's line records: (a), matched elements, (c), (b), (k)
# ---------------------------------------------------------------------------
ABSENT_FRAC = 0.8             # (a)/(b)/(k): >= 80 % of the testable files
MATCH_FRAC = 0.5              # a line "matched in band": >= 50 % of its testable files
C_TOL_ABS, C_TOL_REL, C_TOL_SE = 1.5, 0.25, 3.0   # (c): |C_obs - nC| > max(1.5, 0.25 nC, 3 se) contradicts
B_FACTOR = 4.0                # (b): "nothing comparable" = the observed line > 4 x what J predicts there
B_FACTOR_COMMITTED = BAND[1]  # (b): ... and, on a line in band for the committed reading (cands[0]), > 2 x (the upper
                              # band edge) what a competitor J predicts there; the lower side never counts (an audit
                              # against reference identifications: a lower-side rule kept wrong committed readings)
B_MIN_RATIO = 0.04            # (b) probes only K's lines >= 0.04 x the anchor (the 14N reagent line excepted)
B_SHOULDER_FWHM, B_SHOULDER_X = 2.0, 3.0   # (b): a line within 2 FWHM of a peak > 3 x taller is a shoulder
B_LINE_GATE_X = 1.0           # (b): an observed line counts only at >= 1 x the file's height gate
B_SAME_LINE_FWHM = 1.0        # (b): J's lines within max(position window, 1 FWHM) of the observed line are "there"
D15N_TWIN = 0.99703           # (k): a 14N [M+NO3]- reading implies its 15N twin at +0.99703 Da
ISOLINE_LIST_X = 2.0          # a committed reading P's isotope line is a competitor of an M0 when, in >= 1 file,
                              # it predicts >= 1/2 of the observed height there
ISOLINE_REACH_FWHM = 3.0      # ... searched within max(position window, 3 FWHM) + ISOLINE_REACH_PAD of the peak
ISOLINE_REACH_PAD = 0.05


def contradiction_a(recs: list, nmin: int) -> list[str]:
    """(a): a line bad (absent / too high / too low) in >= ABSENT_FRAC of its
    >= ``nmin`` testable files. One text per refuting line."""
    out = []
    for r in recs:
        if r["n_test"] >= nmin and r["n_bad"] / r["n_test"] >= ABSENT_FRAC:
            L = r["L"]
            what = ("absent" if r["n_abs"] >= max(r["n_hi"], r["n_lo"]) else
                    "too high" if r["n_hi"] >= r["n_lo"] else "too low")
            out.append(f"{L['label']} ({L['ratio']:.3g}x) {what} in {r['n_bad']}/{r['n_test']} files")
    return out


def matched_elements(recs: list, nmin: int) -> tuple[set, list]:
    """(elements, labels) of the lines in band in >= MATCH_FRAC of their >=
    ``nmin`` testable files, counted at DET_X alone (a file under DET_SNR
    whose line is missing counts against the match; for a C-only line -- 13C,
    2x13C -- on an Orbitrap it is untested: eval_candidate leaves it out of
    n_test_x). The 14N reagent line is a
    route marker, not an element's isotope line: its label counts, its element
    does not."""
    els = set()
    labs = []
    for r in recs:
        if r["n_test_x"] >= nmin and r["n_ok_x"] / r["n_test_x"] >= MATCH_FRAC:
            if r["L"]["mode"] != "reagent14N" and r["L"].get("fact", True):   # a TOF line must be fact-grade
                els.update(r["L"]["elements"])
            labs.append(r["L"]["label"])
    return els, labs


# ---------------------------------------------------------------------------
# the single-spectrum form of test (a) (switch PEAKY_ISO_SINGLE, batch/isosingle.py)
# ---------------------------------------------------------------------------
# A heavy line (one 37Cl / 81Br / 34S / 29Si / 30Si substitution) testable in fewer than nmin files -- a run of one
# file, or a pair seen in one or two -- is judged in the files where it is predicted at S/N >= isosingle.LINE_SNR_MIN
# (the row's server S/N x the line's height / the M0's) and >= its det_x x the file's height gate, outside the scan
# edge and not shadowed: NO peak inside its position window in every such file -> refuted (a competitor is excluded,
# 'isotopes exclude'; the committed reading only with the lowering sub-option); in band in every such file -> the
# reading stays and says so. A peak there that is too low, too high or another reading's is neither (no claim). A
# line the nmin-file form tests keeps that form's result alone. Orbitrap class only (a TOF's lines: tof_lines).
SINGLE_LABELS = frozenset({"37Cl", "81Br", "34S", "29Si", "30Si"})


def single_spectrum_a(ctx, cand: dict, obs: list, nmin: int) -> tuple[list, list]:
    """(refuting texts, staying texts) of the single-spectrum form of (a) on ``cand``'s records (module note above)."""
    from peaky.batch import isosingle as ISG
    if getattr(ctx, "tof_axis", None) is not None:
        return [], []
    bad, stay = [], []
    for r in cand.get("recs") or ():
        L = r["L"]
        if L["mode"] != "full" or L["label"] not in SINGLE_LABELS or r["n_test"] >= nmin:
            continue
        bright, present, in_band, sns = [], [], [], []
        for o, p in zip(obs, r["per"]):
            st, _hobs, exp_h, _det, ok, _j = p
            sn = o.get("snr", np.nan)
            psn = sn * exp_h / o["h"] if (np.isfinite(sn) and o["h"] > 0) else np.nan
            b = (st not in ("offscan", "shadowed") and np.isfinite(psn) and psn >= ISG.LINE_SNR_MIN
                 and exp_h >= L.get("det_x", DET_X) * ctx.gates[o["sid"]])
            bright.append(b)
            present.append(st != "absent")
            in_band.append(bool(ok))
            if b:
                sns.append(psn)
        v = ISG.line_verdict(np.array(bright, dtype=bool), np.array(present, dtype=bool),
                             np.array(in_band, dtype=bool))
        if v is None:
            continue
        nb = len(sns)
        what = (f"{ISG.MARK}: {L['label']} ({L['ratio']:.3g}x) {v if v == 'absent' else 'in band'} in {nb}/{nb} "
                f"files at predicted S/N >= {ISG.LINE_SNR_MIN:g} (lowest {min(sns):.0f})")
        (bad if v == "absent" else stay).append(what)
    return bad, stay


def _single_count_held(ctx, key) -> bool:
    """The pair's observed carbon count is rule C's single-spectrum form: test (c) may exclude competitors on it,
    never refute the committed reading -- the committed reading is judged by the single form's own verdict (its
    tolerance, its rule-C veto with the lowering sub-option), not again at test (c)'s tighter one (isosingle)."""
    from peaky.batch import isosingle as ISG
    src = str((getattr(ctx, "c13", None) or {}).get(key, {}).get("src", ""))
    return ISG.MARK in src


def tested_labels(recs: list, nmin: int) -> list:
    """The labels of the lines testable (at DET_X alone, as matched_elements counts) in >= ``nmin`` files: the own-line
    opening reads whether a double-substitution line (2x37Cl) could be judged at all."""
    return [r["L"]["label"] for r in recs if r["n_test_x"] >= nmin]


# ---------------------------------------------------------------------------
# The committed ion's own merged Br / Cl lines (M+2, M+4, M+6), each against its MERGED predicted height
# ---------------------------------------------------------------------------
# 81Br and 37Cl are 0.9 mDa apart: on an Orbitrap the ion's M+2 (and M+4, M+6) is ONE peak carrying every 81Br / 37Cl
# component cand_lines merges into it from the full formula (its label names the largest component only: '81Br' for a
# Br2Cl2 ion's M+2, '37Cl+81Br' for its M+4). The vote above judges a line in band from its main component's height up
# (a partly resolved blend); the Br opening (levels.split.own_line_open) needs the joint pattern, so here each
# pure 81Br / 37Cl line of the committed reading is judged against its merged height on BOTH edges: BAND[0] -
# BAND[1] x the merged prediction, the files counted as matched_elements counts them (at the line's DET_X). Written
# for the committed reading of an ion carrying Br on an Orbitrap-class run whose context declares a Br own-line route
# (contexts.level_own_line_families), as pass B's in-memory column committed_halo_lines (never written to a table):
# 'M+<n>:<label>:<merged ratio>:<n in band>:<n tested>:<verdict>' joined by '|', verdict HALO_IN (in band in >=
# MATCH_FRAC of >= nmin tested files) | HALO_OUT (tested in >= nmin, not in band) | HALO_UNTESTABLE.
HALO_ISO = frozenset({"37Cl", "81Br"})
HALO_NOMINALS = (2, 4, 6)
HALO_IN, HALO_OUT, HALO_UNTESTABLE = "in", "out", "untestable"


def is_halo_label(label) -> bool:
    """A line made of 81Br / 37Cl substitutions only ('81Br', '2x81Br', '37Cl+2x81Br'; not '13C+81Br', '18O+81Br')."""
    parts = [p for p in str(label).split("+") if p]
    return bool(parts) and all(p.split("x")[-1] in HALO_ISO for p in parts)


def halo_joint_wanted(ctx, cand: dict) -> bool:
    """Whether pass A writes the merged Br / Cl line facts for ``cand`` (the committed reading): an Orbitrap-class run,
    an ion carrying Br, a run in the own-line scope (levels.split.own_line_in_scope: the urea profile on uronium, the
    EasyIC profile on easyic -- where chlorine opens by its own line) whose context declares a Br own-line route
    (contexts.level_own_line_families). A reading committed on a non-mono line (its peak
    competitors.ANCHOR_SHIFT_MIN_DA or more from the mono ion) reads its lines' nominals shifted; such a row is closed
    by the anchor-shift guard every own-line route shares (levels.split.anchor_shift_closed), before its lines are
    read, with that reason."""
    if getattr(ctx, "tof_axis", None) is not None or not (cand.get("counts") or {}).get("Br", 0):
        return False
    from peaky.assignment.levels import split as SPL
    from peaky.chem import contexts as X
    space = getattr(ctx, "space", None)
    if not SPL.own_line_in_scope(space):
        return False
    prof = getattr(space, "ctx", None)
    return any(X.family_iso_gate(f) == "Br" for f in X.level_own_line_families(prof))


def halo_joint(ctx, cand: dict, obs: list, nmin: int) -> str:
    """The committed reading's pure 81Br / 37Cl lines at M+2 / M+4 / M+6 judged against their merged heights (module
    note above): the committed_halo_lines text. A line cand_lines does not make testable reads untestable."""
    recs = {(r["L"]["label"], r["L"]["nominal"]): r for r in cand.get("recs") or () if r["L"].get("mode") == "full"}
    out = []
    for L in cand.get("lines") or ():
        if L.get("mode") != "full" or L["nominal"] not in HALO_NOMINALS or not is_halo_label(L["label"]):
            continue
        r = recs.get((L["label"], L["nominal"])) if L["testable"] else None
        n_test = n_ok = 0
        if r is not None:
            major = L["ratio"] >= MAJOR_RATIO
            det_x = L.get("det_x", DET_X)
            for o, p in zip(obs, r["per"]):
                st, hobs, exp_h, _det, _ok, j = p
                if st == "offscan" or exp_h < det_x * ctx.gates[o["sid"]]:
                    continue
                ok = st == "free" and exp_h > 0 and BAND[0] * exp_h <= hobs <= BAND[1] * exp_h
                high_ok = (st == "free" and exp_h > 0 and hobs / exp_h > BAND[1] and major
                           and ctx.files[o["sid"]].role[j] == "iso_child")
                kind = _outcome(st, hobs, exp_h, exp_h, ok, high_ok, major)
                if kind:
                    n_test += 1
                    n_ok += kind == "ok"
        v = HALO_UNTESTABLE if n_test < max(nmin, 1) else HALO_IN if n_ok / n_test >= MATCH_FRAC else HALO_OUT
        out.append(f"M+{L['nominal']}:{L['label']}:{L['ratio']:.4g}:{n_ok}:{n_test}:{v}")
    return "|".join(out)


def parse_halo_joint(text) -> list:
    """committed_halo_lines -> [dict(nominal, label, ratio, n_ok, n_test, verdict)]; '' / NaN / unreadable parts give
    nothing."""
    out = []
    for part in str(text if text is not None else "").split("|"):
        f = part.split(":")
        if len(f) != 6 or not f[0].startswith("M+"):
            continue
        try:
            out.append(dict(nominal=int(f[0][2:]), label=f[1], ratio=float(f[2]), n_ok=int(f[3]), n_test=int(f[4]),
                            verdict=f[5]))
        except ValueError:
            continue
    return out


# ---------------------------------------------------------------------------
# the 13C gate: the 13C carbon count as a 4a positive fact
# ---------------------------------------------------------------------------
# The 13C line is a positive fact (the C of `matched_els`) only where it is predicted at S/N >= DET_SNR -- the same
# predicted S/N as the per-file 13C clamp gate (PassConfig.audit_min_snr13, 10) -- and its measured / predicted ratio
# lies in the RUN'S OWN band: log(measured / predicted) over the run's committed, unrefuted readings (one point per
# reading: the median over its files at that S/N where the line is there), median +- 5 robust sd with 15-99 points,
# the empirical 0.5-99.5 % joined with median +- 4 robust sd from 100 on (the wider of the two), the robust sd
# floored at C13_BAND_MIN_RSD. A run with fewer than C13_BAND_MIN_N points has no own band: the 13C line is then judged
# against today's fixed band, BAND (0.5-2x the efficiency-corrected prediction), still at predicted S/N >= DET_SNR
# -- the run's own band is used only where it exists, and each candidate records which band
# judged it (`c13_band_source`: C13_BAND_OWN / C13_BAND_FIXED). 13C reads low by a height-dependent bias (a run's own committed ions read 4-16 % low at S/N >= 10), so
# a fixed 0.5-2x band says little about the carbon count and a run's own band is narrow. Orbitrap class only: on a TOF
# the 13C line is never fact-grade (tof_lines). A composite line carrying 13C (13C+18O ...) gives its other element,
# never C.
C13_LABEL = "13C"
#: the kind of a 13C fact whose reading does not resolve the carbon count (isoseries.c13_c_range; scale.FACT_KINDS)
C13_OPEN_KIND = SC.FACT_C13_OPEN
C13_BAND_MIN_N = 15
C13_BAND_MIN_RSD = 0.02
C13_BAND_FULL_N = 100
C13_BAND_Q = (0.005, 0.995)
#: which band judged a candidate's 13C line (`c13_band_source`): the run's own, or the fixed BAND where it has none
C13_BAND_OWN, C13_BAND_FIXED = "own", "fixed"


def c13_band(points) -> dict:
    """The run's own 13C band from its calibration points (log raw measured / predicted ratios): {n, med, lo, hi,
    rsd, calibrated}. Not calibrated (lo = hi = NaN) under C13_BAND_MIN_N points."""
    lq = np.asarray([x for x in points if np.isfinite(x)], dtype=float)
    n = int(len(lq))
    if n < C13_BAND_MIN_N:
        return dict(n=n, med=np.nan, lo=np.nan, hi=np.nan, rsd=np.nan, calibrated=False)
    med = float(np.median(lq))
    rsd = max(C13_BAND_MIN_RSD, float(1.4826 * np.median(np.abs(lq - med))))
    if n >= C13_BAND_FULL_N:
        lo = min(float(np.quantile(lq, C13_BAND_Q[0])), med - 4 * rsd)
        hi = max(float(np.quantile(lq, C13_BAND_Q[1])), med + 4 * rsd)
    else:
        lo, hi = med - 5 * rsd, med + 5 * rsd
    return dict(n=n, med=med, lo=lo, hi=hi, rsd=rsd, calibrated=True)


def c13_band_text(band) -> str:
    """'q 0.81-1.04 over 120 readings' (the band as measured / predicted ratios)."""
    return f"q {np.exp(band['lo']):.2f}-{np.exp(band['hi']):.2f} over {band['n']} readings"


def c13_line_judge(ctx, recs: list, nmin: int) -> tuple[bool, str, str]:
    """(fact, note, band source): is the candidate's 13C line a positive fact? Its files at predicted S/N >= DET_SNR
    (and the detectability gate) where the line is free or absent are tested; an occupied / shadowed / off-scan file
    is untestable. In a tested file the line is in band when it is there and, with the run's own band
    (ctx.c13_band calibrated), log(h_obs x eff_C / exp_h) -- the raw measured / predicted ratio, the run's 13C
    efficiency undone -- lies in it; without one (fewer than C13_BAND_MIN_N points, or not measured), h_obs lies in
    the fixed BAND x exp_h (the efficiency-corrected prediction). A fact needs >= ``nmin`` tested files and >=
    MATCH_FRAC of them in band. ('', '') note and source when the candidate has no 13C line record."""
    r = next((x for x in recs if x["L"]["label"] == C13_LABEL and x["L"]["mode"] != "reagent14N"), None)
    if r is None:
        return False, "", ""
    band = getattr(ctx, "c13_band", None)
    tested = [p for p in r["per"] if p[3] and p[0] in ("free", "absent")]
    if band and band.get("calibrated"):
        src, what = C13_BAND_OWN, "the run's band"
        eff = float((getattr(ctx, "eff", None) or {}).get("C", 1.0))
        ok = [p for p in tested if p[0] == "free" and p[2] > 0 and p[1] > 0
              and band["lo"] <= np.log(p[1] * eff / p[2]) <= band["hi"]]
        where = f"at predicted S/N >= {DET_SNR:g} (band {c13_band_text(band)})"
    else:
        src, what = C13_BAND_FIXED, f"the fixed {BAND[0]:g}-{BAND[1]:g}x band"
        ok = [p for p in tested if p[0] == "free" and p[2] > 0 and BAND[0] * p[2] <= p[1] <= BAND[1] * p[2]]
        n = int((band or {}).get("n", 0))
        where = (f"at predicted S/N >= {DET_SNR:g} (the run has no own 13C band: "
                 + (f"{n} readings < {C13_BAND_MIN_N})" if band else "not measured)"))
    if len(tested) < nmin:
        return False, f"no 13C fact: the 13C line is testable in {len(tested)} files {where}", src
    fact = len(ok) / len(tested) >= MATCH_FRAC
    return fact, (f"13C in {what} in {len(ok)}/{len(tested)} files {where}" if fact else
                  f"no 13C fact: 13C in {what} in {len(ok)}/{len(tested)} files {where}"), src


def c13_line_test(ctx, recs: list, nmin: int) -> tuple[bool, str]:
    """(fact, note) of `c13_line_judge` (without the band source)."""
    fact, note, _src = c13_line_judge(ctx, recs, nmin)
    return fact, note


def c13_gate(ctx, cand: dict, nmin: int) -> None:
    """The 13C gate on a candidate, in place: C is in ``matched_els`` (and the C-only lines -- 13C, 2x13C -- in
    ``matched_labels``) only when `c13_line_test` passes; ``c13_test`` = its note. A TOF is left as it is (its 13C
    line is never fact-grade)."""
    cand["c13_c_resolved"] = None       # the carbon range is the series test's (isoseries.c13_c_range) and rule C's
    cand["c13_c_range"] = ""
    if getattr(ctx, "tof_axis", None) is not None:
        cand["c13_test"] = cand["c13_band_source"] = ""
        return
    fact, note, src = c13_line_judge(ctx, cand.get("recs") or [], nmin)
    cand["c13_test"] = note
    cand["c13_band_source"] = src
    els = set(cand.get("matched_els") or ())
    labs = list(cand.get("matched_labels") or [])
    els.discard("C")
    if fact:
        els.add("C")
        if C13_LABEL not in labs:
            labs = [C13_LABEL] + labs
    else:
        labs = [x for x in labs if not _c_only_label(x)]
    cand["matched_els"], cand["matched_labels"] = els, labs


def _c_only_label(label: str) -> bool:
    """A line label that only 13C makes ('13C', '2x13C')."""
    return all(p.split("x")[-1] == C13_LABEL for p in str(label).split("+"))


def carbon_test(ctx, pair_key: tuple, cand_counts: dict) -> tuple:
    """(c): the observed PEAK's carbon count (``ctx.c13[pair_key]``) against the
    candidate's nC: ('contradicts' | 'agrees' | None, text). Skipped when the
    candidate's +1 line is < IC.C_MIN_13C_SHARE 13C (a carbon-free candidate IS
    tested). A count from rule C's single-spectrum form (`_single_count_held`) is
    judged at that form's own tolerance (`isosingle.c13_tol`), not at test (c)'s."""
    cobs = ctx.c13.get(pair_key)
    if not cobs or not np.isfinite(cobs.get("c", np.nan)):
        return None, ""
    share, _ = IC.c13_share(cand_counts)
    nC = int(cand_counts.get("C", 0))
    if nC > 0 and share < IC.C_MIN_13C_SHARE:
        return None, ""
    se = cobs.get("se") if np.isfinite(cobs.get("se", np.nan)) else 0.0
    if _single_count_held(ctx, pair_key):
        # a single-spectrum count (rule C's single form) excludes only outside that form's own tolerance
        from peaky.batch import isosingle as ISG
        tol = ISG.c13_tol(nC, se)
    else:
        tol = max(C_TOL_ABS, C_TOL_REL * nC, C_TOL_SE * se)
    if abs(cobs["c"] - nC) > tol:
        return "contradicts", f"13C reads {cobs['c']:.1f} C for {nC} (tol {tol:.1f}, {cobs['src']})"
    return "agrees", f"13C reads {cobs['c']:.1f} C for {nC}"


def _b_uninformative(ctx, o: dict, p: tuple) -> bool:
    """A file that says nothing about K's line either way: K's parent below the
    file's height gate, the observed (in-band) line below B_LINE_GATE_X x the
    gate, or the line peak a shoulder (within B_SHOULDER_FWHM FWHM of a peak >
    B_SHOULDER_X x taller)."""
    if o["h"] < ctx.gates[o["sid"]]:
        return True
    j = p[5]
    if p[4] and p[1] < B_LINE_GATE_X * ctx.gates[o["sid"]]:
        return True
    if p[4] and j >= 0:
        fa = ctx.files[o["sid"]]
        if fa.shoulder(j, B_SHOULDER_FWHM * ctx.fwhm(fa.mz[j]), B_SHOULDER_X):
            return True
    return False


def _line_off(fa, o: dict, p: tuple, L: dict) -> float:
    """Signed offset (Da) of the observed line peak from the nearest point of the predicted span (0 inside)."""
    x = fa.mz[p[5]] - o["mz"]
    lo, hi = min(L["span"][0], L["d"]), max(L["span"][1], L["d"])
    return 0.0 if lo <= x <= hi else (x - lo if x < lo else x - hi)


def _line_is_neighbour(ctx, okfiles: list, pair: dict, L: dict) -> str:
    """The in-band line is a neighbouring compound, not K's line, when its
    POOLED position (median over the files) is closer to another reading's
    committed, unrefuted M0 than to the prediction, within the position window.
    Returns the reason or ''. (The reference's TOF offset branch is not ported:
    a TOF-class source is not assessed.)"""
    if not okfiles:
        return ""
    xs, preds = [], []
    for o, p in okfiles:
        fa = ctx.files[o["sid"]]
        off = _line_off(fa, o, p, L)
        xs.append(float(fa.mz[p[5]]))
        preds.append(float(fa.mz[p[5]]) - off)
    if not len(ctx.m0_mz):
        return ""
    x = float(np.median(xs))
    d_line = abs(x - float(np.median(preds)))
    tol = ctx.tol_da(x, float(np.median([p[1] for _o, p in okfiles])))
    skip = {pair.get("pairkey")} | set(pair.get("own_pk", ()))
    lo = np.searchsorted(ctx.m0_mz, x - tol, "left")
    hi = np.searchsorted(ctx.m0_mz, x + tol, "right")
    for i in range(lo, hi):
        if ctx.m0_pk[i] not in skip and abs(ctx.m0_mz[i] - x) < d_line:
            return f"another reading's M0 ({ctx.m0_pk[i]}) sits closer"
    return ""


def twin_test(ctx, pair: dict, cand: dict, nmin: int) -> str:
    """(k), labelled-nitrate run, competitors only: a reading that can only be
    a 14N [M+NO3]- cluster (every plausible decomposition over the run's
    decomposition adducts is [M+NO3]-) implies its 15N twin (+D15N_TWIN Da) at
    >= the file's twin ratio x its height (detectable at DET_X x the gate; an
    occupant counts as present). Refuted when absent or too low in >=
    ABSENT_FRAC of >= ``nmin`` files. Returns the text or ''."""
    if not ctx.labelled or not ctx.twin_q or not cand.get("counts"):
        return ""
    if cand["adduct"] != "[M+NO3]-":
        return ""
    for d in ctx.decompositions(cand["counts"], cand["neutral"], cand["adduct"]):
        if d["ok"] and d["neutral"] and d["adduct"] != "[M+NO3]-":
            return ""
    n_test = n_bad = 0
    for o in pair["obs"]:
        q = ctx.twin_q.get(o["sid"])
        if not q:
            continue
        fa = ctx.files[o["sid"]]
        exp_h = o["h"] * q
        if exp_h < DET_X * ctx.gates[o["sid"]]:
            continue
        t = o["mz"] + D15N_TWIN
        if not fa.in_scan(t, t):
            continue
        st, hobs, _j = fa.probe((t, t), ctx.tol_da(o["mz"], exp_h), o["pid"], SHADOW_FWHM * ctx.fwhm(o["mz"]), exp_h)
        if st == "shadowed":
            continue
        n_test += 1
        if not (st in ("free", "occupied") and hobs >= BAND[0] * exp_h):
            n_bad += 1
    if n_test >= nmin and n_bad / n_test >= ABSENT_FRAC:
        return f"15N twin (+0.997, >= q_lo x) absent or too low in {n_bad}/{n_test} files"
    return ""


def q1_isotopes(ctx, pair: dict, cands: list, nmin: int) -> list:
    """The isotope tests of the committed reading (``cands[0]``) and every
    competitor, in place: ``recs`` (eval_candidate), ``a``, ``c`` / ``c_agree``,
    ``matched_els`` / ``matched_labels`` (on an Orbitrap batch with a stamped
    series: `isoseries.line_facts` for the full lines, else the vote and
    `c13_gate`), ``b`` (a candidate K's observed
    in-band line where J predicts nothing comparable: > B_FACTOR x, or, where K
    is the committed reading, > B_FACTOR_COMMITTED x; K must not be refuted by
    its own (a)/(c); the committed reading too can be refuted through a
    competitor's line, on B_FACTOR alone), ``k`` (competitors only) and ``contradicted`` = a or b
    or c or k."""
    obs = pair["obs"]
    pk = pair["pairkey"]
    series = getattr(ctx, "m10", None) if getattr(ctx, "tof_axis", None) is None else None
    if series is not None:
        from peaky.assignment.levels import isoseries as IS
    for c in cands:
        c["recs"] = eval_candidate(ctx, c, obs, pk, pair=pair)
        c["a"] = contradiction_a(c["recs"], nmin)
        c["b"] = []
        cv, ctext = carbon_test(ctx, pair["key"], c["counts"])
        c["c"] = ctext if cv == "contradicts" else ""
        if c["c"] and c is cands[0] and _single_count_held(ctx, pair["key"]):
            c["c"] = ""           # a single-spectrum count never refutes the committed reading here (its veto does)
        c["c_agree"] = ctext if cv == "agrees" else ""
        c["matched_els"], c["matched_labels"] = matched_elements(c["recs"], nmin)
        c["tested_labels"] = tested_labels(c["recs"], nmin)
        if series is not None:          # gradient step 3: the full lines' facts off the stamped series (M10)
            IS.line_facts(ctx, pair, c, nmin)
        else:
            c13_gate(ctx, c, nmin)      # the 13C gate: C only from a 13C line at S/N >= 10 in the run's own band
    from peaky.batch import isosingle as ISG
    if ISG.enabled():
        # the single-spectrum form of (a) (module note above single_spectrum_a): a1 refutes, stay1 says it stays; the
        # committed reading's own a1 is a lowering (only with the sub-option)
        for c in cands:
            c["a1"], c["stay1"] = single_spectrum_a(ctx, c, obs, nmin)
        if cands and not ISG.lowering():
            cands[0]["a1"] = []
    if cands and halo_joint_wanted(ctx, cands[0]):
        # the committed reading's merged Br / Cl lines against their merged heights (pass B, in memory only)
        cands[0]["halo_joint"] = halo_joint(ctx, cands[0], obs, nmin)
    for K in cands:
        if K["a"] or K["c"] or K.get("a1"):
            continue              # a reading its own (a)/(c) refutes does not vouch for a line
        for r in K["recs"]:
            L = r["L"]
            if L["ratio"] < B_MIN_RATIO and L["mode"] != "reagent14N":
                continue
            # an OBSERVED in-band line counts wherever it is seen, also below K's predicted detection
            consid = [(o, p) for o, p in zip(obs, r["per"]) if (p[3] and p[0] not in ("shadowed", "offscan")) or p[4]]
            if L["mode"] != "reagent14N":
                consid = [(o, p) for o, p in consid if not _b_uninformative(ctx, o, p)]
                okfiles = [(o, p) for o, p in consid if p[4]]
                if _line_is_neighbour(ctx, okfiles, pair, L):
                    continue
            else:
                okfiles = [(o, p) for o, p in consid if p[4]]
            if len(okfiles) < nmin or len(okfiles) < ABSENT_FRAC * len(consid):
                continue
            eff = min([ctx.eff.get(e, 1.0) for e in L["elements"]] or [1.0])
            for J in cands:
                if J is K:
                    continue
                if L["mode"] == "reagent14N" and any(z["mode"] == "reagent14N" for z in J["lines"]):
                    continue      # J carries the labelled atom too: it makes the 14N line (no upper bound)
                n_over = n_committed = 0
                rJs = []
                for o, p in okfiles:
                    x = ctx.files[o["sid"]].mz[p[5]] - o["mz"]          # the observed line, from the anchor
                    tol = max(ctx.tol_da(o["mz"], p[1]), B_SAME_LINE_FWHM * ctx.fwhm(o["mz"]))
                    rJ = sum(z["ratio"] for z in J["lines"]
                             if min(z["span"][0], z["d"]) - tol <= x <= max(z["span"][1], z["d"]) + tol)
                    rJs.append(rJ)
                    if p[1] > B_FACTOR * o["h"] * rJ * eff:
                        n_over += 1
                    elif K is cands[0] and p[1] > B_FACTOR_COMMITTED * o["h"] * rJ * eff:
                        n_over += 1           # in band for the committed reading (okfiles: p[4]), > 2x what J predicts
                        n_committed += 1
                if n_over / len(okfiles) >= ABSENT_FRAC and n_over >= nmin:
                    why = (f", > {B_FACTOR_COMMITTED:g}x what {J['name']} predicts in {n_committed}"
                           if n_committed else "")
                    J["b"].append(f"{L['label']} line at {np.median([p[1] / o['h'] for o, p in okfiles]):.3g}x seen in "
                                  f"{n_over}/{len(okfiles)} files (in band for {K['name']}{why}), predicts "
                                  f"{np.median(rJs):.2g}x")
    for c in cands:
        c["k"] = twin_test(ctx, pair, c, nmin) if c is not cands[0] else ""
    for c in cands:
        c["contradicted"] = bool(c["a"] or c["b"] or c["c"] or c["k"] or c.get("a1"))
    return cands


# ---------------------------------------------------------------------------
# isotope-line competitors
# ---------------------------------------------------------------------------
def isoline_competitors(ctx, pair: dict, nmin: int) -> tuple[list, set]:
    """'This peak is line L of committed reading P': listed when, in >= 1 file
    of the pair, a line of a committed, unrefuted reading P of ANOTHER neutral
    lands on the observed peak (P's position window) and predicts >= 1 /
    ISOLINE_LIST_X of its height. Tested in every file by P's predicted line
    there (P's own M0 in that file, else the tallest peak at P's position;
    none -> 0): EXCLUDED when the peak is > BAND[1] x the predicted line in >=
    ABSENT_FRAC of >= ``nmin`` files. Returns (competitors, the sids where some
    P line explains >= half the peak)."""
    n, _a = pair["key"]
    obs = pair["obs"]
    listed = {}
    for o in obs:
        ix = ctx.isolines.get(o["sid"])
        if not ix or not len(ix["c"]):
            continue
        reach = max(ctx.tol_da(o["mz"], 0.0), ISOLINE_REACH_FWHM * ctx.fwhm(o["mz"])) + ISOLINE_REACH_PAD
        lo = np.searchsorted(ix["c"], o["mz"] - reach, "left")
        hi = np.searchsorted(ix["c"], o["mz"] + reach, "right")
        for i in range(lo, hi):
            pk = ix["pk"][i]
            if pk == pair["pairkey"] or pk in pair.get("own_pk", ()) or ix["neutral"][i] == n:
                continue
            pmz, ph = ix["pos"][pk]
            exp_h = ph * ix["r"][i]
            tol = ctx.tol_da(o["mz"], exp_h)
            if not (pmz + ix["lo"][i] - tol <= o["mz"] <= pmz + ix["hi"][i] + tol):
                continue
            if exp_h * ISOLINE_LIST_X < o["h"]:
                continue
            key = (pk, ix["label"][i])
            if key not in listed:
                listed[key] = dict(pk=pk, label=ix["label"][i], ratio=float(ix["r"][i]), lo=float(ix["lo"][i]),
                                   hi=float(ix["hi"][i]), pmz=pmz, ppm=(o["mz"] - float(ix["c"][i])) / o["mz"] * 1e6)
    comps, explained = [], set()
    for (pk, lab), v in listed.items():
        n_ex = n_exp = 0
        ratios = []
        for o in obs:
            fa = ctx.files[o["sid"]]
            ix = ctx.isolines.get(o["sid"]) or {}
            pos = (ix.get("pos") or {}).get(pk)
            if pos is None:
                lo_, hi_ = fa.window(v["pmz"], ctx.tol_da(v["pmz"], 0.0))
                if hi_ > lo_ and not fa.art[lo_:hi_].all():     # an artifact is not P's M0
                    jj = lo_ + int(np.argmax(np.where(fa.art[lo_:hi_], -np.inf, fa.h[lo_:hi_])))
                    pos = (float(fa.mz[jj]), float(fa.h[jj]))
            exp_h = 0.0
            if pos is not None:
                e = pos[1] * v["ratio"]
                tol = ctx.tol_da(o["mz"], e)
                if pos[0] + v["lo"] - tol <= o["mz"] <= pos[0] + v["hi"] + tol:
                    exp_h = e
            ratios.append(exp_h / o["h"] if o["h"] > 0 else 0.0)
            if o["h"] > BAND[1] * exp_h:
                n_ex += 1
            else:
                n_exp += 1
                explained.add(o["sid"])
        excl = len(obs) >= nmin and n_ex >= nmin and n_ex / len(obs) >= ABSENT_FRAC
        pn, pa = pk.split("|", 1)
        comps.append(dict(name=f"{lab} line of {pn} {pa}", neutral=pn, adduct=pa, kind="isoline", ppm=v["ppm"],
                          excluded=excl, explained_files=n_exp, n_files=len(obs),
                          why=(f"isotope height: the peak is > {BAND[1]:g}x {pn} {pa}'s predicted {lab} line in "
                               f"{n_ex}/{len(obs)} files" if excl else
                               f"{lab} line of {pn} {pa} (pred/obs median {np.median(ratios):.2f}) explains >= half the "
                               f"peak in {n_exp}/{len(obs)} files; > {BAND[1]:g}x in {n_ex}")))
    return comps, explained
