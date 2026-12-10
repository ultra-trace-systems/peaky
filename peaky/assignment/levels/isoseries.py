"""The isotope-line fact read off the stamped batch time series (the level gradient, step 3: "M10").

On an Orbitrap batch a candidate's isotope line is a positive fact (its elements join ``matched_els``) when the line,
pooled over the files where it is predicted at S/N >= `SNR`, reads inside the run's own band for that line and
predicted-S/N bin. It replaces the 3-file vote of `lines.matched_elements` and the 13C gate (`lines.c13_gate`) for
every full Orbitrap line (13C, 2x13C, 34S, 37Cl, 81Br, 29Si, 30Si, 18O, 15N and their composites). It is a FACT
only: it never contradicts (test (a) stays the vote of `lines.contradiction_a`).

- **Files** (`StampedSeries`): every file of ``per_file/_batch_ts.parquet`` where the pair's committed M0 is stamped
  (role M0, neutral_formula|adduct = the pair), not only the files with a per-file ledger: the file where the ion's
  trace peaks is often not one of them. The parent in each file is that stamped row (its m/z, height, server S/N).
- **Pool**: the files where the predicted line S/N, the parent's server S/N x the raw line ratio, is >= `SNR`. No
  minimum file count. Sub-threshold spectra are never pooled: a line under ~S/N 7 is lost before peak picking and
  pooling such files reads the line low.
- **Reading** (`read_line`): in each pooled file the tallest non-artifact peak within ``ctx.tol_da`` of the line
  span. The file is untestable when the line is off its scan (`context.SCAN_MARGIN`), when only artifacts sit there,
  or when the peak is "occupied": an unrefuted other reading's M0, a reagent row, or another ion's iso_child. No peak
  there: height 0. R = sum h / sum (H_parent x ratio); R_main the same against the line's main component.
- **Band** (`calibrate`): per run and per (line label, bin of s_max -- the highest predicted S/N among the testable
  files -- [10, 15), [15, 30), [30, inf)): median +- `BAND_K` robust sd (1.4826 MAD, floored at `BAND_MIN_RSD`) of
  log R over the run's committed readings that ``refuted_readings`` does not refute, R > 0, >= `BAND_MIN_N` points.
  The bias of a line depends on its S/N (13C reads ~0.90 at S/N 10-12, ~0.94 above 15), so one band per run lets
  wrong carbon counts through. Fallbacks: the label's all-bin band, then the fixed `lines.BAND` (0.5-2x) of the
  efficiency-corrected prediction. Never fitted on truth.
- **Fact** (`line_facts`): R or R_main in band. C only from the line labelled '13C'; '2x13C' and composite lines
  never give C, and C-only labels are listed only when 13C passes.
- **The carbon range** (`c13_c_range`): the carbon counts the OBSERVED reading admits.
  A formula of nC' carbons predicts the 13C line (nC'/nC) x the prediction of nC (a single 13C substitution's ratio
  to the all-12C ion is exactly linear in the carbon count), so the same observed line reads R x nC/nC' as nC'. nC' is
  admitted when that reading (R or R_main, as `judge` reads a line) lies in the band that judged the line, OR in the
  band nC''s own line would have been judged by: nC''s predicted S/N is s_max x nC'/nC, which can fall in another
  predicted-S/N bin with a wider band (a formula with two carbons fewer predicts
  a weaker line and is judged by the wider [10, 15) band). Counts whose line would be predicted below S/N 10 are read
  only against the judging band (no band would judge them). The pool of files stays the one nC pooled, and the
  line's non-carbon components (2H, 15N, 17O under the 13C line) are scaled with it (they are small). The range is
  read off the reading itself, so a reading off the band's centre (the old flag assumed the centre) is handled
  exactly. 'Resolved' = the range is exactly {nC} (`c13_c_resolved`, kept for compatibility, derived from the
  range); otherwise the fact stays a 4a fact but reads `lines.C13_OPEN_KIND` ('13C line in band (count not
  resolved)') in ``c13_test`` and, through ``c13_c_resolved`` = False, in ``positive_fact`` and ``fact_kind``.
  (`c13_resolved`, the old band-centre +-2 C check, is kept as a function and no longer decides the label.)

A source whose time series is missing or carries no server S/N (a one-file source, a decoy arm, a fixture cut
without it) keeps the vote and the 13C gate. A TOF keeps `lines.tof_lines`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from peaky.assignment.levels import lines as LN

__version__ = "0.3.1"  # memory: StampedSeries builds its arrays column by column (no full-frame copy); no level moves
# 0.3.0: c13_c_range (the carbon counts the observed reading admits); 'resolved' = the range is {nC}
# 0.2.0: the 13C fact's honest label: '13C (+-2 C not excluded)' where its band admits nC +- 2
# 0.1.0: the level gradient step 3: the M10 isotope-line fact (Orbitrap; fact only)

SNR = LN.DET_SNR              # a file joins the pool at a predicted line S/N >= 10
BINS = (10.0, 15.0, 30.0, np.inf)   # the band's predicted-S/N bins (of s_max)
BAND_MIN_N = 15               # calibration points for an own band
BAND_MIN_RSD = 0.02           # the robust sd's floor (log R)
BAND_K = 4.0                  # median +- 4 robust sd
MAD_SIGMA = 1.4826
PEAK_CAP = 50                 # at most this many peaks are scanned in one line window
MZ_STRIDE = 4000.0            # the (file, m/z) search key: file x MZ_STRIDE + m/z
#: which band judged a line (``c13_band_source`` for the 13C line)
SRC_BIN, SRC_LABEL, SRC_FIXED = "m10-own-bin", "m10-own-label", "m10-fixed"
TS_NEED = ("sample_item_id", "mz", "height", "signal_to_noise", "role", "neutral_formula", "adduct", "ion_formula")
_ROLE = {"M0": 1, "iso_child": 2, "reagent": 3, "artifact": 4}


def s_bin(s: float) -> int:
    """The band bin of a predicted S/N (-1 below BINS[0])."""
    for i in range(len(BINS) - 1):
        if BINS[i] <= s < BINS[i + 1]:
            return i
    return -1


def band_of(points) -> tuple[float, float, int]:
    """(lo, hi, n) in log R: median +- BAND_K x max(BAND_MIN_RSD, 1.4826 MAD)."""
    lq = np.asarray(points, float)
    med = float(np.median(lq))
    rsd = max(BAND_MIN_RSD, float(MAD_SIGMA * np.median(np.abs(lq - med))))
    return med - BAND_K * rsd, med + BAND_K * rsd, int(len(lq))


def _codes(col: pd.Series):
    cat = pd.Categorical(col)
    return np.asarray(cat.codes), list(cat.categories)


def _codes_kept(col: pd.Series, keep: np.ndarray):
    """`_codes` of ``col[keep]`` without copying the column first: the column's sorted categories cut to the ones
    the kept rows use (a sorted list's subset is the sorted list of the subset), the kept rows' codes renumbered
    to them -- the same codes and categories as `_codes` of the kept rows."""
    cat = pd.Categorical(col)
    c = np.asarray(cat.codes)[keep]
    used = np.unique(c[c >= 0])
    remap = np.full(len(cat.categories) + 1, -1, np.int64)
    remap[used] = np.arange(len(used))
    return remap[c], [cat.categories[i] for i in used]


class StampedSeries:
    """Every peak of the stamped batch time series, sorted by (file, m/z), in compact arrays; the stamped M0 rows of
    each pair. Build with `from_frame`."""

    def __init__(self, d: pd.DataFrame):
        # memory: every array is read column by column and masked to the kept rows (a peak with a finite m/z and a
        # positive height) -- no copy of the whole frame (a 6 M-row composite series)
        mz_all = pd.to_numeric(d["mz"], errors="coerce").to_numpy(float)
        h_all = pd.to_numeric(d["height"], errors="coerce").to_numpy(float)
        keep = np.isfinite(mz_all) & (h_all > 0)
        F, self.sids = _codes_kept(d["sample_item_id"].astype(str), keep)
        MZ = mz_all[keep]
        o = np.lexsort((MZ, F))
        self.H = h_all[keep].astype(np.float32)[o]
        del h_all, mz_all
        self.SN = pd.to_numeric(d["signal_to_noise"], errors="coerce").to_numpy(float)[keep].astype(np.float32)[o]
        rc, rcat = _codes_kept(d["role"], keep)
        rl = np.array([_ROLE.get(str(x), 0) for x in rcat] + [0], np.int8)
        self.ROLE = rl[rc][o]
        nfc, nfs = _codes_kept(d["neutral_formula"], keep)
        adc, ads = _codes_kept(d["adduct"], keep)
        self._nf = {x: i for i, x in enumerate(nfs)}
        self._ad = {x: i for i, x in enumerate(ads)}
        self._nA = len(ads) + 1
        nfc = nfc.astype(np.int64)
        adc = adc.astype(np.int64)
        self.PK = np.where((nfc >= 0) & (adc >= 0), nfc * self._nA + adc, -1)[o]
        ionc, ions = _codes_kept(d["ion_formula"], keep)
        self.ion_cats = {x: i for i, x in enumerate(ions)}
        self.ION = ionc.astype(np.int32)[o]
        MZ = MZ[o]
        self.F = F[o].astype(np.int64)
        self.KEY = self.F.astype(float) * MZ_STRIDE + MZ
        nF = len(self.sids)
        st = np.searchsorted(self.F, np.arange(nF + 1))
        self.lo_mz = np.array([MZ[st[i]] if st[i + 1] > st[i] else np.nan for i in range(nF)])
        self.hi_mz = np.array([MZ[st[i + 1] - 1] if st[i + 1] > st[i] else np.nan for i in range(nF)])
        m0 = np.flatnonzero((self.ROLE == 1) & (self.PK >= 0))
        m0 = m0[np.argsort(self.PK[m0], kind="stable")]
        pks = self.PK[m0]
        cuts = np.flatnonzero(np.diff(pks)) + 1
        self.stamps = {int(g[0]): idx for g, idx in zip(np.split(pks, cuts), np.split(m0, cuts)) if len(g)}
        self.stamp_mz = {k: MZ[v] for k, v in self.stamps.items()}
        self.bands: dict = {}         # (label, bin | 'all') -> (lo, hi, n) in log R
        self.refuted_codes: set = set()

    @classmethod
    def from_frame(cls, ts: pd.DataFrame | None) -> "StampedSeries | None":
        """The index of a batch time series; None without one, without the server S/N, or with no peak."""
        if ts is None or not len(ts) or any(c not in ts.columns for c in TS_NEED):
            return None
        s = cls(ts[list(TS_NEED)])
        return s if len(s.F) else None

    def code(self, pairkey: str) -> int:
        """The code of a 'neutral|adduct' (-1 when the series never names it)."""
        n, _, a = str(pairkey).rpartition("|")
        i, j = self._nf.get(n), self._ad.get(a)
        return -1 if i is None or j is None else i * self._nA + j

    def codes(self, pairkeys) -> set:
        return {self.code(x) for x in pairkeys} - {-1}


def in_scope(L: dict) -> bool:
    """A line the test judges: a testable full line (not the 14N reagent line)."""
    return L.get("mode") == "full" and bool(L.get("testable"))


def read_line(ctx, S: StampedSeries, pairkey: str, ion, L: dict, own_codes: set) -> dict | None:
    """The pooled reading of line ``L`` anchored on pair ``pairkey``'s stamped M0 rows: {testable, R, R_main, n_pool,
    n_test, s_max, n_found} or {testable: False, why}; None when the pair is not stamped."""
    from peaky.assignment.levels import context as CX
    pkc = S.code(pairkey)
    rows = S.stamps.get(pkc)
    if rows is None or not len(rows):
        return None
    Hp = S.H[rows].astype(float)
    s = S.SN[rows].astype(float) * L["ratio"]
    mz = S.stamp_mz[pkc]
    f = S.F[rows]
    pool = np.isfinite(s) & (s >= SNR)
    if not pool.any():
        return dict(testable=False, n_pool=0, why=f"no file at predicted S/N >= {SNR:g}")
    Hp, mz, f, s = Hp[pool], mz[pool], f[pool], s[pool]
    lo_t = mz + min(L["span"][0], L["d"])
    hi_t = mz + max(L["span"][1], L["d"])
    tol = np.array([ctx.tol_da(m, h * L["ratio"]) for m, h in zip(mz, Hp)])
    inscan = (lo_t - tol >= S.lo_mz[f] + CX.SCAN_MARGIN) & (hi_t + tol <= S.hi_mz[f] - CX.SCAN_MARGIN)
    a = np.searchsorted(S.KEY, f * MZ_STRIDE + lo_t - tol, "left")
    b = np.searchsorted(S.KEY, f * MZ_STRIDE + hi_t + tol, "right")
    n = len(mz)
    best = np.full(n, -1)
    bh = np.full(n, -1.0)
    anyart = np.zeros(n, bool)
    for k in range(min(int((b - a).max()), PEAK_CAP)):
        j = a + k
        v = j < b
        jc = np.where(v, j, 0)
        art = v & (S.ROLE[jc] == 4)
        anyart |= art
        ok = v & ~art & (S.H[jc] > bh)
        best[ok] = jc[ok]
        bh[ok] = S.H[jc][ok]
    shadowed = (best < 0) & anyart
    absent = (best < 0) & ~anyart
    bc = np.where(best >= 0, best, 0)
    role, pk_at, ion_at = S.ROLE[bc], S.PK[bc], S.ION[bc]
    other_m0 = (role == 1) & (pk_at >= 0) & ~np.isin(pk_at, list(S.refuted_codes | own_codes) or [-9])
    occupied = (best >= 0) & (other_m0 | (role == 3) | ((role == 2) & (ion_at != S.ion_cats.get(ion, -2))))
    testable = inscan & ~shadowed & ~occupied
    if not testable.any():
        return dict(testable=False, n_pool=int(n), why="every pooled file untestable (scan edge / artifact / occupied)")
    h = np.where(absent, 0.0, np.maximum(bh, 0.0))[testable]
    e = Hp[testable].sum()
    R = float(h.sum() / (e * L["ratio"]))
    Rm = float(h.sum() / (e * L["ratio_main"])) if L.get("ratio_main", 0) > 0 else R
    return dict(testable=True, R=R, R_main=Rm, n_pool=int(n), n_test=int(testable.sum()),
                s_max=float(s[testable].max()), n_found=int((h > 0).sum()))


def band_for(ctx, S: StampedSeries, label: str, s_max: float, els) -> tuple[float, float, str, str]:
    """(lo, hi, text, source) of the band judging a line of ``label`` at ``s_max``."""
    bi = s_bin(s_max)
    x = S.bands.get((label, bi))
    if x is not None:
        return x[0], x[1], f"own bin {BINS[bi]:g}-{BINS[bi + 1]:g}, n={x[2]}", SRC_BIN
    x = S.bands.get((label, "all"))
    if x is not None:
        return x[0], x[1], f"own label, n={x[2]}", SRC_LABEL
    eff = min([(getattr(ctx, "eff", None) or {}).get(e, 1.0) for e in els] or [1.0])
    return (float(np.log(LN.BAND[0] * eff)), float(np.log(LN.BAND[1] * eff)),
            f"fixed {LN.BAND[0]:g}-{LN.BAND[1]:g}x", SRC_FIXED)


def c13_resolved(lo: float, hi: float, n_c) -> bool:
    """Does a 13C band (lo, hi in log R) exclude the carbon count n_c +- 2? nC' = n_c +- 2 reads at the band centre +
    log(nC' / n_c); excluded when both fall outside [lo, hi] (a count <= 0 has no 13C line: outside). False without a
    positive carbon count."""
    try:
        n = float(n_c)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(n) or n <= 0 or not (np.isfinite(lo) and np.isfinite(hi)):
        return False
    mid = 0.5 * (lo + hi)
    for k in (n - 2.0, n + 2.0):
        if k > 0 and lo <= mid + np.log(k / n) <= hi:
            return False
    return True


def c13_c_range(ctx, S: StampedSeries, r: dict, L: dict, n_c, n_max: int | None = None) -> list[int]:
    """The carbon counts nC' (sorted) the observed 13C reading ``r`` of an ion of ``n_c`` carbons admits: the reading
    R x n_c/nC' (or R_main x n_c/nC') lies in the band that judged the line (``r['s_max']``) or in the band of nC''s
    own predicted S/N, s_max x nC'/n_c (where that is >= SNR). [] without a positive carbon count or a testable,
    positive reading. Counts 1 .. ``n_max`` (default 4 n_c + 10) are tried."""
    try:
        n = int(round(float(n_c)))
    except (TypeError, ValueError):
        return []
    if n <= 0 or not r or not r.get("testable") or not r.get("R", 0) > 0:
        return []
    R, Rm, s0 = float(r["R"]), float(r.get("R_main") or r["R"]), float(r["s_max"])
    lo0, hi0, _t, _s = band_for(ctx, S, L["label"], s0, L["elements"])
    out = []
    for k in range(1, (n_max or 4 * n + 10) + 1):
        f = n / k
        lr = np.log(R * f)
        lm = np.log(Rm * f) if Rm > 0 else -np.inf
        ok = (lo0 <= lr <= hi0) or (lo0 <= lm <= hi0)
        sk = s0 * k / n
        if not ok and sk >= SNR:
            lo, hi, _t, _s = band_for(ctx, S, L["label"], sk, L["elements"])
            ok = (lo <= lr <= hi) or (lo <= lm <= hi)
        if ok:
            out.append(k)
    return out


def c_range_text(counts) -> str:
    """'11-16' for a run of carbon counts ('13' for one, '8-10,12' with a gap; '' for none)."""
    ks = sorted(set(int(k) for k in counts or ()))
    runs, start = [], None
    for i, k in enumerate(ks):
        if start is None:
            start = k
        if i + 1 == len(ks) or ks[i + 1] != k + 1:
            runs.append(f"{start}" if start == k else f"{start}-{k}")
            start = None
    return ",".join(runs)


def c_range_resolved(counts, n_c) -> bool:
    """'Resolved': the admitted carbon range is exactly {n_c}."""
    try:
        return sorted(set(int(k) for k in counts or ())) == [int(round(float(n_c)))]
    except (TypeError, ValueError):
        return False


def judge(ctx, S: StampedSeries, r: dict | None, L: dict) -> tuple[bool, str, str]:
    """(fact, note, band source) of one line reading."""
    if r is None or not r.get("testable"):
        return False, f"no {L['label']} fact: " + (r or {}).get("why", "the pair is not stamped in the series"), ""
    lo, hi, btxt, src = band_for(ctx, S, L["label"], r["s_max"], L["elements"])
    R, Rm = r["R"], r["R_main"]
    lr = np.log(R) if R > 0 else -np.inf
    lm = np.log(Rm) if Rm > 0 else -np.inf
    where = (f"pooled {R:.3g} over {r['n_test']} files at predicted S/N >= {SNR:g} (s_max {r['s_max']:.0f}, "
             f"band {np.exp(lo):.2f}-{np.exp(hi):.2f}, {btxt})")
    if R > 0 and ((lo <= lr <= hi) or (lo <= lm <= hi)):
        return True, f"{L['label']} in band: {where}", src
    what = "absent" if R == 0 else ("above band" if lr > hi else "below band")
    return False, f"no {L['label']} fact: {what}, {where}", src


def calibrate(ctx, S: StampedSeries, per_file: dict, facts: pd.DataFrame, refuted: set) -> None:
    """The run's bands, in place on ``S.bands``: one log R point per committed, unrefuted reading (with an
    assigned file) and in-scope line label, R > 0; per (label, bin) and per label with >= BAND_MIN_N points."""
    from peaky.assignment.levels import context as CX
    from peaky.assignment.levels import space as SP
    S.refuted_codes = S.codes(refuted)
    pts: dict = {}
    for (n, a), pr in CX.pairs_from_files(per_file, facts).items():
        pk = f"{n}|{a}"
        if pk in refuted or not pr["obs"]:
            continue
        cnt = SP.ion_counts_of(n, a, pr["ion"])
        if not cnt:
            continue
        own = S.codes({pk} | set(pr.get("own_pk", ())))
        for L in ctx.lines(cnt, ctx.fwhm(pr["mz"]), CX._anchor_shift(pr["mz"], n, a)):
            if not in_scope(L):
                continue
            r = read_line(ctx, S, pk, pr["ion"], L, own)
            if r and r["testable"] and r["R"] > 0:
                pts.setdefault(L["label"], []).append((s_bin(r["s_max"]), float(np.log(r["R"]))))
    S.bands = {}
    for lab, v in pts.items():
        allp = [x for _b, x in v]
        if len(allp) >= BAND_MIN_N:
            S.bands[(lab, "all")] = band_of(allp)
        for bi in range(len(BINS) - 1):
            p = [x for b, x in v if b == bi]
            if len(p) >= BAND_MIN_N:
                S.bands[(lab, bi)] = band_of(p)


def prepare(ctx, ts: pd.DataFrame | None, per_file: dict, facts: pd.DataFrame, refuted: set):
    """The source's series index with its calibrated bands (``ctx.m10``); None on a TOF or without a usable series."""
    if getattr(ctx, "tof_axis", None) is not None:
        return None
    S = StampedSeries.from_frame(ts)
    if S is None:
        return None
    calibrate(ctx, S, per_file, facts, refuted)
    return S


def line_facts(ctx, pair: dict, c: dict, nmin: int) -> None:
    """A candidate's matched elements and labels by the series test, in place (``matched_els``,
    ``matched_labels``, ``c13_test``, ``c13_band_source``, ``c13_c_range``: the carbon range the 13C reading admits
    where the 13C line is a fact (`c13_c_range`, as `c_range_text`; else ''), ``c13_c_resolved``: True / False where it
    is a fact -- is that range exactly {nC}? -- else None). Lines out of scope (the 14N reagent line) keep the vote
    (`lines.matched_elements`)."""
    S = ctx.m10
    own = S.codes({pair["pairkey"]} | set(pair.get("own_pk", ())))
    scope = set()
    passed = []
    c13_note, c13_src, c13_res, c13_rng = "", "", None, ""
    for L in c["lines"]:
        if not in_scope(L):
            continue
        scope.add(id(L))
        r = read_line(ctx, S, pair["pairkey"], pair["ion"], L, own)
        ok, note, src = judge(ctx, S, r, L)
        if L["label"] == LN.C13_LABEL:
            c13_note, c13_src = note, src
            if ok:
                nC = (c.get("counts") or {}).get("C")
                ks = c13_c_range(ctx, S, r, L, nC)
                c13_res = c_range_resolved(ks, nC)
                c13_rng = c_range_text(ks)
                head = f"{LN.C13_LABEL} in band: "
                body = note[len(head):] if note.startswith(head) else note
                c13_note = (head if c13_res else f"{LN.C13_OPEN_KIND}: ") + body + \
                    f"; carbon range admitted {c13_rng} (formula {nC}{': count resolved' if c13_res else ''})"
        if ok:
            passed.append(L)
    els, labs = LN.matched_elements([r for r in c.get("recs") or [] if id(r["L"]) not in scope], nmin)
    els = set(els)
    c13_in_scope = any(LN._c_only_label(L["label"]) for L in c["lines"] if id(L) in scope)
    c13_pass = any(L["label"] == LN.C13_LABEL for L in passed)
    if c13_in_scope:
        els.discard("C")
        labs = [x for x in labs if not LN._c_only_label(x)]
    for L in passed:
        if LN._c_only_label(L["label"]):
            if c13_pass:
                labs.append(L["label"])
            continue
        els.update(e for e in L["elements"] if e != "C")
        labs.append(L["label"])
    if c13_pass:
        els.add("C")
    c["matched_els"], c["matched_labels"] = els, labs
    c["c13_test"], c["c13_band_source"] = c13_note, c13_src
    c["c13_c_resolved"] = c13_res if c13_pass else None
    c["c13_c_range"] = c13_rng if c13_pass else ""
