"""A TOF batch's mass axis extended by its own peaks: a ladder self-calibration (batch.tofaxis' second source).

The reference-ion axis (batch.tofaxis) is fitted on the reagent's formula-certain list, which ends near m/z 308
(the heaviest nitrate analyte ion of the list), and a cold chamber run sees only two to five of its ions. Beyond
the list the axis is held flat while the raw offsets keep rising (a chamber nitrate TOF bench read +8 ppm at m/z 375,
+14 at 475 and +16 at 575 against a +3.2 ppm constant), and with fewer than three usable ions nothing is fitted at
all. This module measures the axis on the batch's OWN persistent peaks, using nothing but the run's declared
chemistry (its context profile and the reagent profile's analyte channels):

  clusters   the probe time series (raw m/z) chained at <= GAP_PPM gaps, one peak per spectrum (its highest);
             a cluster is offered when present in >= OCC_MIN of the spectra, its cross-spectrum scatter (1.4826 MAD)
             is <= MAX_SPREAD_PPM and its m/z is within [MZ_MIN, MZ_MAX_SELFCAL] (the space is enumerated no
             further: it grows ~ m^4, and the ladder cannot climb that far)
  candidates every ion composition the context admits (`space`: its element caps, min_C_for, ratio windows,
             closed shell) under every analyte channel of the reagent profile (`channels`, from
             chemistry.ADDUCT_GROUPS; a channel with no ion composition fails the whole calibration closed),
             deduplicated by ion composition ([M-H]- of X + HNO3 is [M+NO3]- of X)
  competitors the same caps on widened windows (LOOSE_*), half-integer-DBE radicals, no min_C_for; plus the
             carried-over reagent's cluster channel (tofaxis.CARRY_ADDUCT on a nitrate-free negative reagent), the
             81Br / 37Cl isotopologue of every Br / Cl ion, and the reagent's (and carry-over) formula-certain list
  seed       the usable reference ions (tofaxis.usable == '' and kept by its fit), even one or two of them, at
             REF_WEIGHT; with none the centre is 0 and the window NOSEED_W_PPM
  ladder     at most MAX_ITER rounds: centre = the current fit, continued past its span at its end slope (capped
             at SLOPE_CAP ppm/Da for at most CONT_MAX_DA); window W(m) = max(WMIN_PPM, KSIG x hypot(sigma, GROW x
             distance beyond the span)), no selection where W > WMAX_PPM. A cluster is a self-calibrant when exactly
             one competitor ion lies within +-W of its centre-corrected position, that ion is a strict candidate
             with C >= MIN_C (small formulas pass every ratio window), its own M+1 reads within [ISO_LO, ISO_HI] x
             its predicted 13C ratio (or is absent where that line would sit under the floor), and it is not the
             13C line of an observed M-1 neighbour (predicted 13C height x the run's measured M+1 excess >=
             NEIGHBOUR_13C_SHARE of its own). Refit (`fit_points`), repeat; a calibrant set that repeats keeps the
             intersection of the cycle's sets, refits once and stops
  model      FORMS (tofaxis): the simplest that predicts held-out calibrants; a richer one only when its weighted
             median absolute leave-one-out error is <= LOO_GAIN x the simpler's (a median, so one blend cannot
             choose the shape); outliers beyond CLIP_K robust sigmas are clipped before the comparison
  density    first, before any of the above is built: a context too dense to make a peak unique (`density`: the
             share of strict ion compositions near m/z DENSITY_MZ with no other within +-DENSITY_PPM, measured on that
             window alone, < DENSE_MIN_UNIQUE) is not self-calibrated at all, with or without a reference axis --
             there a "unique" peak is unique only by what the space leaves out (the built-in contexts read 0.985 for a
             clean chamber, <= 0.05 for every other one; an ambient field TOF's ladder found 0 and 3 calibrants)
  adoption   `adopt`: with a reference axis, >= MIN_SELF self-calibrants reaching >= MIN_REACH_DA beyond its span
             and >= REF_AGREE_SHARE of the reference ions within max(REF_AGREE_K sigma, REF_AGREE_MIN_PPM) of their
             leave-one-out prediction (the axis refitted without that ion: the seeds weigh REF_WEIGHT, so the fit
             through them would agree with them by construction); with none, >= NOREF_MIN_SELF self-calibrants spread
             over >= NOREF_MIN_SPREAD_DA with a leave-one-out sigma <= NOREF_MAX_LOO_PPM (over every calibrant, the
             clipped ones included: a sigma of the survivors alone would flatter the scope) in a sparse context.
             Not adopted, the reference axis stands byte for byte; the reason is recorded either way.

An adopted axis is a tofaxis.TofAxis with its `form`, `coef` (the form's intercept is coef[0]; `a` is the axis's
representative centre, the weighted median of its centre over the kept points, which a reader of the record and the
levels' m/z-free run window take), capped continuation and the levels' 'self-calibrated' scope (the reference span, the self-calibrants' leave-one-out sigma and each one's leave-one-out shift): a level-5
mass inside the self-extended span needs held-out self-calibrants that predict to within
tofaxis.SELF_SCOPE_MAX_SIGMA_PPM, and a self-calibrant is never judged on the zero it made for itself.

Why it is safe where it abstains: on an ambient-air field TOF (S, Si, Cl, Br, N <= 3) almost no peak above m/z 200 is
unique within a few ppm (the context reads 0.04 at m/z 300), so the step stops at the density test before it builds
anything -- the ladder there found 0 (nitrate) and 3 (bromide) calibrants, never enough, while the context's space
to m/z 1000 alone took 2 GB -- and today's axis stands. Uniqueness is only as good as the context's formula space is complete, which is why
the competitor windows are wider than the candidates' and why radicals stay in: without them a radical's peak is
taken for a closed-shell ion.

Recorded as batch_summary['mass_axis']['tof_selfcal'] (`run`'s record) and tables/tof_selfcal.csv.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from peaky.batch import tofaxis as TA
from peaky.chem import chemistry as C
from peaky.chem import contexts as X

__version__ = "0.1.2"  # the run profile's small-acid band read as competitors (never calibrants); 0.1.1 the formula space bounded at MZ_MAX_SELFCAL and a dense context refused before it is built;
                       #   `a` is the axis's representative centre; the reference ions judged at their leave-one-out
                       #   prediction; the leave-one-out sigma over every calibrant, the clipped ones included
__all__ = ["run", "channels", "space", "clusters", "fit_points", "ladder", "adopt", "density"]

GAP_PPM = 6.0                 # clusters: chain sorted raw m/z at gaps up to this
OCC_MIN = 0.8                 # present in >= this share of the spectra
MAX_SPREAD_PPM = 4.0          # cross-spectrum scatter (1.4826 MAD) at most this
MZ_MIN = 100.0                # no calibrant below this m/z (the reagent's own region)
#: no calibrant above this m/z, and the formula space is enumerated no further: the space grows ~ m^4 (a clean-chamber
#: context holds 43 k strict ion compositions to m/z 700, 0.5 M to 1600; the competitor set ~2.5x that) while the
#: ladder's calibrants end near m/z 400-450 (its window outgrows WMAX_PPM ~130 Da past its span each round). A batch's
#: persistent clusters reach m/z 2000 on a chamber nitrate TOF bench: enumerated to there, the space alone took ~1 GB
MZ_MAX_SELFCAL = 700.0
WMIN_PPM = 6.0                # narrowest selection half-window
WMAX_PPM = 12.0               # no selection where the axis is this uncertain
GROW = TA.GROWTH_PPM_PER_DA   # ppm/Da: the axis uncertainty growth beyond the calibrated span
KSIG = 3.0
NOSEED_W_PPM = 20.0           # no reference ion at all: centre 0, this half-window (unique only where the space is sparse)
SIGMA_SEED_PPM = TA.SIGMA_FLOOR_PPM   # the sigma of a seed of one or two reference ions
MIN_C = 3                     # a calibrant's neutral needs C >= 3: below it no ratio window tests a formula
ISO_LO, ISO_HI = 0.5, 3.0     # own M+1 / predicted 13C ratio (a TOF's M+1 runs ~1.3-2x high: unresolved neighbours)
ISO_WIN_PPM = 12.0            # the own M+1 line is looked for within max(W, this) of its position
ISO_FLOOR_X = 3.0             # an absent M+1 refutes only where predicted above this x the height floor
NEIGHBOUR_13C_SHARE = 0.3     # 13C-of-neighbour veto: predicted 13C height >= this share of the cluster's
M1_EXCESS_DEFAULT = 1.5       # the run's M+1 excess before it is measured ...
M1_EXCESS_RANGE = (1.0, 3.0)  # ... clipped to this, measured on >= M1_EXCESS_MIN_N calibrants with an M+1
M1_EXCESS_MIN_N = 5
M_PER_C_UPPER = 14.0          # an M-1 neighbour with no candidate: C ~ m/z / 14 (a CH2 chain: an upper estimate)
SLOPE_CAP = 0.1               # ppm/Da: the continuation's end slope at most this ...
CONT_MAX_DA = 60.0            # ... for at most this many Da beyond the last (first) calibrant, then held
REF_WEIGHT = 4.0              # a reference ion weighs this many self-calibrants
MAX_ITER = 12
LOO_GAIN = 0.9
FORM_MIN_N = {"const": 3, "line": 4, "tof2": 5, "tof3": 8}
CLIP_K, CLIP_MIN_PPM, FIT_SIGMA_FLOOR = 3.0, 2.0, 1.0
MIN_SELF = 5                  # adoption with a reference axis ...
MIN_REACH_DA = 30.0
REF_AGREE_K, REF_AGREE_MIN_PPM, REF_AGREE_SHARE = 2.5, 3.0, 0.8
NOREF_MIN_SELF = 8            # ... and with none
NOREF_MAX_LOO_PPM = 2.0
NOREF_MIN_SPREAD_DA = 100.0
DENSITY_MZ, DENSITY_HALF_DA, DENSITY_PPM = 300.0, 10.0, 8.0
DENSE_MIN_UNIQUE = 0.6        # share of strict ion compositions near m/z 300 unique within +-8 ppm
#: the competitor windows: the context's ratio windows widened (H/C x LOOSE_HC, O/C + LOOSE_OC, N/C + LOOSE_NC,
#: DBE/C + LOOSE_DBE, all lower bounds but H/C opened to 0); C1-C2: O <= 2C + 3, N <= C + 2
LOOSE_HC = (0.7, 1.1)
LOOSE_OC, LOOSE_NC, LOOSE_DBE = 0.5, 0.3, 0.25
#: the neutral element box that is enumerated, each clamped to the context's cap: a cap above it (a chamber's
#: unset Cl / Br) is enumerated to this many; a context opening F, P or I in a neutral is not enumerated at all
HARD_CAPS = {"N": 3, "S": 2, "Si": 2, "Cl": 2, "Br": 2}
NEUTRAL_ELS = ("C", "H", "N", "O", "S", "Si", "Cl", "Br")
ION_ELS = ("C", "H", "N", "^N", "O", "S", "Si", "Cl", "Br", "I")
ISO_SHIFT = {"Br": 80.9162897 - C.M["Br"], "Cl": 36.96590259 - C.M["Cl"]}
SAME_DA = 1e-7                # two computed masses this close are one ion composition
C13 = 1.0033548378


# --------------------------------------------------------------------------- channels and formula space
def channels(reagent) -> tuple[list | None, str]:
    """The reagent profile's analyte channels as [(label, group, charge)], or (None, why) when the profile does not
    resolve or a channel has no ion composition the formula layer can write (fail closed: a channel the space
    cannot represent would hide competitors)."""
    from peaky.chem import profiles as PR
    try:
        prof = reagent if hasattr(reagent, "adducts") else PR.resolve(str(reagent))
    except (KeyError, ValueError) as exc:
        return None, f"reagent profile {reagent!r} not resolved ({exc})"
    sign = {"-": -1, "+": 1}.get(str(prof.polarity))
    if sign is None or not prof.adducts:
        return None, f"reagent profile {prof.name!r}: no polarity or no analyte channel"
    out = []
    for a in prof.adducts:
        try:
            g, q = C.adduct_group(a), C.adduct_charge(a)
        except ValueError:
            return None, f"analyte channel {a} has no ion composition"
        if q != sign or any(el not in ION_ELS for el in g):
            return None, f"analyte channel {a} is not representable ({'charge' if q != sign else 'element'})"
        out.append((a, g, q))
    return out, ""


def _caps(profile) -> tuple[dict | None, str]:
    """The enumerated neutral caps (HARD_CAPS-clamped), or (None, why) for a context that opens F or P in a neutral
    (not enumerated: fail closed). Iodine is never enumerated in a neutral -- 127I is monoisotopic and a covalent-I
    neutral is degenerate with an iodide reagent cluster (the ambient context's max_I = 0 for that reason)."""
    for el in ("F", "P"):
        if int(getattr(profile, f"max_{el}", 0) or 0) > 0:
            return None, f"the context opens {el} in a neutral: its formula space is not enumerated"
    caps = {el: min(int(getattr(profile, f"max_{el}", 0) or 0), HARD_CAPS[el]) for el in HARD_CAPS}
    return caps, ""


def _band_kind(profile) -> str | None:
    """'strict' / 'loose' when the run's profile carries the C3-C4 small-acid band (contexts.small_acid_band_applies;
    on a negative-mode TOF run the STRICT, CHO-only band -- contexts.run_profile), None without it."""
    if not getattr(profile, "small_acid_band", False):
        return None
    return "strict" if getattr(profile, "small_acid_band_strict", False) else "loose"


def _band_covers(band, cc, hh, oo, dbe, n, s, si, cl, br, hc, oc, dc):
    """The neutrals of one heteroatom block the run's small-acid band reads inside the windows widened by
    contexts.SMALL_ACID_WINDOWS (vectorised contexts.small_acid_band_applies + vk_windows): 3 <= Ceff <= 4, no N,
    H >= 1, 2 <= O <= 2 Ceff, DBE >= 1, CHO only on the strict band. They join the COMPETITOR set only: a peak the
    run itself may read as malonic / maleic / malic-type acid is not unique by its mass, so it never calibrates;
    no band formula is offered as a calibrant (its relaxed window is the less-tested reading)."""
    if n or (band == "strict" and (s or si or cl or br)):
        return np.zeros(cc.shape, bool)
    ce, he = cc + si, hh + cl + br
    cef = np.maximum(ce, 1)
    w = {k: (lo, hi) for k, (lo, hi) in X.SMALL_ACID_WINDOWS.items()}
    h_lo = min(hc[0], w["h_to_c"][0]) if w["h_to_c"][0] is not None else hc[0]
    o_hi = max(oc[1], w["o_to_c"][1]) if w["o_to_c"][1] is not None else oc[1]
    d_hi = max(dc[1], w["dbe_to_c"][1]) if w["dbe_to_c"][1] is not None else dc[1]
    return ((ce >= 3) & (ce <= 4) & (hh >= 1) & (oo >= 2) & (oo <= 2 * ce) & (dbe >= 1)
            & (he / cef >= h_lo) & (he / cef <= hc[1]) & (oo / cef >= oc[0]) & (oo / cef <= o_hi)
            & (dbe / cef >= dc[0]) & (dbe / cef <= d_hi))


def space(profile, mz_hi: float, *, loose: bool, shift_min: float = -20.0) -> dict:
    """Every neutral of the context profile's element box (`HARD_CAPS`-clamped) with a neutral mass up to
    mz_hi - shift_min: {element: int16 array, 'M': float64, 'radical': bool}. Strict (``loose`` False): the context's
    ratio windows (Ceff >= 3, Ceff = C + Si, Heff = H + halogens), C1-C2 with O <= 2C + 2 and N <= C + 1, min_C_for,
    integer DBE >= 0. Loose: the LOOSE_* windows, half-integer DBE admitted, no min_C_for -- a superset."""
    caps, why = _caps(profile)
    if caps is None:
        raise ValueError(why)
    hc, oc, nc, dc = (tuple(getattr(profile, k)) for k in ("h_to_c", "o_to_c", "n_to_c", "dbe_to_c"))
    if loose:
        hc = (hc[0] * LOOSE_HC[0], hc[1] * LOOSE_HC[1])
        oc, nc, dc = (0.0, oc[1] + LOOSE_OC), (0.0, nc[1] + LOOSE_NC), (0.0, dc[1] + LOOSE_DBE)
    mmax = float(mz_hi) - float(shift_min)
    min_c = {} if loose else dict(getattr(profile, "min_C_for", {}) or {})
    band = _band_kind(profile)
    cmax = int(mmax // 12)
    mH, mO = C.M["H"], C.M["O"]
    parts = []
    for n, s, si, cl, br in itertools.product(*(range(caps[e] + 1) for e in ("N", "S", "Si", "Cl", "Br"))):
        cmin = max([1] + [int(min_c.get(e, 0)) for e, k in (("Cl", cl), ("Br", br), ("Si", si)) if k])
        base = n * C.M["N"] + s * C.M["S"] + si * C.M["Si"] + cl * C.M["Cl"] + br * C.M["Br"]
        if cmin > cmax or base + 12 * cmin > mmax:
            continue
        c = np.arange(cmin, cmax + 1)
        omax = int(max(0.0, mmax - base) // mO)
        hmax = 2 * (cmax + si) + 2 + n
        cc, oo, hh = np.meshgrid(c, np.arange(omax + 1), np.arange(hmax + 1), indexing="ij")
        cc, oo, hh = cc.ravel(), oo.ravel(), hh.ravel()
        mass = 12.0 * cc + hh * mH + oo * mO + base
        ok = mass <= mmax
        ce, he = cc + si, hh + cl + br
        dbe = ce - he / 2.0 + n / 2.0 + 1.0
        ok &= dbe >= 0
        rad = (dbe % 1.0) != 0
        if not loose:
            ok &= ~rad
        big = ce >= 3
        cef = np.maximum(ce, 1)
        inwin = ((he / cef >= hc[0]) & (he / cef <= hc[1]) & (oo / cef >= oc[0]) & (oo / cef <= oc[1])
                 & (n / cef <= nc[1]) & (dbe / cef >= dc[0]) & (dbe / cef <= dc[1]))
        if loose and band:
            inwin |= _band_covers(band, cc, hh, oo, dbe, n, s, si, cl, br, hc, oc, dc)
        ok &= ~big | inwin
        extra = 1 if loose else 0
        ok &= big | ((oo <= 2 * cc + 2 + extra) & (n <= cc + 1 + extra))
        k = np.flatnonzero(ok)
        if not len(k):
            continue
        parts.append(dict(C=cc[k], H=hh[k], N=np.full(len(k), n), O=oo[k], S=np.full(len(k), s),
                          Si=np.full(len(k), si), Cl=np.full(len(k), cl), Br=np.full(len(k), br),
                          M=mass[k], radical=rad[k]))
    if not parts:
        return {e: np.zeros(0, np.int16) for e in NEUTRAL_ELS} | {"M": np.zeros(0), "radical": np.zeros(0, bool)}
    out = {e: np.concatenate([p[e] for p in parts]).astype(np.int16) for e in NEUTRAL_ELS}
    out["M"] = np.concatenate([p["M"] for p in parts])
    out["radical"] = np.concatenate([p["radical"] for p in parts])
    return out


def _ions(sp: dict, chans, mz_lo: float, mz_hi: float) -> dict:
    """The ions of neutrals ``sp`` under ``chans`` [(label, group, charge)] inside [mz_lo, mz_hi]: ion element counts
    (ION_ELS), m/z from those counts (so one composition reached through two channels has one mass), the channel
    index and the neutral's index."""
    n = len(sp["M"])
    mass = np.array([C.M[e] for e in ION_ELS])
    cols = []
    for ci, (_lab, grp, q) in enumerate(chans):
        cnt = np.zeros((n, len(ION_ELS)), np.int16)
        for j, e in enumerate(ION_ELS):
            if e in sp:
                cnt[:, j] = sp[e]
            cnt[:, j] += int(grp.get(e, 0))
        mz = cnt.astype(float) @ mass - q * C.M_E
        ok = (cnt >= 0).all(axis=1) & (mz >= mz_lo) & (mz <= mz_hi)
        k = np.flatnonzero(ok)
        cols.append((cnt[k], mz[k], np.full(len(k), ci, np.int16), k))
    cnt = np.concatenate([c[0] for c in cols]) if cols else np.zeros((0, len(ION_ELS)), np.int16)
    return dict(counts=cnt, mz=np.concatenate([c[1] for c in cols]) if cols else np.zeros(0),
                channel=np.concatenate([c[2] for c in cols]) if cols else np.zeros(0, np.int16),
                neutral=np.concatenate([c[3] for c in cols]) if cols else np.zeros(0, int))


def _unique_sorted(mz: np.ndarray, order_key=None) -> np.ndarray:
    """Indices of one entry per ion composition (masses within SAME_DA), sorted by m/z; among equals the first by
    ``order_key`` (the reagent's channel order: its cluster channel names the ion)."""
    if not len(mz):
        return np.zeros(0, int)
    o = np.lexsort((order_key, mz)) if order_key is not None else np.argsort(mz, kind="stable")
    m = mz[o]
    keep = np.r_[True, np.diff(m) > SAME_DA]
    return o[keep]


def m1_ratio(cnt: np.ndarray) -> np.ndarray:
    """Predicted M+1 / M0 of ion counts (ION_ELS order): 13C, 2H, 15N, 17O, 33S, 29Si."""
    e = {k: cnt[..., j].astype(float) for j, k in enumerate(ION_ELS)}
    return (0.010816 * e["C"] + 0.000115 * e["H"] + 0.003640 * e["N"] + 0.000380 * e["O"] + 0.0079 * e["S"]
            + 0.0507 * e["Si"])


def build_sets(profile, chans, reagent, mz_lo: float, mz_hi: float) -> tuple[dict, np.ndarray]:
    """(strict candidates {mz, counts, channel, neutral counts}, sorted competitor m/z) over [mz_lo, mz_hi]."""
    shift_min = min(sum(C.M[e] * k for e, k in g.items()) for _l, g, _q in chans) - 1.0
    st = space(profile, mz_hi, loose=False, shift_min=shift_min)
    si = _ions(st, chans, mz_lo, mz_hi)
    u = _unique_sorted(si["mz"], si["channel"])
    strict = dict(mz=si["mz"][u], counts=si["counts"][u], channel=si["channel"][u],
                  neutral=np.stack([st[e][si["neutral"][u]] for e in NEUTRAL_ELS], axis=1) if len(u)
                  else np.zeros((0, len(NEUTRAL_ELS)), np.int16))
    del st, si
    comp_chans = list(chans)
    if TA.probe_extra(reagent) is not None and TA.CARRY_ADDUCT not in {c[0] for c in chans}:
        comp_chans.append((TA.CARRY_ADDUCT, C.adduct_group(TA.CARRY_ADDUCT), -1))
    lp = space(profile, mz_hi, loose=True, shift_min=shift_min)
    li = _ions(lp, comp_chans, mz_lo - 2.1, mz_hi)
    del lp
    parts = [li["mz"]]
    for el, d in ISO_SHIFT.items():               # the 81Br / 37Cl isotopologue lines of every Br / Cl ion
        j = ION_ELS.index(el)
        sel = li["counts"][:, j] >= 1
        parts.append(li["mz"][sel] + d)
    del li
    parts.append(_reference_mz(reagent))
    comp = np.concatenate(parts)
    comp = comp[(comp >= mz_lo) & (comp <= mz_hi)]
    comp = comp[_unique_sorted(comp)]
    return strict, comp


def _reference_mz(reagent) -> np.ndarray:
    """The reagent's (and a nitrate-free negative reagent's carried-over nitrate core's) formula-certain ions:
    inorganic clusters the enumerated space (C >= 1) does not hold."""
    from peaky.chem import reference_ions as RI
    out = []
    for t in (_safe_refs(RI, reagent), TA.probe_extra(reagent)):
        if t is not None and "mz_theory" in t:
            out.append(pd.to_numeric(t["mz_theory"], errors="coerce").dropna().to_numpy(float))
    return np.concatenate(out) if out else np.zeros(0)


def _safe_refs(RI, reagent):
    try:
        return RI.get(str(reagent))
    except (KeyError, ValueError):
        return None


def _strict_near(profile, chans) -> dict:
    """The strict candidates around m/z DENSITY_MZ alone: `run` reads the context's `density` on them before it
    enumerates anything else (a dense context's full space is what must not be built)."""
    shift_min = min(sum(C.M[e] * k for e, k in g.items()) for _l, g, _q in chans) - 1.0
    lo, hi = DENSITY_MZ - DENSITY_HALF_DA - 1.0, DENSITY_MZ + DENSITY_HALF_DA + 1.0
    st = space(profile, hi, loose=False, shift_min=shift_min)
    si = _ions(st, chans, lo, hi)
    u = _unique_sorted(si["mz"], si["channel"])
    return dict(mz=si["mz"][u])


def density(strict: dict) -> float:
    """The share of strict ion compositions within DENSITY_HALF_DA of m/z DENSITY_MZ with no other strict composition
    within +-DENSITY_PPM: how often a peak there can be unique under the context at all (NaN: none there)."""
    m = strict["mz"]
    sel = np.flatnonzero(np.abs(m - DENSITY_MZ) <= DENSITY_HALF_DA)
    if not len(sel):
        return float("nan")
    tol = m[sel] * DENSITY_PPM * 1e-6
    n = np.searchsorted(m, m[sel] + tol, "right") - np.searchsorted(m, m[sel] - tol, "left")
    return float(np.mean(n == 1))


# --------------------------------------------------------------------------- clusters
def clusters(ts: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """The batch's peak clusters on the raw m/z (one row per cluster: mz = median over spectra of each spectrum's
    highest peak, nf, occ, h = median height, spread = 1.4826 MAD ppm) and the height floor (5th percentile of the
    peak heights at m/z 100-700)."""
    mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(float)
    h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(float)
    sid = ts["sample_item_id"].astype(str).to_numpy()
    ok = np.isfinite(mz) & np.isfinite(h) & (mz >= MZ_MIN - 2.0)
    mz, h, sid = mz[ok], h[ok], sid[ok]
    nfiles = max(1, len(pd.unique(sid)))
    band = h[(mz > 100) & (mz < 700)]
    floor = float(np.percentile(band, 5)) if len(band) else 0.0
    if not len(mz):
        return pd.DataFrame(columns=["cl", "mz", "nf", "occ", "h", "spread"]), floor
    o = np.argsort(mz, kind="stable")
    mz, h, sid = mz[o], h[o], sid[o]
    brk = np.r_[True, np.diff(mz) / mz[1:] * 1e6 > GAP_PPM]
    p = pd.DataFrame(dict(cl=np.cumsum(brk), mz=mz, h=h, sid=sid))
    top = p.sort_values("h", ascending=False, kind="stable").drop_duplicates(["cl", "sid"])
    g = top.groupby("cl")
    med = g["mz"].median()
    dev = (top["mz"] - top["cl"].map(med)).abs() / top["cl"].map(med) * 1e6
    out = pd.DataFrame(dict(mz=med, nf=g["sid"].nunique(), h=g["h"].median(),
                            spread=1.4826 * dev.groupby(top["cl"]).median()))
    out["occ"] = out["nf"] / nfiles
    return out.reset_index(), floor


# --------------------------------------------------------------------------- the fit
class Fit:
    """One self-calibrated axis fit: form, coefficients, sigma, the kept points' span, per-point leave-one-out
    errors and residuals."""

    def __init__(self, form, coef, sigma, first, last, keep, loo, resid, stat):
        self.form, self.coef, self.sigma, self.first, self.last = form, np.asarray(coef, float), sigma, first, last
        self.keep, self.loo, self.resid, self.stat = keep, loo, resid, stat

    def fn(self, m):
        return TA.form_design(np.atleast_1d(np.asarray(m, float)), self.form) @ self.coef

    def centre(self, m):
        return TA.continued(m, self.fn, self.first, self.last, SLOPE_CAP, CONT_MAX_DA)


def _wls(X, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def _wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def _fit_form(m, y, w, form):
    X = TA.form_design(m, form)
    keep = np.ones(len(m), bool)
    coef = _wls(X, y, w)
    for _ in range(8):
        res = y - X @ coef
        sig = max(FIT_SIGMA_FLOOR, 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep])))))
        new = np.abs(res) <= max(CLIP_K * sig, CLIP_MIN_PPM)
        if new.sum() < FORM_MIN_N[form] or (new == keep).all():
            break
        keep = new
        coef = _wls(X[keep], y[keep], w[keep])
    res = y - X @ coef
    sig = max(FIT_SIGMA_FLOOR, 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep])))))
    loo = np.empty(len(m))
    for i in range(len(m)):           # every point, the clipped ones included: the median below judges them
        k = keep.copy()
        k[i] = False
        loo[i] = y[i] - X[i] @ _wls(X[k], y[k], w[k]) if k.sum() >= X.shape[1] else np.nan
    fin = np.isfinite(loo)
    stat = _wmedian(np.abs(loo[fin]), w[fin]) if fin.any() else float("nan")
    return Fit(form, coef, sig, float(m[keep].min()), float(m[keep].max()), keep, loo, res, stat)


def fit_points(m, y, w) -> Fit | None:
    """The simplest FORMS member that predicts held-out points: a two-parameter form (the better of a line and
    A + B/sqrt(m)) only when its weighted median absolute leave-one-out error is <= LOO_GAIN x the constant's, the
    three-parameter flight-time form only when it beats the chosen one by the same gain. One or two points: their
    median, at SIGMA_SEED_PPM."""
    m, y, w = (np.asarray(v, float) for v in (m, y, w))
    if not len(m):
        return None
    if len(m) < FORM_MIN_N["const"]:
        c = float(np.median(y))
        return Fit("const", [c], SIGMA_SEED_PPM, float(m.min()), float(m.max()), np.ones(len(m), bool),
                   np.full(len(m), np.nan), y - c, float("nan"))
    best = _fit_form(m, y, w, "const")
    two = [_fit_form(m, y, w, f) for f in ("line", "tof2") if len(m) >= FORM_MIN_N[f]]
    two = [f for f in two if np.isfinite(f.stat)]
    if two:
        cand = min(two, key=lambda f: f.stat)
        if cand.stat <= LOO_GAIN * best.stat:
            best = cand
    if len(m) >= FORM_MIN_N["tof3"]:
        t3 = _fit_form(m, y, w, "tof3")
        if np.isfinite(t3.stat) and t3.stat <= LOO_GAIN * best.stat:
            best = t3
    return best


# --------------------------------------------------------------------------- the ladder
def _select(cl, strict, comp, fit, floor, k_m1, mz_cl, h_cl):
    """The self-calibrants of one ladder round: one dict per accepted cluster."""
    smz = strict["mz"]
    rows = []
    for r in cl.itertuples(index=False):
        if fit is None:
            c0, w = 0.0, NOSEED_W_PPM
        else:
            c0 = float(fit.centre(r.mz)[0])
            d = max(r.mz - fit.last, 0.0) + max(fit.first - r.mz, 0.0)
            w = max(WMIN_PPM, KSIG * float(np.hypot(fit.sigma, GROW * d)))
            if w > WMAX_PPM:
                continue
        th = r.mz / (1 + c0 * 1e-6)
        tol = th * w * 1e-6
        j0, j1 = np.searchsorted(comp, th - tol), np.searchsorted(comp, th + tol, "right")
        if j1 - j0 != 1:
            continue
        i = int(np.searchsorted(smz, comp[j0] - SAME_DA))
        if i >= len(smz) or abs(smz[i] - comp[j0]) > SAME_DA:
            continue                                  # the one ion there is a competitor only
        if strict["neutral"][i, 0] < MIN_C:
            continue
        cnt = strict["counts"][i]
        p = float(m1_ratio(cnt))
        # own M+1
        x1 = r.mz + C13
        wi = x1 * max(w, ISO_WIN_PPM) * 1e-6
        a0, a1 = np.searchsorted(mz_cl, x1 - wi), np.searchsorted(mz_cl, x1 + wi, "right")
        iso_r = float(h_cl[a0:a1].max() / r.h) if a1 > a0 else float("nan")
        if np.isfinite(iso_r):
            if not (ISO_LO * p <= iso_r <= ISO_HI * p):
                continue
        elif floor > 0 and p * r.h >= ISO_FLOOR_X * floor:
            continue
        # 13C of an observed M-1 neighbour
        x0 = r.mz - C13
        wn = x0 * w * 1e-6
        b0, b1 = np.searchsorted(mz_cl, x0 - wn), np.searchsorted(mz_cl, x0 + wn, "right")
        veto = False
        for b in range(b0, b1):
            pn = _neighbour_m1(mz_cl[b], c0, w, strict)
            if h_cl[b] * pn * k_m1 >= NEIGHBOUR_13C_SHARE * r.h:
                veto = True
                break
        if veto:
            continue
        rows.append(dict(cl=int(r.cl), cluster_mz=float(r.mz), mz_theory=float(smz[i]), idx=i,
                         offset_ppm=(r.mz - smz[i]) / smz[i] * 1e6, occurrence=float(r.occ), spread_ppm=float(r.spread),
                         height=float(r.h), iso_ratio=iso_r, iso_pred=p))
    return pd.DataFrame(rows, columns=SELECT_COLUMNS)


SELECT_COLUMNS = ["cl", "cluster_mz", "mz_theory", "idx", "offset_ppm", "occurrence", "spread_ppm", "height",
                  "iso_ratio", "iso_pred"]


def _neighbour_m1(mz_n, c0, w, strict) -> float:
    """The predicted M+1 ratio of an observed M-1 neighbour: its nearest strict candidate within +-w of its centre-
    corrected position, else an upper estimate (C ~ m/z / M_PER_C_UPPER)."""
    th = mz_n / (1 + c0 * 1e-6)
    tol = th * w * 1e-6
    s0, s1 = np.searchsorted(strict["mz"], th - tol), np.searchsorted(strict["mz"], th + tol, "right")
    if s1 > s0:
        j = s0 + int(np.argmin(np.abs(strict["mz"][s0:s1] - th)))
        return float(m1_ratio(strict["counts"][j]))
    return 0.010816 * mz_n / M_PER_C_UPPER


def _k_m1(cal: pd.DataFrame) -> float:
    if cal is None or not len(cal):
        return M1_EXCESS_DEFAULT
    r = (cal["iso_ratio"] / cal["iso_pred"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < M1_EXCESS_MIN_N:
        return M1_EXCESS_DEFAULT
    return float(np.clip(np.median(r), *M1_EXCESS_RANGE))


def _eligible(cl: pd.DataFrame) -> pd.DataFrame:
    """The clusters a ladder may select (`clusters`' rows): persistent, tight and inside [MZ_MIN, MZ_MAX_SELFCAL]."""
    if not len(cl):
        return cl
    return cl[(cl["mz"] >= MZ_MIN) & (cl["mz"] <= MZ_MAX_SELFCAL) & (cl["occ"] >= OCC_MIN)
              & (cl["spread"] <= MAX_SPREAD_PPM)]


def ladder(cl_all, strict, comp, seed_m, seed_y, floor):
    """The ladder (see the module docstring) over the batch's clusters ``cl_all`` (`clusters`): (final Fit or None,
    the self-calibrant table, rounds, whether a cycle stopped it, the run's M+1 excess)."""
    seed_m, seed_y = np.asarray(seed_m, float), np.asarray(seed_y, float)
    srt = cl_all.sort_values("mz", kind="stable")
    mz_cl, h_cl = srt["mz"].to_numpy(float), srt["h"].to_numpy(float)
    cl = _eligible(cl_all)
    w_seed = np.full(len(seed_m), REF_WEIGHT)
    fit = fit_points(seed_m, seed_y, w_seed) if len(seed_m) else None
    seen, cal, cycle, k_m1, rounds = [], _select(cl.iloc[0:0], strict, comp, None, floor, 1.0, mz_cl, h_cl), False, \
        M1_EXCESS_DEFAULT, 0

    def refit(c):
        return fit_points(np.r_[seed_m, c["mz_theory"].to_numpy(float) if len(c) else []],
                          np.r_[seed_y, c["offset_ppm"].to_numpy(float) if len(c) else []],
                          np.r_[w_seed, np.ones(len(c))])
    for it in range(MAX_ITER):
        rounds = it + 1
        c = _select(cl, strict, comp, fit, floor, k_m1, mz_cl, h_cl)
        key = frozenset(c["cl"]) if len(c) else frozenset()
        if seen and key == seen[-1]:
            cal, fit = c, refit(c)
            break
        if key in seen:
            # a cycle: keep only the calibrants every set of the cycle agrees on, refit once, stop
            common = frozenset.intersection(*seen[seen.index(key):])
            c = c[c["cl"].isin(common)] if len(c) else c
            cal, fit, cycle = c, refit(c), True
            break
        seen.append(key)
        cal, fit = c, refit(c)
        k_m1 = _k_m1(cal)
    return fit, cal, rounds, cycle, k_m1


# --------------------------------------------------------------------------- adoption and the run
def adopt(fit: Fit | None, cal: pd.DataFrame, ref_axis, ref_m, ref_y, dens: float, loo_sigma: float,
          ref_err=None):
    """Whether the self-calibrated axis replaces the reference one, and why (see the module docstring). ``ref_err``:
    each reference ion's leave-one-out error (`loo_errors`; `run` passes it, the seeds being in the fit at
    REF_WEIGHT); None judges ``ref_y`` against ``fit`` itself (a fit that holds no reference ion)."""
    n = int(len(cal))
    if fit is None or not n:
        return False, "no self-calibrant"
    if ref_axis is not None:
        if n < MIN_SELF:
            return False, f"{n} self-calibrants (< {MIN_SELF})"
        reach = max(float(cal["mz_theory"].max()) - ref_axis.last, ref_axis.first - float(cal["mz_theory"].min()))
        if reach < MIN_REACH_DA:
            return False, f"the self-calibrants reach {reach:.0f} Da beyond the reference span (< {MIN_REACH_DA:g})"
    else:
        spread = float(cal["mz_theory"].max() - cal["mz_theory"].min())
        if n < NOREF_MIN_SELF:
            return False, f"no reference axis and {n} self-calibrants (< {NOREF_MIN_SELF})"
        if not (np.isfinite(loo_sigma) and loo_sigma <= NOREF_MAX_LOO_PPM):
            return False, f"no reference axis and a leave-one-out sigma of {loo_sigma:.2f} ppm (> {NOREF_MAX_LOO_PPM:g})"
        if spread < NOREF_MIN_SPREAD_DA:
            return False, f"no reference axis and the self-calibrants spread over {spread:.0f} Da (< {NOREF_MIN_SPREAD_DA:g})"
        if not (np.isfinite(dens) and dens >= DENSE_MIN_UNIQUE):
            return False, (f"no reference axis in a dense context ({dens:.2f} of the ion compositions near m/z "
                           f"{DENSITY_MZ:g} unique within +-{DENSITY_PPM:g} ppm, < {DENSE_MIN_UNIQUE:g})")
    ref_m, ref_y = np.asarray(ref_m, float), np.asarray(ref_y, float)
    if len(ref_m):
        tol = max(REF_AGREE_K * max(fit.sigma, TA.SIGMA_FLOOR_PPM), REF_AGREE_MIN_PPM)
        err = ref_y - fit.centre(ref_m) if ref_err is None else np.asarray(ref_err, float)
        good = np.abs(err) <= tol                     # NaN (nothing left to predict it): not in agreement
        if good.mean() < REF_AGREE_SHARE:
            return False, (f"{int((~good).sum())} of {len(ref_m)} reference ions off the self-calibrated axis "
                           f"(> {tol:.1f} ppm{' at their leave-one-out prediction' if ref_err is not None else ''})")
    return True, "adopted"


def loo_errors(fit: Fit, m, y, w, idx) -> np.ndarray:
    """Observed minus predicted at the points ``idx`` of the arrays ``fit`` was fitted on (m, y, w), each predicted by
    ``fit``'s form refitted on its kept points WITHOUT that one, with the capped continuation over the refit's own span
    (a point beyond it is predicted as the axis would extrapolate there). A point the fit clipped is predicted by the
    refit as well (it was not in it). NaN where too few points are left."""
    m, y, w = (np.asarray(v, float) for v in (m, y, w))
    X = TA.form_design(m, fit.form)
    out = np.full(len(idx), np.nan)
    for j, i in enumerate(idx):
        k = fit.keep.copy()
        k[i] = False
        if k.sum() < X.shape[1]:
            continue
        coef = _wls(X[k], y[k], w[k])
        fn = lambda q, c=coef: TA.form_design(np.atleast_1d(np.asarray(q, float)), fit.form) @ c   # noqa: E731
        out[j] = y[i] - float(TA.continued(m[i], fn, float(m[k].min()), float(m[k].max()), SLOPE_CAP,
                                           CONT_MAX_DA)[0])
    return out


def _seed(ref_table) -> tuple[np.ndarray, np.ndarray]:
    """The usable reference ions the reference fit kept (tofaxis.usable == ''; one or two included)."""
    if ref_table is None or not len(ref_table) or "tof_axis_use" not in ref_table:
        return np.zeros(0), np.zeros(0)
    t = ref_table[ref_table["tof_axis_use"].fillna("").astype(str) == ""]
    m = pd.to_numeric(t.get("mz_theory"), errors="coerce").to_numpy(float)
    y = pd.to_numeric(t.get("offset_ppm"), errors="coerce").to_numpy(float)
    ok = np.isfinite(m) & np.isfinite(y)
    return m[ok], y[ok]


def _ion_name(cnt, q) -> str:
    return C.format_formula({e: int(k) for e, k in zip(ION_ELS, cnt) if k}) + ("-" if q < 0 else "+")


def run(probe_ts: pd.DataFrame, ref_axis, ref_table: pd.DataFrame | None, *, context, reagent,
        log=print) -> tuple:
    """The self-calibration of a TOF batch (module docstring): (the adopted tofaxis.TofAxis or None, the record,
    the self-calibrant table or None). Never raises on the data: a failure is a record. Bounded: the context's
    density is read on its m/z DENSITY_MZ window alone and a dense context stops there; a sparse one is enumerated
    to MZ_MAX_SELFCAL at most, whatever m/z the batch's persistent peaks reach."""
    rec = {"version": __version__, "adopted": False}
    if context is None:
        rec["why"] = "no context profile: the formula space is undeclared"
        return None, rec, None
    chans, why = channels(reagent)
    if chans is None:
        rec["why"] = why
        return None, rec, None
    caps, why = _caps(context)
    if caps is None:
        rec["why"] = why
        return None, rec, None
    rec.update(channels=[c[0] for c in chans], mz_max=MZ_MAX_SELFCAL)
    dens = density(_strict_near(context, chans))
    rec["density_unique"] = _r(dens, 3)
    if not (np.isfinite(dens) and dens >= DENSE_MIN_UNIQUE):
        rec["why"] = (f"a dense context ({dens:.2f} of the ion compositions near m/z {DENSITY_MZ:g} unique within "
                      f"+-{DENSITY_PPM:g} ppm, < {DENSE_MIN_UNIQUE:g}): no peak is unique by its mass alone")
        log(f"[tof-selfcal] not run: {rec['why']}")
        return None, rec, None
    cl, floor = clusters(probe_ts)
    elig = _eligible(cl)
    rec["n_clusters"] = int(len(elig))
    if len(cl):
        rec["n_clusters_above_max"] = int(((cl["mz"] > MZ_MAX_SELFCAL) & (cl["occ"] >= OCC_MIN)).sum())
    if not len(elig):
        rec["why"] = "no persistent cluster"
        return None, rec, None
    mz_lo, mz_hi = MZ_MIN - 2.5, min(float(elig["mz"].max()), MZ_MAX_SELFCAL) * (1 + 60e-6) + 0.01
    strict, comp = build_sets(context, chans, reagent, mz_lo, mz_hi)
    rec.update(n_strict=int(len(strict["mz"])), n_competitors=int(len(comp)))
    seed_m, seed_y = _seed(ref_table)
    fit, cal, rounds, cycle, k_m1 = ladder(cl, strict, comp, seed_m, seed_y, floor)
    rec.update(n_seed=int(len(seed_m)), rounds=int(rounds), cycle=bool(cycle), m1_excess=_r(k_m1, 3))
    if fit is None or not len(cal):
        rec.update(n=0, why="no self-calibrant")
        return None, rec, None
    ns = len(seed_m)
    m_all = np.r_[seed_m, cal["mz_theory"].to_numpy(float)]
    y_all = np.r_[seed_y, cal["offset_ppm"].to_numpy(float)]
    w_all = np.r_[np.full(ns, REF_WEIGHT), np.ones(len(cal))]
    keep = fit.keep[ns:]
    loo, res = fit.loo[ns:], fit.resid[ns:]
    cal = cal.assign(kept=keep, resid_ppm=res, loo_ppm=loo)
    kc = cal[cal["kept"]]
    # over EVERY calibrant (a clipped one's leave-one-out error is its residual: it was not in the fit), so the sigma
    # that opens the self-extended span to the calibrated window is not that of the survivors alone; a median, so
    # the few the clip took move it a little, not by their size
    la = cal["loo_ppm"].to_numpy(float)
    fin = np.isfinite(la)
    loo_sigma = float(1.4826 * np.median(np.abs(la[fin]))) if fin.any() else float("nan")
    ref_err = loo_errors(fit, m_all, y_all, w_all, np.arange(ns)) if ns else None
    ok, why = adopt(fit, kc, ref_axis, seed_m, seed_y, dens, loo_sigma, ref_err=ref_err)
    rec.update(n=int(len(kc)), n_clipped=int(len(cal) - len(kc)),
               span=[round(float(kc["mz_theory"].min()), 4), round(float(kc["mz_theory"].max()), 4)]
               if len(kc) else None, form=fit.form, coef=[round(float(c), 6) for c in fit.coef],
               sigma=_r(fit.sigma, 4), loo_sigma=_r(loo_sigma, 4), adopted=bool(ok), why=why)
    if ref_axis is not None:
        rec["ref_span"] = [round(float(ref_axis.first), 4), round(float(ref_axis.last), 4)]
    q = chans[0][2]
    table = cal.assign(ion=[_ion_name(strict["counts"][i], q) for i in cal["idx"]],
                       neutral=[C.format_formula({e: int(k) for e, k in zip(NEUTRAL_ELS, strict["neutral"][i]) if k})
                                for i in cal["idx"]],
                       channel=[chans[int(strict["channel"][i])][0] for i in cal["idx"]]).drop(columns=["idx", "cl"])
    log(f"[tof-selfcal] {len(kc)} self-calibrants over m/z {rec['span'][0]:.0f}-{rec['span'][1]:.0f} "
        f"({len(seed_m)} reference seeds, {rounds} rounds{', a cycle' if cycle else ''}); {fit.form} sigma "
        f"{fit.sigma:.2f}, leave-one-out sigma {loo_sigma:.2f} ppm; context uniqueness {dens:.2f} -> "
        f"{'ADOPTED' if ok else 'not adopted: ' + why}" if len(kc) else f"[tof-selfcal] not adopted: {why}")
    if not ok:
        return None, rec, table
    ref_first = float(ref_axis.first) if ref_axis is not None else float("nan")
    ref_last = float(ref_axis.last) if ref_axis is not None else float("nan")
    self_cal = tuple((float(m), float(lo - r)) for m, lo, r in
                     zip(kc["mz_theory"], kc["loo_ppm"], kc["resid_ppm"]) if np.isfinite(lo))
    k = fit.keep
    # `a` is what the axis reads as one number (the record's reader; the levels' run window where no m/z is known,
    # an adopted axis held unapplied included): its centre where its points are, never the form's intercept, which
    # for A + B/sqrt(m) + C sqrt(m) lies tens of ppm off every centre the axis takes
    a = _wmedian(np.asarray(fit.centre(m_all[k]), float), w_all[k])
    rec["a"] = _r(a, 4)
    ax = TA.TofAxis(a=a, sigma=max(TA.SIGMA_FLOOR_PPM, float(fit.sigma)), first=fit.first,
                    last=fit.last, n=int(fit.keep.sum()), model=f"{TA.SELF_SCOPE} {fit.form}", form=fit.form,
                    coef=tuple(float(c) for c in fit.coef), slope_cap=SLOPE_CAP, cont_da=CONT_MAX_DA,
                    scope=TA.SELF_SCOPE, ref_first=ref_first, ref_last=ref_last, self_sigma=loo_sigma,
                    self_cal=self_cal)
    return ax, rec, table


def _r(v, nd):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)
