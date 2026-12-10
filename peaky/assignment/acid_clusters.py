"""The reagent ACID-CLUSTER side channel: Y.HNO3.NO3- on a nitrate source.

A nitrate source makes its analytes' NO3- clusters (Y [M+NO3]-) and, where the
ion optics keep it, their HNO3.NO3- clusters too -- the ion Y.HNO3.NO3-. That
ion is EXACTLY the ion of the organonitrate reading (Y + HNO3) [M+NO3]- (and of
(Y + 2 HNO3) [M-H]-): no MS1 measurement tells the two apart. The profile
declares the cluster as a SIDE channel ([M+HNO3+NO3]-, chemistry.ACID_CLUSTER_
CHANNELS): it is NOT present on every source, so declaring it only asks; each
file opens it on its own evidence, and nothing is assumed about the chemistry
(no formula class is refused for its nitrogen).

THE GATE (`gate`, per file, at pass 3 before the cluster resolution, on the
anchors passes 0-2 committed). Anchors: the M0 rows on the base channel
[M+NO3]- (C >= 1, one per neutral, its highest peak), minus every CHAINED anchor
(Y - HNO3 is itself an anchor: Y is then the +HNO3 partner of another anchor,
and a cluster on it would be a second-order Y'.(HNO3)2.NO3- under another
name). The pair is self-referenced -- a partner is a picked peak above the
file's height gate within W of the anchor's OBSERVED m/z + HNO3, so a TOF axis
offset common to m and m + 63 cancels; W = `series_ppm`, or z_accept x the TOF
error model's sigma at the partner's S/N where the batch has one. The same
count at symmetric decoy offsets d (DECOYS_PER_SIDE per side, DECOY_STEP_MDA
apart) is the null. The decoys start beyond the picker's own minimum spacing
(the file's SPACING_PERCENTILE-th percentile adjacent-peak spacing at the
partners' median m/z, never below DECOY_MIN_MDA): a decoy inside that shadow
can never hold a peak where d = 0 does, and would push the null down exactly
in the files that have pairs. A decoy within that spacing of the peak an
anchor's d = 0 hit holds is not counted for that anchor at all. The decoy
rate carries one pseudo-decoy hit, so mu is never 0. The file opens when

    obs >= N_MIN, Poisson p(obs | mu) <= P_MAX, obs >= RATIO_MIN x mu, and
    spec >= SPEC_MIN,

where spec = excess(HNO3) / max(SPEC_FLOOR, the largest excess at the nitrogen
SIBLING offsets HNO2, NO2-H, NO3-H, NO-H), each counted by the same code with
its own decoys. Why the sibling term: a +HNO3 pair excess alone is no evidence
of clustering. A dense organonitrate / carbonyl population makes the same
excess through its family lattice -- on an ambient nitrate TOF and an ambient
Orbitrap nitrate batch the plain test opened 31 of 40 and 8 of 8 files, and
the same test opened just as readily at HNO2 (35 / 40) and NO2-H (31 / 40),
which no cluster explains. Cluster siblings come only second-hand (through the
analytes' own +-O / +-H2O ladder), organonitrate siblings directly: on a
chamber alpha-pinene + O3 nitrate TOF bench spec was 1.51-4.8 in the open
files (measured at pass-3 time, docs/REAGENTS.md), on the ambient TOF at most
1.32, on the ambient Orbitrap at most 0.86. The record keeps obs, mu, p, the sibling excesses and spec, and
the pooled decoy curve, so a reviewer sees the spike and its siblings.

WHAT AN OPEN FILE DOES. Only on a TOF-class run (`passes.core._tof_run`, where
the same-ion nitrate cluster rules live); on an Orbitrap or an unknown class the
gate is computed and recorded (acted = False) and no ledger row changes. In an
open, acting file ONE rule prints the cluster reading for every ion it covers
(the reading is chosen by the file's evidence, never by pass order):

  (a) `commit_partners`, pass 3: the +HNO3 partner of an anchor Y left
      unexplained is scored as Y + HNO3 under [M+NO3]- (the same ion) and, at
      ion_score >= series_min_score on the partner peak itself, committed as
      neutral Y, adduct [M+HNO3+NO3]-, method `cluster:HNO3`.
  (b) `relabel_partners`, after every proposer has run: a committed
      (Y + HNO3) [M+NO3]- (or (Y + 2 HNO3) [M-H]-) at an anchor's partner
      position is relabelled Y [M+HNO3+NO3]- -- ion, scores, ppm, tier inputs
      unchanged (the `_nitrate_cluster_reading` shape).
  (c) a partner committed to any other ion is never displaced (counted as a
      conflict).

Both forms carry the organonitrate reading in `alternatives` (same ion) and the
file's gate numbers in their commentary. The per-ion identity stays uncertain
-- the gate says the channel is present in the file, not which ion is a
cluster -- so a cluster row is never a second channel or route for Y (the tier
engine's channel count and the evidence scale's per-neutral pools leave it
out) and its claim is at most 'ion' (the scale reads it as an ion-only
reading). Second-order clusters are not opened. Only the 14N base channel is
supported: the labelled NO3_15N profile alone declares no acid cluster; a
composed 14N + 15N nitrate run inherits the 14N declaration (profiles.compose
unions side channels) and its cluster reads only on the 14N [M+NO3]- base.

Pure ledger arithmetic except `commit_partners`, which asks the scorer.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from peaky.assignment import ledger as L
from peaky.chem import chemistry as C

#: the channels this module serves (chemistry.ACID_CLUSTER_CHANNELS)
CHANNELS = C.ACID_CLUSTER_CHANNELS
ADDUCTS = frozenset(CHANNELS)
METHOD_PREFIX = "cluster:"

# --- the gate (module docstring) ---------------------------------------------
N_MIN = 4                  # pairs: the smallest count a ~14-decoy null rejects at P_MAX where mu ~ 0.5
P_MAX = 1e-3               # Poisson upper tail of obs given the decoy rate
RATIO_MIN = 2.0            # obs >= 2 x mu: a dense file's small but significant excess does not open
SPEC_MIN = 1.5             # the HNO3 excess over the largest nitrogen-sibling excess
SPEC_FLOOR = 0.5           # ... a sibling excess below this reads as this (no division by ~0)
DECOY_MIN_MDA = 12.0       # the decoys never start inside +-12 mDa (the hit window and the peak's own core)
DECOY_STEP_MDA = 4.0
DECOYS_PER_SIDE = 7
SPACING_PERCENTILE = 5.0   # the picker's minimum spacing: this percentile of the adjacent-peak spacings (ppm)
SPACING_MAX_DA = 0.5       # ... over neighbours closer than this (one nominal mass)
SPACING_MIN_N = 20         # ... from at least this many spacings, else no shadow is read (DECOY_MIN_MDA stands)


def _mass(counts: dict) -> float:
    return float(sum(C.M[e] * n for e, n in counts.items()))


#: the nitrogen SIBLING offsets of the specificity term: what a nitrogen family lattice adds as readily as HNO3
SIBLINGS: dict[str, float] = {
    "HNO2": _mass({"H": 1, "N": 1, "O": 2}),
    "NO2-H": _mass({"N": 1, "O": 2}) - C.M["H"],
    "NO3-H": _mass({"N": 1, "O": 3}) - C.M["H"],
    "NO-H": _mass({"N": 1, "O": 1}) - C.M["H"],
}


def acid_mass(acid: str) -> float:
    return float(C.neutral_mass(acid))


def _add(formula: str, acid: str, k: int = 1) -> str | None:
    """formula + k x acid as a canonical string; None when a count goes negative or nothing is left."""
    cnt = dict(C.parse_formula(formula))
    for el, n in C.parse_formula(acid).items():
        cnt[el] = cnt.get(el, 0) + k * n
        if cnt[el] < 0:
            return None
    cnt = {e: v for e, v in cnt.items() if v}
    return C.format_formula(cnt) if cnt else None


def _num(v, default=np.nan) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _floor(cfg) -> float:
    """The file's height gate (cps); 0 where it is unresolved (an offline caller with no edge)."""
    try:
        f = float(cfg.height_cutoff)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) and f > 0 else 0.0


def _lines(ledger: pd.DataFrame, floor: float) -> dict:
    """The file's picked peaks at or above `floor`, one per peak_id, sorted by m/z."""
    cols = [c for c in ("peak_id", "mz", "height", "signal_to_noise") if c in ledger.columns]
    pk = ledger[cols].drop_duplicates("peak_id")
    if "synthetic" in ledger.columns:
        syn = ledger.drop_duplicates("peak_id")["synthetic"].map(lambda v: str(v).strip().lower() in ("true", "1"))
        pk = pk[~syn.to_numpy()]
    mz = pd.to_numeric(pk["mz"], errors="coerce").to_numpy(float)
    h = pd.to_numeric(pk["height"], errors="coerce").to_numpy(float)
    snr = (pd.to_numeric(pk["signal_to_noise"], errors="coerce").to_numpy(float)
           if "signal_to_noise" in pk.columns else np.full(len(pk), np.nan))
    ok = np.isfinite(mz) & np.isfinite(h) & (h >= floor)
    order = np.argsort(mz[ok], kind="mergesort")
    return {"mz": mz[ok][order], "height": h[ok][order], "snr": snr[ok][order],
            "pid": pk["peak_id"].to_numpy(object)[ok][order]}


def spacing_ppm(mz: np.ndarray) -> float:
    """The picker's minimum spacing on this file (ppm): the SPACING_PERCENTILE-th percentile of the spacings of
    adjacent picked peaks closer than SPACING_MAX_DA; 0 from fewer than SPACING_MIN_N of them."""
    if len(mz) < 2:
        return 0.0
    d = np.diff(mz)
    sel = (d > 0) & (d < SPACING_MAX_DA)
    if int(sel.sum()) < SPACING_MIN_N:
        return 0.0
    return float(np.percentile(d[sel] / mz[1:][sel] * 1e6, SPACING_PERCENTILE))


def decoy_offsets(shadow_ppm: float, m_ref: float) -> list[float]:
    """The symmetric decoy offsets (Da): DECOYS_PER_SIDE per side, DECOY_STEP_MDA apart, starting at the picker's
    shadow at `m_ref` rounded up to the step, never inside DECOY_MIN_MDA."""
    start = DECOY_MIN_MDA
    if shadow_ppm > 0 and m_ref > 0:
        start = max(start, DECOY_STEP_MDA * math.ceil(shadow_ppm * m_ref * 1e-3 / DECOY_STEP_MDA))
    side = [start + k * DECOY_STEP_MDA for k in range(DECOYS_PER_SIDE)]
    return [-x * 1e-3 for x in reversed(side)] + [x * 1e-3 for x in side]


def window_fn(cfg):
    """W(m/z, S/N) in ppm: z_accept x the TOF error model's sigma (never below its s_ion) where the batch has a
    model, else `series_ppm`. Returns (fn, description)."""
    model = getattr(cfg, "tof_error", None)
    base = float(getattr(cfg, "series_ppm", 3.0))
    if model:
        from peaky.assignment import tof_error as TE
        z, s_ion = float(model["z_accept"]), float(model["s_ion"])

        def fn(mz, snr):
            return z * np.maximum(s_ion, np.asarray(TE.sigma_eff(model, mz, snr), float))
        return fn, f"z_accept {z:g} x the TOF error model's sigma at the partner's S/N"

    def fn(mz, snr):
        return np.full(np.shape(np.asarray(mz, float)), base)
    return fn, f"series_ppm {base:g}"


def anchors_of(ledger: pd.DataFrame, base: str, acid: str) -> tuple[list[dict], list[str]]:
    """The gate's anchors: M0 rows on `base` (C >= 1), one per neutral (its highest peak), minus the CHAINED ones
    (neutral - acid is itself an anchor). Returns (anchors, chained neutrals)."""
    if not len(ledger):
        return [], []
    m0 = ledger[(ledger["role"] == L.ROLE_M0) & (ledger["adduct"].astype(str) == base)
                & ledger["neutral_formula"].notna()].copy()
    if not len(m0):
        return [], []
    m0["anc_c"] = m0["neutral_formula"].astype(str).map(lambda y: C.parse_formula(y).get("C", 0))
    m0 = m0[m0["anc_c"] >= 1]
    m0["anc_h"] = pd.to_numeric(m0["height"], errors="coerce").fillna(0.0)
    m0 = m0.sort_values(["anc_h", "peak_id"], ascending=[False, True], kind="mergesort") \
        .drop_duplicates("neutral_formula")
    names = set(m0["neutral_formula"].astype(str))
    out, chained = [], []
    for r in m0.itertuples(index=False):
        y = str(r.neutral_formula)
        if _add(y, acid, -1) in names:
            chained.append(y)
            continue
        mz = _num(r.mz)
        if not np.isfinite(mz):
            continue
        out.append({"neutral": y, "peak_id": r.peak_id, "mz": mz, "height": float(r.anc_h),
                    "n_N": int(C.parse_formula(y).get("N", 0))})
    return out, sorted(chained)


def pair_counts(anchors: list[dict], lines: dict, delta: float, offsets: list[float], wfn, shadow_ppm: float) -> dict:
    """The self-referenced pair count at `delta` and at each decoy offset. Per anchor: d = 0 is a hit when a line
    sits within W of anchor m/z + delta (the brightest such line is the partner); a decoy is counted only where it
    is not within the picker's shadow of that partner, and is a hit when a line sits within W of its target.
    Returns {obs, hits: [(anchor index, line index, target)], counts, valid, mu, p, excess}."""
    from scipy.stats import poisson

    lmz, lsnr, lh = lines["mz"], lines["snr"], lines["height"]
    counts = np.zeros(len(offsets), int)
    valid = np.zeros(len(offsets), int)
    hits = []
    for i, a in enumerate(anchors):
        t0 = a["mz"] + delta
        cand = np.arange(np.searchsorted(lmz, t0 - 0.05), np.searchsorted(lmz, t0 + 0.05))
        p_mz = None
        if len(cand):
            ok = cand[np.abs(lmz[cand] - t0) / t0 * 1e6 <= wfn(lmz[cand], lsnr[cand])]
            if len(ok):
                j = int(ok[np.argmax(lh[ok])])
                hits.append((i, j, t0))
                p_mz = float(lmz[j])
        for k, d in enumerate(offsets):
            t = t0 + d
            if p_mz is not None and shadow_ppm > 0 and abs(t - p_mz) < shadow_ppm * p_mz * 1e-6:
                continue                                  # inside the partner's shadow: unoccupiable here
            valid[k] += 1
            c2 = np.arange(np.searchsorted(lmz, t - 0.05), np.searchsorted(lmz, t + 0.05))
            if len(c2) and bool((np.abs(lmz[c2] - t) / t * 1e6 <= wfn(lmz[c2], lsnr[c2])).any()):
                counts[k] += 1
    n_a = len(anchors)
    obs = len(hits)
    # the decoy rate per anchor with one pseudo-decoy hit (mu never 0): A (C + 1) / (V + A)
    mu = float(n_a * (counts.sum() + 1) / (valid.sum() + n_a)) if n_a else 0.0
    p = float(poisson.sf(obs - 1, mu)) if obs > 0 and mu > 0 else 1.0
    return {"obs": obs, "hits": hits, "counts": counts, "valid": valid, "mu": mu, "p": p, "excess": obs - mu}


def gate(ledger: pd.DataFrame, cfg, channel: str, *, acted_class: bool | None = None) -> tuple[dict, dict]:
    """The per-file opening test of acid-cluster `channel` (module docstring). Returns (record, state): the
    JSON-able record batch_summary carries (per_file[].acid_clusters) and the internal state the resolver and the
    late relabel read (anchors, partners, windows). `acted_class`: the run is one the channel acts on (None: read
    it off cfg -- a TOF-class run whose analyte channels hold the base channel)."""
    acid, base = CHANNELS[channel]
    if acted_class is None:
        from peaky.assignment.passes.core import _run_channels, _tof_run
        acted_class = bool(_tof_run(cfg)) and base in _run_channels(cfg)
    wfn, wdesc = window_fn(cfg)
    lines = _lines(ledger, _floor(cfg))
    anchors, chained = anchors_of(ledger, base, acid)
    dm = acid_mass(acid)
    shadow = spacing_ppm(lines["mz"])
    m_ref = float(np.median([a["mz"] + dm for a in anchors])) if anchors else 0.0
    offs = decoy_offsets(shadow, m_ref)
    main = pair_counts(anchors, lines, dm, offs, wfn, shadow)
    sib = {name: pair_counts(anchors, lines, d, offs, wfn, shadow) for name, d in SIBLINGS.items()}
    sib_exc = {name: float(v["excess"]) for name, v in sib.items()}
    top = max(sib_exc.values()) if sib_exc else 0.0
    spec = float(main["excess"] / max(SPEC_FLOOR, top))
    from scipy.stats import poisson
    p_sib = float(poisson.sf(main["obs"] - 1, main["mu"] + max(0.0, top))) if main["obs"] > 0 else 1.0
    why = []
    if main["obs"] < N_MIN:
        why.append(f"obs {main['obs']} < {N_MIN}")
    if main["p"] > P_MAX:
        why.append(f"p {main['p']:.2g} > {P_MAX:g}")
    if main["obs"] < RATIO_MIN * main["mu"]:
        why.append(f"obs < {RATIO_MIN:g} x mu")
    if spec < SPEC_MIN:
        why.append(f"spec {spec:.2f} < {SPEC_MIN:g} (a nitrogen-sibling excess as large: a family lattice, "
                   "not clusters)")
    is_open = not why
    acted = bool(is_open and acted_class)
    hit_anchor_n = sum(1 for i, _j, _t in main["hits"] if anchors[i]["n_N"] > 0)
    curve = {f"{round(d * 1e3):+d}": int(c) for d, c in zip(offs, main["counts"])}
    curve["0"] = int(main["obs"])
    rec = {
        "channel": channel, "acid": acid, "base": base,
        "n_anchors": len(anchors), "n_anchors_N": int(sum(1 for a in anchors if a["n_N"] > 0)),
        "n_chained": len(chained),
        "obs": int(main["obs"]), "decoy_mean": round(main["mu"], 4),
        "decoy_max": int(main["counts"].max()) if len(offs) else 0,
        "rank": int((main["counts"] >= main["obs"]).sum()),
        "p": main["p"], "excess": round(float(main["excess"]), 3),
        "siblings": {name: {"obs": int(v["obs"]), "decoy_mean": round(v["mu"], 4),
                            "excess": round(float(v["excess"]), 3)} for name, v in sib.items()},
        "spec": round(spec, 3), "p_sibling": p_sib,
        "open": bool(is_open), "acted": acted,
        "why": "open" if is_open else "; ".join(why),
        "class_acts": bool(acted_class),
        "window": wdesc, "shadow_ppm": round(shadow, 2),
        "decoys_mda": [round(d * 1e3, 1) for d in offs],
        "curve": curve, "hits_on_N_anchors": int(hit_anchor_n),
        "committed": 0, "relabelled": 0, "conflicts": 0, "unscored": 0, "readings": [],
    }
    partners = {}
    for i, j, t0 in main["hits"]:
        a = anchors[i]
        partners[a["neutral"]] = {"anchor_peak_id": a["peak_id"], "anchor_mz": a["mz"],
                                  "peak_id": lines["pid"][j], "mz": float(lines["mz"][j]),
                                  "target": float(t0), "w_ppm": float(np.asarray(
                                      wfn(np.array([lines["mz"][j]]), np.array([lines["snr"][j]])), float)[0])}
    state = {"channel": channel, "acid": acid, "base": base, "anchors": anchors, "partners": partners,
             "wfn": wfn}
    return rec, state


def public(rec: dict | None, ledger: pd.DataFrame | None = None) -> dict | None:
    """The record as stats / batch_summary carry it (a copy). With the file's final `ledger`, each reading says
    whether it survived the later stages (`kept`: a committed partner the mass gate cleared is not), and `final`
    counts the channel's M0 rows that remain -- `committed` / `relabelled` count what pass 3 and the relabel
    stage did, not what the ledger ends with."""
    if rec is None:
        return None
    out = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v) for k, v in rec.items()}
    if ledger is not None and len(ledger):
        m0 = ledger[(ledger["role"] == L.ROLE_M0) & (ledger["adduct"].astype(str) == str(rec.get("channel")))]
        kept = set(m0["peak_id"].astype(str))
        out["readings"] = [dict(r, kept=str(r.get("peak_id")) in kept) for r in out.get("readings") or []]
        out["final"] = int(len(m0))
    return out


def _note(rec: dict) -> str:
    return (f"the file's {rec['channel']} side channel opened on {rec['obs']} anchor pairs against "
            f"{rec['decoy_mean']:.2f} expected from decoys (p {rec['p']:.1g}; HNO3 excess {rec['spec']:.2f}x the "
            "largest nitrogen-sibling excess)")


def _same_ion_alt(z: str, base: str, score=None, ppm=None) -> dict:
    return {"formula": z, "adduct": base, "ion_score": _num(score, None), "ppm": _num(ppm, None),
            "note": "same ion (organonitrate reading)"}


def _append_alt(cell, alt: dict) -> str:
    import json
    try:
        cur = json.loads(cell) if isinstance(cell, str) and cell.strip() else []
        cur = cur if isinstance(cur, list) else []
    except Exception:  # noqa: BLE001 -- an unreadable cell starts afresh
        cur = []
    if not any(isinstance(a, dict) and a.get("formula") == alt["formula"] and a.get("adduct") == alt["adduct"]
               for a in cur):
        cur.append(alt)
    return json.dumps(cur)


def commit_partners(client, sample_id: str, ledger: pd.DataFrame, cfg, rec: dict, state: dict, *,
                    targets=None, score_fn=None, log=print) -> dict:
    """Case (a): commit each anchor's unexplained +acid partner as Y [M+acid+X]- (module docstring). Acts only
    where the gate opened and the class acts (`rec['acted']`). `targets`: the peak ids pass 3 may claim (its
    admissible unexplained peaks); None = every unexplained peak. Returns {committed, iso_attached}."""
    from peaky.assignment.passes.core import _f, confidence_label
    from peaky.io import io_mascope as IO

    out = {"committed": 0, "locked": 0, "iso_attached": 0}
    if not rec.get("acted"):
        return out
    channel, acid, base = state["channel"], state["acid"], state["base"]
    group = C.adduct_group(base)
    props: dict[str, tuple] = {}
    for y, pr in state["partners"].items():
        pid = pr["peak_id"]
        try:
            role = L.role_of(ledger, pid)
        except L.LedgerError:
            continue
        if role != L.ROLE_UNEXPLAINED:
            # case (b) -- the same ion, read as the organonitrate (relabel_partners) -- or case (c): committed to
            # another ion (an M0 of another composition, another ion's isotope line): never displaced
            row = ledger.loc[ledger["peak_id"] == pid].iloc[0]
            same = role == L.ROLE_M0 and (
                (str(row["neutral_formula"]) == _add(y, acid) and str(row["adduct"]) == base)
                or (str(row["neutral_formula"]) == _add(y, acid, 2) and str(row["adduct"]) == "[M-H]-")
                or str(row["adduct"]) == channel)
            if not same:
                rec["conflicts"] += 1
            continue
        if L.is_locked(ledger, pid) or (targets is not None and pid not in targets):
            continue
        x = _add(y, acid)
        if x:
            props[x] = (y, pr)
    if not props:
        return out
    score_fn = score_fn or IO.score_candidates
    scored = score_fn(client, sample_id, sorted(props), mechanism_ids=cfg.mechanism_ids)
    if scored is None or len(scored) == 0:
        rec["unscored"] += len(props)
        return out
    done = set()
    for (x, ion_f), grp in scored[scored["compound_formula"].isin(props)].groupby(["compound_formula", "ion_formula"]):
        want = dict(C.parse_formula(x))
        for el, n in group.items():
            want[el] = want.get(el, 0) + n
        if {k: v for k, v in C.fold_isotopes(C.parse_formula(str(ion_f))).items() if v} != \
                {k: v for k, v in want.items() if v}:
            continue                                     # another ion form of x (its [M-H]-, ...)
        y, pr = props[x]
        brow = grp[grp["is_base"]].iloc[0] if grp["is_base"].any() else None
        if brow is None or pd.isna(brow["ion_score"]) or float(brow["ion_score"]) < cfg.series_min_score:
            continue
        pid = brow["sample_peak_id"]
        if pid is None or pd.isna(pid) or pid != pr["peak_id"]:
            continue                                     # the scorer read another peak than the pair's partner
        kids = grp[(~grp["is_base"]) & grp["sample_peak_id"].notna()
                   & (pd.to_numeric(grp["iso_score"], errors="coerce").fillna(0) > 0.4)]
        score, ppm = float(brow["ion_score"]), _f(brow["ppm_error"])
        conf = confidence_label(score, ppm, len(kids), False, cfg, suffix=f"{acid}-cluster",
                                mz=pr["mz"])
        if conf == "Reject":
            continue
        try:
            L.commit_assignment(
                ledger, pid, neutral_formula=y, adduct=channel, ion_formula=ion_f, ion_score=score,
                compound_score=_f(brow["compound_score"]), ppm_error=ppm, pass_no=3,
                method=f"{METHOD_PREFIX}{acid}", confidence=conf,
                commentary=(f"Pass 3 ({acid} cluster): {y}.{acid}.{base[3:-2]}- of the anchor {y} {base} (peak "
                            f"{pr['anchor_peak_id']}); ion {ion_f} scored {score:.2f}. The same ion as the "
                            f"organonitrate reading {x} {base}: no MS1 evidence separates the two; the cluster "
                            f"reading is printed because {_note(rec)}."),
                alternatives=[_same_ion_alt(x, base, score, ppm)])
        except L.LedgerError:
            continue
        done.add(x)
        out["committed"] += 1
        rec["readings"].append({"neutral": y, "mz": round(float(pr["mz"]), 4), "peak_id": str(pid),
                                "how": "committed", "organonitrate": x})
        for _, k in kids.iterrows():
            if k["sample_peak_id"] == pid:
                continue
            try:
                L.attach_isotopologue(ledger, k["sample_peak_id"], pid, iso_label=k["iso_label"],
                                      iso_match_score=_f(k["iso_score"]))
                out["iso_attached"] += 1
            except L.LedgerError:
                continue
    rec["unscored"] += len(set(props) - done)
    rec["committed"] += out["committed"]
    log(f"[pass3:cluster-{acid}] {{'committed': {out['committed']}, 'iso_attached': {out['iso_attached']}}}")
    return out


def relabel_partners(ledger: pd.DataFrame, rec: dict | None, state: dict | None, *, log=print) -> dict:
    """Case (b): relabel each committed same-ion organonitrate reading at an anchor's partner position --
    (Y + acid) [M+X]- or (Y + 2 acid) [M-H]- -- to Y [M+acid+X]- (module docstring), where the gate opened and the
    class acts. Y must still be committed on the base channel; a pass-0 known species keeps its reading. Ion,
    scores, ppm and the tier inputs are unchanged."""
    out = {"relabelled": 0}
    if not rec or not rec.get("acted") or not state:
        return out
    channel, acid, base = state["channel"], state["acid"], state["base"]
    m0 = ledger[ledger["role"] == L.ROLE_M0]
    live = set(m0.loc[m0["adduct"].astype(str) == base, "neutral_formula"].dropna().astype(str))
    nf = m0["neutral_formula"].astype(str)
    ad = m0["adduct"].astype(str)
    mz = pd.to_numeric(m0["mz"], errors="coerce")
    snr = (pd.to_numeric(m0["signal_to_noise"], errors="coerce") if "signal_to_noise" in m0.columns
           else pd.Series(np.nan, index=m0.index))
    pids = m0["peak_id"]
    meth = m0["method"].fillna("").astype(str) if "method" in m0.columns else pd.Series("", index=m0.index)
    dm = acid_mass(acid)
    for a in state["anchors"]:
        y = a["neutral"]
        if y not in live:
            continue
        z, z2 = _add(y, acid), _add(y, acid, 2)
        sel = ((nf == z) & (ad == base)) | ((nf == z2) & (ad == "[M-H]-"))
        if not sel.any():
            continue
        t0 = a["mz"] + dm
        partner = (state["partners"].get(y) or {}).get("peak_id")
        for i in m0.index[sel]:
            w = float(np.asarray(state["wfn"](np.array([mz[i]]), np.array([snr[i]])), float)[0])
            if pids[i] != partner and not (np.isfinite(mz[i]) and abs(mz[i] - t0) / t0 * 1e6 <= w):
                continue                                  # not at this anchor's partner position
            if meth[i].startswith("known:"):
                continue
            was = f"{nf[i]} {ad[i]}"
            ledger.at[i, "neutral_formula"] = y
            ledger.at[i, "adduct"] = channel
            if "dbe" in ledger.columns:
                ledger.at[i, "dbe"] = C.dbe(y)
            # the row's satellites name their parent (I2): same ion, same isotopes, new identity
            L.restamp_children(ledger, i)
            prev = str(ledger.at[i, "commentary"] or "") if "commentary" in ledger.columns else ""
            note = (f" Ion identical to {was}; {acid}-cluster reading {y}.{acid}.{base[3:-2]}- of the anchor {y} "
                    f"{base} (peak {a['peak_id']}) preferred because {_note(rec)} (same-ion decomposition; the "
                    "organonitrate reading kept as the alternative).")
            if "commentary" in ledger.columns:
                ledger.at[i, "commentary"] = (prev if prev and prev != "nan" else "") + note
            if "alternatives" in ledger.columns:
                ledger.at[i, "alternatives"] = _append_alt(
                    ledger.at[i, "alternatives"], _same_ion_alt(z, base, ledger.at[i, "ion_score"],
                                                                ledger.at[i, "ppm_error"]))
            out["relabelled"] += 1
            rec["readings"].append({"neutral": y, "mz": round(float(mz[i]), 4), "peak_id": str(ledger.at[i, "peak_id"]),
                                    "how": "relabelled", "organonitrate": was})
    rec["relabelled"] += out["relabelled"]
    if out["relabelled"]:
        log(f"[acid_clusters] {out['relabelled']} same-ion organonitrate reading(s) relabelled {channel}")
    return out


def run_gate(ledger: pd.DataFrame, cfg, *, log=print) -> tuple[dict | None, dict | None]:
    """The gate of the first acid-cluster channel the run requested (cfg.acid_cluster_channels), logged; (None,
    None) when none is requested."""
    chans = [c for c in (getattr(cfg, "acid_cluster_channels", ()) or ()) if c in CHANNELS]
    if not chans:
        return None, None
    rec, state = gate(ledger, cfg, chans[0])
    log(f"[pass3:acid-cluster] {rec['channel']}: {rec['n_anchors']} anchors ({rec['n_chained']} chained left "
        f"out, {rec['n_anchors_N']} with N), obs {rec['obs']} vs decoy {rec['decoy_mean']:.2f} (p {rec['p']:.2g}), "
        f"spec {rec['spec']:.2f} -> {'OPEN' if rec['open'] else 'closed'}"
        + ("" if rec["open"] else f" ({rec['why']})")
        + ("" if rec["acted"] or not rec["open"] else " -- recorded only (not a TOF-class run)"))
    return rec, state


def is_cluster(frame: pd.DataFrame) -> pd.Series:
    """Boolean mask of the rows read on an acid-cluster channel (any adduct of ADDUCTS)."""
    if "adduct" not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    return frame["adduct"].astype(str).isin(ADDUCTS)


def run_summary(per_stats: list, requested, source: str, merged: pd.DataFrame | None = None) -> dict | None:
    """The batch's run-level record of the acid-cluster side channel (batch_summary['acid_clusters']): what was
    requested, the gate's thresholds, the files that opened and acted, the pooled counts and decoy curve. None
    when no file carried a record (not requested, or no base channel)."""
    recs = [(x.get("sample_id"), x.get("acid_clusters")) for x in per_stats if x.get("acid_clusters")]
    if not recs:
        return None
    first = recs[0][1]
    curve: dict = {}
    for _sid, r in recs:
        for k, v in (r.get("curve") or {}).items():
            curve[k] = curve.get(k, 0) + int(v)
    n = lambda key: int(sum(int(r.get(key) or 0) for _s, r in recs))   # noqa: E731
    out = {
        "channel": first.get("channel"), "acid": first.get("acid"), "base": first.get("base"),
        "requested": [str(a) for a in (requested or ()) if a in CHANNELS], "source": source,
        "thresholds": {"n_min": N_MIN, "p_max": P_MAX, "ratio_min": RATIO_MIN, "spec_min": SPEC_MIN,
                       "spec_floor": SPEC_FLOOR, "siblings": list(SIBLINGS)},
        "files_total": len(recs),
        "files_open": int(sum(1 for _s, r in recs if r.get("open"))),
        "files_acted": int(sum(1 for _s, r in recs if r.get("acted"))),
        "obs": n("obs"), "decoy_expected": round(float(sum(float(r.get("decoy_mean") or 0) for _s, r in recs)), 3),
        "committed": n("committed"), "relabelled": n("relabelled"), "conflicts": n("conflicts"),
        # the channel's M0 rows left in the per-file ledgers (a committed partner the mass gate cleared is gone)
        "final": n("final"),
        "curve": dict(sorted(curve.items(), key=lambda kv: int(kv[0]))),
    }
    if merged is not None and len(merged) and "adduct" in merged.columns:
        clu = merged["adduct"].astype(str).isin(ADDUCTS)
        out["merged_rows"] = int(clu.sum())
        if "n_files_cluster" in merged.columns:
            nc = pd.to_numeric(merged["n_files_cluster"], errors="coerce").fillna(0)
            # the merged rows one file read as a cluster and the vote printed as the organonitrate
            out["merged_kept_other_reading"] = int(((nc > 0) & ~clu).sum())
    return out
