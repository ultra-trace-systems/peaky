"""Same-air partners of a TOF source: the other reagent channel of the same instrument on the same air.

A dual-reagent TOF alternates its reagent ions minutes apart, so a neutral X in the air is read through both: as
X.NO3- in one batch and X.Br- in the other. The TOF test set reads that partner channel twice.

- **Axis registration** (`register_axis`). The partner's reagent ion list ends low (bromide near m/z 250 with the
  carried-over nitrate core), so most of the bromide channel's organic clusters sit above its last reference ion and
  read at most 5a. A neutral whose ion the partner ESTABLISHED (its cluster at >= 4b on the partner's own axis) and
  that this channel reads on its own reagent cluster -- its heavy twin line present where the cluster carries Br,
  and its residual series co-varying with the partner's at or above the calibrated bar -- is a formula-certain
  anchor here: its offset from its theoretical m/z joins the axis fit (`batch.tofaxis.fit_from_table`, source
  `same-air partner`; the fit's own usability gates, weights and clip apply) near and beyond the last reference ion
  only: registration extends the axis and never re-shapes the span the reference ions define.
- **A positive fact** (`cross_facts`): the same neutral through the other reagent co-varying beyond each run's
  common trend, at a bar this source calibrates against formula neighbours exactly as the route fact does
  (`routes.ROUTE_FACT_*`): each spectrum's median log height over the committed M0s is removed, residuals are
  averaged per UTC hour (the two batches' spectra are minutes apart), and r is taken over the hours both share. Like
  the route fact it lifts a pinned pair to 4a and never pins a split.

Pure but for `SameAir.from_run_dir` (reads the partner's summary, merged ledger and time series)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from peaky.assignment.levels import routes as RT
from peaky.chem import chemistry as C

CLUSTER = {"NO3": "[M+NO3]-", "Br": "[M+Br]-"}
BASE = "[M-H]-"
NMIN_H = 20                    # hours both residual series share
ANCHOR_LEVELS = frozenset({"4c", "4b", "4a", "3b", "3c", "2c"})   # the ion established (4c: the level gradient, the old 4b split)
ANCHOR_SOURCE = "same-air partner"
ANCHOR_SIGMA_MIN = 0.5         # ppm: a per-file scatter below this is no better known than this
HEAVY_TWIN = {"Br": "81Br", "Cl": "37Cl"}
TWIN_SHIFT = {"Br": 1.9979535, "Cl": 1.9970499}          # 81Br - 79Br, 37Cl - 35Cl (Da)
TWIN_RATIO = {"Br": 0.9728, "Cl": 0.3200}                # one atom's heavy / light abundance
TWIN_TOL_PPM = 40.0           # a peak this near the twin position is the twin line (or its blend)
TWIN_BAND = (0.5, 2.0)        # the observed ratio against the expected one: in band = balanced


@dataclass
class SameAir:
    """The partner channel: ``reagent`` (profile name), ``cluster`` (its reagent cluster adduct), ``series``
    (`hourly_cm` of its time series) and ``levels`` (its levelled pairs: neutral_formula, adduct, evidence_level,
    tof_extrapolated / tof_below_span / tof_above_span when known)."""
    name: str
    reagent: str
    cluster: str
    series: dict
    levels: pd.DataFrame | None = None
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_frames(cls, name, reagent, ts, levels=None):
        from peaky.assignment.levels import context as CX
        return cls(name=name, reagent=reagent, cluster=CLUSTER.get(reagent, ""),
                   series=hourly_cm(CX.series_frame(ts)) or {}, levels=levels)

    @classmethod
    def from_run_dir(cls, path, levels=None):
        """The partner from its run directory: reagent from batch_summary.json, the time series from
        per_file/_batch_ts.parquet, its levels from ``levels`` (a frame or a CSV path: e.g. a re-level's
        levels_pairs.csv) or else its merged_ledger.csv's evidence_level column."""
        path = os.path.expanduser(str(path).rstrip("/"))
        summ = json.load(open(os.path.join(path, "batch_summary.json")))
        reagent = str(summ.get("reagent") or "")
        tsp = os.path.join(path, "per_file", "_batch_ts.parquet")
        cols = ["sample_item_id", "datetime_utc", "role", "neutral_formula", "adduct", "height"]
        ts = pd.read_parquet(tsp, columns=cols) if os.path.exists(tsp) else None
        if isinstance(levels, str):
            levels = pd.read_csv(levels, keep_default_na=False, low_memory=False)
        if levels is None:
            mp = os.path.join(path, "merged_ledger.csv")
            if os.path.exists(mp):
                m = pd.read_csv(mp, keep_default_na=False, low_memory=False)
                if "evidence_level" in m.columns:
                    levels = m
        if levels is not None:
            keep = [c for c in ("neutral_formula", "adduct", "evidence_level", "tof_extrapolated", "tof_below_span",
                                "tof_above_span", "mz") if c in levels.columns]
            levels = levels[keep].drop_duplicates(["neutral_formula", "adduct"]).reset_index(drop=True)
        return cls.from_frames(os.path.basename(path), reagent, ts, levels)


def hourly_cm(ts) -> dict | None:
    """{(neutral, adduct): Series(mean residual log height per UTC hour)} of a batch time series' committed M0 rows
    (the tallest row per spectrum): each spectrum's median log height over every committed M0 removed. None without a
    time series or its datetimes."""
    if ts is None or not len(ts) or "datetime_utc" not in ts.columns:
        return None
    t = ts[["sample_item_id", "datetime_utc", "role", "neutral_formula", "adduct", "height"]]
    t = t[(t["role"] == "M0") & t["neutral_formula"].notna() & t["adduct"].notna()]
    t = t[pd.to_numeric(t["height"], errors="coerce") > 0]
    if not len(t):
        return None
    t = t.sort_values("height", ascending=False).drop_duplicates(["neutral_formula", "adduct", "sample_item_id"])
    lh = np.log(t["height"].astype(float))
    res = lh - lh.groupby(t["sample_item_id"]).transform("median")
    D = pd.DataFrame({"n": t["neutral_formula"].astype(str).to_numpy(), "a": t["adduct"].astype(str).to_numpy(),
                      "hour": pd.to_datetime(t["datetime_utc"], utc=True).dt.floor("1h").to_numpy(),
                      "res": res.to_numpy()})
    g = D.groupby(["n", "a", "hour"], sort=False)["res"].mean()
    return {(n, a): s.droplevel([0, 1]) for (n, a), s in g.groupby(level=[0, 1], sort=False)}


def r_hours(a: pd.Series | None, b: pd.Series | None, nmin: int = NMIN_H):
    """(r of two hourly residual series over the hours both have, n hours); (NaN, n) below ``nmin`` or flat."""
    if a is None or b is None:
        return np.nan, 0
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    n = len(j)
    if n < nmin:
        return np.nan, n
    x, y = j.iloc[:, 0].to_numpy(float), j.iloc[:, 1].to_numpy(float)
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, n
    return float(np.corrcoef(x, y)[0, 1]), n


def _key(series: dict, counts: dict, adduct: str):
    """The series key of a neutral (by its counts) read on ``adduct``, whatever spelling the batch gave it."""
    want = RT.fkey(counts)
    for (n, a) in _index(series).get(adduct, {}).get(want, ()):
        return (n, a)
    return None


_IDX: dict = {}


def _index(series: dict) -> dict:
    """{adduct: {count key: [(neutral, adduct)]}} of a series dict (memoised on its identity)."""
    k = id(series)
    hit = _IDX.get(k)
    if hit is None or hit[0] is not series:
        idx: dict = {}
        for (n, a) in series:
            c = RT.fcounts(n)
            if c:
                idx.setdefault(a, {}).setdefault(RT.fkey(c), []).append((n, a))
        hit = _IDX[k] = (series, idx)
    return hit[1]


def calibration(self_series: dict, self_cluster: str, partner: SameAir) -> dict:
    """This source's bar for the cross fact: over its CHO neutrals committed on [M-H]- or its own cluster (one item
    per neutral, its cluster when it has one), the share whose partner cluster co-varies at r >= bar against the
    median share over BR_DELTAS whose formula neighbour's partner cluster does; the bar is the lowest on
    ROUTE_FACT_GRID with >= ROUTE_FACT_MIN_OWN own neutrals and LR >= ROUTE_FACT_LR (None when none qualifies)."""
    out = dict(base=BASE, cluster=self_cluster, partner=partner.cluster, n=0, rows=[], bar=None, lr=np.nan)
    if not self_series or not partner.series or not partner.cluster:
        return out
    items = {}
    for (n, a) in self_series:
        if a not in (BASE, self_cluster):
            continue
        c = RT.fcounts(n)
        if not c or not RT._cho(c):
            continue
        k = RT.fkey(c)
        if k not in items or a == self_cluster:
            items[k] = ((n, a), c)
    out["n"] = len(items)
    if not items:
        return out
    own, nb = [], {d: [] for d in RT.BR_DELTAS}
    for (key, c) in items.values():
        s = self_series[key]
        pk = _key(partner.series, c, partner.cluster)
        own.append(r_hours(s, partner.series.get(pk))[0] if pk else np.nan)
        for d, u in RT.BR_DELTAS.items():
            y = RT.fadd(dict(c), u, 1)
            yk = _key(partner.series, y, partner.cluster) if y else None
            nb[d].append(r_hours(s, partner.series.get(yk))[0] if yk else np.nan)
    own = np.array(own, float)
    N = len(own)
    for t in RT.ROUTE_FACT_GRID:
        n_own = int(np.nansum(own >= t))
        med = float(np.median([np.nansum(np.array(v, float) >= t) / N for v in nb.values()]))
        lr = (n_own / N) / med if med > 0 else (np.inf if n_own else np.nan)
        out["rows"].append(dict(bar=t, n_own=n_own, own=n_own / N, null_median=med, lr=lr))
        if out["bar"] is None and n_own >= RT.ROUTE_FACT_MIN_OWN and lr >= RT.ROUTE_FACT_LR:
            out["bar"], out["lr"] = t, lr
    return out


def calibration_text(cal: dict) -> str:
    if not cal or not cal.get("n"):
        return "no same-air calibration (no CHO neutral on either route)"
    if cal.get("bar") is None:
        return (f"no same-air bar: at no r <= {RT.ROUTE_FACT_GRID[-1]:.2f} do >= {RT.ROUTE_FACT_MIN_OWN} of the "
                f"run's {cal['n']} CHO neutrals co-vary with their partner cluster >= {RT.ROUTE_FACT_LR:g}x as often "
                f"as with a formula neighbour's")
    row = next(r for r in cal["rows"] if r["bar"] == cal["bar"])
    lr = "inf" if not np.isfinite(cal["lr"]) else f"{cal['lr']:.0f}"
    return (f"same-air bar r >= {cal['bar']:.2f} beyond the common trend (own {row['n_own']} of {cal['n']} CHO "
            f"neutrals, LR {lr} vs formula neighbours)")


def cross_facts(keys, self_series: dict, self_cluster: str, partner: SameAir, cal: dict | None = None) -> list:
    """Per (neutral, adduct) in ``keys``: the cross fact's text, or ''. A pair on [M-H]- or this source's cluster
    whose neutral's partner cluster co-varies at r >= the calibrated bar over >= NMIN_H hours."""
    cal = cal or calibration(self_series, self_cluster, partner)
    out = [""] * len(keys)
    if cal.get("bar") is None or not self_series:
        return out
    txt = calibration_text(cal)
    for i, (n, a) in enumerate(keys):
        if a not in (BASE, self_cluster):
            continue
        c = RT.fcounts(n)
        s = self_series.get((n, a))
        pk = _key(partner.series, c, partner.cluster) if c else None
        if s is None or pk is None:
            continue
        r, nh = r_hours(s, partner.series.get(pk))
        if np.isfinite(r) and r >= cal["bar"]:
            out[i] = (f"same neutral through the other reagent ({partner.name}: {pk[0]} {partner.cluster}) co-varies "
                      f"beyond the common trend: r {r:.2f} over {nh} h ({txt})")
    return out


ANCHOR_MIN_FILES = 3          # files committing the cluster: its position is their median


def anchor_rows(ts: pd.DataFrame | None, per_file: dict, self_series: dict, self_cluster: str, partner: SameAir,
                bar) -> pd.DataFrame:
    """The registration anchors this source takes from its partner, measured on this source's batch time series
    (``ts``: sample_item_id, mz, height, role, neutral_formula, adduct) as the reference-ion probe measures its
    ions: a neutral the partner levelled at >= 4b on its own cluster (not outside its axis span) whose cluster here is
    a committed trace; its offset = the median m/z error against the cluster's theoretical m/z over the >=
    ANCHOR_MIN_FILES files that commit it (``per_file``: a file's position is its averaged spectrum's; a single
    spectrum's TOF position scatters several ppm more), its sigma the 1.4826 MAD of those errors, its occurrence the
    share of the batch's spectra its trace is in; where the
    cluster adds a halogen, ``twin_ok`` = its heavy twin line's balance (`_twin`). Kept only when its residual series co-varies with the partner's at
    r >= ``bar``. One row per anchor in the probe-table form `batch.tofaxis.fit_from_table` reads (height NaN: an
    analyte trace is never judged 'bright' against the reference ions)."""
    cols = ["mz_theory", "offset_ppm", "sigma_ppm", "occurrence", "height", "found", "twin_ok", "source",
            "neutral", "channel", "r_same_air", "n_spectra", "n_files"]
    L = partner.levels
    if ts is None or not len(ts) or L is None or not len(L) or bar is None or not self_series:
        return pd.DataFrame(columns=cols)
    est = L[(L["adduct"].astype(str) == partner.cluster) & L["evidence_level"].astype(str).isin(ANCHOR_LEVELS)]
    # a position the partner's axis does not calibrate anchors nothing: an untrusted stretch (tof_extrapolated), or
    # below its first / above its last anchor (tof_below_span / tof_above_span, which carry no 5a ceiling)
    for col in ("tof_extrapolated", "tof_below_span", "tof_above_span"):
        if col in est.columns:
            est = est.loc[~est[col].map(lambda v: str(v).lower() in ("true", "1")).astype(bool)]
    want = {RT.fkey(c): n for n in est["neutral_formula"].astype(str) for c in [RT.fcounts(n)] if c}
    n_spec = max(1, int(ts["sample_item_id"].nunique()))
    halo = next((el for el in HEAVY_TWIN if el in (C.adduct_group(self_cluster) or {})), None)
    pos: dict = {}
    for led in (per_file or {}).values():
        if not {"role", "neutral_formula", "adduct", "mz"} <= set(led.columns):
            continue
        m = led[(led["role"] == "M0") & (led["adduct"].astype(str) == self_cluster)]
        for nn, mz in zip(m["neutral_formula"].astype(str), pd.to_numeric(m["mz"], errors="coerce")):
            c = RT.fcounts(nn)
            if c and np.isfinite(mz):
                pos.setdefault(RT.fkey(c), []).append(float(mz))
    t = ts[ts["adduct"].astype(str) == self_cluster]
    near = ts[["sample_item_id", "mz", "height"]] if halo is not None and "height" in ts.columns else None
    rows = []
    for nn, g in t.groupby(t["neutral_formula"].astype(str), sort=False):
        c = RT.fcounts(nn)
        k = RT.fkey(c) if c else None
        if k not in want:
            continue
        m0 = g[g["role"] == "M0"].drop_duplicates("sample_item_id")
        if not len(m0):
            continue
        try:
            th = C.ion_mz(want[k], self_cluster)
        except Exception:  # noqa: BLE001 -- no ion composition: no anchor
            continue
        r, _nh = r_hours(self_series.get((nn, self_cluster)), partner.series.get(_key(partner.series, c, partner.cluster)))
        if not (np.isfinite(r) and r >= bar):
            continue
        if len(pos.get(k, ())) < ANCHOR_MIN_FILES:
            continue
        e = (np.array(pos[k], float) - th) / th * 1e6
        med = float(np.median(e))
        twin = _twin(m0, near, halo) if halo is not None and near is not None else np.nan
        rows.append(dict(mz_theory=th, offset_ppm=med,
                         sigma_ppm=max(ANCHOR_SIGMA_MIN, 1.4826 * float(np.median(np.abs(e - med)))),
                         occurrence=len(m0) / n_spec, height=np.nan, found=True, twin_ok=twin, source=ANCHOR_SOURCE,
                         neutral=want[k], channel=self_cluster, r_same_air=r, n_spectra=len(m0), n_files=len(e)))
    return pd.DataFrame(rows, columns=cols)


def _twin(m0: pd.DataFrame, ts: pd.DataFrame, halo: str):
    """The heavy twin line of a halogen cluster, measured by height in the spectra its M0 is in: any stamped peak
    within TWIN_TOL_PPM of M0 m/z + the twin shift (a TOF peak there may be stamped to a neighbour reading -- on a
    cluster the +H2 neighbour sits 0.02 Da off the 81Br line, inside its width). True when the median observed /
    expected ratio lies in TWIN_BAND, False when it lies below (too little: no such halogen), NaN when it lies above
    (a neighbour dominates: untestable) or the twin position holds a stamped peak in < half those spectra."""
    d = TWIN_SHIFT[halo]
    m = m0[["sample_item_id", "mz", "height"]].copy()
    m["mz"], m["height"] = pd.to_numeric(m["mz"], errors="coerce"), pd.to_numeric(m["height"], errors="coerce")
    m = m[(m["mz"] > 0) & (m["height"] > 0)]
    if not len(m):
        return np.nan
    tgt = float(np.median(m["mz"])) + d
    w = tgt * TWIN_TOL_PPM * 1e-6 * 2
    cand = ts[(pd.to_numeric(ts["mz"], errors="coerce") - tgt).abs() <= w]
    cand = cand[cand["sample_item_id"].isin(m["sample_item_id"])]
    if not len(cand):
        return np.nan
    j = cand.merge(m.rename(columns={"mz": "mz0", "height": "h0"}), on="sample_item_id")
    j = j[(pd.to_numeric(j["mz"], errors="coerce") - (j["mz0"] + d)).abs() <= (j["mz0"] + d) * TWIN_TOL_PPM * 1e-6]
    if not len(j):
        return np.nan
    j = j.assign(r=pd.to_numeric(j["height"], errors="coerce") / j["h0"]).sort_values("r", ascending=False)
    j = j.drop_duplicates("sample_item_id")
    if len(j) < 0.5 * len(m):
        return np.nan
    q = float(np.median(j["r"])) / TWIN_RATIO[halo]
    return True if TWIN_BAND[0] <= q <= TWIN_BAND[1] else (False if q < TWIN_BAND[0] else np.nan)


REG_OVERLAP_DA = 30.0         # partner anchors join the fit from this far below the reference ions' last kept ion


def register_axis(table: pd.DataFrame | None, anchors: pd.DataFrame):
    """(the axis, the table it was fitted on with the fit's columns). Registration EXTENDS the reference-ion axis: the
    partner anchors join only from REG_OVERLAP_DA below the reference fit's last kept ion upward (inside its span the
    formula-certain reference ions define the axis, and an analyte anchor would only move it), and the refit stands
    only when it carries the span beyond that ion; else the reference fit is returned unchanged. (None, table) when
    nothing can be fitted. Imported here so the levels never import the batch package at load."""
    from peaky.batch import tofaxis as TA
    if table is None or not len(table):
        return None, table
    ax0, t0 = TA.fit_from_table(table)
    if ax0 is None or anchors is None or not len(anchors):
        return ax0, t0
    use = anchors[pd.to_numeric(anchors["mz_theory"], errors="coerce") > ax0.last - REG_OVERLAP_DA]
    if not len(use) or not (use["mz_theory"] > ax0.last).any():
        return ax0, t0
    t = pd.concat([table, use], ignore_index=True, sort=False)
    if "source" in t.columns:
        t["source"] = t["source"].fillna("reagent")
    ax, t1 = TA.fit_from_table(t)
    if ax is None or ax.last <= ax0.last:
        return ax0, t0
    return ax, t1
