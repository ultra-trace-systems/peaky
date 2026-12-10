"""A TOF run's mass-error model: one S/N-aware sigma for the mass gate, the scorer and the search window.

On an Orbitrap-class run the calibrated mass gate judges every reading at one sigma (passes.calibrate: the
scaled MAD of the committed CHO / CHON backbone) and that is the instrument. On a TOF it is not, for two reasons:

  selection  the backbone is chosen on a score with a mass term and only among commits, so its scatter is
             truncated: a chamber nitrate TOF bench read 0.85-1.3 ppm on a backbone of median S/N 19-55, where the
             same lines' file-to-file scatter is 2.3-4.5 ppm (selected on the pattern-only score, 1.1-2.0)
  precision  a TOF centroid's error is the peak width over the square root of its counts: across the files of one
             batch a line's reading scatters as k / sqrt(S/N); `estimate_k` reads k = 21-26 ppm sqrt(S/N) on
             the five days of a chamber nitrate TOF bench and 14-16 on a field TOF (about 4 ppm at S/N 30, 2 at
             120, 0.7 at 1000)

so a correct weak reading 2-3 ppm off is refused at +-2 sigma ~ +-2 ppm while the scorer, at its class width of
~3 ppm, proposes out to the TOF grid's 8 ppm. This module puts one model behind all three, per reading:

    sigma_eff(m, S/N) = min(cap, sqrt(s_ion^2 + g(m)^2 + k^2 / S/N))

  k       the centroid constant (ppm sqrt(S/N)), `estimate_k`: measured on the batch's own spectra, without truth
          and without the gate -- every ISOLATED peak (no other picked peak of its spectrum within ISOLATION_FWHM
          line widths, so no blend can move its centroid) chained across the spectra at <= LINK_PPM, a chain with
          one reading per spectrum in >= MIN_FILES of them a link; each spectrum's median deviation removed (its
          own offset), each reading's deviation from its link's mean scaled by sqrt(n / (n - 1)) (a mean of n
          readings absorbs 1/n of each), k the scaled MAD of deviation x sqrt(S/N) over S/N SNR_LO..SNR_HI
          (below it the noise estimate itself is coarse, above it a few files' residual wobble dominates). A
          per-ion bias is the same in every file and cancels inside a link, so k is the centroid term alone.
          Isolation is judged per reading, not per link (a link whose line is crowded in one spectrum keeps its
          isolated readings): dropping such links whole moved k by 2 % on a bench day (20.2 against 20.6)
          The spread is a bootstrap over links (N_BOOT draws, a fixed seed: the same batch gives the same record)
  s_ion   the scatter of a line about the axis that no file-to-file repeat sees -- a per-ion centroid bias (an
          unresolved neighbour, the peak shape) plus the axis's own error between its calibrants -- measured as the
          leave-one-out sigma of the calibrants that fitted the batch's applied axis: the self-calibrants'
          (batch.tofselfcal, `self_sigma`) on a self-calibrated axis, else the reference ions' (`reference_loo`).
          Their own centroid scatter is inside it: the calibrants are persistent lines read as cross-spectrum
          medians, so it is small, and leaving it in only widens
  g(m)    the axis's growth beyond its calibrated span (tofaxis.GROWTH_PPM_PER_DA per Da past the first / last
          calibrant): inside the span the leave-one-out scatter already holds the axis's error
  cap     the band stays honest: the z_accept band never past BAND_MAX_PPM (+-4 ppm) and the pattern band
          (z_pattern x cap) never past the TOF grid, so the audit's >z_pattern clear still fires inside what the
          scorer proposes (SIGMA_CAP_PPM: 2 ppm; see it for the sweep)
  floor   under `snr_min` = (k / (z_accept x cap))^2 (~27 at k 21, cap 2) a correct reading's own scatter outruns
          the widest band the gate can give it, so the mass cannot judge it: the gate keeps the sigma it had. A floor,
          not a fit: on the bench every refusal the model restored below S/N 20 was off the reviewed lists (28, mostly
          C >= 17 at m/z 800-1000); at cap 2, floors 0 / 10 / 15 / 20 / 30 restored 121 / 110 / 105 / 94 / 85
          refusals, 42 / 42 / 42 / 42 / 41 of them right readings of reviewed ions, 68 / 57 / 52 / 41 / 34 off the
          lists (C >= 17: 32 / 21 / 16 / 13 / 10); the derived floor 87, 41, 36 (11) -- the reviewed lists hold no
          line under S/N ~20 by construction, so they cannot set it. The band is not monotone across the floor
          (+-2 x the calibrated sigma just under it, +-2 x cap just over): under it the gate does not claim the mass
          discriminates, so it keeps the strictest band it had rather than grant a width no reading there can use
  iso     a committed M0's own 13C / 13C2 line read as an M0 of its own is never what the wider band admits
          (passes.core.peak_snr / iso_line_of_committed): the narrow gate refused it rightly

Without a measured k or s_ion -- fewer than MIN_FILES spectra or MIN_READINGS readings, no axis applied, or a
signal-to-noise column that does not track height (then k / sqrt(S/N) has no meaning: a field TOF's column
read Spearman 0.2-0.4 against height) -- there is no model, and every reader behaves exactly as before. There is
no default k: the S/N scale depends on the server's noise estimate and on how many scans a spectrum averages.

Who reads it (PassConfig.tof_error, stamped per batch by assign_batch on a TOF-class batch only):

  gate     passes.core.cal_sigma_at(cfg, mz, snr): max(the calibrated sigma, sigma_eff) -- never tighter than the
           gate before -- and therefore z_of, the in-pass gate (commit_winners), the arbitration's off-trend penalty
           (with the ledger, the 13C-line guard included), the audit, pass 4's acceptance, the pre-pass-4 monster
           demotion, the residual-tier demotion, the halogen-isotope recovery, the ion-only check, the
           reference-list rescue and the siloxane pin, each with the sample peak's own S/N (passes.core.peak_snr;
           the cleanup readers through passes.core.reading_sigma)
  scorer   io.local_scoring: each matched line's mass term at max(the sample's scoring sigma, sigma_eff(line)) --
           not on a sample whose S/N column was swapped for the counting-statistics stand-in (k is on the column's
           scale)
  search   assign.run: the TOF grid tolerance at least z_pattern x cap, so every reading the pattern band can
           accept is proposed (the cap is bounded so this never widens the class grid)

  not moved (each a different question than a formula's own mass band): the isotope-line position windows
  (satellites.iso_position_ppm, the envelope sweep, the commit contract: where a parent's line sits, Orbitrap-strict),
  the labelled-reagent window (labeled.py), the evidence context's element windows, and the tier engine's own
  calibration (tiers._calibrate, which rearbitrate_offcal_degenerate reuses: an isotopologue-backed core a TOF file
  rarely holds, so on a TOF it is skipped as uncalibrated).
  series   a chain proposal (series / GKA / completion in commit_winners, pass 4's deep series) buys the 2..4-sigma
           band without the model; with it only where the end audit would keep the row too (postprocess.
           audit_mass_gate keeps High / Good and rows with an observed isotope line: passes.core.chain_buys_band) --
           a weak chain commit the audit clears must not anchor a later cascade first

Recorded as batch_summary['gate']['tof_error'] (k with its bootstrap spread, s_ion and its source, the cap, the
counts, or why there is no model).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__version__ = "0.2.0"  # cap 2 ppm, bounded by the grid / z_pattern; the search reaches z_pattern x cap
__all__ = ["estimate_k", "link_readings", "reference_loo", "build", "model_cap", "snr_min", "widened", "sigma_eff", "gate_sigma",
           "line_sigma", "search_ppm", "snr_tracks_height"]

LINK_PPM = 15.0           # isolated peaks of different spectra chained at gaps up to this (a TOF line is ~100 ppm wide)
ISOLATION_FWHM = 1.0      # a reading is isolated when no other picked peak of its spectrum is within this many FWHM
MIN_FILES = 3             # a link needs readings in at least this many spectra; a batch needs this many spectra
MIN_READINGS = 100        # k is stated only on at least this many readings inside SNR_LO..SNR_HI
SNR_LO, SNR_HI = 20.0, 300.0
N_BOOT = 200              # bootstrap draws over links for k's spread
BOOT_SEED = 0             # fixed: one batch, one record
BOOT_Q = (16.0, 84.0)     # the spread's percentiles (+-1 sd of a normal)
MAD_K = 1.4826
#: the widest the z_accept band may reach (ppm): past ~4 ppm a TOF nitrate spectrum holds several CHON readings of
#: one line, so the gate would no longer be judging the mass
BAND_MAX_PPM = 4.0
#: the per-reading sigma is capped here: BAND_MAX_PPM / z_accept at the default z_accept 2, and the pattern band
#: 4 x 2 = 8 ppm is the TOF grid (PassConfig.tof_search_ppm), so the audit's z > z_pattern clear still fires inside
#: what the scorer proposes (`build` lowers the cap further for a narrower grid or a wider z_accept). Swept on a
#: chamber nitrate TOF bench (two self-calibrated days, every mass-gate refusal re-judged; truth only measured): the
#: refusals restored are the same at caps 2.0 / 2.5 / 3.0 / 3.5 / 4.0 / none with no floor (every one sat within
#: 4 ppm); with the derived floor cap 2 restores 87 (41 right readings of reviewed ions, 36 off the lists, 11 of them
#: C >= 17) against cap 3's 107 (42, 54, 18). A wider cap only adds readings the lists do not hold. The share of
#: found readings inside +-2 sigma (77 % at cap 2, 86-88 % at 3) rises with any wider band and is no argument for one
SIGMA_CAP_PPM = 2.0
SNR_MIN_SPEARMAN = 0.5    # io.local_scoring's test: a signal-to-noise column tracks height (Spearman >= this)
SNR_ASSESS_MIN_PEAKS = 30
SOURCE_SELF = "self-calibrants' leave-one-out"
SOURCE_REF = "reference ions' leave-one-out"


# --------------------------------------------------------------------------- the signal-to-noise column
def snr_tracks_height(ts: pd.DataFrame, *, spectrum_col: str = "sample_item_id") -> tuple[bool, float]:
    """Whether the batch's signal-to-noise column is one: the median over its spectra of Spearman(height, S/N)
    reaches SNR_MIN_SPEARMAN (io.local_scoring.assess_snr's test, per spectrum). Returns (ok, median rho)."""
    if ts is None or not len(ts) or not {"height", "signal_to_noise"} <= set(ts.columns):
        return False, float("nan")
    rhos = []
    for _, g in ts.groupby(spectrum_col, sort=True):
        h = pd.to_numeric(g["height"], errors="coerce")
        s = pd.to_numeric(g["signal_to_noise"], errors="coerce")
        ok = h.notna() & s.notna() & (h > 0) & (s > 0)
        if int(ok.sum()) < SNR_ASSESS_MIN_PEAKS:
            continue
        rhos.append(float(h[ok].rank().corr(s[ok].rank())))
    if not rhos:
        return False, float("nan")
    rho = float(np.median(rhos))
    return bool(rho >= SNR_MIN_SPEARMAN), rho


# --------------------------------------------------------------------------- k: the centroid constant
def _isolated(mz: np.ndarray, spec: np.ndarray, fwhm_ppm: np.ndarray) -> np.ndarray:
    """Per peak (sorted by spectrum, then m/z): no other peak of the same spectrum within ISOLATION_FWHM x FWHM."""
    n = len(mz)
    iso = np.ones(n, bool)
    if n < 2:
        return iso
    gap = (mz[1:] - mz[:-1]) / mz[1:] * 1e6
    same = spec[1:] == spec[:-1]
    reach = ISOLATION_FWHM * np.maximum(fwhm_ppm[1:], fwhm_ppm[:-1])
    close = same & (gap < reach)
    iso[1:] &= ~close
    iso[:-1] &= ~close
    return iso


def link_readings(ts: pd.DataFrame, fwhm_ppm, *, spectrum_col: str = "sample_item_id") -> pd.DataFrame:
    """The isolated cross-spectrum links of a batch's peaks (see the module docstring): one row per reading with
    `link`, `spectrum`, `mz`, `snr`, `n` (the link's readings) and `dev` (ppm from the link's mean after each
    spectrum's own offset, scaled by sqrt(n / (n - 1))). `fwhm_ppm` maps m/z to the line's FWHM in ppm (a callable),
    or is one number. Deterministic: sorted input, no randomness."""
    cols = ["link", "spectrum", "mz", "snr", "n", "dev"]
    empty = pd.DataFrame({"link": pd.Series(dtype=int), "spectrum": pd.Series(dtype=object),
                          **{c: pd.Series(dtype=float) for c in ("mz", "snr", "n", "dev")}})
    if ts is None or not len(ts) or not {spectrum_col, "mz", "signal_to_noise"} <= set(ts.columns):
        return empty
    t = pd.DataFrame({"spectrum": ts[spectrum_col].astype(str).to_numpy(),
                      "mz": pd.to_numeric(ts["mz"], errors="coerce").to_numpy(float),
                      "snr": pd.to_numeric(ts["signal_to_noise"], errors="coerce").to_numpy(float)})
    t = t[np.isfinite(t["mz"]) & (t["mz"] > 0)].sort_values(["spectrum", "mz"], kind="mergesort")
    mz, spec = t["mz"].to_numpy(), t["spectrum"].to_numpy()
    fw = (np.asarray([float(fwhm_ppm(m)) for m in mz]) if callable(fwhm_ppm)
          else np.full(len(mz), float(fwhm_ppm)))
    t = t[_isolated(mz, spec, fw)].sort_values(["mz", "spectrum"], kind="mergesort").reset_index(drop=True)
    if len(t) < 2:
        return empty
    m = t["mz"].to_numpy()
    brk = np.r_[True, (m[1:] - m[:-1]) / m[1:] * 1e6 > LINK_PPM]
    t["link"] = np.cumsum(brk) - 1
    # a chain holding two readings of one spectrum is not one line (two isolated peaks of a spectrum are > 1 FWHM
    # apart, so this is a chain that walked across a gap at <= LINK_PPM steps): dropped whole
    size = t.groupby("link")["spectrum"].transform("size")
    uniq = t.groupby("link")["spectrum"].transform("nunique")
    t = t[(size == uniq) & (size >= MIN_FILES)].copy()
    if not len(t):
        return empty
    t["n"] = t.groupby("link")["mz"].transform("size")

    def _dev(frame):
        mean = frame.groupby("link")["mz"].transform("mean")
        return (frame["mz"] - mean) / mean * 1e6

    off = _dev(t).groupby(t["spectrum"]).median()           # each spectrum's own offset
    t["mz"] = t["mz"] / (1.0 + t["spectrum"].map(off).fillna(0.0) * 1e-6)
    t["dev"] = _dev(t) * np.sqrt(t["n"] / (t["n"] - 1.0))
    return t[cols].reset_index(drop=True)


def _k_of(dev: np.ndarray, snr: np.ndarray) -> float:
    x = dev * np.sqrt(snr)
    return float(MAD_K * np.median(np.abs(x - np.median(x))))


def estimate_k(ts: pd.DataFrame, fwhm_ppm, *, spectrum_col: str = "sample_item_id") -> dict:
    """The centroid constant k (ppm sqrt(S/N)) of a batch, from its isolated cross-spectrum links (`link_readings`).
    Returns {k, k_lo, k_hi (the bootstrap BOOT_Q percentiles over links), n_readings, n_links, n_spectra, why}; k is
    None (and `why` says why) when it cannot be measured: fewer than MIN_FILES spectra or fewer than MIN_READINGS
    readings at S/N SNR_LO..SNR_HI."""
    n_spec = int(ts[spectrum_col].nunique()) if ts is not None and spectrum_col in getattr(ts, "columns", []) else 0
    out = {"k": None, "k_lo": None, "k_hi": None, "n_readings": 0, "n_links": 0, "n_spectra": n_spec,
           "snr_range": [SNR_LO, SNR_HI], "isolation_fwhm": ISOLATION_FWHM, "link_ppm": LINK_PPM, "why": ""}
    if n_spec < MIN_FILES:
        out["why"] = f"{n_spec} spectra, fewer than the {MIN_FILES} a repeat reading needs"
        return out
    r = link_readings(ts, fwhm_ppm, spectrum_col=spectrum_col)
    r = r[(r["snr"] >= SNR_LO) & (r["snr"] <= SNR_HI) & np.isfinite(r["dev"])]
    out["n_readings"], out["n_links"] = int(len(r)), int(r["link"].nunique()) if len(r) else 0
    if len(r) < MIN_READINGS:
        out["why"] = (f"{len(r)} isolated repeat readings at S/N {SNR_LO:g}-{SNR_HI:g}, fewer than "
                      f"{MIN_READINGS}")
        return out
    dev, snr = r["dev"].to_numpy(float), r["snr"].to_numpy(float)
    k = _k_of(dev, snr)
    # the spread: links resampled with replacement (readings of one link share its mean, so a reading is not the
    # independent unit)
    codes, uniq = pd.factorize(r["link"], sort=True)
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    rng = np.random.default_rng(BOOT_SEED)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[i] for i in pick])
        boots.append(_k_of(dev[idx], snr[idx]))
    lo, hi = np.percentile(boots, BOOT_Q)
    out.update(k=round(k, 3), k_lo=round(float(lo), 3), k_hi=round(float(hi), 3), why="measured")
    return out


# --------------------------------------------------------------------------- s_ion: the calibrants' scatter
def reference_loo(table: pd.DataFrame | None, axis_rec: dict | None) -> tuple[float | None, int]:
    """The reference ions' leave-one-out sigma (1.4826 x median |error|, the self-calibrants' statistic) of the
    batch's reference-ion TOF axis: each kept ion (tofaxis.fit_from_table's `tof_axis_kept`) predicted by the
    axis's model refitted without it -- the weighted median of the others for a constant, the best hinge of the
    others for a hinge (a straight line from the first ion on fewer than tofaxis.MIN_IONS ions). (sigma, n), or
    (None, n) on fewer than tofaxis.MIN_IONS_FEW + 1 kept ions."""
    from peaky.batch import tofaxis as TA
    if table is None or not len(table) or "tof_axis_kept" not in table:
        return None, 0
    k = table[table["tof_axis_kept"].astype(bool)]
    m = pd.to_numeric(k.get("mz_theory"), errors="coerce").to_numpy(float)
    y = pd.to_numeric(k.get("offset_ppm"), errors="coerce").to_numpy(float)
    sg = pd.to_numeric(k.get("sigma_ppm"), errors="coerce").to_numpy(float) if "sigma_ppm" in k else np.ones(len(k))
    ok = np.isfinite(m) & np.isfinite(y)
    m, y, sg = m[ok], y[ok], sg[ok]
    n = len(m)
    if n < TA.MIN_IONS_FEW + 1:
        return None, n
    w = 1.0 / np.square(np.clip(np.where(np.isfinite(sg), sg, TA.MAX_SIGMA_PPM), 0.5, None))
    hinge = str((axis_rec or {}).get("model", "constant")) == "hinge"
    err = []
    for i in range(n):
        keep = np.ones(n, bool)
        keep[i] = False
        if hinge and n - 1 >= TA.MIN_IONS:
            b = TA._best_hinge(m[keep], y[keep], w[keep])
            if b is None:
                return None, n
            _, a, s, m0 = b
        elif hinge and n - 1 >= TA.MIN_IONS_LINE:
            a, s, m0 = TA._line_ls(m[keep], y[keep], w[keep])
        else:
            a, s, m0 = TA._wmedian(y[keep], w[keep]), 0.0, 0.0
        err.append(y[i] - (a + s * max(0.0, m[i] - m0)))
    return float(MAD_K * np.median(np.abs(np.asarray(err)))), n


# --------------------------------------------------------------------------- the model
def model_cap(z_accept: float = 2.0, z_pattern: float = 4.0, grid_ppm: float | None = None) -> float:
    """The model's sigma cap: SIGMA_CAP_PPM, lowered so the z_accept band stays inside BAND_MAX_PPM and the pattern
    band (z_pattern x cap) inside the TOF grid `grid_ppm` (when given): a band wider than what the scorer proposes
    would make the gate's outer clear unreachable."""
    cap = min(SIGMA_CAP_PPM, BAND_MAX_PPM / max(float(z_accept), 1e-9))
    if grid_ppm is not None and np.isfinite(float(grid_ppm)) and float(grid_ppm) > 0:
        cap = min(cap, float(grid_ppm) / max(float(z_pattern), 1e-9))
    return float(cap)


def build(k_rec: dict | None, axis_info: dict | None, ref_table: pd.DataFrame | None = None, *,
          snr_ok: bool = True, snr_rho: float = float("nan"), z_accept: float = 2.0, z_pattern: float = 4.0,
          grid_ppm: float | None = None) -> tuple[dict | None, dict]:
    """The batch's error model (a plain dict: it rides PassConfig into the spawned workers) and its record for
    batch_summary['gate']['tof_error']. The model needs a measured k (`estimate_k`), an APPLIED TOF axis and its
    calibrants' leave-one-out sigma (the self-calibrants' on a self-calibrated axis, else `reference_loo`), and a
    signal-to-noise column that tracks height; otherwise (None, record-with-why) and every reader is unchanged.
    The cap is `model_cap` of the gate's z_accept / z_pattern and the TOF grid `grid_ppm`."""
    rec = {"version": __version__, "model": None, "cap_ppm": SIGMA_CAP_PPM, "band_max_ppm": BAND_MAX_PPM,
           "snr_spearman": None if not np.isfinite(snr_rho) else round(float(snr_rho), 3),
           **({"centroid": dict(k_rec)} if k_rec else {})}
    k = (k_rec or {}).get("k")
    info = axis_info or {}
    tof = info.get("tof_axis") or {}
    applied = tof.get("applied") if info.get("applied") else None
    if not snr_ok:
        rec["why"] = ("the batch's signal-to-noise column does not track height: a k / sqrt(S/N) centroid term "
                      "has no meaning on it")
        return None, rec
    if k is None:
        rec["why"] = f"k not measured ({(k_rec or {}).get('why') or 'no batch time series'})"
        return None, rec
    if not applied:
        rec["why"] = "no TOF axis applied: nothing measures the lines' scatter about it"
        return None, rec
    s_ion, src, n_cal = None, None, 0
    self_sigma = applied.get("self_sigma")
    if applied.get("scope") and self_sigma is not None and np.isfinite(float(self_sigma)):
        s_ion, src, n_cal = float(self_sigma), SOURCE_SELF, len(applied.get("self_cal") or ())
    else:
        s_ion, n_cal = reference_loo(ref_table, applied)
        src = SOURCE_REF if s_ion is not None else None
    if s_ion is None:
        rec["why"] = f"the axis's calibrants' leave-one-out sigma not measurable ({n_cal} kept reference ions)"
        return None, rec
    model = {"k": float(k), "s_ion": float(s_ion), "first": float(applied.get("first", 0.0)),
             "last": float(applied.get("last", 0.0)), "growth": float(applied.get("growth", 0.0)),
             "cap": model_cap(z_accept, z_pattern, grid_ppm), "z_accept": float(z_accept),
             "z_pattern": float(z_pattern)}
    model["snr_min"] = round(snr_min(model), 3)
    rec.update(model={kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in model.items()},
               s_ion_source=src, n_calibrants=int(n_cal), why="built",
               # the model's sigma inside the axis span at a few S/N (None: under the floor, the calibrated sigma)
               sigma_at_snr={str(s): (round(float(sigma_eff(model, 0.5 * (model["first"] + model["last"]), s)), 3)
                                      if s >= model["snr_min"] else None)
                             for s in (10, 20, 30, 100, 300, 1000)})
    return model, rec


def snr_min(model: dict | None) -> float | None:
    """The S/N below which the model grants nothing: where a correct reading's own centroid scatter k / sqrt(S/N)
    reaches the widest band the gate can give it (z_accept x cap), it falls outside that band more than one time in
    three -- its mass cannot judge it, and a wider band would only admit whatever formula lies near. There the gate
    keeps the sigma it had (no concession either way). (k / (z_accept x cap))^2: ~27 at k 21, cap 2, z 2."""
    if not model:
        return None
    return float((float(model["k"]) / (float(model["z_accept"]) * float(model["cap"]))) ** 2)


def widened(model: dict | None, snr) -> bool:
    """Whether the model judges a reading at signal-to-noise `snr`: a model, a finite S/N, at least `snr_min`."""
    if not model or snr is None:
        return False
    try:
        s = float(snr)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(s) and s >= snr_min(model))


def sigma_eff(model: dict | None, mz=None, snr=None):
    """The model's per-reading sigma (ppm) at m/z `mz` and signal-to-noise `snr` (scalars or arrays), capped at the
    model's cap; None without a model. An unknown or non-positive S/N grants no centroid term (the floor terms
    alone): missing information is not evidence that a line is noisy. An unknown m/z grants no growth term. The
    S/N floor (`snr_min`) is the caller's (`gate_sigma`, `line_sigma`)."""
    if not model:
        return None
    s_ion, k, cap = float(model["s_ion"]), float(model["k"]), float(model["cap"])
    snr_a = np.asarray(np.nan if snr is None else snr, float)
    ok = np.isfinite(snr_a) & (snr_a > 0)
    cent2 = np.where(ok, k * k / np.where(ok, snr_a, 1.0), 0.0)
    if mz is None:
        g = np.zeros_like(snr_a)
    else:
        m = np.asarray(mz, float)
        dist = (np.clip(m - float(model["last"]), 0.0, None) + np.clip(float(model["first"]) - m, 0.0, None))
        g = np.where(np.isfinite(m), float(model["growth"]) * dist, 0.0)
    out = np.minimum(cap, np.sqrt(s_ion * s_ion + g * g + cent2))
    return float(out) if np.ndim(out) == 0 else out


def gate_sigma(base: float | None, model: dict | None, mz=None, snr=None) -> float | None:
    """The gate's sigma at one reading: max(`base` -- the calibrated sigma the gate used before -- , sigma_eff) where
    the model judges the reading (`widened`), else `base`. Never tighter than before; None stays None."""
    if base is None or not widened(model, snr):
        return base
    try:
        m = None if mz is None or not np.isfinite(float(mz)) else float(mz)
    except (TypeError, ValueError):
        m = None
    return float(max(float(base), float(sigma_eff(model, m, float(snr)))))


def line_sigma(base: float, model: dict | None, mz, snr):
    """`gate_sigma` over the lines of one candidate (arrays): the scorer's per-line mass width, max(the sample's
    scoring sigma `base`, sigma_eff) on each line the model judges, `base` elsewhere. Returns `base` (a float)
    without a model, so the scorer's call is the one it made before."""
    if not model:
        return base
    snr_a = np.asarray(snr, float)
    lo = snr_min(model)
    ok = np.isfinite(snr_a) & (snr_a >= lo)
    if not ok.any():
        return base
    eff = np.asarray(sigma_eff(model, np.asarray(mz, float), np.where(ok, snr_a, np.nan)), float)
    return np.where(ok, np.maximum(float(base), eff), float(base))


def search_ppm(model: dict | None) -> float | None:
    """The TOF grid tolerance the model asks for: its pattern band at the cap, z_pattern x cap (None without a
    model) -- every reading the gate's widest band could accept is proposed. `model_cap` keeps it inside the grid
    the model was built for, so on the class grid it never widens the search."""
    if not model:
        return None
    return float(float(model.get("z_pattern", 4.0)) * float(model["cap"]))
