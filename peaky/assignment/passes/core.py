"""passes.core — split from the former passes.py monolith."""

from __future__ import annotations

import re
import threading

import numpy as np
import pandas as pd

from peaky.chem import chemistry as C
from peaky.chem import isotopes as ISO
from peaky.assignment import blocked as BL
from peaky.assignment import fluorine as FL
from peaky.assignment import ledger as L
from peaky.assignment import masscal as MC
from peaky.assignment import satellites as SAT
from peaky.assignment import series_gka as G
from peaky.assignment import tof_error as TE


from .config import PassConfig

__all__ = [
    "confidence_label",
    "_BACKBONE_ELEMENTS",
    "CAL_ARB_WEIGHT",
    "calibrate",
    "z_of",
    "cal_center",
    "cal_sigma_at",
    "tof_error_model",
    "peak_snr",
    "reading_sigma",
    "chain_buys_band",
    "iso_line_of_committed",
    "_conf_suffix",
    "relabel_confidence",
    "arbitrate",
    "_f",
    "UnknownAdductError",
    "ABSTRACTION_ADDUCTS",
    "_mech_to_adduct",
    "commit_winners",
    "_prefer_adduct_reading",
    "_iso_list",
    "_commentary",
]


def confidence_label(
    score: float,
    ppm: float | None,
    n_iso: int,
    tied: bool,
    cfg: PassConfig,
    suffix: str = "",
    mz=None,
) -> str:
    # ppm proximity is judged against the CALIBRATED mass center when known, so a
    # uniform instrument offset (e.g. the -2.4 ppm of the uronium source) does not
    # read as "off-mass" and cap every commit at Low. Pre-calibration commits
    # (pass 1, cal_mu still None) use 0 and are re-graded by relabel_confidence
    # once calibrate() has fitted the center. With the peak's m/z the centre is
    # the mass-dependent one (masscal): a -2 ppm sub-80 ion on a -0.12 mDa
    # instrument trend is ON-centre, not "Low".
    center = cal_center(cfg, mz)
    center = 0.0 if center is None else center
    a = abs(ppm - center) if ppm is not None and pd.notna(ppm) else 99.0
    if score >= cfg.tau_high and a <= cfg.ppm * 1.5 and n_iso >= 1 and not tied:
        lab = "High"
    elif score >= cfg.tau_good and a <= cfg.ppm * 2:
        lab = "Good"
    elif score >= cfg.tau_low:
        lab = "Low"
    elif score >= cfg.tau_suspect:
        lab = "Suspect"
    else:
        lab = "Reject"
    return f"{lab} ({suffix})" if suffix and lab not in ("Reject",) else lab


_BACKBONE_ELEMENTS = {"C", "H", "O", "N"}


CAL_ARB_WEIGHT = 0.04


def calibrate(ledger: pd.DataFrame, cfg: PassConfig, *, log=print) -> tuple | None:
    """Fit the instrument's real mass accuracy (mu, sigma of the ppm error)
    over the committed High/Good CHO-CHON backbone and store it on cfg.

    Robust fit: median + scaled MAD, so a few bad commits can't widen the
    window they would then pass through. Returns (mu, sigma, n) or None when
    the backbone is too small to trust."""
    m0 = ledger[(ledger["role"] == L.ROLE_M0) & ledger["ppm_error"].notna()].copy()
    # Select the backbone by SCORE, not the confidence LABEL: the label embeds a
    # |ppm|<=2 sub-gate centered on 0, so at a large systematic mass offset (e.g.
    # the -2.4 ppm uronium source) it would exclude exactly the genuine backbone
    # and bias mu toward 0. Score is offset-independent; the median+MAD then finds
    # the true center robustly. (For a well-calibrated source the two selections
    # coincide.)
    score = pd.to_numeric(m0.get("ion_score"), errors="coerce").fillna(0.0)
    chon = (
        m0["neutral_formula"]
        .astype(str)
        .map(
            lambda f: (
                bool(C.parse_formula(f))
                and set(C.parse_formula(f)) <= _BACKBONE_ELEMENTS
            )
        )
        # .map over an EMPTY (or all-NA) string column has nothing to infer from
        # and hands back the str dtype, so `bool_mask & chon` is a bool/str
        # logical op: a Pandas4Warning today, a raise in pandas 4. A small
        # ledger whose backbone filters to nothing hits exactly that path.
        .astype(bool)
    )
    ppm = m0.loc[(score >= cfg.tau_good) & chon, "ppm_error"].astype(float)
    # the batch axis model's edge carry: a backbone row outside its scope within reach
    # sits on the measured axis; on the carried scale (its ppm less the model's edge
    # value) it measures the same centre as the corrected rows
    carry = getattr(cfg, "axis_edge_carry", None)
    n_carried = 0
    if carry:
        shift = MC.edge_carry_at(carry, m0.loc[ppm.index, "mz"].astype(float).to_numpy())
        n_carried = int(np.count_nonzero(shift))
        ppm = ppm - shift
    if len(ppm) < cfg.cal_min_n:
        log(
            f"[calibrate] backbone too small (n={len(ppm)} < {cfg.cal_min_n}); "
            "mass gate stays off"
        )
        return None
    mu = float(ppm.median())
    sigma = max(float(1.4826 * (ppm - mu).abs().median()), cfg.cal_sigma_floor)
    cfg.cal_mu, cfg.cal_sigma = mu, sigma
    log(
        f"[calibrate] backbone n={len(ppm)}: ppm mu={mu:+.3f} sigma={sigma:.3f} "
        f"-> accept |z|<={cfg.cal_z_accept} ({mu - cfg.cal_z_accept * sigma:+.2f}"
        f"..{mu + cfg.cal_z_accept * sigma:+.2f} ppm), pattern-evidence up to "
        f"|z|<={cfg.cal_z_pattern}"
        + (f"; {n_carried} backbone rows outside the axis model's scope read on the carried "
           "scale (the model's edge removed)" if n_carried else "")
    )
    # MASS-DEPENDENT centre (masscal): the Orbitrap's low-mass residual is an
    # absolute offset, i.e. ppm ~ 1/mz. Fitted on the same backbone; accepted
    # only under masscal's rule (3-SE slope, beats the constant model, |b| cap),
    # so a flat source keeps the constant model. Consumers that know the peak's
    # m/z get z against this centre, held constant outside the backbone range.
    #
    # The trend's backbone is chosen by the PATTERN-ONLY score (C42): the full
    # score's mass term is judged against the scorer's one constant offset, so a
    # Good-by-full-score backbone holds only rows already near that offset -- a
    # 1/mz trend is cut out of the very points it is fitted on (the labelled-
    # nitrate Orbitrap: rejected in 12/12 files, and on all 12 pooled, at any
    # score cut). The robust fit's own trimming and acceptance rule then judge
    # the mass errors. Rows without a pattern-only score fall back to the full one.
    # A pattern only counts where it was TESTED: the row carries an observed
    # isotope line (an attached child). A dim O-rich mass coincidence whose
    # every satellite is below detection scores ~1 on the pattern -- nothing
    # contradicts it -- and on the labelled-nitrate files such rows above m/z
    # 400 sat ~0.4 ppm off the trend and failed its variance test in 12/12.
    pattern = (pd.to_numeric(m0["ion_score_massfree"], errors="coerce")
               if "ion_score_massfree" in m0.columns else pd.Series(float("nan"), index=m0.index))
    tsel = pattern.where(pattern.notna(), score)
    kids = ledger.loc[ledger["role"] == L.ROLE_ISO, "parent_peak_id"].value_counts()
    tested = m0["peak_id"].map(kids).fillna(0) >= 1
    trend_rows = m0.loc[(tsel >= cfg.tau_good) & chon & tested]
    trend_mz = trend_rows["mz"].astype(float).to_numpy()
    trend_ppm = trend_rows["ppm_error"].astype(float).to_numpy()
    if carry:
        trend_ppm = trend_ppm - MC.edge_carry_at(carry, trend_mz)
    owner = getattr(cfg, "axis_trend_owner", None)
    fit = None if owner else MC.fit_mass_trend(
        trend_mz, trend_ppm,
        min_n=cfg.cal_min_n, sigma_floor=cfg.cal_sigma_floor)
    if owner:
        # the batch's applied axis already removed the m/z-dependent offset (PassConfig.axis_trend_owner): a trend fitted
        # on its residuals would apply the same correction twice
        cfg.cal_a = cfg.cal_b = cfg.cal_sigma_trend = None
        cfg.cal_mz_lo = cfg.cal_mz_hi = None
        cfg.cal_trend_n = None
        log(f"[calibrate] mass trend not fitted: the batch's applied {owner} owns the m/z-dependent centre; "
            "constant centre kept")
    elif fit is not None:
        cfg.cal_a, cfg.cal_b, cfg.cal_sigma_trend = fit.a, fit.b, fit.sigma
        cfg.cal_mz_lo, cfg.cal_mz_hi = fit.mz_lo, fit.mz_hi
        cfg.cal_trend_n = fit.n
        log(
            f"[calibrate] mass trend: ppm = {fit.a:+.3f} {fit.b:+.3f}*1000/mz (abs "
            f"offset {fit.b:+.3f} mDa; n={fit.n} of {len(trend_rows)} isotope-tested pattern-Good, "
            f"sigma={fit.sigma:.3f}, backbone "
            f"m/z {fit.mz_lo:.0f}-{fit.mz_hi:.0f}) -> centre "
            + ", ".join(f"{cal_center(cfg, m):+.2f} @{m}" for m in (60, 100, 200, 400))
            + " ppm"
        )
    else:
        cfg.cal_a = cfg.cal_b = cfg.cal_sigma_trend = None
        cfg.cal_mz_lo = cfg.cal_mz_hi = None
        cfg.cal_trend_n = None
        log(f"[calibrate] mass trend not accepted (on {len(trend_rows)} isotope-tested "
            "pattern-Good rows); constant centre kept")
    return mu, sigma, len(ppm)


def _has_trend_at(cfg: PassConfig, mz) -> bool:
    return (mz is not None and getattr(cfg, "cal_b", None) is not None
            and not pd.isna(mz) and float(mz) > 0)


def cal_center(cfg: PassConfig, mz=None) -> float | None:
    """The calibrated ppm centre: mass-dependent at `mz` when the trend is fitted
    (masscal.centre, clamped to the backbone's m/z coverage), else the constant
    cal_mu; None when uncalibrated. At a line outside a sub-ppm batch axis model's
    scope within its reach (cfg.axis_edge_carry) the model's correction at the
    nearer end is added (masscal.carried_centre): that line was not corrected."""
    if cfg.cal_mu is None:
        return None
    if _has_trend_at(cfg, mz):
        c = MC.centre(cfg.cal_a, cfg.cal_b, mz,
                      getattr(cfg, "cal_mz_lo", None), getattr(cfg, "cal_mz_hi", None))
    else:
        c = cfg.cal_mu
    carry = getattr(cfg, "axis_edge_carry", None)
    if carry and mz is not None and not pd.isna(mz):
        return MC.carried_centre(carry, c, float(mz))
    return c


def cal_sigma_at(cfg: PassConfig, mz=None, snr=None) -> float | None:
    """The calibrated ppm sigma: the trend sigma with the absolute floor at `mz`
    when the trend is fitted (masscal.sigma_at), else the constant cal_sigma;
    None when uncalibrated. On a TOF-class run with the batch's error model
    (PassConfig.tof_error, assignment.tof_error) and the reading's own signal-to-
    noise `snr`, max(that, the model's S/N-aware sigma) -- never tighter, and
    exactly as before without a model, without an S/N, under the model's S/N floor
    or off a TOF (tof_error.gate_sigma)."""
    if cfg.cal_sigma is None:
        return None
    if _has_trend_at(cfg, mz):
        base = MC.sigma_at(cfg.cal_sigma_trend or cfg.cal_sigma, mz,
                           getattr(cfg, "cal_abs_floor_mda", MC.ABS_FLOOR_MDA))
    else:
        base = cfg.cal_sigma
    model = tof_error_model(cfg)
    if model is None or snr is None:
        return base
    return TE.gate_sigma(base, model, mz, snr)


def reading_sigma(cfg: PassConfig, base, mz, ledger: pd.DataFrame | None, peak_id):
    """The sigma a later-stage reader (cleanup, the reference-list rescue) judges one ledger reading at: its own
    `base` (the constant cfg.cal_sigma it always used) off a TOF error model -- exactly as before, so an
    Orbitrap-class run is unchanged even with a fitted trend -- and on a TOF-class run with the model the gate's own
    sigma, cal_sigma_at(cfg, mz, peak_snr(...)): the trend base and the S/N term the commit used, so a reading the
    gate accepted is not read 'off-calibration' a few stages later. `base` where cal_sigma_at has no answer."""
    if tof_error_model(cfg) is None:
        return base
    try:
        m = None if mz is None or pd.isna(mz) else float(mz)
    except (TypeError, ValueError):
        m = None
    s = cal_sigma_at(cfg, m, peak_snr(ledger, peak_id, cfg))
    return base if s is None else s


def chain_buys_band(cfg: PassConfig, score, ppm, n_iso, tied, mz=None) -> bool:
    """Whether a chain proposal (a series / GKA / completion commit in commit_winners, pass 4's deep series) buys the
    2..4-sigma band on its chain membership alone. Off a TOF error model: always, as before. On a TOF-class run with
    the model: only where the end audit (postprocess.audit_mass_gate) would keep it too -- a reading graded High or
    Good (confidence_label; the audit never clears those). A weak chain commit beyond 2 sigma is one the audit clears,
    and an in-pass commit the audit will clear must not anchor a cascade first. An observed isotope line (n_iso) buys
    the band in every case; the caller tests that."""
    if tof_error_model(cfg) is None:
        return True
    if score is None or pd.isna(score):
        return False
    return confidence_label(float(score), ppm, int(n_iso or 0), bool(tied), cfg,
                            mz=mz).startswith(("High", "Good"))


def tof_error_model(cfg: PassConfig) -> dict | None:
    """The batch's TOF error model when this run judges readings by it: a TOF-class run
    carrying one (assign_batch stamps PassConfig.tof_error); None everywhere else."""
    model = getattr(cfg, "tof_error", None)
    if not model or getattr(cfg, "instrument_class", None) != "tof":
        return None
    return model


def peak_snr(ledger: pd.DataFrame | None, peak_id, cfg: PassConfig):
    """The signal-to-noise of the sample peak `peak_id` as the TOF error model reads it
    (cal_sigma_at's `snr`): None without a model (nothing is looked up, so an
    Orbitrap-class run never pays for it), without the peak or its S/N, and where
    the peak is a committed M0's own 13C / 13C2 line (`iso_line_of_committed`): the
    widened band is never what admits a parent's isotope line as an M0 of its own."""
    if tof_error_model(cfg) is None or ledger is None or peak_id is None:
        return None
    hit = ledger.index[ledger["peak_id"] == peak_id] if "peak_id" in ledger.columns else []
    if not len(hit):
        return None
    row = ledger.loc[hit[0]]
    snr = pd.to_numeric(pd.Series([row.get("signal_to_noise")]), errors="coerce").iloc[0]
    if not np.isfinite(snr):
        return None
    if iso_line_of_committed(ledger, row.get("mz"), row.get("height"), exclude=peak_id, cfg=cfg):
        return None
    return float(snr)


#: `iso_line_of_committed`: the carbon isotope lines a committed M0 owns, their position window (ppm; a TOF line is
#: ~100 ppm wide, so its 13C line sits inside the same few ppm as the parent's axis error) and the height band in
#: which the parent's predicted line explains the peak (iso-envelope sweep's loose band, postprocess)
ISO_LINE_SHIFTS = (1.0033548378, 2.0067096756)
ISO_LINE_PPM = 6.0
ISO_LINE_RATIO = (0.3, 3.5)
#: 13C / 12C natural abundance ratio (1.07 % / 98.93 %): an ion of n carbons carries its 13C line at ~n x this
C13_PER_C = 0.0108


def iso_line_of_committed(ledger: pd.DataFrame, mz, height, *, exclude=None, cfg: PassConfig | None = None) -> bool:
    """Whether a peak at (`mz`, `height`) is the 13C (+1.00335) or 13C2 (+2.00671) line of
    a committed M0 of `ledger` that explains it: within ISO_LINE_PPM of the position and
    its height within ISO_LINE_RATIO x the parent's predicted line (chemistry.c13_ratio
    of the parent's ion formula; the 13C2 line as its square over two). A 13C / M+2 line
    read as M0 is a mass-coincidence the narrow gate refused correctly; the TOF error
    model's wider band must not restore it (peak_snr).

    On a TOF-class `cfg` the M+1 line is read as the TOF isotope scoring reads it
    (assignment.tof_m1): predicted at the parent's whole nominal +1 share, and explained
    up to the run's M+1 ceiling at its height (cfg.tof_m1_model, the prior before the
    `tof_m1` stage fits it -- never fitted here), never less than ISO_LINE_RATIO's upper
    end: a dim TOF M+1 reads 3-9x its share, and the one band that calls it the parent's
    line elsewhere (the one-sided clamp, the sweeper's attach cap) must call it so here."""
    try:
        mz, height = float(mz), float(height)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(mz) and np.isfinite(height) and height > 0):
        return False
    m0 = ledger[ledger["role"] == L.ROLE_M0]
    if exclude is not None:
        m0 = m0[m0["peak_id"] != exclude]
    if not len(m0):
        return False
    pmz = pd.to_numeric(m0["mz"], errors="coerce").to_numpy(float)
    tof = getattr(cfg, "instrument_class", None) == "tof"
    if tof:
        from peaky.assignment import tof_m1 as TM
        m1 = getattr(cfg, "tof_m1_model", None)
        m1_edge = (m1 or {}).get("edge") or getattr(cfg, "noise_edge_cps", None)
    for n, shift in enumerate(ISO_LINE_SHIFTS, start=1):
        near = np.flatnonzero(np.abs(pmz + shift - mz) / mz * 1e6 <= ISO_LINE_PPM)
        for j in near:
            r = m0.iloc[j]
            ph = pd.to_numeric(pd.Series([r.get("height")]), errors="coerce").iloc[0]
            nc = C.parse_formula(str(r.get("ion_formula") or "")).get("C", 0)
            if not (np.isfinite(ph) and ph > 0 and nc > 0):
                continue
            rel = nc * C13_PER_C if n == 1 else (nc * C13_PER_C) ** 2 / 2.0
            hi = ISO_LINE_RATIO[1]
            if n == 1 and tof:
                rel = TM.m1_ratio(str(r.get("ion_formula") or ""))
                hi = max(hi, TM.ceiling(m1, TM.x_of(rel, float(ph), m1_edge)))
            ratio = height / (ph * rel)
            if ISO_LINE_RATIO[0] <= ratio <= hi:
                return True
    return False



def z_of(ppm, cfg: PassConfig, mz=None, snr=None) -> float | None:
    """Calibrated z-score of a ppm error; None when uncalibrated or ppm is NaN.
    With the peak's `mz` and a fitted mass trend (cfg.cal_b) the centre and
    sigma are mass-dependent (cal_center / cal_sigma_at -> masscal); without an
    m/z the constant centre applies. `snr` (the sample peak's own signal-to-noise)
    reaches cal_sigma_at: on a TOF-class run with the batch's error model it widens
    the sigma to the reading's own precision (assignment.tof_error)."""
    if cfg.cal_mu is None or cfg.cal_sigma is None:
        return None
    if ppm is None or pd.isna(ppm):
        return None
    return abs(float(ppm) - cal_center(cfg, mz)) / cal_sigma_at(cfg, mz, snr)


def _conf_suffix(conf) -> str:
    """The parenthetical method tag of a confidence label ('Good (series)' ->
    'series'); '' when there is none."""
    m = re.search(r"\(([^)]+)\)", str(conf or ""))
    return m.group(1) if m else ""


def relabel_confidence(ledger: pd.DataFrame, cfg: PassConfig, *, log=print) -> int:
    """Re-grade committed-M0 confidence labels against the calibrated mass center.

    Pass 1 commits BEFORE calibrate() runs, so at a large systematic mass offset
    its labels -- judged against 0 ppm -- read the whole high-score backbone as
    'Low', which then caps the report tier at Candidate and (because the tier
    engine recalibrates off High/Good rows) starves the mass-error gate. Re-judged
    against cal_mu the backbone recovers its true High/Good grade, while an
    off-trend mass monster that looked Good near 0 is correctly demoted. The
    method suffix (series / siloxane / ...) is preserved. No-op when uncalibrated.
    """
    if cfg.cal_mu is None:
        return 0
    # only the UNLOCKED pass-1 backbone: locked commits (pass-0 known species,
    # the siloxane ladder, any pass-1 High) carry a DELIBERATE grade -- e.g. a
    # known composite contaminant (silanediol n=4, ~35% Mascope score) is locked
    # by the known-species privilege and must not be re-graded to Reject here.
    m0 = ledger[(ledger["role"] == L.ROLE_M0) & ~ledger["locked"].astype(bool)]
    kids = (
        ledger[ledger["role"] == L.ROLE_ISO]
        .groupby("parent_peak_id")["peak_id"]
        .nunique()
    )
    n = 0
    for i, r in m0.iterrows():
        vals = [
            float(v)
            for v in (r.get("ion_score"), r.get("compound_score"))
            if v is not None and pd.notna(v)
        ]
        score = min(vals) if vals else 0.0
        n_iso = int(kids.get(r["peak_id"], 0))
        tied = bool(r.get("tied")) if pd.notna(r.get("tied")) else False
        new = confidence_label(
            score,
            r.get("ppm_error"),
            n_iso,
            tied,
            cfg,
            _conf_suffix(r.get("confidence")),
            mz=r.get("mz"),
        )
        if new != str(r.get("confidence")):
            ledger.at[i, "confidence"] = new
            n += 1
    if n:
        log(
            f"[relabel] re-graded {n} confidence labels to the calibrated center "
            f"(mu={cfg.cal_mu:+.2f} ppm, sigma={cfg.cal_sigma:.2f})"
        )
    return n


#: the nitrate cluster channels and the reagent atom each adds beside H O3
_NITRATE_CLUSTER = {"[M+NO3]-": "N", "[M+^NO3]-": "^N"}


def _tof_run(cfg) -> bool:
    """The run is TOF-class (PassConfig.instrument_class 'tof': the batch's
    resolved class, or assign.run's own). The same-ion cluster-first rules below
    are TOF-only: an Orbitrap nitrate run reads the NOx-skeleton tie-break alone
    (`nox_skeleton`), and an unknown class keeps today's order."""
    return cfg is not None and getattr(cfg, "instrument_class", None) == "tof"


def _run_channels(cfg) -> tuple:
    """The run's own analyte channels (`PassConfig.run_adducts`, stamped by
    assign.run): the one channel guard of both TOF nitrate rules -- the twin
    tie-break (`_nitrate_twin_first`) and the commit-time relabel
    (`_nitrate_cluster_reading`). A carried-over [M+NO3]- (pass 0's only) or an
    opted-in side channel on a bromide run is not one of them, so it never
    takes a [M-H]- reading's label; empty (a caller that never stamped it)
    turns both rules off."""
    return tuple(getattr(cfg, "run_adducts", ()) or ())


def minor_channels_of(cfg) -> tuple:
    """The minor (background) channels in force on this run: `cfg.minor_channels`
    less a profile-only channel (io_mascope.PROFILE_ONLY_ADDUCTS) that the run's
    own reagent profile lists among its analyte channels (`_run_channels`). The
    one such case is [M]-.: a background channel of every other negative run, the
    MAIN channel of the negative fluoranthene source (profiles.LUMO_NEG). Every
    run whose channels hold no profile-only adduct reads the tuple unchanged.
    Read by the arbitration's eff_score penalty, the minor-channel commit gate and
    the speculative-residual demote (cleanup.demote_speculative_residual)."""
    mc = tuple(getattr(cfg, "minor_channels", None) or ())
    from peaky.io.io_mascope import PROFILE_ONLY_ADDUCTS
    own = {a for a in _run_channels(cfg) if a in PROFILE_ONLY_ADDUCTS}
    return tuple(a for a in mc if a not in own) if own else mc


def _plausible_cluster_neutral(xf: str, profile) -> bool:
    """The acid exception of the TOF nitrate rules, as one predicate: the
    cluster reading's neutral X is reported only where the run's filter admits
    it (contexts.filter_by_profile) AND it can hold an anion at all
    (cleanup.anion_implausible is None). A hydrocarbon or an N-only X passes
    the filter and the DBE / oxygen checks, yet cleanup.demote_implausible_
    ionization rules its cluster impossible after the fact -- C14H15NO3 [M-H]-
    re-read as C14H14 [M+NO3]- would turn an Assigned nitroaromatic acid into a
    row below assignability. Where X fails either test the [M-H]- reading is the
    only plausible decomposition of the ion, and it stays."""
    from peaky.chem import contexts as X
    from peaky.assignment import cleanup as CL   # lazy: cleanup reads this module
    return bool(X.filter_by_profile(xf, profile)[0]) and CL.anion_implausible(xf) is None


def _nitrate_twin_first(grp: pd.DataFrame, profile, cfg=None) -> tuple[pd.DataFrame, object]:
    """The same-ion nitrate twin tie-break. X [M+NO3]- and (X + HNO3) [M-H]-
    are the same ion, so no MS1 evidence separates them; the reagent-cluster
    reading is the preferred decomposition (reflists, tiers._drop_decomposition_
    aliases, the halide rule in `_prefer_adduct_reading`). Two switches:

    - ``profile.nox_skeleton`` (an Orbitrap nitrate run): before the skeleton
      reading the context filter kept the [M-H]- reading of an organonitrate-
      shaped X + HNO3 out, so the cluster reading was the one reported; with it
      both often pass, and the order would fall to the scores. So an [M-H]-
      winner the run's filter admits ONLY through a NOx skeleton
      (contexts.skeleton_only) yields to its scored [M+NO3]- (or [M+^NO3]-)
      twin. The opposite case (a skeleton-only cluster reading beside a
      raw-admissible [M-H]- twin) does not arise on the ambient C3-C8 CHNO grid:
      X + HNO3 keeps X's DBE/C and raises O/C and N/C.
    - a TOF-class run (`_tof_run`; no skeleton readings there): an [M-H]-
      winner yields to its scored cluster twin whenever the twin sits on one of
      the run's own channels (`_run_channels`) and its X is a plausible anion
      neutral (`_plausible_cluster_neutral`: the run's filter admits it and it
      is no hydrocarbon or N-only formula) -- the acid exception keeps the
      [M-H]- reading where X fails it (a nitroaromatic acid whose X is no
      plausible neutral). It applies wherever arbitrate() is handed the
      profile: passes 1 / 2, the pass-3 contaminant arbitration and the
      residual stage B alike, since the two readings are one ion everywhere. Without it the order between two equal scores fell
      to the priors: a reference-list organonitrate's tie-break bonus beat the
      cluster reading's lower nitrogen prior on a chamber nitrate TOF bench, so
      the same ion was reported as the organonitrate. A labelling convention,
      not an identification: the ion, its score and its ppm are unchanged.

    ``grp`` is one peak's rows sorted by eff_score; returns (rows with the
    cluster reading first, the demoted twin's index or None). A no-op unless
    one of the two switches is on."""
    skeleton = profile is not None and getattr(profile, "nox_skeleton", False)
    tof = not skeleton and profile is not None and _tof_run(cfg)
    if not (skeleton or tof) or len(grp) < 2:
        return grp, None
    top = grp.iloc[0]
    if top["adduct_label"] != "[M-H]-":
        return grp, None
    want = {k: v for k, v in C.parse_formula(str(top["compound_formula"])).items() if v}
    for j in range(1, len(grp)):
        r = grp.iloc[j]
        atom = _NITRATE_CLUSTER.get(r["adduct_label"])
        if atom is None:
            continue
        x = dict(C.parse_formula(str(r["compound_formula"])))
        for el, n in (("H", 1), (atom, 1), ("O", 3)):
            x[el] = x.get(el, 0) + n
        if {k: v for k, v in x.items() if v} != want:
            continue
        from peaky.chem import contexts as X
        if skeleton:
            if not X.skeleton_only(str(top["compound_formula"]), profile):
                return grp, None
        elif (r["adduct_label"] not in _run_channels(cfg)
              or not _plausible_cluster_neutral(str(r["compound_formula"]), profile)):
            return grp, None
        order = [j] + [i for i in range(len(grp)) if i != j]
        return grp.iloc[order], grp.index[0]
    return grp, None


def _ion_keyed_reflist(base: pd.DataFrame, listed: pd.Series) -> pd.Series:
    """The reference-list prior keyed on the ION a reading names, not on its
    neutral: every reading of one peak whose ion (tiers._ion_counts, labelled
    reagent atoms kept apart) equals a listed reading's ion is credited too. A
    list entry names a compound, but on the spectrum it is an ion, and the
    same-ion decompositions of that ion (X [M+NO3]- and X + HNO3 [M-H]-) are
    one measurement; a bonus that follows only the listed label decides a
    same-ion tie by the label the list happened to print. TOF runs only
    (`arbitrate`); a reading whose adduct does not parse is its own ion."""
    from peaky.assignment import tiers as TI
    keys = []
    for pid, cf, ad in zip(base["sample_peak_id"], base["compound_formula"], base["adduct_label"]):
        cnt = TI._ion_counts(cf, ad, labelled=True)
        keys.append((pid, frozenset(cnt.items())) if cnt else (pid, f"{cf} {ad}"))
    key = pd.Series(keys, index=base.index)
    hit = set(key[listed.to_numpy(dtype=bool)])
    return key.map(lambda k: k in hit).astype(bool)


def arbitrate(scored: pd.DataFrame, cfg: PassConfig, profile=None, *,
              c13_alias: dict | None = None, ledger: pd.DataFrame | None = None) -> dict:
    """Decide a single best M0 owner per peak from the flat per-isotopologue
    scored table, with complexity-penalised effective scores. ``profile`` (the
    run's ContextProfile) turns on the same-ion nitrate twin tie-break
    (`_nitrate_twin_first`): when its ``nox_skeleton`` switch is set, and on a
    TOF-class run (``cfg.instrument_class``), where the reference-list prior is
    also keyed on the ion (`_ion_keyed_reflist`).
    ``c13_alias`` ({peak_id: its 13C line}, fluorine.c13_lines; pass 3 hands it
    for the fluorinated family) adds the 13C carbon-count term between a peak's
    sub-mDa aliases (fluorine.c13_alias_penalties): where the line is testable,
    a reading whose carbon count it contradicts pays an effective-score charge
    -- the C8 vs H1F5 alias (0.16 mDa) is otherwise settled by the mass term.
    ``ledger`` (the file's ledger; every pass hands it) gives the off-trend
    penalty the sample peak's S/N as the commit gate reads it (peak_snr: the
    ledger's column, None on a committed M0's own 13C line) on a TOF-class run
    with the batch's error model; without it the scorer's `sample_peak_snr`.

    Returns:
      {
        'winners':  DataFrame[peak_id, neutral, adduct, ion_formula, ion_score,
                              compound_score, raw_score, eff_score, ppm_error,
                              n_iso, tied, alternatives(list)],
        'iso_children': DataFrame[peak_id, parent_peak_id, iso_label, iso_score],
      }
    """
    if scored is None or len(scored) == 0:
        return {"winners": pd.DataFrame(), "iso_children": pd.DataFrame()}

    # base ions that matched a real peak with a usable ion score
    base = scored[
        scored["is_base"]
        & scored["sample_peak_id"].notna()
        & scored["ion_score"].notna()
    ].copy()
    if len(base) == 0:
        return {"winners": pd.DataFrame(), "iso_children": pd.DataFrame()}

    base["raw_score"] = base[["ion_score", "compound_score"]].min(axis=1, skipna=True)

    # Mascope-confirmed isotopologues per (compound, ion): non-base rows for the
    # same ion that matched a real peak with score > 0.4
    iso = scored[
        (~scored["is_base"])
        & scored["sample_peak_id"].notna()
        & (pd.to_numeric(scored["iso_score"], errors="coerce").fillna(0) > 0.4)
    ]
    iso_count = (
        iso.groupby(["compound_formula", "ion_formula"])["sample_peak_id"]
        .nunique()
        .to_dict()
    )

    # diagnostic isotope labels confirmed per (compound, ion), e.g. {'13C','81Br','34S'}
    iso_labels: dict[tuple, set] = {}
    for (cf, ifl), g in iso.groupby(["compound_formula", "ion_formula"]):
        labs: set[str] = set()
        for lab in g["iso_label"].astype(str):
            labs.update(lab.split("+"))
        iso_labels[(cf, ifl)] = labs

    # Evidence-adjusted penalty on the NEUTRAL. The complexity prior (skepticism
    # about heteroatoms) applies, BUT a heteroatom whose diagnostic isotope is
    # Mascope-confirmed has its skepticism WAIVED -- direct evidence overrides
    # the prior. Heteroatoms with a usable isotope diagnostic and no confirmation
    # additionally take the gate penalty. Elements without a light-isotope
    # diagnostic (N, P, I, F -- all effectively mono-isotopic) keep the plain
    # complexity prior; those are corroborated by cross-channel/series evidence
    # at tier time, not by an isotope twin. Si DOES have a diagnostic twin
    # (29Si/30Si), so it is gated here -- a diag TUPLE credits either the M+1
    # (29Si) or M+2 (30Si) line (str.startswith accepts a tuple of prefixes).
    _DIAG = {
        "Cl": ("37Cl", cfg.het_iso_penalty_halogen),
        "Br": ("81Br", cfg.het_iso_penalty_halogen),
        "S": ("34S", cfg.het_iso_penalty_S),
        "Si": (("29Si", "30Si"), cfg.het_iso_penalty_Si),
    }
    # OBSERVABILITY of the gate above. The gate is an argument from a missing
    # satellite, and it only holds when the satellite could have been SEEN: on a
    # peak whose 34S/37Cl/81Br/29Si line is predicted below the picker's floor,
    # the twin is absent because nothing could have shown it, not because the
    # heteroatom is absent. Charging the gate there makes "we could not have
    # looked" into evidence against the formula -- and since the penalty is
    # subtracted from eff_score it does not merely soften the row, it hands the
    # peak to a competing formula. So a sub-floor satellite WAIVES the gate; the
    # plain complexity prior still applies, because unobservable is not
    # confirmation either (same reading as the reflist rescue's dim branch,
    # assignment/reflists.py -- "tentative lead, not confirmed"). The gate is
    # resolved here rather than per row; an offline caller with no gate in force
    # (PassConfig.height_cutoff raises) gets no waiver and today's behaviour.
    try:
        sat_floor = cfg.height_cutoff
    except RuntimeError:
        sat_floor = None

    def _evidence_penalty(row) -> float:
        cnt = C.parse_formula(row["compound_formula"])
        labs = iso_labels.get((row["compound_formula"], row["ion_formula"]), set())
        # the M0's own height, in the units the gate is expressed in. UNKNOWN
        # height -> no waiver: the waiver needs positive evidence that the
        # satellite was out of reach, and a missing height is not that.
        h = row.get("sample_peak_intensity")
        h = float(h) if h is not None and pd.notna(h) else None
        pen = 0.0
        for el, n in cnt.items():
            if n <= 0 or el not in C._COMPLEXITY_WEIGHT:
                continue
            prior = min(C._COMPLEXITY_WEIGHT[el] * n * 0.01, cfg.complexity_cap)
            if el in _DIAG:
                diag, gate = _DIAG[el]
                confirmed = any(s.startswith(diag) for s in labs)
                if el == cfg.reagent_element:
                    # ion isotope can't prove NEUTRAL ownership of the reagent
                    # halogen: keep the prior; gate only if not even ion-level
                    # confirmation exists. NOT observability-waived: this branch
                    # is about neutral-vs-ion OWNERSHIP of a halogen the reagent
                    # also supplies, and the ion's twin is as bright as the ion --
                    # brightness never made that question answerable.
                    pen += prior + (0.0 if confirmed else gate)
                elif confirmed:
                    continue  # confirmed -> waive skepticism
                elif (sat_floor is not None and h is not None
                      and not ISO.satellite_observable(el, n, h, sat_floor)):
                    pen += prior  # too dim to have shown the twin -> gate waived
                else:
                    pen += prior + gate
            else:
                pen += prior  # no diagnostic -> plain prior
        return min(pen, 0.50)

    base["penalty"] = base.apply(_evidence_penalty, axis=1)
    # Channel prior: minor background channels (CO3-/O2-/electron attachment)
    # pay a ranking penalty so a near-tie goes to the primary channel. The
    # commit-side corroboration gate lives in commit_winners.
    base["adduct_label"] = base.apply(_mech_to_adduct, axis=1)

    # Calibration-aware off-trend penalty: once the mass calibration is known, a
    # candidate whose ppm sits far from the calibrated center is unlikely to be
    # the true formula even if its raw (OFFSET-BLIND) oracle score is high (the
    # server scores |ppm| vs theoretical, not vs the instrument's real center).
    # Without this, at a large systematic offset a mass-coincidence nearer 0 ppm
    # out-scores the true on-trend formula, WINS arbitration, then is z-rejected
    # at commit -- leaving the peak unexplained instead of taking the on-trend
    # formula (the mass-degenerate high-Si PDMS failure at the uronium -2.45 ppm
    # offset). Pre-calibration (pass 1) cal_mu is None -> no penalty.
    #
    # On a TOF-class run with the batch's error model the penalty is judged at the
    # sample peak's own S/N, the sigma the commit gate below will use -- else the
    # right formula is still penalised here, then accepted at commit, or a closer
    # wrong one wins first. With the ledger that S/N is the gate's own (peak_snr:
    # the 13C-line guard included, so a committed M0's 13C line read as an M0 is
    # penalised at the calibrated sigma and a closer reading of it can still win);
    # without it the scorer's `sample_peak_snr` (io.local_scoring emits it then).
    def _cal_offtrend(ppm, mz=None, snr=None):
        z = z_of(ppm, cfg, mz, snr)
        return 0.0 if z is None else max(0.0, z - cfg.cal_z_accept) * CAL_ARB_WEIGHT

    _mzcol = "sample_peak_mz" if "sample_peak_mz" in base.columns else None
    _snr_of = None
    if tof_error_model(cfg) is not None:
        if ledger is not None:
            _cache: dict = {}

            def _snr_of(r):
                pid = r["sample_peak_id"]
                if pid not in _cache:
                    _cache[pid] = peak_snr(ledger, pid, cfg)
                return _cache[pid]
        elif "sample_peak_snr" in base.columns:
            def _snr_of(r):
                return r["sample_peak_snr"]
    base["cal_penalty"] = (
        base.apply(lambda r: _cal_offtrend(r["ppm_error"], r[_mzcol],
                                           _snr_of(r) if _snr_of else None), axis=1)
        if _mzcol and len(base) else base["ppm_error"].map(_cal_offtrend)
    )
    base["eff_score"] = (
        base["raw_score"]
        - base["penalty"]
        - base["adduct_label"].isin(minor_channels_of(cfg)) * cfg.minor_channel_penalty
        - base["cal_penalty"]
    )
    # reference-list selection prior: a neutral on an active reference peaklist gets
    # a small tie-break bonus so a known literature/contaminant formula wins a
    # near-tie over a mass-coincidence monster (a soft prior, not an override).
    # On a TOF the prior follows the ION (`_ion_keyed_reflist`), so it never
    # separates two same-ion decompositions of one listed compound.
    from peaky.assignment import reflists as _RL
    if cfg.reflist_formulas and cfg.reflist_prior and _RL.list_roles_of(cfg).prior:
        listed = base["compound_formula"].isin(cfg.reflist_formulas)
        if _tof_run(cfg) and listed.any():
            listed = _ion_keyed_reflist(base, listed)
        base["eff_score"] += listed * cfg.reflist_prior

    winners = []
    count_ties = bool(getattr(cfg, "stable_ties", False))     # the switch's record only (reads, never orders)
    for pid, grp in base.groupby("sample_peak_id"):
        grp = grp.sort_values("eff_score", ascending=False, kind=_tie_kind(cfg))
        if count_ties:
            _count_ties("arbitrate", grp["eff_score"])
        c13_note = None
        if c13_alias is not None:
            pen, c13_note = FL.c13_alias_penalties(grp, c13_alias.get(pid), cfg)
            if pen:
                grp = grp.assign(eff_score=grp["eff_score"] - pd.Series(pen).reindex(grp.index).fillna(0.0))
                grp = grp.sort_values("eff_score", ascending=False, kind=_tie_kind(cfg))
                if count_ties:
                    _count_ties("arbitrate_c13_resort", grp["eff_score"])
                if grp.index[0] in pen:
                    c13_note = None            # the term did not decide this peak
        grp, demoted = _nitrate_twin_first(grp, profile, cfg)
        top = grp.iloc[0]
        twin_note = None
        if demoted is not None and not getattr(profile, "nox_skeleton", False):
            # the TOF flip says why, as the commit-time relabel does (the
            # Orbitrap skeleton rule keeps its silent order)
            twin_note = (f" Ion identical to {grp.loc[demoted, 'compound_formula']} [M-H]-; "
                         f"nitrate-cluster reading preferred (same-ion decomposition, "
                         f"the reagent assigned to the cluster).")
        n_iso = int(iso_count.get((top["compound_formula"], top["ion_formula"]), 0))
        # the margin is to the best OTHER reading: a demoted same-ion twin is
        # not a competitor (tiers drops it from the alternatives too)
        rivals = grp.iloc[1:] if demoted is None else grp.iloc[1:].drop(index=demoted)
        runner_eff = float(rivals.iloc[0]["eff_score"]) if len(rivals) else None
        tied = runner_eff is not None and (float(top["eff_score"]) - runner_eff) < 0.05
        # keep up to 6 alternatives: candidate DENSITY is the report's
        # confidence currency (tiers.py), and a 3-deep list saturates too early
        alts = []
        for _, r in grp.iloc[1:7].iterrows():
            alts.append(
                {
                    "formula": r["compound_formula"],
                    "adduct": r["adduct_label"],
                    "ion_score": _f(r["ion_score"]),
                    "raw_score": _f(r["raw_score"]),
                    "eff_score": _f(r["eff_score"]),
                    "ppm": _f(r["ppm_error"]),
                }
            )
        winners.append(
            {
                "peak_id": pid,
                "neutral": top["compound_formula"],
                "ion_formula": top["ion_formula"],
                "adduct": top["adduct_label"],
                "ion_score": _f(top["ion_score"]),
                "ion_score_massfree": _f(top.get("ion_score_massfree")),
                "compound_score": _f(top["compound_score"]),
                "raw_score": _f(top["raw_score"]),
                "eff_score": _f(top["eff_score"]),
                "eff_margin": (
                    None if runner_eff is None else float(top["eff_score"]) - runner_eff
                ),
                "ppm_error": _f(top["ppm_error"]),
                "n_iso": n_iso,
                "tied": bool(tied),
                "alternatives": alts,
            }
        )
        if c13_note:
            winners[-1]["_c13_note"] = c13_note
        if twin_note:
            winners[-1]["_twin_note"] = twin_note
    win_df = pd.DataFrame(winners)

    # iso children attributed to the winning (compound, ion) pairs only
    children = []
    win_keys = {(w["neutral"], w["ion_formula"]): w["peak_id"] for w in winners}
    for _, r in iso.iterrows():
        key = (r["compound_formula"], r["ion_formula"])
        if key in win_keys:
            parent = win_keys[key]
            if r["sample_peak_id"] != parent:
                children.append(
                    {
                        "peak_id": r["sample_peak_id"],
                        "parent_peak_id": parent,
                        "iso_label": r["iso_label"],
                        "iso_score": _f(r["iso_score"]),
                        "parent_ion_formula": key[1],
                    }
                )
    return {"winners": win_df, "iso_children": pd.DataFrame(children)}


def _tie_kind(cfg) -> str:
    """The eff_score sorts' algorithm: 'mergesort' (stable: exact ties keep their input order) with
    PassConfig.stable_ties, else pandas' default 'quicksort'."""
    return "mergesort" if getattr(cfg, "stable_ties", False) else "quicksort"


# ---------------------------------------------------------------- the two switches' per-file counts
#: the counts of the run on THIS thread (one run is one thread's work, as blocked.py's recorder)
_SWITCH_STATE = threading.local()

#: iso_child_owner's per-call and per-file counts: an isotope child of commit_winners' children table
#: that the switch did not attach, under the FIRST reason that applies, checked in this order:
#:   already_taken                the line was attached to a better parent earlier in the same call
#:   parent_not_m0                the parent peak holds no monoisotopic (M0) row at that point
#:   not_own_ion                  the parent peak holds an ion other than the one the line was predicted
#:                                for (or no ion at all)
#:   no_ion_parent_not_committed  no predicted-for ion is known (no parent_ion_formula, no winner ion) and
#:                                the parent was not committed in this call
ISO_CHILD_OWNER_KEYS = ("not_own_ion", "no_ion_parent_not_committed", "already_taken", "parent_not_m0")

#: stable_ties' per-file counts: rows that take part in an exact eff_score tie (another row of the same
#: sorted frame has exactly the same, non-NaN eff_score), per sort that uses `_tie_kind`:
#:   arbitrate             arbitrate's first sort, ties counted WITHIN ONE PEAK (the sort decides per peak)
#:   arbitrate_c13_resort  arbitrate's re-sort after the 13C alias term, within one peak, where it runs
#:   commit_order          commit_winners' commit order, ties counted over the call's whole winners frame
#:   tied_rows             the sum of the three
STABLE_TIES_KEYS = ("tied_rows", "arbitrate", "arbitrate_c13_resort", "commit_order")


def switch_counts_start(cfg) -> dict:
    """A fresh record of the two switches' counts for this run on this thread (replacing any earlier
    one): `iso_child_owner_counts` when PassConfig.iso_child_owner is on, `stable_ties_counts` when
    PassConfig.stable_ties is on; {} (nothing is counted) with both off."""
    rec = {}
    if getattr(cfg, "iso_child_owner", False):
        rec["iso_child_owner_counts"] = dict.fromkeys(ISO_CHILD_OWNER_KEYS, 0)
    if getattr(cfg, "stable_ties", False):
        rec["stable_ties_counts"] = dict.fromkeys(STABLE_TIES_KEYS, 0)
    _SWITCH_STATE.rec = rec
    return rec


def switch_counts_stop() -> dict:
    """The run's record (see switch_counts_start; {} when none was started), and the thread's record
    cleared."""
    rec = getattr(_SWITCH_STATE, "rec", None) or {}
    _SWITCH_STATE.rec = None
    return rec


def _switch_add(key: str, counts: dict) -> None:
    """Add `counts` to the run's record under `key` (a no-op outside a run or with that switch off)."""
    rec = getattr(_SWITCH_STATE, "rec", None)
    if rec and key in rec:
        tot = rec[key]
        for k, n in counts.items():
            tot[k] = tot.get(k, 0) + int(n)


def _n_tied(scores) -> int:
    """Rows of `scores` whose value another row shares exactly (NaN never ties). Reads only."""
    v = pd.to_numeric(pd.Series(scores), errors="coerce")
    return int((v.notna() & v.duplicated(keep=False)).sum())


def _count_ties(where: str, scores) -> None:
    n = _n_tied(scores)
    if n:
        _switch_add("stable_ties_counts", {where: n, "tied_rows": n})


def _same_ion(a, b) -> bool:
    """Two ion strings name one ion: equal element counts (a caret isotope such as '^N' kept as its
    own element, chemistry.parse_formula) and the same charge sign ('C5H8^NO6-' == 'C5H8O6^N-'). Both
    are stripped of surrounding spaces; a string the parser reads no element from is compared as written.
    Limits: the charge SIGN is compared, not its magnitude (the scorer writes one sign for any charge);
    bracket, multiplier or negative-count notation is not read by the parser, and no route writes it today."""
    a = a.strip() if isinstance(a, str) else a
    b = b.strip() if isinstance(b, str) else b
    ca = {el: n for el, n in C.parse_formula(a).items() if n}
    cb = {el: n for el, n in C.parse_formula(b).items() if n}
    if not ca or not cb:
        return a == b
    sa, sb = str(a).rstrip(".")[-1:], str(b).rstrip(".")[-1:]
    return ca == cb and (sa if sa in ("+", "-") else "") == (sb if sb in ("+", "-") else "")


def _f(v):
    return None if v is None or pd.isna(v) else float(v)


#: positive-mode channels where the ion is the neutral minus a RADICAL, so the
#: ion is mass- and envelope-identical to the protonated form of a lighter
#: neutral (see io_mascope.LOCAL_ONLY_ADDUCT_MECH). They are MINOR channels by
#: default (PassConfig.minor_channels) because that alias is EXACT: measured on
#: the 2026-09-22 certified mixture, C5H8 [M-H]+ and C5H6 [M+H]+ score 0.900 vs
#: 0.902 on the same peak, so an unweighted arbitration is a coin flip.
ABSTRACTION_ADDUCTS = ("[M-H]+", "[M-CH3]+")


class UnknownAdductError(ValueError):
    """An (ion, compound) pair whose element difference is no registered adduct."""


#: ``_mech_to_adduct``'s lookup tables as (labels they were built from, folded,
#: labelled), built from ``chemistry.ADDUCT_SHIFTS`` (see ``_adduct_diff_tables``)
#: and rebuilt whenever a label is registered. One tuple, swapped whole, so a
#: thread never reads one table of a build with the labels of another.
_DIFF_TABLES: tuple = (None, {}, {})


def _diff_key(delta: dict) -> tuple:
    """A composition delta as a hashable key: (element, count) pairs, sorted by
    element, zero counts dropped."""
    return tuple(sorted((el, n) for el, n in delta.items() if n))


def _label_polarity(label: str) -> str:
    return "+" if label.rstrip(".").endswith("+") else "-"


def _adduct_diff_tables() -> tuple[dict, dict]:
    """``(folded, labelled)``: ion-minus-neutral element diff -> {polarity:
    label}, over EVERY adduct registered in ``chemistry.ADDUCT_SHIFTS`` (read
    with the label grammar of ``chemistry.adduct_delta``, the one
    ``tiers._ion_counts`` uses).

    This used to be a hand-written dict with a ``.get(diff, "[M-H]-")`` default,
    so a channel registered in a profile but missing from the dict did not
    error: it was written to the ledger as a DEPROTONATION. The urea cluster,
    [M+I2]-, the Br cluster channels and [M-CH3]+ each hit that trap in turn,
    and [M+C3H7NH3]+ committed 209 of 291 pass-1 rows of its first file as
    [M-H]- with the right ion formula. Building the table from the registry
    keys every channel the moment it is registered -- the run-time solvent
    clusters (``chemistry.register_adduct``) included.

    The keys are what the element diff can and cannot see:

    * POLARITY is not in the diff. [M-H]- and [M-H]+ (hydride abstraction)
      share (H-1), [M]-. and [M]+. share (), so each diff maps per charge sign
      and ``_mech_to_adduct`` picks by the row's sign.
    * ISOTOPIC LABELLING is folded away. A labelled channel is keyed in
      ``labelled`` on its unfolded diff ([M+^NO3]- = (^N+1, O+3)) for a row whose
      ion string carries the '^' marker. In ``folded`` it is keyed only where no
      unlabelled channel claims the same diff and sign: [M+^NO3]- and
      [M+^NH4]+ defer to [M+NO3]- / [M+NH4]+ (a ¹⁴N ion must never read ¹⁵N, 1 Da
      off), while [M+^NH4-H2O]+, which has no ¹⁴N counterpart, is reached either
      way.
    * Two channels with one composition and sign cannot be told apart by the
      diff at all; the FIRST registered keeps the key (the built-ins are
      registered before any run-time label, and test_adduct_label pins that no
      two built-ins collide)."""
    global _DIFF_TABLES
    labels = tuple(C.ADDUCT_SHIFTS)
    built, folded, labelled = _DIFF_TABLES
    if built == labels:
        return folded, labelled
    folded: dict = {}
    labelled: dict = {}
    heavy = []
    for lab in labels:
        group = C.ADDUCT_GROUPS.get(lab)
        if group is not None:
            # a built-in form's group formula is authoritative: the label grammar
            # cannot read a labelled atom inside a token ('[M+H^NO3+^NO3]-')
            unfolded = dict(group)
            delta = C.fold_isotopes(unfolded)
        else:
            delta = C.adduct_delta(lab)
            if delta is None:
                continue
            unfolded = C.adduct_delta(lab, labelled=True) if "^" in lab else delta
        pol = _label_polarity(lab)
        if "^" in lab:
            heavy.append((lab, pol, _diff_key(delta)))
            labelled.setdefault(_diff_key(unfolded), {}).setdefault(pol, lab)
            continue
        folded.setdefault(_diff_key(delta), {}).setdefault(pol, lab)
    for lab, pol, key in heavy:
        folded.setdefault(key, {}).setdefault(pol, lab)
    _DIFF_TABLES = (labels, folded, labelled)
    return folded, labelled


def _pick_polarity(by_pol: dict, pol: str | None) -> str | None:
    """The label of ``by_pol`` for a row of charge sign ``pol``. A row that
    carries no sign takes the negative reading where both exist (the
    pipeline's historical default) and the only reading where one does."""
    if pol is not None:
        return by_pol.get(pol)
    if "-" in by_pol:
        return by_pol["-"]
    return next(iter(by_pol.values())) if len(by_pol) == 1 else None


def _element_diff(ion: dict, comp: dict) -> tuple:
    return _diff_key({el: ion.get(el, 0) - comp.get(el, 0) for el in set(ion) | set(comp)})


def _mech_to_adduct(row) -> str:
    """Adduct label from the exact ion-vs-compound element difference.

    Raises ``UnknownAdductError`` when the difference is no registered adduct of
    the row's polarity: a guessed label puts ion_mz, the channel census and
    every per-adduct gate on the wrong channel (see ``_adduct_diff_tables``)."""
    ion = str(row.get("ion_formula") or "")
    comp = str(row.get("compound_formula") or "")
    # The diff cannot see polarity: the charge sign comes off the ion formula
    # itself ('C16H10+', 'C5H7O2-', the radical '.' stripped), falling back to
    # the server's bare '+' mechanism stamp for an unsigned ion. An EMPTY diff
    # on a cation is charge transfer [M]+. (not electron attachment [M]-., a
    # -0.0011 two-electron mass error on every anchor), an H-1 diff is HYDRIDE
    # abstraction [M-H]+ (not deprotonation).
    sign = ion.rstrip(".")[-1:]
    pol = sign if sign in ("+", "-") else (
        "+" if str(row.get("ionization_mechanism") or "") == "+" else None)
    folded, labelled = _adduct_diff_tables()
    # The folded diff cannot see isotopic labelling either: a ¹⁵N-nitrate cluster
    # has the SAME (N+1, O+3) diff as a ¹⁴N one, and labelling it [M+NO3]- puts
    # ion_mz / jitter ~1 Da off. The server writes the heavy N as '^N' in the ion
    # formula, so a marked ion is read on its unfolded diff first.
    if "^" in ion:
        add = _pick_polarity(labelled.get(_element_diff(
            C.parse_formula(ion), C.parse_formula(comp)), {}), pol)
        if add is not None:
            return add
    diff = _element_diff(C.fold_isotopes(C.parse_formula(ion)),
                         C.fold_isotopes(C.parse_formula(comp)))
    add = _pick_polarity(folded.get(diff, {}), pol)
    if add is None:
        kind = {"+": "cation ", "-": "anion "}.get(pol, "")
        shown = " ".join(f"{el}{n:+d}" for el, n in diff) or "(no change)"
        raise UnknownAdductError(
            f"ion {ion!r} minus compound {comp!r} = {shown} is no registered "
            f"{kind}adduct (chemistry.ADDUCT_SHIFTS): register the channel "
            "(chemistry.register_adduct / a built-in profile) rather than let the "
            "row be labelled by guess")
    return add


def commit_winners(
    ledger: pd.DataFrame,
    arb: dict,
    *,
    pass_no: int,
    method: str,
    context: str,
    cfg: PassConfig,
    lock: bool,
    min_raw_score: float,
    confidence_suffix: str = "",
    claim_unexplained_only: bool = False,
    only_peaks: set | None = None,
    line_gate: str | None = "refuse",
    profile=None,
) -> dict:
    """Commit arbitration winners + their isotope children into the ledger.
    Skips peaks that are locked or already own a better assignment. Returns a
    summary dict. A winner a gate refuses (the score floor, the calibrated mass
    gate, the minor-channel corroboration, a Reject confidence) is noted as the
    peak's blocked reading (blocked.note_winner; a no-op outside a run).

    `line_gate` applies the commit contract (satellites.own_line_verdict) to a
    winner whose neutral carries S / Cl / Br / Si: 'refuse' (the default) does
    not commit one whose own line, predicted at >= COMMIT_LINE_X_FLOOR x the
    resolved height gate, is absent -- the reason goes on the peak's row
    (satellites.record_refusal) and into rejected['own_line'] -- and keeps
    today's outcome where the line is untestable; 'strict' also commits an
    untestable one at Low confidence at most (Candidate); None skips the
    contract. Inert off an Orbitrap-class run (satellites.LineGate).

    `profile` (the run's ContextProfile) lets a TOF nitrate run read a winner's
    same-ion cluster decomposition (`_prefer_adduct_reading`); None keeps every
    winner's label as arbitrated."""
    win = arb.get("winners", pd.DataFrame())
    kids = arb.get("iso_children", pd.DataFrame())
    if len(win):
        # stronger claims commit first, so within-pass conflicts (two winners
        # wanting the same isotope child) resolve toward the better evidence
        win = win.sort_values("eff_score", ascending=False, kind=_tie_kind(cfg), na_position="last")
        if getattr(cfg, "stable_ties", False):
            _count_ties("commit_order", win["eff_score"])
    committed, locked_ids = [], []
    rejected = {"nan_ppm": 0, "mass_gate": 0, "minor_channel": 0}
    minor = minor_channels_of(cfg)          # less [M]-. on the negative fluoranthene source
    gate = None            # the file's commit contract, built on the first heteroatom winner
    n_own_line = n_line_capped = 0
    # the scorer's heteroatom lines are the parent's own only by the envelope
    # sweep's test (postprocess.scored_line_is_own: a calibrated Orbitrap-class
    # run; passes 0 and 1 run uncalibrated and keep the scorer's reading): a
    # line that fails it is neither recorded on the parent nor attached to it
    n_not_own = 0
    if len(kids) and len(win) and SAT.orbitrap_class(cfg) and SAT.calibrated_sigma(cfg) is not None:
        from .postprocess import scored_line_is_own
        ion_of = dict(zip(win["peak_id"], win["ion_formula"]))
        cache: dict = {}
        keep = [scored_line_is_own(ledger, k["parent_peak_id"], k["peak_id"], ion_of.get(k["parent_peak_id"]),
                                   k["iso_label"], cfg, cache=cache) for _, k in kids.iterrows()]
        n_not_own = len(keep) - sum(keep)
        if n_not_own:
            kids = kids[pd.Series(keep, index=kids.index)]
    # series/GKA proposals and known-neutral completions carry structural
    # evidence by construction (chain membership / an already-assigned neutral)
    series_like = ("series" in method) or ("gka" in method) or ("completion" in method)
    # ... which buys the 2..4-sigma band here, except on a TOF-class run judged by the batch's
    # error model: there the end audit (postprocess.audit_mass_gate) clears a weak (not High /
    # Good) series commit beyond 2 sigma, and an in-pass commit it will clear must not anchor
    # a cascade first -- so only a High / Good reading or an observed isotope line buys the band
    # there (chain_buys_band)
    for _, w in win.iterrows():
        pid = w["peak_id"]
        if only_peaks is not None and pid not in only_peaks:
            continue  # evidence-scoped pass: only its own member peaks
        if w["raw_score"] is None or w["raw_score"] < min_raw_score:
            if w["raw_score"] is not None and BL.active():
                BL.note_winner(w, f"score<min_raw {w['raw_score']:.2f}<{min_raw_score:.2f} (pass {pass_no})")
            continue
        # A match with no mass error at all carries no mass evidence -- the 9
        # score-only bromides of v13 came through here. Never commit.
        if w["ppm_error"] is None or pd.isna(w["ppm_error"]):
            rejected["nan_ppm"] += 1
            BL.note_winner(w, f"no ppm (pass {pass_no})")
            continue
        # Calibrated mass gate: judge the ppm error against the instrument's
        # real accuracy, not a fixed window. Pattern evidence (a Mascope-
        # confirmed isotopologue or a series-derived proposal) buys the
        # 2..4 sigma band; nothing buys more.
        z = z_of(w["ppm_error"], cfg, w.get("sample_peak_mz"), peak_snr(ledger, pid, cfg))
        if z is not None:
            pattern = (w["n_iso"] or 0) >= 1 or (
                series_like and chain_buys_band(cfg, w["raw_score"], w["ppm_error"], w["n_iso"], w["tied"],
                                                w.get("sample_peak_mz")))
            if z > cfg.cal_z_pattern or (z > cfg.cal_z_accept and not pattern):
                rejected["mass_gate"] += 1
                BL.note_winner(w, f"mass-gate z={z:.1f}>{cfg.cal_z_pattern if pattern else cfg.cal_z_accept:.1f}"
                                  + ("" if pattern else " without pattern") + f" (pass {pass_no})")
                continue
        # Minor-channel corroboration gate: a CO3-/O2-/M-. winner must be Good+
        # on raw score, or come from series evidence, or have its neutral
        # independently assigned via a primary channel elsewhere in the ledger.
        #
        # For the ABSTRACTION channels the score and series exemptions do NOT
        # apply, so corroboration is the only way in. A high score is no evidence
        # here: the ion is EXACTLY the protonated form of a lighter neutral, so
        # both readings score the same, and a good score says the ion composition
        # is right -- not which molecule shed which radical. Cross-channel
        # standing is the one thing that does speak to the molecule. Measured on
        # the 2026-09-22 certified mixture: without this, the two channels turned
        # 19 unexplained peaks into nitrogen-bearing commits in a nitrogen-free
        # cylinder, each on a score alone. Pass 0 is unaffected -- it commits
        # known species directly, which is how the methylsiloxanes keep
        # [M-CH3]+ on their own ²⁹Si/³⁰Si evidence.
        if w["adduct"] in minor and (
            w["adduct"] in ABSTRACTION_ADDUCTS
            or (w["raw_score"] < cfg.tau_good and not series_like)
        ):
            others = ledger[
                (ledger["role"] == L.ROLE_M0)
                & (ledger["neutral_formula"] == w["neutral"])
                & ~ledger["adduct"].isin(minor)
            ]
            if len(others) == 0:
                rejected["minor_channel"] += 1
                BL.note_winner(w, f"minor channel uncorroborated (pass {pass_no})")
                continue
        # Reagent-halogen decomposition policy: covalent X(Br)[M-H]- and
        # Y.Br- / Y.HBr.Br- produce the IDENTICAL ion, so no spectral evidence
        # can distinguish them. The reagent halogen is read as part of the
        # adduct/cluster whenever the decomposition Y = X - HX is structurally
        # valid (by policy). On a TOF nitrate run the same policy
        # reads an organonitrate [M-H]- as its nitrate cluster.
        w = _prefer_adduct_reading(w, cfg, profile)
        try:
            if L.is_locked(ledger, pid):
                continue
            cur_role = L.role_of(ledger, pid)
        except L.LedgerError:
            continue  # peak not in ledger (sub-threshold) -> skip
        # later passes claim free peaks only -- a contaminant family must not
        # displace an earlier pass's isotope-confirmed assignment
        if claim_unexplained_only and cur_role != L.ROLE_UNEXPLAINED:
            continue
        # don't overwrite an existing higher-or-equal raw score
        if cur_role == L.ROLE_M0:
            existing = ledger.loc[ledger.peak_id == pid, "ion_score"].iloc[0]
            if pd.notna(existing) and existing >= w["raw_score"]:
                continue
        conf = confidence_label(
            w["raw_score"],
            w["ppm_error"],
            w["n_iso"],
            w["tied"],
            cfg,
            suffix=confidence_suffix,
            mz=w.get("sample_peak_mz"),
        )
        if conf == "Reject":
            BL.note_winner(w, f"confidence Reject {w['raw_score']:.2f}<{cfg.tau_suspect:.2f} (pass {pass_no})")
            continue
        if line_gate and any(C.parse_formula(str(w["neutral"])).get(el, 0)
                             for el in SAT.COMMIT_LINE_ELEMENTS):
            gate = gate or SAT.LineGate(ledger, cfg)
            lv = gate.row_verdict(ledger, pid, str(w["neutral"]), w.get("ion_formula"))
            if lv["verdict"] == SAT.LG_REFUSED:
                n_own_line += 1
                SAT.record_refusal(ledger, pid, reading=f"{w['neutral']} {w['adduct']}",
                                   route=f"pass {pass_no} {method}", why=lv["why"],
                                   ion=w.get("ion_formula"), score=w.get("raw_score"),
                                   ppm=w.get("ppm_error"))
                continue
            if lv["verdict"] == SAT.LG_UNTESTABLE and line_gate == "strict" \
                    and not conf.startswith(("Low", "Suspect")):
                conf = "Low" + conf[len(conf.split(" ")[0]):]
                n_line_capped += 1
        commentary = _commentary(w, pass_no, method)
        try:
            L.commit_assignment(
                ledger,
                pid,
                neutral_formula=w["neutral"],
                adduct=w["adduct"],
                ion_formula=w["ion_formula"],
                ion_score=w["ion_score"],
                compound_score=w["compound_score"],
                ion_score_massfree=w.get("ion_score_massfree"),
                ppm_error=w["ppm_error"],
                eff_score=w.get("eff_score"),
                eff_margin=w.get("eff_margin"),
                tied=w.get("tied"),
                pass_no=pass_no,
                method=method,
                confidence=conf,
                commentary=commentary,
                alternatives=w["alternatives"],
                isotopologues=_iso_list(kids, pid),
                overwrite=(cur_role == L.ROLE_M0),
            )
            committed.append(pid)
            if lock and conf == "High":
                locked_ids.append(pid)
        except L.LedgerError:
            continue
    # attach isotope children (parents must now own M0)
    n_iso_attached = 0
    n_displaced = 0
    own = bool(getattr(cfg, "iso_child_owner", False))
    # children attached in THIS call (iso_child_owner); a later call (the next pass-3 family or halogen set,
    # a later pass) starts empty, and the ledger lets it move an attached line to a new parent
    taken = set()
    # the children the switch did not attach, by reason (ISO_CHILD_OWNER_KEYS; recorded only when on)
    own_skip = dict.fromkeys(ISO_CHILD_OWNER_KEYS, 0)
    if len(kids) and own:
        par_eff = dict(zip(win["peak_id"], pd.to_numeric(win["eff_score"]))) if len(win) else {}
        kids = kids.assign(_par_eff=kids["parent_peak_id"].map(par_eff)).sort_values(
            ["_par_eff", "parent_peak_id", "peak_id"], ascending=[False, True, True],
            kind="mergesort", na_position="last")
        # the ion a child was predicted for: its own column, else its parent peak's winner (one per call)
        win_ion = dict(zip(win["peak_id"], win["ion_formula"])) if "ion_formula" in win.columns else {}
    if len(kids):
        for _, k in kids.iterrows():
            try:
                if own:
                    if k["peak_id"] in taken:
                        own_skip["already_taken"] += 1
                        continue
                    if L.role_of(ledger, k["parent_peak_id"]) != L.ROLE_M0:
                        own_skip["parent_not_m0"] += 1
                        continue
                    want = k.get("parent_ion_formula")
                    if want is None or pd.isna(want):
                        want = win_ion.get(k["parent_peak_id"])
                    held = ledger.loc[ledger.peak_id == k["parent_peak_id"], "ion_formula"].iloc[0]
                    if want is None or pd.isna(want):
                        if k["parent_peak_id"] not in set(committed):    # no predicted-for ion known
                            own_skip["no_ion_parent_not_committed"] += 1
                            continue
                    elif pd.isna(held) or not _same_ion(held, want):
                        own_skip["not_own_ion"] += 1
                        continue
                elif not (
                    k["parent_peak_id"] in set(committed)
                    or L.role_of(ledger, k["parent_peak_id"]) == L.ROLE_M0
                ):
                    continue
                # M0-vs-iso-child arbitration: when the predicted child peak
                # already owns its own M0, a Mascope-confirmed two-peak
                # explanation (parent + correct-ratio satellite) beats a
                # weaker independent formula on the child -- displace it.
                # (Cases: 428.99 'Br2 amine' was the 81Br twin of 426.99;
                # 297.02 'organosilicon CO3' was the 81Br twin of 295.02.)
                if L.role_of(ledger, k["peak_id"]) == L.ROLE_M0 and not L.is_locked(
                    ledger, k["peak_id"]
                ):
                    crow = ledger.loc[ledger.peak_id == k["peak_id"]].iloc[0]
                    prow = ledger.loc[ledger.peak_id == k["parent_peak_id"]].iloc[0]
                    child_conf = str(crow["confidence"])
                    # only High children are immune: a Mascope-confirmed
                    # two-peak explanation (parent + correct-ratio satellite)
                    # beats an equal-or-weaker single-peak formula (v16 audit:
                    # the 462.99/464.99 'Good vs Good' doublet never displaced)
                    child_immune = child_conf.startswith("High")
                    parent_stronger = pd.isna(crow["ion_score"]) or (
                        pd.notna(prow["ion_score"])
                        and prow["ion_score"] >= crow["ion_score"]
                    )
                    # A child that keeps its own M0 here (High, or a parent with the lower ion_score) is NOT
                    # added to `taken`: a later row's parent with a lower eff_score but a higher ion_score can
                    # still displace it in the same call. The code before iso_child_owner did the same.
                    if not child_immune and parent_stronger:
                        L.displace_to_isotopologue(
                            ledger,
                            k["peak_id"],
                            k["parent_peak_id"],
                            iso_label=k["iso_label"],
                            iso_match_score=k["iso_score"],
                        )
                        n_displaced += 1
                        n_iso_attached += 1
                        taken.add(k["peak_id"])
                    continue
                L.attach_isotopologue(
                    ledger,
                    k["peak_id"],
                    k["parent_peak_id"],
                    iso_label=k["iso_label"],
                    iso_match_score=k["iso_score"],
                )
                n_iso_attached += 1
                taken.add(k["peak_id"])
            except L.LedgerError:
                continue
    if locked_ids:
        L.lock_peaks(ledger, locked_ids)
    # the contract's counts, only where it acted (a summary it never touched reads as before)
    if n_own_line:
        rejected["own_line"] = n_own_line
    if n_line_capped:
        rejected["own_line_untestable_low"] = n_line_capped
    out = {
        "committed": len(committed),
        "locked": len(locked_ids),
        "iso_attached": n_iso_attached,
        "iso_displaced": n_displaced,
        "rejected": rejected,
    }
    if n_not_own:
        out["iso_not_own"] = n_not_own
    if own:
        # this call's counts (ISO_CHILD_OWNER_KEYS), and the same added to the file's record
        out["iso_child_owner_counts"] = dict(own_skip)
        _switch_add("iso_child_owner_counts", own_skip)
    return out


_RI_CACHE: set | None = None


def _reactive_iodine_formulas() -> set:
    """Formulas the pass-0 registry declares REAL covalent-iodine species
    (HOI, INO2, INO3, ICl, CINO, ...). Their I2X- lines were ruled ambient
    analytes on TIME behaviour (the HOI2-/I2NO2- ruling, docs/REAGENTS.md), so
    the acid-cluster relabel must never re-read them -- an O-bearing subset
    (INO2 -> "HNO2", CINO -> "CHNO") would otherwise slip through the generic
    oxy-acid guard. The registry, not a hand copy, is the authority."""
    global _RI_CACHE
    if _RI_CACHE is None:
        from .directors import _known_species  # lazy: core loads before directors
        _RI_CACHE = set(_known_species("negative").get("reactive_iodine", {}))
    return _RI_CACHE


def _nitrate_cluster_reading(w, cfg: PassConfig, profile):
    """The nitrate-cluster decomposition of a TOF [M-H]- winner, or None.
    (X + HNO3) [M-H]- and X [M+NO3]- are the same ion (X + H^NO3 and
    [M+^NO3]- on a labelled-nitrate run); the reagent-cluster reading is the
    preferred decomposition, as for the halide reagent below and in arbitration
    (`_nitrate_twin_first`), which settles it only where the twin was scored on
    the same peak -- a series / completion / residual pass proposes the [M-H]-
    reading alone. Fires when: the run is TOF-class (`_tof_run`; an Orbitrap
    nitrate run keeps its NOx-skeleton rule, an unknown class today's labels);
    the cluster channel is one of the run's own analyte channels
    (`cfg.run_adducts`; a carried-over channel is pass 0's only) and registered;
    X is a structurally valid neutral (C >= 1, DBE, oxygen) that is a plausible
    anion neutral (`_plausible_cluster_neutral`: the run's filter admits it, and
    it is no hydrocarbon or N-only formula) -- the acid exception: where X fails
    it, the [M-H]- reading stays (a nitroaromatic acid; C14H15NO3, not C14H14). The ion, score
    and ppm are unchanged; only the decomposition is."""
    if profile is None or not _tof_run(cfg) or w.get("adduct") != "[M-H]-":
        return None
    run = _run_channels(cfg)
    y = str(w["neutral"])
    cy = C.parse_formula(y)
    for adduct, atom in _NITRATE_CLUSTER.items():
        if adduct not in run or adduct not in C.ADDUCT_SHIFTS:
            continue
        x = dict(cy)
        for el, n in (("H", 1), (atom, 1), ("O", 3)):
            x[el] = x.get(el, 0) - n
        if any(v < 0 for v in x.values()):
            continue
        x = {k: v for k, v in x.items() if v}
        if x.get("C", 0) < 1 or not C.dbe_ok(x)[0] or not C.oxygen_ok(x)[0]:
            continue
        xf = C.format_formula(x)
        if not _plausible_cluster_neutral(xf, profile):
            continue
        w = w.copy()
        w["adduct"] = adduct
        w["neutral"] = xf
        w["_relabel_note"] = (
            f" Ion identical to {y} [M-H]-; nitrate-cluster reading preferred "
            f"(same-ion decomposition, the reagent assigned to the cluster)."
        )
        return w
    return None


def _prefer_adduct_reading(w, cfg: PassConfig, profile=None):
    """Relabel a winner whose NEUTRAL carries the reagent halogen so the Br
    sits in the adduct/cluster, not the neutral (user reagent rule). With
    Y = X - HBr (structurally valid):
      X(Br) [M-H]-       -> Y [M+Br]-          (deprotonation == Br adduct)
      X(Br) [M+Br]-      -> Y [M+HBr+Br]-       (covalent == HBr cluster)
      X(Br) [M+<chan>]-  -> Y [M+HBr+<chan>]-   (covalent+air-ion == HBr cluster
                                                 on the same background channel,
                                                 e.g. the 426.976 CO3 case)
    Iodide-specific (acids only; see the inline guard):
      X(I)  [M+I]-       -> M [M-H+I2]-         (M = X with I->H; covalent ==
                                                 conjugate-base . I2 cluster)
    Nitrate, TOF-class runs only (`_nitrate_cluster_reading`, needs `profile`):
      (X+HNO3) [M-H]-    -> X [M+NO3]-          (deprotonation == NO3 cluster)
    The ion formula, score and ppm are unchanged -- only the decomposition is.
    A relabel onto a cluster adduct only fires when that adduct's exact mass is
    registered, so we never invent an unmodelled channel."""
    nit = _nitrate_cluster_reading(w, cfg, profile)
    if nit is not None:
        return nit
    el = cfg.reagent_element
    if not el:
        return w
    x = w["neutral"]
    cx = C.parse_formula(x)
    if cx.get(el, 0) < 1:
        return w
    # Iodide: the preferred decomposition of a covalent MONO-iodine winner on
    # [M+I]- is the deprotonated-acid + I2 cluster, NOT the Br-style intact-
    # molecule HX cluster (which would report M-HI, e.g. formic -> "CO2").
    # With M = X with its I swapped for H (same DBE), the ion is identical:
    #   X(I) [M+I]-  ->  M [M-H+I2]-      (covalent == conjugate-base . I2)
    # and M is the acid the run already believes on [M+I]-/[M-H]-. Guards: a
    # real oxy-acid only -- O>=1 AND a C/N/S skeleton atom -- so HOI (-> "H2O"),
    # HIO3 (-> "H2O3") and ICl/IBr/ICN stay covalent: the pass-0 reactive-
    # iodine species must never be re-read (their I2X- lines were ruled ambient
    # analytes on time behaviour, docs/REAGENTS.md).
    if el == "I" and w["adduct"] == "[M+I]-" and cx.get("I", 0) == 1:
        m = dict(cx)
        m["I"] -= 1
        m["H"] = m.get("H", 0) + 1
        m = {k: v for k, v in m.items() if v > 0}
        if (
            m.get("O", 0) >= 1
            and any(m.get(e, 0) for e in ("C", "N", "S"))
            and C.dbe_ok(m)[0]
            and C.oxygen_ok(m)[0]
            and "[M-H+I2]-" in C.ADDUCT_SHIFTS
            and x not in _reactive_iodine_formulas()
        ):
            w = w.copy()
            w["adduct"] = "[M-H+I2]-"
            w["neutral"] = C.format_formula(m)
            w["_relabel_note"] = (
                f" Ion identical to covalent {x} [M+I]-; deprotonated-acid + I2 "
                f"cluster reading preferred (I assigned to the cluster, not the "
                f"neutral)."
            )
            return w
        # not an acid -> fall through to the generic HX-subtraction rules
    hx = "H" + el
    if hx not in G.REPEAT_UNITS:
        return w
    y = G.formula_add(x, hx, -1)
    if (
        not y
        or not C.dbe_ok(y)[0]
        or not C.oxygen_ok(y)[0]
        or C.parse_formula(y).get("C", 0) < 1
    ):
        return w
    adduct = w["adduct"]
    if adduct == "[M-H]-":
        new_adduct = f"[M+{el}]-"
    elif adduct == f"[M+{el}]-":
        new_adduct = f"[M+{hx}+{el}]-"
    elif adduct.startswith("[M+") and adduct.endswith("]-") and hx not in adduct:
        # background channel (CO3/O2/...): insert the HBr cluster unit
        new_adduct = f"[M+{hx}+{adduct[3:-2]}]-"
    else:
        return w
    if new_adduct not in C.ADDUCT_SHIFTS:
        return w  # unmodelled cluster channel -> keep the covalent reading
    w = w.copy()
    w["adduct"] = new_adduct
    w["neutral"] = y
    w["_relabel_note"] = (
        f" Ion identical to covalent {x} {adduct}; reagent-adduct reading "
        f"preferred ({el} assigned to the adduct/cluster, not the neutral)."
    )
    return w


def _iso_list(kids: pd.DataFrame, parent_pid) -> list[dict]:
    if kids is None or len(kids) == 0:
        return []
    sub = kids[kids["parent_peak_id"] == parent_pid]
    return [
        {"label": r["iso_label"], "score": r["iso_score"], "peak_id": r["peak_id"]}
        for _, r in sub.iterrows()
    ]


def _commentary(w, pass_no, method) -> str:
    base = (
        f"Pass {pass_no} ({method}): {w['neutral']} {w['adduct']}, "
        f"ion score {w['ion_score']:.2f}, ppm "
        f"{w['ppm_error']:.2f}"
        if w["ppm_error"] is not None
        else f"Pass {pass_no} ({method}): {w['neutral']} {w['adduct']}, "
        f"ion score {w['ion_score']:.2f}"
    )
    if w["n_iso"]:
        base += f"; {w['n_iso']} isotopologue(s) confirmed by Mascope"
    if w["alternatives"]:
        a = w["alternatives"][0]
        margin = (
            (w["eff_score"] - a["eff_score"])
            if (w["eff_score"] is not None and a.get("eff_score") is not None)
            else None
        )
        if margin is not None:
            base += f". Nearest competitor {a['formula']} trails by {margin:.2f}" + (
                " (TIE)" if w["tied"] else ""
            )
    note = w.get("_relabel_note") if hasattr(w, "get") else None
    if note:
        base += note
    for key in ("_twin_note", "_c13_note"):
        note = w.get(key) if hasattr(w, "get") else None
        if isinstance(note, str) and note:
            base += note
    return base
