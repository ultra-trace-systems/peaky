"""Local, in-process scoring backend — a drop-in for the network `match_compounds`.

peaky's hot loop enumerates candidate neutral formulas and asks Mascope to score
them. The backend `match_compounds` endpoint is a *deep-annotation* primitive: per
(formula x adduct) it computes the full theoretical isotope envelope and returns
the whole compound->ion->isotopologue tree (matched AND unmatched), which is
`O(candidates x adducts x envelope)` work + payload (tens of thousands of rows per
call) for an `O(matches)` signal. That drove the timeouts and the OOM.

`mascope_tools.composition` (public PyPI, same authors) provides the SAME scoring
maths locally and vectorised: `predict_isotopes` (IsoSpec) for the envelope and
`score_pattern_v2` for the per-ion score. So we run the screening in-process: no
network, no 30k-row trees, only matched isotopologues emitted.

What a candidate is judged at is the sample's own measurement, carried in a
`PatternScoring`: the fitted width and offset of its mass errors, the window a
predicted line may be matched in, the depth its envelope is predicted to. Its
predecessor `score_pattern` averaged a mass and an intensity term over the lines
a candidate MATCHED and scaled the mass by a fixed 5 ppm - an Orbitrap's number,
which on a TOF at 5-15 ppm is a candidate's whole mass error, so every candidate
scored near zero and a TOF reference run committed almost nothing. v2 is a
Gaussian mass likelihood at the sample's own width times an intensity likelihood
at the peak's own signal-to-noise, and it charges a predicted line that is absent
where the noise says it should have been visible.

`score_candidates_local` returns the SAME columns as `io_mascope.flatten_match_tree`
so peaky's passes/arbitration are unchanged — only the *source* of the scores moves
from the server to the local library. Mascope is still the scorer (its authored,
released code), just executed locally and pinned to a library version - and since
that library holds the fit and the class widths as well as the score, the two
engines judge a mass error at one width rather than at two.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Category thresholds on the v2 fit's scale. v1 put a correct assignment near
# 0.95 whatever its envelope did, so 0.8/0.4 were bands on a number that barely
# moved; the fit charges a missing line and a mass off the sample's own width,
# and a correct ion with a lone unremarkable peak lands in the 0.5-0.8 range
# these bands now split. Mascope's own targeted matcher re-read the same bands
# for v2 as 0.8/0.5 (DEFAULT_*_MATCH_THRESHOLD_V2); `possible` sits lower here
# because peaky arbitrates between candidates afterwards and a band is a
# shortlist, not a verdict.
PROBABLE_THRESHOLD = 0.8
POSSIBLE_THRESHOLD = 0.4
INTENSITY_TOLERANCE = 0.4  # mascope_tools ISOTOPE_MATCHING_INTENSITY_TOLERANCE

# ---------------------------------------------------------------------------
# The signal-to-noise the score reads
# ---------------------------------------------------------------------------
# Three terms of the v2 fit are set by a peak's signal-to-noise: whether an
# ABSENT predicted line is charged (it is, where rel * SNR_base >= k_detect),
# the intensity tolerance of a matched line (its Poisson-like 1/SNR), and the
# centroiding term of its mass width. The column the server sends is taken at
# its word -- and on one TOF it is not a signal-to-noise at all: over a file's
# ~1500-2600 picked peaks it does not track height (Spearman -0.07..0.17; a
# 478-count peak carries 1.1, a 2-count peak 12), where every Orbitrap file
# gives 0.999 with a flat ~19 cps implied noise. Read as an SNR, that column
# excuses every missing line of a bright ion (no 81Br line of a bromide cluster
# is ever charged) and charges dim ions for lines they could never show.
# A file whose column fails the test is scored at the counting-statistics SNR
# of an ion-counting detector instead: h / sqrt(h + edge^2), the Poisson noise
# of the peak's own counts in quadrature with the picker's detection edge (the
# 1st percentile of the file's picked heights, passes.config.noise_edge). The
# ratio tolerance that gives a matched line is then its real Poisson scatter,
# an absent line is charged where the counts say it was within reach, and a
# handful-of-ions centroid is judged at the width such a centroid has.
#
# THE TEST IS READ WITHIN m/z BANDS (2026-11-14). A
# signal-to-noise is height over the LOCAL noise, and on a TOF that noise is not
# flat: on a 1,611-spectrum NO3 campaign the implied noise (height / S/N) falls
# ~55x from m/z < 300 to m/z > 600 (124 files: 22-100x). Over a whole file the
# rank of S/N against height is then confounded by m/z -- Spearman 0.40-0.53
# (q10-q90), so the file-wide test refused the column in 1,360 of 1,611 files --
# while inside 25 Th bands the same column tracks height at a per-file median
# of 0.72-0.78 (1st-50th percentile over 162 files). The fallback it fell to
# is no S/N there: on heights that are not counts (median 0.015)
# h / sqrt(h + edge^2) reads the median picked peak at S/N 0.12. So the column
# is judged by the MEDIAN, over m/z bands of `SNR_BAND_TH` (25 Th), of its
# within-band Spearman against height; a band enters when it holds >=
# `SNR_BAND_MIN_PEAKS` (20) peaks AND its heights spread >=
# `SNR_BAND_MIN_DECADES` (0.5) decades between their 10th and 90th percentiles;
# >= `SNR_MIN_BANDS` (3) such bands must exist. The column is a S/N when that
# median reaches `SNR_BAND_MIN_SPEARMAN` (0.65). Why each number (measured on
# saved tables of an Orbitrap and a TOF campaign, ~150 files strided
# each, and one 30-min file of a TOF bench set):
#   * 20 peaks: with S/N shuffled within the file (a column that is no S/N), the
#     per-file median band rho stays <= 0.10 at its 99th percentile on all three
#     tables, against 0.72 (TOF) and 0.9999 (Orbitrap) at their 1st percentile;
#     20 also leaves the TOF files 18-25 qualifying bands (10th-90th pct);
#   * half a decade of height: a band of floor picks of nearly one height
#     cannot be ranked by a S/N -- the bench file's bands above m/z 875 hold
#     20-46 picks within a factor 1.5-2.3 (max/min) and read band rho -0.1-0.6,
#     pulling the file's median to 0.47 though its 6 bands with a height spread
#     read 0.99 (and its file-wide rho is 0.71); the Orbitrap's bands all
#     clear it, the TOF's mostly (per file a median 20 of its 24 bands);
#   * 3 bands: a median of fewer is one or two bands' noise;
#   * the bar 0.65, not the file-wide 0.5 (its own constant): real
#     columns clear it -- the TOF campaign's files read >= 0.71 at the 1st
#     percentile over all 1,611, the Orbitrap ~1.0, the bench file 0.99 -- but
#     the margin at the bottom is thin: the lowest TOF file reads 0.664 and 9 of
#     the 1,611 read below 0.70 --
#     while at 0.5 the test accepted, in 162 of 162 strided TOF files, a column
#     that tracks height only in the top 30 % of each band (random below it);
#     such a column reads 0.63-0.67 (q10-q90), so 0.65 refuses it in 61 of those
#     162 files (42 of 166 Orbitrap files) and a column tracking only the top
#     20 % (0.47-0.52) in all of them;
#
# WHAT THE BANDED TEST CANNOT SEE: a scale factor between bands. Ranks are read
# inside each band, so S/N multiplied by a different constant per band passes
# unchanged (measured: S/N x a random 10^+-2 per 25 Th band passes in 162 of
# 162 strided TOF files and 166 of 166 Orbitrap files). For brightness that is
# acceptable: the test asks whether the column orders peaks like a S/N, and
# brightness then takes the server's value at its word --
# no rank test can check a noise estimate's scale. A step between peaky's own
# 25 Th bands would have to come from the server's noise model, which is
# estimated along the spectrum and knows nothing of these bands; on the TOF
# campaign (162 strided files) the implied noise (height / S/N) steps between
# adjacent 5 Th sub-bins by a median 0.17 dex across a 25 Th band edge and 0.15
# dex inside a band (q90 0.53 / 0.50): the band edges barely stand out.
#
# TOO FEW BANDS. A file with fewer than 3
# qualifying bands (a sparse TOF file of <= ~200 peaks; a table without m/z)
# is NOT judged by its file-wide Spearman -- that is the statistic the m/z
# confound breaks: at the file-wide rho, sparse TOF files of one campaign were
# refused in 116-130 of 162 and read at a Poisson S/N of ~0.1. It takes the
# BATCH's banded verdict when the caller supplies one (`batch_verdict`;
# `assess_snr_batch` derives it: the median band rho of the batch's files that
# the bands decided, >= `SNR_BATCH_MIN_FILES` (3) of them, against the same
# bar) and otherwise stays unjudged and keeps the server column, as a file of
# too few peaks to judge always did (that path takes the batch verdict too).
# Why the median over files and not a pooled within-band test: each file's band
# rho is free of the file's own scale; pooling the batch's peaks inside a band
# would rank heights of files whose sensitivity differs (TOF heights per file,
# drifting over a campaign), the same confound across files that the file-wide
# test suffered across m/z -- and would hold every file in memory at once.
# An Orbitrap's noise is flat (~19 cps): its file-wide and banded rho are both
# ~0.999, so its verdict, and every S/N value read from it, is unchanged. This
# test is ONE shared function: the selection's brightness (batch.sampling) and
# the line scorer (io_mascope's snapshot) both call it, and a batch-level view
# is `assess_snr_batch` (contract in its docstring), which the TOF error
# model's gate is to call when the TOF stack is merged, so selection, scoring
# and that gate cannot disagree on whether a file's S/N column is one.
SNR_ASSESS_MIN_PEAKS = 30   # fewer peaks: the file cannot judge its column (batch verdict, else kept)
SNR_MIN_SPEARMAN = 0.5      # the FILE-WIDE bar: recorded beside the verdict; since the banded test it decides
                            # no verdict (the file-wide rho is confounded by m/z on a TOF; module note)
SNR_BAND_MIN_SPEARMAN = 0.65  # the banded bar: the median within-band Spearman a S/N column reaches
SNR_BAND_TH = 25.0          # m/z band width of the within-band test (Th)
SNR_BAND_MIN_PEAKS = 20     # a band enters the test with at least this many peaks ...
SNR_BAND_MIN_DECADES = 0.5  # ... whose heights spread >= this many decades (log10 q90/q10)
SNR_MIN_BANDS = 3           # bands needed for the banded verdict; fewer -> the batch verdict, else unjudged
SNR_BATCH_MIN_FILES = 3     # band-decided files a batch verdict needs (a median of fewer is one or two files)
SNR_SOURCE_SERVER = "server"
SNR_SOURCE_POISSON = "poisson_fallback"
SNR_SOURCE_NONE = "none"
SNR_DECIDED_BAND = "band"          # the median within-band Spearman decided
SNR_DECIDED_BATCH = "batch"        # the file could not judge itself: the batch's banded verdict decided
SNR_DECIDED_FEW_BANDS = "too_few_bands"   # < SNR_MIN_BANDS qualifying bands (or no m/z), no batch verdict:
                                          # the column is kept unjudged
SNR_DECIDED_TOO_FEW = "too_few_peaks"   # < SNR_ASSESS_MIN_PEAKS peaks, no batch verdict: kept unjudged
SNR_DECIDED_NONE = "none"          # no S/N value at all
SNR_DECIDED_FILE = "file"          # retired (banded test): the file-wide Spearman no longer decides; kept so a
                                   # reader of an older record knows the key


def _rank_corr(a: pd.Series, b: pd.Series) -> float:
    """Spearman as the Pearson correlation of the ranks: a constant column (every
    peak the same value) has no rank correlation and reads 0 -- it does not track
    height -- without scipy's warning about it."""
    ar, br = a.rank(), b.rank()
    rho = 0.0 if ar.nunique() < 2 or br.nunique() < 2 else float(ar.corr(br))
    return rho if np.isfinite(rho) else 0.0


def band_spearman(mz, height, snr) -> tuple[float | None, int]:
    """(median within-band Spearman, number of qualifying bands) of `snr` against
    `height` over m/z bands of SNR_BAND_TH, counting only bands with >=
    SNR_BAND_MIN_PEAKS peaks whose heights spread >= SNR_BAND_MIN_DECADES decades
    (module note). (None, n) when fewer than SNR_MIN_BANDS bands qualify. The
    inputs are the peaks the test judges (finite height, finite positive S/N),
    any order; rows without a finite m/z are left out. Vectorised: one groupby."""
    m = np.asarray(mz, dtype=float)
    h = np.asarray(height, dtype=float)
    s = np.asarray(snr, dtype=float)
    ok = np.isfinite(m) & np.isfinite(h) & np.isfinite(s)
    if not ok.any():
        return None, 0
    d = pd.DataFrame({"b": np.floor(m[ok] / SNR_BAND_TH), "h": h[ok], "s": s[ok]})
    g = d.groupby("b", sort=True)["h"]
    n = g.size()
    q = g.quantile([0.1, 0.9]).unstack()
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.log10(q[0.9] / q[0.1])
    good = n.index[(n >= SNR_BAND_MIN_PEAKS).to_numpy()
                   & (np.nan_to_num(spread.reindex(n.index).to_numpy(), nan=-np.inf)
                      >= SNR_BAND_MIN_DECADES)]
    n_bands = int(len(good))
    if n_bands < SNR_MIN_BANDS:
        return None, n_bands
    d = d[d["b"].isin(good)]
    r = d.groupby("b", sort=True)[["h", "s"]].rank()
    r["b"] = d["b"].to_numpy()
    r["hs"] = r["h"] * r["s"]
    r["hh"] = r["h"] * r["h"]
    r["ss"] = r["s"] * r["s"]
    a = r.groupby("b", sort=True).agg(n=("h", "size"), h=("h", "sum"), s=("s", "sum"),
                                      hs=("hs", "sum"), hh=("hh", "sum"), ss=("ss", "sum"))
    cov = a["hs"] - a["h"] * a["s"] / a["n"]
    vh = a["hh"] - a["h"] ** 2 / a["n"]
    vs = a["ss"] - a["s"] ** 2 / a["n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (cov / np.sqrt(vh * vs)).to_numpy(dtype=float)
    # a band whose ranks are constant on one side does not track height: 0, as _rank_corr reads it
    rho = np.where((vh.to_numpy() > 1e-12) & (vs.to_numpy() > 1e-12) & np.isfinite(rho), rho, 0.0)
    return float(np.median(rho)), n_bands


def batch_verdict_of(per_sample) -> dict:
    """The batch's banded verdict from per-sample `assess_snr` dicts (module note,
    TOO FEW BANDS): over the samples the bands decided, the median of their
    band rho against SNR_BAND_MIN_SPEARMAN. {"source": SNR_SOURCE_SERVER |
    SNR_SOURCE_POISSON | None (fewer than SNR_BATCH_MIN_FILES band-decided
    samples: no verdict), "spearman": that median (None without a verdict),
    "n_samples": the band-decided samples}. Plain containers."""
    vals = [float(v["spearman_band"]) for v in (per_sample.values() if isinstance(per_sample, dict) else per_sample)
            if v.get("decided_by") == SNR_DECIDED_BAND and v.get("spearman_band") is not None]
    if len(vals) < SNR_BATCH_MIN_FILES:
        return {"source": None, "spearman": None, "n_samples": int(len(vals))}
    med = float(np.median(vals))
    return {"source": SNR_SOURCE_SERVER if med >= SNR_BAND_MIN_SPEARMAN else SNR_SOURCE_POISSON,
            "spearman": round(med, 4), "n_samples": int(len(vals))}


def _usable_batch_verdict(batch_verdict) -> dict | None:
    if not isinstance(batch_verdict, dict):
        return None
    return batch_verdict if batch_verdict.get("source") in (SNR_SOURCE_SERVER, SNR_SOURCE_POISSON) else None


def assess_snr(peaks: pd.DataFrame, *, height_col: str = "height",
               snr_col: str = "signal_to_noise", peak_id_col: str = "peak_id",
               mz_col: str = "mz", batch_verdict: dict | None = None) -> dict:
    """Is the table's signal-to-noise column one? (module note: THE TEST IS READ
    WITHIN m/z BANDS, TOO FEW BANDS). Returns

      source         SNR_SOURCE_NONE when no peak carries a value (the score runs
                     in its no-SNR mode); SNR_SOURCE_SERVER when the column
                     tracks height (median within-band Spearman >=
                     SNR_BAND_MIN_SPEARMAN) or the file cannot judge it (too
                     few bands or peaks) and no batch verdict says otherwise;
                     SNR_SOURCE_POISSON when it does not -- then `edge` is what
                     the fallback uses;
      spearman       the Spearman that DECIDED: the file's median band rho, or
                     the batch's (decided_by 'batch'); None when nothing was
                     judged;
      spearman_file  over the file's peaks (None below SNR_ASSESS_MIN_PEAKS):
                     recorded only, it decides nothing;
      spearman_band  the median within-band Spearman (None when fewer than
                     SNR_MIN_BANDS bands qualify or the table has no `mz_col`);
      n_bands        the qualifying bands;
      decided_by     SNR_DECIDED_BAND | _BATCH | _FEW_BANDS | _TOO_FEW | _NONE;
      n              peaks judged (finite height, finite S/N > 0);
      edge           the detection edge (passes.config.noise_edge of the heights).

    `batch_verdict` (optional; `assess_snr_batch`'s summary['batch_verdict'],
    `batch_verdict_of`): read only when the file cannot judge itself (fewer
    than SNR_MIN_BANDS qualifying bands, or fewer than SNR_ASSESS_MIN_PEAKS
    peaks); without one (or one with no source) such a file is kept unjudged
    on the server column. A file the bands decide ignores it. One table, no
    batch verdict: the call is what it always was for a band-decided file.

    One peak per `peak_id` (the raw server table has one row per match)."""
    from peaky.assignment.passes.config import noise_edge

    out = {"source": SNR_SOURCE_NONE, "spearman": None, "spearman_file": None,
           "spearman_band": None, "n_bands": 0, "decided_by": SNR_DECIDED_NONE,
           "n": 0, "edge": None}
    if peaks is None or snr_col not in getattr(peaks, "columns", []) or height_col not in peaks.columns:
        return out
    p = peaks.drop_duplicates(peak_id_col) if peak_id_col in peaks.columns else peaks
    h = pd.to_numeric(p[height_col], errors="coerce")
    s = pd.to_numeric(p[snr_col], errors="coerce")
    ok = h.notna() & s.notna() & np.isfinite(h) & np.isfinite(s) & (s > 0)
    n = int(ok.sum())
    if n == 0:
        return out
    edge = noise_edge(h[h.notna()].to_numpy())
    out.update(n=n, edge=edge)
    bv = _usable_batch_verdict(batch_verdict)
    if n < SNR_ASSESS_MIN_PEAKS:
        if bv is not None:
            out.update(source=bv["source"], spearman=bv.get("spearman"), decided_by=SNR_DECIDED_BATCH)
        else:
            out.update(source=SNR_SOURCE_SERVER, decided_by=SNR_DECIDED_TOO_FEW)
        return out
    rho_file = _rank_corr(h[ok], s[ok])
    rho_band, n_bands = (band_spearman(pd.to_numeric(p[mz_col], errors="coerce")[ok].to_numpy(),
                                       h[ok].to_numpy(), s[ok].to_numpy())
                         if mz_col in p.columns else (None, 0))
    out.update(spearman_file=round(rho_file, 4), n_bands=int(n_bands),
               spearman_band=None if rho_band is None else round(rho_band, 4))
    if rho_band is not None:
        out.update(source=SNR_SOURCE_SERVER if rho_band >= SNR_BAND_MIN_SPEARMAN else SNR_SOURCE_POISSON,
                   spearman=round(rho_band, 4), decided_by=SNR_DECIDED_BAND)
    elif bv is not None:
        # the file cannot judge its column: the batch's banded verdict, never the file-wide rho
        out.update(source=bv["source"], spearman=bv.get("spearman"), decided_by=SNR_DECIDED_BATCH)
    else:
        out.update(source=SNR_SOURCE_SERVER, decided_by=SNR_DECIDED_FEW_BANDS)
    return out


def _q3(vals) -> list | None:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    return [round(float(x), 4) for x in np.quantile(v, [0.1, 0.5, 0.9])] if len(v) else None


def assess_snr_batch(peaks_by_sample, *, sample_col: str = "sample_item_id",
                     height_col: str = "height", snr_col: str = "signal_to_noise",
                     peak_id_col: str = "peak_id", mz_col: str = "mz") -> dict:
    """`assess_snr` over a batch, one verdict per spectrum, plus a batch summary.

    CONTRACT (shared with the TOF error model's gate; keep it stable):

      peaks_by_sample  EITHER a long DataFrame with `sample_col` (one row per
                       picked peak or per match; duplicates of `peak_id` are
                       judged once per sample) OR a mapping {sample id ->
                       that sample's peak DataFrame}. Columns read: `height_col`,
                       `snr_col`, `peak_id_col` and `mz_col` (each optional as
                       for assess_snr: without `mz_col` no band qualifies).
      returns {
        "per_sample": {sample id -> assess_snr(...) dict}   (keys as given,
                       sorted; a DataFrame row without a sample id is skipped),
        "summary": {
          "batch_verdict"     {"source": 'server' | 'poisson_fallback' | None,
                              "spearman", "n_samples"}: `batch_verdict_of` the
                              band-decided samples (None source: fewer than
                              SNR_BATCH_MIN_FILES of them); a sample that
                              cannot judge itself (decided_by 'batch') took it,
          "source"            'server' | 'poisson_fallback' | 'none' when every
                              sample agrees, 'mixed' otherwise, 'empty' for no
                              sample,
          "n_samples", "samples_by_source" {source -> n},
          "decided_by"        {SNR_DECIDED_* -> n},
          "spearman_median"   median of the per-sample DECIDING rho -- the
                              batch's summary rho (None if none was judged),
          "spearman_q10_50_90", "spearman_file_q10_50_90",
          "spearman_band_q10_50_90"  (quantiles over the samples that have it),
          "snr_min_spearman", "band_min_spearman", "band_th", "band_min_peaks",
          "band_min_decades", "min_bands", "batch_min_files"
                              the constants the verdicts were read at }}

    Every per-sample verdict is exactly `assess_snr(that sample's table,
    batch_verdict=summary["batch_verdict"])`: a band-decided sample's is
    `assess_snr` of its table alone, and a caller that needs one spectrum's
    verdict calls assess_snr directly with the batch verdict (or without it,
    and a sample that cannot judge itself is then kept unjudged, decided_by
    'too_few_bands' / 'too_few_peaks'). Plain containers (JSON-ready once keys
    are strings)."""
    if isinstance(peaks_by_sample, pd.DataFrame):
        df = peaks_by_sample
        if sample_col not in df.columns:
            raise ValueError(f"assess_snr_batch needs a {sample_col!r} column (or a mapping of tables)")
        keep = [c for c in (sample_col, height_col, snr_col, peak_id_col, mz_col) if c in df.columns]
        view = df[keep].set_axis(pd.RangeIndex(len(df)))
        view.attrs = {}         # not deep-copied into every per-sample table (a batch's run record)
        groups = view.groupby(sample_col, sort=True).indices
        items = ((sid, view.iloc[np.asarray(ix)]) for sid, ix in groups.items())
    else:
        items = ((sid, peaks_by_sample[sid]) for sid in sorted(peaks_by_sample))
    per: dict = {}
    tabs: dict = {}
    kw = dict(height_col=height_col, snr_col=snr_col, peak_id_col=peak_id_col, mz_col=mz_col)
    for sid, tab in items:
        per[sid] = assess_snr(tab, **kw)
        if per[sid]["decided_by"] in (SNR_DECIDED_FEW_BANDS, SNR_DECIDED_TOO_FEW):
            tabs[sid] = tab                     # judged again below, against the batch's verdict
    bv = batch_verdict_of(per)
    if bv["source"] is not None:
        for sid, tab in tabs.items():
            per[sid] = assess_snr(tab, batch_verdict=bv, **kw)
    del tabs
    vs = list(per.values())
    by_src = {str(k): int(v) for k, v in pd.Series([v["source"] for v in vs], dtype=object)
              .value_counts().sort_index().items()} if vs else {}
    kinds = set(by_src)
    source = ("empty" if not kinds else next(iter(kinds)) if len(kinds) == 1 else "mixed")
    dec = [v["spearman"] for v in vs if v["spearman"] is not None]
    summary = {
        "source": source, "n_samples": int(len(vs)), "samples_by_source": by_src,
        "batch_verdict": bv,
        "decided_by": ({str(k): int(v) for k, v in pd.Series([v["decided_by"] for v in vs], dtype=object)
                        .value_counts().sort_index().items()} if vs else {}),
        "spearman_median": round(float(np.median(dec)), 4) if dec else None,
        "spearman_q10_50_90": _q3(dec),
        "spearman_file_q10_50_90": _q3([v["spearman_file"] for v in vs]),
        "spearman_band_q10_50_90": _q3([v["spearman_band"] for v in vs]),
        "snr_min_spearman": float(SNR_MIN_SPEARMAN), "band_min_spearman": float(SNR_BAND_MIN_SPEARMAN),
        "band_th": float(SNR_BAND_TH),
        "band_min_peaks": int(SNR_BAND_MIN_PEAKS), "band_min_decades": float(SNR_BAND_MIN_DECADES),
        "min_bands": int(SNR_MIN_BANDS), "batch_min_files": int(SNR_BATCH_MIN_FILES)}
    return {"per_sample": per, "summary": summary}


def poisson_snr(heights, edge: float | None) -> np.ndarray:
    """The counting-statistics signal-to-noise of each peak: h / sqrt(h + edge^2).
    A non-positive or unknown `edge` leaves sqrt(h) alone; a non-finite or
    non-positive height reads NaN (no SNR for that peak)."""
    h = np.asarray(heights, dtype=float)
    e2 = float(edge) ** 2 if edge is not None and np.isfinite(edge) and edge > 0 else 0.0
    out = np.full(h.shape, np.nan)
    ok = np.isfinite(h) & (h > 0)
    out[ok] = h[ok] / np.sqrt(h[ok] + e2)
    return out


def with_poisson_snr(peaks: pd.DataFrame, edge: float | None, *, height_col: str = "height",
                     snr_col: str = "signal_to_noise") -> pd.DataFrame:
    """A copy of `peaks` whose `snr_col` is the counting-statistics SNR."""
    p = peaks.copy()
    p[snr_col] = poisson_snr(pd.to_numeric(p[height_col], errors="coerce").to_numpy(dtype=float), edge)
    return p


# ---------------------------------------------------------------------------
# Unresolved fine structure: one picked peak, one predicted line
# ---------------------------------------------------------------------------
# The predictor (IsoSpec) lists an envelope's FINE structure: every isotopic
# configuration is a line of its own, however close it sits to another of the
# same nominal mass. An 81Br and a 37Cl substitution differ by 0.9 mDa, a 13C2
# and an 18O by 2.5 mDa, a 34S and an 81Br by 2.2 mDa, a 15N and a 13C by
# 6.3 mDa -- under one peak width on many analysers at many masses, so the
# spectrum holds ONE picked peak where the prediction holds two or three lines.
# Matched line by line, every sub-line is paired with that one merged peak: the
# tallest reads too tall for its own share, the others far too tall for theirs,
# the ratio test (INTENSITY_TOLERANCE) turns them into ABSENT lines and the fit
# charges each one -- an ion whose whole pattern is in the spectrum, with every
# line where the instrument puts it, scores near zero (a two-Br two-Cl ion's
# M+2 / M+4 / M+6 are two, three and two sub-lines each).
#
# With a merge record (`iso_merge`, PassConfig.iso_merge, io_mascope.set_iso_merge)
# the scorer merges the lines one picked peak holds BEFORE anything is matched
# (`unresolved_groups`, `merge_lines`): two lines -- or two already merged groups
# -- of the same nominal mass offset are one peak where their separation is under
# the bimodality threshold for their abundance ratio (chem.resolution.d_crit_hwhm,
# in HWHM of the width model at their mean m/z): their summed profile has no
# minimum between them, so a local-maximum picker reports one peak, at the
# apex of their summed profile: lower than the sum and pulled toward the taller
# member, by up to ~40 % for an equal pair near the threshold. The merged line
# is that apex of the members' summed Gaussian profile at the width model (m/z
# at its maximum, share = its height; `summed_apex`) and carries its tallest
# member's label, for a run read by HEIGHT and for one read by AREA alike: the
# picker reports the apex m/z whichever column is read. The apex share is the
# stated approximation for an AREA read, and what was measured bounds it: for a
# MINOR member on the flank of a taller line (a 34S line 1.25 mDa below a 37Cl
# line at m/z 212, 0.14 of its height, about one FWHM) the measured area reads
# at the apex value (the abundance-weighted centroid and the summed share put
# that line 0.7 ppm low and 13 % tall); for a broad NEAR-EQUAL pair (18O | 13C2
# at 0.75 FWHM) the measured area lies BETWEEN the apex and the sum (median
# about 1.2 x the apex against a sum of about 1.47 x). The scorer predicts the
# apex in every read. A line that close
# to the ion's own line is folded into it: the anchor keeps its m/z and label
# (everything downstream reads index 0 as the ion) and the envelope is
# renormalised to the anchor's new share. Lines of different nominal offset are
# never merged (a mass unit apart: resolved on any analyser). Lines a spectrum
# resolves are left exactly as they were.
#
# THE WIDTH is the run's peak-width model (chem.resolution.Resolution), the one
# the resolvability stage, the commit contract's blend guard and the TOF
# minor-line judge read: measured from the raw profile of isolated peaks
# (batch.tracefirst.measure_resolution), the server's instrument function
# (Resolution.from_mascope) or a declared R. An Orbitrap's model widens as
# m^1.5 (R ~ m^-1/2), a TOF's as a*m + b (its rational R(m)); a TOF-class run
# hands the same model to the minor-line judge (`tof_lines["resolution"]`).
# Without a model the lines are merged at MERGE_FALLBACK_R200: an Orbitrap at
# R = 240 000 at m/z 200, a common high setting (some runs use more). Narrow is
# the conservative direction here: a merge of two lines the spectrum resolves
# would read two real peaks as one, while a pair this width cannot separate is
# one peak at that setting and at every lower one.
MERGE_FALLBACK_R200 = 240_000.0
MERGE_WIDTH_MODEL = "model"      # line_fwhm's source: the run's width model
MERGE_WIDTH_DEFAULT = "default"  # ... or MERGE_FALLBACK_R200 (no usable model)


def _fallback_fwhm(mz) -> float:
    m = float(mz)
    return m / (MERGE_FALLBACK_R200 * (200.0 / m) ** 0.5)


def line_fwhm(resolution=None):
    """(mz -> FWHM in Th, source) of the width predicted lines are merged at
    (module note: Unresolved fine structure). `resolution` is a
    chem.resolution.Resolution, its `as_dict` (a run's recorded width model; a
    TOF-class run's minor-line record carries it as "resolution"), a resolving
    power (constant R) or None. Source MERGE_WIDTH_MODEL when a model is read,
    else MERGE_WIDTH_DEFAULT (MERGE_FALLBACK_R200, Orbitrap-shaped); a model
    whose width is not a finite positive number at some m/z falls back there."""
    from peaky.chem.resolution import Resolution

    model = None
    if isinstance(resolution, Resolution):
        model = resolution
    elif isinstance(resolution, dict):
        if resolution.get("coef") is not None:
            try:
                model = Resolution.from_dict(resolution)
            except (TypeError, ValueError, KeyError):
                model = None
    elif resolution is not None and not isinstance(resolution, bool):
        try:
            model = Resolution.coerce(resolution)
        except (TypeError, ValueError):
            model = None
    if model is None:
        return _fallback_fwhm, MERGE_WIDTH_DEFAULT

    def fwhm(mz) -> float:
        try:
            v = float(model.fwhm(float(mz)))
        except Exception:  # noqa: BLE001 -- an unusable model at this m/z: the default width
            v = float("nan")
        return v if np.isfinite(v) and v > 0 else _fallback_fwhm(mz)
    return fwhm, MERGE_WIDTH_MODEL


def unresolved_groups(mz, rel, charge, fwhm) -> list[list[int]]:
    """The predicted lines one picked peak would hold, as lists of positions
    into `mz` / `rel` (module note: Unresolved fine structure). The first list
    is position 0 -- the ion's own line, which the caller puts first -- and the
    lines folded into it (nearest first); every other list is one line to be
    scored, its members in m/z order; those lists in the order of their first
    member's position. A line nothing merges with is a list of one, so
    `len(result) == len(mz)` exactly when nothing merges. `fwhm` maps an m/z to
    the FWHM in Th (`line_fwhm`); `charge` turns an m/z offset into the nominal
    mass offset lines are grouped by. Two groups join while their separation is
    under d_crit_hwhm(their abundance ratio) HWHM at their mean m/z, the
    closest pair (in units of that threshold) first."""
    from peaky.chem.resolution import d_crit_hwhm

    m = np.asarray(mz, dtype=float)
    n = m.size
    if n == 0:
        return []
    r = np.asarray(rel, dtype=float)
    w = np.where(np.isfinite(r) & (r > 0), r, 0.0)
    z = abs(int(charge)) or 1
    nom = np.rint((m - m[0]) * z).astype(int)

    def centre(g) -> tuple[float, float]:
        ws = float(w[g].sum())
        return (float(np.dot(m[g], w[g]) / ws) if ws > 0 else float(m[g].mean())), ws

    def closeness(ma, wa, mb, wb):
        """separation / threshold when the two are one peak, else None"""
        hi, lo = max(wa, wb), min(wa, wb)
        hw = 0.5 * float(fwhm(0.5 * (ma + mb)))
        if not (np.isfinite(hw) and hw > 0):
            return None
        lim = d_crit_hwhm(lo / hi if hi > 0 else 0.0) * hw
        sep = abs(mb - ma)
        return sep / lim if sep < lim else None

    anchor = [0]
    groups: list[list[int]] = []
    for k in np.unique(nom):
        idx = [int(i) for i in np.flatnonzero(nom == k) if i != 0]
        if k == nom[0]:
            rest = []
            for i in sorted(idx, key=lambda i: abs(m[i] - m[0])):
                (anchor if closeness(m[0], w[0], m[i], w[i]) is not None else rest).append(i)
            idx = rest
        cl = [[i] for i in sorted(idx, key=lambda i: (m[i], i))]
        while len(cl) > 1:
            best = None
            for j in range(len(cl) - 1):
                (ma, wa), (mb, wb) = centre(cl[j]), centre(cl[j + 1])
                q = closeness(ma, wa, mb, wb)
                if q is not None and (best is None or q < best[0]):
                    best = (q, j)
            if best is None:
                break
            j = best[1]
            cl[j] = cl[j] + cl[j + 1]
            del cl[j + 1]
        groups.extend(cl)
    groups.sort(key=min)
    return [anchor] + groups


#: FWHM of a Gaussian in units of its sigma (2 sqrt(2 ln 2))
_FWHM_IN_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def summed_apex(mz, rel, fwhm_th: float) -> tuple[float, float]:
    """(m/z, height) of the highest point of the summed profile of lines at
    `mz` with heights `rel`, each a Gaussian of FWHM `fwhm_th` (Th): what a
    local-maximum picker reads off the one peak they make (module note:
    Unresolved fine structure). The height is at most the summed `rel`, the
    m/z between the members, pulled toward the taller. Found by the fixed
    point x = sum(m g(x)) / sum(g(x)) (g: each line's profile at x; a
    monotone ascent of the summed profile) from the tallest member; a single
    line, or a width that is not a finite positive number, returns the
    abundance-weighted centroid and the summed `rel`."""
    m = np.asarray(mz, dtype=float)
    r = np.asarray(rel, dtype=float)
    r = np.where(np.isfinite(r) & (r > 0), r, 0.0)
    s = float(r.sum())
    if m.size == 0:
        return float("nan"), 0.0
    cen = float(np.dot(m, r) / s) if s > 0 else float(m.mean())
    sig = float(fwhm_th) / _FWHM_IN_SIGMA if fwhm_th is not None else float("nan")
    if m.size == 1 or s <= 0 or not (np.isfinite(sig) and sig > 0):
        return cen, s
    x = float(m[int(np.argmax(r))])
    tol = 1e-9 * sig
    for _ in range(500):
        g = r * np.exp(-0.5 * ((x - m) / sig) ** 2)
        gs = float(g.sum())
        if gs <= 0:
            return cen, s
        nx = float(np.dot(m, g) / gs)
        if abs(nx - x) < tol:
            x = nx
            break
        x = nx
    h = float(np.sum(r * np.exp(-0.5 * ((x - m) / sig) ** 2)))
    return x, min(h, s)


def merge_lines(groups, mz, rel, labels, *extra, fwhm=None):
    """Apply `unresolved_groups`: returns (mz, rel, labels, extras, members). A
    merged line sits at its members' abundance-weighted m/z (by `rel`) with
    their summed `rel` and its tallest member's label; the first group keeps
    the anchor's m/z and label. With `fwhm` (mz -> FWHM in Th, `line_fwhm`;
    the scorer always passes it: the line a picker reports, read by height or
    by area -- for an area read the apex share is the stated approximation,
    module note) a group of two or more is the apex of its members' summed
    profile at that width instead (`summed_apex` at the group's centroid width: m/z at the maximum,
    share = its height, the anchor group keeping the anchor's m/z), and every
    array in `extra` is scaled by the same apex-over-sum factor. `rel` and
    every array in `extra` (summed the same way: another per-line share, such
    as the natural abundance) are then divided by the anchor's merged share
    over its own, so the anchor reads its share as before (nothing folded into
    it: unchanged). `members` lists each output line's member labels."""
    m = np.asarray(mz, dtype=float)
    r = np.asarray(rel, dtype=float)
    ex = [np.asarray(e, dtype=float) for e in extra]
    labels = list(labels)
    out_m, out_r, out_l, members = [], [], [], []
    out_x: list[list[float]] = [[] for _ in ex]
    for g in groups:
        g = [int(i) for i in g]
        s = float(r[g].sum())
        cen = float(np.dot(m[g], r[g]) / s) if s > 0 else float(m[g].mean())
        share, scale = s, 1.0
        if fwhm is not None and len(g) > 1:
            try:
                w = float(fwhm(cen))
            except Exception:  # noqa: BLE001 -- no usable width: the summed share
                w = float("nan")
            cen_apex, h = summed_apex(m[g], r[g], w)
            if np.isfinite(cen_apex) and h > 0 and s > 0:
                cen, share, scale = cen_apex, h, h / s
        if g[0] == 0:
            out_m.append(float(m[0]))
            out_l.append(labels[0])
        else:
            out_m.append(cen)
            out_l.append(labels[g[int(np.argmax(r[g]))]])
        out_r.append(share)
        for k, e in enumerate(ex):
            out_x[k].append(float(e[g].sum()) * scale)
        members.append([labels[i] for i in g])
    rel_out = np.asarray(out_r, dtype=float)
    f = rel_out[0] / r[0] if r.size and r[0] > 0 and rel_out[0] > 0 else 1.0
    return (np.asarray(out_m, dtype=float), rel_out / f, out_l,
            tuple(np.asarray(x, dtype=float) / f for x in out_x), members)


def _respond(pred_rel, labels, snr0, resp):
    """The lower end of every minor carbon / oxygen line's band: its predicted share x the response's lower
    end at that line's expected S/N (the M0's S/N x its predicted share; iso_response.band); other lines
    and the M0 unchanged."""
    from peaky.assignment import iso_response as IR

    out = np.array(pred_rel, dtype=float, copy=True)
    for i, lab in enumerate(labels):
        if i == 0 or not IR.is_scaled_label(lab):
            continue
        out[i] = IR.band(resp, out[i], snr0)
    return out


# ---------------------------------------------------------------------------
# Two optional readings of an ABSENT predicted line (each its own switch, both off by default)
# ---------------------------------------------------------------------------
# Today the fit charges an absent line i > 0 with L = 0.3 at weight pr where pr x S/N(M0) >= 3 and leaves it out
# below that. Two minimal changes to that one term, nothing else:
#
# (a) Detection-weighted charge (`iso_absence_pdet`, PassConfig.iso_absence_pdet; an Orbitrap-class run only). A
#     line the fit charges keeps L = 0.3, but its weight becomes pr x p_det(S): S = the line's NATURAL share x the
#     M0's S/N (not the area-read band's lowered share: the curve was measured on the natural share), p_det(S) =
#     1 / (1 + (S50 / S)^beta). The curve is an Orbitrap detection curve measured on isolated truth lines (the
#     fraction of predicted lines that a picked peak holds, against their predicted S/N): half detected at
#     S ~5.9, steep (beta ~8.1), ~1.0 above S ~24. It is applied only where the fit charges today (pr x S/N0 >=
#     3), so a weight can only fall; a line at S >= 24 keeps >= 0.99999 of its weight. Matched lines, the M0,
#     the mass and intensity terms, the S/N-3 exclusion and the no-S/N fallback are untouched; no line or element
#     is reported as confirmed or untested. Row column `iso_pdet_weight`: the p_det a charged line took (NaN on
#     every other line).
#
# (b) The reagent's own halogen line under a taller neighbour (`iso_absence_reagent_line`,
#     PassConfig.iso_absence_reagent_line; a TOF-class run only). On an ion whose adduct supplies a halogen X the
#     neutral does not carry (Br of [M+Br]- on a Br-free neutral; Cl of [M+Cl]- likewise), a line i > 0 with no
#     matched peak whose label is X's heavy isotope alone (81Br / 37Cl; never 13C+81Br, 81Br2 or another
#     composite) is EXAMINED. Under the merge (--iso-merge) a merged line is examined when one of its members is
#     that label, and it counts as the reagent's line only when that member carries >= 0.90 of the members'
#     summed share (their natural shares as predicted, before the TOF bookkeeping and the merge; a Br-free
#     [M+Br]- ~0.97, with one S ~0.94; a Cl adduct with one S ~0.84 does not). An examined line of that share
#     that the fit charges today (pr x S/N0 >= 3; the library's no-S/N rule without an M0 S/N) is left out of
#     the score (as a line below noise) when a picked
#     peak that no line of this envelope matched lies within 1 FWHM (inclusive) of its predicted m/z on the
#     run's width model and is at least as tall as its predicted height (its share x the M0's height). Such a
#     peak may sit in the line's own match window (an over-tall peak that failed the ratio test); a shorter
#     peak there does not stop another one from qualifying. A neutral's own halogen line is never examined; a
#     line with a matched peak is untouched; a line the fit already leaves out is never flagged. Row columns
#     `iso_reagent_line_left_out` (bool), `iso_reagent_line_peak_id` (the neighbour) and
#     `iso_reagent_line_share` (the heavy-isotope member's share on every examined line, NaN elsewhere).
#
# Both act on the base's FINAL reading and never change which peak any line matches: the TOF floor decisions
# (score_candidates_local, `floor`) are taken at the base's weights, so the matched set is the base's; (b) then
# examines that final matching (a peak a floor decision left unmatched is an unmatched peak there); the ion score and
# the mass-free score are the fit on that matching with (a) / (b) applied. Per file, the stats entries count the
# distinct lines each touched over the file's scorer calls (n_applied, n_below_half; n_examined, n_relieved).
PDET_S50 = 5.9     # predicted S/N at which half of the isolated predicted lines are picked (Orbitrap)
PDET_BETA = 8.1    # steepness of that detection curve
PDET_SHARE_SOURCE = "natural"
#: a halogen an adduct can supply -> the label of its heavy isotope alone (predict_isotopes' labels)
REAGENT_HEAVY_LABEL = {"Br": "81Br", "Cl": "37Cl"}
REAGENT_LINE_FWHM = 1.0       # the neighbour lies within this many FWHM of the line's predicted m/z
REAGENT_LINE_HEIGHT = 1.0     # ... and is at least this many times the line's predicted height
#: under the merge, a line is the reagent's halogen line only when X's heavy isotope alone carries at least this
#: share of its members' summed share (an unmerged line: 1.0)
REAGENT_LINE_MERGED_SHARE_MIN = 0.9


def detection_probability(s, s50: float = PDET_S50, beta: float = PDET_BETA):
    """p_det(S) = 1 / (1 + (s50 / S)^beta) (0 at S <= 0 or non-finite S): the fraction of predicted lines at
    predicted S/N S that a picked peak holds."""
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s) & (s > 0)
    out = np.zeros(s.shape, dtype=float)
    out[ok] = 1.0 / (1.0 + (s50 / s[ok]) ** beta)
    return out if out.ndim else float(out)


def charged_absent(obs_int, observed_mass_errors_ppm, observed_snr, predicted_rel, *, k_detect: float = 3.0):
    """The lines the v2 fit charges as absent at its S/N gate (bool per line): index > 0, no usable intensity (or
    a non-finite mass error), a usable M0 S/N, and pr x S/N(M0) >= k_detect. All False when the M0 S/N is unknown
    (the fit's no-S/N fallback, which (a) leaves alone)."""
    oi = np.asarray(obs_int, float)
    me = np.asarray(observed_mass_errors_ppm, float)
    pr = np.asarray(predicted_rel, float)
    n = pr.size
    snr = np.full(n, np.nan) if observed_snr is None else np.asarray(observed_snr, float)
    out = np.zeros(n, bool)
    if n == 0 or not (np.isfinite(snr[0]) and snr[0] > 0):
        return out
    oi = np.where(np.isfinite(me), oi, 0.0)
    pr = np.where(np.isfinite(pr) & (pr > 0), pr, 0.0)
    out = ~(oi > 0)
    out[0] = False
    return out & (pr * snr[0] >= k_detect)


def base_charges_absent(pr_scored, snr0, *, k_detect: float = 3.0) -> bool:
    """Whether the v2 fit charges an ABSENT line i > 0 of scored share `pr_scored` (score_pattern_v2's own gate):
    with a usable M0 S/N `snr0`, pr x S/N0 >= k_detect; without one, the library's no-S/N rule pr >=
    REL_DETECT_NO_SNR. A non-finite or non-positive share (a line the fit drops, a quiet TOF line) is never
    charged."""
    from mascope_tools.composition.heuristic_filter import REL_DETECT_NO_SNR

    pr = float(pr_scored)
    if not (np.isfinite(pr) and pr > 0):
        return False
    s0 = float(snr0) if snr0 is not None else float("nan")
    if np.isfinite(s0) and s0 > 0:
        return bool(pr * s0 >= k_detect)
    return bool(pr >= REL_DETECT_NO_SNR)


def score_v2_absence_weighted(observed_mass_errors_ppm, observed_intensities, observed_snr, predicted_rel,
                              absent_factor, *, k_detect: float = 3.0, miss_penalty: float = 0.3,
                              sigma_ppm: float | None = None, rel_detect_no_snr: float | None = None) -> float:
    """mascope_tools' score_pattern_v2 with one change: the weight of a line the fit CHARGES as absent is
    pr x absent_factor[i] instead of pr (every other weight, every L, the gates and the aggregation as there).
    Without a charged line, or with every charged line's factor exactly 1, it is the library's own call. Used by
    (a) with absent_factor = p_det (module note); a factor is clipped to [0, 1], so no weight can rise."""
    from mascope_tools.composition.heuristic_filter import (
        MASS_SNR_K,
        FALLBACK_SIGMA_PPM,
        REL_DETECT_NO_SNR,
        score_pattern_v2,
    )

    if rel_detect_no_snr is None:
        rel_detect_no_snr = REL_DETECT_NO_SNR
    fac = np.clip(np.asarray(absent_factor, float), 0.0, 1.0)
    charged = charged_absent(observed_intensities, observed_mass_errors_ppm, observed_snr, predicted_rel,
                             k_detect=k_detect)
    if not charged.any() or bool(np.all(fac[charged] == 1.0)):
        return float(score_pattern_v2(observed_mass_errors_ppm, observed_intensities, observed_snr, predicted_rel,
                                      k_detect=k_detect, miss_penalty=miss_penalty, sigma_ppm=sigma_ppm,
                                      rel_detect_no_snr=rel_detect_no_snr))
    # the library's terms, as there (heuristic_filter.score_pattern_v2); only `w` below differs
    if sigma_ppm is None:
        sigma_ppm = FALLBACK_SIGMA_PPM
    oi = np.asarray(observed_intensities, float)
    me = np.asarray(observed_mass_errors_ppm, float)
    pr = np.asarray(predicted_rel, float)
    n = pr.size
    snr = np.full(n, np.nan) if observed_snr is None else np.asarray(observed_snr, float)
    if n == 0 or not (oi[0] > 0) or not np.isfinite(me[0]):
        return 0.0
    oi = np.where(np.isfinite(me), oi, 0.0)
    me = np.abs(np.nan_to_num(me, nan=0.0, posinf=0.0, neginf=0.0))
    pr = np.where(np.isfinite(pr) & (pr > 0), pr, 0.0)
    snr_known = np.isfinite(snr) & (snr > 0)
    inv_snr = np.where(snr_known, 1.0 / np.where(snr_known, snr, 1.0), 0.0)
    base_int = oi[0]
    matched = oi > 0
    sigma_mass = np.hypot(sigma_ppm, MASS_SNR_K * inv_snr)
    mass_L = np.exp(-0.5 * (me / sigma_mass) ** 2)
    rel_obs = oi / base_int
    sigma_rel = np.maximum.reduce([rel_obs * np.sqrt(inv_snr**2 + inv_snr[0] ** 2), 0.05 * pr, np.full(n, 1e-3)])
    int_L = np.exp(-0.5 * ((rel_obs - pr) / sigma_rel) ** 2)
    L = np.full(n, np.nan)
    L[0] = mass_L[0]
    m = matched.copy()
    m[0] = False
    L[m] = mass_L[m] * int_L[m]
    L[charged] = miss_penalty            # snr_known[0] holds wherever a line is charged (charged_absent)
    include = ~np.isnan(L)
    L = np.where(include, np.maximum(L, 1e-6), 1.0)
    w = pr * include * np.where(charged, fac, 1.0)
    wsum = w.sum()
    if wsum <= 0:
        return 0.0
    return float(np.exp((w * np.log(L)).sum() / wsum))


def reagent_only_halogens(neutral: str, im) -> list[str]:
    """The halogens (REAGENT_HEAVY_LABEL) the ion's adduct supplies and its neutral does not carry ([M+Br]- of a
    Br-free neutral -> ['Br']); [] for an adduct that removes (or adds no halogen) and for a neutral that carries
    the halogen itself."""
    from peaky.chem import chemistry as C

    if not getattr(im, "addition", False):
        return []
    add = C.parse_formula(getattr(im, "formula", "") or "")
    own = C.parse_formula(neutral)
    return [x for x in REAGENT_HEAVY_LABEL if add.get(x, 0) > 0 and own.get(x, 0) == 0]


def adduct_to_mech(adduct: str) -> str:
    """peaky adduct label -> the mechanism string the library scores it as.

    The library reads the standard adduct notation, which peaky's labels are
    written in, so this is the label's one spelling: its terms in the library's
    order, a grouped term split ('[M+(CH4N2O)H]+' -> '[M+CH4N2O+H]+',
    '[M+HBr+Br]-' -> '[M+Br+HBr]-'), a labelled reagent as it is ('[M+^NO3]-').
    What it says about the ion is what the label says: '[M-H]-' is the
    deprotonated anion and '[M-H]+' the hydride-abstracted cation. The legacy
    '<operation><moiety><moiety charge>' spelling this used to emit got both
    backwards once the library read it by its grammar ('-H-' is a hydride
    removed, a cation), which is why peaky main held the library below the
    release that does.

    A label that adds and removes at once ('[M-H+I2]-') is a decomposition
    alias with no mechanism of its own, and the library refuses it with a
    ValueError, as it does anything that is not a label at all; the raise is
    the contract the relabel-only channels rely on."""
    from mascope_tools.composition import standard_notation

    return standard_notation(adduct.strip())


def _category(score: float) -> str:
    if score >= PROBABLE_THRESHOLD:
        return "probable"
    if score >= POSSIBLE_THRESHOLD:
        return "possible"
    return "unlikely"


def _caret_ion_formula(neutral: str, im) -> str:
    """Ion-formula string (charge sign stripped) for a caret heavy-isotope
    neutral under mechanism `im`, e.g. ('C5H8^NO6', -H-) -> 'C5H7^NO6'. Adds or
    subtracts the mechanism's own composition (which may itself carry '^N', as
    the 15N-nitrate adduct does) so the total heavy-isotope count is exact."""
    from peaky.chem import chemistry as C

    cnt = dict(C.parse_formula(neutral))
    add = C.parse_formula(getattr(im, "formula", "") or "")
    sign = 1 if getattr(im, "addition", True) else -1
    for el, n in add.items():
        cnt[el] = cnt.get(el, 0) + sign * n
    cnt = {k: v for k, v in cnt.items() if v > 0}
    return C.format_formula(cnt)


def score_candidates_local(
    peaks: pd.DataFrame,
    formulas: list[str],
    adducts: list[str] | None = None,
    *,
    mechanisms: list[str] | None = None,
    scoring=None,
    centre=None,
    centre_offset=None,
    purity: float | None = None,
    mz_col: str = "mz",
    intensity_col: str = "height",
    peak_id_col: str = "peak_id",
    snr_col: str = "signal_to_noise",
    iso_response: dict | None = None,
    tof_lines: dict | None = None,
    tof_error: dict | None = None,
    iso_merge: dict | None = None,
    iso_absence_pdet: dict | None = None,
    iso_absence_reagent_line: dict | None = None,
) -> pd.DataFrame:
    """Score candidate NEUTRAL formulas against a sample's peaks, locally.

    Channels are given either as peaky `adducts` (labels like '[M+Br]-') or as
    already-resolved mascope mechanism strings via `mechanisms` (e.g. '+Br-', as
    `io_mascope.score_candidates` has them) - the latter skips `adduct_to_mech`.

    `scoring` is a `mascope_tools.composition.PatternScoring`: the sample's
    fitted mass width and offset, and the window a predicted line is matched in.
    `io_mascope.scoring_for_sample` builds it from the sample's own targeted
    matches and its instrument class. Passing nothing scores at the library's
    defaults, which are an Orbitrap's.

    `centre` is the sample's own mass-dependent centre, a
    `masscal.MassTrend` its calibration accepted: each line's error is then
    judged against the centre at THAT line's m/z (clamped to the trend's m/z
    coverage) instead of the one offset in `scoring`. An Orbitrap whose error
    runs as 1/mz (+0.8 ppm at m/z 131, -0.2 at 400 on the labelled-nitrate run)
    otherwise has every low-mass ion judged ~1 sigma off a centre it does not
    sit at. None keeps the constant offset.

    `centre_offset` is a callable mapping peak m/z (an array, the table's own
    axis) to a ppm offset added to the centre of each MATCHED line at that
    peak: the batch axis model's edge carry (io_mascope.axis_edge_carry,
    masscal.edge_carry_at), under which a line just outside the model's scope,
    still on the measured axis, is judged at the file's centre plus the model's
    correction at the nearer end. Per line, so an M0 in scope with its 13C line
    outside it is judged on both axes correctly. None, or an offset that is 0
    at every matched line, leaves the score exactly as without it.

    Every row also carries `ion_score_massfree`: the same score with every
    matched line's mass error set to the centre, i.e. what the isotope pattern
    alone says. The calibration selects the rows it fits the mass trend on by
    it (passes.core.calibrate), so the trend is not measured on rows a
    mis-centred mass term already filtered to sit near the constant offset.

    A `signal_to_noise` column on `peaks` is carried into the score, where it
    decides how a faint line is judged: an absent line is charged only where the
    noise says it should have been visible. Without the column the score runs in
    its no-SNR mode and charges on predicted abundance alone.

    `tof_lines` (a TOF-class run's record, io_mascope.set_tof_lines: {"resolution", "edge", "m1"}) reads
    the minor carbon / oxygen lines as a TOF shows them (assignment/tof_m1.py): the 13C line is predicted at
    the formula's whole nominal +1 share (13C + 15N + 17O + 2H + 33S, which a TOF cannot resolve from it;
    less any of them IsoSpec lists as a line of its own); an excess up to a line's allowance
    (`LineJudge.allowance`: the M+1 up to the run's ceiling at its height) costs nothing, and beyond it only
    the excess over the allowance is charged, never more than the line absent -- so a line reading higher
    never scores better than one at the model's typical excess;
    a minor line's centroid never feeds the mass term (its error is scored at the centre: an over-tall M+1
    is pulled by the +H neighbour 4.47 mDa away); and a minor line that is absent, over-tall or short counts
    as NEUTRAL -- dropped from the score -- where `tof_m1.LineJudge` says it is no evidence: an over-tall or
    merged line beside an unresolved structural neighbour (M0 + n H within half a FWHM; the M+1 only up to
    the run's M+1 ceiling at its height, so an M+1 well above the model is still charged), or a line the
    picker's dynamic range would hide. A deficit on a resolvable line is charged as before. The emitted
    rows are unchanged in shape: a neutral line is reported unmatched. None (every other run): no change.
    `tof_error` is the TOF batch's mass-error model (assignment.tof_error; set per
    sample by assign.run through io_mascope.set_tof_error): each matched line's mass
    term is then judged at max(the sample's scoring sigma, the model's sigma at that
    line's m/z and S/N) above the model's S/N floor (tof_error.line_sigma) -- a weak
    TOF centroid at its own precision, the one width the gate judges it at -- and
    every row carries `sample_peak_snr`, the matched peak's S/N (the arbitration's
    off-trend penalty reads it). None: the score and the columns as without it.
    With both (a TOF batch that measured its error model): the error model widens only the mass term of
    the lines that still carry one -- the ion's own line and the resolved heavy lines (34S, 81Br, 37Cl,
    29/30Si ...); a minor C / O line's mass term is 0 under `tof_lines` whatever its width, so the two
    never judge the same centroid twice.

    `iso_merge` (io_mascope.set_iso_merge, PassConfig.iso_merge: {"resolution": the run's width model as_dict, or
    None for the conservative default width}) merges the predicted lines one picked peak holds before any line is
    matched (module note: Unresolved fine structure; `unresolved_groups`, `merge_lines`): a two-Br two-Cl ion's
    81Br / 37Cl sub-lines become one line per nominal mass, at the apex of their summed profile at the merge width
    (its m/z and its height as the share, whichever column `intensity_col` reads; for an area read the stated
    approximation, module note), so the merged peak is read against its whole share instead of every sub-line being charged as absent. On a TOF-class run the merge follows the minor-line bookkeeping above (the 13C line's whole nominal
    +1 share is set first, so a listed 15N line merged into it is counted once). Each emitted row then also carries
    `iso_merged_labels` ('|'-joined member labels of a merged line, None for a line of one). None (the default):
    every predicted line is matched on its own, the scorer as before.

    `iso_absence_pdet` (io_mascope.set_iso_absence_pdet, PassConfig.iso_absence_pdet; an Orbitrap-class run:
    {"S50", "beta"}) weights each line the fit charges as absent at pr x p_det(natural share x M0 S/N) (module
    note: Two optional readings of an absent predicted line, (a)); rows then carry `iso_pdet_weight`.
    `iso_absence_reagent_line` (io_mascope.set_iso_absence_reagent_line, PassConfig.iso_absence_reagent_line; a
    TOF-class run: {"resolution": the run's width model as_dict or None}) leaves the reagent's own heavy-halogen
    line out under a taller unmatched neighbour (same note, (b)); rows then carry `iso_reagent_line_left_out`,
    `iso_reagent_line_peak_id` and `iso_reagent_line_share`. Both act on the base's final reading: the TOF floor
    decisions are taken at the base's weights (the matched set is the base's), (b) examines that matching, and the
    ion score and the mass-free score are the fit on it with (a) / (b) applied. None (the default, each): the
    scorer as before.

    Mirrors `io_mascope.score_candidates` + `flatten_match_tree`: returns one row
    per (compound, ion, isotopologue) with the same columns the passes consume.
    Only isotopologues that the predicted envelope produces are emitted; unmatched
    isotopologues carry `sample_peak_id=None` and `ppm_error=None`.
    """
    from mascope_tools.composition import PatternScoring, utils
    from mascope_tools.composition.heuristic_filter import (
        DETECT_SNR_K,
        anchor_on_monoisotopic,
        predict_isotopes,
        score_pattern_v2,
    )

    from peaky.assignment import iso_response as IR
    from peaky.assignment import masscal as MC
    from peaky.chem import chemistry as C
    from peaky.assignment import tof_error as TE
    from peaky.chem import isotopes as ISO

    # A '^X' candidate's envelope carries the reagent's unlabelled impurity line,
    # whose height is 1 - the bottle's isotopic purity. Unset => the run's active
    # reagent purity (ReagentProfile.purity, published by assign.run), which
    # defaults to isotopes.LABEL_PURITY_15N. Inert for non-labelled ions.
    if purity is None:
        purity = ISO.label_purity()

    scoring = scoring if scoring is not None else PatternScoring()
    has_snr = snr_col in peaks.columns
    # scored by another column (area): the lines' HEIGHTS are still what the rows report as their
    # intensity -- every reader of `sample_peak_intensity` compares it with height gates in cps
    keep_h = intensity_col != "height" and "height" in peaks.columns
    columns = ([mz_col, intensity_col, peak_id_col] + (["height"] if keep_h else [])
               + ([snr_col] if has_snr else []))
    peaks = (
        peaks[columns]
        .dropna(subset=[mz_col])
        .drop_duplicates(peak_id_col)  # raw server peaks have one row per match
        .sort_values(mz_col)
    )
    mzs = peaks[mz_col].to_numpy(dtype=float)
    ints = peaks[intensity_col].to_numpy(dtype=float)
    hts = peaks["height"].to_numpy(dtype=float) if keep_h else ints
    pids = peaks[peak_id_col].to_numpy()
    # NaN where the file records no estimate for a peak. The score treats that
    # as "not measured" and judges the line at the instrument width, which is
    # what a missing estimate means; a zero would mean "measured, and buried".
    snrs = (
        pd.to_numeric(peaks[snr_col], errors="coerce").to_numpy(dtype=float)
        if has_snr
        else None
    )

    # the per-peak centre offset (the axis model's edge carry), once over the table;
    # None where it is 0 at every peak
    offs = None
    if centre_offset is not None and len(mzs):
        offs = np.asarray(centre_offset(mzs), dtype=float)
        if not np.any(offs):
            offs = None

    # a TOF-class run's minor-line judge (tof_m1.LineJudge), once over the table
    judge = None
    if tof_lines:
        from peaky.assignment import tof_m1 as TM
        judge = TM.LineJudge(tof_lines, mzs, hts)

    # the width the predicted lines one picked peak holds are merged at (None: no merge, the scorer as before)
    merge_fwhm = line_fwhm(iso_merge.get("resolution"))[0] if isinstance(iso_merge, dict) else None
    # (a) the detection curve a charged absent line's weight is read on (None: the fit's weight pr, as before)
    pdet = None
    if isinstance(iso_absence_pdet, dict):
        pdet = (float(iso_absence_pdet.get("S50", PDET_S50)), float(iso_absence_pdet.get("beta", PDET_BETA)))
    # (b) the width the reagent's halogen line's neighbour is looked for within (None: the line charged as before)
    rl_fwhm = (line_fwhm(iso_absence_reagent_line.get("resolution"))[0]
               if isinstance(iso_absence_reagent_line, dict) else None)

    def _v2(me_, oi_, sig_, pr_, fac_):
        # the fit; under (a) with the charged lines' weights scaled by `fac_` (None: the library call as before)
        if fac_ is None:
            return float(score_pattern_v2(me_, oi_, obs_snr, pr_, sigma_ppm=sig_, k_detect=DETECT_SNR_K))
        return score_v2_absence_weighted(me_, oi_, obs_snr, pr_, fac_, sigma_ppm=sig_, k_detect=DETECT_SNR_K)

    if mechanisms is not None:
        mechs = {m: utils.parse_ionization(m) for m in mechanisms}
    else:
        mechs = {a: utils.parse_ionization(adduct_to_mech(a)) for a in (adducts or [])}
    rows: list[dict] = []

    for neutral in formulas:
        for adduct, im in mechs.items():
            try:
                if "^" in neutral:
                    # caret heavy-isotope neutral ('^N' = 15N): pyteomics (used by
                    # combine_formula_and_ionization) cannot parse the bare caret,
                    # so build the ion element counts ourselves. predict_isotopes
                    # DOES accept the caret ion string directly.
                    ion_body = _caret_ion_formula(neutral, im)
                else:
                    ion_body = utils.combine_formula_and_ionization(neutral, im)[:-1]
                pred_mz, pred_int, labels = predict_isotopes(
                    ion_body, im.charge, purity
                )
                # The ion's own line first, whatever order IsoSpec returned it
                # in. Everything below reads index 0 as the ion: the intensity
                # the envelope is normalised to, the line matched before any
                # other, the anchor the score measures every term against, and
                # `is_base`, which the network path derives from the label. For
                # a dibromide the most abundant configuration is the mixed
                # 79/81 line, two mass units above the peak the candidate was
                # proposed for.
                pred_mz, pred_int, labels = anchor_on_monoisotopic(
                    pred_mz, pred_int, labels
                )
                ion = ion_body + ("-" if im.charge < 0 else "+")
            except Exception:
                continue
            if len(pred_mz) == 0:
                continue
            pred_rel = pred_int / pred_int[0]
            nat = pred_rel.copy()     # each line's natural share: the upper end of a response band
            # (b) under the merge: each listed line's natural share as predicted (anchored on the M0), an explicit
            # copy taken before the TOF bookkeeping below and before the merge, which the merged-line share reads
            nat_listed = pred_rel.copy() if rl_fwhm is not None else None
            # TOF: which lines are minor carbon / oxygen lines, which of them the judge sets neutral (`quiet`),
            # and which matched ones read off their prediction and so are never charged more than the line
            # absent (`floor`, below)
            minor = quiet = None
            floor: list[int] = []
            if judge is not None:
                minor = np.array([i > 0 and IR.is_scaled_label(lab) for i, lab in enumerate(labels)], bool)
                quiet = np.zeros(pred_mz.size, bool)
                cnt = C.parse_formula(ion_body)
                # the whole nominal +1 share a TOF blends into the 13C line, less the isotopes IsoSpec lists
                # as lines of their own at nominal +1 (29Si, 33S from S2, 15N from N3 ...): those are
                # predicted already, and counting them in the 13C line as well would count them twice
                nom = np.rint((pred_mz - pred_mz[0]) * abs(im.charge))
                listed = float(sum(pred_rel[j] for j in range(1, pred_mz.size)
                                   if nom[j] == 1 and str(labels[j]) != "13C"))
                other = max(0.0, TM.m1_ratio(cnt) - TM.R13C * cnt.get("C", 0) - listed)
                for i, lab in enumerate(labels):
                    if i > 0 and str(lab) == "13C":
                        pred_rel[i] += other
                        nat[i] += other

            # the lines one picked peak holds, merged into one before anything is matched (module note:
            # Unresolved fine structure); after the TOF bookkeeping above, which reads the lines as listed
            members = None
            # (b) under the merge: each output line's member positions, with the members' natural shares (as
            # predicted, before the TOF bookkeeping) and labels (None: nothing merged, every line its own)
            m_groups = m_rel = m_labels = None
            if merge_fwhm is not None and pred_mz.size > 1:
                groups = unresolved_groups(pred_mz, pred_rel, im.charge, merge_fwhm)
                if len(groups) < pred_mz.size:
                    if rl_fwhm is not None:
                        m_groups = [[int(j) for j in g] for g in groups]
                        m_rel = np.array(nat_listed, dtype=float, copy=True)
                        m_labels = [str(x) for x in labels]
                    # a merged line is the apex of its members' summed profile, read by height or by area: the
                    # picker reports the apex m/z; for an area read the apex share is the stated approximation
                    # (measured: at the apex for a minor flank member, between apex and sum for a near-equal
                    # pair; module note)
                    pred_mz, pred_rel, labels, (nat,), members = merge_lines(
                        groups, pred_mz, pred_rel, labels, nat, fwhm=merge_fwhm)
                    if judge is not None:
                        minor = np.array([i > 0 and IR.is_scaled_label(lab) for i, lab in enumerate(labels)],
                                         bool)
                        quiet = np.zeros(pred_mz.size, bool)

            obs_mz = np.zeros_like(pred_mz)
            obs_int = np.zeros_like(pred_mz)
            obs_ppm = np.zeros_like(pred_mz)
            obs_int_err = np.zeros_like(pred_mz)
            # Per-line signal-to-noise, NaN where nothing matched or the file
            # carries none: in the score SNR only ever widens a tolerance, so a
            # NaN costs a candidate nothing it had earned.
            obs_snr = np.full(pred_mz.size, np.nan)
            obs_h = np.zeros_like(pred_mz)
            matched_pid: list = [None] * len(pred_mz)
            line_off = np.zeros_like(pred_mz) if offs is not None else None
            base_int = None
            cand_ints, resp = ints, iso_response
            band_lo = None

            for i, pmz in enumerate(pred_mz):
                d = pmz * scoring.mz_tolerance_ppm * 1e-6
                lo = np.searchsorted(mzs, pmz - d, "left")
                hi = np.searchsorted(mzs, pmz + d, "right")
                if lo >= hi:
                    if minor is not None and minor[i] and base_int:
                        quiet[i] = judge.verdict(pmz, pred_mz[0], labels[i], pred_rel[i], obs_h[0],
                                                   None) == "neutral"
                    continue
                k = lo + int(np.argmin(np.abs(mzs[lo:hi] - pmz)))
                line_snr = float(snrs[k]) if snrs is not None else np.nan
                # Signed, (observed - predicted)/predicted: the targeted
                # matcher's match_mz_error convention, and what the score
                # subtracts the sample's fitted offset from.
                line_ppm = (mzs[k] - pmz) / pmz * 1e6
                if i == 0:  # monoisotopic / base
                    if keep_h and not (np.isfinite(ints[k]) and ints[k] > 0):
                        # no usable area on this M0: the candidate is read by height, unscaled
                        cand_ints, resp = hts, None
                    base_int = cand_ints[k]
                    obs_int[0] = cand_ints[k]
                    obs_h[0] = hts[k]
                    obs_mz[0] = mzs[k]
                    obs_ppm[0] = line_ppm
                    obs_snr[0] = line_snr
                    matched_pid[0] = pids[k]
                    if line_off is not None:
                        line_off[0] = offs[k]
                    if resp:
                        # the file's own minor-line response (iso_response.py): a C / O line near the
                        # scans' floor reads anywhere from its censored share up to its natural share
                        band_lo = _respond(pred_rel, labels, line_snr, resp)
                        pred_rel = band_lo.copy()
                    continue
                if not base_int:
                    continue
                rel_obs = cand_ints[k] / base_int
                if keep_h and not (np.isfinite(rel_obs) and rel_obs > 0) and obs_h[0] > 0:
                    # no usable area on this line: its height ratio (the lines of one envelope share a width)
                    rel_obs = hts[k] / obs_h[0]
                if band_lo is not None and band_lo[i] < nat[i]:
                    # inside [censored share, natural share]: consistent as read; outside: the nearer end
                    pred_rel[i] = min(max(rel_obs, band_lo[i]), nat[i])
                ierr = abs(pred_rel[i] - rel_obs) / pred_rel[i]
                # A line whose height is nowhere near its prediction is not this
                # ion's line. What the score then sees is an ABSENT line, which
                # the detectability gate charges or ignores according to what
                # the noise says it would have looked like.
                if ierr <= INTENSITY_TOLERANCE:
                    rel_scored = rel_obs
                    if minor is not None and minor[i] and rel_obs > pred_rel[i]:
                        # TOF: an excess up to the line's allowance (the M+1: the run's ceiling at its height)
                        # costs nothing -- it is scored at its prediction -- and one beyond it is scored on the
                        # excess over the allowance only, never charged more than the line absent (`floor`):
                        # past the ratio test the same line is an over-tall miss, and a line reading higher
                        # must not score better than one reading at the model's typical excess
                        allow = judge.allowance(pmz, pred_mz[0], labels[i], pred_rel[i], obs_h[0])
                        if rel_obs <= pred_rel[i] * allow:
                            rel_scored = pred_rel[i]
                        else:
                            rel_scored = rel_obs / allow
                            floor.append(i)
                    obs_int[i] = rel_scored * base_int
                    obs_h[i] = hts[k]
                    obs_mz[i] = mzs[k]
                    obs_ppm[i] = line_ppm
                    obs_int_err[i] = ierr
                    obs_snr[i] = line_snr
                    matched_pid[i] = pids[k]
                    if line_off is not None:
                        line_off[i] = offs[k]
                elif minor is not None and minor[i]:
                    quiet[i] = judge.verdict(pmz, pred_mz[0], labels[i], pred_rel[i], obs_h[0],
                                               float(rel_obs)) == "neutral"

            if base_int is None:  # M0 not detected -> not a candidate at all
                continue
            if centre is not None:
                line_centre = MC.centre_array(centre.a, centre.b, pred_mz,
                                              centre.mz_lo, centre.mz_hi)
            else:
                line_centre = scoring.mu_ppm
            if line_off is not None and np.any(line_off):
                # the edge carry: each matched line outside the model's scope is judged at
                # the centre plus the model's correction at its nearer end
                line_centre = line_centre + line_off
            mass_err = obs_ppm - line_centre
            pred_scored = pred_rel
            if minor is not None:
                # TOF: a minor line's centroid never feeds the mass term; a neutral line leaves the score
                mass_err = np.where(minor, 0.0, mass_err)
                if quiet.any():
                    pred_scored = np.where(quiet, 0.0, pred_rel)
            # the TOF error model's per-line width (a float -- the call as before -- without one); on a TOF
            # with the minor-line record it acts on the lines whose mass term is still read (M0, heavy lines)
            line_sig = (TE.line_sigma(scoring.sigma_ppm, tof_error, pred_mz, obs_snr)
                        if tof_error else scoring.sigma_ppm)
            score = _v2(mass_err, obs_int, line_sig, pred_scored, None)
            for i in floor:
                # TOF: the excess beyond the allowance costs at most what the line absent would: the score
                # with it unmatched, judged by the score's own detectability gate (its mass term is 0 either
                # way); the better reading stands and the row reports it. Always on the base's weights: the two
                # optional readings below act on the final matching and never change which peak a line holds
                held = obs_int[i]
                obs_int[i] = 0.0
                absent = _v2(mass_err, obs_int, line_sig, pred_scored, None)
                if absent > score:
                    score = absent
                    matched_pid[i] = None
                    obs_int_err[i] = 0.0
                else:
                    obs_int[i] = held
            pred_base = pred_scored
            # (b): the reagent's own heavy-halogen line, on the final matching (after the floor decisions above;
            # a peak a floor decision un-matched is an unmatched peak here). Examined: a line i > 0 with no
            # matched peak whose label (or, merged, one of whose members) is X's heavy isotope alone, X a halogen
            # the adduct supplies and the neutral lacks; its share = that member's natural share of the members'
            # summed natural share (1.0 unmerged), recorded on every examined line. Left out of the score (share
            # 0: no weight, as a line below noise) only when that share is >= REAGENT_LINE_MERGED_SHARE_MIN, the
            # fit charges the line today, and a picked peak no line of this envelope matched -- one in the line's
            # own window that failed the ratio test included -- lies within 1 FWHM and is at least the line's
            # predicted height
            rl_out = rl_pid = rl_share = None
            if rl_fwhm is not None:
                rl_out = np.zeros(pred_mz.size, bool)
                rl_pid = [None] * pred_mz.size
                rl_share = np.full(pred_mz.size, np.nan)
                used = {p for p in matched_pid if p is not None}
                for x in reagent_only_halogens(neutral, im):
                    heavy = REAGENT_HEAVY_LABEL[x]
                    for i in range(1, pred_mz.size):
                        if matched_pid[i] is not None:
                            continue
                        if m_groups is None:
                            if str(labels[i]) != heavy:
                                continue
                            share = 1.0
                        else:
                            g = m_groups[i]
                            hit = [j for j in g if m_labels[j] == heavy]
                            if not hit:
                                continue
                            gr = np.array([m_rel[j] for j in g], dtype=float)
                            tot = float(np.where(np.isfinite(gr) & (gr > 0), gr, 0.0).sum())
                            xr = float(m_rel[hit[0]])
                            share = xr / tot if (tot > 0 and np.isfinite(xr) and xr > 0) else 0.0
                        rl_share[i] = share if np.isnan(rl_share[i]) else max(float(rl_share[i]), share)
                        if (rl_out[i] or share < REAGENT_LINE_MERGED_SHARE_MIN
                                or not base_charges_absent(pred_base[i], obs_snr[0], k_detect=DETECT_SNR_K)):
                            continue
                        reach = REAGENT_LINE_FWHM * float(rl_fwhm(pred_mz[i]))
                        need = REAGENT_LINE_HEIGHT * float(pred_rel[i]) * float(obs_h[0])
                        a = np.searchsorted(mzs, pred_mz[i] - reach, "left")
                        b = np.searchsorted(mzs, pred_mz[i] + reach, "right")
                        best = None
                        for k in range(a, b):
                            if pids[k] in used or not (np.isfinite(hts[k]) and hts[k] >= need):
                                continue
                            if best is None or hts[k] > hts[best]:
                                best = k
                        if best is not None:
                            pred_scored = np.array(pred_scored, dtype=float, copy=True)
                            pred_scored[i] = 0.0
                            rl_out[i] = True
                            rl_pid[i] = pids[best]
            # (a): each line's detection probability at its natural share x the M0's S/N (applied by the fit's
            # weight only on the lines it charges as absent in the final matching)
            fac = None
            pdet_used = None
            if pdet is not None:
                s0 = obs_snr[0]
                s_nat = nat * s0 if (np.isfinite(s0) and s0 > 0) else np.full(pred_mz.size, np.nan)
                fac = np.asarray(detection_probability(s_nat, *pdet), dtype=float)
            if fac is not None or pred_scored is not pred_base:
                # the final ion score: the fit on the base's final matching, with (a) / (b) applied
                score = _v2(mass_err, obs_int, line_sig, pred_scored, fac)
            # the isotope pattern alone: every matched line at the centre (the same matching and readings)
            score_massfree = _v2(np.zeros_like(obs_ppm), obs_int, scoring.sigma_ppm, pred_scored, fac)
            if fac is not None:
                # the p_det each line the fit charged as absent took (NaN on every other line)
                ch = charged_absent(obs_int, mass_err, obs_snr, pred_scored, k_detect=DETECT_SNR_K)
                pdet_used = np.where(ch, fac, np.nan)
            cat = _category(score)

            for i, label in enumerate(labels):
                matched = matched_pid[i] is not None
                rows.append(
                    {
                        "compound_formula": neutral,
                        "compound_score": score,
                        "compound_category": cat,
                        "ion_formula": ion,
                        "ion_score": score,
                        "ion_score_massfree": score_massfree,
                        "ion_category": cat,
                        "mechanism_id": im.mascope_notation,
                        "isotope_formula": ion if label == "M0" else f"[{label}]{ion}",
                        "iso_label": label,
                        "is_base": (i == 0),
                        "theo_mz": float(pred_mz[i]),
                        "rel_abundance": float(pred_rel[i]),
                        "iso_score": score if matched else None,
                        "iso_category": cat if matched else None,
                        "sample_peak_id": matched_pid[i],
                        "sample_peak_mz": float(obs_mz[i]) if matched else None,
                        "sample_peak_intensity": float(obs_h[i]) if matched else None,
                        "ppm_error": float(obs_ppm[i]) if matched else None,
                        "abundance_error": float(obs_int_err[i])
                        if matched and i > 0
                        else None,
                        **({"sample_peak_snr": (float(obs_snr[i]) if matched else None)}
                           if tof_error else {}),
                        **({"iso_merged_labels": ("|".join(str(x) for x in members[i])
                                                  if members is not None and len(members[i]) > 1 else None)}
                           if merge_fwhm is not None else {}),
                        **({"iso_pdet_weight": float(pdet_used[i])} if pdet_used is not None
                           else ({"iso_pdet_weight": float("nan")} if pdet is not None else {})),
                        **({"iso_reagent_line_left_out": bool(rl_out[i]), "iso_reagent_line_peak_id": rl_pid[i],
                            "iso_reagent_line_share": float(rl_share[i])}
                           if rl_out is not None else {}),
                    }
                )

    return pd.DataFrame(rows)
