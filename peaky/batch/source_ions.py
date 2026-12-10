"""The reagent-side ions a batch shows beside its reagent's water ladder: source ions, and the isotope lines of
every reagent row.

`batch.reagent_water` measures the reagent's hydrated cores (NO3-.(H2O)n, Br-.(H2O)n ...) and stamps the passing
rungs as reagent rows. Two kinds of reagent-side line stayed unexplained on four field nitrate / bromide TOF batches,
together the brightest unexplained peaks of each:

  * source ions  -- the ion source's own anions, in every negative-mode spectrum whatever the reagent: O2-.,
                    O2-.(H2O), O3-., CO3-. and HCO3- (`ReagentProfile.source_ions`), and H2CO3.NO3- where nitrate
                    is in the inlet. None is a molecule of the sample: CO3-. is an ion-molecule product of O3-. / O2-.
                    with CO2, HCO3- of CO3-. with water, not ambient carbonic acid. On a bromide batch that carries
                    the nitrate reagent over (`cfg.carried_channels`), HNO3.NO3- joins them: the carried reagent's
                    own dimer, which no pass reads (the carried readings exclude the reagent's own neutrals);
  * isotope lines -- the M+1 (15N / 17O / 2H / 13C, one blended line at TOF resolution) and M+2 (18O) lines of
                    every stamped reagent row: NO3-.H2O alone puts 0.4 + 0.7 cps there on a nitrate TOF.

A source ion passes the reagent-water presence test in an acquisition segment: present in >= MIN_PRESENCE of the
segment's spectra and >= DECOY_X x its decoys (on a TOF-class width model the mean presence at +-TOF_DECOY_FWHM line
widths). Its window on a TOF is SOURCE_TOF_FWHM x FWHM(m), not the stamping window: the smallest ions sit below the
calibrated span (m/z ~100), where a bromide TOF read HCO3- / CO3-. 30-45 ppm off; the decoys bound the chance hit.
An isotope line passes where the line is present in >= MIN_PRESENCE of the spectra that hold its parent and its median
height ratio to the parent lies within ISO_RATIO_X of the natural one. Both become stamp rows (`stamp_rows`): a source
ion a reagent row with its ion formula, an isotope line an iso_child row carrying the parent's ion formula. Nothing
here tiers, levels or removes a row of the merged ledger.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from peaky.batch import reagent_water as RW
from peaky.chem import chemistry as C

__version__ = "0.1.0"

#: names of the source ions (ion compositions, the anion's atoms)
NAMES = {"O2": "O2-.", "H2O3": "O2-.(H2O)", "O3": "O3-.", "CO3": "CO3-.", "HCO3": "HCO3-",
         "H2CNO6": "H2CO3.NO3-", "HN2O6": "HNO3.NO3- (carried over)"}
#: the carried-over nitrate's own ions on a reagent without a nitrate channel (with `cfg.carried_channels`)
CARRIED_NITRATE = ("HN2O6", "H2CNO6")
#: the carried nitrate's water cores (reagent_water.measure: the ladder test, the dimer core as a reagent row)
CARRIED_WATER_CORES = ("NO3", "HN2O6", "H2N3O9")
SOURCE_TOF_FWHM = 0.5
ISO_RATIO_X = 2.0
#: natural abundance of the heavy isotope per atom, and its mass shift
_HEAVY = {"N": (0.003680, 0.99703489), "O": (0.000380, 1.00421708), "H": (0.000115, 1.00627675),
          "C": (0.010700, 1.00335484)}
_O18 = (0.002050, 2.00424578)
COLUMNS = ("ion", "name", "kind", "line", "parent_mz", "mz", "mz_obs", "presence", "decoy_presence", "ratio",
           "ratio_expected", "segments")


def _sorted(ts):
    """{spectrum: heights} and {spectrum: m/z}, both in m/z order."""
    frame = ts[["sample_item_id", "mz", "height"]].dropna().sort_values(["sample_item_id", "mz"])
    hs, ms = {}, {}
    for sid, g in frame.groupby("sample_item_id", sort=False):
        ms[sid] = g["mz"].to_numpy(dtype=float)
        hs[sid] = g["height"].to_numpy(dtype=float)
    return hs, ms


def _window_ppm(m: float, tol_ppm: float, fwhm) -> float:
    return float(tol_ppm) if fwhm is None else max(float(tol_ppm), SOURCE_TOF_FWHM * float(fwhm(m)) / m * 1e6)


def detect(ts: pd.DataFrame | None, ions, *, tol_ppm: float, resolution=None, polarity: str = "-") -> pd.DataFrame:
    """The source ions (`ions`: compositions) that pass the presence test in some segment -> rows of COLUMNS."""
    if not ions or ts is None or not len(ts) or polarity == "+":
        return pd.DataFrame(columns=COLUMNS)
    fwhm = RW.tof_fwhm(resolution)
    seg = RW.segments(ts)
    _, sorted_mz = _sorted(ts)
    by_seg = {s: list(seg.index[seg == s]) for s in sorted(seg.unique())}
    rows = []
    for comp in dict.fromkeys(ions):
        m = C.neutral_mass(comp) + C.M_E
        tol = _window_ppm(m, tol_ppm, fwhm)
        if fwhm is None:
            offsets, pool = RW.DECOY_OFFSETS_DA, np.max
        else:
            w = float(fwhm(m))
            offsets, pool = tuple(sgn * k * w for k in RW.TOF_DECOY_FWHM for sgn in (-1.0, 1.0)), np.mean
        hit = []
        for s, sids in by_seg.items():
            pres, mzs = RW._presence(sorted_mz, sids, np.array([m]), tol)
            dec = float(pool([RW._presence(sorted_mz, sids, np.array([m + o]), tol)[0][0] for o in offsets]))
            if pres[0] >= RW.MIN_PRESENCE and pres[0] >= RW.DECOY_X * max(dec, RW.DECOY_FLOOR):
                hit.append((s, float(pres[0]), dec, mzs[0]))
        if hit:
            obs = [x for _, _, _, z in hit for x in z]
            rows.append(dict(ion=comp + "-", name=NAMES.get(comp, comp), kind="source", line="M", parent_mz=np.nan,
                             mz=m, mz_obs=float(np.median(obs)), presence=max(p for _, p, _, _ in hit),
                             decoy_presence=max(d for _, _, d, _ in hit), ratio=np.nan, ratio_expected=np.nan,
                             segments=";".join(str(s) for s, *_ in hit)))
    return pd.DataFrame(rows, columns=COLUMNS)


def iso_shifts(composition: str) -> list:
    """The heavy lines of a reagent-side ion: [(label, natural ratio to the parent, mass shift)] -- the M+1 blend
    of 15N / 17O / 2H / 13C as one line (abundance-weighted shift) and the M+2 18O line (not on a halogen ion, where
    it is one TOF line with the 81Br / 37Cl twin, a reagent row of its own)."""
    cnt = C.parse_formula(composition)
    parts = [(cnt.get(el, 0) * a, d, el) for el, (a, d) in _HEAVY.items() if cnt.get(el, 0)]
    out = []
    if parts:
        r = sum(p for p, _, _ in parts)
        out.append(("M+1 (" + "/".join(el for _, _, el in parts) + ")", r, sum(p * d for p, d, _ in parts) / r))
    if cnt.get("O", 0) and not (cnt.get("Br", 0) or cnt.get("Cl", 0)):
        out.append(("M+2 (18O)", cnt["O"] * _O18[0], _O18[1]))
    return out


def iso_lines(ts: pd.DataFrame | None, parents: pd.DataFrame, *, tol_ppm: float, resolution=None) -> pd.DataFrame:
    """The isotope lines of the stamped reagent rows `parents` (columns ion_formula, mz, mz_obs) that the batch
    shows at their natural ratio -> rows of COLUMNS (kind 'iso')."""
    if ts is None or not len(ts) or parents is None or not len(parents):
        return pd.DataFrame(columns=COLUMNS)
    fwhm = RW.tof_fwhm(resolution)
    peaks, sorted_mz = _sorted(ts)
    sids = list(peaks)
    rows = []
    parents = parents.assign(_k=pd.to_numeric(parents["mz"]).round(3)).drop_duplicates(["ion_formula", "_k"])
    for p in parents.itertuples(index=False):
        comp = str(p.ion_formula).rstrip("-+")
        if not comp or comp == "nan":
            continue
        pm = float(p.mz_obs) if pd.notna(getattr(p, "mz_obs", np.nan)) else float(p.mz)
        ptol = _window_ppm(pm, tol_ppm, fwhm)
        for label, ratio, shift in iso_shifts(comp):
            m = pm + shift
            tol = _window_ppm(m, tol_ppm, fwhm)
            held, both, rs, obs = 0, 0, [], []
            for sid in sids:
                mz = sorted_mz[sid]
                if not len(mz):
                    continue
                hp = _height_near(peaks[sid], mz, pm, ptol)
                if hp is None or hp <= 0:
                    continue
                held += 1
                hl = _height_near(peaks[sid], mz, m, tol, want_mz=True)
                if hl is not None:
                    both += 1
                    rs.append(hl[0] / hp)
                    obs.append(hl[1])
            if held < RW.TOF_COVARY_MIN_SPECTRA or both / held < RW.MIN_PRESENCE:
                continue
            q = float(np.median(rs))
            if ratio / ISO_RATIO_X <= q <= ratio * ISO_RATIO_X:
                rows.append(dict(ion=str(p.ion_formula), name=str(p.ion_formula), kind="iso", line=label,
                                 parent_mz=pm, mz=m, mz_obs=float(np.median(obs)), presence=both / held,
                                 decoy_presence=np.nan, ratio=q, ratio_expected=ratio, segments=""))
    return pd.DataFrame(rows, columns=COLUMNS)


def _height_near(h: np.ndarray, mz: np.ndarray, target: float, tol_ppm: float, want_mz: bool = False):
    j = int(np.clip(np.searchsorted(mz, target), 1, len(mz) - 1)) if len(mz) > 1 else 0
    k = min((i for i in (j - 1, j) if 0 <= i < len(mz)), key=lambda i: abs(mz[i] - target))
    if abs(mz[k] - target) > target * tol_ppm * 1e-6:
        return None
    return (float(h[k]), float(mz[k])) if want_mz else float(h[k])


def stamp_rows(found: pd.DataFrame) -> pd.DataFrame:
    """Source ions as reagent rows and isotope lines as iso_child rows (the parent's ion formula) for the batch
    stamp (`timeseries.stamping_frame` aux rows), at the observed median m/z."""
    cols = ["mz", "role", "ion_formula", "iso_label", "neutral_formula", "adduct"]
    if found is None or not len(found):
        return pd.DataFrame(columns=cols)
    iso = found["kind"].astype(str) == "iso"
    return pd.DataFrame({"mz": pd.to_numeric(found["mz_obs"]).fillna(pd.to_numeric(found["mz"])).to_numpy(),
                         "role": np.where(iso, "iso_child", "reagent"),
                         "ion_formula": found["ion"].to_numpy(),
                         "iso_label": np.where(iso, found["line"].astype(str), None),
                         "neutral_formula": None, "adduct": None}, columns=cols)


def measure(ts, profile, *, tol_ppm: float, resolution=None, carried: bool = False, reagent_rows=None,
            log=print) -> dict:
    """{found, summary}: the profile's source ions (+ the carried nitrate's on a carry-over batch) and the isotope
    lines of `reagent_rows` (the passing reagent-water rows, columns ion_formula / mz / mz_obs) plus the source
    ions found here."""
    pol = getattr(profile, "polarity", "-") or "-"
    ions = tuple(getattr(profile, "source_ions", None) or ()) + (CARRIED_NITRATE if carried else ())
    src = detect(ts, ions, tol_ppm=tol_ppm, resolution=resolution, polarity=pol)
    par = [df[["ion_formula", "mz", "mz_obs"]] for df in (reagent_rows,) if df is not None and len(df)]
    if len(src):
        par.append(pd.DataFrame({"ion_formula": src["ion"], "mz": src["mz"], "mz_obs": src["mz_obs"]}))
    iso = iso_lines(ts, pd.concat(par, ignore_index=True), tol_ppm=tol_ppm, resolution=resolution) if par \
        else pd.DataFrame(columns=COLUMNS)
    found = pd.concat([d for d in (src, iso) if len(d)], ignore_index=True) if len(src) or len(iso) \
        else pd.DataFrame(columns=COLUMNS)
    summary = {"version": __version__, "carried": bool(carried), "declared": list(ions),
               "source_ions": [f"{n} ({p:.2f})" for n, p in zip(src["name"], src["presence"])],
               "n_iso_lines": int(len(iso))}
    if ions or len(iso):
        log(f"[source-ions] {len(src)} of {len(ions)} source ion(s) present"
            + (f": {', '.join(src['name'])}" if len(src) else "")
            + f"; {len(iso)} isotope line(s) of the reagent rows")
    return {"found": found, "summary": summary}
