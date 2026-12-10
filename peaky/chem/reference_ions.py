"""Reference ions -- the external mass yardstick for `peaky mass-qc`.

A reference ion is a (neutral, channel) pair whose FORMULA is certain, so its
theoretical m/z can be used to measure a batch's mass axis instead of the
engine's own output. Pass-1 self-calibration fits the Assigned backbone, which
is circular: an axis 30 ppm wrong yields a self-consistent calibration and a
batch of confident, wrong formulas, and nothing in the run log says the axis
moved. Probing formula-certain ions breaks the circle.

Tables:

  NO3       the nitrate-mode core: 30 ions present in every nitrate-CIMS
            dataset probed while building the list (six instruments, three
            sites, TOF and Orbitrap), shipped as data/reference_ions/nitrate.csv
            with a grade (A / A- / B-TOF ...), an anchor flag (the 11 purest,
            the ones a calibration should rest on) and a blend flag.
  NO3_15N   the same chemistry with the cluster channel on the heavy reagent.
  Br        a PROVISIONAL bromide list: the reagent ladder plus the small acids
            a Br- source always sees. The nitrate list was earned by probing
            seven datasets; this one has not been, so mass-qc validates every
            entry against the batch it is given and reports which qualified.
  PAm       a PROVISIONAL propylamine-CIMS list (positive mode, protonated
            n-propylamine): the reagent ion C3H10N+ and its proton-bound dimer,
            two hydrocarbon cations of the reagent (C3H5+, C3H7+), protonated
            dipropylamine and the C3H8N2O cluster C6H18N3O+ (m/z 148.144, the only
            always-present ion above m/z 140). Probed on one 9-day TOF batch
            (1262 spectra, R ~2800 at m/z 200): all six in >= 85 % of the spectra,
            trace sigma <= 3.3 ppm. NH4+ and H3O+ are always present too but are
            left out: below m/z 40 the axis curves (day medians NH4+ -54 to -42 ppm,
            H3O+ -46 to -28 ppm, where the six read +-13 ppm), and neither the
            reference axis's constant / hinge nor any one smooth form follows that
            end without losing the rest (leave-one-out over the eight: constant
            21.2, line 14.2, tof2 7.9, tof3 8.5 ppm). The fitted constant (+1.18 ppm)
            is the reagent ion C3H10N+'s own offset: the fit's 1/sigma^2-weighted
            median lands on its lowest-sigma ion; the six's unweighted median is
            about -2.7 ppm, their standard deviation about 8.3 ppm (docs/MASS_AXIS.md).

Masses go through `chem.ion_mz`, so the 15N-reagent variant is a parameter and
not a second table. Every Br adduct comes with its 81Br twin (+1.9979521 Da at
~0.97 of its height): the two sit on the same axis, so their disagreement is a
free internal check that the position is one clean ion.

The CSV carries no site, campaign or instrument name: it is generic nitrate-CIMS
chemistry, and the repository is public.
"""
from __future__ import annotations

import pandas as pd

from peaky.chem import chemistry as C
from peaky.paths import pkg_data

__version__ = "0.2.0"  # + the provisional propylamine (PAm) table
__all__ = ["nitrate", "bromide", "propylamine", "get", "available", "ion_mz", "COLUMNS", "EXTRA_ENV", "extra"]

#: A run may add formula-certain references of its own chemistry (a chamber's known precursor products, a
#: calibrant it fed) without touching the shipped tables: a CSV path (or several, ';'-joined) in this variable,
#: columns neutral, channel, identity, grade, anchor, blend_flag and optionally reagent (a table key; empty =
#: every reagent). `peaky batch --reference-ions` sets it; spawned workers inherit it.
EXTRA_ENV = "PEAKY_REFERENCE_IONS"

COLUMNS = ["reagent", "neutral", "channel", "identity", "grade", "anchor", "blend_flag",
           "mz", "iso", "twin_key"]

_M_81BR = 80.9162897                      # AME2020
_D_81BR = _M_81BR - C.M["Br"]             # +1.9979521 Da
# heavy-bromine channels: peaky's ADDUCT_SHIFTS carries the 79Br adduct only
EXTRA_SHIFTS = {
    "[M+81Br]-": _M_81BR + C.M_E,
    "[M+81Br-H]-": _M_81BR - C.M["H"] + C.M_E,
}


def ion_mz(neutral: str, channel: str) -> float:
    """m/z of `neutral` on `channel`, including the heavy-bromine channels."""
    if channel in EXTRA_SHIFTS:
        return C.neutral_mass(neutral) + EXTRA_SHIFTS[channel]
    return C.ion_mz(neutral, channel)


def _finish(t: pd.DataFrame, reagent: str) -> pd.DataFrame:
    t = t.copy()
    t["reagent"] = reagent
    for c in ("anchor", "blend_flag"):
        t[c] = t[c].map(lambda v: str(v).strip().lower() in ("true", "1", "yes")) \
            if t[c].dtype == object else t[c].astype(bool)
    t["iso"] = t.get("iso", pd.Series("", index=t.index)).fillna("")
    if "twin_key" not in t.columns:
        t["twin_key"] = t["neutral"] + "|" + t["channel"]
    return (t[COLUMNS].sort_values(["mz", "channel"], kind="mergesort")
            .reset_index(drop=True))


def nitrate(label_15n: bool = False) -> pd.DataFrame:
    """The nitrate-mode core. `label_15n` puts the cluster channel on the heavy
    reagent ([M+^NO3]-, +0.99703 Da); [M-H]- is reagent-independent."""
    t = pd.read_csv(pkg_data("reference_ions", "nitrate.csv"))
    if label_15n:
        t["channel"] = t["channel"].replace({"[M+NO3]-": "[M+^NO3]-"})
    t["mz"] = [ion_mz(n, c) for n, c in zip(t["neutral"], t["channel"])]
    return _finish(t, "NO3_15N" if label_15n else "NO3")


# neutral, channel, identity, grade, anchor -- the reagent ladder first (Br- IS
# the [M-H]- ion of HBr, Br-.H2O of HBr.H2O and HBr.Br- of (HBr)2, so the ladder
# needs no special case, only honesty about which neutral each ion is the
# conjugate base of), then the small acids. `anchor` is a PRIOR here, confirmed
# or withdrawn by mass-qc on the batch.
_BR = [
    ("HBr",     "[M-H]-",  "Br- reagent ion (79Br)",       "A", True),
    ("H3BrO",   "[M-H]-",  "Br-.H2O (79Br)",               "A", True),
    ("H2Br2",   "[M-H]-",  "HBr.Br- (79Br2)",              "A", True),
    ("HNO3",    "[M+Br]-", "nitric acid . Br-",            "A", True),
    ("HNO2",    "[M+Br]-", "nitrous acid . Br-",           "B", False),
    ("CH2O2",   "[M+Br]-", "formic acid . Br-",            "A", True),
    ("C2H4O2",  "[M+Br]-", "acetic acid . Br-",            "A", True),
    ("C2H2O4",  "[M+Br]-", "oxalic acid . Br-",            "A", True),
    ("C3H4O4",  "[M+Br]-", "malonic acid . Br-",           "B", False),
    ("C4H6O4",  "[M+Br]-", "succinic acid . Br-",          "B", False),
    ("C2HF3O2", "[M-H]-",  "trifluoroacetic acid [M-H]-",  "A", True),
    ("C2HF3O2", "[M+Br]-", "trifluoroacetic acid . Br-",   "A", True),
    ("HNO3",    "[M-H]-",  "nitrate NO3-",                 "B", False),
]


def bromide() -> pd.DataFrame:
    """Provisional Br- reference ions, each Br adduct with its 81Br twin (same
    `twin_key`, iso '81Br'), plus the heavy twins of the reagent ladder."""
    rows = []
    for neutral, ch, ident, grade, anch in _BR:
        key = f"{neutral}|{ch}"
        rows.append(dict(neutral=neutral, channel=ch, identity=ident, grade=grade,
                         anchor=anch, blend_flag=False, mz=ion_mz(neutral, ch),
                         iso="", twin_key=key))
        if ch == "[M+Br]-":
            rows.append(dict(neutral=neutral, channel="[M+81Br]-",
                             identity=ident.replace("Br-", "81Br-"), grade=grade,
                             anchor=False, blend_flag=False,
                             mz=ion_mz(neutral, "[M+81Br]-"), iso="81Br", twin_key=key))
    for ident, base, n81 in (("81Br- reagent ion", "HBr", 1),
                             ("81Br-.H2O", "H3BrO", 1),
                             ("HBr.81Br- / H81Br.Br-", "H2Br2", 1),
                             ("H81Br.81Br-", "H2Br2", 2)):
        rows.append(dict(neutral=base, channel=f"[M-H]-(+{n81}x81Br)", identity=ident,
                         grade="A", anchor=False, blend_flag=False,
                         mz=C.ion_mz(base, "[M-H]-") + n81 * _D_81BR, iso="81Br",
                         twin_key=f"{base}|[M-H]-" if n81 == 1 else f"{base}|[M-H]-(2x81Br)"))
    return _finish(pd.DataFrame(rows), "Br")


# neutral, channel, identity, grade, anchor -- positive mode, protonated n-propylamine. The reagent ion and its
# dimer are the server's own calibrants (+1 / +4 ppm, the cleanest traces of the batch), so unlike the nitrate and
# bromide reagent ions they are offered to the TOF axis (tofaxis.REAGENT_IONS does not list them; the bright-ion gate
# still applies per batch). With the lowest trace sigma the reagent ion carries about half the fit's 1/sigma^2
# weight, so the fitted constant (+1.18 ppm on the batch probed) IS its own offset, not a consensus of the six (their
# unweighted median about -2.7 ppm, standard deviation about 8.3 ppm; leave-one-out over the six: constant 9.1,
# line 6.2, tof2 6.8, tof3 9.4 ppm). C3H7+ and C6H16N+ sit beside oxygenated cations a TOF does not fully resolve
# (C2H3O+ 43.018, C5H12NO+ 102.091) and C6H18N3O+ drifted from about +21 to +3 ppm (day medians; +18 on the last,
# partial day): grade B, no anchor.
_PAM = [
    ("C3H4",    "[M+H]+",       "C3H5+ (reagent hydrocarbon cation)",  "A", True),
    ("C3H6",    "[M+H]+",       "C3H7+ (reagent hydrocarbon cation)",  "B", False),
    ("C3H9N",   "[M+H]+",       "C3H10N+ reagent ion",                 "A", True),
    ("C6H15N",  "[M+H]+",       "dipropylamine H+ (C6H16N+)",          "B", False),
    ("C3H9N",   "[M+C3H7NH3]+", "(C3H9N)2H+ reagent dimer",            "A", True),
    ("C3H8N2O", "[M+C3H7NH3]+", "C3H8N2O . C3H10N+ (C6H18N3O+)",       "B", False),
]


def propylamine() -> pd.DataFrame:
    """Provisional propylamine-CIMS (PAm) reference ions, positive mode (module docstring)."""
    rows = [dict(neutral=n, channel=ch, identity=ident, grade=grade, anchor=anch, blend_flag=False,
                 mz=ion_mz(n, ch), iso="", twin_key=f"{n}|{ch}") for n, ch, ident, grade, anch in _PAM]
    return _finish(pd.DataFrame(rows), "PAm")


_ALIASES = {
    "no3": "NO3", "nitrate": "NO3", "no3-": "NO3", "nitrate-cims": "NO3",
    "no3_15n": "NO3_15N", "15no3": "NO3_15N", "15no3-": "NO3_15N", "^no3": "NO3_15N",
    "no3-15n": "NO3_15N", "[15n]o3-": "NO3_15N",
    "br": "Br", "bromide": "Br", "br-": "Br", "br-cims": "Br",
    # the PAm profile's name and aliases (chem.profiles)
    "pam": "PAm", "pam+": "PAm", "propylamine": "PAm", "n-propylamine": "PAm", "propylaminium": "PAm",
    "propylamine-cims": "PAm",
}


def available() -> list[str]:
    return ["NO3", "NO3_15N", "Br", "PAm"]


def _one(key: str | None) -> pd.DataFrame | None:
    if key == "NO3":
        return nitrate()
    if key == "NO3_15N":
        return nitrate(label_15n=True)
    if key == "Br":
        return bromide()
    if key == "PAm":
        return propylamine()
    return None


def extra(key: str) -> pd.DataFrame | None:
    """The run's extra references (`EXTRA_ENV`) that apply to table `key`, finished like a shipped table, or None."""
    import os
    raw = os.environ.get(EXTRA_ENV, "").strip()
    if not raw:
        return None
    frames = []
    for path in [p.strip() for p in raw.split(";") if p.strip()]:
        t = pd.read_csv(path)
        missing = {"neutral", "channel", "identity", "grade", "anchor", "blend_flag"} - set(t.columns)
        if missing:
            raise ValueError(f"{EXTRA_ENV} file {path!r} lacks column(s) {sorted(missing)}")
        if "reagent" in t.columns:
            want = t["reagent"].fillna("").astype(str).str.strip()
            t = t[(want == "") | (want.map(lambda v: _ALIASES.get(v.lower(), v)) == key)]
        frames.append(t.drop(columns=[c for c in ("reagent",) if c in t.columns]))
    t = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not len(t):
        return None
    if key == "NO3_15N":
        t["channel"] = t["channel"].replace({"[M+NO3]-": "[M+^NO3]-"})
    t["mz"] = [ion_mz(n, c) for n, c in zip(t["neutral"], t["channel"])]
    return _finish(t, key)


def get(reagent: str) -> pd.DataFrame:
    """The reference table for a reagent name or alias.

    A '+'-joined combination -- how `profiles.compose` names a mixed inlet, e.g.
    'Br+NO3' -- returns the UNION of its parts. A module running two reagents
    really does carry both channels' formula-certain ions, and a name that
    matches neither table left the mass axis with no calibrants at all: the
    TOF batches that most need the wave were the ones silently skipping it.

    KeyError when no part is known."""
    raw = (reagent or "").strip()
    parts = [p.strip() for p in raw.split("+") if p.strip()] if "+" in raw else [raw]
    keys = [_ALIASES.get(p.lower()) for p in parts]
    tables = [t for t in (_one(k) for k in keys) if t is not None]
    if not tables:
        raise KeyError(f"no reference-ion table for {reagent!r}; available: {available()}")
    # the run's own references join the table they belong to (EXTRA_ENV); a shipped row wins a tie
    tables += [t for t in (extra(k) for k in keys if k) if t is not None]
    if len(tables) == 1:
        return tables[0]
    out = pd.concat(tables, ignore_index=True)
    # One ion, one row. The same species can be certain in both tables (HNO3
    # [M-H]- is an anchor for nitrate and a B-grade bystander for bromide), and
    # the stronger grading is the one to keep. Dedup on the ION, not the twin
    # key -- that key deliberately groups a 79/81Br pair, which must both stay.
    out["iso"] = out["iso"].fillna("")
    out = out.sort_values(["grade", "anchor"], ascending=[True, False])
    out = out.drop_duplicates(subset=["neutral", "channel", "iso"], keep="first")
    return out.sort_values("mz").reset_index(drop=True)
