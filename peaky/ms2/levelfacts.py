"""The MS2 facts the evidence scale reads (docs/EVIDENCE_LEVELS.md, "MS2 on the scale").

Pure: no Mascope, no I/O. It reads what `analyze` already wrote for one run -- the readings, the fragments' calls, the
binding classes and the arbitration -- and says, per window TARGET ion with an ion form, three things the level of
its (neutral, adduct) pair may use (`peaky.assignment.levels.ms2`):

  * the ION (MS2 may establish the ion): the ion is the SUPPORTED rival of its window's
    arbitration (`arbitrate`: against every other rival, its products beat theirs and its own decoys) -- the rivals
    it beat are named (`beaten_rivals`). No arbitration, no MS2 ion: nothing else in the module tests an ion against
    an alternative formula.
  * the SPLIT (MS2 may establish the split): the reagent's RELEASE -- the reagent ion, the reagent neutral's loss
    and that loss with small losses (`channels.REAGENT_CHANNELS`) hold at least `RELEASE_SHARE_MIN` of the ion's own
    attributed products, on an ion that fragments at all (`frag` >= `channels.FRAG_MIN`), whose form adds a reagent
    group and whose binding class reads 'adduct' (`channels.classify`: it falls to half by `channels.COVALENT_ECM`; a
    covalent ion that releases the reagent's neutral only past it -- a protonated primary amide losing NH3, the
    ammonium adduct's formula twin -- is no release). The scale lists MS2 release of the reagent ion among the 4a
    facts, beside the 15N label.
  * a CLASS LOSS: a product at the precursor less a neutral loss L, attributed to the target alone
    (`fragments.call` = the ion), gives 3b only for a (loss, ion form) pair in `LOSS_PAIRS` -- the pairs a 2026
    chamber campaign's MS2 mass-shift decoy test passed (-CO2 from [M-H]- 57-992x; -H2O2 on [M+NH4]+ 50-101x)
    -- AND only where the same test, run on THIS run's spectra (`loss_decoys`), passes again. Any other pair
    gives nothing: no decoy test exists for it (-NH3, -H2O, -C2H2O as class losses), or it failed (-H2O2 on nitrate
    O-lo 1.0x, O-hi 5.3x; on UrH+ 4.6-10x). An ADDUCT loss (the ion form's reagent neutral: -NH3 off [M+NH4]+) never
    counts, whatever the list. The row names the loss ('-CO2 from [M-H]-'). Mass specificity is not class
    specificity: no class name is written.

No fact here is a library match, a diagnostic set that leaves one structure, or a class from a list: the module
emits no 2a, 2b or 3a (no grade 3a for now; 2a / 2b need a library module and a diagnostic rule that do not
exist yet).

The decoy test (`loss_decoys`, ported from an earlier loss-decoy script): for every spectrum and window ion read as
its precursor at rank 1 whose form is the pair's, is there a peak at precursor - L (within max(tol_ppm * m, tol_mda))
-- and, on average over the shifts d of `arbitrate.DECOY_SHIFTS_MDA`, at precursor - (L + d)? The pair passes with at
least `LOSS_DECOY_HITS_MIN` real hits and a real share at least `LOSS_DECOY_RATIO_MIN` times the decoys' (the decoy
share floored at half a decoy hit). On that campaign's first-round runs the two pairs passed at >= 50x; the failed
pairs sat at 1-10x.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from peaky.chem import chemistry as C
from peaky.ms2 import arbitrate as AR
from peaky.ms2 import channels as CH

__version__ = "0.1.0"  # the ion (arbitration), the split (reagent release), the class loss (its decoy test)

#: the (loss, ion form) pairs a class loss may come from -- the pairs a 2026 chamber campaign's MS2 decoy test
#: passed
LOSS_PAIRS = frozenset({("CO2", "[M-H]-"), ("H2O2", "[M+NH4]+")})
#: the decoy shifts (mDa): the arbitration's
DECOY_SHIFTS_MDA = AR.DECOY_SHIFTS_MDA
#: a pair passes a run's decoy test with at least this many real hits ...
LOSS_DECOY_HITS_MIN = 5
#: ... and a real share at least this many times the decoys' (that campaign: passed pairs >= 32x, failed 1.0-10x on
#: any channel)
LOSS_DECOY_RATIO_MIN = 10.0
#: the reagent channels' least share of the ion's own products for the release to pin the split
RELEASE_SHARE_MIN = CH.DOMINANT

#: the files `analyze.write_outputs` writes them to
LEVEL_FACTS_FILE = "ms2_level_facts.csv"
LOSS_DECOYS_FILE = "ms2_loss_decoys.csv"
LOSS_DECOY_COLUMNS: dict[str, str] = {
    "loss": "str", "adduct": "str", "n": "int64", "hits": "int64", "real": "float64", "decoy": "float64",
    "ratio": "float64", "passes": "bool", "why": "str",
}
LEVEL_FACT_COLUMNS: dict[str, str] = {
    "parent_mz": "float64", "ion": "str", "ion_mz": "float64", "adduct": "str", "role": "str",
    "ion_established": "bool", "beaten_rivals": "str", "ion_how": "str",
    "release": "bool", "release_share": "float64", "release_how": "str",
    "loss": "str", "loss_text": "str", "loss_products": "str", "loss_how": "str",
}


def _frame(rows, spec: dict[str, str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return pd.DataFrame({c: pd.Series(df[c].to_numpy() if c in df else [], dtype=t) for c, t in spec.items()})


def _counts(formula: str) -> dict:
    try:
        return {k: v for k, v in C.parse_formula(str(formula)).items() if v}
    except Exception:  # noqa: BLE001 -- an unreadable loss matches nothing
        return {}


def _truthy(v) -> bool:
    return v is True or (isinstance(v, (np.bool_,)) and bool(v)) or str(v).strip().lower() == "true"


def _label(adducts, ion) -> str:
    a = (adducts or {}).get(ion)
    return a.label if a is not None else ""


def loss_decoys(readings: pd.DataFrame, adducts: Mapping[str, "CH.IonAdduct | None"] | None, *, tol_ppm: float,
                tol_mda: float, pairs=None, shifts=DECOY_SHIFTS_MDA) -> pd.DataFrame:
    """The run's own mass-decoy test of every (loss, ion form) pair of `pairs` (default `LOSS_PAIRS`):
    `LOSS_DECOY_COLUMNS`, one row per pair (empty without adducts)."""
    pairs = LOSS_PAIRS if pairs is None else pairs
    if not adducts or readings is None or not len(readings):
        return _frame([], LOSS_DECOY_COLUMNS)
    r = readings
    pre_mask = r["is_precursor"].map(_truthy) & (pd.to_numeric(r["rank"], errors="coerce") == 1)
    pre = r[pre_mask][["spectrum", "parent", "mz_cal"]].drop_duplicates(["spectrum", "parent"])
    peaks = {s: np.sort(pd.to_numeric(g["mz_cal"], errors="coerce").dropna().to_numpy(float))
             for s, g in r.groupby("spectrum")}
    form = pre["parent"].map(lambda p: _label(adducts, str(p)))

    def hit(pk, target):
        tol = max(tol_ppm * 1e-6 * target, tol_mda * 1e-3)
        i = np.searchsorted(pk, target - tol)
        return bool(i < len(pk) and pk[i] <= target + tol)

    rows = []
    for loss, lab in sorted(pairs):
        L = C.neutral_mass(loss)
        real, dec = [], []
        for s, mp in zip(pre["spectrum"][form == lab], pd.to_numeric(pre["mz_cal"][form == lab], errors="coerce")):
            pk = peaks.get(s)
            if pk is None or not np.isfinite(mp) or mp - L < 30:
                continue
            real.append(hit(pk, mp - L))
            dec.append(float(np.mean([hit(pk, mp - L - d * 1e-3) for d in shifts])))
        n, k = len(real), int(sum(real))
        rs = k / n if n else float("nan")
        ds = float(np.mean(dec)) if n else float("nan")
        ratio = rs / max(ds, 0.5 / (len(shifts) * n)) if n else float("nan")
        why = []
        if k < LOSS_DECOY_HITS_MIN:
            why.append(f"{k} hits < {LOSS_DECOY_HITS_MIN}")
        if not (n and ratio >= LOSS_DECOY_RATIO_MIN):
            why.append(f"ratio {ratio:.1f} < {LOSS_DECOY_RATIO_MIN:g}" if n else f"no {lab} spectra")
        rows.append(dict(loss=loss, adduct=lab, n=n, hits=k, real=rs, decoy=ds, ratio=ratio, passes=not why,
                         why="; ".join(why)))
    return _frame(rows, LOSS_DECOY_COLUMNS)


def _pairs_of(losses: str) -> dict:
    out = {}
    for part in str(losses or "").split(";"):
        ion, sep, loss = part.strip().partition(":")
        if sep:
            out[ion.strip()] = loss.strip()
    return out


def _decoy_text(d: pd.Series) -> str:
    return (f"run decoy test -{d['loss']} on {d['adduct']}: {d['real']:.1%} of {int(d['n'])} spectra vs "
            f"{d['decoy']:.2%} at decoys ({d['ratio']:.0f}x)")


def _loss_fact(ion: str, lab: str, ad, pm: float, fragments: pd.DataFrame, decoys: pd.DataFrame | None) -> dict:
    out = dict(loss="", loss_text="", loss_products="", loss_how="")
    if fragments is None or not len(fragments):
        return out
    fr = fragments[np.isclose(pd.to_numeric(fragments["parent_mz"], errors="coerce"), pm, atol=1e-6)]
    notes = []
    for loss, plab in sorted(LOSS_PAIRS):
        if plab != lab:
            continue
        want = _counts(loss)
        prods = [str(f.fragment) for f in fr.itertuples()
                 if str(f.call) == ion and _counts(_pairs_of(f.losses).get(ion, "")) == want]
        if not prods:
            continue
        txt = f"-{loss} from {lab}"
        if ad is not None and ad.reagent_neutral and _counts(ad.reagent_neutral) == want:
            notes.append(f"{txt} read ({', '.join(prods)}): an adduct loss (the reagent's release) never counts")
            continue
        d = None if decoys is None or not len(decoys) else decoys[(decoys["loss"] == loss) & (decoys["adduct"] == lab)]
        if d is None or not len(d):
            notes.append(f"{txt} read ({', '.join(prods)}): no decoy test in this run")
            continue
        d = d.iloc[0]
        if not bool(d["passes"]):
            notes.append(f"{txt} read ({', '.join(prods)}) but the run's decoy test failed ({d['why']})")
            continue
        return dict(loss=loss, loss_text=txt, loss_products="; ".join(prods),
                    loss_how=f"{txt}: product(s) {', '.join(prods)} attributed to it alone; {_decoy_text(d)}")
    out["loss_how"] = "; ".join(notes)
    return out


def _release(ad, row) -> tuple[bool, float, str]:
    if ad is None or not ad.has_group:
        return False, float("nan"), ""
    parts = [(k, float(row.get(f"share_{c}", np.nan))) for k, c in
             (("reagent ion", "reagent_ion"), ("reagent loss", "reagent_loss"),
              ("+ small losses", "reagent_loss_small"))]
    share = sum(v for _k, v in parts if math.isfinite(v))
    frag = float(row.get("frag", np.nan))
    cls = str(row.get("class") or "")
    ok = (math.isfinite(frag) and frag >= CH.FRAG_MIN and share >= RELEASE_SHARE_MIN and cls == CH.CLASS_ADDUCT)
    why = ("" if ok else f"; below {RELEASE_SHARE_MIN:.0%}" if share < RELEASE_SHARE_MIN else
           f"; it fragments too little (frag {frag:.2f} < {CH.FRAG_MIN:g})"
           if not (math.isfinite(frag) and frag >= CH.FRAG_MIN) else
           f"; class {cls or 'none'}, not adduct (a covalent ion releasing its reagent past {CH.COVALENT_ECM:g} eV "
           "is no reagent release)")
    how = (f"reagent release {share * 100:.0f} % of its own products ("
           + ", ".join(f"{k} {v * 100:.0f} %" for k, v in parts if math.isfinite(v)) + f"; class {cls or 'none'})"
           + why)
    return ok, share, how


def _ion_fact(ion: str, pm: float, arbitration: pd.DataFrame | None) -> tuple[bool, str, str]:
    if arbitration is None or not len(arbitration):
        return False, "", ""
    a = arbitration[np.isclose(pd.to_numeric(arbitration["parent_mz"], errors="coerce"), pm, atol=1e-6)]
    me = a[a["rival"].astype(str) == ion]
    if not len(me):
        return False, "", ""
    m = me.iloc[0]
    g = a[a["group"].astype(str) == str(m["group"])]
    if str(m["verdict"]) != AR.SUPPORTED or str(m["winner"]) != ion:
        return False, "", f"MS2 arbitration: {m['verdict']} (winner {m['winner'] or 'none'})"
    beaten = [(str(r.rival), str(r.verdict)) for r in g.itertuples()
              if str(r.rival) != ion and str(r.verdict) in (AR.OUTSCORED, AR.CONTRADICTED)]
    how = ("MS2 arbitration: supported over " + ", ".join(f"{rv} ({vd})" for rv, vd in beaten)
           + f" (explained {float(m['explained']):.0%} of the products, decoys {float(m['chance']):.0%})")
    return bool(beaten), "|".join(rv for rv, _v in beaten), how


def level_facts(fragments: pd.DataFrame | None, classes: pd.DataFrame | None, arbitration: pd.DataFrame | None,
                adducts: Mapping[str, "CH.IonAdduct | None"] | None, decoys: pd.DataFrame | None) -> pd.DataFrame:
    """`LEVEL_FACT_COLUMNS`, one row per window TARGET ion with an ion form (`classes`; none without adducts)."""
    if classes is None or not len(classes):
        return _frame([], LEVEL_FACT_COLUMNS)
    rows = []
    for _i, row in classes.iterrows():
        ion, lab = str(row["ion"]), str(row.get("adduct") or "")
        if str(row["role"]) != "target" or not lab or lab == "nan":
            continue
        ad = (adducts or {}).get(ion)
        if ad is None:
            try:
                ad = CH.ion_adduct(ion, lab)
            except ValueError:
                ad = None
        pm = float(row["parent_mz"])
        est, beaten, ion_how = _ion_fact(ion, pm, arbitration)
        rel, share, rel_how = _release(ad, row)
        rows.append(dict(parent_mz=pm, ion=ion, ion_mz=row.get("ion_mz"), adduct=lab, role="target",
                         ion_established=est, beaten_rivals=beaten, ion_how=ion_how, release=rel,
                         release_share=share, release_how=rel_how, **_loss_fact(ion, lab, ad, pm, fragments, decoys)))
    return _frame(rows, LEVEL_FACT_COLUMNS)
