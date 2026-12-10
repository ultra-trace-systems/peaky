"""HC0: the whole-cluster halogen / S / Si read of every bright line of an Orbitrap batch, its nulls, the routes that
may open an element, and the writer of the level interface ``hc0-level/3`` (a superset of ``hc0-level/2``; the field
list is the docstring of ``peaky.assignment.levels.hc0``).

THE OBSERVABLE (HC0)
    Each nominal M+k cluster (k = 2, 4, 6) of a hypothesis is predicted from the exact fine structure of the
    pre-registered model (``MODEL_ISO``: pruned at 1e-10 per element path and 1e-11 per component, its isotope masses;
    not iso_checks.fine_structure, whose 1e-5 cut empties M+6 clusters) blended with a Gaussian of the run's FWHM(m);
    the read is the tallest local maximum within +-1 FWHM.
    Band c(p) = -4.787 p^-1.5, w(p) = 0.12 + 1.5/p (p = median parent S/N x apexR).
    Tests: apex |dev| <= max(0.10 mDa, 0.10 FWHM); the complement (a line in the 34S..81Br region outside the read
    window at S/N >= 10 above max(0.10, compR e^(c+w))) refutes; score <= 1 passes.
    162 hypotheses per line (18 halogen parts x 9 backbones): halogen part none, Cl1-4, Br1-3, Br1-3Cl1-4 (<= 5
    halogens), Br4Cl1; backbone part none, S1-3, Si2, Si4, Si8, Si12, S2Si4 on C_n H_1.6n N1 O_0.4n (Si only where C
    >= 2 Si). Three states: failed (score > 1, or the region rule), passed (tested), untestable (counted as
    passing). An element is required when >= 1 tested pass exists and every passing hypothesis carries it; its count
    is pinned when every passing one carries the same count; ``hal_separable`` when exactly one non-empty halogen
    set passes; ``best`` is the lowest-score tested pass.
    Lines: >= 5 spectra whose own tallest peak within max(0.3 mDa, 2.5 ppm) has S/N >= 20; reagent lines excluded.
    Inline decoys: offsets -32..-12 and +14..+34 mDa kept >= 2 FWHM apart and from 0 (4-22 per line, ``n_null``),
    evaluated with the same functions.

CLASSES AND ROUTES
    SP2 (``sp2_class``), V4 (``v4_pairs``) and the weak-route row null are pre-registered classes; the route nulls
    count every decoy offset of every line (the pre-registered target-null convention). The weak-route null has three
    readings, all written: ``a_class`` (all lines, line-level decoy rate by offset class, from the pattern alone),
    ``r_class`` (carrying lines by class) and ``r_tw`` (carrying lines, trial-weighted; undefined at k > 0). The
    consumer picks the reading with its own level option; ``ROW_NULL_READING_DEFAULT`` records the writer's default.
    Br never opens on the weak route.

THE ASSOCIATED-LINE TEST (R4)
    A target T is associated with a kept parent line P within 1 ppm of T + HBr, T + HCl or T + Br2 when, over >= 5
    spectra holding both, r(log h) >= 0.9 and the height ratio h_T / h_P has q25 >= 0.75 x median and q75 <= 1.25 x
    median. These thresholds were set after seeing one line of the reference data; they are not pre-registered.
    With R4 off (``PEAKY_HC0_ASSOC`` 0) the test is threshold-free: ANY target with a kept co-present parent at one
    of the three losses is held (no row, no level); with R4 on an associated target is recorded and not dispatched.

SWITCHES (env, explicit "0" / "1"; unset = the module constant): ``PEAKY_POOL_GATE_AREA`` (P, default 1),
``PEAKY_HC0_VK`` (VK on the assignment side, 0), ``PEAKY_HC0_TIER`` (R3, 0), ``PEAKY_HC0_ASSOC`` (R4, 0). A default
flip bumps ``__version__``; ``G6_PASSED`` maps a version to the switch state its table checks ran with.

Orbitrap only; no server call; stable sorts; independent of ``--jobs``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from functools import lru_cache

import numpy as np
import pandas as pd

from peaky.reporting import run_identity as _RID

__version__ = "1.2.2"   # 1.2.2: Reference.load refuses (HC0Error) a file that is not JSON, not an object or whose sets is not a list of objects, and check_reference turns an OSError, ValueError, KeyError or TypeError of the load into HC0Error (other malformed set content is not validated); switch_state refuses a state that is not a Mapping (pairs included); run_switch_state refuses a halclusters block that is not a dict (when not absent or null); 1.2.1: retro refuses a slice record that is not a dict, a slice count that is not a non-negative integer (bool, '', 0.5, -1, inf, nan) and a recorded switch state of {} / null (an absent key still takes the declared state); check_switches refuses a PEAKY_HC0_REFERENCE of another model generation (or unreadable) at run start (check_reference); 1.2.0: retro holds declared= / live= to the --declared rule (switch_state) and stamps from the run's state; a non-numeric slice record refuses; the ion mass is summed as the model sums it (a loop in MODEL_ORDER, not sum()), so every blend equals the pre-registered model bit for bit; Reference.load refuses a reference of another model generation (MODEL_GENERATION, stamped by the builder; unstamped = refused); 1.1.0: the blend reads the pre-registered model's fine structure (MODEL_ISO, pruning 1e-10 / 1e-11): M+6 clusters below 1e-5 per component exist (code equivalence with the pre-registered writer); retro builds only in the run's recorded (or declared) switch state and refuses a run whose selection.rule / brightness / slices record time slices; 1.0.0: the HC0 writer

INTERFACE = "hc0-level/3"
INTERFACE_V2 = "hc0-level/2"
INTERFACES = (INTERFACE_V2, INTERFACE)

# ----------------------------------------------------------------------------------------------- switches
#: commit defaults of the halogen-cluster switches whose defaults live here (a flip bumps __version__)
POOL_GATE_AREA_DEFAULT = True
HC0_VK_DEFAULT = False
HC0_TIER_DEFAULT = False
HC0_ASSOC_DEFAULT = False
SWITCH_ENV = {"gate_area": "PEAKY_POOL_GATE_AREA", "vk": "PEAKY_HC0_VK", "tier": "PEAKY_HC0_TIER",
              "assoc": "PEAKY_HC0_ASSOC"}
SWITCH_DEFAULTS = {"gate_area": POOL_GATE_AREA_DEFAULT, "vk": HC0_VK_DEFAULT, "tier": HC0_TIER_DEFAULT,
                   "assoc": HC0_ASSOC_DEFAULT}
#: the writer's record of the consumer's default weak-route reading (the consumer obeys its own option)
ROW_NULL_READING_DEFAULT = "a_class"
ROW_NULL_READINGS = ("a_class", "r_class", "r_tw")
#: {writer version: the switch state G6's table checks passed with}; empty until G6 has run on this version
G6_PASSED: dict[str, dict] = {}


def switch_on(name: str, env=None) -> bool:
    """One halogen-cluster switch: env "1" on, "0" off, unset / empty the module default; any other value is an error."""
    env = os.environ if env is None else env
    v = str(env.get(SWITCH_ENV[name], "") or "").strip()
    if v == "":
        return bool(SWITCH_DEFAULTS[name])
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH_ENV[name]}={v!r}: the HC0 switches take '0' or '1'")
    return v == "1"


def switches(env=None) -> dict:
    """The live halogen-cluster switch state, {name: "0" | "1"}, in a fixed key order."""
    return {k: ("1" if switch_on(k, env) else "0") for k in SWITCH_ENV}


def check_switches(env=None) -> dict:
    """The run-start refusal: every halogen-cluster env switch must be unset, empty, '0' or '1'. Any other value (e.g.
    PEAKY_POOL_GATE_AREA=yes) stops the run here, once, before any work, with one message naming every bad
    variable and the allowed values; an unexpected value is never read as on or off. Then a PEAKY_HC0_REFERENCE
    (when set) must be a reference of this writer's model generation (``check_reference``). Returns switches(env).
    Called first by assign_batch.run, pipeline.run_batch and pipeline.run_pooled_batches."""
    env = os.environ if env is None else env
    bad = [(SWITCH_ENV[k], str(env.get(SWITCH_ENV[k], "") or "").strip()) for k in SWITCH_ENV]
    bad = [(n, v) for n, v in bad if v not in ("", "0", "1")]
    if bad:
        raise ValueError("; ".join(f"{n}={v!r}" for n, v in bad)
                         + ": a halogen-cluster switch takes '0' (off) or '1' (on), unset or empty for its default; "
                           "refused at run start, before any work")
    check_reference(env)
    return switches(env)


def check_reference(env=None) -> None:
    """The run-start check of PEAKY_HC0_REFERENCE, on EVERY batch (Orbitrap, TOF and trace-first alike: it runs in
    check_switches, before the batch's class is known): unset or empty, nothing; else the file must load as a reference
    of this writer's model generation, so a stale reference stops the run before any work instead of leaving a
    finished batch without its HC0 interface (S3b). Every refusal named here is an HC0Error: Reference.load's own
    (another generation or none, naming both; not JSON, including bytes that are not UTF-8; a top level that is not
    an object; `sets` not a list of objects), and any OSError, ValueError, KeyError or TypeError Reference.load
    raises otherwise, turned into one here (for example a file that cannot be opened, or a set without a name).
    Content that Reference.load reads without one of those errors is NOT validated further: a malformed set may be
    read as given (sample ids given as text are read as their characters; a falsy `lines` or `pairs` is read as an
    empty table) and pass this check, or fail later with another error. References are written by the reference
    builder, which writes no such set. A file nested too deep for the JSON reader raises RecursionError, not
    HC0Error."""
    env = os.environ if env is None else env
    p = str(env.get("PEAKY_HC0_REFERENCE", "") or "").strip()
    if not p:
        return
    try:
        Reference.load(p)
    except (OSError, ValueError, KeyError, TypeError) as e:
        if isinstance(e, HC0Error):
            raise
        raise HC0Error(f"PEAKY_HC0_REFERENCE={p!r} cannot be read as an HC0 reference ({type(e).__name__}: {e}); "
                       f"refused at run start, before any work") from None


def switches_record(env=None) -> dict:
    """switches() for a record that must never raise (S1's skip / error summary): a bad value reads
    "invalid '<value>'" instead of an error (check_switches refuses it at run start)."""
    out = {}
    for k in SWITCH_ENV:
        try:
            out[k] = "1" if switch_on(k, env) else "0"
        except ValueError:
            out[k] = f"invalid {str((os.environ if env is None else env).get(SWITCH_ENV[k], '')).strip()!r}"
    return out


#: the route bases (Basis.pattern) whose SP2 / V4 / A-class nulls stand on a carried reference set
G6_REFERENCE_BASES = ("carried", "carried+own")


def g6_status(live: dict | None = None, version: str | None = None, basis: str | None = None) -> str:
    """'passed' only when (version, live switch state) is an entry of G6_PASSED AND the run's route basis
    (Basis.pattern: SP2, V4, A-class and target nulls) holds a reference set; 'refused: no reference set' when the
    entry matches but the nulls stand on the run's own trials only (basis 'own', or no basis known), so such a table
    opens nothing; else 'not run'. Fails closed: G6 checked tables built on a reference, never one run's own trials."""
    live = switches() if live is None else live
    ent = G6_PASSED.get(__version__ if version is None else version)
    if ent is None or dict(ent) != dict(live):
        return "not run"
    return "passed" if basis in G6_REFERENCE_BASES else "refused: no reference set"


# ----------------------------------------------------------------------------------------------- constants
S_TEST = 10.0
SN_KEEP = 20.0
N20_MIN = 5
OWN_TOL_DA = 3e-4
OWN_TOL_PPM = 2.5
LINE_TOL_PPM = 1.0
ROW_UB95_MAX = 0.01
ROUTE_UB95_MAX = 1e-3
TARGET_UB95_MAX = 1e-3
BAND_C = -4.787
APEX_TOL_DA = 1e-4
APEX_TOL_FWHM = 0.10
COMP_MIN = 0.10
M4_REQUIRED_APEXR = 0.25
TESTABLE6_HALOGENS = 4
TESTABLE6_MZ = 450.0
#: inline decoy offsets (Da) before the 2-FWHM spacing rule
NULL_OFFSETS = tuple([round(-0.032 + 0.002 * i, 3) for i in range(11)]
                     + [round(0.014 + 0.002 * i, 3) for i in range(11)])
#: partner bands read per spectrum: j x 1.9975 +- 0.040 Da (j < 0: the lighter-sibling side)
BAND_STEP = 1.9975
BAND_HALF = 0.040
BAND_J = (-2, -1, 1, 2, 3)
#: lighter sibling (clause iii): k x 1.99750 below, +-(FWHM/2 + 0.5 mDa x k), >= 50 % of spectra, median ratio >= 0.10
SIB_STEP = 1.99750
SIB_PAD_DA = 5e-4
SIB_SHARE = 0.5
SIB_RATIO = 0.10
#: child map: r(log h) >= 0.7 over >= 5 spectra holding both
CHILD_R_MIN = 0.7
#: unoccupied partner (clause v): M+2 at +1.99750 +- (FWHM/2 + 0.5 mDa), M+4 at +3.99500 +- (FWHM/2 + 1.0 mDa)
PARTNER_M2 = (1.99750, 5e-4)
PARTNER_M4 = (3.99500, 1e-3)
#: R4 (thresholds set after seeing the reference data; not pre-registered)
ASSOC_R_MIN = 0.9
ASSOC_IQR = 0.25
ASSOC_MIN_SPECTRA = 5
ASSOC_PPM = 1.0
#: V4: the pre-registered spacing of the uronium pair and its pair tolerance
V4_SPACING_PREREG = 60.032363
V4_SPACING_TOL_DA = 1e-6
V4_TOL_PPM = 1.0
#: pre-registration digests (the files themselves live outside the repository)
SP2_PREREG_SHA256 = "37c0ae12fbb5f2ac7c88deb6a50aabf474e50ef97a63784f79af094282ddf270"
V4_PREREG_SHA256 = "090dd2d133278ce7e98caa0a6cc90297d17482f3846a0209647aca542d414d11"
ELEMENTS = ("Cl", "Br", "S", "Si")
GATE_REFUSES = ("isotopologue", "parent_removed")
ME = 0.00054857990946

HAL: dict[str, tuple[int, int]] = {"": (0, 0)}           # name -> (nCl, nBr)
HAL.update({f"Cl{c}": (c, 0) for c in (1, 2, 3, 4)})
HAL.update({f"Br{b}": (0, b) for b in (1, 2, 3)})
HAL.update({f"Br{b}Cl{c}": (c, b) for b in (1, 2, 3) for c in (1, 2, 3, 4) if b + c <= 5})
HAL["Br4Cl1"] = (1, 4)
EXTRAS: dict[str, dict] = {"": {}, "S1": {"S": 1}, "S2": {"S": 2}, "S3": {"S": 3}, "Si2": {"Si": 2}, "Si4": {"Si": 4},
                           "Si8": {"Si": 8}, "Si12": {"Si": 12}, "S2Si4": {"S": 2, "Si": 4}}
HYPS = tuple((h, e) for h in HAL for e in EXTRAS)


class HC0Error(ValueError):
    """An input the writer refuses (a TOF run, a misaligned area source, a target that is not SP2, ...)."""


# ----------------------------------------------------------------------------------------------- model
def fwhm(m: float, res: dict) -> float:
    return float(res["coef"]) * float(m) ** float(res["exponent"])


def c_bias(s):
    return BAND_C * np.power(np.maximum(s, 1.0), -1.5)


def w_tol(s):
    return 0.12 + 1.5 / np.maximum(s, 1.0)


def c_tol(fw: float) -> float:
    return max(APEX_TOL_DA, APEX_TOL_FWHM * fw)


def region(k: int, fw: float) -> tuple[float, float]:
    """The window holding every 34S/30Si/37Cl/81Br combination of the nominal M+k cluster, padded by one FWHM."""
    j = k // 2
    return j * 1.99580 - fw, j * 1.99795 + fw


# The fine structure HC0 blends is the PRE-REGISTERED model's (the prototype writer the pre-registration names; its
# code-equivalence target is the R1-a count), ported here line for line: an exact multinomial per element pruned at
# MODEL_PRUNE_ELEMENT per path, convolved across elements in MODEL_ORDER keeping components >= MODEL_PRUNE_COMPONENT
# (absolute probability) up to MODEL_MAXK Da above the all-light line, offsets rounded to 7 (element) and 6
# (component) decimals, with ITS isotope masses and abundances. iso_checks.fine_structure (one cut at 1e-5 of M0 per
# component, heavy-count caps, no 36S) is NOT used here: its cut empties whole M+6 clusters (up to 3x the cut in sum),
# so blend returned None at k = 6 and test3 never read the M+6 term the pre-registered writer reads. iso_checks keeps
# its own model for its other callers.
#: isotope (mass Da, abundance) per element, lightest first, exactly as the pre-registered model holds them (its
#: docstring says AME2020; its Br masses are the AME2016 values -- kept, as code equivalence requires). '^N' (15N-
#: labelled N) is mono-isotopic 15N; P, F, I, Na mono-isotopic; an element not listed is read as mono-isotopic.
MODEL_ISO: dict[str, tuple] = {
    "H": ((1.00782503207, 0.999885), (2.0141017778, 0.000115)),
    "C": ((12.0, 0.9893), (13.0033548378, 0.0107)),
    "N": ((14.0030740048, 0.99636), (15.0001088982, 0.00364)),
    "^N": ((15.0001088982, 1.0),),
    "O": ((15.99491461956, 0.99757), (16.99913170, 0.00038), (17.9991610, 0.00205)),
    "S": ((31.97207100, 0.9499), (32.97145876, 0.0075), (33.96786690, 0.0425), (35.96708076, 0.0001)),
    "Si": ((27.9769265325, 0.92223), (28.976494700, 0.04685), (29.97377017, 0.03092)),
    "Cl": ((34.96885268, 0.7576), (36.96590259, 0.2424)),
    "Br": ((78.9183371, 0.5069), (80.9162906, 0.4931)),
    "P": ((30.97376163, 1.0),), "F": ((18.99840322, 1.0),), "I": ((126.904473, 1.0),), "Na": ((22.9897692809, 1.0),),
}
MODEL_PRUNE_ELEMENT = 1e-10
MODEL_PRUNE_COMPONENT = 1e-11
MODEL_MAXK = 7.5
#: the convolution order (and the order the ion mass is summed in): the pre-registered writer's hypothesis formula
#: order (C, H, N, O, then Cl, Br, S, Si); '^N' after N; any other element after these, alphabetically. The order
#: DECIDES real verdicts, not only sub-1e-11 sums: the per-component prune (1e-11) and the 6-decimal rounding act
#: after each element's convolution, so another order keeps other components (convolving S and Si before Cl and Br
#: moves the model's blends beyond 1e-12 relative and flips a decoy verdict on a real line). Hypothesis ions are
#: written in this order, as the prototype writes them. predict_ion (its callers: ion_test and row_evidence's clause
#: (iv) own-ion test; target_pass and associated_lines predict nothing) also puts REAL ions -- any formula, P / F / I
#: / Na included -- in this order. The pre-registration's own-ion measurement predicted real ions in the
#: ion string's own order, each pool on its own width: its 40 rows hold 23 unique ions; 25 rows (16 unique ions)
#: have another element order. On those widths 43 of 120 blends are not bit-equal to this order's: apexR differs by
#: up to 1.85e-7 relative and compR by up to 3.36e-6. No own_score of that run lies between 0.95 and 1.05, and no
#: testability gate that reads apexR (S/N x apexR against S_TEST at M+2 / M+4 / M+6; apexR_4 against
#: M4_REQUIRED_APEXR) lies within 1.9e-7 relative of its threshold on those rows (the nearest is more than 1e-3
#: away). That no verdict there depends on the order rests on these two checks only: measure()'s windows sit at the
#: predicted apex, which also moves with the order (by up to 4.03e-11 relative), and that is not checked against
#: the extraction data. Another order can move blends far more: on the hypothesis grid, Br before Cl moves apexR by
#: up to 5.6e-4 and sumR by about 7.0e-2 relative (an observed example, not a bound), and S / Si first changes
#: 13,102 of 20,699 blends. The grid figures (at charge -1), and the following one, come from one fixed width model:
#: on it the own-ion rows give 42 of 120 blends not bit-equal, apexR within 1.81e-7.
MODEL_ORDER = ("C", "H", "N", "^N", "O", "Cl", "Br", "S", "Si")


def _mass(el: str) -> float:
    """The all-light mass of `el`: the model's, else peaky's (chem.chemistry.M)."""
    iso = MODEL_ISO.get(el)
    if iso is not None:
        return float(iso[0][0])
    from peaky.chem import chemistry as C
    return float(C.M[el])


def _mono(counts: dict) -> float:
    """The all-light ion mass, summed as the pre-registered model sums it: an explicit loop (m0 += m * n) in
    MODEL_ORDER (its formula order). Not sum(): Python's float sum is compensated (3.12+) and differs from the loop by
    an ulp on some ions, which moves mz, fw, apexR and apex off the model's bit for bit. hyp_counts' heteroatom mass
    stays a sum() over (Cl, Br, S, Si), as the prototype's pred() writes it."""
    m0 = 0.0
    for el, n in _model_key(counts):
        m0 += _mass(el) * n
    return m0


@lru_cache(maxsize=1024)
def _model_element(el: str, n: int) -> tuple:
    """The model's per-element multinomial: ((offset from n x lightest, probability), ...) in insertion order."""
    iso = MODEL_ISO[el]
    dist = {0.0: 1.0}
    m0 = iso[0][0]
    for _ in range(n):
        nxt: dict = {}
        for dm, p in dist.items():
            for m, a in iso:
                q = p * a
                if q < MODEL_PRUNE_ELEMENT:
                    continue
                k = round(dm + (m - m0), 7)
                nxt[k] = nxt.get(k, 0.0) + q
        dist = nxt
    return tuple(dist.items())


def _model_key(counts: dict) -> tuple:
    """(element, count) pairs of `counts` (count > 0) in MODEL_ORDER, then the others alphabetically."""
    c = {str(k): int(v) for k, v in counts.items() if int(v) > 0}
    first = [(el, c[el]) for el in MODEL_ORDER if el in c]
    return tuple(first + sorted((el, n) for el, n in c.items() if el not in MODEL_ORDER))


@lru_cache(maxsize=65536)
def _fine(key: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(offsets from M0, intensity relative to M0), sorted by offset: the pre-registered model's fine structure of the
    ion `key` (``_model_key``)."""
    tot = {0.0: 1.0}
    for el, n in key:
        if el not in MODEL_ISO or len(MODEL_ISO[el]) == 1:
            continue                              # mono-isotopic: offset 0, probability 1 (the model's q = p * 1.0)
        d = _model_element(el, int(n))
        nxt: dict = {}
        for a, p in tot.items():
            for b, q in d:
                s = a + b
                if s > MODEL_MAXK:
                    continue
                r = p * q
                if r < MODEL_PRUNE_COMPONENT:
                    continue
                k = round(s, 6)
                nxt[k] = nxt.get(k, 0.0) + r
        tot = nxt
    p0 = tot[0.0]
    lines = sorted((k, v / p0) for k, v in tot.items())
    return (np.array([k for k, _v in lines], dtype=float), np.array([v for _k, v in lines], dtype=float))


def blend(counts: dict, res: dict, k: int, charge: int = 1) -> dict | None:
    """The predicted read of the nominal M+k cluster of `counts`: apexR (apex height / M0), apex (offset from M0),
    fw (FWHM at m + k), compR (tallest local maximum of the region outside the read window), sumR, cw."""
    d, a = _fine(_model_key(counts))
    sel = np.abs(d - k * 0.9985) < 0.45
    if not sel.any():
        return None
    Ld, La = d[sel], a[sel]
    mz = (_mono(counts) - charge * ME) / abs(charge or 1)
    fw = fwhm(mz + k, res)
    sg = fw / 2.35482
    cw = float(Ld[np.argmax(La)])
    for _ in range(3):
        s = np.abs(Ld - cw) <= fw
        cw = float((Ld[s] * La[s]).sum() / La[s].sum())
    s = np.abs(Ld - cw) <= fw
    sumR = float(La[s].sum())
    x = np.linspace(cw - 1.5 * fw, cw + 1.5 * fw, 400)
    prof = (La[None, :] * np.exp(-0.5 * ((x[:, None] - Ld[None, :]) / sg) ** 2)).sum(1)
    inw = np.abs(x - cw) <= fw
    lm = np.flatnonzero((prof[1:-1] >= prof[:-2]) & (prof[1:-1] >= prof[2:])) + 1
    lm = lm[inw[lm]]
    j = lm[np.argmax(prof[lm])] if len(lm) else np.flatnonzero(inw)[np.argmax(prof[inw])]
    apex = float(x[j])
    rlo, rhi = region(k, fw)
    xc = np.linspace(rlo, rhi, 600)
    pc = (La[None, :] * np.exp(-0.5 * ((xc[:, None] - Ld[None, :]) / sg) ** 2)).sum(1)
    lmc = np.flatnonzero((pc[1:-1] >= pc[:-2]) & (pc[1:-1] >= pc[2:])) + 1
    lmc = lmc[np.abs(xc[lmc] - apex) > fw]
    compR = float(pc[lmc].max()) if len(lmc) else 0.0
    return dict(mz=mz, sumR=sumR, apexR=float(prof[j]), cw=cw, apex=apex, fw=fw, compR=compR)


def hyp_counts(h: str, e: str, m_int: int) -> dict | None:
    """The generic ion of hypothesis (h, e) at nominal mass m_int, or None when inadmissible."""
    ncl, nbr = HAL[h]
    het = {}
    if ncl:
        het["Cl"] = ncl
    if nbr:
        het["Br"] = nbr
    het.update(EXTRAS[e])
    rest = m_int - sum(_mass(x) * n for x, n in het.items()) - 14.003
    if rest < 12:
        return None
    n = max(1, int(round(rest / 20.0)))
    if het.get("Si", 0) and n < 2 * het["Si"]:
        return None
    out = {"C": n, "H": int(round(1.6 * n)), "N": 1, "O": int(round(0.4 * n))}
    out.update(het)
    return out


def hyp_elements(h: str, e: str) -> dict:
    ncl, nbr = HAL[h]
    c = {"Cl": ncl, "Br": nbr, "S": 0, "Si": 0}
    c.update(EXTRAS[e])
    return c


def hyp_name(h: str, e: str) -> str:
    return f"{h or 'none'}{('+' + e) if e else ''}"


@lru_cache(maxsize=400000)
def _pred_cached(h: str, e: str, m_int: int, rk: tuple, charge: int):
    c = hyp_counts(h, e, m_int)
    if c is None:
        return None
    res = {"coef": rk[0], "exponent": rk[1]}
    return {k: blend(c, res, k, charge) for k in (2, 4, 6)}


def predict(h: str, e: str, m_int: int, res: dict, charge: int = 1):
    return _pred_cached(h, e, int(m_int), (float(res["coef"]), float(res["exponent"])), int(charge))


def predict_ion(counts: dict, res: dict, charge: int = 1) -> dict:
    """The M+2 / M+4 / M+6 reads of a REAL ion, for ion_test and row_evidence's clause (iv) own-ion test (target_pass
    and associated_lines predict nothing): its elements in MODEL_ORDER (``_model_key``), whatever the key order of
    `counts`. The pre-registration's own-ion measurement predicted real ions in the ion string's own order,
    each pool on its own width: its 40 rows hold 23 unique ions, 25 rows (16 unique ions) have another element order,
    and on those widths 43 of 120 blends differ from this order's (apexR by up to 1.85e-7 relative, compR by up to
    3.36e-6). No own_score of that run lies between 0.95 and 1.05 and no testability gate that reads apexR lies
    within 1.9e-7 relative of its threshold; that no verdict there depends on the order rests on these two checks
    only (measure()'s windows also move with the apex, by up to 4.03e-11 relative, not checked against extraction
    data; MODEL_ORDER's note)."""
    return {k: blend(counts, res, k, charge) for k in (2, 4, 6)}


def kept_nulls(mz: float, res: dict) -> list[float]:
    """The line's inline decoy offsets: >= 2 FWHM (at m + 2) apart and from 0, walked outwards from 0 per side."""
    gap = 2 * fwhm(mz + 2, res)
    out = []
    for side in (sorted([d for d in NULL_OFFSETS if d < 0]), sorted([d for d in NULL_OFFSETS if d > 0], reverse=True)):
        last = None
        for d in side:
            if abs(d) < gap:
                continue
            if last is None or abs(d - last) >= gap:
                out.append(d)
                last = d
    return sorted(out)


# ----------------------------------------------------------------------------------------------- reads
class Parent:
    """One line's spectra (own peak S/N >= 20) and the partner peaks in its bands, with a windowed tallest-peak
    reader. `sp`, `h`, `sn`: per spectrum; `ri`, `d`, `ph`: per partner peak (index into the spectra, offset from
    the own peak, height)."""

    def __init__(self, sp, h, sn, ri, d, ph):
        self.sp = np.asarray(sp, np.int64)
        self.hM = np.asarray(h, np.float64)
        self.sn = np.asarray(sn, np.float64)
        self.n = len(self.sp)
        d = np.asarray(d, np.float64)
        o = np.argsort(d, kind="stable")
        self.d = d[o]
        self.ph = np.asarray(ph, np.float64)[o]
        self.ri = np.asarray(ri, np.int64)[o]
        # every ratio a read can give is > 0 and finite-signed: stat / comp then read only the spectra holding a
        # partner (the others hold an exact 0.0) and give np.median's own value (_median_zeros)
        self._sparse = bool(self.n and np.all(np.isfinite(self.hM) & (self.hM > 0))
                            and np.all(np.isfinite(self.ph) & (self.ph > 0)) and np.all(np.isfinite(self.d)))

    @property
    def sn_med(self) -> float:
        return float(np.median(self.sn)) if self.n else float("nan")

    def read(self, lo: float, hi: float):
        a = np.searchsorted(self.d, lo, "left")
        b = np.searchsorted(self.d, hi, "right")
        h = np.zeros(self.n)
        dd = np.full(self.n, np.nan)
        if b > a:
            ri, ph, d = self.ri[a:b], self.ph[a:b], self.d[a:b]
            o = np.argsort(ph, kind="stable")
            h[ri[o]] = ph[o]
            dd[ri[o]] = d[o]
        return h / self.hM, dd

    def _tallest(self, lo: float, hi: float):
        """read()'s written entries: (spectra ascending, their ratio, their offset) -- per spectrum the entry
        read() writes last (the tallest; equal heights in offset order)."""
        a = int(np.searchsorted(self.d, lo, "left"))
        b = int(np.searchsorted(self.d, hi, "right"))
        if b <= a:
            return None
        ri, ph, d = self.ri[a:b], self.ph[a:b], self.d[a:b]
        o = np.argsort(ph, kind="stable")
        r = ri[o]
        u, j = np.unique(r[::-1], return_index=True)
        j = len(r) - 1 - j
        return u, ph[o][j] / self.hM[u], d[o][j]

    def comp(self, rlo, rhi, wlo, whi) -> float:
        if self._sparse:
            t = [x for x in (self._tallest(rlo, wlo - 1e-9), self._tallest(whi + 1e-9, rhi)) if x is not None]
            if not t:
                return _median_zeros(np.zeros(0), self.n)
            u = t[0][0] if len(t) == 1 else np.union1d(t[0][0], t[1][0])
            v = np.zeros(len(u))
            for uu, q, _d in t:
                i = np.searchsorted(u, uu)
                v[i] = np.maximum(v[i], q)
            return _median_zeros(v, self.n)
        q1, _ = self.read(rlo, wlo - 1e-9)
        q2, _ = self.read(whi + 1e-9, rhi)
        q = np.maximum(q1, q2)
        return float(np.median(q)) if len(q) else float("nan")

    def stat(self, lo, hi) -> dict:
        if self._sparse:
            t = self._tallest(lo, hi)
            if t is None:
                return dict(med=_median_zeros(np.zeros(0), self.n), det=0 / self.n, cen=float("nan"), n=self.n)
            u, q, d = t
            return dict(med=_median_zeros(q, self.n), det=len(u) / self.n, cen=float(np.median(d)), n=self.n)
        q, dd = self.read(lo, hi)
        det = np.isfinite(dd)
        return dict(med=float(np.median(q)) if len(q) else float("nan"),
                    det=float(det.mean()) if len(q) else float("nan"),
                    cen=float(np.median(dd[det])) if det.any() else float("nan"), n=int(len(q)))


def _median_zeros(v: np.ndarray, n: int) -> float:
    """np.median of an n-long array holding `v` (each > 0, none NaN) and n - len(v) zeros: the middle element, or
    the mean of the two middle ones, (a + b) / 2, as np.median takes it."""
    nz = n - len(v)
    s = np.sort(v)

    def at(i):
        return 0.0 if i < nz else float(s[i - nz])
    if n % 2:
        return at(n // 2)
    return (at(n // 2 - 1) + at(n // 2)) / 2


class _Heights:
    """A line's own records without its partner reads: what the child map and the associated-line test read
    (`_both`: the spectra and own heights)."""

    __slots__ = ("sp", "hM", "n")

    def __init__(self, p: Parent):
        self.sp = p.sp.astype(np.int32) if p.n and int(p.sp.max()) < 2 ** 31 - 1 else p.sp
        self.hM = p.hM
        self.n = p.n


def measure(p: Parent, pr: dict, dl: float, cache: dict) -> dict:
    """The reads of one prediction at offset dl: per k the median ratio, detection share, centroid (back-shifted by
    dl) and the complement of its region."""
    meas = {}
    for k in (2, 4, 6):
        b = pr[k]
        if b is None:
            meas[k] = None
            continue
        lo, hi = b["apex"] + dl - b["fw"], b["apex"] + dl + b["fw"]
        key = (k, round(lo, 6), round(hi, 6))
        if key not in cache:
            cache[key] = p.stat(lo, hi)
        st = dict(cache[key])
        st["cen"] = st["cen"] - dl if np.isfinite(st["cen"]) else float("nan")
        rlo, rhi = region(k, b["fw"])
        ck = ("c", k, round(rlo + dl, 6), round(rhi + dl, 6), round(lo, 6), round(hi, 6))
        if ck not in cache:
            cache[ck] = p.comp(rlo + dl, rhi + dl, lo, hi)
        st["comp"] = cache[ck]
        meas[k] = st
    return meas


def test3(pr: dict, meas: dict, snm: float, *, region_rule: bool = True) -> tuple[str, float]:
    """('P' | 'U' | 'F', score): passed (tested), untestable (a required partner untestable, nothing refutes) or
    failed (score > 1, or the region rule)."""
    score, untest = 0.0, False
    for k in (2, 4, 6):
        b, m = pr[k], meas[k]
        if b is None:
            continue
        s_pred, s_meas = snm * b["apexR"], snm * m["med"]
        if s_pred < S_TEST and s_meas < S_TEST:
            if k == 2 or (k == 4 and b["apexR"] >= M4_REQUIRED_APEXR):
                if region_rule and m is not None and "comp" in m and snm * m["comp"] >= S_TEST:
                    return "F", float("inf")
                untest = True
            continue
        lr = np.log(max(m["med"], 1e-4) / b["apexR"])
        s = max(s_pred, 1.0)
        z = abs(lr - c_bias(s)) / w_tol(s)
        zc = (abs(m["cen"] - b["apex"]) / c_tol(b["fw"]) if (m["det"] >= 0.5 and np.isfinite(m["cen"]))
              else (float("inf") if s_pred >= S_TEST else 0.0))
        score = max(score, float(z), float(zc))
    for k in (2, 4, 6):
        b, m = pr[k], meas[k]
        if b is None or m is None or "comp" not in m or snm * m["comp"] < S_TEST:
            continue
        cr = max(snm * b["compR"], 1.0)
        lim = max(COMP_MIN, b["compR"] * float(np.exp(c_bias(cr) + w_tol(cr))))
        score = max(score, m["comp"] / lim)
    if score > 1.0:
        return "F", score
    return ("U" if untest else "P"), score


def verdict(passing: list) -> dict:
    """passing: [(h, e, score)] (tested and untestable) -> required elements, pinned counts, halogen sets."""
    out = {}
    if not passing:
        for x in ELEMENTS:
            out[f"req_{x}"] = False
            out[f"n_{x}"] = ""
        out["hal_sets"] = ""
        out["hal_separable"] = False
        return out
    cs = [hyp_elements(h, e) for h, e, _ in passing]
    for x in ELEMENTS:
        v = sorted({c[x] for c in cs})
        out[f"req_{x}"] = min(v) >= 1
        out[f"n_{x}"] = str(v[0]) if len(v) == 1 and v[0] >= 1 else ""
    hs = sorted({h for h, _, _ in passing})
    out["hal_sets"] = "|".join(x or "none" for x in hs)
    out["hal_separable"] = len(hs) == 1 and hs[0] != ""
    return out


def _testable(snm: float, b: dict | None, m: dict | None) -> bool:
    return b is not None and (snm * b["apexR"] >= S_TEST or (m is not None and snm * m["med"] >= S_TEST))


def _offset_class(p: Parent, best, snm: float, d: float, cache: dict, v: dict) -> dict:
    """SP2, the V4 Cl call and the (b) target test at one offset (the SAME function at d = 0 and at a decoy)."""
    out = dict(sp2=False, sp2_cl=False, sp2_br=False, clcall=False, target=False, H="")
    if best[1] is None:
        return out
    H = best[1][0]
    ncl, nbr = HAL[H]
    pr = best[2]
    m = measure(p, pr, d, cache)
    t2 = pr[2] is not None and _testable(snm, pr[2], m[2])
    t4 = pr[4] is not None and _testable(snm, pr[4], m[4])
    sep = bool(v["hal_separable"])
    out["H"] = H if sep else ""
    # M+6 is required testable only where S/N_med x apexR_6 >= 10: testable by definition then
    sp2 = bool(sep and ncl + nbr >= 2 and pr[2] is not None and pr[4] is not None and t2 and t4 and best[0] <= 1.0)
    out.update(sp2=sp2, sp2_cl=sp2 and ncl >= 1, sp2_br=sp2 and nbr >= 1)
    out["clcall"] = bool(v["req_Cl"] and sep and t2)
    out["target"] = bool(sep and ncl >= 1 and nbr >= 1 and best[0] <= 1.0 and t2 and t4)
    return out


def read_line(p: Parent, mz: float, res: dict, *, charge: int = 1, keep_reads: bool = True) -> dict:
    """The HC0 verdict of one line and of each of its inline decoy offsets."""
    snm = p.sn_med
    mi = int(round(mz))
    nl = kept_nulls(mz, res)
    cache: dict = {}
    offs = [0.0] + nl
    res_at = {d: [] for d in offs}
    tested_at = {d: 0 for d in offs}
    best_at = {d: (float("inf"), None, None) for d in offs}
    nunt = 0
    for h, e in HYPS:
        pr = predict(h, e, mi, res, charge)
        if pr is None or pr[2] is None:
            continue
        for d in offs:
            stt, sc = test3(pr, measure(p, pr, d, cache), snm)
            if stt != "F":
                res_at[d].append((h, e, sc if stt == "P" else float("inf")))
            if stt == "P":
                tested_at[d] += 1
                if sc < best_at[d][0]:
                    best_at[d] = (sc, (h, e), pr)
            if d == 0.0 and stt == "U":
                nunt += 1
    vs = {d: verdict(res_at[d] if tested_at[d] else []) for d in offs}
    v = vs[0.0]
    best = best_at[0.0]
    row = dict(mz=float(mz), n20=int(p.n), sn_med=snm, n_pass=len(res_at[0.0]), n_untestable=nunt,
               n_tested_pass=tested_at[0.0], **v, best="", best_score=float("nan"), best_ncl=0, best_nbr=0)
    for k in (2, 4, 6):
        row.update({f"p{k}": float("nan"), f"pred{k}": float("nan"), f"meas{k}": float("nan"),
                    f"dapex{k}_mDa": float("nan"), f"testable{k}": False})
    if best[1] is not None:
        pr = best[2]
        m0 = measure(p, pr, 0.0, cache)
        row.update(best=hyp_name(*best[1]), best_score=float(best[0]), best_ncl=HAL[best[1][0]][0],
                   best_nbr=HAL[best[1][0]][1])
        for k in (2, 4, 6):
            b = pr[k]
            if b is None:
                continue
            row[f"p{k}"] = snm * b["apexR"]
            row[f"pred{k}"] = b["apexR"]
            row[f"meas{k}"] = m0[k]["med"]
            row[f"dapex{k}_mDa"] = ((m0[k]["cen"] - b["apex"]) * 1e3 if np.isfinite(m0[k]["cen"]) else float("nan"))
            row[f"testable{k}"] = _testable(snm, b, m0[k])
    c0 = _offset_class(p, best, snm, 0.0, cache, v)
    row.update(sp2=c0["sp2"], sp2_cl=c0["sp2_cl"], sp2_br=c0["sp2_br"], clcall=c0["clcall"], H=c0["H"],
               is_target_b=c0["target"])
    row["passing"] = ";".join(f"{hyp_name(h, e)}:{sc:.2f}" for h, e, sc in
                              sorted(res_at[0.0], key=lambda x: x[2])[:12])
    cl = [(d, _offset_class(p, best_at[d], snm, d, cache, vs[d])) for d in nl]
    row["n_null"] = len(nl)
    for x in ELEMENTS:
        row[f"null_req_{x}"] = int(sum(vs[d][f"req_{x}"] for d in nl))
    row["null_hal_separable"] = int(sum(vs[d]["hal_separable"] for d in nl))
    row["null_any_pass"] = int(sum(len(res_at[d]) > 0 for d in nl))
    row["null_sp2"] = int(sum(c["sp2"] for _, c in cl))
    row["null_sp2_cl"] = int(sum(c["sp2_cl"] for _, c in cl))
    row["null_sp2_br"] = int(sum(c["sp2_br"] for _, c in cl))
    row["null_target"] = int(sum(c["target"] for _, c in cl))
    row["null_calls"] = [(float(d), bool(c["clcall"]), c["H"]) for d, c in cl]
    if keep_reads:
        row["_best_pred"] = best[2]
    return row


# ----------------------------------------------------------------------------------------------- extraction
SPECTRUM_COLS = ("sample_item_id", "datetime_utc")
#: partner peaks one extraction pass holds (a block of lines per pass over the spectra; a line whose own partners
#: exceed it is read alone): the extraction's memory is bounded by this, not by the number of spectra
PARTNER_BLOCK = 500_000
#: rows keyed per step while the spectrum order is built
_ORDER_STEP = 1 << 18


def _f64(series: pd.DataFrame, col: str) -> np.ndarray:
    """The column's own float array (a view, no copy) when it is a float column, else a float64 copy."""
    a = series[col].to_numpy()
    return a if a.dtype.kind == "f" else series[col].to_numpy(np.float64)


class _Spectra:
    """The series as spectra: `perm` holds its row positions spectrum by spectrum (the spectra in sorted key order,
    the rows of each sorted by m/z, ties in row order), `starts`/`ends` each spectrum's slice of `perm`. The same
    order and spectrum codes as one dense factorize of the key columns, a stable argsort of the code and a stable
    m/z argsort per spectrum; built step by step over the rows (a counting sort), so the order is the only array
    held per row."""

    def __init__(self, series: pd.DataFrame, cols, mz_col: str, height_col: str, sn_col: str):
        use = [c for c in cols if c in series.columns]
        if not use:
            raise HC0Error(f"HC0 extraction needs a spectrum key among {list(cols)}")
        self.mz, self.hh, self.ss = _f64(series, mz_col), _f64(series, height_col), _f64(series, sn_col)
        n = len(series)
        steps = [(a, min(a + _ORDER_STEP, n)) for a in range(0, n, _ORDER_STEP)]
        # per key column: its sorted uniques (pd.factorize's own order, missing values left out: code -1)
        idx, mult = [], []
        for c in use:
            u = pd.unique(pd.concat([pd.Series(pd.unique(series[c].iloc[a:b])) for a, b in steps],
                                    ignore_index=True))
            su = pd.factorize(u, sort=True)[1]
            idx.append(pd.Index(su))
            mult.append(len(su) + 1)                          # the column's max code + 2

        def key(a, b):
            k = None
            for c, ix_, m in zip(use, idx, mult):
                kc = np.asarray(ix_.get_indexer(series[c].iloc[a:b]), np.int64)
                k = kc if k is None else k * m + kc
            return k

        U = np.unique(np.concatenate([np.unique(key(a, b)) for a, b in steps]))   # the spectra, in key order
        cnt = np.zeros(len(U), np.int64)
        for a, b in steps:
            cnt += np.bincount(np.searchsorted(U, key(a, b)), minlength=len(U))
        self.ends = np.cumsum(cnt)
        self.starts = self.ends - cnt
        self.perm = np.empty(n, np.int32 if n < 2 ** 31 else np.int64)
        cur = self.starts.copy()
        for a, b in steps:                                    # stable counting sort, rows in row order
            sc = np.searchsorted(U, key(a, b))
            o = np.argsort(sc, kind="stable")
            g = sc[o]
            first = np.searchsorted(g, g, "left")
            self.perm[cur[g] + (np.arange(len(g)) - first)] = a + o
            cur += np.bincount(sc, minlength=len(U))
        for s0, s1 in zip(self.starts, self.ends):
            ix = self.perm[s0:s1]
            ix[:] = ix[np.argsort(self.mz[ix], kind="stable")]

    def __len__(self) -> int:
        return len(self.starts)

    def spectrum(self, s: int, a: int | None = None, b: int | None = None):
        """(m/z, height, S/N) of spectrum `s` as float64, sorted by m/z (`a`, `b`: that slice of `perm` only)."""
        ix = self.perm[self.starts[s] if a is None else a:self.ends[s] if b is None else b]
        return (self.mz[ix].astype(np.float64, copy=False), self.hh[ix].astype(np.float64, copy=False),
                self.ss[ix].astype(np.float64, copy=False))

    def _first(self, above) -> np.ndarray:
        """Per spectrum, the first position of `perm` in its slice whose m/z satisfies `above` (monotone over the
        sorted spectrum, a missing m/z, sorted last, satisfying it), else the slice's end: one vectorised binary
        search over every spectrum at once."""
        lo, hi = self.starts.copy(), self.ends.copy()
        act = np.flatnonzero(lo < hi)
        while len(act):
            mid = (lo[act] + hi[act]) // 2
            ok = above(self.mz[self.perm[mid]])
            hi[act[ok]] = mid[ok]
            lo[act[~ok]] = mid[~ok] + 1
            act = act[lo[act] < hi[act]]
        return lo

    def window(self, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        """Per spectrum, the slice of `perm` holding exactly its rows with lo <= m/z <= hi."""
        return self._first(lambda v: ~(v < lo)), self._first(lambda v: ~(v <= hi))


def _own(m, h, sn, ms, tol):
    """The lines (positions in `ms`) whose own tallest peak in this spectrum within `tol` has S/N >= 20, and the
    peak's position in the spectrum."""
    a = np.searchsorted(m, ms - tol, "left")
    b = np.searchsorted(m, ms + tol, "right")
    has = np.flatnonzero(b > a)
    if not len(has):
        return has, has
    best = a[has].copy()
    multi = np.flatnonzero(b[has] - a[has] > 1)
    for j in multi:
        best[j] = a[has[j]] + int(np.argmax(h[a[has[j]]:b[has[j]]]))
    ok = sn[best] >= SN_KEEP
    return has[ok], best[ok]


def _bands(m, mM):
    """Per band of BAND_J: (first position, count) of the partner peaks of each own peak at `mM`."""
    for j in BAND_J:
        lo, hi = j * BAND_STEP - BAND_HALF, j * BAND_STEP + BAND_HALF
        a2 = np.searchsorted(m, mM + lo, "left")
        b2 = np.searchsorted(m, mM + hi, "right")
        yield a2, (b2 - a2).clip(0)


def _counts(S: _Spectra, ms, tol):
    """Per sorted line: its S/N >= 20 records and its band partner peaks over all spectra."""
    rec = np.zeros(len(ms), np.int64)
    part = np.zeros(len(ms), np.int64)
    for s in range(len(S)):
        m, h, sn = S.spectrum(s)
        has, best = _own(m, h, sn, ms, tol)
        if not len(has):
            continue
        rec[has] += 1
        mM = m[best]
        tot = np.zeros(len(has), np.int64)
        for _a2, c in _bands(m, mM):
            tot += c
        part[has] += tot
    return rec, part


def _block(S: _Spectra, sel, ms, tol, lo_ord):
    """{line index: Parent} of the sorted lines `sel` (ascending), in one pass over the spectra (the per-line content
    and order of the one-pass extraction: records by spectrum, partners by spectrum, band, then m/z)."""
    msb, tlb, lob = ms[sel], tol[sel], lo_ord[sel]
    R_pid, R_sp, R_h, R_sn = [], [], [], []
    Q_rec, Q_d, Q_h = [], [], []
    nrec = 0
    fin = np.isfinite(msb)
    if not fin.any():
        return {}
    # each spectrum read over the block's reach only: every own window and every band of the block's lines
    # (+ 1 mDa) lies inside it, so every position found inside the slice is the whole spectrum's less its start
    pad = 1e-3
    wa, wb = S.window(float(np.min((msb - tlb)[fin])) + min(BAND_J) * BAND_STEP - BAND_HALF - pad,
                      float(np.max((msb + tlb)[fin])) + max(BAND_J) * BAND_STEP + BAND_HALF + pad)
    for spec in np.flatnonzero(wb > wa):
        spec = int(spec)
        m, h, sn = S.spectrum(spec, wa[spec], wb[spec])
        has, best = _own(m, h, sn, msb, tlb)
        if not len(has):
            continue
        rid = np.arange(nrec, nrec + len(has))
        nrec += len(has)
        R_pid.append(lob[has])
        R_sp.append(np.full(len(has), spec, np.int64))
        R_h.append(h[best])
        R_sn.append(sn[best])
        mM = m[best]
        for a2, c in _bands(m, mM):
            tot = int(c.sum())
            if not tot:
                continue
            idx = np.arange(tot) + np.repeat(a2 - (np.cumsum(c) - c), c)
            Q_rec.append(np.repeat(rid, c))
            Q_d.append(m[idx] - np.repeat(mM, c))
            Q_h.append(h[idx])
    if not R_pid:
        return {}
    pid = np.concatenate(R_pid)
    rsp, rh, rsn = np.concatenate(R_sp), np.concatenate(R_h), np.concatenate(R_sn)
    del R_pid, R_sp, R_h, R_sn
    qrec = np.concatenate(Q_rec) if Q_rec else np.zeros(0, np.int64)
    del Q_rec
    qd = np.concatenate(Q_d) if Q_d else np.zeros(0)
    del Q_d
    qh = np.concatenate(Q_h) if Q_h else np.zeros(0)
    del Q_h
    out: dict[int, Parent] = {}
    order = np.argsort(pid, kind="stable")
    qorder = np.argsort(pid[qrec], kind="stable") if len(qrec) else np.zeros(0, np.int64)
    qpid = pid[qrec][qorder] if len(qrec) else np.zeros(0, np.int64)
    upid, first, cnt = np.unique(pid[order], return_index=True, return_counts=True)
    loc = np.empty(nrec, np.int64)                  # a record's index inside its own line's spectra
    loc[order] = np.arange(nrec) - np.repeat(first, cnt)
    for u, f, n in zip(upid, first, cnt):
        if n < N20_MIN:
            continue
        recs = order[f:f + n]
        qa, qb = np.searchsorted(qpid, u, "left"), np.searchsorted(qpid, u, "right")
        qi = qorder[qa:qb]
        out[int(u)] = Parent(rsp[recs], rh[recs], rsn[recs], loc[qrec[qi]], qd[qi], qh[qi])
    return out


def iter_parents(series: pd.DataFrame, line_mz, *, spectrum_cols=SPECTRUM_COLS, mz_col="mz", height_col="height",
                 sn_col="signal_to_noise", only=None, block: int = PARTNER_BLOCK):
    """(line index, Parent) for every line with >= N20_MIN spectra whose own tallest peak within max(0.3 mDa,
    2.5 ppm) has S/N >= 20, in ascending line index (`only`: those line indices alone). One counting pass, then one
    pass per block of lines holding at most `block` partner peaks (a larger line alone): the memory held is the
    spectrum order (one row position per row) and one block, independent of the number of spectra per line set."""
    mp = np.asarray(line_mz, np.float64)
    if not len(series) or not len(mp):
        return
    S = _Spectra(series, spectrum_cols, mz_col, height_col, sn_col)
    lo_ord = np.argsort(mp, kind="stable")
    ms = mp[lo_ord]
    tol = np.maximum(OWN_TOL_DA, OWN_TOL_PPM * 1e-6 * ms)
    inv = np.empty(len(mp), np.int64)
    inv[lo_ord] = np.arange(len(mp))
    want = np.ones(len(mp), bool)
    if only is not None:
        want[:] = False
        want[np.asarray(list(only), np.int64)] = True
        sub = np.flatnonzero(want[lo_ord])
        rec_s, part_s = _counts(S, ms[sub], tol[sub])
        rec, part = np.zeros(len(mp), np.int64), np.zeros(len(mp), np.int64)
        rec[lo_ord[sub]], part[lo_ord[sub]] = rec_s, part_s
    else:
        rec_s, part_s = _counts(S, ms, tol)
        rec, part = np.empty(len(mp), np.int64), np.empty(len(mp), np.int64)
        rec[lo_ord], part[lo_ord] = rec_s, part_s
    del rec_s, part_s
    lines = np.flatnonzero(want & (rec >= N20_MIN))
    i = 0
    while i < len(lines):
        j, acc = i, 0
        while j < len(lines) and (j == i or acc + int(part[lines[j]]) <= block):
            acc += int(part[lines[j]])
            j += 1
        sel = np.sort(inv[lines[i:j]])
        P = _block(S, sel, ms, tol, lo_ord)
        for u in sorted(P):
            yield u, P.pop(u)
        del P
        i = j


def extract(series: pd.DataFrame, line_mz, *, spectrum_cols=SPECTRUM_COLS, mz_col="mz", height_col="height",
            sn_col="signal_to_noise") -> dict[int, Parent]:
    """{line index: Parent} for every line with >= N20_MIN spectra whose own tallest peak within max(0.3 mDa,
    2.5 ppm) has S/N >= 20 (all of `iter_parents` held at once: a test and small-run reader; build_table streams)."""
    return dict(iter_parents(series, line_mz, spectrum_cols=spectrum_cols, mz_col=mz_col, height_col=height_col,
                             sn_col=sn_col))

# ----------------------------------------------------------------------------------------------- the line table
LOSSES = ("HBr", "HCl", "Br2")


def loss_mass(name: str) -> float:
    from peaky.chem import chemistry as C
    return {"HBr": C.M["H"] + C.M["Br"], "HCl": C.M["H"] + C.M["Cl"], "Br2": 2 * C.M["Br"]}[name]


def v4_spacing(profile) -> float | None:
    """The mass difference of the profile's neutral pair (cluster - bare), or None without a pair."""
    pair = tuple(getattr(profile, "neutral_pair", ()) or ())
    if len(pair) != 2:
        return None
    from peaky.chem import chemistry as C
    s = float(C.ion_mz(0.0, pair[1]) - C.ion_mz(0.0, pair[0]))
    if pair == ("[M+H]+", "[M+(CH4N2O)H]+") and abs(s - V4_SPACING_PREREG) > V4_SPACING_TOL_DA:
        raise HC0Error(f"uronium pair spacing {s:.6f} is not the pre-registered {V4_SPACING_PREREG}")
    return s


@dataclasses.dataclass
class HCTable:
    """One run's HC0 read: `lines` (one row per kept line), the reads a later stage uses (`parents`: build_table
    keeps only the lines `slim()` keeps, i.e. lines requiring an element, targets and parents of targets), V4
    `pairs`, the associated-line records `assoc` and the (b) dispatch."""
    lines: pd.DataFrame
    res: dict
    charge: int = 1
    parents: dict = dataclasses.field(default_factory=dict)
    pairs: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)
    spacing: float | None = None
    assoc: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)
    switches: dict = dataclasses.field(default_factory=dict)

    def slim(self) -> "HCTable":
        keep = {i: p for i, p in self.parents.items() if self._keep_read(i)}
        return dataclasses.replace(self, parents=keep)

    def _keep_read(self, i) -> bool:
        L = self.lines
        if i not in L.index:
            return False
        r = L.loc[i]
        return bool(any(r[f"req_{x}"] for x in ELEMENTS) or r["is_target_b"] or r.get("_parent_of_target", False))

    @property
    def targets_before_r4(self) -> pd.DataFrame:
        return self.lines[self.lines["is_target_b"].astype(bool)]

    @property
    def dispatch(self) -> pd.DataFrame:
        T = self.targets_before_r4
        if not len(self.assoc):
            return T
        out = set(self.assoc.loc[self.assoc["associated"] | self.assoc["held"], "target_mz"].round(6))
        return T[~T["mz"].round(6).isin(out)]


def _corr_log(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.log(np.asarray(a, float)), np.log(np.asarray(b, float))
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _both(p: Parent, q: Parent):
    """Heights of two lines over the spectra holding both (their S/N >= 20 records)."""
    common, ia, ib = np.intersect1d(p.sp, q.sp, assume_unique=False, return_indices=True)
    return p.hM[ia], q.hM[ib]


def lighter_sibling(p: Parent, mz: float, res: dict) -> dict:
    fw = fwhm(mz, res)
    out = {"lighter_sibling": False}
    for k in (1, 2):
        c, half = -k * SIB_STEP, fw / 2 + SIB_PAD_DA * k
        q, dd = p.read(c - half, c + half)
        det = np.isfinite(dd)
        share = float(det.mean()) if p.n else 0.0
        ratio = float(np.median(q[det])) if det.any() else 0.0
        out[f"sib_share{k}"], out[f"sib_ratio{k}"] = share, ratio
        if share >= SIB_SHARE and ratio >= SIB_RATIO:
            out["lighter_sibling"] = True
    return out


def child_map(lines: pd.DataFrame, parents: dict, res: dict) -> dict:
    """{child index: '<parent mz>+<k>'}: X sits at Y + Y's best blended +k apex within the apex tolerance, X/Y passes
    the M+k band at p >= 10 and r(log h) >= 0.7 over >= 5 spectra holding both; Y halogen-like (best carries Cl
    or Br)."""
    out: dict = {}
    mzs = lines["mz"].to_numpy(float)
    order = np.argsort(mzs, kind="stable")
    ms = mzs[order]
    for iy in lines.index[np.argsort(mzs, kind="stable")]:
        Y = lines.loc[iy]
        pr = Y.get("_best_pred")
        if not isinstance(pr, dict) or not (Y["best_ncl"] or Y["best_nbr"]):
            continue
        py = parents[iy]
        for k in (2, 4, 6):
            b = pr.get(k)
            if b is None:
                continue
            pos, tol = float(Y["mz"]) + b["apex"], c_tol(b["fw"])
            p = Y["sn_med"] * b["apexR"]
            if p < S_TEST:
                continue
            a_, b_ = np.searchsorted(ms, pos - tol, "left"), np.searchsorted(ms, pos + tol, "right")
            for ix in lines.index[order[a_:b_]]:
                if ix == iy or ix in out:
                    continue
                hy, hx = _both(py, parents[ix])
                if len(hx) < N20_MIN:
                    continue
                lr = math.log(max(float(np.median(hx / hy)), 1e-4) / b["apexR"])
                if abs(lr - float(c_bias(p))) > float(w_tol(p)):
                    continue
                if not (_corr_log(hx, hy) >= CHILD_R_MIN):
                    continue
                out[ix] = f"{float(Y['mz']):.4f}+{k}"
    return out


def v4_pairs(lines: pd.DataFrame, spacing: float | None) -> pd.DataFrame:
    """The pre-registered V4 pairs: L1 < L2 with |(L2 - L1) - spacing| <= 1 ppm of L2; real at d = 0 when both
    lines carry a Cl call with the same halogen set; N-same over the offsets kept for both, N-indep over d1 x d2."""
    cols = ["i1", "i2", "mz1", "mz2", "real", "H", "same_trials", "same_hits", "indep_trials", "indep_hits"]
    if spacing is None or not len(lines):
        return pd.DataFrame(columns=cols)
    mz = lines["mz"].to_numpy(float)
    order = np.argsort(mz, kind="stable")
    ms, idx = mz[order], lines.index.to_numpy()[order]
    rows = []
    for a, m1 in enumerate(ms):
        tgt = m1 + spacing
        lo, hi = np.searchsorted(ms, tgt - 2e-6 * tgt, "left"), np.searchsorted(ms, tgt + 2e-6 * tgt, "right")
        for b in range(max(lo, a + 1), hi):
            if abs((ms[b] - m1) - spacing) > V4_TOL_PPM * 1e-6 * ms[b]:
                continue
            L1, L2 = lines.loc[idx[a]], lines.loc[idx[b]]
            c1, c2 = {d: (c, h) for d, c, h in L1["null_calls"]}, {d: (c, h) for d, c, h in L2["null_calls"]}
            real = bool(L1["clcall"] and L2["clcall"] and L1["H"] == L2["H"])
            sh = sorted(set(c1) & set(c2))
            sh_hits = sum(1 for d in sh if c1[d][0] and c2[d][0] and c1[d][1] == c2[d][1])
            ind_hits = sum(1 for x in c1.values() for y in c2.values() if x[0] and y[0] and x[1] == y[1])
            rows.append(dict(i1=idx[a], i2=idx[b], mz1=float(m1), mz2=float(ms[b]), real=real,
                             H=L1["H"] if real else "", same_trials=len(sh), same_hits=sh_hits,
                             indep_trials=len(c1) * len(c2), indep_hits=ind_hits))
    return pd.DataFrame(rows, columns=cols)


def associated_lines(lines: pd.DataFrame, parents: dict, *, assoc_on: bool) -> pd.DataFrame:
    """Per target, its co-present parent at +HBr / +HCl / +Br2 (1 ppm, >= 5 spectra holding both). R4 on: the
    associated-line test decides; R4 off: any such parent holds the target (threshold-free)."""
    cols = ["target_mz", "parent_mz", "loss", "n_both", "r", "ratio_med", "ratio_q25", "ratio_q75", "associated",
            "held", "associated_with", "record"]
    T = lines[lines["is_target_b"].astype(bool)]
    if not len(T):
        return pd.DataFrame(columns=cols)
    mz = lines["mz"].to_numpy(float)
    rows = []
    for it in T.index:
        t = float(lines.at[it, "mz"])
        cand = []
        for loss in LOSSES:
            pm = t + loss_mass(loss)
            for ip in lines.index[np.abs(mz - pm) <= ASSOC_PPM * 1e-6 * pm]:
                ht, hp = _both(parents[it], parents[ip])
                if len(ht) < ASSOC_MIN_SPECTRA:
                    continue
                q = ht / hp
                med, q25, q75 = (float(np.median(q)), float(np.quantile(q, 0.25)), float(np.quantile(q, 0.75)))
                r = _corr_log(ht, hp)
                ok = bool(r >= ASSOC_R_MIN and q25 >= (1 - ASSOC_IQR) * med and q75 <= (1 + ASSOC_IQR) * med)
                cand.append(dict(target_mz=t, parent_mz=float(lines.at[ip, "mz"]), loss=loss, n_both=len(ht), r=r,
                                 ratio_med=med, ratio_q25=q25, ratio_q75=q75, _ok=ok))
        if not cand:
            continue
        if assoc_on:
            hit = [c for c in cand if c["_ok"]]
            c = (hit or cand)[0]
            a = bool(hit)
            rec = ("a fragment or co-emitted product of the parent (an associated line)" if a else
                   "parent co-present; the associated-line test does not hold: dispatched")
            rows.append({**{k: v for k, v in c.items() if k != "_ok"}, "associated": a, "held": False,
                         "associated_with": f"{c['parent_mz']:.4f}-{c['loss']}" if a else "", "record": rec})
        else:
            c = cand[0]
            rows.append({**{k: v for k, v in c.items() if k != "_ok"}, "associated": False, "held": True,
                         "associated_with": "",
                         "record": "held: a possible fragment or co-emitted product of the parent (R4 off)"})
    return pd.DataFrame(rows, columns=cols)


def build_table(series: pd.DataFrame, line_mz, *, resolution: dict, charge: int = 1, reagent_mz=(),
                spacing: float | None = None, sw: dict | None = None,
                spectrum_cols=SPECTRUM_COLS) -> HCTable:
    """The HC0 table of one run from its per-peak series and its lines (in-run: the unit centres; retro: the
    rule units' m/z)."""
    sw = switches() if sw is None else dict(sw)
    mp = np.asarray(line_mz, float)
    if len(reagent_mz) and len(mp):
        rg = np.sort(np.asarray(reagent_mz, float))
        tol = np.maximum(OWN_TOL_DA, OWN_TOL_PPM * 1e-6 * mp)
        j = np.clip(np.searchsorted(rg, mp), 1, len(rg)) if len(rg) > 1 else np.zeros(len(mp), int)
        near = np.minimum(np.abs(rg[np.clip(j - 1, 0, len(rg) - 1)] - mp), np.abs(rg[np.clip(j, 0, len(rg) - 1)] - mp))
        mp = mp[near > tol]
    rows, parents, line_of = [], {}, []
    for i, p in iter_parents(series, mp, spectrum_cols=spectrum_cols):
        r = read_line(p, float(mp[i]), resolution, charge=charge)
        r.update(lighter_sibling(p, float(mp[i]), resolution))
        rows.append(r)
        line_of.append(i)
        # the reads a later stage may use (slim()'s set; a parent of a target is read again below); every other
        # line keeps its own heights alone (the child map and the associated lines read nothing else)
        parents[len(rows) - 1] = (p if bool(r["is_target_b"]) or any(r[f"req_{x}"] for x in ELEMENTS)
                                  else _Heights(p))
        del p
    L = pd.DataFrame(rows)
    if not len(L):
        return HCTable(lines=L, res=dict(resolution), charge=charge, spacing=spacing, switches=sw)
    ch = child_map(L, parents, resolution)
    L["child_of"] = [ch.get(i, "") for i in L.index]
    L["is_target_b"] = L["is_target_b"].astype(bool) & (L["child_of"] == "")
    L["testable6"] = L["testable6"].astype(bool)
    pairs = v4_pairs(L, spacing)
    L["v4_partner"] = ""
    for r in pairs[pairs["real"]].itertuples():
        L.at[r.i1, "v4_partner"] = f"{r.mz2:.4f}" if not L.at[r.i1, "v4_partner"] else L.at[r.i1, "v4_partner"]
        L.at[r.i2, "v4_partner"] = f"{r.mz1:.4f}" if not L.at[r.i2, "v4_partner"] else L.at[r.i2, "v4_partner"]
    A = associated_lines(L, parents, assoc_on=sw.get("assoc") == "1")
    L["associated_with"] = ""
    L["_parent_of_target"] = False
    for r in A.itertuples():
        i = L.index[(L["mz"] - r.target_mz).abs() < 1e-9]
        L.loc[i, "associated_with"] = r.associated_with
        L.loc[(L["mz"] - r.parent_mz).abs() < 1e-9, "_parent_of_target"] = True
    table = HCTable(lines=L, res=dict(resolution), charge=charge, pairs=pairs, spacing=spacing, assoc=A, switches=sw)
    keep = [k for k in parents if table._keep_read(k)]
    again = {line_of[k]: k for k in keep if isinstance(parents[k], _Heights)}
    full = {k: parents[k] for k in keep if not isinstance(parents[k], _Heights)}
    del parents
    if again:
        for i, p in iter_parents(series, mp, spectrum_cols=spectrum_cols, only=list(again)):
            full[again[i]] = p
    table.parents = {k: full[k] for k in sorted(full)}
    return table


def float_column(series: pd.DataFrame, col: str) -> np.ndarray:
    """`series[col].to_numpy(dtype=float, na_value=np.nan)` without its copy when the column is float64 already."""
    a = series[col].to_numpy()
    return a if a.dtype == np.float64 else series[col].to_numpy(dtype=float, na_value=np.nan)


def unit_lines(units, mz, height, sn, min_sn: float) -> pd.DataFrame:
    """The in-run lines (S1): one row per selection unit with a row at S/N >= `min_sn` (the coverage rule's
    universe, sampling.bright_rule), `unit_mz` the height-weighted mean m/z over the unit's rows with height > 0
    (the rule's own `unit_mz`, which tables/rule_units.csv records for the retro route); sorted by unit_mz.
    Read in _ORDER_STEP-row steps: each unit's sums accumulate row by row in row order (np.add.at, the same
    sequence of additions as one np.bincount over the whole series), so nothing per row is held."""
    u_all, h_all, m_all, s_all = np.asarray(units), np.asarray(height), np.asarray(mz), np.asarray(sn)
    n = len(u_all)
    steps = [(a, min(a + _ORDER_STEP, n)) for a in range(0, n, _ORDER_STEP)]

    def step(a, b):
        u = np.asarray(u_all[a:b], dtype=np.int64)
        h = np.asarray(h_all[a:b], dtype=float)
        m = np.asarray(m_all[a:b], dtype=float)
        return u, h, m, (u >= 0) & (h > 0) & np.isfinite(m)

    bright = []
    for a, b in steps:
        u, _h, _m, ok = step(a, b)
        br = ok & (np.nan_to_num(np.asarray(s_all[a:b], dtype=float), nan=-np.inf) >= float(min_sn))
        bright.append(np.unique(u[br]))
    bu = np.unique(np.concatenate(bright)) if bright else np.zeros(0, np.int64)
    del bright
    w = np.zeros(len(bu))
    hs = np.zeros(len(bu))
    for a, b in steps:
        u, h, m, ok = step(a, b)
        sub = ok & np.isin(u, bu)
        inv = np.searchsorted(bu, u[sub])
        np.add.at(w, inv, m[sub] * h[sub])
        np.add.at(hs, inv, h[sub])
    out = pd.DataFrame({"unit": bu, "unit_mz": w / np.where(hs > 0, hs, np.nan)})
    return out.sort_values("unit_mz", kind="mergesort").reset_index(drop=True)


def reagent_line_mz(profile) -> list:
    """The reagent ions and clusters of a profile (chem.reagents' cluster library for its adducts), whose lines
    HC0 does not keep; [] for a profile without a library."""
    from peaky.chem import reagents as RG
    key = RG.reagent_for_adducts(list(getattr(profile, "adducts", None) or []))
    return sorted(float(m) for _lab, m, _f in RG.build_library(key)) if key else []


# ----------------------------------------------------------------------------------------------- worker state
@dataclasses.dataclass(frozen=True)
class Dispatch:
    """What a worker needs for the whole-cluster route: the dispatched targets and their reads (picklable)."""
    targets: tuple
    parents: dict
    res: dict
    charge: int
    switches: dict
    held: tuple = ()
    associated: tuple = ()


_STATE: Dispatch | None = None


def dispatch_state(table: HCTable) -> Dispatch | None:
    """The (b) dispatch list of a table (with its associated and held targets), or None when the table has no
    target before R4."""
    if not len(table.targets_before_r4):
        return None
    D = table.dispatch
    tg = tuple(dict(mz=float(r.mz), n_cl=int(r.best_ncl), n_br=int(r.best_nbr), set=str(r.H),
                    score=float(r.best_score), n20=int(r.n20)) for r in D.itertuples())
    par = {float(table.lines.at[i, "mz"]): table.parents[i] for i in D.index if i in table.parents}
    A = table.assoc
    held = tuple(A.loc[A["held"], "target_mz"]) if len(A) else ()
    asc = tuple(A.loc[A["associated"], "target_mz"]) if len(A) else ()
    return Dispatch(targets=tg, parents=par, res=dict(table.res), charge=table.charge, switches=dict(table.switches),
                    held=held, associated=asc)


def set_table(state) -> None:
    """Install the worker HC0 state (a Dispatch, an HCTable or None)."""
    global _STATE
    _STATE = dispatch_state(state) if isinstance(state, HCTable) else state


def clear_table() -> None:
    set_table(None)


def state() -> Dispatch | None:
    return _STATE


def targets() -> tuple:
    return _STATE.targets if _STATE is not None else ()


def target_at(mz: float, tol_ppm: float = LINE_TOL_PPM) -> dict | None:
    for t in targets():
        if abs(t["mz"] - float(mz)) <= tol_ppm * 1e-6 * t["mz"]:
            return t
    return None


def target_pass(mz: float, n_br: int, n_cl: int, tol_ppm: float = LINE_TOL_PPM) -> dict | None:
    """The HC0 target pass at a row's line for its ion's (Br, Cl) set: None without worker state or without a target
    at the line; else {kind: 'supported' | 'refuted', why, score, n20}."""
    t = target_at(mz, tol_ppm)
    if t is None:
        return None
    ok = int(n_br) == t["n_br"] and int(n_cl) == t["n_cl"]
    st = f"Br{t['n_br']}Cl{t['n_cl']}"
    why = f"whole-cluster HC0 read {st}, score {t['score']:.2f}, n20 {t['n20']}"
    return dict(kind="supported" if ok else "refuted", confirmed=ok, why=why, score=t["score"], n20=t["n20"],
                set=st)


def ion_test(mz: float, counts: dict, tol_ppm: float = LINE_TOL_PPM) -> dict | None:
    """An exact ion re-tested on the target line's reads: {state 'P'|'U'|'F', score, m2_testable} (None off a
    target)."""
    t = target_at(mz, tol_ppm)
    if t is None or _STATE is None or t["mz"] not in _STATE.parents:
        return None
    p = _STATE.parents[t["mz"]]
    pr = predict_ion(counts, _STATE.res, _STATE.charge)
    if pr[2] is None:
        return dict(state="F", score=float("inf"), m2_testable=False)
    m = measure(p, pr, 0.0, {})
    stt, sc = test3(pr, m, p.sn_med)
    return dict(state=stt, score=sc, m2_testable=_testable(p.sn_med, pr[2], m[2]))


def replay_state() -> dict | None:
    """The replay-state entry (io/replay.py `_state_inputs`): present only when >= 1 target existed before R4."""
    s = _STATE
    if s is None:
        return None
    tg = [t["mz"] for t in s.targets] + list(s.associated) + list(s.held)
    if not tg:
        return None
    return {"targets_before_R4": sorted(round(float(x), 6) for x in tg),
            "associated": sorted(round(float(x), 6) for x in s.associated),
            "held": sorted(round(float(x), 6) for x in s.held), "switches": dict(s.switches)}


# ----------------------------------------------------------------------------------------------- nulls
def ub95_binom(k: int, n: int) -> float:
    """The exact one-sided 95 % binomial (Clopper-Pearson) upper bound, beta.ppf(0.95, k + 1, n - k); NaN at n = 0
    (closed for every consumer)."""
    from scipy.stats import beta
    k, n = int(k), int(n)
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(beta.ppf(0.95, k + 1, n - k))


def ub95_r_class(k: int, n: int) -> float:
    """The R-class bound exactly as the pre-registered three-way reading: beta.ppf(0.95, k + 1, n - k), 1.0 at 0
    trials."""
    return 1.0 if int(n) <= 0 else ub95_binom(k, n)


def ub95_r_tw(trials: int, hits: int) -> float | None:
    """R-tw: the bound on the trial-weighted mean class rate by test inversion of the joint 0-hit event. At 0 hits it
    equals the plain binomial bound at N, 1 - 0.05^(1/N); at hits > 0 it is undefined as defined (None, closed)."""
    if int(hits) > 0 or int(trials) <= 0:
        return None
    return 1.0 - 0.05 ** (1.0 / int(trials))


R_TW_UNDEFINED = "R-tw undefined at k > 0 (as defined)"


def icc(k, m) -> tuple[float, float]:
    """One-way ANOVA intraclass correlation of per-cluster hit counts k over cluster sizes m (clusters of size <= 1
    dropped), and the mean cluster size: the pre-registered estimator."""
    k, m = np.asarray(k, float), np.asarray(m, float)
    keep = m > 1
    k, m = k[keep], m[keep]
    N, g = m.sum(), len(m)
    if g < 2 or k.sum() == 0:
        return 0.0, float(m.mean()) if len(m) else 0.0
    p = k.sum() / N
    msb = ((k - m * p) ** 2 / m).sum() / (g - 1)
    msw = (k - k ** 2 / m).sum() / (N - g)
    m0 = (N - (m ** 2).sum() / N) / (g - 1)
    den = msb + (m0 - 1) * msw
    r = (msb - msw) / den if den > 0 else 0.0
    return max(float(r), 0.0), float(m.mean())


def clustered_null(k, m) -> dict:
    """trials, hits, rho, deff, n_eff and ub95 at floor(n_eff) for per-cluster hits k over sizes m."""
    k, m = np.asarray(k, float), np.asarray(m, float)
    rho, mbar = icc(k, m)
    deff = 1 + (mbar - 1) * rho
    tr, hits = int(m.sum()), int(k.sum())
    ne = tr / deff if deff > 0 else float(tr)
    u = ub95_binom(hits, int(np.floor(ne))) if tr else float("nan")
    return dict(trials=tr, hits=hits, rho=rho, deff=deff, n_eff=ne, ub95=u)


def _num(x):
    x = float(x)
    return None if x != x else x


def a_class_map(lines: pd.DataFrame, el: str) -> dict:
    """A-class: over ALL lines, per offset class c (n_null): trials = sum n_null, hits = sum null_req_X, ub95 the
    exact one-sided 95 % bound (None at 0 trials)."""
    out = {}
    if not len(lines):
        return out
    for c, G in lines.groupby(lines["n_null"].astype(int), sort=True):
        t, h = int(G["n_null"].sum()), int(G[f"null_req_{el}"].sum())
        out[str(int(c))] = dict(lines=int(len(G)), trials=t, hits=h, ub95=_num(ub95_binom(h, t)))
    return out


def r_class_map(lines: pd.DataFrame, el: str) -> dict:
    """R-class: over the CARRYING lines only (carry_X), per offset class: lines, trials, hits, ub95 (1.0 at 0)."""
    out = {}
    if not len(lines) or f"carry_{el}" not in lines:
        return out
    C_ = lines[lines[f"carry_{el}"].astype(bool)]
    for c, G in C_.groupby(C_["n_null"].astype(int), sort=True):
        t, h = int(G["n_null"].sum()), int(G[f"null_req_{el}"].sum())
        out[str(int(c))] = dict(lines=int(len(G)), trials=t, hits=h, ub95=ub95_r_class(h, t))
    return out


def r_tw_value(lines: pd.DataFrame, el: str) -> dict:
    if not len(lines) or f"carry_{el}" not in lines:
        return dict(trials=0, hits=0, ub95=None)
    C_ = lines[lines[f"carry_{el}"].astype(bool)]
    t, h = int(C_["n_null"].sum()), int(C_[f"null_req_{el}"].sum())
    out = dict(trials=t, hits=h, ub95=ub95_r_tw(t, h))
    if h > 0:
        out["note"] = R_TW_UNDEFINED
    return out


def row_trials(lines: pd.DataFrame, merged: pd.DataFrame | None) -> pd.DataFrame:
    """Per HC0 line: n_null, null_req_X and carry_X (an Assigned/Candidate merged row whose ion carries X within
    1 ppm of mz_trace, else mz) and carry_hal2 (its ion carries Cl + Br >= 2). One function for S3b and the
    reference builder."""
    cols = ["mz", "n_null"] + [f"null_req_{x}" for x in ELEMENTS]
    out = lines[cols].copy().reset_index(drop=True) if len(lines) else pd.DataFrame(columns=cols)
    for x in ELEMENTS:
        out[f"carry_{x}"] = False
    out["carry_hal2"] = False
    if merged is None or not len(merged) or not len(out):
        return out
    from peaky.batch import iso_checks as IC
    M = merged[merged["tier"].astype(str).isin(["Assigned", "Candidate"])]
    if not len(M):
        return out
    pos = M["mz"].to_numpy(float)
    if "mz_trace" in M.columns:
        tr = pd.to_numeric(M["mz_trace"], errors="coerce").to_numpy(float)
        pos = np.where(np.isfinite(tr), tr, pos)
    ionc = M["ion_formula"] if "ion_formula" in M.columns else pd.Series([None] * len(M), index=M.index)
    ions = [IC.ion_counts(str(n), str(a), i) or {} for n, a, i in zip(M["neutral_formula"], M["adduct"], ionc)]
    car = {x: np.array([io.get(x, 0) >= 1 for io in ions], bool) for x in ELEMENTS}
    hal2 = np.array([io.get("Cl", 0) + io.get("Br", 0) >= 2 for io in ions], bool)
    lm = out["mz"].to_numpy(float)
    for j, m in enumerate(lm):
        w = np.abs(pos - m) <= m * 1e-6
        if not w.any():
            continue
        for x in ELEMENTS:
            out.at[j, f"carry_{x}"] = bool((w & car[x]).any())
        out.at[j, "carry_hal2"] = bool((w & hal2).any())
    return out


# ----------------------------------------------------------------------------------------------- reference
REFERENCE_SCHEMA = "hc0-reference/1"
#: the writer's model generation, stamped into every reference it builds and compared at load: the per-line nulls a
#: reference carries were read on one fine-structure model and are not comparable across models. hc0-model/1 (writer
#: 1.0.0: iso_checks.fine_structure; its references carry no stamp), hc0-model/2 (1.1.0 on: the pre-registered model).
#: A reference without the stamp, or with another generation, is refused (rebuild it on this writer).
MODEL_GENERATION = "hc0-model/2"
REF_LINE_COLS = (["mz", "n_null"] + [f"null_req_{x}" for x in ELEMENTS]
                 + ["null_sp2", "null_sp2_cl", "null_sp2_br", "null_target"])
REF_CARRY_COLS = [f"carry_{x}" for x in ELEMENTS] + ["carry_hal2"]
REF_PAIR_COLS = ["mz1", "mz2", "same_trials", "same_hits", "indep_trials", "indep_hits"]


@dataclasses.dataclass
class RefSet:
    """One reference spectrum set: its identity, its recorded switch state, its per-line null counts (and carries,
    when built from the current code's own ledgers) and its V4 pairs."""
    name: str
    sample_ids: tuple
    lines: pd.DataFrame
    pairs: pd.DataFrame
    switches: dict | None = None
    run_dir: str = ""
    run_key: str = ""
    rows_tree: str = ""

    @property
    def has_carries(self) -> bool:
        return all(c in self.lines.columns for c in REF_CARRY_COLS)

    def to_json(self) -> dict:
        cols = [c for c in REF_LINE_COLS + REF_CARRY_COLS if c in self.lines.columns]
        return dict(name=self.name, sample_ids=sorted(str(s) for s in self.sample_ids), run_dir=self.run_dir,
                    run_key=self.run_key, rows_tree=self.rows_tree, switches=self.switches,
                    lines={c: [(bool(v) if c.startswith("carry") else (float(v) if c == "mz" else int(v)))
                               for v in self.lines[c]] for c in cols},
                    pairs={c: [(float(v) if c.startswith("mz") else int(v)) for v in self.pairs[c]]
                           for c in REF_PAIR_COLS if c in self.pairs.columns})

    @classmethod
    def from_json(cls, d: dict) -> "RefSet":
        return cls(name=d["name"], sample_ids=tuple(str(s) for s in d.get("sample_ids", ())),
                   lines=pd.DataFrame(d.get("lines") or {c: [] for c in REF_LINE_COLS}),
                   pairs=pd.DataFrame(d.get("pairs") or {c: [] for c in REF_PAIR_COLS}),
                   switches=d.get("switches"), run_dir=d.get("run_dir", ""), run_key=d.get("run_key", ""),
                   rows_tree=d.get("rows_tree", ""))


@dataclasses.dataclass
class Reference:
    sets: list
    declared_switches: dict | None = None
    sha256: str = ""
    path: str = ""

    def to_json(self) -> dict:
        return dict(schema=REFERENCE_SCHEMA, builder_version=__version__, model_generation=MODEL_GENERATION,
                    declared_switches=self.declared_switches,
                    sets=[s.to_json() for s in self.sets])

    def write(self, path: str) -> str:
        body = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":")).encode()
        with open(path, "wb") as fh:
            fh.write(body)
        self.sha256, self.path = hashlib.sha256(body).hexdigest(), path
        return self.sha256

    @classmethod
    def load(cls, path: str) -> "Reference":
        with open(path, "rb") as fh:
            body = fh.read()
        name = os.path.basename(path)
        try:
            d = json.loads(body)
        except ValueError as e:                  # JSONDecodeError, UnicodeDecodeError
            raise HC0Error(f"{name}: not an {REFERENCE_SCHEMA} file: not valid JSON ({type(e).__name__}: {e})"
                           ) from None
        if not isinstance(d, dict):
            raise HC0Error(f"{name}: not an {REFERENCE_SCHEMA} file: its top level is {type(d).__name__}, not an "
                           f"object")
        if d.get("schema") != REFERENCE_SCHEMA:
            raise HC0Error(f"{os.path.basename(path)}: not an {REFERENCE_SCHEMA} file")
        gen = d.get("model_generation")
        if gen != MODEL_GENERATION:
            raise HC0Error(f"{os.path.basename(path)}: built by writer model generation "
                           f"{gen if gen else 'none (no stamp: a reference built before the stamp, e.g. by 1.0.0)'} "
                           f"(builder {d.get('builder_version')}); this writer ({__version__}) runs model generation "
                           f"{MODEL_GENERATION}: its nulls are not comparable -- rebuild the reference on this writer")
        sets = d.get("sets")
        if not isinstance(sets, list) or not all(isinstance(s, dict) for s in sets):
            raise HC0Error(f"{name}: sets = {sets!r:.80} is not a list of set objects: a garbled reference")
        return cls(sets=[RefSet.from_json(s) for s in sets], declared_switches=d.get("declared_switches"),
                   sha256=hashlib.sha256(body).hexdigest(), path=path)


def reference_from_env() -> Reference | None:
    """The reference named by PEAKY_HC0_REFERENCE, or None. Loaded at run start by check_reference (every batch) and,
    in a run, read here only at S3b (write_in_run); S1 does not read it."""
    p = os.environ.get("PEAKY_HC0_REFERENCE", "").strip()
    return Reference.load(p) if p else None


def set_from_table(name: str, sample_ids, table: HCTable, merged: pd.DataFrame | None, *, switches_=None,
                   run_dir="", run_key="", rows_tree="") -> RefSet:
    """One set from a run's own HC0 table (+ its merged ledger for the carries): what S3b counts as its own set and
    what the reference builder writes per run."""
    L = table.lines
    lines = row_trials(L, merged) if len(L) else pd.DataFrame(columns=REF_LINE_COLS + REF_CARRY_COLS)
    for c in ("null_sp2", "null_sp2_cl", "null_sp2_br", "null_target"):
        lines[c] = L[c].to_numpy() if len(L) else []
    if merged is None:
        lines = lines.drop(columns=[c for c in REF_CARRY_COLS if c in lines.columns])
    pairs = table.pairs[REF_PAIR_COLS] if len(table.pairs) else pd.DataFrame(columns=REF_PAIR_COLS)
    return RefSet(name=name, sample_ids=tuple(str(s) for s in sample_ids), lines=lines.reset_index(drop=True),
                  pairs=pairs.reset_index(drop=True), switches=dict(table.switches if switches_ is None
                                                                    else switches_),
                  run_dir=run_dir, run_key=run_key, rows_tree=rows_tree)


@dataclasses.dataclass
class Basis:
    """Which sets a run's nulls stand on: `pattern` (SP2, V4, A-class, target null) and `rows` (the R-readings)."""
    pattern_sets: list
    row_sets: list
    pattern: str
    rows: str
    own_how: str
    mismatch: tuple = ()


def combine(reference: Reference | None, own: RefSet | None, live: dict) -> Basis:
    """The own-set / carry rule. Pattern nulls (SP2, V4, A-class, target): the reference carried; the run's own
    trials added only when its sample ids are disjoint from every reference set's. R-readings: a run whose sample-id
    set equals a reference set's recounts that set from its own ledger; a subset (or any overlap) carries; a
    disjoint run adds itself. The guard: when the live switch state differs from any carried set's recorded state,
    the R-reading row route is refused for every element (`mismatch` names the switches)."""
    if reference is None or not reference.sets:
        sets = [own] if own is not None else []
        return Basis(sets, sets, "own" if own is not None else "none", "own" if own is not None else "none",
                     "no reference: the run's own trials only")
    ids = set(own.sample_ids) if own is not None else set()
    same = [s for s in reference.sets if ids and set(s.sample_ids) == ids]
    overlap = [s for s in reference.sets if ids & set(s.sample_ids)]
    if own is not None and not overlap:
        pattern_sets, pattern, how = list(reference.sets) + [own], "carried+own", "disjoint run added as a set"
        row_sets, rows = list(reference.sets) + [own], "own"
    elif same:
        pattern_sets, pattern = list(reference.sets), "carried"
        row_sets = [own if s is same[0] else s for s in reference.sets]
        rows, how = "own", f"own-set recount of reference set {same[0].name}"
    else:
        pattern_sets, pattern = list(reference.sets), "carried"
        row_sets, rows = list(reference.sets), "carried"
        how = "run inside a reference set: carried" if own is not None else "reference only"
    carried = [s for s in row_sets if s is not own]
    mism = sorted({k for s in carried for k in set(live) | set(s.switches or {})
                   if s.switches is None or str((s.switches or {}).get(k)) != str(live.get(k))})
    return Basis(pattern_sets, row_sets, pattern, rows, how, tuple(mism))


def _concat_lines(sets: list) -> pd.DataFrame:
    fr = [s.lines for s in sets if len(s.lines)]
    return pd.concat(fr, ignore_index=True, sort=False) if fr else pd.DataFrame(columns=REF_LINE_COLS)


def _concat_pairs(sets: list) -> pd.DataFrame:
    fr = [s.pairs for s in sets if len(s.pairs)]
    return pd.concat(fr, ignore_index=True, sort=False) if fr else pd.DataFrame(columns=REF_PAIR_COLS)


def nulls(basis: Basis) -> dict:
    """route_null, row_null, target_null, row_level_ub95 and their records from a Basis."""
    PL = _concat_lines(basis.pattern_sets)
    PP = _concat_pairs(basis.pattern_sets)
    out: dict = {"route_null": {}, "row_null": {}, "detail": []}
    for el, col in (("Cl", "null_sp2_cl"), ("Br", "null_sp2_br")):
        st = clustered_null(PL[col] if len(PL) else [], PL["n_null"] if len(PL) else [])
        hit_lines = int((PL[col] > 0).sum()) if len(PL) else 0
        nl = int(len(PL))
        if len(PL) and "carry_hal2" in PL.columns:
            S2 = PL[PL["carry_hal2"].astype(bool)]
            sec = dict(trials=int(S2["n_null"].sum()), hits=int(S2[col].sum()))
        else:
            sec = dict(trials=0, hits=0)
        sec["ub95"] = _num(ub95_binom(sec["hits"], sec["trials"]))
        out["route_null"][f"SP2_{el}"] = dict(
            trials=st["trials"], hits=st["hits"], ub95=_num(st["ub95"]), bar=ROUTE_UB95_MAX,
            prereg_sha256=SP2_PREREG_SHA256, basis=basis.pattern, rho=st["rho"], deff=st["deff"], n_eff=st["n_eff"],
            secondary=sec, per_line=dict(lines=nl, hits=hit_lines, ub95=_num(ub95_binom(hit_lines, nl))))
    vs = clustered_null(PP["same_hits"] if len(PP) else [], PP["same_trials"] if len(PP) else [])
    vi = clustered_null(PP["indep_hits"] if len(PP) else [], PP["indep_trials"] if len(PP) else [])
    npairs = int(len(PP))
    hp = int((PP["same_hits"] > 0).sum()) if len(PP) else 0
    out["route_null"]["V4"] = dict(
        trials=vs["trials"], hits=vs["hits"], ub95=_num(vs["ub95"]), bar=ROUTE_UB95_MAX,
        prereg_sha256=V4_PREREG_SHA256, basis=basis.pattern, rho=vs["rho"], deff=vs["deff"], n_eff=vs["n_eff"],
        n_indep=dict(trials=vi["trials"], hits=vi["hits"], ub95=_num(vi["ub95"])),
        per_pair=dict(pairs=npairs, hits=hp, ub95=_num(ub95_binom(hp, npairs))))
    tn = clustered_null(PL["null_target"] if len(PL) else [], PL["n_null"] if len(PL) else [])
    out["target_null"] = dict(trials=int(np.floor(tn["n_eff"])), hits=tn["hits"], ub95=_num(tn["ub95"]),
                              offsets=tn["trials"], basis=basis.pattern)
    RL = _concat_lines(basis.row_sets)
    have_carry = bool(basis.row_sets) and all(s.has_carries for s in basis.row_sets)
    refused = (f"refused: switch mismatch ({', '.join(basis.mismatch)})" if basis.mismatch and have_carry else
               ("refused: no carries in a row set" if not have_carry else ""))
    rlu = {}
    for el in ELEMENTS:
        a = a_class_map(PL, el)
        rc = r_class_map(RL, el) if have_carry else {}
        tw = r_tw_value(RL, el) if have_carry else dict(trials=0, hits=0, ub95=None)
        out["row_null"][el] = {"a_class": a, "r_class": rc, "r_tw": tw}
        rlu[el] = None if refused else tw["ub95"]
        for c, v in a.items():
            out["detail"].append(dict(kind="row", element=el, reading="a_class", n_null=c, **v))
        for c, v in rc.items():
            out["detail"].append(dict(kind="row", element=el, reading="r_class", n_null=c, **v))
        out["detail"].append(dict(kind="row", element=el, reading="r_tw", n_null="all", lines=None,
                                  trials=tw["trials"], hits=tw["hits"], ub95=tw["ub95"]))
    out["row_level_ub95"] = rlu
    out["row_null_basis"] = {"set": refused or basis.rows, "own": basis.own_how,
                             "sets": [s.name for s in basis.row_sets]}
    for name, v in out["route_null"].items():
        out["detail"].append(dict(kind="route", element=name, reading="primary", n_null="all", lines=None,
                                  trials=v["trials"], hits=v["hits"], ub95=v["ub95"]))
        for sub in ("secondary", "per_line", "n_indep", "per_pair"):
            if sub in v:
                w = v[sub]
                out["detail"].append(dict(kind="route", element=name, reading=sub, n_null="all",
                                          lines=w.get("lines", w.get("pairs")), trials=w.get("trials"),
                                          hits=w["hits"], ub95=w["ub95"]))
    out["detail"].append(dict(kind="target", element="Br+Cl", reading="primary", n_null="all", lines=None,
                              trials=tn["trials"], hits=tn["hits"], ub95=_num(tn["ub95"])))
    return out


def add_carries(ref: Reference, rows: dict, declared: dict) -> Reference:
    """REF2 from REF: every set's carries recounted with `row_trials` from the merged ledger of its run in the
    declared switch state. rows: {set name: dict(merged=DataFrame, switches=dict, rows_tree=str, run_key=str,
    run_dir=str)}. A set whose recorded switch state differs from the declared one is refused."""
    out = []
    for s in ref.sets:
        if s.name not in rows:
            raise HC0Error(f"reference set {s.name}: no rows given")
        r = rows[s.name]
        sw = dict(r.get("switches") or {})
        diff = sorted(k for k in set(sw) | set(declared) if str(sw.get(k)) != str(declared.get(k)))
        if diff:
            raise HC0Error(f"reference set {s.name}: recorded switch state differs from the declared one "
                           f"({', '.join(diff)})")
        lines = row_trials(s.lines, r["merged"])
        for c in ("null_sp2", "null_sp2_cl", "null_sp2_br", "null_target"):
            if c in s.lines.columns:
                lines[c] = s.lines[c].to_numpy()
        out.append(dataclasses.replace(s, lines=lines, switches=sw, rows_tree=str(r.get("rows_tree", "")),
                                       run_key=str(r.get("run_key", s.run_key)),
                                       run_dir=str(r.get("run_dir", s.run_dir))))
    return Reference(sets=out, declared_switches=dict(declared))


# ----------------------------------------------------------------------------------------------- HC1 row evidence
LINE_COLS_V2 = ["line_mz", "n20", "req_Cl", "n_Cl", "req_Br", "n_Br", "req_S", "n_S", "req_Si", "n_Si", "child_of",
                "lighter_sibling", "testable6", "p6", "gate_verdict", "null_req_Cl", "null_req_Br", "null_req_S",
                "null_req_Si", "is_target_b", "hal_separable"]
LINE_COLS = LINE_COLS_V2 + ["n_null", "sp2", "v4_partner", "associated_with"]
ROW_COLS_V2 = ["line_mz", "neutral_formula", "adduct", "own_pass", "own_m2_testable", "c_v", "c_vi", "usable"]
ROW_COLS = ROW_COLS_V2 + ["routes"]
SIDE_KEYS_V2 = ["interface", "hc0_version", "run_key", "builder", "untestable_as_pass", "g6", "row_level_ub95",
                "target_null", "lines_carrying"]
SIDE_KEYS = SIDE_KEYS_V2 + ["route_null", "row_null", "row_null_reading", "row_null_basis", "reference",
                            "switches", "run_token"]
ROW_DETAIL_COLS = ["line_mz", "mz", "neutral_formula", "adduct", "tier", "ion_counts", "own_score", "c_i", "c_ii",
                   "c_iii", "c_iv", "c_v", "c_vi", "refused_by"]
GATE_ORDER = ("isotopologue", "parent_removed", "mixed", "exempt")


def _gate_name(v) -> str:
    v = str(v or "").strip()
    return "parent_removed" if v in ("parent removed", "parent_removed") else v


def _ion_pos(M: pd.DataFrame) -> np.ndarray:
    pos = M["mz"].to_numpy(float)
    if "mz_trace" in M.columns:
        tr = pd.to_numeric(M["mz_trace"], errors="coerce").to_numpy(float)
        pos = np.where(np.isfinite(tr), tr, pos)
    return pos


def gate_verdicts(lines: pd.DataFrame, gate: pd.DataFrame | None) -> list[str]:
    """The batch gate's verdict for the merged row at each line (isotopologue > parent_removed > mixed > exempt)."""
    out = [""] * len(lines)
    if gate is None or not len(gate) or "verdict" not in gate.columns:
        return out
    gm = gate["mz"].to_numpy(float)
    gv = [_gate_name(v) for v in gate["verdict"]]
    for j, m in enumerate(lines["mz"].to_numpy(float)):
        hit = {gv[i] for i in np.flatnonzero(np.abs(gm - m) <= LINE_TOL_PPM * 1e-6 * m)}
        out[j] = next((g for g in GATE_ORDER if g in hit), "")
    return out


def _row_gate(gate: pd.DataFrame | None, mz: float, nf: str, ad: str) -> str:
    if gate is None or not len(gate) or "verdict" not in gate.columns:
        return ""
    g = gate[(np.abs(gate["mz"].to_numpy(float) - mz) <= LINE_TOL_PPM * 1e-6 * mz)
             & (gate["neutral_formula"].astype(str) == nf) & (gate["adduct"].astype(str) == ad)]
    vs = {_gate_name(v) for v in g["verdict"]}
    return next((x for x in GATE_ORDER if x in vs), "")


def routes_for(L: pd.Series, lines: pd.DataFrame, ion: dict) -> str:
    """The route each element of the row's ion would take on this line: SP2, V4 (Cl only), row (Cl, S, Si);
    Br has no weak route; an associated line opens nothing."""
    if str(L.get("associated_with", "") or ""):
        return ""
    out = []
    for x in ELEMENTS:
        if not ion.get(x, 0) or not bool(L[f"req_{x}"]):
            continue
        if bool(L["sp2"]) and ((x == "Cl" and bool(L["sp2_cl"])) or (x == "Br" and bool(L["sp2_br"]))):
            out.append(f"{x}:SP2")
        elif x == "Cl" and _v4_ok(L, lines):
            out.append("Cl:V4")
        elif x in ("Cl", "S", "Si"):
            out.append(f"{x}:row")
    return ";".join(sorted(out))


def _v4_ok(L: pd.Series, lines: pd.DataFrame) -> bool:
    p = str(L.get("v4_partner", "") or "")
    if not p:
        return False
    pm = float(p)
    Q = lines[(lines["mz"] - pm).abs() <= 1e-3]
    if not len(Q):
        return False
    q = Q.iloc[0]
    return bool(q["req_Cl"] and q["hal_separable"] and str(q["n_Cl"]) and str(q["n_Cl"]) == str(L["n_Cl"]))


def row_evidence(table: HCTable, merged: pd.DataFrame | None, gate: pd.DataFrame | None = None, *,
                 in_run: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HC1: one row per merged Assigned/Candidate row on a line that requires an element, with clauses (i)-(vi)
    and `usable` (the elements for which all hold), plus the per-row detail record."""
    from peaky.batch import iso_checks as IC
    L = table.lines
    if merged is None or not len(merged) or not len(L):
        return pd.DataFrame(columns=ROW_COLS), pd.DataFrame(columns=ROW_DETAIL_COLS)
    M = merged[merged["tier"].astype(str).isin(["Assigned", "Candidate"])].reset_index(drop=True)
    pos = _ion_pos(M)
    lm = L["mz"].to_numpy(float)
    req_any = L[[f"req_{x}" for x in ELEMENTS]].astype(bool).any(axis=1).to_numpy()
    ionc = M["ion_formula"] if "ion_formula" in M.columns else pd.Series([None] * len(M))
    ev, det = [], []
    for j in range(len(M)):
        m = pos[j]
        near = np.flatnonzero(np.abs(lm - m) <= LINE_TOL_PPM * 1e-6 * m)
        if not len(near) or not req_any[near].any():
            continue
        nf, ad = str(M.at[j, "neutral_formula"]), str(M.at[j, "adduct"])
        ion = IC.ion_counts(nf, ad, ionc.iloc[j]) or {}
        i = L.index[near[0]]
        Lr = L.loc[i]
        d = dict(line_mz=float(Lr["mz"]), mz=float(m), neutral_formula=nf, adduct=ad, tier=str(M.at[j, "tier"]),
                 ion_counts=C_format(ion), own_score=float("nan"))
        refused = []
        c_i = len(near) == 1 and int(Lr["n20"]) >= N20_MIN
        if not c_i:
            refused.append("(i) two or more HC0 lines in the window" if len(near) > 1 else "(i) n20 < 5")
        c_ii = {x: bool(Lr[f"req_{x}"]) and str(Lr[f"n_{x}"]) != "" and int(ion.get(x, 0)) == int(Lr[f"n_{x}"])
                for x in ELEMENTS if str(Lr[f"n_{x}"]) != "" or bool(Lr[f"req_{x}"])}
        c_iii = not str(Lr["child_of"] or "") and not bool(Lr["lighter_sibling"])
        if not c_iii:
            refused.append("(iii) child or lighter sibling")
        own_pass = own_m2 = False
        own4 = False
        p = table.parents.get(i)
        if p is not None and c_i:
            pr = predict_ion(ion, table.res, table.charge)
            if pr[2] is not None:
                mm = measure(p, pr, 0.0, {})
                stt, sc = test3(pr, mm, p.sn_med)
                own_pass, d["own_score"] = stt == "P", sc
                own_m2 = _testable(p.sn_med, pr[2], mm[2])
                own4 = pr[4] is not None and _testable(p.sn_med, pr[4], mm[4])
        c_iv = own_pass and own_m2
        if not c_iv:
            refused.append("(iv) own ion fails its HC0 test")
        others = np.delete(pos, j)
        fw2, fw4 = fwhm(Lr["mz"] + 2, table.res), fwhm(Lr["mz"] + 4, table.res)
        occ2 = np.any(np.abs(others - (Lr["mz"] + PARTNER_M2[0])) <= fw2 / 2 + PARTNER_M2[1])
        occ4 = own4 and np.any(np.abs(others - (Lr["mz"] + PARTNER_M4[0])) <= fw4 / 2 + PARTNER_M4[1])
        c_v = not (occ2 or occ4)
        if not c_v:
            refused.append("(v) partner position occupied")
        rg = _row_gate(gate, m, nf, ad)
        c_vi = rg not in GATE_REFUSES                # in-run the stripped rows have left: true by construction
        if not c_vi:
            refused.append(f"(vi) gate verdict {rg}")
        usable = [x for x, ok in c_ii.items() if ok and c_i and c_iii and c_iv and c_v and c_vi]
        if not all(c_ii.values()):
            refused.append("(ii) " + ", ".join(x for x, ok in c_ii.items() if not ok))
        if req_any[near[0]]:
            ev.append(dict(line_mz=float(Lr["mz"]), neutral_formula=nf, adduct=ad, own_pass=own_pass,
                           own_m2_testable=own_m2, c_v=c_v, c_vi=c_vi, usable=";".join(usable),
                           routes=routes_for(Lr, L, ion) if usable else ""))
        d.update(c_i=c_i, c_ii=";".join(x for x, ok in c_ii.items() if ok), c_iii=c_iii, c_iv=c_iv, c_v=c_v,
                 c_vi=c_vi, refused_by="; ".join(refused))
        det.append(d)
    return pd.DataFrame(ev, columns=ROW_COLS), pd.DataFrame(det, columns=ROW_DETAIL_COLS)


def C_format(counts: dict) -> str:
    from peaky.chem import chemistry as C
    return C.format_formula({k: int(v) for k, v in counts.items() if v})


# ----------------------------------------------------------------------------------------------- the writer
def run_token(out_dir: str) -> str:
    return hashlib.sha256(os.path.abspath(out_dir).encode()).hexdigest()[:16]


def hc0_version(reference: Reference | None) -> str:
    return f"{__version__}+ref:{reference.sha256[:12] if reference is not None and reference.sha256 else 'none'}"


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (float, np.floating)):
        return "" if v != v else repr(float(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return "" if v is None else str(v)


def _write_csv(path: str, df: pd.DataFrame, cols: list) -> None:
    out = pd.DataFrame({c: [_fmt(v) for v in df[c]] for c in cols}, columns=cols) if len(df) else \
        pd.DataFrame(columns=cols)
    out.to_csv(path, index=False)


def interface_lines(table: HCTable, gate: pd.DataFrame | None = None) -> pd.DataFrame:
    L = table.lines.copy()
    if not len(L):
        return pd.DataFrame(columns=LINE_COLS)
    L["line_mz"] = L["mz"]
    L["gate_verdict"] = gate_verdicts(L, gate)
    bad = L[L["is_target_b"].astype(bool) & ~L["sp2"].astype(bool)]
    if len(bad):
        raise HC0Error(f"is_target_b without SP2 at {', '.join(f'{m:.4f}' for m in bad['mz'])}: the writer refuses")
    return L


def sidecar(table: HCTable, nul: dict, *, builder: str, run_key, token: str | None, reference: Reference | None,
            live: dict, lines_carrying: dict, interface: str = INTERFACE, g6: str | None = None) -> dict:
    side = {"interface": interface, "hc0_version": hc0_version(reference), "run_key": run_key, "builder": builder,
            "untestable_as_pass": True,
            "g6": g6_status(live, basis=nul["target_null"].get("basis")) if g6 is None else g6,
            "row_level_ub95": dict(nul["row_level_ub95"]), "target_null": dict(nul["target_null"]),
            "lines_carrying": dict(lines_carrying)}
    if interface == INTERFACE_V2:
        side["target_null"] = {k: side["target_null"][k] for k in ("trials", "hits", "ub95")}
        side["row_level_ub95"] = {k: (1.0 if v is None else v) for k, v in side["row_level_ub95"].items()}
        return side
    side.update(route_null=nul["route_null"], row_null=nul["row_null"], row_null_reading=ROW_NULL_READING_DEFAULT,
                row_null_basis=nul["row_null_basis"],
                reference={"sha256_12": reference.sha256[:12] if reference is not None and reference.sha256 else None,
                           "rows_tree": sorted({s.rows_tree for s in reference.sets if s.rows_tree})
                           if reference is not None else [],
                           "switches": {s.name: s.switches for s in reference.sets} if reference is not None
                           else {}},
                switches=dict(live), run_token=token)
    return side


def write_interface(table_dir: str, table: HCTable, ev: pd.DataFrame, nul: dict, *, builder: str, run_key=None,
                    token: str | None = None, reference: Reference | None = None, live: dict | None = None,
                    lines_carrying: dict | None = None, gate: pd.DataFrame | None = None,
                    interface: str = INTERFACE, g6: str | None = None) -> dict:
    """The three interface files (exactly these columns and keys). `interface` hc0-level/2 writes the /2 subset."""
    live = switches() if live is None else dict(live)
    os.makedirs(table_dir, exist_ok=True)
    L = interface_lines(table, gate)
    lc = lines_carrying if lines_carrying is not None else {x: 0 for x in ELEMENTS}
    side = sidecar(table, nul, builder=builder, run_key=run_key, token=token, reference=reference, live=live,
                   lines_carrying=lc, interface=interface, g6=g6)
    v3 = interface == INTERFACE
    _write_csv(os.path.join(table_dir, "hc0_verdicts.csv"), L, LINE_COLS if v3 else LINE_COLS_V2)
    _write_csv(os.path.join(table_dir, "hc0_row_evidence.csv"), ev, ROW_COLS if v3 else ROW_COLS_V2)
    with open(os.path.join(table_dir, "hc0_verdicts.json"), "w") as fh:
        json.dump(side, fh, indent=1, sort_keys=False, default=_json_default)
    return side


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if o != o else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o).__name__)


DETAIL_COLS = ["line_mz", "unit", "n20", "sn_med", "n_pass", "n_untestable", "n_tested_pass", "best", "best_score",
               "passing", "hal_sets", "sib_share1", "sib_ratio1", "sib_share2", "sib_ratio2", "n_null"] + \
    [f"{a}{k}" for k in (2, 4, 6) for a in ("pred", "meas", "p", "testable", "dapex")] + \
    [f"null_req_{x}" for x in ELEMENTS] + ["null_sp2", "null_sp2_cl", "null_sp2_br", "null_target", "clcall", "H"]
PAIR_COLS = ["mz1", "mz2", "real", "H", "same_trials", "same_hits", "indep_trials", "indep_hits"]


def write_records(table_dir: str, table: HCTable, row_detail: pd.DataFrame, nul: dict, *, live: dict,
                  basis: Basis | None = None) -> None:
    """The records files the level never reads: hc0_detail.csv (per line, with its decoy counts), hc0_row_detail.csv,
    hc0_null_detail.csv and hc0_pairs.csv (the V4 pairs and their nulls; what the reference builder reads)."""
    os.makedirs(table_dir, exist_ok=True)
    L = table.lines.copy()
    if len(L):
        L["line_mz"] = L["mz"]
        L["unit"] = L["unit"] if "unit" in L.columns else ""
        L = L.rename(columns={f"dapex{k}_mDa": f"dapex{k}" for k in (2, 4, 6)})
    _write_csv(os.path.join(table_dir, "hc0_detail.csv"), L if len(L) else pd.DataFrame(columns=DETAIL_COLS),
               [c for c in DETAIL_COLS])
    _write_csv(os.path.join(table_dir, "hc0_row_detail.csv"), row_detail, ROW_DETAIL_COLS)
    _write_csv(os.path.join(table_dir, "hc0_pairs.csv"), table.pairs if len(table.pairs) else
               pd.DataFrame(columns=PAIR_COLS), PAIR_COLS)
    D = pd.DataFrame(nul["detail"])
    sets = {"run": live}
    if basis is not None:
        sets.update({s.name: s.switches for s in basis.row_sets + basis.pattern_sets})
    D["switches"] = json.dumps(sets, sort_keys=True)
    _write_csv(os.path.join(table_dir, "hc0_null_detail.csv"), D,
               ["kind", "element", "reading", "n_null", "lines", "trials", "hits", "ub95", "switches"])


# ----------------------------------------------------------------------------------------------- HC2
ENVELOPE_COLS = ["line_mz", "verdict", "hal_sets", "best", "best_score", "neutral_formula", "adduct", "ion_counts",
                 "usable", "routes", "associated_with", "note"]
ENVELOPE_NOTES = "Cl1 ~ Si8 above m/z 300; Cl == C2H-4(15N) in 15N-labelled data"


def envelope_record(table: HCTable, ev: pd.DataFrame, row_detail: pd.DataFrame) -> pd.DataFrame:
    """HC2: every halogen-like line (records only; no decision column)."""
    L = table.lines
    if not len(L):
        return pd.DataFrame(columns=ENVELOPE_COLS)
    A = table.assoc
    rows = []
    for i, r in L.iterrows():
        hal_like = bool(r["req_Cl"] or r["req_Br"] or r["best_ncl"] or r["best_nbr"] or r["is_target_b"])
        if not hal_like:
            continue
        a = A[(A["target_mz"] - r["mz"]).abs() < 1e-9] if len(A) else A
        D = row_detail[(row_detail["line_mz"] - r["mz"]).abs() < 1e-9] if len(row_detail) else row_detail
        E = ev[(ev["line_mz"] - r["mz"]).abs() < 1e-9] if len(ev) else ev
        nf = ad = ic = us = rt = ""
        if len(D):
            nf, ad, ic = D["neutral_formula"].iloc[0], D["adduct"].iloc[0], D["ion_counts"].iloc[0]
        if len(E):
            us, rt = E["usable"].iloc[0], E["routes"].iloc[0]
        if len(a) and bool(a["associated"].iloc[0]):
            v = "associated_line"
        elif len(a) and bool(a["held"].iloc[0]):
            v = "held_associated"
        elif r["child_of"]:
            v = "child_line"
        elif r["lighter_sibling"]:
            v = "sibling_line"
        elif r["n_pass"] == 0:
            v = "no_set_passes"
        elif r["n_tested_pass"] == 0:
            v = "untestable"
        elif not r["hal_separable"]:
            v = "not_separable"
        elif len(D) and "(v)" in str(D["refused_by"].iloc[0]):
            v = "partner_occupied"
        elif len(D):
            from peaky.chem import chemistry as C
            ion = C.parse_formula(ic)
            same = (int(ion.get("Cl", 0)), int(ion.get("Br", 0))) == (int(r["best_ncl"]), int(r["best_nbr"]))
            v = ("opens_Cl/Br" if same and any(x in str(us).split(";") for x in ("Cl", "Br"))
                 else "consistent_with_committed" if same else "refutes_committed")
        else:                                       # no committed reading on the line: the pattern's own call
            v = "opens_Cl/Br"
        rows.append(dict(line_mz=float(r["mz"]), verdict=v, hal_sets=r["hal_sets"], best=r["best"],
                         best_score=r["best_score"], neutral_formula=nf, adduct=ad, ion_counts=ic, usable=us,
                         routes=rt, associated_with=r.get("associated_with", ""),
                         note=(a["record"].iloc[0] if len(a) else ENVELOPE_NOTES)))
    return pd.DataFrame(rows, columns=ENVELOPE_COLS)


def write_envelope(table_dir: str, rec: pd.DataFrame) -> str:
    p = os.path.join(table_dir, "envelope_record.csv")
    _write_csv(p, rec, ENVELOPE_COLS)
    return p


# ----------------------------------------------------------------------------------------------- run key
#: the legacy key and its excluded input keys are reporting.run_identity's own (imported, never a copy), so the
#: stamp and `peaky run-key` derive one key from one function
LEGACY_INPUT_EXCLUDED = _RID.LEGACY_INPUT_EXCLUDED
legacy_key = _RID.legacy_key


def stamp_run_key(out_dir: str, *, log=print) -> str | None:
    """S6: write the run's key into tables/hc0_verdicts.json once run_manifest.json exists (run_identity.json, when
    the run wrote one, takes precedence, as `peaky run-key` reads it). No sidecar: a no-op; no manifest: the key
    stays null. Best-effort, like record_run."""
    sp = os.path.join(out_dir, "tables", "hc0_verdicts.json")
    if not os.path.isfile(sp):
        return None
    try:
        idp, mp = os.path.join(out_dir, "run_identity.json"), os.path.join(out_dir, "run_manifest.json")
        if os.path.isfile(idp):
            with open(idp) as fh:
                key = json.load(fh)["run_key"]
        elif os.path.isfile(mp):
            with open(mp) as fh:
                key = legacy_key(json.load(fh))
        else:
            return None
        with open(sp) as fh:
            side = json.load(fh)
        side["run_key"] = key
        tmp = sp + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(side, fh, indent=1)
        os.replace(tmp, sp)
        return key
    except Exception as exc:  # noqa: BLE001 -- best-effort, as record_run
        log(f"[halclusters] run-key stamp skipped: {type(exc).__name__}: {exc}")
        return None


# ----------------------------------------------------------------------------------------------- S3b / summary
def write_in_run(out_dir: str, table: HCTable, merged: pd.DataFrame | None, *, sample_ids, gate=None,
                 reference: Reference | None | str = "env", live: dict | None = None, log=print) -> dict:
    """S3b: row evidence, the own-set recount, the interface write (run_key null, run_token set) and the records.
    Returns {sidecar, basis, ev, row_detail}."""
    live = switches() if live is None else dict(live)
    ref = reference_from_env() if reference == "env" else reference
    own = set_from_table("own", sample_ids, table, merged, switches_=live)
    basis = combine(ref, own, live)
    nul = nulls(basis)
    ev, det = row_evidence(table, merged, gate, in_run=True)
    lc = {x: int(own.lines[f"carry_{x}"].sum()) if f"carry_{x}" in own.lines.columns else 0 for x in ELEMENTS}
    td = os.path.join(out_dir, "tables")
    side = write_interface(td, table, ev, nul, builder="in-run", run_key=None, token=run_token(out_dir),
                           reference=ref, live=live, lines_carrying=lc, gate=gate)
    write_records(td, table, det, nul, live=live, basis=basis)
    log(f"[halclusters] S3b: {len(table.lines)} line(s), {len(ev)} row(s) of evidence, row null basis "
        f"{nul['row_null_basis']['set']}, g6 {side['g6']}")
    return dict(sidecar=side, basis=basis, ev=ev, row_detail=det)


def summary(table: HCTable | None) -> dict:
    """batch_summary['halclusters']."""
    if table is None:
        return {"version": __version__, "ran": False, "switches": switches_record()}
    L, A = table.lines, table.assoc
    tb = table.targets_before_r4
    return {"version": __version__, "ran": True, "switches": dict(table.switches), "lines": int(len(L)),
            "required": {x: int(L[f"req_{x}"].astype(bool).sum()) if len(L) else 0 for x in ELEMENTS},
            "sp2_lines": int(L["sp2"].astype(bool).sum()) if len(L) else 0,
            "v4_pairs": int(table.pairs["real"].astype(bool).sum()) if len(table.pairs) else 0,
            "targets_before_R4": [round(float(x), 4) for x in tb["mz"]] if len(tb) else [],
            "dispatched": [round(float(x), 4) for x in table.dispatch["mz"]] if len(tb) else [],
            "associated": [round(float(x), 4) for x in A.loc[A["associated"], "target_mz"]] if len(A) else [],
            "held": [round(float(x), 4) for x in A.loc[A["held"], "target_mz"]] if len(A) else []}


# ----------------------------------------------------------------------------------------------- retro
AXIS_MAX_PPM = 2.0
SLAB_DA = 10.0
SERIES_COLS = ["sample_item_id", "mz", "height", "signal_to_noise", "datetime_utc"]


def area_join(series: pd.DataFrame, cache: pd.DataFrame, *, slab: float = SLAB_DA) -> np.ndarray:
    """`area` for every series row from a raw cache, joined on (sample_item_id, mz) in m/z slabs. Exact (sid, mz)
    duplicates of the cache (match-expanded rows of one peak) are dropped. Refused (HC0Error naming the check) unless
    ALL hold: every duplicate group carries one (height, area); the series has no (sid, mz) duplicate; the deduped
    cache count equals the series count; every series row matches exactly one cache row; matched heights equal."""
    sids = pd.Index(pd.unique(pd.concat([pd.Series(np.asarray(pd.unique(series["sample_item_id"]), dtype=object)),
                                         pd.Series(np.asarray(pd.unique(cache["sample_item_id"]), dtype=object))],
                                        ignore_index=True)))
    s_sid = sids.get_indexer(series["sample_item_id"])          # int codes; never astype(str) on the rows
    c_sid = sids.get_indexer(cache["sample_item_id"])
    s_mz, c_mz = series["mz"].to_numpy(float), cache["mz"].to_numpy(float)
    s_h, c_h = series["height"].to_numpy(float), cache["height"].to_numpy(float)
    c_a = cache["area"].to_numpy(float)
    out = np.full(len(series), np.nan, np.float32)
    lo_all = math.floor(min(s_mz.min() if len(s_mz) else 0, c_mz.min() if len(c_mz) else 0) / slab) * slab
    hi_all = max(s_mz.max() if len(s_mz) else 0, c_mz.max() if len(c_mz) else 0)
    n_dedup = 0
    lo = lo_all
    while lo <= hi_all:
        si = np.flatnonzero((s_mz >= lo) & (s_mz < lo + slab))
        ci = np.flatnonzero((c_mz >= lo) & (c_mz < lo + slab))
        lo += slab
        if not len(si) and not len(ci):
            continue
        co = ci[np.lexsort((c_a[ci], c_h[ci], c_mz[ci], c_sid[ci]))]
        ks, km = c_sid[co], c_mz[co]
        new = np.ones(len(co), bool)
        new[1:] = (ks[1:] != ks[:-1]) | (km[1:] != km[:-1])
        grp = np.cumsum(new) - 1
        same_val = np.ones(len(co), bool)
        same_val[1:] = (c_h[co][1:] == c_h[co][:-1]) & (c_a[co][1:] == c_a[co][:-1])
        if np.any(~new & ~same_val):
            raise HC0Error("area cache not aligned: a duplicate (sid, mz) group carries more than one (height, area)")
        first = co[new]
        n_dedup += len(first)
        so = si[np.lexsort((s_mz[si], s_sid[si]))]
        if len(so) > 1 and np.any((s_sid[so][1:] == s_sid[so][:-1]) & (s_mz[so][1:] == s_mz[so][:-1])):
            raise HC0Error("area cache not aligned: the series has a (sid, mz) duplicate")
        fk = np.rec.fromarrays([c_sid[first], c_mz[first]], names="s,m")
        sk = np.rec.fromarrays([s_sid[so], s_mz[so]], names="s,m")
        pos = np.searchsorted(fk, sk)
        ok = pos < len(fk)
        ok[ok] = (fk[pos[ok]]["s"] == sk[ok]["s"]) & (fk[pos[ok]]["m"] == sk[ok]["m"])
        if not ok.all():
            raise HC0Error("area cache not aligned: a series row matches no cache row")
        if np.any(c_h[first][pos] != s_h[so]):
            raise HC0Error("area cache not aligned: matched heights differ")
        out[so] = c_a[first][pos]
        del grp
    if n_dedup != len(series):
        raise HC0Error(f"area cache not aligned: deduped cache count {n_dedup} != series count {len(series)}")
    return out


#: where a batch records its time slices (batch_summary selection.<record>.<key>): the rule and brightness stages'
#: virtual samples and the slicer's own record; "" = the top-level key (no writer today, read for older summaries)
SLICE_RECORDS = (("rule", "n_virtual_samples"), ("brightness", "n_virtual_samples"), ("slices", "n_slices"),
                 ("slices", "n_files_sliced"), ("", "n_virtual_samples"))


def _count(v) -> int | None:
    """A slice count as the batch writes it (a non-negative int; an integral float or a digit string reads as that
    int), else None: a bool, a negative, fractional, infinite or NaN value, '' or any other text is not a count."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v >= 0 else None
    if isinstance(v, float):
        return int(v) if math.isfinite(v) and v >= 0 and v == int(v) else None
    if isinstance(v, str) and v.strip().isascii() and v.strip().isdigit():
        return int(v.strip())
    return None


def _slice_counts(summary: dict) -> dict:
    """{record: count > 0} of SLICE_RECORDS. The batch writes selection as null or a dict, selection.rule /
    brightness / slices as null or a dict, each count as a non-negative int or null; a record that is not a dict
    (when not null) or a count that is not a non-negative integer is garbled and refused (HC0Error), never read as 0."""
    sel = summary.get("selection")
    if sel is None:
        sel = {}
    if not isinstance(sel, dict):
        raise HC0Error(f"retro refused: selection = {sel!r} is not a record; a garbled slice record is never read "
                       f"as 0")
    out = {}
    for rec, key in SLICE_RECORDS:
        src = sel if not rec else sel.get(rec)
        if src is None:
            continue
        if not isinstance(src, dict):
            raise HC0Error(f"retro refused: selection.{rec} = {src!r} is not a record; a garbled slice record is "
                           f"never read as 0")
        v = src.get(key)
        if v is None:
            continue
        n = _count(v)
        if n is None:
            raise HC0Error(f"retro refused: selection.{rec + '.' if rec else ''}{key} = {v!r} is not a count (a "
                           f"non-negative integer); a garbled slice record is never read as 0")
        if n > 0:
            out[f"selection.{rec + '.' if rec else ''}{key}"] = n
    return out


def retro_checks(summary: dict) -> None:
    """A run the retro builder refuses: time slices (any of SLICE_RECORDS > 0; a record that is not a count refuses too,
    never read as 0) or an axis correction above 2.0 ppm."""
    sl = _slice_counts(summary)
    if sl:
        raise HC0Error("retro refused: the run used time slices (virtual samples): "
                       + ", ".join(f"{k} = {v}" for k, v in sl.items()))
    ax = summary.get("mass_axis") or {}
    mx = ax.get("max_abs_ppm")
    if ax.get("applied") and mx is not None and float(mx) > AXIS_MAX_PPM:
        raise HC0Error(f"retro refused: the mass-axis correction reaches {float(mx):.2f} ppm (> {AXIS_MAX_PPM})")


def _charge_of(merged: pd.DataFrame) -> int:
    ad = merged["adduct"].astype(str) if len(merged) else pd.Series(dtype=str)
    return -1 if (ad.str.endswith("-").sum() > ad.str.endswith("+").sum()) else 1


def read_series(run_dir: str, *, batch_rows: int = 1 << 18) -> pd.DataFrame:
    """The run's raw recorded series (never _ts_corrected), by row batches."""
    import pyarrow.parquet as pq
    d = os.path.join(run_dir, "data")
    fs = sorted(f for f in os.listdir(d) if f.endswith("_ts.parquet") and not f.endswith("_ts_corrected.parquet"))
    if not fs:
        raise HC0Error("retro: no raw _ts.parquet series")
    pf = pq.ParquetFile(os.path.join(d, fs[0]))
    cols = [c for c in SERIES_COLS if c in pf.schema_arrow.names]
    parts = [b.to_pandas() for b in pf.iter_batches(batch_size=batch_rows, columns=cols)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def switch_state(state, *, what: str) -> dict:
    """A full halogen-cluster switch state, {name: "0" | "1"} in SWITCH_ENV order, or HC0Error: exactly the keys of SWITCH_ENV, each
    value '0' / '1' (an int 0 / 1 is normalised to its string; a bool, None or any other value is refused). A state
    that is not a Mapping (text, an int, a list or tuple, even of (name, value) pairs) is refused. The one rule for a
    recorded, a declared (API or CLI --declared) and a live state."""
    keys = list(SWITCH_ENV)
    d = dict(state) if isinstance(state, Mapping) else None      # pairs dict() would take are not a mapping
    out = {}
    if d is not None and set(d) == set(SWITCH_ENV):
        for k in keys:
            v = d[k]
            if isinstance(v, str) and v in ("0", "1"):
                out[k] = v
            elif isinstance(v, int) and not isinstance(v, bool) and v in (0, 1):
                out[k] = str(v)
    if len(out) != len(keys):
        raise HC0Error(f"retro refused: the {what} HC0 switch state {state!r} is not a full state of {keys}: every "
                       f"switch takes '0' or '1' (name=0|1)")
    return out


def run_switch_state(summary: dict, declared: dict | None = None) -> dict:
    """The switch state a retro table of this run must be built and stamped with: the one the run recorded
    (batch_summary.halclusters.switches, read, never assumed); for a run that recorded none (it predates the halogen-cluster
    switches: no halclusters.switches key), the caller's `declared` state. Refused (HC0Error) when neither exists,
    when the record is not a full state (a recorded {} or null included: the writer never records either), or when a
    declared state differs from a recorded one. A halclusters block that is neither absent, null nor a dict (text, a
    list, a number, a bool) is garbled and refused."""
    hc = summary.get("halclusters")
    if hc is None:                       # absent or null: no block, so no recorded state
        hc = {}
    if not isinstance(hc, dict):         # the batch writes a dict; anything else is garbled, never "none recorded"
        raise HC0Error(f"retro refused: batch_summary.halclusters = {hc!r:.80} is not a record; a garbled record is "
                       f"never read as 'no switch state recorded'")
    if declared is not None:
        declared = switch_state(declared, what="declared")
    if "switches" in hc:                 # recorded (the writer records the full state; {} / null are garbled)
        rec = switch_state(hc["switches"], what="run's recorded")
        if declared is not None and declared != rec:
            raise HC0Error(f"retro refused: the declared switch state {declared} differs from the state the run "
                           f"recorded {rec}")
        return rec
    if declared is None:
        raise HC0Error("retro refused: the run recorded no HC0 switch state (batch_summary.halclusters.switches): "
                       "declare the state it ran in (--declared gate_area=..,vk=..,tier=..,assoc=..)")
    return declared


def retro(run_dir: str, *, run_key: str, out_dir: str, area_cache: str | None = None,
          reference: Reference | None = None, reagent_mz=(), live: dict | None = None, declared: dict | None = None,
          log=print) -> dict:
    """The retro table of a finished Orbitrap run: lines from tables/rule_units.csv (unit_mz, the ledger axis), the
    raw series, the gate verdicts from the run's own isotopologue_rows.csv or from the offline gate on an aligned
    area cache. Without an aligned area source no table is written.

    The table is built and stamped with the RUN's switch state (``run_switch_state``: recorded, else `declared`):
    the live state (`live`, else the environment) must equal it, else it is refused before anything is read or
    written -- a retro table never carries a switch state its run did not run in. `live` and `declared` are held to
    switch_state's rule (the CLI's --declared rule); everything written is stamped from the run's state."""
    live = switches() if live is None else switch_state(live, what="live")
    with open(os.path.join(run_dir, "batch_summary.json")) as fh:
        bs = json.load(fh)
    retro_checks(bs)
    run_sw = run_switch_state(bs, declared)
    diff = [k for k in SWITCH_ENV if live[k] != run_sw[k]]
    if diff:
        raise HC0Error("retro refused: the live HC0 switch state differs from the run's ("
                       + "; ".join(f"{k}: live {live.get(k)}, run {run_sw[k]}" for k in diff)
                       + "): set the switches to the run's state; no table written")
    res = bs["resolution"]
    units = pd.read_csv(os.path.join(run_dir, "tables", "rule_units.csv"), usecols=["unit", "unit_mz"])
    merged = pd.read_csv(os.path.join(run_dir, "merged_ledger.csv"), low_memory=False)
    series = read_series(run_dir)
    iso = os.path.join(run_dir, "tables", "isotopologue_rows.csv")
    if os.path.isfile(iso):
        gate = pd.read_csv(iso, low_memory=False)
    elif area_cache:
        cache = pd.read_parquet(area_cache, columns=["sample_item_id", "mz", "height", "area"])
        series = series.assign(area=area_join(series, cache))
        del cache
        from peaky.batch import iso_checks as IC
        _kept, gate, _s = IC.satellite_rows(merged, series, resolution=res, log=log)
        series = series.drop(columns=["area"])
    else:
        raise HC0Error("retro: no isotopologue_rows.csv and no aligned area source: no table written")
    table = build_table(series, units["unit_mz"].to_numpy(float), resolution=res, charge=_charge_of(merged),
                        reagent_mz=reagent_mz, spacing=_spacing_of(bs), sw=run_sw)
    del series
    ul = units.set_index(units["unit_mz"].round(9))["unit"]
    table.lines["unit"] = [ul.get(round(m, 9), "") for m in table.lines["mz"]]
    sids = bs.get("sample_ids") or []
    own = set_from_table("own", sids, table, merged, switches_=run_sw)
    basis = combine(reference, own, run_sw)
    nul = nulls(basis)
    ev, det = row_evidence(table, merged, gate, in_run=False)
    lc = {x: int(own.lines[f"carry_{x}"].sum()) for x in ELEMENTS}
    side = write_interface(out_dir, table, ev, nul, builder="retro", run_key=run_key, token=None,
                           reference=reference, live=run_sw, lines_carrying=lc, gate=gate)
    write_records(out_dir, table, det, nul, live=run_sw, basis=basis)
    write_envelope(out_dir, envelope_record(table, ev, det))
    log(f"[halclusters] retro {os.path.basename(os.path.normpath(run_dir))}: {len(table.lines)} line(s), "
        f"{len(ev)} row(s) of evidence")
    return side


def _spacing_of(bs: dict) -> float | None:
    from peaky.chem import profiles as PR
    name = str(bs.get("reagent") or "")
    try:
        prof = PR.resolve(name) if name else None
    except Exception:  # noqa: BLE001 -- an unknown reagent has no neutral pair
        prof = None
    if isinstance(prof, (list, tuple)):
        prof = prof[0] if prof else None
    return v4_spacing(prof) if prof is not None else None


# ----------------------------------------------------------------------------------------------- reference CLI
def set_from_tables(name: str, table_dir: str, run_dir: str) -> RefSet:
    """A reference set from a run's written HC0 records (hc0_detail.csv, hc0_pairs.csv) and its identity."""
    D = pd.read_csv(os.path.join(table_dir, "hc0_detail.csv"))
    lines = D.rename(columns={"line_mz": "mz"})[REF_LINE_COLS].copy()
    P = pd.read_csv(os.path.join(table_dir, "hc0_pairs.csv"))
    with open(os.path.join(table_dir, "hc0_verdicts.json")) as fh:
        side = json.load(fh)
    with open(os.path.join(run_dir, "batch_summary.json")) as fh:
        bs = json.load(fh)
    key = side.get("run_key")
    if not key:
        from peaky.reporting import run_identity as RI
        key = RI.run_key(run_dir)
    return RefSet(name=name, sample_ids=tuple(str(s) for s in bs.get("sample_ids") or ()), lines=lines,
                  pairs=P[REF_PAIR_COLS] if len(P) else pd.DataFrame(columns=REF_PAIR_COLS),
                  switches=side.get("switches"), run_dir=os.path.basename(os.path.normpath(run_dir)),
                  run_key=key, rows_tree="")


def rows_of_run(run_dir: str) -> dict:
    """What REF2 records per set from its run: the merged ledger, the switch state the run recorded (read, never
    assumed), its run key and the tree that wrote its ledger."""
    with open(os.path.join(run_dir, "batch_summary.json")) as fh:
        bs = json.load(fh)
    sw = (bs.get("halclusters") or {}).get("switches")
    if not sw:
        raise HC0Error(f"{os.path.basename(os.path.normpath(run_dir))}: the run recorded no HC0 switch state")
    tree = ""
    mp = os.path.join(run_dir, "run_manifest.json")
    if os.path.isfile(mp):
        with open(mp) as fh:
            tree = str(((json.load(fh).get("code") or {}).get("git") or {}).get("commit") or "")
    from peaky.reporting import run_identity as RI
    return dict(merged=pd.read_csv(os.path.join(run_dir, "merged_ledger.csv"), low_memory=False), switches=sw,
                rows_tree=tree, run_key=RI.run_key(run_dir), run_dir=os.path.basename(os.path.normpath(run_dir)))


def _parse_switches(text: str) -> dict:
    """--declared name=0|1,...: parsed, then held to switch_state's rule (the API's declared= / live= follow it too)."""
    try:
        out = {k: v for k, v in (x.split("=", 1) for x in text.split(",") if x.strip())}
    except ValueError:
        out = None
    try:
        return switch_state(out, what="--declared")
    except HC0Error:
        raise HC0Error(f"--declared needs every switch of {list(SWITCH_ENV)} as name=0|1") from None


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m peaky.batch.halclusters")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retro", help="the HC0 tables of a finished Orbitrap run (written outside the run dir)")
    r.add_argument("run")
    r.add_argument("--run-key", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--area-cache")
    r.add_argument("--reference")
    r.add_argument("--reagent-mz", type=float, nargs="*", default=())
    r.add_argument("--declared", help="the switch state of a run that recorded none, e.g. "
                                      "gate_area=0,vk=0,tier=0,assoc=0 (refused against a recorded state)")
    f = sub.add_parser("reference", help="REF from written tables (--set) or REF2 from REF + run ledgers")
    f.add_argument("--set", nargs=3, action="append", metavar=("NAME", "TABLE_DIR", "RUN_DIR"), default=[])
    f.add_argument("--lines", help="REF json (the line nulls) for a REF2 build")
    f.add_argument("--rows-from", nargs=2, action="append", metavar=("NAME", "RUN_DIR"), default=[])
    f.add_argument("--declared", help="the declared switch state, e.g. gate_area=1,vk=1,tier=1,assoc=1")
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "retro":
        if os.path.abspath(a.out).startswith(os.path.abspath(a.run) + os.sep) or \
                os.path.abspath(a.out) == os.path.abspath(a.run):
            raise HC0Error("retro tables are never written inside the run dir")
        os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
        ref = Reference.load(a.reference) if a.reference else None
        retro(a.run, run_key=a.run_key, out_dir=a.out, area_cache=a.area_cache, reference=ref,
              reagent_mz=a.reagent_mz, declared=_parse_switches(a.declared) if a.declared else None)
        return 0
    if a.lines:
        if not a.declared:
            raise HC0Error("a REF2 build needs --declared")
        ref = Reference.load(a.lines)
        rows = {n: rows_of_run(d) for n, d in a.rows_from}
        ref2 = add_carries(ref, rows, _parse_switches(a.declared))
        print(ref2.write(a.out))
        return 0
    ref = Reference(sets=[set_from_tables(n, t, d) for n, t, d in a.set])
    print(ref.write(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
