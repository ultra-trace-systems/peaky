"""A urea-cluster split settled by its [M+H]+ partner (level option ``cluster_partner``, default off).

On the urea (uronium) profile a committed urea cluster M [M+(CH4N2O)H]+ is the same ion as the covalent reading
M+CH4N2O [M+H]+ (the X+urea isobar, `split.reagent_isobar`), so its split often stays open between exactly these two
('2 decompositions: ...'). The rule SETTLES it as the cluster when all hold:

  (a) the [M+H]+ row of the same neutral M is a committed pair of the run whose level WITHOUT this pair -- as the
      scale gives it with this rule OFF and with the route fact of this pair taken off the partner row (one reduced
      rule-off pass first, `attach` / `without_pair_routes`) -- is 4b or better with its split pinned, and does not
      rest on this pair otherwise (`rests_on_pair`: no series exclusion while it or the cluster is a two-routes
      anchor, no fact or split text naming this pair's ion M [M+(CH4N2O)H]+ or this pair's route clause on a token
      boundary, no MS2 precedence over an in-pass 5a / 5b / reagent; both the series-exclusion rest and the ion
      rest are conservative: they refuse whichever anchor the exclusion came from, and a same-air or cross fact
      naming the same M's urea cluster on another source);
  (b) the two time series correlate: Pearson r >= ``cluster_partner_min_r`` over >= ``cluster_partner_min_points``
      spectra both share; ``cluster_partner_r`` picks the r: ``cm`` (default; `routes.covary_cm`, the common trend
      removed, as the route facts read it) or ``raw`` (`routes.covary`, log heights; it reads a pair that only
      shares the run's common trend as correlated, so it is kept for comparison, not as the rule's reading); with
      ``cm`` the common trend must be taken over >= CM_MIN_IONS ions, else r is 'n/a (too few ions for the common
      trend)' and the row does not settle; presence in the same files alone never settles, and a source with no
      time series never settles;
  (c) the cluster reading passes its own tests: M is a plausible decomposition (with an element the own-line rule
      opened, where it did), the batch isotope check and the label check do not veto it, its own lines do not
      contradict it and no own line that was testable is missing from band (`own_line_gap`:
      committed_tested_lines minus committed_matched_lines);
  (d) no third plausible decomposition is left;
  (e) the covalent reading Y = M+CH4N2O [M+H]+ has no evidence of its own: no committed row Y [M+H]+ (the same ion
      committed as the covalent molecule) and no committed row of Y on another adduct whose time series correlates
      with this ion by (b)'s r and thresholds (evidence on both sides leaves the split open). This is
      conservative: a covalent row counts here even where it is itself rejected (a Candidate level, an isotope
      veto), so it only ever withholds a settle.

THE SETTLE IS AN OVERLAY. The split rule (`decide`, called by `split.split_core`) only records a candidate; the
source is levelled as with the rule off, and only after the internal pass has converged is a candidate applied
(`decide.inpass`): its split is pinned, its own positive facts are re-read and its level follows from the pin. So
nothing upstream reads a settled cluster -- no route or ladder anchor, no series exclusion, no other-source partner
token, no vote -- and every other row equals the rule-off record in every column. A candidate is applied only when
the open split is the row's ONLY hold in that pass (`hold_of`): a row the pass holds otherwise (competitors left,
rejected, untestable, the engine-confidence ceiling, a reagent identity, an ion-only reading) reads 'not settled
(held by <the pass's reason>): ...' and keeps its rule-off record.

A settled split is PINNED, and a settled cluster is levelled as any pinned split (no new fact kind): 4b; 4a with an own
in-band line or another positive fact of its own; 3c by the name rule; 2c by the one-structure rule. So a formula with
one structure can read 2c: the urea cluster of CH2O2 (or CH4O) with its own 13C line and a correlated partner goes 4c
-> 2c. That is the scale as it stands: a settled split is a pinned split, and the co-variation of the two channels is
already a split fact. The pair's correlation counts once: a
route fact of the settled row through the same pair is no positive fact of that row (`pair_route_fact`; the record keeps
it as a tag). Every in-scope row -- the urea profile's cluster adduct
(`CLUSTER_ADDUCTS`), option on -- gets the record column ``cluster_partner``: 'settled: ...', 'not settled
(<reason>): ...' or 'not reached (the split is pinned / open before the rule: ...)' with the partner ion, its level
without this pair, r (and which r), points and co-files (files with both route ions committed). An r is printed with
as many decimals as it takes for the printed number to stand on the same side of the bar as r itself (`r_shown`).
A row the rule did not settle whose split the MS2 reagent release pins afterwards says so (`MS2_LATER`, `after_ms2`).
Only the plain urea profile (`Ur`) on an Orbitrap-class run is in scope. With the option on, a urea-cluster row out of
scope says why in its cell (`out_of_scope`): a TOF run (the rule's thresholds and its covalent / cluster readings are
set on Orbitrap data; the TOF route facts calibrate their own bar) or a composite profile (urea with another reagent,
e.g. urea + ammonium: its isobars and partner adducts differ). Out of scope too: [M+NH4]+ (the amine gate decides
it; NH4 tracking is a tag only), nitrate / bromide / any other reagent's cluster even where reagent_isobar reaches it
(a run without urea-cluster rows has empty cells). Option off: nothing here runs; the scale is the one before it.

The route fact of a pair is written on both its rows (`source.positive_route_facts`): the partner is judged without it
(its level in the reduced pass), and on the settled cluster row it is the once-only guard's case (4b without an own
in-band line, 4a with one). A route fact pins no split, so a partner whose pinned level stands only on this pair's
route fact cannot occur; what can occur (a pin through a series exclusion anchored on the pair) is refused.
"""
from __future__ import annotations

import math
import re

import numpy as np

OPTION, OPT_MIN_R, OPT_MIN_POINTS = "cluster_partner", "cluster_partner_min_r", "cluster_partner_min_points"
#: which correlation (b) reads: cm = routes.covary_cm (the common trend removed, as the route facts read it; the
#: default: a raw r settles a pair that only shares the run's common trend); raw = routes.covary (log heights,
#: selectable for comparison); the same min_r / min_points either way
OPT_R = "cluster_partner_r"
#: the rule's four options (a names-only relevel keeps them as the run recorded them)
OPTION_KEYS = (OPTION, OPT_MIN_R, OPT_MIN_POINTS, OPT_R)
DEFAULT_R = "cm"
R_KINDS = {"raw": "raw", "cm": "common trend removed"}
#: the defaults: 'strongly correlated' = r >= 0.9; points >= 30 spectra, the minimum the batch's own neutral-pair
#: co-variation fact uses (batch.neutral_pairs.COVARY_MIN_SPECTRA)
DEFAULT_MIN_R = "0.9"
DEFAULT_MIN_POINTS = "30"
MIN_POINTS_FLOOR = 3                         # routes.covary gives no r below 3 shared spectra
#: the largest cluster_partner_min_points the option table takes (far above the spectra of any run; a guard against a
#: mistyped value)
MAX_POINTS = 1_000_000
#: the ranges the two numeric options take (the option table names them in a refusal and in the CLI help)
MIN_R_TAKES = "a number in (0, 1]"
MIN_POINTS_TAKES = f"an integer from {MIN_POINTS_FLOOR} to {MAX_POINTS}"
_NUMBER = re.compile(r"(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
#: cluster_partner_r = cm: the common trend (each spectrum's median log height, routes.cm_groups) must be taken over
#: at least this many ions of the source's time series; below it the trend is mostly the pair itself (with the two
#: route ions alone r is -1 for any pair), so r is n/a and the row does not settle
CM_MIN_IONS = 10
CM_FEW = "n/a (too few ions for the common trend: {k}, fewer than {m})"
#: a candidate the internal pass holds otherwise is not applied: 'not settled (held by <the pass's reason>): ...'
HELD = "not settled (held by {why}): {desc}"
#: the in-pass levels that hold a row whatever its split (step 0 / step 1 / the ceiling), and the ion-only why
HOLD_LEVELS = ("reagent", "5b", "5a")
ION_ONLY_WHY = "ion formula only"
#: the urea-cluster adduct, and why a row carrying it is out of scope (option on)
UREA_CLUSTER = "[M+(CH4N2O)H]+"
OUT_TOF = ("out of scope (a TOF run: the rule is set on Orbitrap-class urea runs only; a TOF run's route facts "
           "calibrate their own bar)")
OUT_PROFILE = "out of scope (profile {p}: the rule is set on the plain urea profile Ur only; its isobars differ here)"
#: a row the rule did not settle whose split the MS2 reagent release pinned afterwards (levels.ms2)
MS2_LATER = " [pinned later by the MS2 release]"
#: added to a settled row's other-source refusal tag (the internal pass read its split open; settled after it)
CROSS_REFUSED_NOTE = " (in the internal pass; the split was settled by its [M+H]+ partner after it)"
#: the reagent profile -> its cluster adduct(s) in scope, the partner adduct and the reagent molecule of the isobar
CLUSTER_ADDUCTS = {"Ur": ("[M+(CH4N2O)H]+",)}
PARTNER_ADDUCT = "[M+H]+"
REAGENT_OF = {"Ur": "urea"}
#: the partner's level must be 4b or better (a level of the scale, not a bucket)
PARTNER_WORST = "4b"
PAIR_CLASSES = ("protonation", "urea cluster")       # routes.ROUTE_CLASS of the two adducts (sorted)
SETTLED_HEAD = "settled as the cluster by its [M+H]+ partner"
#: added to a settled row's record when its cluster reading had no own line to test (condition (c) holds vacuously)
NO_OWN_LINE_NOTE = "; no own line of the cluster was testable"
#: a settled split whose other readings the context window alone removed (as 'only decomposition' discloses them)
WINDOW_NOTE = " [pinned only by the context window: {}]"


# --------------------------------------------------------------------------- options
def min_r_value(v) -> str | None:
    """cluster_partner_min_r as it is recorded -- the shortest repr of the number, e.g. ' 0.950 ' -> '0.95', '1' ->
    '1.0' -- or None when ``v`` is not an ASCII number in (0, 1] (naming.LEVEL_OPTION_VALUES reads it: MIN_R_TAKES)."""
    s = str(v).strip()
    if not _NUMBER.fullmatch(s):        # ASCII digits only (float() alone would take other scripts' digits, "1_0")
        return None
    r = float(s)
    return repr(r) if math.isfinite(r) and 0.0 < r <= 1.0 else None


def min_points_value(v) -> str | None:
    """cluster_partner_min_points as it is recorded (its decimal string, e.g. '040' -> '40'), or None when ``v`` is not
    an ASCII integer from MIN_POINTS_FLOOR to MAX_POINTS (naming.LEVEL_OPTION_VALUES reads it: MIN_POINTS_TAKES)."""
    s = str(v).strip()
    if not (s.isascii() and s.isdigit()) or len(s.lstrip("0")) > len(str(MAX_POINTS)):
        return None
    k = int(s)
    return str(k) if MIN_POINTS_FLOOR <= k <= MAX_POINTS else None


def _opts(S) -> dict:
    from peaky.assignment.levels import naming as NM
    return NM.options(getattr(S, "level_options", None))


def is_on(S) -> bool:
    return _opts(S)[OPTION] == "on"


def _profile(S) -> str:
    prof = getattr(getattr(getattr(S, "ctx", None), "space", None), "prof", None)
    return str(getattr(prof, "name", "") or "")


def _tof(S) -> bool:
    return getattr(getattr(S, "ctx", None), "tof_axis", None) is not None


def wanted(S) -> bool:
    """The rule can act on this source: option on, the plain urea profile, an Orbitrap-class run (no TOF axis); a
    rule-off pass is then needed."""
    return is_on(S) and _profile(S) in CLUSTER_ADDUCTS and not _tof(S)


def in_scope(S, adduct) -> bool:
    """A row the rule considers: option on, the plain urea profile on an Orbitrap-class run, its cluster adduct."""
    return wanted(S) and str(adduct) in CLUSTER_ADDUCTS[_profile(S)]


def out_of_scope(S, adduct) -> str:
    """With the option on: why a urea-cluster row is out of scope (a TOF run; a profile other than the plain urea
    one), else '' (in scope, option off, or not a urea-cluster row)."""
    if not is_on(S) or str(adduct) != UREA_CLUSTER or in_scope(S, adduct):
        return ""
    if _tof(S):
        return OUT_TOF
    return OUT_PROFILE.format(p=_profile(S) or "unnamed")


def hold_of(level, why) -> str:
    """What holds a row in the internal pass apart from its split (the pass's own reason), or '' when the open
    split is its only hold: a reagent identity, 5b (rejected, untestable), 5a (competitors left, the ceiling) or an
    ion-only reading."""
    if str(level) in HOLD_LEVELS or str(why) == ION_ONLY_WHY:
        return str(why)
    return ""


def held_text(why, desc) -> str:
    return HELD.format(why=why, desc=desc)


# --------------------------------------------------------------------------- the partner's level, rule off
def pair_clauses(cluster: str) -> tuple:
    """The two spellings of the route clause of a neutral's cluster ``cluster`` and its [M+H]+ (either order)."""
    return f"{cluster} + {PARTNER_ADDUCT} r ", f"{PARTNER_ADDUCT} + {cluster} r "


#: a token starts the text or follows a separator of the fact / split texts (blank, ';', ':', ',', '(', '=', '/'):
#: 'H2O2 [M+(CH4N2O)H]+' is not named by 'CH2O2 [M+(CH4N2O)H]+'
_TOKEN_START = r"(?:^|(?<=[\s;:,(=/]))"


def names_token(text, token) -> bool:
    """``token`` occurs in ``text`` on a token boundary (at the start or after a separator, `_TOKEN_START`)."""
    return re.search(_TOKEN_START + re.escape(str(token)), str(text or "")) is not None


def rests_on_pair(*, neutral, inpass_level, inpass_why, n_series_excl, split_text, positive_fact,
                  cluster_anchor, cluster="[M+(CH4N2O)H]+") -> str:
    """Why the partner's level (rule off, this pair's route fact taken off) still rests on its urea-cluster pair, or
    '': a series exclusion of its competitors while it or its cluster row is a two-routes anchor (on the urea profile
    the own route pair is [M+H]+ + urea cluster; the in-pass routes token alone sets no level of its own -- relevel
    reads the pin and the facts); a fact or split text naming THIS pair's ion (``neutral`` + ``cluster``) or this
    pair's route clause on a token boundary (`names_token`; another neutral's urea-cluster ion is no rest, nor a
    formula that merely ends in ``neutral``); an in-pass 5a / 5b / reagent level (a level reached only by MS2
    precedence is not counted). Conservative on purpose: the series-exclusion rest refuses whichever anchor the
    exclusion came from, and the ion rest refuses a fact naming the same M's urea cluster on another source too."""
    if str(inpass_level) in ("5a", "5b", "reagent"):
        return f"its in-pass level is {inpass_level}: an MS2 precedence over it is not counted"
    if int(n_series_excl or 0) > 0 and (cluster_anchor or str(inpass_why) == "routes"):
        return "a series exclusion while it or its urea cluster is a two-routes anchor ([M+H]+ + urea cluster)"
    ion = f"{neutral} {cluster}"
    for what, t in (("positive fact", positive_fact), ("split", split_text)):
        t = str(t or "")
        if names_token(t, ion):
            return f"its {what} names this pair's ion {ion}"
        if any(names_token(t, p) for p in pair_clauses(cluster)):
            return f"its {what} names this pair's route clause ({PARTNER_ADDUCT} + {cluster})"
    return ""


def without_pair_routes(P, cluster: str):
    """``P`` with the route fact of the pair (cluster ``cluster`` + [M+H]+) taken off every [M+H]+ row whose neutral
    has a ``cluster`` row (the columns route_fact / tof_route_fact; clauses through other partners stay): the partner
    judged without this pair's contribution. ``P`` itself is not changed; no such clause -> ``P`` itself."""
    cols = [c for c in ("route_fact", "tof_route_fact") if c in P.columns]
    if not cols:
        return P
    ns, ads = P["neutral_formula"].astype(str), P["adduct"].astype(str)
    rows = (ads == PARTNER_ADDUCT) & ns.isin(set(ns[ads == cluster]))
    new = {}
    for c in cols:
        for i in np.flatnonzero(rows.to_numpy()):
            keep, drop = pair_route_fact(P[c].iat[i], cluster)
            if drop:
                new.setdefault(c, {})[i] = keep
    if not new:
        return P
    Q = P.copy()
    for c, by in new.items():
        v = Q[c].astype(object).to_numpy(copy=True)
        for i, keep in by.items():
            v[i] = keep
        Q[c] = v
    return Q


def _t(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = str(v)
    return "" if s in ("nan", "None", "<NA>") else s


def partner_map(rec, *, split_col="split_how", fact_col="positive_fact") -> dict:
    """{M: dict(level, pinned, rests)} for each neutral M with a committed cluster row and a committed [M+H]+ row in a
    RULE-OFF level frame ``rec`` made without this pair's route fact on the partner row (`attach`): the partner's
    level without this pair."""
    cl_ads = {a for v in CLUSTER_ADDUCTS.values() for a in v}
    ns, ads = rec["neutral_formula"].astype(str).tolist(), rec["adduct"].astype(str).tolist()
    anchor, cl_of = {}, {}
    for n, a, w in zip(ns, ads, rec["inpass_why"]):
        if a in cl_ads:
            anchor[n], cl_of[n] = _t(w) == "routes", a
    out = {}
    for i, (n, a) in enumerate(zip(ns, ads)):
        if a != PARTNER_ADDUCT or n not in anchor:
            continue
        row = rec.iloc[i]
        pin = row["split_pinned"]
        pin = bool(pin) if not isinstance(pin, str) else pin.strip().lower() == "true"
        out[n] = dict(level=_t(row["evidence_level"]), pinned=pin, rests=rests_on_pair(
            neutral=n, inpass_level=_t(row["inpass_level"]), inpass_why=_t(row["inpass_why"]),
            n_series_excl=row["n_series_excl"], split_text=_t(row[split_col]), positive_fact=_t(row[fact_col]),
            cluster_anchor=anchor.get(n, False), cluster=cl_of[n]))
    return out


def attach(S, level_fn) -> None:
    """Where the rule can act (`wanted`): level the source once with the rule OFF and with the route fact of each
    cluster's own pair taken off its [M+H]+ row (`without_pair_routes`; ``level_fn()`` -> the record frame), and keep
    the partners' levels on ``S.cluster_partners`` -- the partner's level without this pair, so neither a settled
    cluster nor the pair's own correlation feeds its partner. Otherwise nothing runs."""
    if not wanted(S):
        return
    from peaky.assignment.levels import naming as NM
    keep, P0 = getattr(S, "level_options", None), S.P
    S.level_options = NM.options({**(keep or {}), OPTION: "off"})
    for cl in CLUSTER_ADDUCTS[_profile(S)]:
        S.P = without_pair_routes(S.P, cl)
    try:
        rec = level_fn()
    finally:
        S.level_options, S.P = keep, P0
    S.cluster_partners = partner_map(rec)


# --------------------------------------------------------------------------- the facts of the pair
def cofiles(S, M) -> int:
    """Files in which both route ions of M ([M+H]+ and the urea cluster) are committed M0 rows (routes.routes_table,
    nothing excluded; text only, never a gate)."""
    from peaky.assignment.levels import routes as RT
    memo = S.__dict__.get("_cluster_partner_rt")
    if memo is None:
        memo, _ = RT.routes_table(getattr(S, "pf", None) or {}, set(getattr(S, "run_classes", ()) or ()), set(), 1,
                                  getattr(S, "skip_m0", frozenset()))
        S.__dict__["_cluster_partner_rt"] = memo
    t = memo.get(M)
    return int(t["co"].get(PAIR_CLASSES, 0)) if t is not None else 0


def _cm_of(S):
    """`routes.cm_groups` of the source's time series (the common trend removed), built once per source."""
    from peaky.assignment.levels import routes as RT
    if "_cluster_partner_cm" not in S.__dict__:
        S.__dict__["_cluster_partner_cm"] = RT.cm_groups(getattr(S, "ts", None))
    return S.__dict__["_cluster_partner_cm"]


def cm_ions(S) -> int:
    """The number of ions the common trend of ``cluster_partner_r = cm`` is taken over (the `routes.cm_groups` series
    of the source; 0 without a time series)."""
    return len(_cm_of(S) or {})


def cm_few(S):
    """With ``cluster_partner_r = cm`` and a time series whose common trend holds fewer than CM_MIN_IONS ions: that
    number (r is then n/a); else None."""
    if _opts(S)[OPT_R] != "cm" or _cm_of(S) is None:
        return None
    k = cm_ions(S)
    return k if k < CM_MIN_IONS else None


def pair_record(S, M, a) -> tuple:
    """(r, points, co-files, r kind) of the cluster M ``a`` and its [M+H]+ over the batch time series: kind 'raw' =
    routes.covary (r of log heights over the spectra both share), 'cm' = routes.covary_cm (the same with each
    spectrum's common trend removed, as the route facts read it; level option cluster_partner_r); NaN below 3 points
    or flat, and with 'cm' NaN when the common trend holds fewer than CM_MIN_IONS ions (`cm_few`); co-files = the
    files both are committed in."""
    from peaky.assignment.levels import routes as RT
    kind = _opts(S)[OPT_R]
    if kind == "cm":
        r, n = RT.covary_cm(_cm_of(S), (M, a), (M, PARTNER_ADDUCT), nmin=MIN_POINTS_FLOOR)
        if cm_few(S) is not None:
            r = np.nan
    else:
        r, n = RT.covary(getattr(S, "ts", None), (M, a), (M, PARTNER_ADDUCT))
    return r, int(n), cofiles(S, M), kind


def _labels(v) -> set:
    return {x for x in _t(v).split("|") if x}


def _true(v) -> bool:
    return (v is True) or _t(v).strip().lower() in ("true", "1")


def own_line_gap(row) -> str:
    """Condition (c)'s line half on a row (dict or namedtuple): '' when the committed reading's own lines neither
    contradict it nor miss a testable line and neither the batch isotope check (iso_veto) nor the label check
    (label_veto) vetoes it; else why."""
    g = (lambda k: row.get(k)) if isinstance(row, dict) else (lambda k: getattr(row, k, None))
    if _true(g("committed_contradicted")):
        return "its own isotope lines contradict the reading"
    for flag, note, who in (("iso_veto", "iso_note", "the batch isotope check"),
                            ("label_veto", "label_note", "the label check")):
        if _true(g(flag)):
            txt = _t(g(note)).strip()
            return f"{who} vetoes the reading" + (f": {txt}" if txt else "")
    miss = sorted(_labels(g("committed_tested_lines")) - _labels(g("committed_matched_lines")))
    if miss:
        return "own line(s) testable but not in band: " + ", ".join(miss)
    return ""


def r_shown(r, bar=None) -> str:
    """r as printed ('n/a' when none): 3 decimals, or as many more as it takes for the printed number to stand on
    the same side of ``bar`` as r itself (r 0.8996 against 0.9 prints 0.8996, never 0.900; r 0.9005 against a bar
    of 0.9005 prints 0.9005, never 0.900) -- the printed r never contradicts the comparison."""
    if r is None or not np.isfinite(r):
        return "n/a"
    r = float(r)
    if bar is None:
        return f"{r:.3f}"
    bar = float(bar)
    for d in range(3, 18):
        s = f"{r:.{d}f}"
        if (float(s) >= bar) == (r >= bar):
            return s
    return repr(r)


def _bar(S) -> float:
    return float(_opts(S)[OPT_MIN_R])


def few_text(k) -> str:
    """'n/a (too few ions for the common trend: K, fewer than 10)'."""
    return CM_FEW.format(k=k, m=CM_MIN_IONS)


def r_text(r, n, kind, few=None, bar=None) -> str:
    """'r 0.990 (common trend removed) over 40 points' -- which r the rule read (cluster_partner_r); ``few``
    (`cm_few`): 'r n/a (too few ions for the common trend: ...) (common trend removed) over 40 points'; ``bar``:
    the r is printed against it (`r_shown`)."""
    return f"r {r_shown(r, bar) if few is None else few_text(few)} ({R_KINDS[kind]}) over {n} points"


def files_text(co) -> str:
    return f"{co} co-file" + ("" if int(co) == 1 else "s")


def describe(M, part, r, n, co, kind=DEFAULT_R, few=None, bar=None) -> str:
    """'partner M [M+H]+ at L; r R (kind) over N points; K co-files' (no partner row: its absence). L is the
    partner's level without this pair (`attach`)."""
    rt = r_text(r, n, kind, few, bar)
    if part is None:
        return f"no committed {PARTNER_ADDUCT} row of {M} in the run; {rt}; {files_text(co)}"
    return f"partner {M} {PARTNER_ADDUCT} at {part['level'] or 'no level'}; {rt}; {files_text(co)}"


def _series_r(S, k1, k2) -> tuple:
    """(r, points) of two (neutral, adduct) series by the rule's r (cluster_partner_r)."""
    from peaky.assignment.levels import routes as RT
    if _opts(S)[OPT_R] == "cm":
        r, n = RT.covary_cm(_cm_of(S), k1, k2, nmin=MIN_POINTS_FLOOR)
        return (np.nan if cm_few(S) is not None else r), int(n)
    r, n = RT.covary(getattr(S, "ts", None), k1, k2)
    return r, int(n)


def covalent_evidence(S, n, a, Y) -> str:
    """Condition (e): why the covalent reading ``Y`` [M+H]+ of the cluster ``n`` ``a`` has evidence of its own, or
    '': a committed row Y [M+H]+ (the same ion committed as the covalent molecule), or a committed row of Y on
    another adduct whose series correlates with this ion at r >= min_r over >= min_points (the rule's r)."""
    from peaky.assignment.levels import space as SP
    o = _opts(S)
    bar, pmin = float(o[OPT_MIN_R]), int(o[OPT_MIN_POINTS])
    P = S.P
    for yn, ya in zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)):
        if not SP.same_formula(yn, Y):
            continue
        if ya == PARTNER_ADDUCT:
            return f"the covalent reading {yn} {PARTNER_ADDUCT} has a committed row of its own"
    for yn, ya in zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)):
        if not SP.same_formula(yn, Y) or ya == PARTNER_ADDUCT:
            continue
        r, pts = _series_r(S, (n, a), (yn, ya))
        if pts >= pmin and np.isfinite(r) and r >= bar:
            return (f"the covalent reading {Y} has a correlated partner of its own: {yn} {ya}, "
                    f"{r_text(r, pts, o[OPT_R], None, bar)}")
    return ""


def decide(S, r, n, a, plaus) -> tuple:
    """The rule on an in-scope row whose split reached '<k> decompositions' with its committed reading plausible:
    (candidate, column text, split prefix, description). ``plaus`` = the split's plausible decompositions. A
    candidate is a settle the internal pass may still hold (`hold_of`; applied after the pass by `decide.inpass`);
    the description (partner, r, points, co-files) is what a held cell repeats."""
    from peaky.assignment.levels import scale as SC
    from peaky.assignment.levels import space as SP
    from peaky.assignment.levels import split as SPL
    o = _opts(S)
    prof = _profile(S)
    bar = float(o[OPT_MIN_R])
    rr, pts, co, kind = pair_record(S, n, a)
    few = cm_few(S)
    parts = getattr(S, "cluster_partners", None)
    part = (parts or {}).get(n)
    desc = describe(n, part, rr, pts, co, kind, few, bar)
    others = [d for d in plaus if not (d["adduct"] == a and SP.same_formula(d["neutral"], n))]
    cov = [d for d in others if d["adduct"] == PARTNER_ADDUCT
           and SPL.reagent_isobar(S.pol, a, d, prof) == REAGENT_OF[prof]]
    why = ""
    if not cov:
        why = "the other reading is not the covalent X+" + REAGENT_OF[prof] + " [M+H]+"
    elif len(others) > 1:
        why = "a third plausible decomposition is left: " + "; ".join(
            f"{d['neutral']} {d['adduct']}" for d in others if not any(d is x for x in cov[:1]))
    elif parts is None:
        why = "no rule-off pass gave the partner's level"
    elif part is None:
        why = f"no committed {PARTNER_ADDUCT} row of {n}"
    elif not part["pinned"] or part["level"] not in SC.LEVELS or \
            SC.LEVEL_ORDER.index(part["level"]) > SC.LEVEL_ORDER.index(PARTNER_WORST):
        why = f"partner at {part['level'] or 'no level'}" + ("" if part["pinned"] else ", its split open") + \
            f", not {PARTNER_WORST} or better without this pair"
    elif part["rests"]:
        why = f"the partner's level rests on this pair: {part['rests']}"
    elif pts == 0:
        why = "no shared time series: presence alone never settles"
    elif pts < int(o[OPT_MIN_POINTS]):
        why = f"{pts} points, below {o[OPT_MIN_POINTS]}"
    elif few is not None:
        why = f"r {few_text(few)}"
    elif not np.isfinite(rr) or rr < bar:
        why = f"r {r_shown(rr, bar)} below {o[OPT_MIN_R]}"
    else:
        why = own_line_gap(r) or covalent_evidence(S, n, a, cov[0]["neutral"])
    if why:
        return False, f"not settled ({why}): {desc}", "", desc
    note = "" if _labels(r.get("committed_tested_lines") if isinstance(r, dict) else
                         getattr(r, "committed_tested_lines", None)) else NO_OWN_LINE_NOTE
    return True, f"settled: {desc}{note}", \
        f"{SETTLED_HEAD} ({n} {PARTNER_ADDUCT} at {part['level']}, {r_text(rr, pts, kind, None, bar)}): ", desc


def not_reached(S, n, a, pinned, how) -> str:
    """The column of an in-scope row whose split was decided before the rule (pinned or open on another rule)."""
    rr, pts, co, kind = pair_record(S, n, a)
    part = (getattr(S, "cluster_partners", None) or {}).get(n)
    short = str(how).split(" [", 1)[0]
    state = "pinned" if pinned else "open"
    return (f"not reached (the split is {state} before the rule: {short}): "
            f"{describe(n, part, rr, pts, co, kind, cm_few(S), _bar(S))}")


def after_ms2(before, rec):
    """``rec`` (the record after levels.ms2.apply) with MS2_LATER added to the ``cluster_partner`` cell of each row
    the rule did not settle whose split was open in ``before`` (the record before MS2) and is pinned now (the MS2
    reagent release pins a split, levels.ms2). Without the column: ``rec`` itself."""
    if "cluster_partner" not in rec.columns or "split_pinned" not in rec.columns or not len(rec):
        return rec
    key = ["neutral_formula", "adduct"]
    was = {tuple(k): _true(p) for k, p in zip(before[key].astype(str).to_numpy(), before["split_pinned"])}
    cells = rec["cluster_partner"].astype(object).to_numpy(copy=True)
    hit = False
    for i, (k, p) in enumerate(zip(rec[key].astype(str).to_numpy(), rec["split_pinned"])):
        c = _t(cells[i])
        if c and not settled(c) and _true(p) and not was.get(tuple(k), True) and not c.endswith(MS2_LATER):
            cells[i], hit = c + MS2_LATER, True
    if not hit:
        return rec
    out = rec.copy()
    out["cluster_partner"] = cells
    return out


# --------------------------------------------------------------------------- one piece of evidence counts once
#: the tag (and tag kind) of a settled row whose route fact names the pair that settled it
ROUTE_NOT_COUNTED_KIND = "route fact not counted"
ROUTE_NOT_COUNTED = "route fact not counted (the same pair settled the split): "
ROUTE_NOT_COUNTED_NOTE = "; its route fact with this partner is not counted (the same pair settled the split)"
#: added to the would_lift of a settled 4b row whose pair route fact was not counted
LIFT_PAIR_ROUTE_NOTE = ("; the route fact of the pair that settled the split cannot lift it (one piece of evidence "
                        "counts once)")
_ROUTE_HEAD = "two routes co-vary"


def settled(text) -> bool:
    """The row's ``cluster_partner`` record says the rule settled its split."""
    return _t(text).startswith("settled")


def pair_route_fact(route_fact, adduct) -> tuple:
    """(counted, not counted) of a SETTLED row's route fact text: a clause naming this row's cluster adduct and its
    [M+H]+ partner (both orders) is the correlation of the pair that settled the split, so it is no positive fact of
    the row (one piece of evidence, counted once: the level of a settled row is 4a only with an own in-band line or
    another fact). Clauses through any other partner still count. Clauses are '; '-joined."""
    txt = _t(route_fact)
    if not txt:
        return "", ""
    pair = (f"{adduct} + {PARTNER_ADDUCT} r ", f"{PARTNER_ADDUCT} + {adduct} r ")
    keep, drop = [], []
    for cl in txt.split("; "):
        (drop if cl.startswith(_ROUTE_HEAD) and any(p in cl for p in pair) else keep).append(cl)
    return "; ".join(keep), "; ".join(drop)
