"""The decision of the evidence scale: one level per pooled (neutral, adduct) pair.

    reagent  the neutral is a combination of the reagent's own molecules, read
             on a reagent adduct (not levelled)
    5b       rejected (an isotope check / the label twin refutes the reading,
             Low / Suspect, below assignability by an implausible-chemistry
             setter -- O>=11 alone is a degeneracy statement, not a rejection --
             or the committed reading's own isotopes contradict it), or nothing
             could be enumerated or tested
    5a       a competitor ion is left in the calibrated window (step 1)
    4c       the ion formula only: the split is open, or the channel reads the
             ion only (`ion_only_why` says which; the level gradient)
    4b       the neutral formula by exclusion: ion established, split pinned,
             no positive fact (a citable list name is a "listed candidate")
    4a       ion established, split pinned (step 2) and a positive fact (the
             kinds in `fact_kind`, their family in `fact_family`): a split
             fact (the 15N label, a route, the same-air partner, the MS2
             reagent release) reads "split
             measured"; ion facts alone (own in-band isotope lines of the
             neutral's elements: they confirm the ion, never the split) read
             "ion confirmed by a measured line, split by exclusion" (words
             only: the level and the claim do not read the family)
    3c       ion established, split pinned, a positive fact and a NAMED
             context-list entry (a "named candidate")

How it runs (`decide_source`): step 0 + step 1 + step 2 are decided by an
internal pass (`inpass`) that also still reads two routes, other-source partners
and CH2 / CF2 ladders as route / ladder levels: those internal levels are never
output, but the route-anchored pairs anchor the series exclusion of step 1,
which is iterated with them to a fixed point (<= 20 passes). `relevel` then
reads 3c / 4a / 4b / 4c off the facts; reagent, 5b and 5a pass through, and the
ion-only reading reads 4c. `records` writes the per-pair record: the level, the
evidence string, what would lift it, the competitors left, the tags and the fact columns.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd

from peaky.assignment.levels import lists as LS
from peaky.assignment.levels import routes as RT
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import space as SP
from peaky.assignment.levels import split as SPL
from peaky.assignment.levels import structures as ST
from peaky.assignment.levels import vocab as VB
from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels.competitors import UNCOUNTED
from peaky.chem import chemistry as C

# D4: the competitors only the shadow space proposes (competitors.UNCOUNTED rows) -- named after the counted ones
# in `competitors_left` (the full list) and counted in the ion text, never a competitor (no level effect)
UNCOUNTED_TEXT = "element family not open on evidence"
#: how every not-counted segment of `competitors_left` opens ('not counted (<why>): A; B'): never a competitor
NOT_COUNTED_PREFIX = "not counted ("


def counted_competitors_text(left) -> str:
    """The counted competitors of a `competitors_left` text, '; '-joined: its first ' || ' segment, or '' when that
    segment is a not-counted one (a row with no counted competitor writes the not-counted readings alone, with no
    ' || ' before them: 'not counted (element family not open on evidence): A; B')."""
    if left is None or (not isinstance(left, str) and pd.isna(left)):
        return ""
    head = str(left).split(" || ")[0].strip()
    return "" if head.startswith(NOT_COUNTED_PREFIX) else head


# ---------------------------------------------------------------------------
# step 0: the reagent bucket (hard-coded for the nitrate and uronium reagents, keyed by polarity; the PAm profile has
# its own tables, keyed by the profile; see BACKLOG)
# ---------------------------------------------------------------------------
REAGENT_MOL = {"negative": {"HNO3": {"H": 1, "N": 1, "O": 3}, "H^NO3": {"H": 1, "^N": 1, "O": 3},
                            "HBr": {"H": 1, "Br": 1}, "H2O": {"H": 2, "O": 1}},
               "positive": {"CH4N2O": {"C": 1, "H": 4, "N": 2, "O": 1}, "NH3": {"N": 1, "H": 3},
                            "H2O": {"H": 2, "O": 1}}}
REAGENT_ADDUCTS = {"negative": {"[M-H]-", "[M+NO3]-", "[M+^NO3]-", "[M+Br]-"},
                   "positive": {"[M+H]+", "[M+(CH4N2O)H]+", "[M+NH4]+"}}
CLUSTER_ADDUCTS = {"[M+NO3]-", "[M+^NO3]-", "[M+Br]-", "[M+(CH4N2O)H]+", "[M+NH4]+", "[M+C3H7NH3]+"}
# PAm (protonated n-propylamine, positive, provisional): the reagent molecule C3H9N and water, read on the profile's
# two channels. X [M+C3H7NH3]+ and X+C3H9N [M+H]+ are the same ion, so the bucket reads the ION: [(C3H9N)k(H2O)w+H]+
# (k >= 1) under either reading, and every shipped PAm reference ion (reference_ions.propylamine: the reagent's
# hydrocarbon cations, dipropylamine H+, the C3H8N2O . C3H10N+ cluster) under either reading.
PAM_PROFILE = "PAm"
PAM_CLUSTER = "[M+C3H7NH3]+"
REAGENT_MOL_BY_PROFILE = {PAM_PROFILE: {"C3H9N": {"C": 3, "H": 9, "N": 1}, "H2O": {"H": 2, "O": 1}}}
REAGENT_ADDUCTS_BY_PROFILE = {PAM_PROFILE: {"[M+H]+", PAM_CLUSTER}}
REAGENT_NAME = {"C3H9N": "propylamine", "H2O": "H2O"}
_PAM_REF: dict = {}


profile_of = SPL.profile_of          # the source's reagent profile name ('' when it has none)


def _pam_ref_ions() -> dict:
    """{[M+H]+-equivalent neutral key: 'reference ion <ion> (<identity>)'} of the shipped PAm reference ions that are
    not [(C3H9N)k+H]+ (those read as propylamine)."""
    if not _PAM_REF:
        from peaky.chem import reference_ions as RI
        t = RI.propylamine()
        for n, ch, ident in zip(t["neutral"], t["channel"], t["identity"]):
            z = _pam_mh_neutral(str(n), str(ch))
            if z is None or _pam_mol_parts(z) is not None:
                continue
            ion_txt = C.format_formula(SP.ion_counts_of(n, ch)) + "+"
            ident = str(ident)
            if ident.startswith(ion_txt + " (") and ident.endswith(")"):        # 'C3H5+ (reagent hydrocarbon cation)'
                ident = ident[len(ion_txt) + 2:-1]
            elif ident.endswith(f" ({ion_txt})"):                               # 'dipropylamine H+ (C6H16N+)'
                ident = ident[:-len(ion_txt) - 3]
            _PAM_REF.setdefault(RT.fkey(z), f"reference ion {ion_txt} ({ident})")
    return _PAM_REF


def _pam_mh_neutral(n, a):
    """The neutral of the [M+H]+ reading of the ion (n, a) on a PAm channel (X [M+C3H7NH3]+ -> X + C3H9N); None off
    the profile's channels or unreadable."""
    c = RT.fcounts(n)
    if not c or a not in REAGENT_ADDUCTS_BY_PROFILE[PAM_PROFILE]:
        return None
    return RT.fadd(dict(c), REAGENT_MOL_BY_PROFILE[PAM_PROFILE]["C3H9N"], 1) if a == PAM_CLUSTER else dict(c)


def _pam_mol_parts(z):
    """(k, w) when the counts ``z`` are k C3H9N + w H2O (k, w >= 0); else None."""
    if set(z) - {"C", "H", "N", "O"} or z.get("C", 0) % 3:
        return None
    k = z.get("C", 0) // 3
    w = z.get("O", 0)
    if z.get("N", 0) != k or z.get("H", 0) != 9 * k + 2 * w:
        return None
    return k, w


def _pam_reagent_identity(n, a) -> str:
    """The PAm reagent bucket (REAGENT_MOL_BY_PROFILE): the text of the row's own neutral ('propylamine',
    '2 propylamine + H2O', 'H2O' on the cluster) or the reference ion's ('reference ion C6H18N3O+ (...)'); else ''."""
    z = _pam_mh_neutral(n, a)
    if z is None:
        return ""
    kw = _pam_mol_parts(z)
    if kw is not None and kw[0] >= 1:
        k, w = kw
        k -= 1 if a == PAM_CLUSTER else 0                  # the row's own neutral: one C3H9N is the cluster's
        parts = [(k, "C3H9N"), (w, "H2O")]
        return " + ".join(f"{x} {REAGENT_NAME[m]}" if x > 1 else REAGENT_NAME[m] for x, m in parts if x)
    return _pam_ref_ions().get(RT.fkey(z), "")


def reagent_identity(n, a, pol, profile: str = "") -> str:
    """The reagent decomposition text ('HBr', 'urea + H2O', ...) when the
    neutral is a non-negative combination of the reagent's own molecules with
    >= 1 non-water molecule (water alone only on a cluster adduct), read on a
    reagent adduct; else ''. ``profile`` PAm reads the PAm tables
    (`_pam_reagent_identity`); any other profile the polarity's."""
    if profile == PAM_PROFILE:
        return _pam_reagent_identity(n, a)
    if a not in REAGENT_ADDUCTS[pol]:
        return ""
    c = RT.fcounts(n)
    if not c:
        return ""
    c = dict(c)
    if pol == "negative":
        if set(c) - {"H", "N", "^N", "O", "Br"}:
            return ""
        x14, x15, xb = c.get("N", 0), c.get("^N", 0), c.get("Br", 0)
        w = c.get("O", 0) - 3 * (x14 + x15)
        if w < 0 or c.get("H", 0) != x14 + x15 + xb + 2 * w:
            return ""
        parts = [(x14, "HNO3"), (x15, "H^NO3"), (xb, "HBr"), (w, "H2O")]
        main = x14 + x15 + xb
    else:
        if set(c) - {"C", "H", "N", "O"}:
            return ""
        u = c.get("C", 0)
        nh3 = c.get("N", 0) - 2 * u
        w = c.get("O", 0) - u
        if nh3 < 0 or w < 0 or c.get("H", 0) != 4 * u + 3 * nh3 + 2 * w:
            return ""
        parts = [(u, "urea"), (nh3, "NH3"), (w, "H2O")]
        main = u + nh3
    if main == 0 and not (w > 0 and a in CLUSTER_ADDUCTS):
        return ""
    return " + ".join(f"{k if k > 1 else ''}{m}" if k > 1 else m for k, m in parts if k)


# ---------------------------------------------------------------------------
# step 0: below_assignability setters (parsed from tier_reason || commentary; see BACKLOG)
# ---------------------------------------------------------------------------
O11_SETTER = "O-count beyond validated chemistry (O>=11, mass-saturated)"
O11_NOTE = "O>=11 on a mass-saturated window (degeneracy statement, not a rejection)"
BELOW_SETTERS = [
    (O11_SETTER, r"below-assignability \(O>=11", "implausible"),
    ("O-monster", r"oxygen-lattice monster", "implausible"),
    ("carbon cluster", r"carbon cluster \(DBE/C", "implausible"),
    ("(H+F)/C", r"implausibly carbon-rich", "implausible"),
    ("implausible ionization", r"pure hydrocarbon via|N-only neutral via", "implausible"),
    ("off-calibration residual", r"speculative residual fit -- off-calibration", "implausible"),
    ("unconfirmed fluorine", r"unconfirmed fluorine", "implausible"),
    # a CF2 ladder that a line refutes (fluorine.veto_note: the 14N twin of the reading's 15N alias, or its own
    # 13C line against the carbon count): the reading is refuted, not merely unconfirmed, so the fluorine 5a
    # ceiling (FLUORINE_REASON alone) does not apply -- the stricter outcome stands
    ("refuted fluorine ladder", r"does not lift the refusal", "implausible"),
]
DEGEN_TEXTS = [
    ("mass-degenerate", r"mass-degenerate: \d+ plausible formulas share this mass|mass-saturated window \(degeneracy audit\)"),
    ("near-tie", r"alternative\(s\) within \S+ effective score and no isotope / cross-channel|near-tie: best alternative"),
]


def _txt(v) -> str:
    """A text cell: NaN / NA / None / 'nan' / '<NA>' read as ''."""
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = str(v)
    return "" if s in ("nan", "<NA>") else s


def classify_below_row(tier_reason, commentary):
    t = f"{_txt(tier_reason)} || {_txt(commentary)}"
    setters = [lab for lab, pat, _k in BELOW_SETTERS if re.search(pat, t)]
    degen = [lab for lab, pat in DEGEN_TEXTS if re.search(pat, _txt(tier_reason))]
    klass = "implausible" if setters else "degeneracy/tie" if degen else "unclassified"
    return klass, setters, degen


def below_classes(per_file: dict) -> dict:
    """{(neutral, adduct): dict(klass, setters, degen, n_rows)} over the pair's
    below_assignability M0 rows in every file; setters = the sorted union."""
    from peaky.assignment import evidence as EV
    acc = defaultdict(lambda: dict(klass=set(), setters=set(), degen=set(), n_rows=0))
    for _sid, led in per_file.items():
        if "below_assignability" not in led.columns:
            continue
        m = led[(led["role"] == "M0") & led["below_assignability"].map(EV.truthy)]
        for r in m.itertuples(index=False):
            klass, setters, degen = classify_below_row(getattr(r, "tier_reason", ""), getattr(r, "commentary", ""))
            a = acc[(str(r.neutral_formula), str(r.adduct))]
            a["klass"].add(klass)
            a["setters"] |= set(setters)
            a["degen"] |= set(degen)
            a["n_rows"] += 1
    out = {}
    for k, a in acc.items():
        ks = a["klass"]
        out[k] = dict(klass="implausible" if "implausible" in ks else "unclassified" if "unclassified" in ks
                      else "degeneracy/tie", setters=sorted(a["setters"]), degen=sorted(a["degen"]), n_rows=a["n_rows"])
    return out


def _b(v) -> bool:
    from peaky.assignment import evidence as EV
    return bool(EV.truthy(v)) if not isinstance(v, (bool, np.bool_)) else bool(v)


def _fnum(v) -> float | None:
    """A finite float, or None (NaN, NA, '', unreadable)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _signed(x: float, nd: int, sign: bool) -> str:
    """``x`` at ``nd`` decimals; a value that rounds to zero prints as zero (never '-0.00')."""
    r = round(float(x), nd)
    r = 0.0 if r == 0 else r
    return f"{r:+.{nd}f}" if sign else f"{r:.{nd}f}"


def scored_text(c: dict) -> str:
    """One competitor left as `competitors_scored` writes it: '<name> (<kind>, <ppm> ppm, ion_score <s>)', each
    number with the file it comes from where the competitor rows name it. ppm: the competitor row's (a mass reading's
    at the pooled m/z, no file; an engine alternative's ('alt' / 'tie') the best-scoring alternative's where that one
    is inside the window or tied, else the first such alternative in the file whose id sorts first, its file
    `ppm_file`); ion_score: the engine's BEST ion_score over every per-file alternative of that ion (inside the
    window or not), its file `ion_score_file`. One alternative gave both: '..., ion_score <s>, file <f>)';
    two files: '<ppm> ppm in file <f1>, ion_score <s> in file <f2>'; a mass reading's score: 'ion_score <s> from
    file <f>'. 'n/a' where absent; a frame with no file columns names none. A value that rounds to zero prints
    unsigned zero (never '-0.00 ppm' / 'ion_score -0.000'). ion_score is the engine's match score, not isotope
    evidence (it under-reads halogen-rich ions)."""
    p, s = c.get("ppm"), c.get("score")
    sf = (c.get("file") or "") if s is not None else ""
    pf = (c.get("pfile") or "") if p is not None else ""
    ptxt = f"{_signed(p, 2, True)} ppm" if p is not None else "ppm n/a"
    stxt = "ion_score " + (_signed(s, 3, False) if s is not None else "n/a")
    if pf and sf and pf == sf:
        body = f"{ptxt}, {stxt}, file {sf}"
    else:
        body = (ptxt + (f" in file {pf}" if pf else "") + ", " + stxt
                + ((f" in file {sf}" if pf else f" from file {sf}") if sf else ""))
    return f"{c['name']} ({c.get('kind', '')}, {body})"


# ---------------------------------------------------------------------------
# the internal pass (steps 0-2 + the route / ladder anchors of the series exclusion)
# ---------------------------------------------------------------------------
# the in-pass route aliases (Y = X - L explains both route ions); a locked side channel's alias never applies
ROUTE_ALIAS = {"negative": [("formate", {"C": 1, "H": 2, "O": 2}, "deprotonation")],
               "positive": [("NH4+", {"N": 1, "H": 3}, "protonation")]}
MAX_PASSES = 20


class Prepared:
    """One source after pass B, in the form the decision reads: ``P`` (one row
    per pair: the pair facts + pass B), ``comps`` (competitor rows), ``pf``
    ({sid: ledger}), ``ctx`` (levels.context.RunContext), ``lists``
    (ContextLists), ``ts`` (route co-variation groups or None), ``tol_ppm``
    (the ladder spacing window), ``pol``, ``run_classes`` (the source's own
    route classes, locked side classes removed), ``below`` (below_classes),
    ``alien`` (rule K 14N pairs), ``arm`` (one-file minima: route co-files 1,
    ladder files 1, no partners), ``skip_m0``, ``gate`` (AmineGate | None),
    ``lead_by`` ({(n, a): setter text})."""

    def __init__(self, *, name, P, comps, pf, ctx, lists, ts, tol_ppm, pol, run_classes, below, alien, arm,
                 skip_m0, gate=None, lead_by=None):
        self.name, self.P, self.comps, self.pf, self.ctx, self.lists = name, P.reset_index(drop=True), comps, pf, ctx, lists
        self.ts, self.tol_ppm, self.pol, self.run_classes = ts, tol_ppm, pol, run_classes
        self.below, self.alien, self.arm, self.skip_m0, self.gate = below, alien, arm, skip_m0, gate
        self.lead_by = lead_by or {}


def _lift_hit_filter(S):
    """A predicate on ContextLists hits: True for a hit whose list maps (through sources.toml ``inputs.snapshot``)
    to a source of role `lift`, or a pass-0 registry hit; either only for an entry that names its compound. Level option
    ``inpass_listed = all`` restores the pre-universe reading (every active-list hit)."""
    opts = getattr(S, "level_options", None) or {}
    if opts.get("inpass_listed") == "all":
        return lambda h: True
    roles = getattr(S, "roles", None)
    if roles is None:
        from peaky.assignment import reflists as RL
        roles = RL.roles_in_force()
    by_snap = {}
    for sid, src in roles.sources.items():
        for inp in src.get("inputs") or ():
            if "snapshot" in inp:
                by_snap.setdefault(inp["snapshot"], []).append(sid)

    def ok(h):
        hid = str(h.get("id", ""))
        # only an entry that names its compound makes the token, from the registry or a reflist alike (a class-scope
        # family's generic label, or a class snapshot's entry, names none)
        if h.get("named") is False or h.get("kind") == "class":
            return False
        if hid.startswith("registry:"):
            # the registry makes the token only while its source is an active lift source (when declared)
            return (roles.active("registry") and roles.role("registry") == "lift") if "registry" in roles.sources \
                else True
        if hid.startswith("reflist:"):
            sids = by_snap.get(hid.split(":", 1)[1], [])
            return len(sids) == 1 and roles.active(sids[0]) and roles.role(sids[0]) == "lift"
        return False
    return ok


def run_classes_of(engine_channels) -> set:
    """The source's own route classes: those of its reagent profile's adducts,
    minus a locked side channel's class."""
    rc = {RT.route_class(x) for x in engine_channels} - {None}
    return rc - {cl for cl, nm in RT.SIDE_CLASSES.items() if SPL.is_locked(nm)}


# C47 (rule changes adopted on 2026-10-05 after the scale landed):
#  * `lowconf` ALONE (every row of the pair Low / Suspect, no other rejection) is
#    a 5a CEILING, not a rejection: the pair is levelled on its facts and reads at
#    most 5a -- "not established", where 5b says "refuted". It still anchors
#    nothing (no member of the series exclusion, no route, no ladder). On the two
#    Orbitrap runs the scale was validated on, lowconf alone was the only reason
#    of 86 (labelled nitrate) and 174 (uronium; 174 of its 185 5b pairs) 5b pairs,
#    and the C42 recentring alone moved 40 of them out and 13 in -- the flag
#    tracks the calibration centre more than the chemistry.
#  * a reference list that rescued a dim reading (a tentative lead whose setter
#    is `reflist_dim`) may not also certify it at 3c through its named entry:
#    the pair takes the level its other facts give (tag `3c withheld`).
LOWCONF_REASON = "lowconf"
LOWCONF_CEILING_WHY = ("engine confidence Low/Suspect in every file: not established (5a ceiling; a file at "
                       "Good or High lifts it), not refuted")
#  * unconfirmed fluorine ALONE (cleanup.demote_unconfirmed_fluorine's below flag, possibly with lowconf) is the
#    same 5a ceiling: 19F is monoisotopic, so MS1 can never confirm the F count -- the reading is not established,
#    and nothing refutes it. A 2026 chamber campaign's labelled-nitrate MS2 set confirmed 43 of the 49 right
#    readings this flag alone held at 5b.
FLUORINE_REASON = "below: unconfirmed fluorine"
FLUORINE_CEILING_WHY = ("fluorine count unconfirmable in MS1 (19F has no isotope line): not established "
                        "(5a ceiling), not refuted")
#  * so is fluorine read off a CF2 ladder that lifted the refusal but is not full (fewer than 3 committed
#    members, or an untested 15N alias: the reading stays Candidate, its F count unconfirmed) -- the
#    stricter outcome where the ladder admits the reading and the ceiling governs its level
FLUORINE_LADDER_REASON = "fluorine ladder incomplete"
#  * a TOF pair whose pooled m/z lies on a self-calibrated stretch of its batch's axis the levels do not trust
#    (batch.tofaxis: inside the fitted span, outside the reference span, self-calibrants' leave-one-out sigma above
#    SELF_SCOPE_MAX_SIGMA_PPM) is the same 5a ceiling: a level-5 mass must sit in the calibrated window. Past the fitted
#    span (below the first / above the last anchor) there is no such ceiling: checks against reference identifications (the reading
#    keeps its own off-window test, TOF_OFFWIN_REASON, and the F2 note). The reason's key text is kept as it was.
TOF_EXTRAPOLATED_REASON = "outside the calibrated window (TOF axis extrapolated)"
TOF_EXTRAPOLATED_WHY = ("m/z on a self-calibrated stretch of the TOF mass axis the levels do not trust: not established "
                        "(5a ceiling; a reference ion there lifts it), not refuted")
#  * so is a TOF reading carrying silicon off any siloxane-step chain (source.tof_pair_facts): a TOF tests no
#    silicon line (29Si / 30Si sit inside the 13C / 18O lines' width), so the Si count is unconfirmable -- as
#    fluorine's is in MS1 -- unless the chain evidences the family
TOF_SILICON_REASON = "silicon unconfirmable on a TOF (no siloxane chain)"
TOF_SILICON_WHY = ("silicon count unconfirmable on a TOF (29Si / 30Si sit inside the 13C / 18O lines' width) and no "
                   "siloxane-step chain evidences it: not established (5a ceiling), not refuted")
#  * and so is a TOF reading whose own mono ion lies outside the pair's calibrated window (source.tof_window_facts:
#    the axis's window at the pooled m/z, widened by the pair's own position uncertainty): its mass is not in the window
TOF_OFFWIN_REASON = "committed reading outside its calibrated window (TOF)"
TOF_OFFWIN_WHY = ("the committed reading's own mass lies outside the pair's calibrated window (TOF axis, widened by "
                  "the pair's position uncertainty): not established (5a ceiling), not refuted")
CEILING_REASONS = frozenset({LOWCONF_REASON, FLUORINE_REASON, FLUORINE_LADDER_REASON, TOF_EXTRAPOLATED_REASON,
                             TOF_SILICON_REASON, TOF_OFFWIN_REASON})
#: on a TOF the positive fact may also be the two routes co-varying above the run's calibrated bar (P column
#: ``tof_route_fact``), and 3c needs a positive fact: the evidence-graded scale's level 3 is 4a plus an outside
#: claim, and a TOF pin alone rests on wider windows
TOF_4A_LIFT = ("4a needs a positive fact: an ion fact (an own in-band 37Cl / 81Br line of the neutral's elements; it "
               "confirms the ion, the split stays by exclusion) or a split fact (its two routes co-varying above the "
               "run's calibrated bar, or the same neutral through the other reagent co-varying above the calibrated "
               "same-air bar; the split measured)")
#: what lifts an Orbitrap's pinned 4b to 4a: every 4a fact and the 13C conditions (the route fact on every
#: instrument, the 13C gate: the 13C line at predicted S/N >= 10 in the run's own band or, without one, the fixed band; the
#: same-air fact where a same-air partner is attached)
ORBI_4A_ION_FACTS = ("an own in-band isotope line of the neutral's elements (13C only where predicted at S/N >= 10 "
                     "and inside the run's own 13C band, or the fixed 0.5-2x band where the run has none, or rule C's "
                     "batch reading within max(1, 10 %) of the carbon count over >= 8 spectra at predicted S/N >= 10)",)
ORBI_4A_SPLIT_FACTS = ("the 15N label", "its two routes co-varying above the run's calibrated bar",
                       "the same neutral through the other reagent co-varying above the calibrated same-air bar")
ORBI_4A_FACTS = ORBI_4A_ION_FACTS + ORBI_4A_SPLIT_FACTS


def _or_list(facts) -> str:
    facts = list(facts)
    return facts[0] if len(facts) == 1 else ", ".join(facts[:-1]) + ", or " + facts[-1]


def fact_list_text(ion_facts, split_facts=()) -> str:
    """'4a needs a positive fact: an ion fact (a; it confirms the ion, the split stays by exclusion) or a split fact
    (b, ... or z; the split measured)'; without split facts '4a needs a positive fact (a, ... or z)'."""
    if not split_facts:
        return "4a needs a positive fact (" + _or_list(ion_facts) + ")"
    return ("4a needs a positive fact: an ion fact (" + _or_list(ion_facts)
            + "; it confirms the ion, the split stays by exclusion) or a split fact (" + _or_list(split_facts)
            + "; the split measured)")


ORBI_4A_LIFT = fact_list_text(ORBI_4A_ION_FACTS, ORBI_4A_SPLIT_FACTS)
#: what a 4a / 3c / 2c row whose facts are all ion facts adds to its would_lift: its split stands by exclusion
#: (words only, no level above it needs a split fact)
LIFT_SPLIT_FACT = ("the split stands by exclusion: a split fact (the 15N label, a route, the same-air partner, an "
                   "MS2 reagent release) would measure it (the level would not change)")
#: the pre-universe rule (scales 0.11.0-0.12.1; since 0.13.0 the naming option rule = legacy): levels 1, 2 and 3
#: all build on 4a, on every instrument -- a pinned pair with a named entry and no positive fact reads 4b (on an
#: Orbitrap it read 3c before), and its row says why; since 0.13.0 the universe rule (levels.naming) lets 3c sit on 4b
LIFT_3C_NEEDS_FACT = "3c needs a positive fact (4a) beside the named entry: level 3 builds on 4a"
TOF_3C_NEEDS_FACT = LIFT_3C_NEEDS_FACT          # the TOF rule is now every instrument's (name kept for its readers)
#: the level gradient: a citable name on a 4b (pinned, no positive fact) is a LISTED CANDIDATE, not 3c (3c then needed a
#: measured fact beside the citable named entry)
NAMED_NO_FACT_TAG = "listed candidate (not 3c: no positive fact -- level 3 builds on 4a): "
NAMED_NO_FACT_KIND = "listed candidate"
#: level option label_alone_4b (naming.label_alone_4b): the record of a reading whose only 4a fact is the 15N label.
#: The texts name no level: on an Orbitrap with a universe such a row can still reach 3c by name on its 4b base
LABEL_ALONE_FACT = "none (15N label alone: the label pins the split; no other positive fact)"
LABEL_ALONE_TAG = "15N label alone: no 4a fact (the label pins the split; no other positive fact)"
LABEL_ALONE_KIND = "15N label alone"
#: ... where the row's only own in-band line is an O line of a labelled adduct whose reagent brings O to the ion
#: ([M+^NO3]- and its clusters): with label_alone_4b on that line is no fact of the neutral either; the evidence names
#: it (LABEL_ALONE_FACT_O), a second tag kind counts such rows apart
LABEL_ALONE_FACT_O = ("none (15N label alone: the label pins the split; the O line(s) {lines} not counted: the "
                      "labelled reagent brings O to the ion; no other positive fact)")
LABEL_ALONE_O_TAG = "reagent O line not counted: the labelled reagent brings O to the ion (label_alone_4b = on)"
LABEL_ALONE_O_KIND = "reagent O line not counted"
#: what lifts such a row on an Orbitrap: the 4a facts without the label, which counts only beside another fact
LABEL_ALONE_LIFT_TAIL = "; the 15N label pins the split but is no 4a fact by itself (label_alone_4b = on)"
ORBI_4A_LIFT_LABEL_ALONE = fact_list_text(ORBI_4A_ION_FACTS, ORBI_4A_SPLIT_FACTS[1:]) + LABEL_ALONE_LIFT_TAIL
#: ... on a row whose O line(s) the labelled reagent brings were not counted (tag kind LABEL_ALONE_O_KIND): the own-line
#: fact it offers excludes such a line (an O line of that ion lifts nothing, so it is not offered as a lift)
LABEL_ALONE_O_EXCEPT = "other than an O line the labelled reagent brings to the ion"
ORBI_4A_ION_FACTS_LABEL_ALONE_O = (ORBI_4A_ION_FACTS[0].replace("of the neutral's elements",
                                                                "of the neutral's elements " + LABEL_ALONE_O_EXCEPT, 1),)
assert LABEL_ALONE_O_EXCEPT in ORBI_4A_ION_FACTS_LABEL_ALONE_O[0]
ORBI_4A_LIFT_LABEL_ALONE_O = (fact_list_text(ORBI_4A_ION_FACTS_LABEL_ALONE_O, ORBI_4A_SPLIT_FACTS[1:])
                              + LABEL_ALONE_LIFT_TAIL)


def reagent_brings_o(neutral, adduct) -> bool:
    """A labelled adduct whose reagent brings O to the ion (it carries the reagent's ^N, and more O than the neutral):
    an O isotope line of such an ion is no fact of the neutral under the level option label_alone_4b."""
    ion = SP.ion_counts_of(neutral, adduct)
    own = RT.fcounts(str(neutral)) or {}
    return ion.get("^N", 0) > 0 and ion.get("O", 0) > own.get("O", 0)


def reagent_o_lines(lines) -> str:
    """The O lines among matched-line labels ('|'-joined, e.g. '18O|37Cl' -> '18O'): the lines LABEL_ALONE_FACT_O
    names as not counted (a line of another element is not one the labelled reagent brings)."""
    return "|".join(x for x in _txt(lines).split("|")
                    if (m := re.fullmatch(r"\d*([A-Z][a-z]?)\d*", x.strip())) and m.group(1) == "O")


def orbi_4a_lift(label_alone: bool = False, reagent_o: bool = False) -> str:
    """What lifts an Orbitrap's pinned 4b to 4a: ORBI_4A_LIFT, or on a row the level option label_alone_4b holds
    at 4b (the 15N label its only fact) the same facts without the label; ``reagent_o`` (the row's O line the labelled
    reagent brings was not counted): its own-line fact names that exception too."""
    if not label_alone:
        return ORBI_4A_LIFT
    return ORBI_4A_LIFT_LABEL_ALONE_O if reagent_o else ORBI_4A_LIFT_LABEL_ALONE
#: the pre-universe rule (scales 0.11.0-0.12.1; since 0.13.0 the naming option rule = legacy): 3c needs a citable,
#: versioned list -- a name no such list carries (an expert or registry name without a citation, levels.citations)
#: is a tag; the pair keeps the level its facts give
LIFT_3C_CITABLE = "3c needs a citable, versioned list naming the neutral (the name here has no citation: a tag)"
UNCITED_TAG = "name without a citable, versioned list (a tag, not 3c): "
UNCITED_KIND = "named, not citable"
#: a registry entry whose citation the maintainer has not supplied yet keeps its 3c; the
#: row says so (levels.citations.STATUS_PENDING)
PENDING_TAG = "citation pending (registry entry; the citation is to be supplied): "
PENDING_KIND = "citation pending"
FLUORINE_CEILINGS = frozenset({FLUORINE_REASON, FLUORINE_LADDER_REASON})
LEAD_RESCUE_SETTER = "reflist_dim"
#: the per-row element opening: the in-pass why of a row pinned only by its own element pattern (no anchor token)
OPENED_WHY = "split pinned by its own element pattern (not an anchor)"
#: the tag kind of the list-rescue withholding's 3c (levels.ms2 reads it: an MS2-made 4a takes no 3c from that list)
WITHHELD_KIND = "3c withheld (list rescued the lead)"
#: the tag kind prefix of a 5a ceiling beneath a 5b's rejection (no ceiling is in force on a 5b, so `ceilings` is
#: empty there; levels.ms2 reads it: MS2 precedence does not lift a 5b whose ceiling would hold)
CEILING_UNDER_5B = "ceiling under 5b: "
#: the list-rescue withholding's would-lift: levels.naming withholds the universe lift once a list rescued the lead (lead_by reflist_dim),
#: whatever list names the neutral -- what moves the row is MS2 / standards, or a run in which no list rescues a lead
LIFT_3C_WITHHELD = ("3c withheld: a list rescued this reading -- what moves it: MS2 / standards, or a run in "
                    "which no list rescues the lead (--list-roles off, the CLI default)")


# ---------------------------------------------------------------------------
# the 5b reason fields (scale 0.11.0): today's reasons as why_code tokens
# ---------------------------------------------------------------------------
#: an isotope check's veto (batch/iso_checks.py; 'SAT' = the merged-ledger isotopologue gate, 'WD' = the non-analyte batch stage's
#: withdrawal of another trace's isotope line) -> token (group 1)
ISO_CHECK_TOKEN = {"C": "contradicted_carbon_count", "REQ": "contradicted_required_line_absent",
                   "HIGH": "contradicted_line_too_high", "SAT": "contradicted_isotopologue_of_other",
                   "WD": "contradicted_isotopologue_of_other"}      # WD: the non-analyte stage's withdrawal (iso_checks)
#: the committed reading's own-line tests (levels/lines.py; 'k' is a competitor's twin test only) -> token (group 1)
OWN_LINE_TOKEN = {"a": "contradicted_own_line_a", "b": "contradicted_own_line_b", "c": "contradicted_own_line_c",
                  "k": "contradicted_own_line_k"}
#: rule K: the reagent's two isotopologues refute the cluster reading (group 1)
LABEL_TWIN_TOKEN = "contradicted_label_twin"
#: a below-assignability setter (BELOW_SETTERS; the note names it): a declared chemistry rule, not a measurement
#: (group 2: never counted as "contradicted" until it is ruled on)
CHEMISTRY_RULE_TOKEN = "chemistry_rule"
#: a below flag no setter text explains (group 4: nothing to test)
SETTER_NOT_FOUND_TOKEN = "setter_not_found"
SETTER_NOT_FOUND_NOTE = "below_assignability set; no setter text in tier_reason / commentary names it"
#: the BELOW_SETTERS setter that is a 5a ceiling (FLUORINE_REASON), not a rule rejection
FLUORINE_SETTER = "unconfirmed fluorine"
#: a 5a ceiling reason (the `rej` key text) -> token (group 5, never in rejected_by)
CEILING_TOKEN = {LOWCONF_REASON: "low_confidence", FLUORINE_REASON: "fluorine_ladder_incomplete",
                 FLUORINE_LADDER_REASON: "fluorine_ladder_incomplete", TOF_EXTRAPOLATED_REASON: "axis_extrapolated",
                 TOF_SILICON_REASON: "silicon_unresolved", TOF_OFFWIN_REASON: "off_axis_window"}
#: pass B's enumeration cause (competitors.no_comp_why) -> token (group 4); the values are the tokens themselves
NO_COMP_TOKEN = {CP.NO_COMP_NO_ION: CP.NO_COMP_NO_ION, CP.NO_COMP_NO_COUNTS: CP.NO_COMP_NO_COUNTS,
                 CP.NO_COMP_OUTSIDE: CP.NO_COMP_OUTSIDE}
NO_COUNTS_NOTE = "the committed ion has no element counts"
#: the levels whose rows carry no reason field at all (the reagent bucket, not assessed, no level)
NO_REASON_LEVELS = ("reagent", "NA", "")


def why_codes_of(r, below: dict) -> dict:
    """The why_code tokens behind one pair's step 0 (the same facts `inpass` builds its `rej` list from), as
    {'rejected': [(token, note)], 'untested': [(token, note)], 'ceilings': [(token, note)]}. `r` = the pair's row
    of the prepared table (pair facts + pass B); `below` = its `below_classes` entry. Tokens state what happened,
    never a level; which of them a row prints is `reason_fields`' job (by the level)."""
    rejected, untested, ceilings = [], [], []
    if _b(getattr(r, "iso_veto", False)):
        from peaky.batch import iso_checks as IC
        rejected += [(ISO_CHECK_TOKEN[c], n) for c, n in IC.veto_checks(_txt(getattr(r, "iso_note", "")))
                     if c in ISO_CHECK_TOKEN]
    if _b(getattr(r, "label_veto", False)):
        rejected.append((LABEL_TWIN_TOKEN, _txt(getattr(r, "label_note", ""))))
    if _b(getattr(r, "lowconf", False)):
        ceilings.append((CEILING_TOKEN[LOWCONF_REASON], LOWCONF_REASON))
    if _b(getattr(r, "below", False)):
        sets = list((below or {}).get("setters", []))
        if not sets:
            untested.append((SETTER_NOT_FOUND_TOKEN, SETTER_NOT_FOUND_NOTE))
        elif not set(sets) <= {O11_SETTER}:
            if FLUORINE_SETTER in sets:
                ceilings.append((CEILING_TOKEN[FLUORINE_REASON], FLUORINE_REASON))
            rule = [x for x in sets if x != FLUORINE_SETTER]
            if rule:
                rejected.append((CHEMISTRY_RULE_TOKEN, " & ".join(rule)))
    if _b(getattr(r, "f_ladder_lift", False)):
        ceilings.append((CEILING_TOKEN[FLUORINE_LADDER_REASON], FLUORINE_LADDER_REASON))
    if _b(getattr(r, "committed_contradicted", False)):
        tests = [t for t in _txt(getattr(r, "committed_tests", "")).split("|") if t]
        notes = _txt(getattr(r, "committed_test_notes", "")).split(" || ")
        notes += [""] * (len(tests) - len(notes))
        rejected += [(OWN_LINE_TOKEN[t], notes[j]) for j, t in enumerate(tests) if t in OWN_LINE_TOKEN]
    for flag, reason in (("tof_extrapolated", TOF_EXTRAPOLATED_REASON), ("tof_silicon", TOF_SILICON_REASON),
                         ("tof_off_window", TOF_OFFWIN_REASON)):
        if _b(getattr(r, flag, False)):
            ceilings.append((CEILING_TOKEN[reason], reason))
    why = _txt(getattr(r, "no_comp_why", ""))
    if why in NO_COMP_TOKEN:
        note = (_txt(getattr(r, "space_note", "")) or _txt(getattr(r, "outside_space", ""))
                if why == CP.NO_COMP_OUTSIDE else
                _txt(getattr(r, "outside_space", "")) if why == CP.NO_COMP_NO_ION else NO_COUNTS_NOTE)
        untested.append((NO_COMP_TOKEN[why], note))
    return {"rejected": _once(rejected), "untested": _once(untested), "ceilings": _once(ceilings)}


def _once(pairs: list) -> list:
    """Each token once, at its first place with its first note (the fluorine setter and the CF2-ladder ceiling
    share one token)."""
    seen, out = set(), []
    for t, n in pairs:
        if t not in seen:
            seen.add(t)
            out.append((t, n))
    return out


def reason_fields(codes: dict, level) -> dict:
    """The five reason fields of a row at `level` (scale.REASON_COLUMNS) from `why_codes_of`: rejected_by /
    rejected_note and untested / untested_why on a 5b only, ceilings on a 5a only (where a 5a ceiling is in force:
    a ceiling token on a 5a row is one -- a ceiling alone makes 5a, beside a rejection 5b); nothing on the reagent
    bucket, NA or no level. A token outside the closed list, or outside its field's groups (vocab.FIELD_GROUPS),
    is an error."""
    lv = _txt(level)
    out = {c: "" for c in SC.REASON_COLUMNS}
    if lv in NO_REASON_LEVELS:
        return out
    for key, field, note in (("rejected", "rejected_by", "rejected_note"), ("untested", "untested", "untested_why"),
                             ("ceilings", "ceilings", None)):
        pairs = list(codes.get(key) or [])
        for t, _n in pairs:
            if VB.group(t) not in VB.FIELD_GROUPS[field]:
                raise ValueError(f"why_code {t!r} (group {VB.group(t)}) does not belong in {field}")
        if note is not None and lv != "5b":
            continue
        if note is None and lv != "5a":
            continue                 # a ceiling is in force on a 5a only (never on a 5b or above 5a)
        out[field] = "|".join(t for t, _n in pairs)
        if note is not None:
            out[note] = " || ".join(_txt(n) for _t, n in pairs) if pairs else ""
    return out


def adm_other_tag(adm_other, word: str) -> str:
    """The NH4 admissibility rule's tag where Y's reagent adduct ion is present under another reading; ``word`` names
    the reagent's adduct ions ('uronium'; 'propylaminium' on PAm: `split.AmineGate.word`)."""
    head = f"{word} adduct ion present: "
    return (f"NH4 reading admissible (NH4 admissibility rule): Y's {word} adduct ion is present under another reading: "
            + "; ".join(f"{Y} -- {ga['why'].replace(head, '')}" for Y, ga in adm_other))


def lead_rescued(lead_by) -> bool:
    """Did a reference list rescue this pair (a `lead_by` text naming the
    `reflist_dim` setter; the pooled text joins setters with ',' or '|')?"""
    t = _txt(lead_by)
    return any(x.strip() == LEAD_RESCUE_SETTER for x in re.split(r"[,|]", t)) if t else False


def inpass(S: Prepared, partners=None) -> dict:
    """The internal pass over a source. ``partners`` = {neutral: {route class:
    [partner text]}} (other-source partners; None on a partner pass and on a
    one-file source)."""
    P = S.P
    n = len(P)
    pol = S.pol
    ctx = S.ctx
    arm = S.arm
    keys = list(zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)))
    nfiles = pd.to_numeric(P["n_files_obs"], errors="coerce").fillna(0).astype(int).to_numpy()
    # ---- step 0 ----
    prof = profile_of(S)
    reag = [reagent_identity(nn, aa, pol, prof) for nn, aa in keys]
    below = [S.below.get(k, {}) for k in keys]
    rej = []
    o11_note = [""] * n
    for i, r in enumerate(P.itertuples(index=False)):
        b = [x for x in ("iso_veto", "label_veto", "lowconf") if _b(getattr(r, x))]
        if _b(r.below):
            sets = below[i].get("setters", [])
            if sets and set(sets) <= {O11_SETTER}:
                o11_note[i] = O11_NOTE
            else:
                # a below flag no setter text explains is rejected too (as built; see BACKLOG)
                b.append("below: " + (" & ".join(sets) if sets else "setter not found"))
        if _b(getattr(r, "f_ladder_lift", False)):
            b.append(FLUORINE_LADDER_REASON)
        if _b(r.committed_contradicted):
            b.append("own isotopes: " + _txt(r.committed_reasons)[:160])
        if _b(getattr(r, "tof_extrapolated", False)):
            b.append(TOF_EXTRAPOLATED_REASON)
        if _b(getattr(r, "tof_silicon", False)):
            b.append(TOF_SILICON_REASON)
        if _b(getattr(r, "tof_off_window", False)):
            b.append(TOF_OFFWIN_REASON)
        rej.append(b)
    codes = [why_codes_of(r, below[i]) for i, r in enumerate(P.itertuples(index=False))]
    no_info = P["no_comp_info"].map(_b).to_numpy()
    ion_only = P["ion_only_reading"].map(_b).to_numpy()
    matched_els = [set(x for x in _txt(v).split(",") if x) for v in P["committed_matched"]]
    # ---- step 1: the competitors left by the isotope tests (route-excluded ones are never excluded) ----
    pos = {k: i for i, k in enumerate(keys)}
    left_of = defaultdict(list)
    if S.comps is not None and len(S.comps):
        for r in S.comps.itertuples(index=False):
            i = pos.get((str(r.neutral_formula), str(r.adduct)))
            if i is None or str(r.status) != "left":
                continue
            left_of[i].append(dict(name=str(r.competitor), kind=str(r.kind), neutral=_txt(r.comp_neutral),
                                   adduct=str(r.comp_adduct) if _txt(r.comp_adduct) else str(r.adduct),
                                   ppm=_fnum(getattr(r, "ppm", None)), score=_fnum(getattr(r, "ion_score", None)),
                                   file=_txt(getattr(r, "ion_score_file", None)),
                                   pfile=_txt(getattr(r, "ppm_file", None))))
    # ---- step 2 ----
    sp = [SPL.split(S, r) for r in P.itertuples(index=False)]
    # one ion's own 37Cl line that opened several of its readings says so on each (no level moves)
    SPL.own_line_shared([tuple(sorted(SP.ion_counts_of(nn, aa, getattr(r, "ion", None)).items())) or None
                         for (nn, aa), r in zip(keys, P.itertuples(index=False))], sp)
    pinned = np.array([x["pinned"] for x in sp], dtype=bool)
    label_pin = np.array([x["label_pin"] for x in sp], dtype=bool)
    # the per-row element opening: rows whose split was decided in their own opened element space (levels.hc0) anchor nothing
    opened = np.array([x["gi"].get("opened") is not None for x in sp], dtype=bool)
    # rule 2 (levels.hc0; level option hc0_step1): on an OPENED row whose own pattern pins a separable halogen set,
    # step 1 excludes every competitor left whose ion carries another (Br, Cl); isoline and same-set ones stay
    hc0_excl = hc0_step1_exclusions(S, left_of, sp, opened)
    elements = [set((RT.fcounts(nn) or {}).keys()) for nn, _ in keys]
    rcol = "route_fact" if "route_fact" in P.columns else "tof_route_fact"     # every instrument
    route_fact = [_txt(v) for v in P[rcol]] if rcol in P.columns else [""] * n
    route_uncounted = [""] * n       # the urea-cluster partner rule's overlay (below) fills it on a settled row
    cross_fact = [_txt(v) for v in P["tof_cross_fact"]] if "tof_cross_fact" in P.columns else [""] * n
    # the level gradient step 2a: rule C's batch 13C reading (source.batch_c13_facts) is an own 13C line of a pinned,
    # not ion-only pair whose neutral carries carbon and whose own lines do not already confirm it (support only)
    c13b = [_txt(v) for v in P["batch_c13_fact"]] if "batch_c13_fact" in P.columns else [""] * n
    c13r = [_txt(v) for v in P["batch_c13_range"]] if "batch_c13_range" in P.columns else [""] * n
    batch_c13 = np.array([bool(c13b[i]) and pinned[i] and not ion_only[i] and "C" in elements[i]
                          and "C" not in matched_els[i] for i in range(n)], dtype=bool)
    posfact = np.array([bool(label_pin[i]) or bool(matched_els[i] & elements[i]) or bool(route_fact[i])
                        or bool(cross_fact[i]) or bool(batch_c13[i]) for i in range(n)], dtype=bool)
    # level option label_alone_4b (naming.label_alone_4b): a pinned reading whose ONLY 4a fact is the 15N label reads
    # 4b -- the label still pins the split. One level definition per run: the internal pass's 4a and the TOF listed
    # anchor read `posfact_level` as the final level does (route, ladder and Orbitrap listed anchors read no positive
    # fact and are unchanged, so such a pair still makes partner tokens through them). An O line of a labelled adduct
    # whose reagent brings O ([M+^NO3]-: three O) is no other fact here; an MS2 reagent release of the pair
    # (S.ms2_release: levels.ms2.release_pairs, set by source.level_source) is one, so such a pair reads as off
    rel = getattr(S, "ms2_release", None) or set()
    if rel:
        from peaky.assignment.levels import ms2 as _MS2
        rel_i = np.array([_MS2.release_applies(rel, nn, aa, ion_only[i]) for i, (nn, aa) in enumerate(keys)],
                         dtype=bool)
    else:
        rel_i = np.zeros(n, dtype=bool)
    own_o = [(matched_els[i] & elements[i]) - ({"O"} if reagent_brings_o(*keys[i]) else set()) for i in range(n)]
    label_alone = np.array([bool(label_pin[i]) and not (bool(own_o[i]) or bool(route_fact[i]) or bool(cross_fact[i])
                                                        or bool(batch_c13[i]) or bool(rel_i[i])) for i in range(n)],
                           dtype=bool)
    from peaky.assignment.levels import naming as _NM
    label_alone_on = _NM.label_alone_4b(getattr(S, "level_options", None))
    posfact_level = posfact & ~label_alone if label_alone_on else posfact.copy()
    if not label_alone_on:
        label_alone = np.zeros(n, dtype=bool)
    tof = getattr(ctx, "tof_axis", None) is not None
    hits = [S.lists.hits(nn) for nn, _ in keys]
    # in-pass "listed": only hits of a list whose universe source has role `lift`
    # (or the pass-0 registry) make the INPASS_LISTED / routes+listed / ladder+listed tokens -- a count-only list
    # (S22), a record list (Kang) or an unmapped one never makes an anchor token for other runs
    _lift = _lift_hit_filter(S)
    listed = np.array([any(_lift(x) for x in h) for h in hits], dtype=bool)
    # C47: the list that rescued a dim reading may not certify it at 3c
    lead_reflist = np.array([lead_rescued(S.lead_by.get(k, "")) for k in keys], dtype=bool)
    # C47: lowconf alone is a 5a ceiling -- the pair is still no anchor for others (rej stays); so is unconfirmed
    # fluorine alone, with or without lowconf
    ceiling_only = np.array([bool(x) and all(y in CEILING_REASONS for y in x) for x in rej], dtype=bool)
    lowconf_only = np.array([bool(x) and all(y == LOWCONF_REASON for y in x) for x in rej], dtype=bool)
    fluorine_ceiling = np.array([bool(c) and bool(FLUORINE_CEILINGS & set(x)) for c, x in zip(ceiling_only, rej)],
                                dtype=bool)
    tof_ceiling = np.array([bool(c) and TOF_EXTRAPOLATED_REASON in x for c, x in zip(ceiling_only, rej)], dtype=bool)
    si_ceiling = np.array([bool(c) and TOF_SILICON_REASON in x for c, x in zip(ceiling_only, rej)], dtype=bool)
    offwin_ceiling = np.array([bool(c) and TOF_OFFWIN_REASON in x for c, x in zip(ceiling_only, rej)], dtype=bool)
    # ---- routes (in-pass anchors; tags in the record) ----
    rejected_mask = np.array([bool(x) for x in rej], dtype=bool)
    nonrej = ~rejected_mask & ~no_info & np.array([not x for x in reag], dtype=bool)
    committed_nonrej = {keys[i][0] for i in range(n) if nonrej[i]}
    route_info = [None] * n
    routes2 = np.zeros(n, bool)
    excl = {k for k, v in zip(keys, P["committed_contradicted"].map(_b)) if v} | set(S.alien)
    excl |= {k for k, a_, b_ in zip(keys, P["iso_veto"].map(_b), P["label_veto"].map(_b)) if a_ or b_}
    excl |= {keys[i] for i in range(n) if rejected_mask[i] or reag[i]}
    cof = 1 if arm else RT.ROUTE_COFILES
    rt, byfile = RT.routes_table(S.pf, S.run_classes, excl, cof, S.skip_m0)
    aliases = [x for x in ROUTE_ALIAS.get(pol, []) if not SPL.is_locked(x[0])]
    for i, (nn, aa) in enumerate(keys):
        own_cls = RT.route_class(aa)
        info = dict(own=[], cross=[], alias=[], r={}, failed=[])
        route_info[i] = info
        if own_cls is None or (nn, aa) in excl or ion_only[i]:
            continue
        t = rt.get(nn)
        if t is not None:
            for (A, B), nco in t["co"].items():
                if own_cls not in (A, B):
                    continue
                if nco < cof:
                    info["failed"].append(f"{A}+{B} co-seen in {nco} file(s)")
                    continue
                al = ""
                for aname, L, base in aliases:
                    if base not in (A, B):
                        continue
                    Y = RT.fsub(RT.fcounts(nn), L)
                    if not Y:
                        continue
                    okY, _w = SP.space_of(ctx, nn).plausible_neutral(Y)
                    yf = C.format_formula(Y)
                    if okY and yf in committed_nonrej:
                        al = f"{aname} alias {yf} (X - {C.format_formula(L)}) explains both route ions"
                        break
                rbest, nbest = np.nan, 0
                for a1 in sorted(t["adducts"].get(A, ())):
                    for a2 in sorted(t["adducts"].get(B, ())):
                        rr_, nn_ = RT.covary(S.ts, (nn, a1), (nn, a2))
                        if nn_ > 0 and (not np.isfinite(rbest) or (np.isfinite(rr_) and rr_ > rbest)):
                            rbest, nbest = rr_, nn_
                info["r"][(A, B)] = (rbest, nbest, nco)
                if al:
                    info["alias"].append(((A, B), al))
                else:
                    info["own"].append((A, B))
        if partners and nfiles[i] >= RT.CROSS_MIN_FILES and not arm and pinned[i]:
            for cl, srcs in partners.get(nn, {}).items():
                if cl in S.run_classes:
                    continue
                info["cross"].append((cl, "; ".join(srcs[:2])))
        elif partners and nfiles[i] >= RT.CROSS_MIN_FILES and not arm and not pinned[i]:
            lost = [cl for cl in partners.get(nn, {}) if cl not in S.run_classes]
            if lost:
                info["cross_refused"] = ("other-source route (" + ", ".join(sorted(lost)) + ") not counted: "
                                         "this ion's own split is open")
        self_ok = _b(P.at[i, "committed_plausible"])
        routes2[i] = bool((info["own"] or info["cross"]) and self_ok)
        if (info["own"] or info["cross"]) and not self_ok:
            info["blocked"] = "routes not counted: the committed neutral is not a plausible decomposition"
    heights = pd.to_numeric(P["height"], errors="coerce").fillna(0.0).to_numpy()
    br_own = RT.base_rate_own(pol, S.run_classes, byfile, keys, heights, cof)
    elig = np.array([nonrej[i] and not ion_only[i] and RT.route_class(keys[i][1]) is not None
                     and nfiles[i] >= RT.CROSS_MIN_FILES and pinned[i] and not opened[i] for i in range(n)])
    br_cross = RT.base_rate_cross(pol, S.run_classes, partners, keys, elig) if (partners and not arm) else None
    # ---- iterate: series exclusion + ladder (anchors = route-anchored pairs) ----
    member = nonrej
    member_ions = set()
    for i in np.flatnonzero(member):
        k = RT.ion_key(keys[i][0], keys[i][1], P.at[i, "ion"] if "ion" in P.columns else None)
        if k:
            member_ions.add(k)
    D = P[["neutral_formula", "adduct", "mz"]].copy()
    lmin = 1 if arm else RT.LADDER_MIN_FILES

    def inpass_level(i, left, homo):
        """The internal pass's natural (level, why) of pair i."""
        if opened[i] and pinned[i] and not left and not (rej[i] and not ceiling_only[i]) and not reag[i] \
                and not no_info[i]:
            # the per-row element opening: a row pinned only by its own element pattern neither anchors nor receives routes (level option row_open)
            return ("4a" if posfact_level[i] else "4b"), OPENED_WHY
        if reag[i]:
            return "reagent", "reagent identity (" + reag[i] + ")"
        if rej[i] and not ceiling_only[i]:
            return "5b", "rejected: " + "; ".join(rej[i])
        # a tentative lead has no level effect (the lead gate is off)
        if no_info[i]:
            return "5b", "untestable"
        if left:
            return "5a", f"competitors left ({len(left)})"
        if ion_only[i]:
            return "4b", "ion formula only"
        if routes2[i]:
            return (SC.INPASS_ROUTES_LISTED if listed[i] else SC.INPASS_ROUTES), "routes"
        h = homo.get(i)
        if h and h["anchored"] and pinned[i] and nfiles[i] >= lmin:
            return (SC.INPASS_LADDER_LISTED if listed[i] else SC.INPASS_LADDER), "ladder"
        if pinned[i] and listed[i] and not lead_reflist[i] and (posfact_level[i] or not tof):
            return SC.INPASS_LISTED, "split pinned + listed"
        if pinned[i] and posfact_level[i]:
            return "4a", "split pinned + positive fact"
        return "4b", ("split pinned, no positive fact" if pinned[i] else "split open")

    def one_pass(excl_s, homo):
        lv = [""] * n
        why = [""] * n
        lefts = [None] * n
        for i in range(n):
            left = [c for c in left_of.get(i, []) if c["name"] not in excl_s.get(i, {})]
            lefts[i] = left
            lv[i], why[i] = inpass_level(i, left, homo)
            if ceiling_only[i] and lv[i] not in ("reagent", "5b", "5a"):
                # the ceiling -- its step-1/2 facts stand, the level reads 5a
                lv[i], why[i] = "5a", (FLUORINE_CEILING_WHY if fluorine_ceiling[i] else
                                       TOF_EXTRAPOLATED_WHY if tof_ceiling[i] else
                                       TOF_SILICON_WHY if si_ceiling[i] else
                                       TOF_OFFWIN_WHY if offwin_ceiling[i] else LOWCONF_CEILING_WHY)
        return lv, why, lefts

    excl_s, homo = {}, {}
    lv, why, lefts = one_pass(excl_s, homo)
    it = 0
    for it in range(1, MAX_PASSES + 1):
        anchor = np.array([l_ in SC.INPASS_ROUTE_ANCHORS and w == "routes" for l_, w in zip(lv, why)])
        D["_lv"] = lv
        homo = RT.homologue_facts(D, member, anchor, tol_ppm=S.tol_ppm, units=RT.LADDER_UNITS)
        left_nonrej = {i: v for i, v in left_of.items() if member[i]}
        new_excl = RT.series_exclusions(D, left_nonrej, homo, member_ions)
        lv2, why2, lefts2 = one_pass(new_excl, homo)
        conv = (new_excl == excl_s) and (lv2 == lv)
        excl_s, lv, why, lefts = new_excl, lv2, why2, lefts2
        if conv:
            break
    from peaky.assignment.levels import clusterpartner as CPT
    # the urea-cluster partner rule (level option cluster_partner; levels.clusterpartner) is an OVERLAY on the
    # converged pass: nothing above read a settled split (no anchor, series exclusion, partner token or vote), so no
    # other row changes. A candidate settles only where its open split is the row's only hold in the pass; its
    # split is then pinned, its own facts re-read (the settling pair's route fact counts once: kept as a tag), and
    # its in-pass why, where it read 'split open', reads the pinned split (never an anchor token)
    for i in range(n):
        alt = sp[i].pop("settle", None)
        if alt is None:
            continue
        gi = sp[i]["gi"]
        hold = CPT.hold_of(lv[i], why[i])
        if hold:
            gi["cluster_partner"] = CPT.held_text(hold, gi["cluster_partner_desc"])
            continue
        sp[i] = alt
        pinned[i], label_pin[i] = True, bool(alt["label_pin"])
        if route_info[i].get("cross_refused"):      # the pass read this split open: its words stay, dated
            route_info[i]["cross_refused"] += CPT.CROSS_REFUSED_NOTE
        if route_fact[i]:
            route_fact[i], route_uncounted[i] = CPT.pair_route_fact(route_fact[i], keys[i][1])
            if route_uncounted[i]:
                alt["gi"]["cluster_partner"] += CPT.ROUTE_NOT_COUNTED_NOTE
        batch_c13[i] = bool(c13b[i]) and not ion_only[i] and "C" in elements[i] and "C" not in matched_els[i]
        posfact[i] = bool(label_pin[i]) or bool(matched_els[i] & elements[i]) or bool(route_fact[i]) \
            or bool(cross_fact[i]) or bool(batch_c13[i])
        # the level option label_alone_4b on the settled row, read as above (one level definition per run)
        label_alone[i] = label_alone_on and bool(label_pin[i]) and not (
            bool(own_o[i]) or bool(route_fact[i]) or bool(cross_fact[i]) or bool(batch_c13[i]) or bool(rel_i[i]))
        posfact_level[i] = bool(posfact[i]) and not bool(label_alone[i])
        if why[i] == "split open":
            lv[i], why[i] = (("4a" if posfact_level[i] else "4b"), OPENED_WHY) if opened[i] else \
                (("4a", "split pinned + positive fact") if posfact_level[i] else ("4b", "split pinned, no positive fact"))
    return dict(level=lv, why=why, lefts=lefts, excl_s=excl_s, homo=homo, routes2=routes2, route_info=route_info,
                hc0_excl=hc0_excl,
                sp=sp, pinned=pinned, posfact=posfact, posfact_level=posfact_level, label_alone=label_alone,
                label_alone_o=np.array([bool(label_alone[i]) and "O" in (matched_els[i] & elements[i]) for i in range(n)],
                                       dtype=bool),
                label_alone_on=label_alone_on, listed=listed, hits=hits, reag=reag, rej=rej,
                lead_reflist=lead_reflist, lowconf_only=lowconf_only, fluorine_ceiling=fluorine_ceiling,
                tof_ceiling=tof_ceiling, si_ceiling=si_ceiling, offwin_ceiling=offwin_ceiling, tof=tof,
                route_fact=route_fact, route_uncounted=route_uncounted, cross_fact=cross_fact,
                batch_c13=batch_c13, batch_c13_text=c13b, batch_c13_range=c13r,
                o11_note=o11_note, why_codes=codes,
                iterations=it, nfiles=nfiles, br_own=br_own, br_cross=br_cross)


def inpass_texts(S: Prepared, res: dict) -> list[dict]:
    """Per pair: the ion text, the internal pass's blocked text (5a / 5b), its
    tags (O>=11, series exclusion, 5a's suspect match / tie, an open 4b's
    'list favours X') and its competitor list after series exclusion."""
    P = S.P
    # D4: the competitors only the shadow space proposes (a family without real evidence, a cross-family mixture)
    unc_of = defaultdict(list)
    if S.comps is not None and len(S.comps):
        for r in S.comps[S.comps["status"].astype(str) == UNCOUNTED].itertuples(index=False):
            unc_of[(str(r.neutral_formula), str(r.adduct))].append(str(r.competitor))
    out = []
    for i, r in enumerate(P.itertuples(index=False)):
        L = res["level"][i]
        why = res["why"][i]
        nn, aa = str(r.neutral_formula), str(r.adduct)
        left = res["lefts"][i] or []
        unc = unc_of.get((nn, aa), [])
        nser = len(res["excl_s"].get(i, {}))
        n_iso = int(pd.to_numeric(r.n_excl_iso, errors="coerce") or 0)
        ncomp = int(pd.to_numeric(r.n_competitors, errors="coerce") or 0)
        if _b(r.no_comp_info):
            ion_txt = "untestable (no ion composition / outside the enumerable space)"
        elif ncomp == 0:
            ion_txt = "unique in the calibrated window"
        else:
            parts = [f"{ncomp} competitor(s)"]
            if n_iso:
                parts.append(f"isotopes exclude {n_iso}")
            if nser:
                parts.append(f"series excludes {nser}")
            hx = (res.get("hc0_excl") or {}).get(i)
            if hx:
                parts.append(f"HC0 set ({hx['set']}, route {hx['route']}) excludes {hx['n']}")
            parts.append(f"{len(left)} left" if left else "none left")
            ion_txt = "; ".join(parts)
        if unc and not _b(r.no_comp_info):
            ion_txt += f"; {len(unc)} not counted ({UNCOUNTED_TEXT})"
        lines = c13_open_lines(r.committed_matched_lines, getattr(r, "committed_c13_c_resolved", ""))
        if lines:
            ion_txt += f"; own lines in band: {lines}"
        if _b(r.committed_contradicted):
            ion_txt += " [committed contradicted]"
        pinned = res["sp"][i]["pinned"]
        plaus = res["sp"][i]["plaus"]
        pre, post = [], []          # the internal pass's tags before / after the (moved) lead tag
        if L == "5a":
            cands = [dict(neutral=nn, name=f"{nn} {aa}")] + [c for c in left if c.get("neutral")]
            on = [(c, S.lists.hits(c["neutral"])) for c in cands]
            on = [(c, hh) for c, hh in on if hh]
            if len(on) == 1:
                pre.append(f"suspect match: {on[0][0]['name']} [{'; '.join(x['id'] for x in on[0][1])}]")
            if _b(r.tied):
                post.append("tie")
        if res["o11_note"][i]:
            post.append(res["o11_note"][i])
        if nser:
            post.append(f"series exclusion x{nser}")
        # 'list favours X' reads the INTERNAL level (an open in-pass 4b), as built
        if L == "4b" and not pinned and not _b(r.ion_only_reading):
            onl = {d["neutral"] for d in plaus if S.lists.hits(d["neutral"])}
            if len(onl) == 1:
                post.append(f"list favours {next(iter(onl))}")
        if L == "reagent":
            blk = "reagent ion / reagent cluster (not levelled)"
        elif L == "5b":
            blk = why.replace("rejected: ", "refuted: ") if why.startswith("rejected") else \
                "nothing could be enumerated or tested"
        elif L == "5a":
            blk = ("competitors left: " + "; ".join(c["name"] for c in left[:6])
                   + (f" (+{len(left) - 6} more)" if len(left) > 6 else "")) if left else why
        else:
            blk = ""
        comp_txt = "; ".join(c["name"] for c in left)
        if unc:
            comp_txt += (" || " if comp_txt else "") + f"not counted ({UNCOUNTED_TEXT}): " + "; ".join(unc)
        out.append(dict(ion_txt=ion_txt, blocked=blk, tags_pre=pre, tags_post=post,
                        competitors_left=comp_txt, n_left=len(left), n_series_excl=nser,
                        competitors_scored="; ".join(scored_text(c) for c in left)))
    return out


# ---------------------------------------------------------------------------
# the scale's level
# ---------------------------------------------------------------------------
def relevel(S: Prepared, res: dict) -> list[str]:
    """2c / 3c / 4a / 4b / 4c from the facts; reagent, 5b and 5a pass through
    from the internal pass. The level gradient: the internal pass's 4b
    splits by the pinned split -- an ion-only reading or a split left open is
    4c (the ion formula only), a pinned split with no positive fact 4b (the
    neutral by exclusion)."""
    out = []
    for i in range(len(S.P)):
        L, why = res["level"][i], res["why"][i]
        if L in ("reagent", "5b", "5a"):
            out.append(L)
            continue
        if why == "ion formula only":
            out.append("4c")
            continue
        pin = bool(res["pinned"][i])
        if not pin:
            out.append("4c")
            continue
        # NH4 tracking is a tag only (a check against reference identifications): it is no fact here, and it pins no split
        # the level reads the facts the level option label_alone_4b leaves (the label alone is no 4a fact when on)
        fact = bool(res.get("posfact_level", res["posfact"])[i])
        if pin and fact and single_structure(S.P.at[i, "neutral_formula"]):   # 2c: on 4a, one structure
            out.append("2c")
            continue
        if pin and LS.citable_hits(res["hits"][i]) and not res["lead_reflist"][i] and fact:   # 3c on 4a, cited
            out.append("3c")
            continue
        if pin and fact:
            out.append("4a")
            continue
        out.append("4b")
    return out


def label_alone_pairs(S: Prepared, res: dict) -> set:
    """The (neutral, adduct) pairs whose only 4a fact is the 15N label under the level option label_alone_4b, at any
    level (an empty set when the option is off): levels.ms2 reads them so its precedence path does not count the
    label (a 5a's record keeps the label among its facts, as with the option off)."""
    if not res.get("label_alone_on"):
        return set()
    P = S.P
    return {(str(P.at[i, "neutral_formula"]), str(P.at[i, "adduct"])) for i in np.flatnonzero(res["label_alone"])}


# ---------------------------------------------------------------------------
# the level gradient's columns (`ion_only_why`, `fact_kind`)
# ---------------------------------------------------------------------------
def ion_only_kind(adduct, ion_only_reading) -> str:
    """Why an ion-only reading reads the ion only (a scale.ION_ONLY_WHY kind): an acid-cluster channel, an ion-only
    channel ([M]-. ...), or else a row a record made (the third way a pair reads ion-only: levels.records)."""
    from peaky.assignment import evidence as EV
    a = str(adduct)
    if a in EV.ACID_CLUSTER_ADDUCTS:
        return SC.ION_ONLY_ACID_CLUSTER
    if a in EV.ION_ONLY_ADDUCTS or a in SP.ION_ONLY:
        return SC.ION_ONLY_CHANNEL
    return SC.ION_ONLY_RECORD if _b(ion_only_reading) else SC.ION_ONLY_CHANNEL


#: the detail `ion_only_why` gives each ion-only kind
ION_ONLY_DETAIL = {SC.ION_ONLY_ACID_CLUSTER: "the cluster of Y and the organonitrate Y + HNO3 are the same ion",
                   SC.ION_ONLY_CHANNEL: "the channel reads the ion only; the neutral and the process stay open",
                   SC.ION_ONLY_RECORD: "a record is no measurement of its own ion"}


def ion_only_why(level, *, ion_only: bool, adduct, ion_only_reading, split_how) -> str:
    """The `ion_only_why` cell of a row at `level`: '' off 4c; on 4c the ion-only kind (`ion_only_kind`) or the split
    left open, with its detail."""
    if level != "4c":
        return ""
    if ion_only:
        k = ion_only_kind(adduct, ion_only_reading)
        return SC.ion_only_why_text(k, f"{adduct}: {ION_ONLY_DETAIL[k]}")
    return SC.ion_only_why_text(SC.ION_ONLY_SPLIT_OPEN, _txt(split_how))


#: the positive-fact texts (`records`' `positive_fact`; levels.ms2 adds the release) -> (4a rung kind, fact kind)
_PF_FACT = (("15N label", "15N label", "15N label"), ("two routes co-vary", "route fact", "route"),
            ("same neutral through the other reagent", "same-air fact", "same-air"),
            ("MS2 ", "MS2 reagent release", "MS2 release"))
_OWN_LINE_HEAD = "own in-band isotope line"
_OWN_LINE_ELS = re.compile(r"\(([A-Z][a-z]?(?:,[A-Z][a-z]?)*) of the neutral\)$")


def c13_open_lines(matched_lines, c13_c_resolved) -> str:
    """The matched-line labels ('|'-joined) as the positive fact writes them: the '13C' label reads scale.FACT_C13_OPEN
    where the M10 13C reading does not resolve the carbon count (``c13_c_resolved`` False: its carbon range,
    isoseries.c13_c_range, is more than {nC})."""
    lines = _txt(matched_lines)
    if c13_c_resolved is False or _txt(c13_c_resolved).lower() == "false":
        lines = "|".join(SC.FACT_C13_OPEN if x == "13C" else x for x in lines.split("|"))
    return lines


def c13_c_resolved_cell(positive_fact, m10_c, c13_c_resolved, batch_text) -> object:
    """The `c13_c_resolved` cell (kept for compatibility; derived from `c13_c_range`): True / False where the positive
    fact holds a 13C fact that reads a carbon range (the M10 line test's, ``m10_c`` = C among the matched elements, or
    rule C's batch fact) -- is that range exactly {nC}? -- '' where it holds none (or only the per-file 13C gate's,
    which reads no range)."""
    if not _txt(positive_fact):
        return ""
    v = _txt(c13_c_resolved).lower()
    if m10_c and v in ("true", "false"):
        return v == "true"
    if batch_text:
        return not (_txt(batch_text).startswith(SC.FACT_C13_OPEN) or _txt(batch_text).startswith(SC.FACT_C13_OPEN_OLD))
    return ""


def fact_kinds(positive_fact, rung_kinds=None) -> set:
    """The fact kinds (scale.FACT_KINDS) of a `positive_fact` text: an own line gives one kind per element of the
    neutral (scale.FACT_LINE_OF_ELEMENT), each other fact its own. ``rung_kinds`` (the 4a rung's kinds, as
    `rung_facts` names them) keeps only the facts that lifted the rung; None keeps every fact. A segment's family
    prefix ('ion: ' / 'split: ', `with_family`) is read past; the 13C label of scale 0.9.1 reads as FACT_C13_OPEN."""
    out = set()
    for seg in _txt(positive_fact).split("; "):
        seg = SC.strip_family(seg)
        if seg.startswith(_OWN_LINE_HEAD):
            if rung_kinds is not None and "own isotope line" not in rung_kinds:
                continue
            m = _OWN_LINE_ELS.search(seg)
            for el in (m.group(1).split(",") if m else ()):
                k = SC.FACT_LINE_OF_ELEMENT.get(el, SC.FACT_OTHER_LINE)
                out.add(SC.FACT_C13_OPEN if (k == "13C" and (SC.FACT_C13_OPEN in seg or SC.FACT_C13_OPEN_OLD in seg))
                        else k)
            continue
        for head, rung, kind in _PF_FACT:
            if seg.startswith(head) and (rung_kinds is None or rung in rung_kinds):
                out.add(kind)
    return out


FACT_LEVELS = ("4a", "3c", "2c", "3b")


def fact_kind_cell(level, positive_fact, rung_kinds) -> str:
    """The `fact_kind` cell: the kinds of the facts behind a 4a / 3c / 2c / 3b row (its 4a rung's), each family before
    its kinds (scale.fact_kind_text), '' below 4a."""
    if level not in FACT_LEVELS:
        return ""
    return SC.fact_kind_text(fact_kinds(positive_fact, rung_kinds))


def fact_family_cell(level, positive_fact, rung_kinds) -> str:
    """The `fact_family` cell: the families of the facts behind a 4a / 3c / 2c / 3b row ('ion', 'split', 'ion|split';
    scale.fact_family_text), '' below 4a."""
    if level not in FACT_LEVELS:
        return ""
    return SC.fact_family_text(fact_kinds(positive_fact, rung_kinds))


def with_family(family, text) -> str:
    """A positive-fact text with its family before each '; '-joined segment ('split: 15N label'); '' stays ''."""
    t = _txt(text)
    return "; ".join(f"{family}: {SC.strip_family(x)}" for x in t.split("; ") if x.strip()) if t else ""


def c13_c_range_cell(positive_fact, m10_c, m10_range, batch_text, batch_range) -> str:
    """The `c13_c_range` cell: the carbon range the 13C fact's reading admits ('11-16'; isoseries.c13_c_range for the
    M10 line test, source.batch_c13_range for rule C), where the positive fact holds such a fact; '' where it holds
    none, or only the per-file 13C gate's (which reads no range)."""
    if not _txt(positive_fact):
        return ""
    if m10_c and _txt(m10_range):
        return _txt(m10_range)
    if batch_text:
        return _txt(batch_range)
    return ""


# One fact lifts one rung only. The rungs above the ion are 4a (a positive fact:
# its kinds below), 3c (a citable list naming the neutral) and 2c (the formula's structure, by enumeration); each rung
# names the fact that lifted it in `rung_facts`, and no kind of fact may serve two rungs (`used_once`). The ion's own
# step (competitors excluded by mass, isotope lines or a series) is no rung of this rule.
# MS2 (levels.ms2): the MS2 reagent release is a 4a fact (it pins the split, as the 15N label does); an MS2 neutral
# loss above its own mass decoys is the 3b fact -- never a 4a fact.
MS2_RELEASE_KIND = "MS2 reagent release"
MS2_LOSS_KIND = "MS2 neutral loss"
RUNG_4A_KINDS = ("15N label", "own isotope line", "route fact", "same-air fact", MS2_RELEASE_KIND)
#: since scale 0.13.0: 3c = one compound for the formula in the name universe, named by a lifting source,
#: on a pinned split (4b or 4a; levels.naming). "citable list" is the pre-universe rung kind, read on older ledgers.
RUNG_3C_KIND = "single named compound"
RUNG_3C_LEGACY_KIND = "citable list"
RUNG_KINDS = {"4a": frozenset(RUNG_4A_KINDS), "3c": frozenset({RUNG_3C_KIND, RUNG_3C_LEGACY_KIND}),
              "2c": frozenset({"enumeration"}), "3b": frozenset({MS2_LOSS_KIND})}
#: the rung chains each level may carry: 3c on 4a or alone (on 4b); 2c and 3b build on 4a
CHAINS = {"4a": (("4a",),), "3c": (("4a", "3c"), ("3c",)), "2c": (("4a", "2c"),), "3b": (("4a", "3b"),)}


def used_once(rungs) -> bool:
    """[(rung, {fact kinds})]: True when no fact kind lifts two rungs and every kind belongs to its rung's set."""
    seen: set = set()
    for rung, kinds in rungs:
        kinds = set(kinds)
        if not kinds or not kinds <= RUNG_KINDS[rung] or kinds & seen:
            return False
        seen |= kinds
    return True


def chain_ok(level, rungs) -> bool:
    """used_once(rungs) and the rung names form one of CHAINS[level] (a 2c without its 4a rung, or a 3c with an
    empty rung, fails)."""
    if not used_once(rungs):
        return False
    return tuple(rg for rg, _k in rungs) in CHAINS.get(level, ())


def single_structure(neutral) -> bool:
    """Level 2c: does the neutral's formula permit a single structure (levels.structures, by enumeration)?"""
    return isinstance(neutral, str) and ST.single_structure(neutral)


# ---------------------------------------------------------------------------
# the record
# ---------------------------------------------------------------------------
# the scale's v1 route aliases (tag texts): Y = X - L explains both route ions
ROUTE_ALIAS_TAG = {"negative": [("formate", {"C": 1, "H": 2, "O": 2}, "deprotonation")],
                   "positive": [("NH4+", {"N": 1, "H": 3}, "protonation")]}
LEAD_TAG = "a tentative lead: not answered by an own isotope line"
LEVEL_TEXT = SC.LEVEL_TEXT   # the scale's opening text per emitted code
MODE_FLAG_ALL = (" [FLAG: every named entry's source mode contradicts this run (MODE CONTRADICTS); flag only, "
                 "not a block]")


#: the record's columns after (neutral_formula, adduct), in order: the scale's columns but `claim`, then the step
#: facts (`iterations` last); a source with no pair levels to an empty frame with them (source.empty_levels)
RECORD_COLUMNS = ("evidence_level", "evidence", "would_lift", "competitors_left", "tags", "context", "context_source",
                  *SC.REASON_COLUMNS, *SC.GRADIENT_COLUMNS, "c13_c_range", "c13_c_resolved", "tag_kinds", "split_pinned", "split_how", "positive_fact",
                  "named_list",
                  "named_citation", "formula_structures", "rung_facts", "named_mode_flag",
                  "window_only", "window_isobar", "chloride_open", "nh4_gate", "nh4_admissible", "nh4_inadmissible",
                  "nh4_gate_detail", "side_aliases", "route_alias", "anchor_kind", "anchor_why", "n_left_inpass",
                  "n_series_excl", "competitors_scored", "ch2_series", "inpass_level", "inpass_why", "iterations")


def records(S: Prepared, res: dict, texts: list[dict], lv: list[str]) -> pd.DataFrame:
    """The per-pair record: the scale's columns + the step facts."""
    P = S.P
    n = len(P)
    pol = S.pol
    gate = S.gate
    keys = list(zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)))
    no_info = P["no_comp_info"].map(_b).to_numpy()
    nonrej = [not res["rej"][i] and not no_info[i] and not res["reag"][i] for i in range(n)]
    committed_nonrej = {keys[i][0] for i in range(n) if nonrej[i]}
    br_own_txt = RT.br_text((res.get("br_own") or {}).get("all"), "base rate of 'seen in both channels'") \
        or "base rate n/a"
    br_cross_txt = RT.br_text((res.get("br_cross") or {}).get("all"), "base rate of 'other-source partner'") \
        or "base rate n/a"
    cols = defaultdict(list)
    for i, (nn, aa) in enumerate(keys):
        L = lv[i]
        if L not in SC.LEVELS and L not in SC.BUCKETS:
            # the forced order: no code the readers do not know is ever written -- and
            # no grade 3a for now (scale.OFF_CODES)
            raise AssertionError(f"level {L!r} of {nn} {aa} is no emitted code of the scale (scale.LEVELS)")
        r = P.iloc[i]
        t = texts[i]
        ion_only_i = _b(r["ion_only_reading"]) or res["why"][i] == "ion formula only"
        if L == "4c" and not ion_only_i and bool(res["sp"][i]["pinned"]):
            raise AssertionError(f"{nn} {aa} at 4c: a pinned split that is no ion-only reading is 4b or above")
        ri = res["route_info"][i] or {}
        s = res["sp"][i]
        pinned = bool(s["pinned"])
        split_how = s["how"]
        gi = s["gi"]
        tags, tagk = [], []
        # --- routes ---
        own_ok, alias_txt = [], []
        for (A, B) in ri.get("own", []):
            al = ""
            for aname, Lf, base in ROUTE_ALIAS_TAG.get(pol, []):
                if base not in (A, B):
                    continue
                Y = RT.fsub(RT.fcounts(nn), Lf)
                if not Y:
                    continue
                okY, _w = SP.space_of(S.ctx, nn).plausible_neutral(Y)
                yf = C.format_formula(Y)
                if not (okY and yf in committed_nonrej):
                    continue
                if aname == "formate":
                    al = f"formate alias {yf} (X - CH2O2) would explain both route ions (side channel locked: not applied)"
                    tagk.append("route alias locked")
                elif gate is not None:
                    g = gate(yf)
                    if g["kept"]:
                        al = f"NH4+ alias {yf} (X - NH3) explains both route ions (amine gate keeps its NH4 reading: {g['how']})"
                    else:
                        al = f"NH4+ alias {yf} (X - NH3) not kept by the amine gate ({g['how']})"
                break
            rr = ri.get("r", {}).get((A, B))
            rtxt = f"{rr[2]} co-files; r {rr[0]:.2f}/{rr[1]}" if rr and np.isfinite(rr[0]) else \
                (f"{rr[2]} co-files; r n/a" if rr else "")
            vetoed = al.startswith("NH4+ alias") and "explains both" in al
            if al:
                alias_txt.append(al)
            if vetoed:
                tags.append(f"two routes alias-vetoed: {RT.route_label(A, B)} ({rtxt}); {al}")
                tagk.append("routes alias-vetoed")
            else:
                own_ok.append((A, B))
                tags.append(f"two routes: {RT.route_label(A, B)} ({rtxt}){' [' + al + ']' if al else ''} -- tag; "
                            f"{br_own_txt}")
        if own_ok:
            tagk.append("routes")
        # --- other-source partner ---
        own_cls = RT.route_class(aa)
        if ri.get("cross"):
            for cl, src in ri["cross"]:
                tags.append(f"other-source partner: {RT.route_label(own_cls or '?', cl, ' (other source)')}"
                            + (f" [{src}]" if src else "") + f" -- tag; {br_cross_txt}")
            tagk.append("other source")
        if ri.get("cross_refused"):
            tags.append(ri["cross_refused"])
            tagk.append("other source refused (split open)")
        # --- ladder ---
        h = res["homo"].get(i)
        is_ladder = False
        if h:
            anc = [x for x in h["anchors"] if x["ok"]]
            lad = (f"{h['unit']} chain {len(h['chain'])}, {len(anc)} route-tagged anchor(s)" +
                   (": " + ", ".join(f"{x['n']} {RT.kfmt(x['k'], h['unit'])}"
                                     for x in sorted(anc, key=lambda x: x["k"])[:5]) if anc else ""))
            is_ladder = bool(h["anchored"] and pinned and res["nfiles"][i] >= RT.LADDER_MIN_FILES)
            if is_ladder:
                tags.append(f"ladder: {lad} -- tag (anchors are route tags at the chance rate)")
                tagk.append("ladder")
            else:
                tags.append(f"chain: {lad} ({'not anchored' if not h['anchored'] else 'split open' if not pinned else 'seen in < 2 files'})")
        # the pair's CH2 chain whichever unit is best (the tag above names the best unit only): a fact written on every
        # row whatever the options and the names in force, so every naming step (here, a later re-name, MS2) decides
        # the CH2 series hold from the record itself (naming.series_held)
        cols["ch2_series"].append(RT.ch2_series_text(h, is_ladder))
        # --- lists ---
        hits = res["hits"][i]
        named = LS.named_hits(hits)
        cited = LS.citable_hits(hits)
        uncited = LS.uncited_hits(hits)
        mflags = [S.lists.mode_flag(hh, nn, pol, aa) for hh in named]
        named_txt = [f"{hh['id']} = {hh['name']}" + (f" [{mfl}]" if mfl else "") for hh, mfl in zip(named, mflags)]
        # the level text needs EVERY named entry flagged, the tag ANY (as built; see BACKLOG)
        mode_block = L == "3c" and bool(named) and all("MODE CONTRADICTS" in x for x in mflags)
        # size-aware naming (schema-v2 snapshots only): how many formula neighbours of
        # the neutral the naming list also holds -- a tag, no level effect
        for hh in named:
            sp = S.lists.specificity(hh, nn)
            if sp is not None:
                tags.append(f"list specificity: {hh['id']} names {sp['n']} formula neighbour(s) of the neutral "
                            f"(+-CH2 / +-H2 / +-O" + (": " + ", ".join(sp["neighbours"]) if sp["neighbours"] else "")
                            + f") among its {sp['n_listed']} formulas -- tag")
                tagk.append("list specificity")
        cls = [hh for hh in hits if not hh["named"]]
        if cls:
            ctx_txt = []
            for hh in cls:
                mfl = S.lists.mode_flag(hh, nn, pol, aa)
                ctx_txt.append(f"{hh['id']}" + (f" [{mfl}]" if mfl else ""))
            tags.append("class list: " + "; ".join(ctx_txt) + " -- tag (formula-only / class entry)")
            tagk.append("class list")
        if uncited:
            tags.append(UNCITED_TAG + "; ".join(f"{hh['id']} = {hh['name']}" for hh in uncited))
            tagk.append(UNCITED_KIND)
        pending = LS.pending_hits(hits)
        if pending and len(pending) == len(cited):
            # every name that could certify the neutral is a registry entry whose citation is pending
            tags.append(PENDING_TAG + "; ".join(f"{hh['id']} = {hh['name']}" for hh in pending))
            tagk.append(PENDING_KIND)
        if cited and L not in ("3c", "2c") and res["lead_reflist"][i]:
            # the list-rescue withholding: the list that rescued the reading (lead_by reflist_dim) cannot also certify it -- this tag text only
            # with a cited hit, on any row below 3c (split open or 5a / 5b too); the kind goes on every lead_reflist
            # row below 3c, cited or not (below), so no later step (levels.ms2, a re-name) lifts it to 3c
            tags.append("3c withheld: the named entry is on the list that rescued this reading (lead: "
                        f"{LEAD_RESCUE_SETTER}); the pair takes the level its other facts give: "
                        + "; ".join(named_txt))
            tagk.append(WITHHELD_KIND)
        elif cited and L not in ("3c", "2c"):
            if pinned and L == "4b" and not _b(r["ion_only_reading"]) and res["why"][i] != "ion formula only":
                tags.append(NAMED_NO_FACT_TAG + "; ".join(named_txt))      # a listed candidate, stated
                tagk.append(NAMED_NO_FACT_KIND)
            else:
                tags.append("named list (not used: " + ("split open" if not pinned else "ion not established") + "): "
                            + "; ".join(named_txt))
            tagk.append("named list, not 3c")
        if L not in ("3c", "2c") and res["lead_reflist"][i]:
            # the list-rescue withholding: the kind on every lead_reflist row below 3c, whatever the hits (an uncited list, or a lifted
            # lead with no 'lead:' tag), so levels.ms2 and a re-name read the withholding the tags may not show
            tagk.append(WITHHELD_KIND)
        if L == "3c" and any("MODE CONTRADICTS" in x for x in mflags):
            tagk.append("3c name: mode contradicts")
            tags.append("FLAG, named entry's source mode contradicts this run: " + "; ".join(
                f"{hh['name']} ({x})" for hh, x in zip(named, mflags) if "MODE CONTRADICTS" in x)
                + " -- flag only, does not block 3c")
        # --- split ---
        if "side channels locked" in split_how:
            tagk.append("side channels locked (split)")
            tags.append("side channels locked")
        if gi.get("xside_open"):
            tagk.append("chloride would open the split (locked)")
        if gi.get("isobar"):
            tagk.append("X+reagent isobar admitted over the window")
            tags.append(f"X+reagent isobar admitted over the context window ({gi['isobar']}) -- the context window "
                        "does not exclude the X+reagent isobar")
        adm_other = [(Y, ga) for Y, ga in gi.get("adm", []) if ga["present"] and not ga["own_name"]]
        if adm_other:
            tagk.append("NH4 reading admissible via Y's ion under another reading")
            tags.append(adm_other_tag(adm_other, getattr(S.gate, "word", SPL.PARENT_WORD_DEFAULT)))
        if gi.get("inadm"):
            tagk.append("NH4 reading inadmissible")
            tags.append("NH4 reading inadmissible (NH4 admissibility rule): "
                        + "; ".join(f"{Y} [M+NH4]+ -- {w}" for Y, w, _g in gi["inadm"]))
        if gi.get("window") and pinned:
            tagk.append("pinned only by the context window")
            tags.append(f"pinned only by the context window ({gi['window']}) -- a window lifted would open the split")
        k = gi.get("kind", "")
        if k == "amine default":
            tagk.append("amine default")
            tags.append("amine default (NH4 reading unconfirmed)")
        elif k.startswith("NH4 kept"):
            tagk.append("NH4 reading kept by the gate")
            tags.append("NH4 reading kept by the amine gate")
        if k in ("NH4 dropped", "NH4 kept+dropped"):
            tagk.append("NH4 reading dropped by the gate")
        if gi.get("track"):
            # a TAG only (a check against reference identifications): no fact, no pin -- the split stays open (4c)
            tagk.append("NH4 adduct tracks its parent")
        # --- the internal pass's tags; the tentative lead on every level ---
        tags += t["tags_pre"]
        if res["lowconf_only"][i] and L == "5a":
            # C47: lowconf alone -- the ceiling, printed whether or not it bit
            tags.append("engine confidence Low/Suspect in every file: 5a ceiling (not established, not refuted)")
            tagk.append("lowconf 5a ceiling")
        if res["fluorine_ceiling"][i] and L == "5a":
            tags.append("fluorine count unconfirmable: 5a ceiling (not established, not refuted)")
            tagk.append("fluorine 5a ceiling")
        if res.get("tof_ceiling", np.zeros(0, bool))[i:i + 1].any() and L == "5a":
            tags.append("m/z on an untrusted self-calibrated stretch of the TOF axis: 5a ceiling (not established, "
                        "not refuted)")
            tagk.append("TOF extrapolated 5a ceiling")
        if res.get("si_ceiling", np.zeros(0, bool))[i:i + 1].any() and L == "5a":
            tags.append("silicon unconfirmable on a TOF (no siloxane chain): 5a ceiling (not established, not refuted)")
            tagk.append("TOF silicon 5a ceiling")
        if res.get("offwin_ceiling", np.zeros(0, bool))[i:i + 1].any() and L == "5a":
            tags.append("committed reading outside its calibrated window (TOF): 5a ceiling (not established, not refuted)")
            tagk.append("TOF off-window 5a ceiling")
        if _b(r["lead_fact"]):
            lb = S.lead_by.get((nn, aa), "")
            tags.append(f"lead: {lb} ({LEAD_TAG})" if lb else f"lead ({LEAD_TAG})")
        tags += t["tags_post"]
        ru = (res.get("route_uncounted") or [""] * n)[i]
        if ru:
            # a settled split's own pair correlation: kept as a tag, never counted as the row's positive fact
            from peaky.assignment.levels import clusterpartner as CPT
            tags.append(CPT.ROUTE_NOT_COUNTED + ru)
            tagk.append(CPT.ROUTE_NOT_COUNTED_KIND)
        # --- positive fact ---
        pf = []
        ION, SPLIT = SC.FAMILY_ION, SC.FAMILY_SPLIT
        # level option label_alone_4b: a reading the label alone would lift reads 4b -- the label pins the split (the
        # split text says so), it is no positive fact; the record says why (evidence, tag)
        lab_alone = bool(res.get("label_alone_on")) and bool(res["label_alone"][i]) and L == "4b"
        if s["label_pin"] and not lab_alone:
            pf.append(with_family(SPLIT, "15N label"))
        lab_o = lab_alone and bool(res.get("label_alone_o", np.zeros(n, bool))[i])
        if lab_alone:
            tags.append(LABEL_ALONE_TAG)
            tagk.append(LABEL_ALONE_KIND)
        if lab_o:
            tags.append(LABEL_ALONE_O_TAG)
            tagk.append(LABEL_ALONE_O_KIND)
        c13res = r.get("committed_c13_c_resolved", "")
        lines = c13_open_lines(r["committed_matched_lines"], c13res)
        els = {x for x in _txt(r["committed_matched"]).split(",") if x} & set((RT.fcounts(nn) or {}).keys())
        if lab_alone:
            # its only own lines are O lines the labelled reagent brings: no fact (the evidence names them)
            els = set()
        if els:
            pf.append(with_family(ION, f"own in-band isotope line(s) {lines} ({','.join(sorted(els))} of the neutral)"))
        c13b_on = bool((res.get("batch_c13") if res.get("batch_c13") is not None else np.zeros(n, bool))[i])
        if c13b_on and L in ("4a", "3c", "2c"):
            # the level gradient step 2a: rule C's batch 13C reading, an own 13C line -- written only where it is a
            # fact of the 4a rung (on a 5a ceiling row it decides nothing: the reading stays in batch_c13_fact)
            pf.append(with_family(ION, f"own in-band isotope line {res['batch_c13_text'][i]} (C of the neutral)"))
        rf = (res.get("route_fact") or [""] * len(P))[i]
        if rf:
            pf.append(with_family(SPLIT, rf))
        xf = (res.get("cross_fact") or [""] * len(P))[i]
        if xf:
            pf.append(with_family(SPLIT, xf))
        pf_txt = "; ".join(pf)
        # --- one fact, one rung: the rungs and the fact that lifted each ---
        rungs = []
        k4 = set()
        if L in ("4a", "3c", "2c"):
            k4 = {kk for kk, on in (("15N label", s["label_pin"]), ("own isotope line", bool(els) or c13b_on),
                                    ("route fact", bool(rf)),
                                    ("same-air fact", bool(xf))) if on}
            rungs.append(("4a", k4))
        if L == "3c":
            rungs.append(("3c", {"citable list"}))
        if L == "2c":
            rungs.append(("2c", {"enumeration"}))
        if rungs and not used_once(rungs):
            raise AssertionError(f"{nn} {aa} at {L}: a fact lifts two rungs, or a rung has no fact ({rungs})")
        rung_txt = " | ".join(f"{rg}: " + ", ".join(sorted(kk)) for rg, kk in rungs)
        # --- context ---
        context = S.lists.context(hits)
        csrc = S.lists.context_source(hits)
        fam = fact_family_cell(L, pf_txt, k4)
        lvl_txt = SC.level_text(L, fam) + (MODE_FLAG_ALL if (L == "3c" and mode_block) else "")
        if L in ("5a", "5b", "reagent"):
            ev = f"{lvl_txt} · {res['why'][i]}" + (f" · ion: {t['ion_txt']}" if t["ion_txt"] else "") \
                + f" · split: {split_how}"
        else:
            # the not-counted text names the O line(s) only (a line of an element the neutral lacks is no such line)
            pf_cell = pf_txt or (LABEL_ALONE_FACT_O.format(lines=reagent_o_lines(lines) or lines) if lab_o
                                 else LABEL_ALONE_FACT if lab_alone else "none")
            ev = (f"{lvl_txt} · ion: {t['ion_txt']} · split: {'PINNED' if pinned else 'open'} -- {split_how}"
                  f" · positive fact: {pf_cell} · named list: {'; '.join(named_txt) if named_txt else 'none'}")
        ev += f" · context source: {csrc}"
        ev += " · tags: " + (" | ".join(tags) if tags else "none")
        # --- what would lift it ---
        if L == "reagent":
            blk = "reagent ion / reagent cluster (not levelled)"
        elif L in ("5b", "5a"):
            blk = t["blocked"]
        elif L == "4c":
            if ion_only_i:
                blk = "ion-only channel: the neutral and the process stay open"
            else:
                blk = "split not pinned: " + split_how
        elif L == "4b":
            blk = TOF_4A_LIFT if res.get("tof") else orbi_4a_lift(lab_alone, lab_o)
            if ru:            # a settled split's own pair correlation was not counted: it cannot lift the row
                from peaky.assignment.levels import clusterpartner as CPT
                blk += CPT.LIFT_PAIR_ROUTE_NOTE
            if cited:
                blk += "; " + LIFT_3C_NEEDS_FACT
            elif uncited:
                blk += "; " + LIFT_3C_CITABLE
            else:
                blk += "; 3c needs a named context-list entry"
        elif L == "4a":
            if cited and res["lead_reflist"][i]:
                blk = LIFT_3C_WITHHELD
            elif uncited and not cited:
                blk = LIFT_3C_CITABLE
            else:
                blk = "3c needs a NAMED context-list entry naming the neutral" + (
                    " (the class-list match is a tag only)" if cls else "")
        elif L == "2c":
            blk = SC.LIFT_LEVEL_1
        else:
            blk = "level 2 (MS2 / standards) is not automatic"
        if L in SC.FAMILY_LEVELS and fam == SC.FAMILY_ION:
            blk += "; " + LIFT_SPLIT_FACT          # an isotope-only rung: the split stands by exclusion (words only)
        cols["evidence_level"].append(L)
        # why a 4c reads the ion only; the kinds of the facts behind a rung at 4a or above
        cols["ion_only_why"].append(ion_only_why(L, ion_only=ion_only_i, adduct=aa,
                                                 ion_only_reading=r["ion_only_reading"], split_how=split_how))
        cols["fact_kind"].append(fact_kind_cell(L, pf_txt, k4))
        cols["fact_family"].append(fam)
        # the batch fact's verdict only where its text is in positive_fact (written on 4a / 3c / 2c rows only)
        b_txt = res["batch_c13_text"][i] if c13b_on and L in ("4a", "3c", "2c") else ""
        cols["c13_c_resolved"].append(c13_c_resolved_cell(pf_txt, "C" in els, c13res, b_txt))
        cols["c13_c_range"].append(c13_c_range_cell(pf_txt, "C" in els, r.get("committed_c13_c_range", ""), b_txt,
                                                    (res.get("batch_c13_range") or [""] * n)[i]))
        cols["evidence"].append(ev)
        cols["would_lift"].append(blk)
        cols["competitors_left"].append(t["competitors_left"])
        cols["tags"].append(" | ".join(tags))
        cols["context"].append(context)
        cols["context_source"].append(csrc)
        codes_i = (res.get("why_codes") or [{}] * n)[i]
        for c, v in reason_fields(codes_i, L).items():
            cols[c].append(v)
        if L == "5b":
            tagk += [CEILING_UNDER_5B + t for t, _n in (codes_i.get("ceilings") or [])]
        cols["tag_kinds"].append("|".join(sorted(set(tagk))))
        cols["split_pinned"].append(pinned)
        cols["split_how"].append(split_how)
        cols["positive_fact"].append(pf_txt)
        cols["named_list"].append("; ".join(named_txt))
        cols["rung_facts"].append(rung_txt)
        cols["formula_structures"].append(ST.structures_text(nn) if L in ("2c", "3c", "4a") else "")
        cols["named_citation"].append(" || ".join(f"{hh['id']}: {hh.get('citation', '')}" for hh in cited
                                                  if hh.get("citation")))
        cols["named_mode_flag"].append("; ".join(x for x in mflags if x))
        cols["window_only"].append(gi.get("window", "") if pinned else "")
        cols["window_isobar"].append(gi.get("isobar", ""))
        cols["chloride_open"].append(gi.get("xside_open", ""))
        cols["nh4_gate"].append(k)
        cols["nh4_admissible"].append("; ".join(f"{Y}: {ga['why']}" for Y, ga in gi.get("adm", [])))
        cols["nh4_inadmissible"].append("; ".join(f"{Y}: {w} (gate: {g['verdict']})" for Y, w, g in gi.get("inadm", [])))
        cols["nh4_gate_detail"].append("; ".join(f"{Y}: {g['verdict']} ({g['how']})" for Y, g in gi.get("nh4", [])))
        cols["side_aliases"].append(s["flags"])
        cols["route_alias"].append("; ".join(alias_txt))
        cols["anchor_kind"].append(RT.anchor_kind(res["level"][i], res["why"][i]))
        cols["anchor_why"].append(RT.anchor_why(res["level"][i], res["why"][i]))
        cols["n_left_inpass"].append(t["n_left"])
        cols["n_series_excl"].append(t["n_series_excl"])
        cols["competitors_scored"].append(t["competitors_scored"])
        # the raw in-pass tokens: in memory only (scale.INTERNAL_COLUMNS; partners_from reads them)
        cols["inpass_level"].append(res["level"][i])
        cols["inpass_why"].append(res["why"][i])
    extra = set(cols) - set(RECORD_COLUMNS)
    if extra:
        raise AssertionError(f"record columns missing from RECORD_COLUMNS: {sorted(extra)}")
    out = pd.DataFrame({c: cols[c] for c in RECORD_COLUMNS if c != "iterations"})
    out.insert(0, "adduct", [k[1] for k in keys])
    out.insert(0, "neutral_formula", [k[0] for k in keys])
    out["iterations"] = res["iterations"]
    from peaky.assignment.levels import clusterpartner as CPT
    if CPT.is_on(S):
        # the partner rule's record on every row it considers (empty elsewhere), after split_how; option off: no column
        out.insert(out.columns.get_loc("split_how") + 1, "cluster_partner",
                   [x["gi"].get("cluster_partner", "") for x in res["sp"]])
    # since scale 0.13.0: 3c by the name universe on every pinned row, and the universe columns on every
    # row (levels.naming); the pre-universe 3c above is re-decided there
    from peaky.assignment.levels import naming as NM
    out = NM.apply(out, universe_of_prepared(S), tof=bool(res.get("tof")), opts=getattr(S, "level_options", None),
                   withheld=res["lead_reflist"],
                   element_opened=[_element_opened(x["gi"].get("opened")) for x in res["sp"]])
    return out


def _element_opened(op) -> str:
    """element_opened: '<set> via <route>[/<reading>]' (levels.hc0 routes on), the set text under the /2 logic, ''
    on a row that did not open."""
    if op is None:
        return ""
    return getattr(op, "via_text", "") or op.set_text


def _hal_text(ih) -> str:
    return "".join(f"{el}{k}" for el, k in zip(("Br", "Cl"), ih) if k)


def hc0_step1_exclusions(S, left_of, sp, opened) -> dict:
    """Rule 2 (§7; level option hc0_step1, off by default): for each opened row whose Opened.ion_hal is non-empty,
    the competitors left in ``left_of`` whose ion (space.ion_counts_of) carries a (Br, Cl) other than ion_hal are
    removed from it (in place). A composition-less (isoline) competitor and a same-set one stay. Returns {row: {n,
    set, route, names}} for the rows that lost one; an unopened row is never touched."""
    if str((getattr(S, "level_options", None) or {}).get("hc0_step1", "off")).strip().lower() != "on":
        return {}
    out = {}
    for i in np.flatnonzero(opened):
        op = sp[i]["gi"].get("opened")
        ih = tuple(getattr(op, "ion_hal", ()) or ())
        comps = left_of.get(int(i)) if hasattr(left_of, "get") else None
        if not ih or not comps:
            continue
        keep, gone = [], []
        for c in comps:
            cc = SP.ion_counts_of(c["neutral"], c["adduct"], None) if c.get("neutral") else {}
            (keep if not cc or (cc.get("Br", 0), cc.get("Cl", 0)) == ih else gone).append(c)
        if gone:
            left_of[int(i)] = keep
            via = getattr(op, "via_text", "") or ""
            out[int(i)] = dict(n=len(gone), set=_hal_text(ih), names=[c["name"] for c in gone],
                               route=via.split(" via ", 1)[1] if " via " in via else "hc0-level/2 logic")
    return out


def universe_of_prepared(S):
    """The universe a Prepared is named with: its ``uv`` (set by source.prepared, or injected by a test), else the
    process's configured one (levels.universe.CONFIG) for its neutral formulas."""
    from peaky.assignment.levels import universe as UV
    uv = getattr(S, "uv", UV.UNSET)
    if uv is UV.UNSET:
        uv = S.uv = UV.configured(S.P["neutral_formula"].astype(str), roles=getattr(S, "roles", None))
    return uv
