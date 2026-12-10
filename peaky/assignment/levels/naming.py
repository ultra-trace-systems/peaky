"""3c by name, read off the name universe, after the decision (scale
0.13.0).

``apply(rec, uv, ...)`` runs on a levelled record frame (decide.records; levels.ms2 runs after it, and a row MS2 moves
takes naming's texts for its new level there): every pinned row at 4b, 4a or 3c is re-decided by one rule --

    3c  when the universe is evaluable for the neutral formula, holds exactly one compound for it and that compound
        has a showable name from a lifting source, and the list-rescue withholding does not hold it back (on a TOF, with
        ``tof_3c_base = 4a``, a positive fact is also needed);
    4a / 4b otherwise, by the row's positive fact.

2c and 3b, 5a / 5b / 4c / reagent / NA rows keep their level. A 3c without a positive fact sits on 4b
(``rung_base``), with the single rung ``3c: single named compound``. Every row gets the universe columns
(membership on every integrated list) whatever its level; a row whose level the rule leaves unchanged
(other than a 3c, whose rung and opening text are re-written) keeps every byte the decision wrote but for the texts
that explained the PRE-universe 3c: its would_lift's 3c segment ('3c needs a NAMED context-list entry ...', '3c
needs a positive fact (4a) beside the named entry ...') reads the rule's own, and the legacy 'listed candidate' /
'named list (not used ...)' tags go, from the tags column and from the tags the evidence quotes (a TOF row held by
tof_3c_base = 4a says so, once). On every row the rule decides alike; a 3c also drops an uncited name's '(a tag, not
3c)' tag (decide.UNCITED_TAG). A re-name replaces the texts an earlier naming wrote the same way: the rule's own 3c
segment, the universe tag and ' · universe: ' segment of a row it re-wrote, the TOF tag.

The step reads only record columns, so it also re-names a finished run's ``evidence_levels.csv`` without
re-running the decision (``relevel --names-only``).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from peaky.assignment.levels import clusterpartner as _CPT
from peaky.assignment.levels import hc0 as _HC0
from peaky.assignment.levels import scale as SC

__version__ = "1.0.17"  # 1.0.17: a recorded value in its row but not as options() writes it (recorded '1' or '0.90' for cluster_partner_min_r, 'ON' for a word option) is refused saying so: "recorded value '0.90' is not written as a run records it ('0.9')", not what the option takes; 1.0.16: a LEVEL_OPTION_VALUES row may be a range (OptionRange): cluster_partner_min_r (an ASCII number in (0, 1]) and cluster_partner_min_points (an integer from 3 to 1000000) are checked and recorded by the one table, every problem named at once with the others; 1.0.15: LEVEL_OPTIONS_DEFAULT += cluster_partner (off; levels.clusterpartner), cluster_partner_min_r, cluster_partner_min_points, cluster_partner_r (validated); 1.0.14: LEVEL_OPTIONS_DEFAULT += label_alone_4b (off; its row in LEVEL_OPTION_VALUES, read by label_alone_4b()); a label-alone row's would-lift offers no label (nor the O line the labelled reagent brings, where it was not counted); 1.0.13: LEVEL_OPTIONS_DEFAULT += br_own_line_open (on; bromine opens per row on its own merged 81Br / 37Cl lines, inside own_line_open); 1.0.12: ONE table of the values every level option takes (LEVEL_OPTION_VALUES): every value checked and recorded normalised, every problem named at once (option_problems); no retired option written into a record (cluster_split: RETIRED_OPTIONS now names why); 1.0.11: refuse_retired names the value the record keeps; 1.0.10: cluster_split retired (RETIRED_OPTIONS: no rule ever read it; the record keeps its fixed value "open", the CLI refuses it); 1.0.9: the CH2 series hold is decided at every naming step from the record column ch2_series (decide writes it on every row); 1.0.8: SERIES_HOLD_MIN_MEMBERS 3 -> 4 (a 3-member CH2 chain lifts to 3c again); 1.0.7: the CH2 chain beside a best CF2 unit is read too; 1.0.6: LEVEL_OPTIONS_DEFAULT += own_line_open (on; levels.split.own_line_open) and series_name_hold (on; a CH2 series member takes no name lift, SERIES_HOLD_*); 1.0.5: LEVEL_OPTIONS_DEFAULT += hc0_routes, hc0_vk, hc0_step1 (off) and hc0_rownull (a_class)
# 1.0.4: a withholding writes its tag kind, so a re-name or MS2 reads it
# 1.0.3: the evidence's quoted tags cleaned as the tags column; a 3c drops the uncited-name tag
# 1.0.2: a re-name replaces the rule's own texts (3c segment, universe tag + segment, TOF tag)
# 1.0.1: an unchanged row's pre-universe 3c would_lift / legacy tags read the rule's own

RUNG_3C_KIND = "single named compound"
RUNG_3C_LEGACY_KIND = "citable list"
TOF_3C_NEEDS_FACT_TAG = "3c on TOF needs a positive fact (tof_3c_base=4a)"
UNIVERSE_TAG_KIND = "universe name"
UNIVERSE_COLUMNS = ("universe_version", "universe_evaluable", "universe_n", "universe_lift", "rule_3c_why",
                    "universe_name", "universe_name_from", "universe_candidates", "universe_r2", "universe_lists",
                    "universe_coverage", "rung_base", "element_opened")
#: the HC0 level options (levels.hc0; their commit defaults): hc0_routes (the /3 routes SP2 / V4 / weak), hc0_vk (the VK
#: exemption in the opened space), hc0_step1 (step 1 reads the HC0 set on opened rows), hc0_rownull (the weak route's
#: reading: a_class | r_class | r_tw; its default is the consumer's constant). own_line_open: on a urea (uronium) or
#: EasyIC run, chlorine, which the context budgets at zero, opens for one row on the ion's own 37Cl line
#: (levels.split.own_line_open); it decides only rows the HC0 table refused as a whole, and row_open = off turns it off
#: too. series_name_hold: a CH2 series member gets no 3c from one named compound (SERIES_HOLD_*). br_own_line_open:
#: inside own_line_open and on the same runs, bromine opens per row on the ion's own merged 81Br / 37Cl lines
#: (contexts.LEVEL_OWN_LINE_FAMILIES); off = chlorine only. label_alone_4b: on, a pinned reading whose only 4a fact is
#: the 15N label (the ion carries the labelled reagent's ^N on the labelled channel) reads 4b -- the label still pins
#: the split, it is no positive fact; a reading with any other 4a fact is unchanged. off (the default) keeps the label
#: a 4a fact. cluster_partner (off): on the urea profile a urea cluster whose split is open only against its covalent
#: X+urea [M+H]+ reading is settled by its [M+H]+ partner (levels.clusterpartner); cluster_partner_min_r /
#: cluster_partner_min_points its correlation thresholds, cluster_partner_r which correlation it reads (cm, the
#: default: the common trend removed | raw)
LEVEL_OPTIONS_DEFAULT = {"tof_3c_base": "4a", "inpass_listed": "active", "row_open": "on", "hc0_g6": "require",
                         "rule": "universe", "hc0_routes": "off", "hc0_vk": "off",
                         "hc0_step1": "off", "hc0_rownull": _HC0.ROW_NULL_READING_DEFAULT, "own_line_open": "on",
                         "series_name_hold": "on", "br_own_line_open": "on", "label_alone_4b": "off",
                         "cluster_partner": "off", "cluster_partner_min_r": _CPT.DEFAULT_MIN_R,
                         "cluster_partner_min_points": _CPT.DEFAULT_MIN_POINTS, "cluster_partner_r": _CPT.DEFAULT_R}
#: every level option -> the values it takes (ONE table: the CLI, $PEAKY_LEVEL_OPTIONS, universe.configure, a relevel's
#: recorded options and override, and a settings file naming the options are all checked against it). A row is a
#: tuple of words, or an OptionRange (a range of numbers: cluster_partner_min_r, cluster_partner_min_points). A given
#: word is read with surrounding blanks dropped and in lower case, a number as its range writes it, and recorded so
#: (options()); a value outside its row is refused, naming the option, the value and what it takes. Every
#: LEVEL_OPTIONS_DEFAULT key has a row, and its default is one of the row's values as recorded
ON_OFF = ("on", "off")


class OptionRange:
    """A LEVEL_OPTION_VALUES row that takes a range, not a list of words: ``value(v)`` is ``v`` as it is recorded,
    or None when ``v`` is refused; ``takes`` names the range in a refusal ('it takes <takes>') and in the CLI help
    ('<option>=<<takes>>'). ``v in row`` is True for an accepted value."""
    __slots__ = ("takes", "value")

    def __init__(self, takes: str, value):
        self.takes, self.value = takes, value

    def __contains__(self, v) -> bool:
        return self.value(v) is not None

    def __repr__(self) -> str:
        return f"OptionRange({self.takes!r})"


LEVEL_OPTION_VALUES = {"tof_3c_base": ("4a", "4b"), "inpass_listed": ("active", "all"), "row_open": ON_OFF,
                       "hc0_g6": ("require", "ignore"), "rule": ("universe", "legacy"), "hc0_routes": ON_OFF,
                       "hc0_vk": ON_OFF, "hc0_step1": ON_OFF, "hc0_rownull": tuple(_HC0.ROW_NULL_READINGS),
                       "own_line_open": ON_OFF, "series_name_hold": ON_OFF, "br_own_line_open": ON_OFF,
                       "label_alone_4b": ON_OFF, "cluster_partner": ON_OFF, "cluster_partner_r": ("cm", "raw"),
                       "cluster_partner_min_r": OptionRange(_CPT.MIN_R_TAKES, _CPT.min_r_value),
                       "cluster_partner_min_points": OptionRange(_CPT.MIN_POINTS_TAKES, _CPT.min_points_value)}
assert set(LEVEL_OPTION_VALUES) == set(LEVEL_OPTIONS_DEFAULT) and all(
    LEVEL_OPTIONS_DEFAULT[k] in v and (not isinstance(v, OptionRange) or v.value(LEVEL_OPTIONS_DEFAULT[k])
                                       == LEVEL_OPTIONS_DEFAULT[k]) for k, v in LEVEL_OPTION_VALUES.items())
assert set(LEVEL_OPTION_VALUES["cluster_partner_r"]) == set(_CPT.R_KINDS)
#: the level option label_alone_4b (its values: LEVEL_OPTION_VALUES; read by label_alone_4b())
LABEL_ALONE_OPTION = "label_alone_4b"
#: legacy tag texts that the universe rule makes untrue (a 'listed candidate, not 3c: no positive fact' or a
#: 'named list (not used ...)' line): dropped from a re-named row, the universe tag says what holds now
_LEGACY_TAG_PREFIXES = ("listed candidate (not 3c: no positive fact", "named list (not used:")
_LEGACY_TAG_KINDS = ("listed candidate", "named list, not 3c")
TOF_3C_NEEDS_FACT_KIND = "TOF 3c needs a fact"
#: the openings of the rule's own would_lift 3c segments (would_lift_3c, the TOF hold, the list-rescue withholding in its current and older
#: wording): a re-name (relevel --names-only) replaces them on a row whose level stays, as decide's pre-universe ones
_RULE_3C_SEGMENTS = ("3c needs a universe build", "3c is not evaluated for a labelled neutral", "3c not evaluated (",
                     "3c needs exactly one compound for the formula", TOF_3C_NEEDS_FACT_TAG, "3c withheld: ",
                     "3c held: ")
WITHHELD_KIND = "3c withheld (list rescued the lead)"
LEAD_RESCUE_SETTER = "reflist_dim"
#: The CH2 series hold: an ion on a CH2 series gets no name lift from 'one named compound for the formula': it stays at
#: its rule level (4a / 4b) and the record keeps the name as a candidate (universe_name / universe_candidates, the
#: SERIES_HOLD_TAG tag, the would-lift's SERIES_HOLD_SEG). A homologue series of one CH2 step is a family the formula
#: alone does not single out: a name that fits one member fits the chain's position, not the compound. The series is
#: the record's own homologue fact, the column ch2_series that decide writes on every row whatever the options and
#: names in force ('CH2 chain k', k = the other members of the contiguous same-adduct CH2 run through the ion over the
#: run's non-rejected pairs, routes.homologue_facts, whichever unit of routes.LADDER_UNITS is best; ', beside the CF2
#: ladder|chain' where CF2 is). Every naming step (decide's, a names-only re-name, levels.ms2) decides the hold from
#: that column and the options in force then; a record without the column (written before it existed) is read off
#: its ladder / chain tag, which names a CH2 chain only where CH2 is the best unit. A series is
#: >= SERIES_HOLD_MIN_MEMBERS = 4 members, the ion included; a 3-member CH2 chain still lifts to 3c (holding it too
#: held correctly named ions off their names). That is not the count the code's other series rules use
#: (fluorine.LADDER_MIN_COMMITTED = 3, routes.HOMO_MIN_ANCHORS + 1 = 3, series_gka's min_len 3). Anchored or not:
#: membership alone holds the lift. Level option series_name_hold (on; off = no hold, the name lifts as for any other
#: pinned row).
SERIES_HOLD_MIN_MEMBERS = 4
SERIES_HOLD_KIND = "3c held (CH2 series member)"
SERIES_HOLD_TAG = "name candidate, not 3c (CH2 series member): "
SERIES_HOLD_SEG = "3c held: "
#: the record column of the CH2 chain fact (routes.ch2_series_text)
CH2_SERIES_COLUMN = "ch2_series"
_CH2_SERIES_RE = re.compile(r"^CH2 chain (\d+)(?:,|$)")
#: a record without CH2_SERIES_COLUMN: decide's ladder / chain tag of a best CH2 unit
_SERIES_TAG_RE = re.compile(r"^(?:ladder|chain): CH2 chain (\d+),")


def _txt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = str(v)
    return "" if s in ("nan", "None") else s


def _b(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return _txt(v).strip().lower() in ("true", "1", "yes")


#: level options that take exactly on | off (case-insensitive; stored lower-case); any other value is refused
ON_OFF_OPTIONS = tuple(k for k, v in LEVEL_OPTION_VALUES.items() if v == ON_OFF)
#: retired level options -> why. No rule reads them: cluster_split (open | reagent) was accepted and recorded but never
#: read or checked (the cluster split is always open; no value ever changed a level). A new run records none of them
#: (options()). A value given on the command line, in $PEAKY_LEVEL_OPTIONS, to universe.configure or as a relevel
#: override is refused (option_problems); a relevel drops one a run recorded, whatever its value, and records the drop
#: (calfile._recorded_level_options); a stored review's seen options are compared without them (reporting.reviews)
RETIRED_OPTIONS = {"cluster_split": "no rule reads it; the cluster split is always open"}


def _takes(vals) -> str:
    if isinstance(vals, OptionRange):
        return vals.takes
    return " or ".join(vals) if len(vals) == 2 else "one of " + ", ".join(vals)


def _as_recorded(k, v) -> str | None:
    """The value ``v`` of option ``k`` as options() records it (a word: blanks dropped, lower case; a range row: its
    own reading), or None when its row refuses it."""
    row = LEVEL_OPTION_VALUES[k]
    if isinstance(row, OptionRange):
        return row.value(v)
    s = str(v).strip().lower()
    return s if s in row else None


def option_problems(over: dict | None, *, recorded: bool = False) -> list[str]:
    """Every problem of the level options ``over`` at once, in one order (an unknown key, a retired option, a value
    outside LEVEL_OPTION_VALUES -- a word not in its row, a number outside its range), each naming the option and the
    value; [] when there is none. A None value is not given. ``recorded``: the options a run recorded, whose values
    were written by options() and are compared as written (a value not as options() writes it was read by the
    recorded run as something else: refused, the refusal naming the value as a run records it)."""
    over = dict(over or {})
    out = []
    unknown = sorted((k for k in over if k not in LEVEL_OPTION_VALUES and k not in RETIRED_OPTIONS), key=str)
    if unknown:
        out.append(f"unknown option(s) {', '.join(repr(k) for k in unknown)} (known options: "
                   f"{', '.join(sorted(LEVEL_OPTION_VALUES))})")
    for k in sorted((k for k in over if k in RETIRED_OPTIONS), key=str):
        out.append(f"level option {k}={over[k]!r} refused: {k} is retired ({RETIRED_OPTIONS[k]})")
    for k in (k for k in LEVEL_OPTION_VALUES if k in over and over[k] is not None):
        v = over[k]
        got = _as_recorded(k, v)
        if got is None:
            out.append(f"level option {k}={v!r} refused: it takes {_takes(LEVEL_OPTION_VALUES[k])}")
        elif recorded and not (isinstance(v, str) and v == got):
            # in its row, but not as options() writes it: the recorded run read it as something else
            out.append(f"level option {k}={v!r} refused: recorded value {v!r} is not written as a run records it "
                       f"({got!r})")
    return out


def normalised(over: dict | None) -> dict:
    """``over`` checked (LevelOptionsError naming every problem, option_problems) with each value as it is recorded
    (a word: surrounding blanks dropped, lower case; a number: as its OptionRange writes it); a None value is
    dropped."""
    from peaky.assignment.levels.universe import LevelOptionsError
    probs = option_problems(over)
    if probs:
        raise LevelOptionsError("; ".join(probs))
    return {k: _as_recorded(k, v) for k, v in (over or {}).items() if v is not None}


def options(over: dict | None = None) -> dict:
    """The level options a run uses and records: LEVEL_OPTIONS_DEFAULT updated by ``over`` (normalised: every value
    checked against LEVEL_OPTION_VALUES and written as recorded). An unknown key, a retired option or a refused value
    (a word not in its row, a number outside its range) raises LevelOptionsError (a ValueError) naming every problem
    at once. No retired option is written."""
    return {**LEVEL_OPTIONS_DEFAULT, **normalised(over)}


def label_alone_4b(opts: dict | None) -> bool:
    """The level option label_alone_4b of ``opts`` (absent or None = off): True for on. The value is read and refused
    by its row of LEVEL_OPTION_VALUES (normalised: LevelOptionsError, a ValueError, naming the option and value)."""
    return normalised({LABEL_ALONE_OPTION: (opts or {}).get(LABEL_ALONE_OPTION)}).get(LABEL_ALONE_OPTION) == "on"


def _rungs(text) -> list:
    out = []
    for part in _txt(text).split(" | "):
        if ":" not in part:
            continue
        rg, kk = part.split(":", 1)
        out.append((rg.strip(), {x.strip() for x in kk.split(",") if x.strip()}))
    return out


def _rung_text(rungs) -> str:
    return " | ".join(f"{rg}: " + ", ".join(sorted(kk)) for rg, kk in rungs)


def _withheld(row) -> bool:
    """The list-rescue withholding: the row's tentative lead was rescued by a reference list (lead_by reflist_dim)."""
    if WITHHELD_KIND in _txt(row.get("tag_kinds", "")).split("|"):
        return True
    return bool(re.search(r"lead: [^|]*" + LEAD_RESCUE_SETTER, _txt(row.get("tags", ""))))


def would_lift_3c(h, uv_present: bool) -> str:
    if not uv_present:
        return "3c needs a universe build (none installed: peaky universe build / install)"
    if h is None:
        return "3c is not evaluated for a labelled neutral"
    if not h.evaluable:
        return f"3c not evaluated ({h.why_not_evaluated})"
    return ("3c needs exactly one compound for the formula, named by a lifting source: " + h.why()
            + (f" (candidates: {h.candidates_text(8)})" if h.candidates else ""))


#: rule_3c_why of a pinned row whose lift the list-rescue withholding holds back
WITHHELD_WHY = "3c withheld (the list that rescued the reading may not certify it)"


def version_of(uv) -> str:
    """The universe version a row records ('' without one; a provisional build ends in 'p')."""
    if uv is None:
        return ""
    return uv.version + ("p" if uv.provisional and not uv.version.endswith("p") and ".p" not in uv.version else "")


def why_unpinned(L: str) -> str:
    """rule_3c_why of a row the rule does not decide (split open, ion not established, 2c / 3b above 3c)."""
    return ("not pinned: the split is open" if L == "4c" else
            "ion not established" if L in ("5a", "5b") else
            "2c: one structure (above 3c)" if L == "2c" else
            "3b: a class from the data" if L == "3b" else "")


def why_not_lifted(h, uv_present: bool) -> str:
    """rule_3c_why of a pinned row whose formula the universe does not lift (or cannot evaluate)."""
    if not uv_present:
        from peaky.assignment.levels import universe as UV
        return "not evaluated: " + UV.NOT_INSTALLED
    return "not evaluated: labelled neutral" if h is None else h.why()


def lift_3c_on_4b(lift_txt: str) -> str:
    """The would-lift of a 3c on 4b (no positive fact): the 4a facts (``lift_txt``), then level 2."""
    return lift_txt + "; a positive fact puts the 3c on 4a (the level does not change); level 2 (MS2 / standards) is " \
                      "not automatic"


def _split_tags(text) -> list:
    """A tags cell as a list (split on ' | '): a 'universe: ' tag's candidate list, joined by ' | ' too, stays whole."""
    out = []
    for t in _txt(text).split(" | "):
        if out and out[-1].startswith("universe: ") and out[-1].count("(") > out[-1].count(")"):
            out[-1] += " | " + t
        elif t:
            out.append(t)
    return out


def series_members(tags) -> int:
    """The members (the ion included) of the CH2 series a record's ladder / chain tag of a best CH2 unit gives; 0 for
    none (the reading of a record written without CH2_SERIES_COLUMN)."""
    best = 0
    for t in _split_tags(tags):
        m = _SERIES_TAG_RE.match(t)
        if m:
            best = max(best, int(m.group(1)) + 1)
    return best


def ch2_series_members(row) -> int:
    """The members (the ion included) of ``row``'s CH2 series: its CH2_SERIES_COLUMN cell ('CH2 chain k' -> k + 1, ''
    -> 0) where the record has the column, else its tags (series_members)."""
    v = row.get(CH2_SERIES_COLUMN, None)
    if v is None:
        return series_members(row.get("tags", ""))
    m = _CH2_SERIES_RE.match(_txt(v).strip())
    return int(m.group(1)) + 1 if m else 0


def series_held(row, opts=None) -> int:
    """The CH2 series members of ``row`` (a record row) when they hold a name lift (option series_name_hold on and
    >= SERIES_HOLD_MIN_MEMBERS), else 0. Decided from the record's own chain fact and the options given here, never
    from what an earlier naming wrote."""
    if str(options(opts).get("series_name_hold", "on")).strip().lower() == "off":
        return 0
    m = ch2_series_members(row)
    return m if m >= SERIES_HOLD_MIN_MEMBERS else 0


def series_hold_why(h, m: int) -> str:
    """rule_3c_why of a pinned row the CH2 series hold keeps (``h`` its formula's lifting Hit, ``m`` the members)."""
    return (f"CH2 series member ({m} members, the ion included): no lift from one named compound, "
            f"{h.name} stays a candidate")


def series_hold_seg(h, m: int) -> str:
    """The would-lift's 3c segment of a row the CH2 series hold holds."""
    return (f"{SERIES_HOLD_SEG}a CH2 series member ({m} members) takes no 3c from one named compound "
            f"(candidate: {h.name})")


def series_hold_tag(h, m: int) -> str:
    return f"{SERIES_HOLD_TAG}{h.name} ({', '.join(h.lift_sources)}; name from {h.name_from}; {m} series members)"


def _evidence_tags(ev: str, drop: tuple) -> str:
    """``ev`` with the tags its ' · tags: ' segment quotes cleaned as the tags column is: a tag opening with one of
    ``drop`` goes ('none' when none is left). The segment ends at a ' · universe: ' or ' · MS2: ' segment."""
    i = ev.find(" · tags: ")
    if i < 0:
        return ev
    j = i + len(" · tags: ")
    ends = [k for k in (ev.find(" · universe: ", j), ev.find(" · MS2: ", j)) if k >= 0]
    k = min(ends) if ends else len(ev)
    seg = ev[j:k]
    keep = [t for t in _split_tags(seg) if not t.startswith(drop)]
    new = " | ".join(keep) if keep else "none"
    return ev if new == seg else ev[:j] + new + ev[k:]


def _universe_tag(h, L: str, ver: str) -> str:
    """The 'universe: ' tag of a row the rule decides at level ``L`` (``h`` its formula's Hit)."""
    if L == "3c":
        return (f"universe: single compound in universe {ver}: {h.name} ({', '.join(h.lift_sources)}; "
                f"name from {h.name_from})")
    if h.evaluable:
        return f"universe: {h.why()}" + (f" (candidates: {h.candidates_text(8)})" if h.candidates and not h.lift
                                         else "")
    return f"universe: rule not evaluated: {h.why_not_evaluated}"


def apply(rec: pd.DataFrame, uv, *, tof: bool = False, opts: dict | None = None, withheld=None,
          lists_text=None, element_opened=None) -> pd.DataFrame:
    """The record re-named by the universe rule (module note). ``uv``: a levels.universe.Universe or None (no
    universe installed: nothing reaches 3c by name, rows keep 4a / 4b). ``withheld``: per-row list-rescue withholding flags (default:
    read from the row's tags). ``lists_text``: per-row candidate text with no universe (the run's own list hits;
    default the row's ``named_list``)."""
    from peaky.assignment.levels import decide as DC
    from peaky.assignment.levels import structures as ST
    o = options(opts)
    out = rec.copy()
    n = len(out)
    cols = {c: [""] * n for c in UNIVERSE_COLUMNS}
    if not n:
        for c in UNIVERSE_COLUMNS:
            out[c] = []
        return out
    if o.get("rule") == "legacy":
        for c in UNIVERSE_COLUMNS:
            out[c] = ""
        out["rule_3c_why"] = "pre-universe rule (reproduction)"
        return out
    ver = version_of(uv)
    has = set(out.columns)
    for k, i in enumerate(out.index):
        r = out.loc[i]
        nn = _txt(r["neutral_formula"])
        L0 = _txt(r["evidence_level"])
        h = uv.hit(nn) if uv is not None else None
        # --- membership + universe facts on every row ---
        cols["universe_version"][k] = ver
        cols["universe_evaluable"][k] = bool(h is not None and h.evaluable)
        cols["universe_n"][k] = "" if (h is None or not h.evaluable) else int(h.n)
        cols["universe_lift"][k] = bool(h is not None and h.evaluable and h.lift)
        cols["universe_name"][k] = h.name if (h is not None and h.lift) else ""
        cols["universe_name_from"][k] = h.name_from if (h is not None and h.lift) else ""
        if uv is None:
            cols["universe_candidates"][k] = _txt(lists_text[k]) if lists_text is not None else \
                _txt(r.get("named_list", ""))
        else:
            cols["universe_candidates"][k] = h.candidates_text() if h is not None else ""
        cols["universe_r2"][k] = h.r2_from if h is not None else ""
        cols["universe_lists"][k] = ";".join(h.lists) if h is not None else ""
        cols["universe_coverage"][k] = ("gap:" + ";".join(h.coverage_gap)) if (h is not None and h.coverage_gap) \
            else ("full" if h is not None else "")
        cols["element_opened"][k] = (_txt(element_opened[k]) if element_opened is not None else
                                     _txt(r.get("element_opened", "")) if "element_opened" in has else "")
        pinned = _b(r.get("split_pinned", False))
        if L0 not in ("4a", "4b", "3c") or not pinned:
            cols["rung_base"][k] = _txt(r.get("rung_base", "")) if L0 in ("2c", "3b") else ""
            if L0 in ("2c", "3b"):
                cols["rung_base"][k] = "4a"
            cols["rule_3c_why"][k] = why_unpinned(L0)
            continue
        posfact = bool(_txt(r.get("positive_fact", "")))
        base = "4a" if posfact else "4b"
        wh = bool(withheld[k]) if withheld is not None else _withheld(r)
        lift = bool(h is not None and h.evaluable and h.lift)
        tags = _split_tags(r.get("tags", ""))
        tagk = set(x for x in _txt(r.get("tag_kinds", "")).split("|") if x)
        held_tof = False
        held_m = series_held(r, o) if (lift and not wh) else 0      # a CH2 series member takes no name lift
        if lift and wh:
            L, why = base, WITHHELD_WHY
        elif held_m:
            L, why = base, series_hold_why(h, held_m)
        elif lift and tof and o["tof_3c_base"] == "4a" and not posfact:
            L, why, held_tof = base, TOF_3C_NEEDS_FACT_TAG, True
        elif lift:
            L, why = "3c", h.why()
        else:
            L = base
            why = why_not_lifted(h, uv is not None)
        # MS2: a legacy 3c that no longer names, with an MS2 class loss, reads 3b (levels.ms2's rung on a 4a)
        if L == "4a" and L0 == "3c" and _txt(r.get("ms2_loss", "")) and "MS2 neutral loss" in tagk:
            L = "3b"
        # the tags the rule makes untrue on this row (column, kinds and the evidence's quoted tags alike): the legacy
        # 'listed candidate' / 'named list (not used ...)' lines, and on a 3c an uncited name's '(a tag, not 3c)'
        # (the rule's own series-hold tag goes too: a re-name writes it afresh where the hold still holds)
        drop = _LEGACY_TAG_PREFIXES + (SERIES_HOLD_TAG,) + ((DC.UNCITED_TAG,) if L == "3c" else ())
        dropk = set(_LEGACY_TAG_KINDS) | {SERIES_HOLD_KIND} | ({DC.UNCITED_KIND} if L == "3c" else set())
        cols["rule_3c_why"][k] = why
        on4a = L in ("4a", "2c", "3b") or (L == "3c" and posfact)
        cols["rung_base"][k] = "4a" if on4a else ("4b" if L == "3c" else "")
        seg3c = (TOF_3C_NEEDS_FACT_TAG if held_tof else
                 DC.LIFT_3C_WITHHELD if (wh and lift) else
                 series_hold_seg(h, held_m) if held_m else would_lift_3c(h, uv is not None))
        if L == L0 and L != "3c":
            # the rule leaves this row's level as the decision gave it: every column the decision wrote keeps its
            # bytes (the universe columns say what the rule read) but for the texts that explained the PRE-universe
            # 3c, which the rule makes untrue: would_lift's 3c segment says the rule's own, the legacy tags go
            wl0 = _txt(r.get("would_lift", ""))
            # decide's pre-universe texts, and on a re-name the rule's own texts an earlier naming wrote
            legacy = ("3c needs a NAMED context-list entry", "3c needs a named context-list entry",
                      DC.LIFT_3C_NEEDS_FACT, DC.LIFT_3C_CITABLE, DC.LIFT_3C_WITHHELD) + _RULE_3C_SEGMENTS
            segs = []
            for s in wl0.split("; "):
                if s.startswith(legacy):
                    if seg3c in segs:
                        continue
                    s = seg3c
                segs.append(s)
            wl = "; ".join(segs)
            # the TOF hold tag once, where it stands, while the hold holds (a re-name appends no second copy)
            keep, tof_seen = [], False
            for t in tags:
                if t.startswith(drop) or (t == TOF_3C_NEEDS_FACT_TAG and (tof_seen or not held_tof)):
                    continue
                tof_seen = tof_seen or t == TOF_3C_NEEDS_FACT_TAG
                keep.append(t)
            kk = tagk - dropk - ({TOF_3C_NEEDS_FACT_KIND} if not held_tof else set())
            if wh:          # the withholding kept in the row: a lifted lead leaves no 'lead:' tag for a re-name or MS2 to read
                kk.add(WITHHELD_KIND)
            if held_tof and not tof_seen:
                keep.append(TOF_3C_NEEDS_FACT_TAG)
                kk.add(TOF_3C_NEEDS_FACT_KIND)
            if held_m:      # the name stays in the record as a candidate
                keep.append(series_hold_tag(h, held_m))
                kk.add(SERIES_HOLD_KIND)
            ev0 = _txt(r.get("evidence", ""))
            ev = re.sub(r" · universe: [^·]*$", lambda m: f" · universe: {why}", ev0)
            ev = _evidence_tags(ev, drop)
            if re.search(r" · universe: [^·]*$", ev0) or any(t.startswith("universe: ") for t in keep):
                # a re-name of a row an earlier naming re-wrote: its universe tag says what this universe reads
                utag = _universe_tag(h, L, ver) if (uv is not None and h is not None) else None
                if any(t.startswith("universe: ") for t in keep):
                    keep = [utag if t.startswith("universe: ") else t for t in keep
                            if utag or not t.startswith("universe: ")]
                elif utag:
                    keep.append(utag)
                kk = (kk | {UNIVERSE_TAG_KIND}) if utag else (kk - {UNIVERSE_TAG_KIND})
            if wl != wl0:
                out.at[i, "would_lift"] = wl
            if keep != tags or kk != tagk:
                out.at[i, "tags"] = " | ".join(keep)
                out.at[i, "tag_kinds"] = "|".join(sorted(kk))
            if ev != ev0:
                out.at[i, "evidence"] = ev
            continue
        # --- rungs ---
        old = _rungs(r.get("rung_facts", ""))
        if "rung_facts" in has:
            k4 = next((kk for rg, kk in old if rg == "4a"), set())
        else:       # a frame without rung texts (the reference script): the 4a kinds read off the positive fact
            from peaky.assignment.levels import ms2 as MS2
            k4 = MS2._pf_kinds(r.get("positive_fact", "")) if posfact else set()
        rungs = []
        if on4a:
            rungs.append(("4a", k4))
        if L == "3c":
            rungs.append(("3c", {RUNG_3C_KIND}))
        if L == "3b":
            rungs.append(("3b", {"MS2 neutral loss"}))
        if rungs and "rung_facts" in has and not DC.chain_ok(L, rungs):
            raise AssertionError(f"{nn} {r['adduct']} at {L}: rungs {rungs} form no chain of the level")
        # --- texts ---
        tags = [t for t in tags if not t.startswith(drop) and not t.startswith("universe: ")
                and t != TOF_3C_NEEDS_FACT_TAG]
        tagk -= dropk | {TOF_3C_NEEDS_FACT_KIND}
        if wh:
            tagk.add(WITHHELD_KIND)
        tagk.discard(UNIVERSE_TAG_KIND)
        if uv is not None and h is not None:
            tags.append(_universe_tag(h, L, ver))
            tagk.add(UNIVERSE_TAG_KIND)
        if held_tof:
            tags.append(TOF_3C_NEEDS_FACT_TAG)
            tagk.add(TOF_3C_NEEDS_FACT_KIND)
        if held_m:          # the name stays in the record as a candidate
            tags.append(series_hold_tag(h, held_m))
            tagk.add(SERIES_HOLD_KIND)
        fam = DC.fact_family_cell(L, _txt(r.get("positive_fact", "")), k4) if on4a else ""
        opening = SC.level_text(L, fam, "4a" if on4a else ("4b" if L == "3c" else ""))
        ev = _txt(r.get("evidence", ""))
        head, rest = (ev.split(" · ", 1) + [""])[:2] if " · " in ev else (ev, "")
        flag = head[head.index(" [FLAG:"):] if (L == "3c" and " [FLAG:" in head) else ""   # MODE flag kept
        ev = opening + flag + (" · " + rest if rest else "")
        ev = _evidence_tags(re.sub(r" · universe: [^·]*$", "", ev), drop)
        ev += f" · universe: {why}"
        # a row the level option label_alone_4b holds off 4a (its tag kind says so): the label is not offered as a lift
        lift_txt = DC.TOF_4A_LIFT if tof else DC.orbi_4a_lift(DC.LABEL_ALONE_KIND in tagk,
                                                              DC.LABEL_ALONE_O_KIND in tagk)
        if L == "3c" and not posfact:
            wl = lift_3c_on_4b(lift_txt)
        elif L == "3c":
            wl = "level 2 (MS2 / standards) is not automatic"
        elif L == "3b":
            wl = _txt(r.get("would_lift", ""))
        elif L == "4a":
            wl = seg3c
        else:   # 4b
            wl = lift_txt + "; " + seg3c
        if L in SC.FAMILY_LEVELS and fam == SC.FAMILY_ION:
            wl += "; " + DC.LIFT_SPLIT_FACT
        out.at[i, "evidence_level"] = L
        out.at[i, "evidence"] = ev
        out.at[i, "would_lift"] = wl
        out.at[i, "tags"] = " | ".join(tags)
        out.at[i, "tag_kinds"] = "|".join(sorted(tagk))
        out.at[i, "rung_facts"] = _rung_text(rungs)
        if "fact_family" in has:
            out.at[i, "fact_family"] = fam
        if "fact_kind" in has:
            out.at[i, "fact_kind"] = DC.fact_kind_cell(L, _txt(r.get("positive_fact", "")), k4) if on4a else ""
        if "formula_structures" in has:
            out.at[i, "formula_structures"] = ST.structures_text(nn) if L in ("2c", "3c", "4a") else ""
        if "claim" in has:
            out.at[i, "claim"] = SC.claim_class(L)
    for c in UNIVERSE_COLUMNS:
        out[c] = cols[c]
    return out


def membership_table(levels: pd.DataFrame, uv, merged: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """tables/list_membership.csv (design 5.2): one row per ledger row (merged ledger when given, else the levels),
    keyed line_mz (5 dp), ion, neutral_formula, adduct; one 0/1 column per source id in sources.json order, then
    universe_version. Labelled neutrals get blank cells. None without a universe."""
    if uv is None:
        return None
    base = merged if merged is not None and len(merged) else levels
    cols = ["neutral_formula", "adduct"] + [c for c in ("mz", "ion") if c in base.columns]
    d = base[cols].copy()
    out = pd.DataFrame({"line_mz": pd.to_numeric(d["mz"], errors="coerce").round(5) if "mz" in d.columns else "",
                        "ion": d["ion"] if "ion" in d.columns else "", "neutral_formula": d["neutral_formula"],
                        "adduct": d["adduct"]})
    srcs = list(uv.order)
    mem = {s: [] for s in srcs}
    for nn in out["neutral_formula"].astype(str):
        h = uv.hit(nn)
        have = set(h.lists) if h is not None else None
        for s in srcs:
            mem[s].append("" if have is None else int(s in have))
    for s in srcs:
        out[s] = mem[s]
    out["universe_version"] = uv.version
    return out
