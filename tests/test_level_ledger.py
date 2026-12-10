"""scripts/level_ledger.py -- the executable reference of the evidence scale.

The script shares the engine's fact layer and states the decision again on its
own (step 0, the step-1 outcome, the split's outcome per rule, the level, what
would lift it). Here its decision is held against the engine's on small
synthetic sources: one passing case per level and per split rule, and for each
the mutant -- the smallest change that must move the outcome. Script and engine
must agree on the level, the would-lift text, the competitors left and the
split on every pair of every case. The real runs are compared outside the repo
(they hold the data).

Run: pytest tests/test_level_ledger.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import level_ledger as LL  # noqa: E402
from peaky.assignment import evidence as EV  # noqa: E402
from peaky.assignment import ledger as L  # noqa: E402
from peaky.assignment.levels import competitors as CP  # noqa: E402
from peaky.assignment.levels import decide as DC  # noqa: E402
from peaky.assignment.levels import lists as LS  # noqa: E402
from peaky.assignment.levels import naming as NM  # noqa: E402
from peaky.assignment.levels import scale as SC  # noqa: E402
from peaky.assignment.levels import source as SRC  # noqa: E402
from peaky.assignment.levels import space as SP  # noqa: E402
from peaky.chem import chemistry as C  # noqa: E402
from peaky.chem.resolution import Resolution  # noqa: E402

ORBI = Resolution(coef=0.002 / 200 ** 1.5, exponent=1.5, offset=0.0).as_dict()     # R(200) = 100 000
TOF = Resolution(coef=200 / 9000 / 200 ** 1.0, exponent=1.0, offset=0.0).as_dict()  # R(200) = 9 000
NO3 = ["[M+NO3]-", "[M-H]-"]
UR = ["[M+H]+", "[M+(CH4N2O)H]+", "[M+NH4]+"]
COMPARED = ("evidence_level", "claim", "would_lift", "competitors_left", "split_pinned")


# --------------------------------------------------------------------------- a hand-built source
class _Ctx:
    """The slice of a RunContext the decision reads."""

    def __init__(self, reagent="NO3", context="ambient-air", decomp=NO3, labelled=False):
        self.space = SP.Space(reagent, context, [], ())
        self.decomp_adducts = list(decomp)
        self.engine_channels = list(self.space.adducts)
        self.labelled = labelled
        self.alien = frozenset()

    def decompositions(self, counts, n, a, adducts=None):
        return SP.decompositions(self.space, counts, n, a, self.decomp_adducts if adducts is None else adducts)


class _NoLists:
    def hits(self, neutral):
        return []

    def mode_flag(self, *a):
        return ""

    def context(self, hits):
        return ""

    def context_source(self, hits):
        return "registry: pass-0 registry"


class _Gate:
    """The amine gate's verdicts, by hand: ``keep`` = {Y: (kept, track, how)}, ``absent`` = the Y whose uronium
    adduct ion the run lacks, ``other`` = the Y present only under another reading."""

    def __init__(self, keep=None, absent=(), other=()):
        self.keep, self.absent, self.other = dict(keep or {}), set(absent), set(other)

    def __call__(self, X):
        kept, track, how = self.keep.get(X, (False, False, "parent channels absent"))
        # as split.AmineGate: a tracking keep pins nothing (NH4 tracking is a tag only, scale 0.12.1)
        pin = {"pin": False} if track else {}
        return dict(kept=kept, track=track, **pin, verdict="keep" if track else "x", r=np.nan, ov=0, how=how,
                    amine=C.format_formula({**C.parse_formula(X), "N": C.parse_formula(X).get("N", 0) + 1,
                                            "H": C.parse_formula(X).get("H", 0) + 3}))

    def nh4_admissibility(self, Y):
        if Y in self.absent:
            return dict(ok=False, why="no uronium adduct ion of Y present (merged + per-file ledgers): [M+H]+ m/z "
                        "100.00 in scan, absent", present=[], testable=["[M+H]+"], own_name=False)
        return dict(ok=True, why="uronium adduct ion present: [M+H]+ m/z 100.0000 as X [M+H]+ (merged)",
                    present=["[M+H]+"], testable=["[M+H]+"], own_name=Y not in self.other)


ROW = dict(ion="", height=1e5, n_files_obs=3, iso_veto=False, label_veto=False, lowconf=False, below=False,
           ion_only=False, tied=False, committed_contradicted=False, committed_reasons="", no_comp_info=False,
           ion_only_reading=False, lead_fact=False, committed_matched="", committed_matched_lines="",
           committed_plausible=True, n_excl_iso=0, n_competitors=0)


def _prepared(rows, *, comps=(), lists=None, below=None, ctx=None, pol="negative", gate=None, alien=(),
              arm=False, pf=None):
    P = pd.DataFrame([{**ROW, "mz": C.ion_mz(r["neutral_formula"], r["adduct"])
                       if r["adduct"] in C.ADDUCT_SHIFTS else 200.0, **r} for r in rows])
    cm = pd.DataFrame([dict(neutral_formula=c[0], adduct=c[1], competitor=f"{c[2]} {c[3]}", kind=c[5] if len(c) > 5
                            else "mass", ppm=0.1, status=c[4], how="isotopes" if c[4] == "excluded" else "", why="",
                            window="run", comp_neutral=c[2], comp_adduct=c[3]) for c in comps],
                      columns=list(CP.COMP_COLUMNS))
    P["n_competitors"] = [int(((cm["neutral_formula"] == n) & (cm["adduct"] == a)).sum())
                          for n, a in zip(P["neutral_formula"], P["adduct"])]
    P["n_excl_iso"] = [int(((cm["neutral_formula"] == n) & (cm["adduct"] == a) & (cm["status"] == "excluded")).sum())
                       for n, a in zip(P["neutral_formula"], P["adduct"])]
    if pf is None:
        pf = {"f1": pd.DataFrame(dict(role="M0", neutral_formula=P["neutral_formula"], adduct=P["adduct"],
                                      method="grid", height=1e5, mz=P["mz"]))}
    ctx = ctx or _Ctx()
    return DC.Prepared(name="t", P=P, comps=cm, pf=pf, ctx=ctx, lists=lists or _NoLists(), ts=None, tol_ppm=1.0,
                       pol=pol, run_classes=DC.run_classes_of(ctx.engine_channels), below=below or {},
                       alien=frozenset(alien), arm=arm, skip_m0=frozenset(), gate=gate, lead_by={})


def _engine(S, partners=None):
    res = DC.inpass(S, partners if not S.arm else None)
    rec = DC.records(S, res, DC.inpass_texts(S, res), DC.relevel(S, res))
    rec["claim"] = rec["evidence_level"].map(SC.claim_class)
    return rec


def both(S, partners=None) -> pd.DataFrame:
    """The script's decision, after asserting it equals the engine's on every pair."""
    core = _engine(S, partners).set_index(["neutral_formula", "adduct"])
    mine = LL.decide(S, partners).set_index(["neutral_formula", "adduct"])
    assert list(core.index) == list(mine.index)
    for col in COMPARED:
        a, b = core[col].tolist(), mine[col].tolist()
        assert a == b, f"{col}: engine {a} != script {b}"
    assert core["inpass_level"].tolist() == mine["inpass_level"].tolist()
    assert core["inpass_why"].tolist() == mine["inpass_why"].tolist()
    assert core["anchor_kind"].tolist() == mine["anchor_kind"].tolist()
    assert core["anchor_why"].tolist() == mine["anchor_why"].tolist()
    assert set(mine["anchor_kind"]) <= {"two routes", "ladder", "listed", "none"}
    assert core["n_series_excl"].tolist() == mine["n_series_excl"].tolist()
    return mine.reset_index()


def one(row, **kw):
    return both(_prepared([row], **kw)).iloc[0]


NITROPHENOL = dict(neutral_formula="C6H5NO3", adduct="[M-H]-", committed_matched="C", committed_matched_lines="13C")
ACID = dict(neutral_formula="C10H16O4", adduct="[M-H]-", committed_matched="C", committed_matched_lines="13C")
def _cited_registry():
    """The pass-0 registry with a test citation on nitrophenol (a registry name makes 3c only with one)."""
    from peaky.assignment.levels import citations as CI
    key = ("nitroaromatic", "C6H5NO3")
    CI.REGISTRY_CITATIONS[key] = "test citation"
    try:
        return LS.ContextLists("negative", "ambient-air", [])
    finally:
        del CI.REGISTRY_CITATIONS[key]


REGISTRY = _cited_registry()


# --------------------------------------------------------------------------- the levels, each with its mutant
def test_3c_and_its_mutant_without_the_named_entry(monkeypatch):
    from tests.universe_fixtures import uv_named, with_universe
    with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))     # the universe names it
    r = one(NITROPHENOL, lists=REGISTRY)
    assert r.evidence_level == "3c" and r.claim == "identified" and r.named_entry == "registry:nitroaromatic = nitrophenol"
    # an isotope-only rung (the 13C line): the split stands by exclusion, said beside what lifts it (words only)
    assert r.would_lift == "level 2 (MS2 / standards) is not automatic; " + DC.LIFT_SPLIT_FACT
    with_universe(monkeypatch, None)                     # no universe: 4a, the rule's own 3c text
    m = one(NITROPHENOL)
    assert m.evidence_level == "4a" and m.would_lift == NM.would_lift_3c(None, False) + "; " + DC.LIFT_SPLIT_FACT


def test_3c_needs_a_positive_fact_on_every_instrument_and_a_class_entry_is_no_name():
    # level 3 builds on 4a -- a pinned, named Orbitrap pair without a positive fact reads 4b, in both
    m = one(dict(NITROPHENOL, committed_matched="", committed_matched_lines=""), lists=REGISTRY)
    assert m.evidence_level == "4b" and m.would_lift.endswith("; " + NM.would_lift_3c(None, False))
    r = one(dict(neutral_formula="C4HF7O2", adduct="[M-H]-", committed_matched="C"), lists=REGISTRY)   # perfluoroacid
    assert r.evidence_level == "4a" and r.class_entry == "registry:perfluoroacid"
    assert r.would_lift == NM.would_lift_3c(None, False) + "; " + DC.LIFT_SPLIT_FACT     # the rule's own 3c text


def test_4a_and_its_mutants():
    r = one(ACID)
    assert r.evidence_level == "4a" and r.split_rule == "only decomposition" and r.positive_fact.startswith(
        "own in-band isotope line(s) 13C (C of the neutral)")
    m = one(dict(ACID, committed_matched="", committed_matched_lines=""))
    assert m.evidence_level == "4b" and m.would_lift.endswith("; " + NM.would_lift_3c(None, False))
    assert one(dict(ACID, committed_matched="N", committed_matched_lines="15N")).evidence_level == "4b"


def test_4b_split_open_and_its_mutant_a_competitor_left():
    r = one(dict(ACID, adduct="[M+NO3]-"))
    assert r.evidence_level == "4c" and r.split_rule == "k decompositions"
    assert r.would_lift == "split not pinned: 2 decompositions: C10H16O4 [M+NO3]-; C10H17NO7 [M-H]-"
    m = one(dict(ACID, adduct="[M+NO3]-"), comps=[("C10H16O4", "[M+NO3]-", "C9H12O5", "[M+NO3]-", "left")])
    assert m.evidence_level == "5a" and m.competitors_left == "C9H12O5 [M+NO3]-"


def test_4b_ion_only_and_its_mutant_a_competitor_left():
    r = one(dict(ACID, adduct="[M]-.", ion_only=True, ion_only_reading=True))
    assert r.evidence_level == "4c" and r.would_lift == "ion-only channel: the neutral and the process stay open"
    m = one(dict(ACID, adduct="[M]-.", ion_only=True, ion_only_reading=True),
            comps=[("C10H16O4", "[M]-.", "C9H12O5", "[M]-.", "left")])
    assert m.evidence_level == "5a"


def test_5a_lists_every_competitor_and_its_mutant_the_isotopes_exclude_it():
    comps = [("C10H16O4", "[M-H]-", f"C{k}H12O5", "[M-H]-", "left") for k in range(5, 13)]
    r = one(ACID, comps=comps)
    assert r.evidence_level == "5a" and r.n_left == 8 and r.would_lift.endswith(" (+2 more)")
    assert one(ACID, comps=[c[:4] + ("excluded",) for c in comps]).evidence_level == "4a"


@pytest.mark.parametrize("change,lift", [
    (dict(lowconf=True, iso_veto=True), "refuted: iso_veto; lowconf"),
    (dict(label_veto=True), "refuted: label_veto"),
    (dict(committed_contradicted=True, committed_reasons="13C (0.11x) absent in 3/3 files"),
     "refuted: own isotopes: 13C (0.11x) absent in 3/3 files"),
    (dict(no_comp_info=True), "nothing could be enumerated or tested"),
])
def test_5b_and_its_mutant(change, lift):
    r = one(dict(ACID, **change))
    assert r.evidence_level == "5b" and r.would_lift == lift
    assert one(ACID).evidence_level == "4a"


def test_5b_untestable_beats_a_competitor_left():
    r = one(dict(ACID, no_comp_info=True), comps=[("C10H16O4", "[M-H]-", "C9H12O5", "[M-H]-", "left")])
    assert r.evidence_level == "5b" and r.would_lift == "nothing could be enumerated or tested"


def test_below_setters_o11_alone_is_a_tag_any_other_or_none_rejects():
    k = ("C10H16O4", "[M-H]-")
    r = one(dict(ACID, below=True), below={k: dict(setters=[LL.O11_SETTER])})
    assert r.evidence_level == "4a" and r.o11_tag
    r = one(dict(ACID, below=True), below={k: dict(setters=[LL.O11_SETTER, "O-monster"])})
    assert r.evidence_level == "5b" and r.would_lift == f"refuted: below: {LL.O11_SETTER} & O-monster"
    assert one(dict(ACID, below=True)).would_lift == "refuted: below: setter not found"
    assert LL.O11_SETTER == DC.O11_SETTER


def test_reagent_bucket_beats_a_rejection_and_its_mutant():
    r = one(dict(neutral_formula="HNO3", adduct="[M+NO3]-", lowconf=True))
    assert r.evidence_level == "reagent" and r.claim == "reagent" and r.reagent_identity == "HNO3"
    assert r.would_lift == "reagent ion / reagent cluster (not levelled)"
    assert one(dict(neutral_formula="H2O", adduct="[M+NO3]-")).evidence_level == "reagent"
    assert one(dict(neutral_formula="H2O", adduct="[M-H]-")).evidence_level != "reagent"   # water alone, bare


@pytest.mark.parametrize("n,a,pol", [("H2O", "[M+NO3]-", "negative"), ("H2O", "[M-H]-", "negative"),
                                     ("H2N2O6", "[M-H]-", "negative"), ("H3NO4", "[M+NO3]-", "negative"),
                                     ("HBr", "[M+Br]-", "negative"), ("H^NO3", "[M+^NO3]-", "negative"),
                                     ("HNO3", "[M+Cl]-", "negative"), ("HNO2", "[M-H]-", "negative"),
                                     ("CH6N2O2", "[M+H]+", "positive"), ("C2H8N4O2", "[M+NH4]+", "positive"),
                                     ("H3N", "[M+H]+", "positive"), ("H2O", "[M+H]+", "positive"),
                                     ("H2O", "[M+NH4]+", "positive"), ("C2H6O", "[M+H]+", "positive"),
                                     ("CH5NO", "[M+(CH4N2O)H]+", "positive")])
def test_reagent_identity_equals_the_engines(n, a, pol):
    assert LL.reagent_identity(n, a, pol) == DC.reagent_identity(n, a, pol)


# --------------------------------------------------------------------------- the split, rule by rule
def test_split_no_ion_composition_is_open():
    r = one(dict(neutral_formula="C10H16O4", adduct="junk"))
    assert r.split_rule == "no ion composition" and not r.split_pinned and r.evidence_level == "4c"
    assert r.would_lift == "split not pinned: no ion composition"


def test_split_label_pins_and_is_a_positive_fact_and_its_mutants():
    ctx = lambda: _Ctx(reagent="NO3_15N", decomp=["[M+^NO3]-", "[M-H]-"], labelled=True)  # noqa: E731
    lab = dict(neutral_formula="C10H16O4", adduct="[M+^NO3]-")
    r = one(lab, ctx=ctx())
    assert r.split_rule == "label" and r.evidence_level == "4a" and r.positive_fact == "15N label"
    alien = one(lab, ctx=ctx(), alien={("C10H16O4", "[M+^NO3]-")})            # rule K: the 14N twin argues
    assert alien.split_rule != "label"
    assert one(lab, ctx=_Ctx(reagent="NO3_15N", decomp=["[M+^NO3]-", "[M-H]-"])).split_rule != "label"  # unlabelled


def test_split_label_on_an_unlabelled_adduct_is_open():
    ctx = _Ctx(reagent="NO3_15N", decomp=["[M+^NO3]-", "[M-H]-"], labelled=True)
    r = one(dict(neutral_formula="C10H17^NO7", adduct="[M-H]-"), ctx=ctx)
    assert r.split_rule == "label on an unlabelled adduct" and not r.split_pinned
    assert r.would_lift == "split not pinned: label points to the cluster reading: C10H16O4 [M+^NO3]-"


def test_split_window_only_pin_and_the_reagent_isobar_opens():
    r = one(NITROPHENOL)                     # C6H4 [M+NO3]- fails the window alone: the pin stands, disclosed
    assert r.split_pinned and "[pinned only by the context window: C6H4 [M+NO3]-" in r.split_text
    iso = one(dict(neutral_formula="CH2O2", adduct="[M+NO3]-"))   # X+HNO3 [M-H]- fails the window alone: open
    assert not iso.split_pinned and "[X+reagent isobar admitted over the context window: CH3NO5 [M-H]- (X+HNO3; " \
        in iso.would_lift


def test_split_the_hbr_isobar_opens_a_bromide_cluster_in_engine_and_script():
    ctx = lambda: _Ctx(reagent="NO3", decomp=["[M+NO3]-", "[M-H]-", "[M+Br]-"])  # noqa: E731
    r = one(dict(ACID, neutral_formula="C4H6O4", adduct="[M+Br]-"), ctx=ctx())    # X+HBr [M-H]- fails the window alone
    assert not r.split_pinned and r.evidence_level == "4c"
    assert r.would_lift == ("split not pinned: 2 decompositions: C4H6O4 [M+Br]-; C4H7BrO4 [M-H]- [X+reagent isobar "
                            "admitted over the context window: C4H7BrO4 [M-H]- (X+HBr; window Br in neutral needs "
                            "C>=5 (got C=4); likely reagent alias)]")
    c5 = one(dict(ACID, neutral_formula="C5H8O4", adduct="[M+Br]-"), ctx=ctx())    # passes the window: a decomposition
    assert not c5.split_pinned and "isobar" not in c5.would_lift


def test_split_committed_neutral_not_plausible_is_open():
    r = one(dict(neutral_formula="C2H40O4", adduct="[M-H]-"))
    assert r.split_rule == "committed neutral not plausible" and r.evidence_level == "4c"
    assert r.would_lift.startswith("split not pinned: committed neutral not plausible (")


def _ur(rows, gate, **kw):
    return both(_prepared(rows, ctx=_Ctx(reagent="Ur", context="uronium", decomp=UR), pol="positive", gate=gate,
                          **kw))


def test_amine_gate_committed_nh4():
    row = dict(neutral_formula="C8H16O2", adduct="[M+NH4]+")
    r = _ur([row], _Gate(keep={"C8H16O2": (True, True, "tracks its own [M+H]+/urea parent, r 0.80 over 20 2-h bins")}))
    r = r.iloc[0]
    # NH4 tracking is a tag only (scale 0.12.1): the reading is kept, the split open, no fact
    assert r.split_rule == "amine gate: committed NH4" and not r.split_pinned and r.evidence_level == "4c"
    assert r.positive_fact == "" and r.split_text == (
        "NH4 adduct reading kept, split open (tracks its own [M+H]+/urea parent, r 0.80 over 20 2-h bins)")
    kept = _ur([row], _Gate(keep={"C8H16O2": (True, False, "protected identity")})).iloc[0]
    assert kept.split_pinned and kept.evidence_level == "4b" and kept.would_lift.startswith("4a needs a positive fact")
    no = _ur([row], _Gate()).iloc[0]
    assert not no.split_pinned and no.would_lift == (
        "split not pinned: amine default (NH4 reading unconfirmed: parent channels absent; the engine's gate reads "
        "this ion as C8H19NO2 [M+H]+)")


def test_amine_gate_on_an_amine_reading():
    amine = dict(neutral_formula="C8H19N", adduct="[M+H]+")          # Y = C8H16 [M+NH4]+ is the alias
    kept = _ur([amine], _Gate(keep={"C8H16": (True, True, "tracks")})).iloc[0]
    assert not kept.split_pinned and kept.split_text.startswith("NH4 reading kept by the amine gate: C8H16 [M+NH4]+")
    default = _ur([amine], _Gate()).iloc[0]
    assert not default.split_pinned and default.split_text.startswith("amine default (NH4 reading unconfirmed: C8H16")
    other = _ur([amine], _Gate(other={"C8H16"})).iloc[0]
    assert "[NH4 admissibility rule: Y's uronium adduct ion is present under another reading: C8H16 -- " \
        in other.split_text
    # the NH4 admissibility rule: Y has no uronium adduct ion -> the NH4 reading leaves the set -> pinned
    inadm = _ur([amine], _Gate(absent={"C8H16"})).iloc[0]
    assert inadm.split_pinned and inadm.split_text.startswith(
        "NH4 reading inadmissible: no uronium adduct of Y (C8H16 [M+NH4]+ -- no uronium adduct ion of Y present")


def test_amine_gate_on_another_adduct_drops_or_keeps_the_nh4_reading():
    cl = dict(neutral_formula="C6H12O", adduct="[M+(CH4N2O)H]+")     # the same ion: C7H13NO2 [M+NH4]+
    dropped = _ur([cl], _Gate()).iloc[0]
    assert dropped.split_text == ("2 decompositions: C7H16N2O2 [M+H]+; C6H12O [M+(CH4N2O)H]+ [NH4 reading not kept "
                                  "by the amine gate: C7H13NO2 [M+NH4]+ -- parent channels absent]")
    kept = _ur([cl], _Gate(keep={"C7H13NO2": (True, False, "Si")})).iloc[0]
    assert kept.split_text.startswith("3 decompositions: ") and kept.split_text.endswith(
        "[NH4 reading kept by the amine gate: C7H13NO2 [M+NH4]+ (Si)]")
    # the mutant: no gate (a one-file source with no gate built) -- the NH4 reading stays live, no gate note
    off = _ur([cl], None).iloc[0]
    assert off.split_text.startswith("3 decompositions: ") and "amine gate" not in off.split_text


# --------------------------------------------------------------------------- step 1: the series exclusion
def _chain_files(n_files, anchors=("C8H12O4", "C10H16O4"), both_routes=True):
    """Per-file ledgers in which the anchors are seen on both nitrate routes in the same file."""
    pf = {}
    for k in range(n_files):
        rows = []
        for nn in ("C8H12O4", "C9H14O4", "C10H16O4"):
            rows.append(dict(role="M0", neutral_formula=nn, adduct="[M-H]-", method="grid", height=1e5,
                             mz=C.ion_mz(nn, "[M-H]-")))
            if both_routes and nn in anchors:
                rows.append(dict(role="M0", neutral_formula=nn, adduct="[M+NO3]-", method="grid", height=1e5,
                                 mz=C.ion_mz(nn, "[M+NO3]-")))
        pf[f"f{k}"] = pd.DataFrame(rows)
    return pf


CHAIN = [dict(neutral_formula=n, adduct="[M-H]-", committed_matched="C") for n in ("C8H12O4", "C9H14O4", "C10H16O4")]
CHAIN_COMP = [("C9H14O4", "[M-H]-", "C7H18O5", "[M-H]-", "left")]


def test_the_series_exclusion_lifts_a_5a_inside_an_anchored_series_and_its_mutants():
    rows = CHAIN + [dict(neutral_formula=n, adduct="[M+NO3]-") for n in ("C8H12O4", "C10H16O4")]
    out = both(_prepared(rows, comps=CHAIN_COMP, pf=_chain_files(2))).set_index("neutral_formula")
    r = out[out["adduct"] == "[M-H]-"]
    assert r.loc["C9H14O4", "evidence_level"] == "4a" and r.loc["C9H14O4", "n_series_excl"] == 1
    assert set(r.loc[["C8H12O4", "C10H16O4"], "inpass_why"]) == {"routes"}
    # one file: the routes need two co-files, nothing anchors the series, the competitor stays
    one_file = both(_prepared(rows, comps=CHAIN_COMP, pf=_chain_files(1))).set_index("neutral_formula")
    assert one_file[one_file["adduct"] == "[M-H]-"].loc["C9H14O4", "evidence_level"] == "5a"
    # ... unless the source is one file levelled alone (route co-files 1)
    arm = both(_prepared(rows, comps=CHAIN_COMP, pf=_chain_files(1), arm=True)).set_index("neutral_formula")
    assert arm[arm["adduct"] == "[M-H]-"].loc["C9H14O4", "evidence_level"] == "4a"
    # the competitor's own homologue is a member at the anchors' spacing: not excluded
    comp = [("C9H14O4", "[M-H]-", "C8H12O4", "[M-H]-", "left")]
    kept = both(_prepared(rows, comps=comp, pf=_chain_files(2))).set_index("neutral_formula")
    assert kept[kept["adduct"] == "[M-H]-"].loc["C9H14O4", "evidence_level"] == "5a"
    # an isotope-line competitor is never series-testable
    iso = [("C9H14O4", "[M-H]-", "C7H18O5", "[M-H]-", "left", "isoline")]
    il = both(_prepared(rows, comps=iso, pf=_chain_files(2))).set_index("neutral_formula")
    assert il[il["adduct"] == "[M-H]-"].loc["C9H14O4", "evidence_level"] == "5a"


def test_other_source_partners_anchor_a_series_only_on_a_pinned_split_and_never_on_a_one_file_source():
    partners = {n: {"protonation": [f"src {n} [M+H]+ two routes"]} for n in ("C8H12O4", "C10H16O4")}
    S = _prepared(CHAIN, comps=CHAIN_COMP, pf=_chain_files(2, both_routes=False))
    without = both(S).set_index("neutral_formula")
    assert without.loc["C9H14O4", "evidence_level"] == "5a"
    S = _prepared(CHAIN, comps=CHAIN_COMP, pf=_chain_files(2, both_routes=False))
    withp = both(S, partners).set_index("neutral_formula")
    assert withp.loc["C9H14O4", "evidence_level"] == "4a" and withp.loc["C8H12O4", "inpass_why"] == "routes"
    S = _prepared(CHAIN, comps=CHAIN_COMP, pf=_chain_files(2, both_routes=False), arm=True)
    assert both(S, partners).set_index("neutral_formula").loc["C9H14O4", "evidence_level"] == "5a"
    # a partner on a pair seen in one file is not counted
    S = _prepared([dict(r, n_files_obs=1) for r in CHAIN], comps=CHAIN_COMP, pf=_chain_files(2, both_routes=False))
    assert both(S, partners).set_index("neutral_formula").loc["C9H14O4", "evidence_level"] == "5a"


def test_an_other_source_partner_counts_only_on_a_pinned_split_in_engine_and_script():
    """The anchors' own splits are open (X.NO3- of C8H12O4 ... reads as the same ion): their other-source routes are
    not counted, nothing anchors the series, the middle member keeps its competitor."""
    chain = ("C8H13NO7", "C9H15NO7", "C10H17NO7")
    rows = [dict(neutral_formula=n, adduct="[M-H]-", committed_matched="C") for n in chain]
    comp = [("C9H15NO7", "[M-H]-", "C7H18O5", "[M-H]-", "left")]
    pf = {f"f{k}": pd.DataFrame([dict(role="M0", neutral_formula=n, adduct="[M-H]-", method="grid", height=1e5,
                                      mz=C.ion_mz(n, "[M-H]-")) for n in chain]) for k in range(2)}
    partners = {n: {"protonation": [f"src {n} [M+H]+ two routes"]} for n in (chain[0], chain[2])}
    S = _prepared(rows, comps=comp, pf=pf)
    out = both(S, partners).set_index("neutral_formula")
    assert out.loc["C9H15NO7", "evidence_level"] == "5a" and out.loc["C9H15NO7", "n_series_excl"] == 0
    assert set(out.loc[[chain[0], chain[2]], "anchor_kind"]) == {"none"}
    assert not out.loc[chain[0], "split_pinned"]
    core = _engine(_prepared(rows, comps=comp, pf=pf), partners).set_index("neutral_formula")
    assert "other-source route (protonation) not counted: this ion's own split is open" in core.loc[chain[0], "tags"]


def test_the_level_order_is_the_documented_one():
    base = dict(reagent="", rejected=[], untestable=False, left=[], ion_only=False, pinned=True, named=[{"x": 1}],
                posfact=True, track=False)
    assert LL.level_of(base) == "3c"
    assert LL.level_of(dict(base, posfact=False)) == "4b"                         # 3c builds on 4a
    assert LL.level_of(dict(base, posfact=False, track=True)) == "4b"             # NH4 tracking is a tag (0.12.1)
    assert LL.level_of(dict(base, named=[])) == "4a"
    assert LL.level_of(dict(base, named=[], posfact=False, track=True)) == "4b"
    assert LL.level_of(dict(base, named=[], posfact=False)) == "4b"
    assert LL.level_of(dict(base, pinned=False)) == "4c"            # the level gradient: the ion formula only
    assert LL.level_of(dict(base, ion_only=True)) == "4c"
    assert LL.level_of(dict(base, left=[{"name": "c"}])) == "5a"
    assert LL.level_of(dict(base, untestable=True, left=[{"name": "c"}])) == "5b"
    assert LL.level_of(dict(base, rejected=["lowconf"])) == "5a"                 # C47: the lowconf ceiling
    assert LL.level_of(dict(base, rejected=["lowconf", "iso_veto"])) == "5b"
    assert LL.level_of(dict(base, rejected=["lowconf"], left=[{"name": "c"}])) == "5a"
    assert LL.level_of(dict(base, rejected=["lowconf"], untestable=True)) == "5b"
    assert LL.level_of(dict(base, lead_reflist=True)) == "4a"                         # C47: 3c withheld
    assert LL.would_lift("4a", dict(base, lead_reflist=True, class_entry=[])) == LL.DC.LIFT_3C_WITHHELD
    assert LL.would_lift("5a", dict(base, rejected=["lowconf"])) == LL.DC.LOWCONF_CEILING_WHY
    assert LL.level_of(dict(base, reagent="HNO3", rejected=["lowconf"])) == "reagent"
    assert [r for r, _k in LL.SPLIT_RULES][:2] == ["no ion composition", "ion-only channel"]


# --------------------------------------------------------------------------- whole sources, the class gate, the CLI
def _file(rows):
    led = L.new_ledger(pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(rows))],
                                     "mz": [C.ion_mz(n, a) for n, a in rows], "height": [1e5] * len(rows)}))
    for i, (n, a) in enumerate(rows):
        L.commit_assignment(led, f"p{i}", neutral_formula=n, adduct=a, ion_formula=f"{n}{a[-1]}", ion_score=0.9,
                            compound_score=0.9, ppm_error=0.0, pass_no=1, method="cheminfo+grid",
                            confidence="Good", commentary="x")
    return led


def _summary(resolution, cal=(0.0, 0.3)):
    """``cal`` = the file's persisted degeneracy_cal (mu, sigma); None = an uncalibrated file."""
    return dict(reagent="NO3", context="ambient-air", reflists_active=[], resolution=resolution,
                per_file=[dict(sample_id="f1", height_gate_cps=1e3,
                               degeneracy_cal=None if cal is None else {"mu": cal[0], "sigma": cal[1]})])


PAIRS = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C6H5NO3", "[M-H]-"), ("HNO3", "[M+NO3]-"),
         ("C10H16O4", "[M+NO3]-")]


def test_a_whole_source_levels_alike_through_the_engines_entry_point():
    src = EV.source_from_frames({"f1": _file(PAIRS)}, run_inputs=SRC.RunInputs(summary=_summary(ORBI)),
                                mode="adapted")
    core = EV.level_source(src).set_index(["neutral_formula", "adduct"])
    mine = LL.decide_source(src).set_index(["neutral_formula", "adduct"])
    assert sorted(core.index) == sorted(mine.index) and len(mine) == len(PAIRS)
    for col in ("evidence_level", "would_lift", "competitors_left", "claim"):
        assert core.loc[mine.index, col].tolist() == mine[col].tolist(), col
    assert mine.loc[("HNO3", "[M+NO3]-"), "evidence_level"] == "reagent"


@pytest.mark.parametrize("mode", ["adapted", "run"])
def test_a_source_with_no_committed_pair_gives_no_row_in_script_and_engine(mode):
    src = EV.source_from_frames({"f1": _file([])}, run_inputs=SRC.RunInputs(summary=_summary(ORBI)), mode=mode)
    mine = LL.decide_source(src)
    assert mine.empty and list(mine.columns) == LL.DECISION_COLUMNS
    assert EV.level_source(src).empty


@pytest.mark.parametrize("res,why", [(TOF, "tof"), (None, "class-less")])
def test_the_class_gate_reads_na_and_its_mutant_is_levelled(res, why):
    src = EV.source_from_frames({"f1": _file(PAIRS)}, run_inputs=SRC.RunInputs(summary=_summary(res)), mode="adapted")
    out = LL.decide_source(src)
    assert set(out["evidence_level"]) == {"NA"} and set(out["claim"]) == {"not assessed"} and len(out) == len(PAIRS)
    assert out["evidence_level"].tolist() == EV.level_source(src).set_index(["neutral_formula", "adduct"]).loc[
        list(zip(out["neutral_formula"], out["adduct"])), "evidence_level"].tolist()


def _run_dir(root: Path, name="BATCH_2026-01-01T000000Z", resolution=ORBI, cal=(0.0, 0.3)) -> Path:
    import json
    rd = root / name
    (rd / "per_file").mkdir(parents=True)
    (rd / "tables").mkdir()
    led = _file(PAIRS)
    led["ppm_error_cal"] = led["ppm_error"]          # what the audit stage writes on a real ledger
    led.to_csv(rd / "per_file" / "f1_ledger.csv", index=False)
    m0 = led[led["role"] == "M0"]
    m0.iloc[:-1].to_csv(rd / "merged_ledger.csv", index=False)      # the last reading: no merged row
    (rd / "batch_summary.json").write_text(json.dumps(_summary(resolution, cal)))
    return rd


def test_the_cli_levels_a_run_dir_prints_the_vector_and_writes_the_rows(tmp_path, capsys):
    rd = _run_dir(tmp_path)
    out = tmp_path / "levels.csv"
    assert LL.main([str(rd), "--mode", "adapted", "--out", str(out), "--vector"]) == 0
    text = capsys.readouterr().out
    df = pd.read_csv(out, keep_default_na=False)
    assert len(df) == len(PAIRS) and set(df["source"]) == {rd.name}
    # the internal pass's raw tokens stay in memory; the table names the anchor
    assert not set(EV.INTERNAL_COLUMNS) & set(df.columns) and {"anchor_kind", "anchor_why"} <= set(df.columns)
    assert "2c/3b/3c/4a/4b/4c/5a/5b/reagent/NA" in text and "% of committed M0 height:" in text and "unmatched 20.00" in text
    v = LL.vector(df)
    assert list(v) == ["2c", "3b", "3c", "4a", "4b", "4c", "5a", "5b", "reagent", "NA"] and sum(v.values()) == len(PAIRS)
    share = LL.height_share(df, {"f1": pd.read_csv(rd / "per_file" / "f1_ledger.csv")},
                            pd.read_csv(rd / "merged_ledger.csv"))
    assert share["unmatched"] == pytest.approx(20.0) and sum(share.values()) == pytest.approx(100.0)
    # the out dir that holds the run dir is found; a lone ledger without a width model reads NA
    assert LL.run_dir_of(str(tmp_path)) == str(rd)
    lone = LL.run([str(rd / "per_file" / "f1_ledger.csv")], log=lambda *a: None)
    assert set(lone["evidence_level"]) == {"NA"}


def test_a_lone_ledger_with_a_declared_width_model_is_levelled(tmp_path):
    rd = _run_dir(tmp_path)
    path = str(rd / "per_file" / "f1_ledger.csv")
    got = LL.run([path], resolving_power=100000.0, reagent="NO3", window=(0.0, 0.3), log=lambda *a: None)
    assert "NA" not in set(got["evidence_level"]) and len(got) == len(PAIRS)
    # the same file in memory through the engine's per-file stage
    src = EV.source_from_frames({"f1": pd.read_csv(path)}, run_inputs=EV.file_run_inputs(
        sample_id="f1", reagent="NO3", context=None, resolution=LL.resolution_for(100000.0),
        degeneracy_cal=(0.0, 0.3)), mode="adapted")
    core = EV.level_source(src).set_index(["neutral_formula", "adduct"])
    assert core.loc[list(zip(got["neutral_formula"], got["adduct"])), "would_lift"].tolist() == got["would_lift"].tolist()
    # no calibration and nothing to refit it from: no level, and why
    blind = LL.run([path], resolving_power=100000.0, reagent="NO3", log=lambda *a: None)
    assert set(blind["evidence_level"]) == {""} and set(blind["claim"]) == {"tentative"}
    assert set(blind["would_lift"]) == {EV.NO_WINDOW_TEXT}
    with pytest.raises(SystemExit, match="--reagent"):
        LL.run([str(rd / "per_file" / "f1_ledger.csv")], resolving_power=100000.0, log=lambda *a: None)
    assert Resolution.from_dict(LL.resolution_for(70000.0)).r_at(200.0) == pytest.approx(70000.0)


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "levels"


@pytest.mark.parametrize("fixture,reagent,sid", [("v1_uronium", "Ur", "s01"), ("v1_nitrate", "NO3+NO3_15N", "s01")])
def test_a_lone_ledger_is_levelled_as_the_per_file_stage_of_a_single_sample_run(tmp_path, fixture, reagent, sid):
    """level_ledger.py <ledger.csv> --resolving-power R --reagent P [--window MU,SIGMA] == the per-file stage of
    `peaky assign` on that file: the profile's context, the lists that context and the profile label activate
    (the always-active ones included), the profile channels' halogen."""
    import gzip
    import shutil
    from types import SimpleNamespace

    from peaky.assignment import assign as A
    from peaky.assignment import reflists as RL
    from peaky.chem import contexts
    from peaky.chem import profiles as PR
    path = tmp_path / f"{sid}_ledger.csv"
    with gzip.open(FIXTURES / fixture / "per_file" / f"{sid}_ledger.csv.gz", "rb") as f, open(path, "wb") as g:
        shutil.copyfileobj(f, g)
    r200, window = 104_000.0, (0.0, 0.2)
    prof = PR.resolve(reagent)
    # the per-file stage itself, with the inputs `peaky assign` gives it (cli.py's activation, assign.run's state)
    lists, _tags, record = RL.activate(prof.context, prof.label, record=True, fields=("context", "reagent label"))
    assert any(L.id == "contaminants_keller2008" for L in lists)
    led = pd.read_csv(path, low_memory=False)
    st = SimpleNamespace(cfg=None, reagent_profile=prof.name, adducts=list(prof.adducts),
                         profile=contexts.get_context(prof.context), resolving_power=LL.resolution_for(r200),
                         reflists_active=lists, reflists_context=record, degeneracy_cal=window,
                         reagent_halogen=EV.channel_halogen(prof.adducts), sample_id=sid, led=led,
                         log=lambda *a: None)
    A._stage_evidence(st)
    stage = (led[led["role"] == "M0"].drop_duplicates(["neutral_formula", "adduct"])
             .set_index(["neutral_formula", "adduct"]))
    lone = LL.run([str(path)], resolving_power=r200, reagent=reagent, window=window,
                  log=lambda *a: None).set_index(["neutral_formula", "adduct"])
    assert len(lone) == len(stage) and set(lone.index) == set(stage.index)
    for col in ("evidence_level", "would_lift", "claim", "competitors_left"):
        want = stage.loc[lone.index, col].fillna("").astype(str).tolist()
        assert lone[col].fillna("").astype(str).tolist() == want, col


def test_corroborate_takes_partners_only_from_an_orbitrap_class_run_dir(tmp_path):
    seen = []
    LL.partners_of([str(_run_dir(tmp_path / "tof", resolution=TOF)), str(tmp_path / "nothing")], log=seen.append)
    assert any("tof source -- no partners" in s for s in seen) and any("not a run dir" in s for s in seen)
    got = LL.partners_of([str(_run_dir(tmp_path / "orbi"))], log=seen.append)
    assert isinstance(got, dict)


def test_a_corroborate_run_dir_with_no_calibrated_file_gives_no_partners_in_the_batch_and_the_script(tmp_path):
    """--corroborate an Orbitrap-class run dir none of whose files is calibrated: it has no run window, so its
    pairs carry no level and none anchors a partner. The batch and the script both skip it and log the same
    reason (the batch used to crash on the unlevelled frame); the same dir calibrated is levelled and asked."""
    from peaky.batch import assign_batch as AB
    uncal = _run_dir(tmp_path / "uncal", cal=None)
    assert EV.no_run_window(EV.source_from_run_dir(str(uncal)))
    seen, mine = [], []
    parts, counts, _sa = AB._corroborate_partners([str(uncal)], log=seen.append)
    assert dict(parts) == {} and counts == {}
    assert len(seen) == 1 and EV.NO_RUN_WINDOW_PARTNERS in seen[0], seen
    assert dict(LL.partners_of([str(uncal)], log=mine.append)) == {}
    assert len(mine) == 1 and EV.NO_RUN_WINDOW_PARTNERS in mine[0], mine
    # the control: calibrated, the same run dir is levelled and its partners taken (no skip, its count recorded)
    cal = _run_dir(tmp_path / "cal")
    seen.clear()
    mine.clear()
    _parts, counts, _sa = AB._corroborate_partners([str(cal)], log=seen.append)
    assert list(counts) == [cal.name] and not any(EV.NO_RUN_WINDOW_PARTNERS in s for s in seen)
    LL.partners_of([str(cal)], log=mine.append)
    assert not any(EV.NO_RUN_WINDOW_PARTNERS in s for s in mine) and "partner neutral(s)" in mine[0]


@pytest.mark.parametrize("edit, why", [
    ({"reagent": "UrCustom"}, "its reagent profile 'UrCustom' is not registered here"),
    ({"reagent": None}, "its batch summary names no reagent profile"),
    ({"context": "no-such-context"}, "its context 'no-such-context' is not known here"),
])
def test_a_corroborate_run_dir_this_process_cannot_level_gives_no_partners_and_never_crashes(tmp_path, edit, why):
    """--corroborate an Orbitrap-class run dir made under a profile this process does not know (a
    --reagent-config run), or whose summary names none: the batch and the script skip it with the reason
    (the batch used to crash with a KeyError after every per-file assignment); the partner tag is an extra."""
    import json
    from peaky.batch import assign_batch as AB
    rd = _run_dir(tmp_path / "custom")
    summ = json.loads((rd / "batch_summary.json").read_text())
    summ.update(edit)
    if summ.get("reagent") is None:
        summ.pop("reagent")
    (rd / "batch_summary.json").write_text(json.dumps(summ))
    assert EV.partner_source_problem(str(rd)) == why
    seen, mine = [], []
    parts, counts, _sa = AB._corroborate_partners([str(rd)], log=seen.append)
    assert dict(parts) == {} and counts == {}
    assert len(seen) == 1 and why in seen[0] and "no other-source partners" in seen[0], seen
    assert dict(LL.partners_of([str(rd)], log=mine.append)) == {}
    assert len(mine) == 1 and why in mine[0], mine
    assert EV.partner_source_problem(str(_run_dir(tmp_path / "known"))) == ""


def test_partners_are_computed_only_for_a_source_that_can_take_them(tmp_path, monkeypatch):
    tof, orbi = _run_dir(tmp_path / "tof", resolution=TOF), _run_dir(tmp_path / "orbi")
    asked = []
    monkeypatch.setattr(LL, "partners_of", lambda paths, log=print: asked.append(list(paths)) or {})
    assert set(LL.run([str(tof)], [str(orbi)], log=lambda *a: None)["evidence_level"]) == {"NA"} and asked == []
    LL.run([str(orbi)], [str(orbi)], mode="adapted", log=lambda *a: None)          # one-file minima: no partners
    assert asked == []
    LL.run([str(orbi)], [str(orbi)], log=lambda *a: None)
    assert asked == [[str(orbi)]]


def test_the_b_series_reference_is_kept_under_its_series_names():
    assert LL.SERIES_LEVEL_ORDER[:3] == ["1", "2a", "2b"] and callable(LL.series_run) and callable(LL.series_main)
    assert callable(LL.measure_source) and callable(LL.assign_levels) and callable(LL.series_level_of)
    assert LL.LEVEL_ORDER == SC.LEVEL_ORDER and LL.VECTOR_KEYS == SC.LEVELS + SC.BUCKETS


def test_a_pending_registry_name_is_3c_and_an_expert_only_name_no_3c_in_engine_and_script(monkeypatch):
    """A registry name keeps 3c with its citation pending; an expert-only name (no
    registry entry, no citable snapshot) is a tag -- the pinned pair with its fact reads 4a, and both say a citable
    list would lift it."""
    from tests.universe_fixtures import uv_named, with_universe
    with_universe(monkeypatch, uv_named({"C6H5NO3": "nitrophenol"}))
    r = one(NITROPHENOL, lists=LS.ContextLists("negative", "ambient-air", []))
    assert r.evidence_level == "3c"
    with_universe(monkeypatch, None)
    from tests.test_levels_citable import EXPERT, _Snap
    lists = LS.ContextLists("negative", "ambient-air", [["expert_names", ""]],
                            catalog={"expert_names": _Snap("C10H16O4", "expert compound", version="", doi="")})
    r = one(EXPERT, lists=lists)
    assert r.evidence_level == "4a" and r.would_lift == NM.would_lift_3c(None, False) + "; " + DC.LIFT_SPLIT_FACT
    m = one(dict(EXPERT, committed_matched="", committed_matched_lines=""), lists=lists)
    assert m.evidence_level == "4b" and m.would_lift.endswith("; " + NM.would_lift_3c(None, False))

# -------------------------------------------------------------------- the own-line opening and the CH2 series hold
class _UrCtx(_Ctx):
    """The uronium slice with the row opening (RunContext.decompositions(opened=...)) and an Orbitrap axis."""

    def __init__(self):
        super().__init__(reagent="Ur", context="uronium", decomp=UR)
        self.tof_axis = None

    def decompositions(self, counts, n, a, adducts=None, *, opened=None):
        sp = self.space if opened is None else self.space.opened(opened.els, opened.min_c,
                                                                 vk_sets=getattr(opened, "vk_sets", frozenset()))
        return SP.decompositions(sp, counts, n, a, self.decomp_adducts if adducts is None else adducts)


CL1 = dict(neutral_formula="C8H9ClO2", adduct="[M+H]+", committed_matched="C,Cl", committed_matched_lines="13C|37Cl")


def test_the_own_line_opening_and_its_closed_cases_in_engine_and_script():
    rows = [CL1, dict(CL1, neutral_formula="C9H11ClO2", committed_matched="C", committed_matched_lines="13C"),
            dict(neutral_formula="C9H10Cl2O", adduct="[M+H]+", committed_matched="C,Cl",
                 committed_matched_lines="13C|37Cl", committed_tested_lines="13C|37Cl|2x37Cl")]
    out = both(_prepared(rows, ctx=_UrCtx(), pol="positive")).set_index("neutral_formula")
    assert out.loc["C8H9ClO2", "evidence_level"] == "4a" and out.loc["C8H9ClO2", "inpass_why"] == DC.OPENED_WHY
    assert out.loc["C9H11ClO2", "would_lift"].endswith("[own line: Cl: own 37Cl line not in band]")
    assert out.loc["C9H10Cl2O", "would_lift"].endswith("[own line: Cl2: own 2x37Cl line testable but not in band]")


def test_a_ch2_series_member_takes_no_name_lift_in_engine_and_script(monkeypatch):
    from tests.universe_fixtures import uv_named, with_universe
    with_universe(monkeypatch, uv_named({"C11H18O4": "test acid b"}))
    rows = [dict(ACID, neutral_formula=f) for f in ("C9H14O4", "C10H16O4", "C11H18O4", "C12H20O4")]
    r = both(_prepared(rows)).set_index("neutral_formula").loc["C11H18O4"]       # 4 members: held
    assert r.evidence_level == "4a" and r.would_lift.startswith(NM.SERIES_HOLD_SEG)
    for short in (rows[1:], rows[1:3]):                                           # 3 and 2 members: the lift stands
        m = both(_prepared(short)).set_index("neutral_formula").loc["C11H18O4"]
        assert m.evidence_level == "3c" and NM.SERIES_HOLD_SEG not in m.would_lift


def test_an_unverified_cl_count_is_noted_alike_in_engine_and_script():
    """A Cl2 row opened on its single 37Cl line while its 2x37Cl line was not testable: the opening note says the
    count is not verified, in the engine's split_how and the script's split text alike (no level change)."""
    row = dict(neutral_formula="C9H10Cl2O", adduct="[M+H]+", committed_matched="C,Cl",
               committed_matched_lines="13C|37Cl", committed_tested_lines="13C|37Cl")
    note = "element opened by its own line: Cl2 (own 37Cl line in band); Cl count not verified (2x37Cl not testable)"
    S = _prepared([row], ctx=_UrCtx(), pol="positive")
    mine = both(S).iloc[0]
    core = _engine(_prepared([row], ctx=_UrCtx(), pol="positive")).iloc[0]
    assert mine.evidence_level == "4a" and mine.split_text == f"only decomposition [{note}]"
    assert core.split_how == mine.split_text and core.element_opened == "Cl2 via own line; Cl count not verified " \
                                                                         "(2x37Cl not testable)"


def test_the_script_reads_the_engine_s_own_line_labels():
    """The script's own lines are the engine's labels (levels.split), the spelling levels.lines writes ('2x37Cl')."""
    from peaky.assignment.levels import split as SPL
    assert LL.OWN_LINES == {el: (SPL.OWN_LINE_LABEL[el], SPL.OWN_LINE_LABEL2[el]) for el in SPL.OWN_LINE_LABEL}


class _ScopeCtx(_UrCtx):
    """As _UrCtx on another reagent profile / context."""

    def __init__(self, reagent, context, decomp):
        _Ctx.__init__(self, reagent=reagent, context=context, decomp=decomp)
        self.tof_axis = None


def _declaring(label, fam):
    import dataclasses
    from peaky.chem import contexts as X
    prof = X.get_context(label)
    return dataclasses.replace(prof, pass3_families=tuple(prof.pass3_families) + (fam,))


@pytest.mark.parametrize("case", ["easyic-cl", "nitrate-s", "nitrate-cl"])
def test_the_own_line_scope_is_the_same_in_engine_and_script(case):
    """Outside the urea (uronium) scope the own-line opening considers no row, whatever families the context
    declares: no opening and no note, in the engine's split_how and the script's split text alike."""
    if case == "easyic-cl":
        ctx, row, pol = _ScopeCtx("Ur", "easyic", UR), CL1, "positive"
    elif case == "nitrate-s":
        ctx, pol = _ScopeCtx("NO3", _declaring("ambient-air", "organosulfur_34s"), NO3), "negative"
        row = dict(neutral_formula="C6H10O4S2", adduct="[M-H]-", committed_matched="C,S",
                   committed_matched_lines="13C|34S|2x34S", committed_tested_lines="13C|34S|2x34S")
    else:
        ctx, pol = _ScopeCtx("NO3", _declaring("ambient-air", "organochlorine"), NO3), "negative"
        row = dict(neutral_formula="C6H5Cl3O2", adduct="[M-H]-", committed_matched="C,Cl",
                   committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl")
    mine = both(_prepared([row], ctx=ctx, pol=pol)).iloc[0]
    core = _engine(_prepared([row], ctx=ctx, pol=pol)).iloc[0]
    assert core.split_how == mine.split_text and core.element_opened == ""
    assert "[own line" not in mine.split_text and "element opened" not in mine.split_text


def test_the_own_line_notes_are_the_same_in_engine_and_script():
    """A shared own line (two readings of one ion), a Cl3 count read to two, a Cl2 count its seen 2x37Cl line
    verifies (no note) and a Cl + Br row with no merged-line record (bromine considered: br_own_line_open on) or with
    no bromine route (option off): the same notes in the engine's split_how and the script's split text."""
    rows = [dict(CL1, adduct="[M+(CH4N2O)H]+"), dict(CL1, neutral_formula="C9H13ClN2O3"),
            dict(neutral_formula="C6H5Cl3O2", adduct="[M+H]+", committed_matched="C,Cl",
                 committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl"),
            dict(neutral_formula="C6H6Cl2O2", adduct="[M+H]+", committed_matched="C,Cl",
                 committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl"),
            dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
                 committed_matched_lines="13C|37Cl|81Br")]
    for opts, br_note in ((None, "[own line: Br1Cl1: own M+2 line not in band (no line record)]"),
                          ({"br_own_line_open": "off"}, "[own line: Br: no own-line route (chlorine only)]")):
        S = _prepared(rows, ctx=_UrCtx(), pol="positive")
        S.level_options = opts
        mine = both(S).set_index(["neutral_formula", "adduct"])
        S = _prepared(rows, ctx=_UrCtx(), pol="positive")
        S.level_options = opts
        core = _engine(S).set_index(["neutral_formula", "adduct"])
        assert list(core["split_how"]) == list(mine["split_text"])
        assert sum("own line shared: the same 37Cl line opens 2 rows" in t for t in mine["split_text"]) == 2
        assert "Cl3 count verified to Cl2 only (2x37Cl seen, 3x37Cl not testable)" in \
            mine.loc[("C6H5Cl3O2", "[M+H]+"), "split_text"]
        cl2 = core.loc[("C6H6Cl2O2", "[M+H]+")]
        assert cl2.element_opened == "Cl2 via own line" and "verified" not in cl2.split_how
        assert mine.loc[("C8H8BrClO2", "[M+H]+"), "split_text"].endswith(br_note)


EASYIC = ["[M]+.", "[M-H]+", "[M-CH3]+", "[M+H]+"]


def _easyic_s1():
    import dataclasses
    from peaky.chem import contexts as X
    return dataclasses.replace(X.get_context("easyic"), max_S=1)


def test_the_own_line_opening_on_an_easyic_run_is_the_same_in_engine_and_script():
    """The EasyIC profile on its easyic context: Cl rows open on their own 37Cl line, a Cl row without its line and a
    Cl + Br / Cl + S row stay closed with the close note; with br_own_line_open on a Br row is considered (no
    merged-line record here: closed, with its note), with it off a Br row alone stays closed with no note; an S row
    alone never gets a note -- the same levels and texts in the engine and the script."""
    rows = [CL1, dict(CL1, neutral_formula="C9H11ClO2", committed_matched="C", committed_matched_lines="13C"),
            dict(neutral_formula="C9H10Cl2O", adduct="[M+H]+", committed_matched="C,Cl",
                 committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl"),
            dict(neutral_formula="C8H9BrO2", adduct="[M+H]+", committed_matched="C,Br",
                 committed_matched_lines="13C|81Br"),
            dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
                 committed_matched_lines="13C|37Cl|81Br"),
            dict(neutral_formula="C8H9ClO2S2", adduct="[M+H]+", committed_matched="C,Cl,S",
                 committed_matched_lines="13C|37Cl|34S|2x34S"),
            dict(neutral_formula="C6H10O4S2", adduct="[M+H]+", committed_matched="C,S",
                 committed_matched_lines="13C|34S|2x34S", committed_tested_lines="13C|34S|2x34S")]
    for opts in (None, {"br_own_line_open": "off"}, {"own_line_open": "off"}):
        S = _prepared(rows, ctx=_ScopeCtx("EasyIC", _easyic_s1(), EASYIC), pol="positive")
        S.level_options = opts
        mine = both(S).set_index("neutral_formula")
        S = _prepared(rows, ctx=_ScopeCtx("EasyIC", _easyic_s1(), EASYIC), pol="positive")
        S.level_options = opts
        core = _engine(S).set_index("neutral_formula")
        assert list(core["split_how"]) == list(mine["split_text"])
        if opts is None or "br_own_line_open" in opts:
            br = opts is None
            assert core.loc["C8H9ClO2", "element_opened"] == "Cl1 via own line"
            assert core.loc["C9H10Cl2O", "element_opened"] == "Cl2 via own line"
            assert mine.loc["C9H11ClO2", "split_text"].endswith("[own line: Cl: own 37Cl line not in band]")
            assert mine.loc["C8H8BrClO2", "split_text"].endswith(
                "[own line: Br1Cl1: own M+2 line not in band (no line record)]" if br
                else "[own line: Br: no own-line route (chlorine only)]")
            assert mine.loc["C8H9ClO2S2", "split_text"].endswith(
                f"[own line: S: no own-line route ({'chlorine and bromine' if br else 'chlorine'} only)]")
            assert ("[own line" in mine.loc["C8H9BrO2", "split_text"]) == br
            assert core.loc["C8H9BrO2", "element_opened"] == ""
            assert "[own line" not in mine.loc["C6H10O4S2", "split_text"]
            assert core.loc["C6H10O4S2", "element_opened"] == ""
        else:
            assert (core["element_opened"] == "").all()
            assert not any("own line" in t for t in mine["split_text"])


def test_a_row_a_usable_hc0_table_refused_is_noted_by_the_engine_only(tmp_path):
    """The documented difference (module note): on a urea run whose HC0 table passed G6, a Cl2 row that table refused
    on the row's own evidence (its own pattern reads Cl1) stays closed in both, at the same level and with the same
    split decision; the engine's split text alone carries '[own line: the HC0 table refused this row (<why>)]', the
    script writes no note there (it does not restate a usable table)."""
    from peaky.assignment.levels import hc0 as HC0
    from tests.test_row_open import KEY, _line, _row, _table
    row = dict(neutral_formula="C9H10Cl2O", adduct="[M+H]+", committed_matched="C,Cl",
               committed_matched_lines="13C|37Cl|13C+37Cl|2x37Cl")
    n, a = row["neutral_formula"], row["adduct"]
    mz = round(C.ion_mz(n, a), 5)
    T = HC0.load(None, KEY, table_dir=_table(tmp_path, [_line(mz, n_Cl=1)], [_row(mz, n, a)], g6="passed"))
    assert not T.refusal("require")                                   # a usable table
    S = _prepared([row], ctx=_UrCtx(), pol="positive")
    S.hc0 = T
    core = _engine(S).iloc[0]
    S = _prepared([row], ctx=_UrCtx(), pol="positive")
    S.hc0 = T
    mine = LL.decide(S, None).iloc[0]
    note = " [own line: the HC0 table refused this row (own pattern reads Cl1, row commits Cl2)]"
    assert core.split_how == mine.split_text + note
    assert "[own line" not in mine.split_text and core.element_opened == ""
    for col in ("evidence_level", "claim", "split_pinned", "competitors_left"):
        assert core[col] == mine[col], col
    assert core.would_lift == mine.would_lift.replace(mine.split_text, mine.split_text + note)


# ----------------------------------------- one count rule and the anchor-shift guard, engine and script alike
def test_the_count_rule_and_the_anchor_guard_are_the_same_in_engine_and_script():
    """Cl1 / Cl2 / Cl3 with a count line testable and absent close (whatever the count), a Cl3 whose 3x37Cl line
    was not testable opens with its count read to two, and a row committed on its +2 line stays closed with the
    anchor-shift note: the same levels and notes in the engine's split_how and the script's split text."""
    cl3 = "C6H5Cl3O2"
    rows = [dict(neutral_formula="C8H9ClO2", adduct="[M+H]+", committed_matched="C", committed_matched_lines="13C",
                 committed_tested_lines="13C|37Cl"),
            dict(neutral_formula="C9H10Cl2O", adduct="[M+H]+", committed_matched="C,Cl",
                 committed_matched_lines="13C|37Cl", committed_tested_lines="13C|37Cl|2x37Cl"),
            dict(neutral_formula=cl3, adduct="[M+H]+", committed_matched="C,Cl",
                 committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl|3x37Cl"),
            dict(neutral_formula="C7H7Cl3O2", adduct="[M+H]+", committed_matched="C,Cl",
                 committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl"),
            dict(neutral_formula="C10H12Cl2O", adduct="[M+H]+", committed_matched="C,Cl",
                 committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl",
                 mz=C.ion_mz("C10H12Cl2O", "[M+H]+") + 1.997)]
    mine = both(_prepared(rows, ctx=_UrCtx(), pol="positive")).set_index("neutral_formula")
    core = _engine(_prepared(rows, ctx=_UrCtx(), pol="positive")).set_index("neutral_formula")
    assert list(core["split_how"]) == list(mine["split_text"])
    assert list(core["evidence_level"]) == ["4c", "4c", "4c", "4a", "4c"]
    assert mine.loc[cl3, "split_text"].endswith("[own line: Cl3: own 3x37Cl line testable but not in band]")
    assert "Cl3 count verified to Cl2 only (2x37Cl seen, 3x37Cl not testable)" in mine.loc["C7H7Cl3O2", "split_text"]
    assert mine.loc["C10H12Cl2O", "split_text"].endswith(
        "[own line: committed peak is not the mono line (+2.00 Da from it; its own lines are read off the shifted "
        "anchor)]")


# ------------------------------------------- pass B's real output decides the count (committed_tested_lines)
def _pass_ab(n, a="[M+H]+", only_in=None, shift=0.0):
    """Pass A + B on a real three-file uronium RunContext for one committed pair whose own lines are all present at
    their predicted heights; ``only_in`` = {line label: files that have it} (the other files lack it); ``shift``:
    the pair committed on its line nearest m0 + shift. Returns the decision row (pass B's columns + mz)."""
    from peaky.assignment.levels import competitors as CP
    from peaky.assignment.levels import context as CX
    from peaky.assignment.levels import lines as LN
    from tests.test_levels_lines import SIDS, _edges, _t
    m0 = C.ion_mz(n, a)
    lines = LN.cand_lines(SP.ion_counts_of(n, a), 0.001, 0.0, 0.98)
    top = 1e6
    if shift:
        anchor = min(lines, key=lambda L: abs(L["d"] - shift))
        base, mz = top / anchor["ratio"], m0 + anchor["d"]
        rows = [("p1", mz, top, "M0", None, n, a, None), ("kmono", m0, base, "iso_child", "p1", None, None, "mono")]
        lines = [L for L in lines if L is not anchor]
    else:
        base, mz = top, m0
        rows = [("p1", m0, top, "M0", None, n, a, None)]
    for L in lines:
        if L["testable"] and base * L["ratio"] >= L["det_x"] * 100.0:
            rows.append((f"k{L['label']}", m0 + L["d"], base * L["ratio"], "iso_child", "p1", None, None, L["label"]))
    only_in = only_in or {}
    pf = {s: _t([r for r in rows if r[7] not in only_in or s in only_in[r[7]]] + _edges(50.0, 500.0)) for s in SIDS}
    summary = dict(reagent="Ur", context="uronium", reflists_active=[], resolution=ORBI,
                   per_file=[dict(sample_id=s, height_gate_cps=100.0) for s in pf])
    ctx = CX.build_run_context(summary, pf, {s: dict(fams=(), fit=(0.0, 0.3)) for s in pf})
    ctx.sig_fit = None
    ctx.c13_band = LN.c13_band([0.0] * 20)
    CX.prepare_indexes(ctx, pf)
    facts = pd.DataFrame([dict(neutral_formula=n, adduct=a, mz=mz, ion="", ppm=0.0, ion_only=False, lead=False)])
    pairs = CP.pairs_from_files(pf, facts)
    rb = CP.pass_b(ctx, facts, pairs, CP.q1_pass(ctx, pairs, 3))[0].iloc[0]
    keep = ("committed_matched", "committed_matched_lines", "committed_tested_lines", "committed_contradicted",
            "committed_reasons", "committed_halo_lines")
    return dict(neutral_formula=n, adduct=a, mz=mz, **{k: rb[k] for k in keep})


@pytest.mark.parametrize("n, line, k", [("C9H10Cl2O", "2x37Cl", 2), ("C6H5Cl3O2", "3x37Cl", 3)])
def test_pass_b_s_tested_lines_close_a_count_whose_line_was_testable_and_absent(n, line, k):
    """End to end: the count line present in one file of three (testable in all three, in band in too few, not a
    contradiction) -- pass B writes it among committed_tested_lines and not among the matched lines, and the row
    stays closed with that line in the note, in engine and script. Written empty, the row would open as 'not
    testable'."""
    row = _pass_ab(n, only_in={line: ("a",)})
    assert line in row["committed_tested_lines"].split("|") and line not in row["committed_matched_lines"].split("|")
    assert not row["committed_contradicted"]
    mine = both(_prepared([row], ctx=_UrCtx(), pol="positive")).iloc[0]
    core = _engine(_prepared([row], ctx=_UrCtx(), pol="positive")).iloc[0]
    assert core.split_how == mine.split_text and core.evidence_level == "4c" and core.element_opened == ""
    assert core.split_how.endswith(f"[own line: Cl{k}: own {line} line testable but not in band]")
    full = _pass_ab(n)
    r = both(_prepared([full], ctx=_UrCtx(), pol="positive")).iloc[0]
    assert r.evidence_level == "4a" and r.split_text.endswith(f"[element opened by its own line: Cl{k} (own 37Cl line "
                                                              "in band)]")


@pytest.mark.parametrize("n", ["C8H9ClO2", "C9H10Cl2O"])
def test_pass_b_a_pair_committed_on_its_plus_2_line_stays_closed_end_to_end(n):
    """End to end: a Cl pair committed on its +2 line (pass A labels its lines off that peak: '-1x37Cl', ...) stays
    closed with the anchor-shift note in engine and script, where it used to open at 4a from the shifted labels."""
    row = _pass_ab(n, shift=2.0)
    assert any(x.startswith("-1x") for x in row["committed_matched_lines"].split("|"))
    mine = both(_prepared([row], ctx=_UrCtx(), pol="positive")).iloc[0]
    core = _engine(_prepared([row], ctx=_UrCtx(), pol="positive")).iloc[0]
    assert core.split_how == mine.split_text and core.evidence_level == "4c" and core.element_opened == ""
    assert "[own line: committed peak is not the mono line (+2.00 Da from it" in core.split_how


@pytest.mark.parametrize("n", ["C8H8Br2O2", "C8H9BrO2", "C8H7Br2ClO2", "C9H10Cl2O"],
                         ids=["Br2", "Br1", "Br2Cl1", "Cl2"])
def test_a_bromine_or_chlorine_pair_committed_on_its_plus_2_line_gets_the_shared_reason_end_to_end(n):
    """End to end, on pass A + B's own output: a Br2 pair committed on its 79Br81Br line, a Br1 pair on its 81Br line,
    a Br2Cl1 pair and a Cl2 pair on their +2 lines. Each stays closed with the ONE anchor-shift reason in engine and
    script (bromine no longer has a guard of its own: no 'own M+2 line not in band (no line record)', and the shift
    is judged before the contradiction check); levels and split texts agree."""
    row = _pass_ab(n, shift=2.0)
    mine = both(_prepared([row], ctx=_UrCtx(), pol="positive")).iloc[0]
    core = _engine(_prepared([row], ctx=_UrCtx(), pol="positive")).iloc[0]
    assert core.split_how == mine.split_text and core.evidence_level == mine.evidence_level
    assert core.element_opened == "" and core.evidence_level not in ("4a", "4b")
    assert core.split_how.endswith("[own line: committed peak is not the mono line (+2.00 Da from it; its own lines "
                                   "are read off the shifted anchor)]")
    assert "no line record" not in core.split_how and "contradict" not in core.split_how


# ---------------------------------------------------------------- bromine on its own merged lines
BR2CL2 = dict(neutral_formula="C8H6Br2Cl2O2", adduct="[M+H]+", committed_matched="C,Br,Cl",
              committed_matched_lines="13C|81Br|37Cl+81Br|37Cl+2x81Br",
              committed_halo_lines="M+2:81Br:2.586:3:3:in|M+4:37Cl+81Br:2.294:3:3:in|M+6:37Cl+2x81Br:0.8047:3:3:in")


@pytest.mark.parametrize("opt", ["on", "off"])
def test_the_bromine_opening_and_its_mutants_in_engine_and_script(opt):
    """Br1, Br2 (M+4 untestable: count not verified), Br2Cl2 on its merged lines, a wrong-height M+4, a Br row with
    no merged-line record, a Br + F row and the count lines on every nominal: a Br2Cl1 ion whose M+6 is testable and
    out of band, a Br2Cl2 ion whose M+6 is untestable and a Br1Cl1 ion whose M+4 is testable and out of band. The
    engine and the script agree, option on and off."""
    rows = [dict(neutral_formula="C8H9BrO2", adduct="[M+H]+", committed_matched="C,Br",
                 committed_halo_lines="M+2:81Br:0.9728:3:3:in"),
            dict(neutral_formula="C8H8Br2O2", adduct="[M+H]+", committed_matched="C,Br",
                 committed_halo_lines="M+2:81Br:1.946:3:3:in|M+4:2x81Br:0.9463:1:1:untestable"),
            BR2CL2,
            dict(BR2CL2, neutral_formula="C9H8Br2Cl2O2",
                 committed_halo_lines="M+2:81Br:2.5:3:3:in|M+4:37Cl+81Br:2.2:0:3:out|M+6:37Cl+2x81Br:0.8:3:3:in"),
            dict(neutral_formula="C9H11BrO2", adduct="[M+H]+", committed_matched="C,Br"),
            dict(neutral_formula="C8H8BrFO2", adduct="[M+H]+", committed_matched="C,Br",
                 committed_halo_lines="M+2:81Br:0.9728:3:3:in"),
            dict(neutral_formula="C8H7Br2ClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
                 committed_halo_lines="M+2:81Br:2.27:3:3:in|M+4:2x81Br:1.6:3:3:in|M+6:37Cl+2x81Br:0.30:0:3:out"),
            dict(BR2CL2, neutral_formula="C10H10Br2Cl2O2",
                 committed_halo_lines="M+2:81Br:2.586:3:3:in|M+4:37Cl+81Br:2.294:3:3:in"
                                      "|M+6:37Cl+2x81Br:0.8:0:0:untestable"),
            dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
                 committed_halo_lines="M+2:81Br:1.29:3:3:in|M+4:37Cl+81Br:0.31:0:3:out")]
    S = _prepared(rows, ctx=_UrCtx(), pol="positive")
    S.level_options = {"br_own_line_open": opt}
    out = both(S).set_index("neutral_formula")
    if opt == "on":
        assert out.loc["C8H9BrO2", "evidence_level"] == "4a" and out.loc["C8H9BrO2", "inpass_why"] == DC.OPENED_WHY
        assert "Br count not verified (M+4 not testable)" in out.loc["C8H8Br2O2", "split_text"]
        assert out.loc["C8H6Br2Cl2O2", "evidence_level"] == "4a"
        assert out.loc["C9H8Br2Cl2O2", "would_lift"].endswith(
            "[own line: Br2Cl2: own M+4 line testable but not in band (37Cl+81Br 2.2x, in band in 0/3 files)]")
        assert out.loc["C9H11BrO2", "would_lift"].endswith("[own line: Br1: own M+2 line not in band (no line record)]")
        assert out.loc["C8H7Br2ClO2", "evidence_level"] == "4c" and out.loc["C8H7Br2ClO2", "would_lift"].endswith(
            "[own line: Br2Cl1: own M+6 line testable but not in band (37Cl+2x81Br 0.3x, in band in 0/3 files)]")
        assert out.loc["C10H10Br2Cl2O2", "evidence_level"] == "4a"
        assert ("Br2Cl2 count verified to 2 halogen atoms only (M+4 seen, M+6 not testable)"
                in out.loc["C10H10Br2Cl2O2", "split_text"])
        assert out.loc["C8H8BrClO2", "evidence_level"] == "4c" and out.loc["C8H8BrClO2", "would_lift"].endswith(
            "[own line: Br1Cl1: own M+4 line testable but not in band (37Cl+81Br 0.31x, in band in 0/3 files)]")
    else:
        assert set(out["evidence_level"]) == {"4c"}
        assert out.loc["C8H6Br2Cl2O2", "would_lift"].endswith("[own line: Br: no own-line route (chlorine only)]")
    assert out.loc["C8H8BrFO2", "evidence_level"] == "4c"


BR_SCOPE_ROWS = [dict(neutral_formula="C8H9BrO2", adduct="[M+H]+", committed_matched="C,Br",
                      committed_halo_lines="M+2:81Br:0.9728:3:3:in"),
                 dict(BR2CL2, committed_matched_lines="")]


@pytest.mark.parametrize("reagent,context", [("Ur", "uronium"), ("Ur", "easyic"), ("EasyIC", "uronium"),
                                             ("NH4_14N", "uronium"), ("NO3", "uronium"), ("Br", "easyic")])
def test_the_bromine_opening_keeps_the_own_line_scope_in_engine_and_script(reagent, context):
    """A Br1 and a Br2Cl2 row with every merged line in band: on the urea profile on uronium both open (4a); on a
    run outside the own-line scope (a profile on another's context, NH4 alone, nitrate, bromide) neither opens and
    neither gets a note, in the engine and the script alike (the script's bromine route keeps the scope gate)."""
    def prep():
        ctx = _UrCtx()
        ctx.space = SP.Space(reagent, context, [], ())
        S = _prepared(BR_SCOPE_ROWS, ctx=ctx, pol="positive")
        S.level_options = {"br_own_line_open": "on"}
        return S
    out = both(prep())
    core = _engine(prep())
    if (reagent, context) == ("Ur", "uronium"):
        assert set(out["evidence_level"]) == {"4a"}
        assert set(core["element_opened"]) == {"Br1 via own line", "Br2Cl2 via own line"}
    else:
        assert set(out["evidence_level"]) == {"4c"}
        assert set(core["element_opened"]) == {""}
        assert not any("[own line" in t or "element opened" in t for t in out["split_text"])
        assert core["split_how"].tolist() == out["split_text"].tolist()
