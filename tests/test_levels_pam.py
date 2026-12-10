"""The evidence scale under the PAm profile (protonated n-propylamine, positive, provisional): the level layer's own
reagent tables (levels.decide / split / routes), keyed by the PROFILE, and the declared chemistry rule for an N-free
[M+H]+ reading (an N-free neutral cannot take a proton from propylaminium: its split stays open, 4c). Every PAm rule
has its mutant on the uronium profile, where nothing moves. Synthetic, offline."""
import numpy as np
import pandas as pd
import pytest

from peaky.assignment import cleanup as CU
from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import routes as RT
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import space as SP
from peaky.assignment.levels import split as SPL
from peaky.chem import chemistry as C
from peaky.chem import reference_ions as RI

CL = "[M+C3H7NH3]+"
PAM = ["[M+H]+", CL]
UR = ["[M+H]+", "[M+(CH4N2O)H]+"]


class _Ctx:
    """The slice of a RunContext the decision reads, on a positive profile."""

    def __init__(self, profile="PAm", context="aminium", channels=PAM):
        self.space = SP.Space(profile, context, [], ())
        self.decomp_adducts = list(channels)
        self.engine_channels = list(channels)
        self.labelled = False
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
        return "registry: pass-0 registry (positive)"


ROW = dict(ion="", height=1e5, n_files_obs=3, iso_veto=False, label_veto=False, lowconf=False, below=False,
           ion_only=False, tied=False, committed_contradicted=False, committed_reasons="", no_comp_info=False,
           ion_only_reading=False, lead_fact=False, committed_matched="", committed_matched_lines="",
           committed_plausible=True, n_excl_iso=0, n_competitors=0)


def _prepared(rows, *, profile="PAm"):
    ctx = _Ctx() if profile == "PAm" else _Ctx("Ur", "uronium", UR)
    P = pd.DataFrame([{**ROW, "mz": C.ion_mz(r["neutral_formula"], r["adduct"]), **r} for r in rows])
    cm = pd.DataFrame(columns=list(CP.COMP_COLUMNS))
    led = pd.DataFrame(dict(role="M0", neutral_formula=P["neutral_formula"], adduct=P["adduct"], method="grid",
                            height=1e5, mz=P["mz"]))
    return DC.Prepared(name="t", P=P, comps=cm, pf={"f1": led}, ctx=ctx, lists=_NoLists(), ts=None, tol_ppm=1.0,
                       pol="positive", run_classes=DC.run_classes_of(ctx.engine_channels), below={},
                       alien=frozenset(), arm=False, skip_m0=frozenset(), gate=None, lead_by={})


def _level(rows, **kw):
    S = _prepared(rows, **kw)
    res = DC.inpass(S, None)
    texts = DC.inpass_texts(S, res)
    lv = DC.relevel(S, res)
    rec = DC.records(S, res, texts, lv)
    rec["claim"] = rec["evidence_level"].map(SC.claim_class)
    return rec


def _one(row, **kw):
    return _level([row], **kw).iloc[0]


# --------------------------------------------------------------------------- the profile key
def test_the_level_layer_reads_the_profile_off_the_run_s_space():
    assert DC.profile_of(_prepared([dict(neutral_formula="C3H9N", adduct="[M+H]+")])) == "PAm"
    assert DC.profile_of(_prepared([dict(neutral_formula="CH4N2O", adduct="[M+H]+")], profile="Ur")) == "Ur"


# --------------------------------------------------------------------------- 1. the PAm reagent bucket
@pytest.mark.parametrize("n,a,want", [
    ("C3H9N", "[M+H]+", "propylamine"),                     # C3H10N+, the reagent ion
    ("C6H18N2", "[M+H]+", "2 propylamine"),                 # (C3H9N)2H+ read as one neutral
    ("C3H9N", CL, "propylamine"),                           # (C3H9N)2H+ read on the cluster
    ("C6H18N2", CL, "2 propylamine"),                       # (C3H9N)3H+
    ("H2O", CL, "H2O"),                                     # C3H9N.H2O.H+ (water alone only on the cluster)
    ("C3H11NO", "[M+H]+", "propylamine + H2O"),             # ... the same ion read as one neutral
    ("C3H8N2O", CL, "reference ion C6H18N3O+ (C3H8N2O . C3H10N+)"),
    ("C6H17N3O", "[M+H]+", "reference ion C6H18N3O+ (C3H8N2O . C3H10N+)"),   # the same ion, read as a 4b
    ("C3H4", "[M+H]+", "reference ion C3H5+ (reagent hydrocarbon cation)"),
    ("C3H6", "[M+H]+", "reference ion C3H7+ (reagent hydrocarbon cation)"),
    ("C6H15N", "[M+H]+", "reference ion C6H16N+ (dipropylamine H+)"),
    ("C3H6", CL, "reference ion C6H16N+ (dipropylamine H+)"),            # dipropylamine H+ read on the cluster
    ("H2O", "[M+H]+", ""),                                  # H3O+: water alone, not on the cluster
    ("CH4N2O", "[M+H]+", ""),                               # urea is no PAm reagent
    ("NH3", "[M+H]+", ""),
    ("C3H4", CL, ""),                                       # C6H14N+: no reference ion
    ("C10H16O", "[M+H]+", ""),
    ("C3H9N", "[M+NH4]+", ""),                              # not a PAm reagent adduct
])
def test_pam_reagent_identity(n, a, want):
    assert DC.reagent_identity(n, a, "positive", "PAm") == want


def test_every_shipped_pam_reference_ion_is_in_the_reagent_bucket():
    for n, ch in zip(RI.propylamine()["neutral"], RI.propylamine()["channel"]):
        assert DC.reagent_identity(n, ch, "positive", "PAm"), (n, ch)


@pytest.mark.parametrize("n,a,want", [("CH6N2O2", "[M+H]+", "urea + H2O"), ("C3H9N", "[M+H]+", ""),
                                      ("C3H8N2O", CL, ""), ("NH3", "[M+H]+", "NH3")])
def test_mutant_off_pam_the_urea_tables_stand(n, a, want):
    assert DC.reagent_identity(n, a, "positive") == want
    assert DC.reagent_identity(n, a, "positive", "Ur") == want


def test_the_reagent_cluster_reads_the_reagent_bucket_not_a_neutral():
    for n, a in (("C6H17N3O", "[M+H]+"), ("C3H8N2O", CL)):
        r = _one(dict(neutral_formula=n, adduct=a))
        assert r.evidence_level == "reagent" and r.claim == "reagent", (n, a)
        assert r.evidence.startswith("reagent bucket · reagent identity (reference ion C6H18N3O+")
    # the mutant: on the uronium profile the same row is levelled as a neutral
    assert _one(dict(neutral_formula="C6H17N3O", adduct="[M+H]+"), profile="Ur").evidence_level != "reagent"


def test_the_cluster_isobar_is_the_propylamine_one_on_pam_only():
    d = dict(adduct="[M+H]+")
    assert SPL.reagent_isobar("positive", CL, d, "PAm") == "propylamine"
    assert SPL.reagent_isobar("positive", CL, d) == ""                    # off PAm: no propylamine molecule
    assert SPL.reagent_isobar("positive", "[M+(CH4N2O)H]+", d) == "urea"
    assert SPL.reagent_isobar("positive", "[M+(CH4N2O)H]+", d, "PAm") == ""


def test_the_cluster_split_stays_open_on_pam():
    """X [M+C3H7NH3]+ and X+C3H9N [M+H]+ are the same ion: nothing pins the split."""
    r = _one(dict(neutral_formula="C8H12O4", adduct=CL))
    assert not r.split_pinned and r.evidence_level == "4c"
    assert "C11H21NO4 [M+H]+" in r.split_how


# --------------------------------------------------------------------------- the PAm wording
def test_the_amine_gate_names_the_propylaminium_parents_on_pam():
    merged = pd.DataFrame(dict(neutral_formula=["C9H20N2O"], adduct=["[M+H]+"]))
    g = SPL.AmineGate(merged, None, set(), scan=(30.0, 400.0), profile="PAm")
    assert g.parent_adducts == ("[M+H]+", CL)
    a = g.nh4_admissibility("C9H17NO")
    assert not a["ok"] and a["why"].startswith("no propylaminium adduct ion of Y present (merged + per-file ledgers): "
                                               "[M+H]+ m/z 156.14 in scan, absent, propylaminium cluster m/z 215.21")
    # the propylaminium cluster of C6H11NO is the C9H20N2O [M+H]+ ion: present under another reading
    b = g.nh4_admissibility("C6H11NO")
    assert b["ok"] and b["present"] == [CL] and not b["own_name"]
    assert b["why"].startswith("propylaminium adduct ion present: propylaminium cluster m/z 173.1648 as C9H20N2O [M+H]+ (merged)")
    assert "urea" not in a["why"] + b["why"] and "uronium" not in a["why"] + b["why"]
    # the mutant: the uronium gate as before
    u = SPL.AmineGate(merged, None, set(), scan=(30.0, 400.0))
    assert u.parent_adducts == SPL.URONIUM_PARENTS
    assert u.nh4_admissibility("C9H17NO")["why"].startswith("no uronium adduct ion of Y present")
    assert u.nh4_admissibility("C8H16")["present"] == ["[M+(CH4N2O)H]+"]


def test_the_covariation_verdict_tracks_the_parents_it_is_given():
    merged = pd.DataFrame(dict(neutral_formula=["C6H11NO"], adduct=[CL]))
    assert CU._covariation_verdict(merged, None, 0.6, 0.2, 12)("C6H11NO")[0] == "presence-reread"
    v = CU._covariation_verdict(merged, None, 0.6, 0.2, 12, parents=("[M+H]+", CL))
    assert v("C6H11NO")[0] == "presence-keep"


def test_the_pam_tag_prints_no_uronium_word():
    tag = DC.adm_other_tag([("C6H11NO", dict(why="propylaminium adduct ion present: propylaminium cluster m/z "
                                                 "173.16 as C9H20N2O [M+H]+"))], "propylaminium")
    assert tag == ("NH4 reading admissible (NH4 admissibility rule): Y's propylaminium adduct ion is present under "
                   "another reading: C6H11NO -- propylaminium cluster m/z 173.16 as C9H20N2O [M+H]+")
    assert DC.adm_other_tag([("Y", dict(why="uronium adduct ion present: x"))], "uronium") == \
        "NH4 reading admissible (NH4 admissibility rule): Y's uronium adduct ion is present under another reading: Y -- x"


def test_the_cluster_route_has_its_name():
    assert RT.route_class(CL) == "propylaminium cluster"
    assert RT.route_label("protonation", "propylaminium cluster") == "protonated + propylaminium cluster"
    assert RT.route_label("protonation", "urea cluster") == "protonated + urea cluster"
    assert DC.run_classes_of(PAM) == {"protonation", "propylaminium cluster"}
    assert RT.br_route("positive", {"protonation", "propylaminium cluster"}) == ("protonation", "propylaminium cluster")
    assert RT.br_route("positive", {"protonation", "urea cluster"}) == ("protonation", "urea cluster")
    assert RT.br_route("negative", {"deprotonation", "nitrate cluster"}) == ("deprotonation", "nitrate cluster")


# --------------------------------------------------------------------------- 2. the declared chemistry rule
NFREE_WHY = "split open: an N-free neutral cannot take a proton from propylaminium"


def test_an_n_free_m_h_on_pam_keeps_its_split_open_and_reads_4c():
    r = _one(dict(neutral_formula="C10H16O", adduct="[M+H]+"))
    assert r.evidence_level == "4c" and r.claim == "ion" and not r.split_pinned
    assert r.ion_only_why == NFREE_WHY
    assert r.split_how == SPL.PAM_NFREE_HOW
    assert r.would_lift == "split not pinned: " + SPL.PAM_NFREE_HOW


def test_mutant_the_rule_is_pam_only_and_m_h_only_and_n_free_only():
    # off PAm (uronium): the same N-free [M+H]+ is the only decomposition, pinned, 4b
    u = _one(dict(neutral_formula="C10H16O", adduct="[M+H]+"), profile="Ur")
    assert u.ion_only_why != NFREE_WHY and SPL.PAM_NFREE_HOW not in str(u.split_how)
    # an N-carrying [M+H]+ on PAm: the rule does not apply
    n = _one(dict(neutral_formula="C5H13N", adduct="[M+H]+"))
    assert n.ion_only_why != NFREE_WHY and SPL.PAM_NFREE_HOW not in str(n.split_how)
    # an N-free neutral on the cluster: the rule does not apply (the cluster's own split decides)
    c = _one(dict(neutral_formula="C10H16O", adduct=CL))
    assert c.ion_only_why != NFREE_WHY and SPL.PAM_NFREE_HOW not in str(c.split_how)


def test_the_rule_never_lifts_a_rejected_or_contested_pair():
    r = _one(dict(neutral_formula="C10H16O", adduct="[M+H]+", iso_veto=True))
    assert r.evidence_level == "5b"
    # and the reagent bucket comes first: C3H6 [M+H]+ (N-free) is the reagent's hydrocarbon cation
    assert _one(dict(neutral_formula="C3H6", adduct="[M+H]+")).evidence_level == "reagent"


def test_the_rule_s_text_says_it_is_declared_without_a_truth_set():
    assert "declared" in SPL.PAM_NFREE_RULE and "no PAm truth set" in SPL.PAM_NFREE_RULE
    assert np.isfinite(C.ion_mz("C10H16O", "[M+H]+"))
