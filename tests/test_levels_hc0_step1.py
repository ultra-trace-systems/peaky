"""Rule 2 (§7) -- with the level option hc0_step1=on, step 1 excludes, on OPENED rows only, every competitor left
whose ion carries a (Br, Cl) other than the row's HC0-pinned separable set (Opened.ion_hal). Isoline
(composition-less) and same-set competitors stay; the ion text says "HC0 set (<set>, route <route>) excludes N";
an unopened row and the whole table with hc0_step1=off are byte-identical. Synthetic rows (a naled-like Br2Cl2
ion on a nitrate-like profile); the opening is injected into the split."""
import pandas as pd
import pytest

from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import hc0 as HC0
from peaky.assignment.levels import space as SP
from peaky.assignment.levels import split as SPL
from peaky.chem import chemistry as C

NO3 = ["[M+NO3]-", "[M-H]-"]


class _Ctx:
    def __init__(self):
        self.space = SP.Space("NO3", "ambient-air", [], ())
        self.decomp_adducts = list(NO3)
        self.engine_channels = list(NO3)
        self.labelled = False
        self.alien = frozenset()

    def decompositions(self, counts, n, a, adducts=None, *, opened=None):
        sp = self.space if opened is None else self.space.opened(opened.els, opened.min_c, vk_sets=opened.vk_sets)
        return SP.decompositions(sp, counts, n, a, self.decomp_adducts if adducts is None else adducts)


class _NoLists:
    def hits(self, neutral):
        return []

    def mode_flag(self, *a):
        return ""

    def context(self, hits):
        return ""

    def context_source(self, hits):
        return "registry: pass-0 registry (negative)"


ROW = dict(ion="", height=1e5, n_files_obs=3, iso_veto=False, label_veto=False, lowconf=False, below=False,
           ion_only=False, tied=False, committed_contradicted=False, committed_reasons="", no_comp_info=False,
           ion_only_reading=False, lead_fact=False, committed_matched="", committed_matched_lines="",
           committed_plausible=True, n_excl_iso=0, n_competitors=0)

HAL = dict(neutral_formula="C4H7Br2Cl2O4P", adduct="[M-H]-")        # naled-like Br2Cl2
PLAIN = dict(neutral_formula="C10H16O4", adduct="[M-H]-")
#: 11 competitors whose ions carry another (Br, Cl) set
OTHER = ["C5H8Cl3NO5", "C6H9BrClNO4", "C7H12O9", "C3H4Br3NO2", "C9H9ClO7", "C2H3BrCl2O6", "C8H8Cl4O2",
         "C4H6Br2O7", "C11H14O8", "C6H4BrCl3O", "C5H2Br2Cl3O"]
SAME = "C3H4Br2Cl2N2O3"
OP = HC0.Opened(els=(("Br", 2), ("Cl", 2)), min_c=4, text="element opened", set_text="Br2Cl2",
                route="Br:SP2;Cl:SP2", ion_hal=(2, 2), via_text="Br2Cl2 via SP2")


def _prepared(rows, comps, opts):
    P = pd.DataFrame([{**ROW, "mz": C.ion_mz(r["neutral_formula"], r["adduct"]), **r} for r in rows])
    P["n_competitors"] = [sum(1 for c in comps if (c[0], c[1]) == (n, a)) for n, a in
                          zip(P["neutral_formula"], P["adduct"])]
    cm = pd.DataFrame([dict(neutral_formula=c[0], adduct=c[1], competitor=(f"{c[2]} {c[3]}" if c[2] else c[5]),
                            kind="mass" if c[2] else "isoline", ppm=0.1, status=c[4], how="", why="", window="run",
                            comp_neutral=c[2], comp_adduct=c[3]) for c in comps], columns=list(CP.COMP_COLUMNS))
    led = pd.DataFrame(dict(role="M0", neutral_formula=P["neutral_formula"], adduct=P["adduct"], method="grid",
                            height=1e5, mz=P["mz"]))
    S = DC.Prepared(name="t", P=P, comps=cm, pf={"f1": led}, ctx=_Ctx(), lists=_NoLists(), ts=None, tol_ppm=1.0,
                    pol="negative", run_classes=DC.run_classes_of(NO3), below={}, alien=frozenset(), arm=False,
                    skip_m0=frozenset(), gate=None, lead_by=None)
    S.level_options = opts
    return S


def _level(S):
    res = DC.inpass(S)
    texts = DC.inpass_texts(S, res)
    return DC.records(S, res, texts, DC.relevel(S, res))


def _comps(names=OTHER, adduct="[M-H]-", row=HAL):
    return [(row["neutral_formula"], row["adduct"], n, adduct, "left", "") for n in names]


@pytest.fixture
def opened(monkeypatch):
    real = SPL.split

    def split(S, r):
        out = real(S, r)
        if (str(r.neutral_formula), str(r.adduct)) == (HAL["neutral_formula"], HAL["adduct"]):
            out["gi"]["opened"] = OP
        return out

    monkeypatch.setattr(SPL, "split", split)


def _row(rec, row):
    return rec[(rec["neutral_formula"] == row["neutral_formula"]) & (rec["adduct"] == row["adduct"])].iloc[0]


def test_the_11_other_set_competitors_are_excluded_with_the_ion_text(opened):
    for c in OTHER:
        io = SP.ion_counts_of(c, "[M-H]-", None)
        assert (io.get("Br", 0), io.get("Cl", 0)) != (2, 2)
    r = _row(_level(_prepared([HAL], _comps(), {"hc0_step1": "on"})), HAL)
    assert r.competitors_left == ""
    assert "11 competitor(s); HC0 set (Br2Cl2, route SP2) excludes 11; none left" in r.evidence
    off = _row(_level(_prepared([HAL], _comps(), {"hc0_step1": "off"})), HAL)
    assert off.competitors_left.count("; ") == 10 and off.evidence_level == "5a"


def test_a_same_set_competitor_and_an_isoline_stay(opened):
    comps = _comps(OTHER[:3] + [SAME]) + [(HAL["neutral_formula"], HAL["adduct"], "", "", "left", "isoline X")]
    r = _row(_level(_prepared([HAL], comps, {"hc0_step1": "on"})), HAL)
    assert r.competitors_left == f"{SAME} [M-H]-; isoline X"
    assert "HC0 set (Br2Cl2, route SP2) excludes 3; 2 left" in r.evidence
    assert r.evidence_level == "5a"


def test_an_unopened_row_is_byte_identical(opened):
    comps = _comps() + _comps(OTHER, row=PLAIN)
    on = _row(_level(_prepared([HAL, PLAIN], comps, {"hc0_step1": "on"})), PLAIN)
    off = _row(_level(_prepared([HAL, PLAIN], comps, {"hc0_step1": "off"})), PLAIN)
    assert on.to_dict() == off.to_dict()
    assert on.competitors_left.count("; ") == 10


def test_hc0_step1_off_is_byte_identical(opened):
    comps = _comps() + _comps(OTHER, row=PLAIN)
    a = _level(_prepared([HAL, PLAIN], comps, {"hc0_step1": "off"}))
    b = _level(_prepared([HAL, PLAIN], comps, {}))
    pd.testing.assert_frame_equal(a, b)
    assert "HC0 set" not in " ".join(a["evidence"])


def test_an_opened_row_without_a_separable_set_excludes_nothing(monkeypatch):
    real = SPL.split
    op = HC0.Opened(els=(("Br", 2), ("Cl", 2)), min_c=4, text="", set_text="Br2Cl2", ion_hal=())

    def split(S, r):
        out = real(S, r)
        out["gi"]["opened"] = op
        return out

    monkeypatch.setattr(SPL, "split", split)
    r = _row(_level(_prepared([HAL], _comps(), {"hc0_step1": "on"})), HAL)
    assert r.competitors_left.count("; ") == 10 and "HC0 set" not in r.evidence


def test_element_opened_reads_the_route_text_and_the_v2_set_text(monkeypatch, opened):
    r = _row(_level(_prepared([HAL], [], {})), HAL)
    assert r.element_opened == "Br2Cl2 via SP2"
    real = SPL.split
    op2 = HC0.Opened(els=(("Br", 2), ("Cl", 2)), min_c=4, text="", set_text="Br2Cl2")

    def split(S, r_):
        out = real(S, r_)
        out["gi"]["opened"] = op2
        return out

    monkeypatch.setattr(SPL, "split", split)
    r = _row(_level(_prepared([HAL], [], {})), HAL)
    assert r.element_opened == "Br2Cl2"
