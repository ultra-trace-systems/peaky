"""The levels side: the VK exemption in the opened level space. Space.opened(..., vk_sets=) is a fresh copy with
its HC0 sets fixed at construction; the base space and its memo are untouched; a naled-like Br2Cl2 neutral is
pinned as the only decomposition in its opened space with vk_sets={(2, 2)} (its [M+H]+ alias is refused by the
heteroatom-type rule either way); Cl-only rows read the same decompositions with and without the exemption;
levels.context.decompositions passes Opened.vk_sets; split.row_open passes the HC0 level options."""
from types import SimpleNamespace

import pytest

from peaky.assignment.levels import hc0 as HC0
from peaky.assignment.levels import space as SP

UR_ADS = ["[M+H]+", "[M+NH4]+", "[M+(CH4N2O)H]+"]
NALED_LIKE = ("C4H7Br2Cl2O4P", "[M+(CH4N2O)H]+")               # naled-like, urea-like channel
BR2CL2 = (("Br", 2), ("Cl", 2))


def _ur():
    return SP.Space("Ur", "uronium", [], ("amine",))


def _ok(sp, n, a, ads=UR_ADS):
    counts = SP.ion_counts_of(n, a, None)
    return [(d["neutral"], d["adduct"], d["ok"], d["why"]) for d in SP.decompositions(sp, counts, n, a, ads)]


def test_t18_the_naled_like_row_is_pinned_only_with_its_hc0_set():
    sp = _ur()
    plain = sp.opened(BR2CL2, 4)
    vk = sp.opened(BR2CL2, 4, vk_sets=frozenset({(2, 2)}))
    n, a = NALED_LIKE
    d0 = {(x[0], x[1]): x for x in _ok(plain, n, a)}
    d1 = {(x[0], x[1]): x for x in _ok(vk, n, a)}
    assert not d0[(n, a)][2] and "(H+X)/C=2.75 out of (0.4, 2.6)" in d0[(n, a)][3]
    assert d1[(n, a)][2]
    assert [k for k, x in d1.items() if x[2]] == [(n, a)]                 # the only decomposition
    alias = d1[("C5H11Br2Cl2N2O5P", "[M+H]+")]
    assert not alias[2] and "heteroatom types > 3" in alias[3]
    assert "heteroatom types > 3" in d0[("C5H11Br2Cl2N2O5P", "[M+H]+")][3]


def test_t18_an_opened_copy_is_fresh_and_the_base_memo_is_unchanged():
    sp = _ur()
    n, a = NALED_LIKE
    _ok(sp, n, a)
    before = (dict(sp._ok), dict(sp._reason), sp.hc0_sets)
    vk = sp.opened(BR2CL2, 4, vk_sets=frozenset({(2, 2)}))
    _ok(vk, n, a)
    assert vk is not sp and vk.hc0_sets == frozenset({(2, 2)}) and sp.hc0_sets == frozenset()
    assert (dict(sp._ok), dict(sp._reason), sp.hc0_sets) == before
    assert sp.opened(BR2CL2, 4) is not vk                                   # vk_sets is part of the memo key
    assert sp.opened(BR2CL2, 4, vk_sets=frozenset({(2, 2)})) is vk
    assert sp.opened(BR2CL2, 4).hc0_sets == frozenset()


@pytest.mark.parametrize("n,a,els,c", [
    ("C11H17Cl2NOS", "[M+H]+", (("Cl", 2),), 11),                           # biocide-like Cl2
    ("C11H17Cl2NOS", "[M+(CH4N2O)H]+", (("Cl", 2),), 11),
    ("C4H4ClNOS", "[M+H]+", (("Cl", 1),), 4),                               # isothiazolinone-like Cl1
    ("C9H18Cl3O4P", "[M+H]+", (("Cl", 3),), 9),                              # chloroalkyl-phosphate-like Cl3
    ("C9H18Cl3O4P", "[M+(CH4N2O)H]+", (("Cl", 3),), 9),
])
def test_t18_cl_rows_read_the_same_decompositions_with_and_without_the_exemption(n, a, els, c):
    sp = _ur()
    k = dict(els)["Cl"]
    assert _ok(sp.opened(els, c), n, a) == _ok(sp.opened(els, c, vk_sets=frozenset({(0, k)})), n, a)


def test_t18_the_cl2_nitrate_line_reads_the_same_decompositions():
    sp = SP.Space("NO3_15N", "ambient-air", [], ())
    n, a = "C2H2Cl2O2", "[M+^NO3]-"
    ads = list(sp.adducts)
    els = (("Cl", 2),)
    assert _ok(sp.opened(els, 2), n, a, ads) == _ok(sp.opened(els, 2, vk_sets=frozenset({(0, 2)})), n, a, ads)


def test_context_decompositions_pass_the_opened_vk_sets():
    from peaky.assignment.levels import context as CX
    sp = _ur()
    seen = {}
    real = SP.Space.opened

    def spy(self, els, min_c, *, vk_sets=frozenset()):
        seen["vk"] = vk_sets
        return real(self, els, min_c, vk_sets=vk_sets)

    ctx = SimpleNamespace(decomp_adducts=UR_ADS)
    op = HC0.Opened(els=BR2CL2, min_c=4, text="", set_text="Br2Cl2", vk_sets=frozenset({(2, 2)}))
    n, a = NALED_LIKE
    orig_space_of, orig_opened = SP.space_of, SP.Space.opened
    try:
        SP.space_of = lambda _ctx, _n: sp
        SP.Space.opened = spy
        decs = CX.RunContext.decompositions(ctx, SP.ion_counts_of(n, a, None), n, a, opened=op)
    finally:
        SP.space_of, SP.Space.opened = orig_space_of, orig_opened
    assert seen["vk"] == frozenset({(2, 2)})
    assert [d["adduct"] for d in decs if d["ok"]] == [a]


def test_row_open_passes_the_hc0_level_options(monkeypatch):
    from peaky.assignment.levels import split as SPL
    got = {}

    def fake(T, **kw):
        got.update(kw)
        return None, "x"

    monkeypatch.setattr(HC0, "open_row", fake)
    r = SimpleNamespace(mz=100.0, mz_trace=None)
    opts = {"row_open": "on", "hc0_g6": "ignore", "hc0_routes": "on", "hc0_vk": "on", "hc0_rownull": "r_tw"}
    S = SimpleNamespace(hc0=object(), level_options=opts, ctx=SimpleNamespace(tof_axis=None))
    SPL.row_open(S, r, "C4H4ClNOS", "[M+H]+", {"Cl": 1})
    assert (got["routes"], got["vk"], got["rownull"], got["g6_mode"]) == ("on", "on", "r_tw", "ignore")
    got.clear()
    S = SimpleNamespace(hc0=object(), level_options={}, ctx=SimpleNamespace(tof_axis=None))
    SPL.row_open(S, r, "C4H4ClNOS", "[M+H]+", {"Cl": 1})
    assert (got["routes"], got["vk"], got["rownull"]) == ("off", "off", HC0.ROW_NULL_READING_DEFAULT)


def test_t18_an_opened_copy_admits_the_naled_like_row_after_the_base_memo_refused_it():
    """The opened copy keeps memos of its own: the base space reads (and memoizes) the naled-like decomposition
    first and refuses it; the copy opened with its HC0 set still admits it."""
    sp = _ur()
    n, a = NALED_LIKE
    base = {(x[0], x[1]): x for x in _ok(sp, n, a)}
    assert not base[(n, a)][2]
    vk = sp.opened(BR2CL2, 4, vk_sets=frozenset({(2, 2)}))
    opened = {(x[0], x[1]): x for x in _ok(vk, n, a)}
    assert opened[(n, a)][2], opened[(n, a)]
    again = {(x[0], x[1]): x for x in _ok(sp, n, a)}
    assert not again[(n, a)][2]                                          # and the base memo still refuses it
