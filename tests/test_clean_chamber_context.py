"""The clean-chamber context: CHO(N) only, no heteroatom family routes."""
from peaky.chem import contexts as CX


def test_clean_chamber_closes_every_heteroatom_route():
    c = CX.get_context("clean-chamber")
    assert c.label == "clean-chamber"
    assert (c.max_S, c.max_Si, c.max_P, c.max_F, c.max_Cl, c.max_Br, c.max_I) == (0, 0, 0, 0, 0, 0, 0)
    assert c.max_N == 2
    assert not {"organosulfate", "siloxane", "amine"} & set(c.pass3_families)
    assert "[M+NO3]-" in c.reagent_adducts


def test_clean_chamber_keeps_the_chamber_windows():
    a, b = CX.get_context("clean-chamber"), CX.get_context("chamber")
    assert (a.h_to_c, a.o_to_c, a.n_to_c, a.dbe_to_c) == (b.h_to_c, b.o_to_c, b.n_to_c, b.dbe_to_c)
    assert CX.get_context("precursor-chamber") is a
