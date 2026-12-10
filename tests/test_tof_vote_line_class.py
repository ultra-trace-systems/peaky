"""The merge vote's TOF heavy-line class (assign_batch._tof_line_classes): on a TOF
batch an ion's class 1 (an in-band 37Cl / 81Br line) counts only when replicated
across files, and the reagent halogen's own line does not separate two readings that
both carry the reagent halogen -- it is pooled over the cluster and credits every
reagent-carrying ion alike, or none. Class 2 is unchanged; an Orbitrap / unknown
batch (tof=False, the default) votes on the per-reading class as before. Synthetic
per-file frames shaped on a field bromide TOF's and a field nitrate TOF's clusters."""
from __future__ import annotations

import pandas as pd

from peaky.batch import assign_batch as AB

_COLS = ["mz", "neutral_formula", "adduct", "tier", "ion_score", "vote_class"]


def _files(prefix, n, mz, nf, ad, *, lined=0, cls_val=1, tier="Candidate", score=0.8, start=0):
    """{src: frame} of `n` files reading (nf, ad) near `mz`; the first `lined` of them
    at class `cls_val`, the rest at class 0."""
    return {f"{prefix}{start + i:02d}": pd.DataFrame(
        [(mz + 1e-4 * i, nf, ad, tier, score, cls_val if i < lined else 0)], columns=_COLS)
        for i in range(n)}


def _winner(per_file, **kw):
    m, _ = AB.align(per_file, tol_ppm=40.0, **kw)
    assert len(m) == 1, m
    return m.iloc[0]["neutral_formula"], m.iloc[0]["adduct"]


def _br_376():
    """A 376.04 bromide cluster: C14H19NO6 [M+Br]- in 8 files (lined in 1) plus its
    same-ion covalent reading C14H20BrNO6 [M-H]- in a 9th; C11H23NO6S [M+Br]- in 6
    files (lined in 5). Both lines are the reagent's 81Br."""
    return {**_files("a", 8, 376.0410, "C14H19NO6", "[M+Br]-", lined=1),
            **_files("b", 1, 376.0394, "C14H20BrNO6", "[M-H]-"),
            **_files("c", 6, 376.0430, "C11H23NO6S", "[M+Br]-", lined=5)}


def test_reagent_line_is_pooled_so_the_count_decides():
    assert _winner(_br_376(), tof=True, halogen="Br") == ("C14H19NO6", "[M+Br]-")


def test_replication_without_pooling_loses_the_376_line():
    """Regression: replication alone (no reagent halogen known) keeps the 5-file line
    of one [M+Br]- reading and drops the 1-file line of the other, so the 6-file
    reading wins a cluster the 9-file reading holds."""
    assert _winner(_br_376(), tof=True, halogen=None) == ("C11H23NO6S", "[M+Br]-")
    cls = AB._tof_line_classes(_gg(_br_376()), None)
    assert cls.to_dict() == {"C11H23BrNO6S-": 1, "C14H19BrNO6-": 0}
    assert AB._tof_line_classes(_gg(_br_376()), "Br").to_dict() == {"C11H23BrNO6S-": 1, "C14H19BrNO6-": 1}


def _gg(per_file):
    """The vote's per-reading frame for one cluster (what align hands _vote)."""
    rows = []
    for src, df in per_file.items():
        d = df.copy()
        d["src"] = src
        rows.append(d)
    g = pd.concat(rows, ignore_index=True)
    g["_nf"], g["_ad"] = g["neutral_formula"], g["adduct"]
    g["_ion"] = [AB._ion_key(a, b) for a, b in zip(g["_nf"], g["_ad"])]
    g["_cls"] = g["vote_class"].astype(int)
    return g


def test_a_single_file_reagent_line_does_not_outrank_the_count():
    """A 224.98 bromide cluster: C9H10Si [M+Br]- in 4 files, lined in one, against
    C6H10O4 [M+Br]- in 6 files plus its covalent same-ion reading in a 7th. The
    per-reading vote let the one line decide; on a TOF it does not."""
    pf = {**_files("s", 4, 224.9738, "C9H10Si", "[M+Br]-", lined=1, tier="Assigned"),
          **_files("o", 6, 224.9770, "C6H10O4", "[M+Br]-"),
          **_files("x", 1, 224.9766, "C6H11BrO4", "[M-H]-")}
    assert _winner(pf) == ("C9H10Si", "[M+Br]-")                     # Orbitrap / unknown: as before
    assert _winner(pf, tof=True, halogen="Br") == ("C6H10O4", "[M+Br]-")


def test_a_neutral_halogen_line_needs_replication():
    """A 281.07 nitrate cluster: C11H20Cl2N2S [M-H]- lined (37Cl) in 1 of 27 files
    against C8H13NO6 [M+NO3]- in 14 files and C17H14O2S [M-H]- in 11."""
    def pf(lined):
        return {**_files("c", 2, 281.0650, "C11H20Cl2N2S", "[M-H]-", lined=lined),
                **_files("n", 14, 281.0662, "C8H13NO6", "[M+NO3]-"),
                **_files("s", 11, 281.0668, "C17H14O2S", "[M-H]-")}
    assert _winner(pf(1)) == ("C11H20Cl2N2S", "[M-H]-")
    assert _winner(pf(1), tof=True, halogen=None) == ("C8H13NO6", "[M+NO3]-")
    # lined in two files: replicated, the evidence keeps outranking the count
    assert _winner(pf(2), tof=True, halogen=None) == ("C11H20Cl2N2S", "[M-H]-")
    # a bromide batch's pooled reagent line never credits a neutral-only halogen
    br = {**pf(1), **_files("r", 3, 281.0655, "C5H8O2", "[M+Br]-", lined=3)}
    cls = AB._tof_line_classes(_gg(br), "Br")
    assert cls[AB._ion_key("C11H20Cl2N2S", "[M-H]-")] == 0 and cls[AB._ion_key("C5H8O2", "[M+Br]-")] == 1


def test_pooled_reagent_line_credits_every_reagent_ion_alike():
    """A replicated 81Br line on one [M+Br]- reading credits a dibromo reading of the
    same peak too (both carry the reagent halogen), so the count decides between
    them -- and both outrank a halogen-free reading carried by more files."""
    pf = {**_files("a", 3, 300.0000, "C10H16O5", "[M+Br]-", lined=2),
          **_files("b", 4, 300.0010, "C6H11BrO4", "[M+Br]-"),
          **_files("c", 6, 300.0020, "C12H20O9S", "[M-H]-")}
    assert _winner(pf, tof=True, halogen="Br") == ("C6H11BrO4", "[M+Br]-")
    assert _winner(pf) == ("C10H16O5", "[M+Br]-")


def test_a_reagent_ion_naming_another_heavy_element_keeps_its_line_its_own():
    """A chlorinated neutral's [M+Br]- reading cannot say whether its line was 37Cl or
    81Br: its class-1 files count as its own line (replication needed), never toward
    the reagent pool -- but a replicated pool still credits it as a reagent ion."""
    one = {**_files("a", 4, 310.0, "C7H7ClO4", "[M+Br]-", lined=1),
           **_files("b", 5, 310.001, "C9H12O6", "[M+Br]-")}
    cls = AB._tof_line_classes(_gg(one), "Br")
    assert cls[AB._ion_key("C7H7ClO4", "[M+Br]-")] == 0 and cls[AB._ion_key("C9H12O6", "[M+Br]-")] == 0
    two = {**one, **_files("c", 2, 310.002, "C8H10O5", "[M+Br]-", lined=2)}
    cls = AB._tof_line_classes(_gg(two), "Br")
    assert set(cls.to_dict().values()) == {1}


def test_class_two_is_unchanged_on_a_tof():
    """A single-file curated / corroborated reading (class 2) still outranks a
    14-file unconfirmed one: the replication rule is the heavy line's alone."""
    pf = {**_files("k", 1, 250.0, "C9H14O4", "[M+NO3]-", lined=1, cls_val=2),
          **_files("m", 14, 250.001, "C12H15NO3Si", "[M-H]-")}
    assert _winner(pf, tof=True, halogen=None) == ("C9H14O4", "[M+NO3]-")


def test_small_clusters_keep_their_evidence_ordering():
    """In a 2-file cluster a lined reading in one file against an unlined reading in
    the other is still decided by the line (the floor is never more than the files
    that could have disagreed)."""
    assert AB._tof_line_min_files(1) == 1 and AB._tof_line_min_files(2) == 1
    assert AB._tof_line_min_files(3) == 2 and AB._tof_line_min_files(27) == 2
    pf = {**_files("a", 1, 200.0, "C5H9ClO3", "[M-H]-", lined=1, score=0.7),
          **_files("b", 1, 200.0005, "C8H11NO2", "[M-H]-", score=0.99)}
    assert _winner(pf, tof=True, halogen=None) == ("C5H9ClO3", "[M-H]-")


def test_the_pool_never_lifts_an_aromatic_heteroatom_reading():
    """_vote holds an aromatic-heteroatom dimer-mass reading at class 0 whatever its
    line; a replicated reagent pool must not hand it class 1 back, or it out-counts
    the reading whose line it was against a non-reagent reading of the same peak."""
    pf = {**_files("a", 2, 400.0, "C10H16O5", "[M+Br]-", lined=2),
          **_files("r", 3, 400.001, "C24H16N2O2", "[M+Br]-"),
          **_files("n", 6, 400.002, "C15H24O8S", "[M-H]-")}
    cls = AB._tof_line_classes(_gg(pf), "Br")
    assert cls[AB._ion_key("C24H16N2O2", "[M+Br]-")] == 0
    assert cls[AB._ion_key("C10H16O5", "[M+Br]-")] == 1
    assert _winner(pf, tof=True, halogen="Br") == ("C10H16O5", "[M+Br]-")


def test_the_vote_rules_follow_the_batch_class():
    """The run-level gate (`_vote_class_rules`, what run() hands align): the batch's
    resolved class decides. An Orbitrap-class batch -- declared, or read from an
    Orbitrap-class width model with no declared class -- gets (False, None) and votes
    on the per-reading class as before; a TOF gets the rules and the reagent halogen."""
    from peaky.chem.resolution import Resolution
    orbi_rp, tof_rp = Resolution.coerce(120_000), Resolution.coerce(9_000)
    br = ["[M+Br]-", "[M-H]-"]
    assert AB._vote_class_rules(orbi_rp, "orbitrap", br) == (False, None)
    assert AB._vote_class_rules(tof_rp, "orbitrap", br) == (False, None)   # declared class wins
    assert AB._vote_class_rules(orbi_rp, None, br) == (False, None)        # unknown: the width model's
    assert AB._vote_class_rules(orbi_rp, "tof", br) == (True, "Br")
    assert AB._vote_class_rules(tof_rp, None, ["[M+NO3]-", "[M-H]-"]) == (True, None)
    # run() reads the gate from this helper, not from a copy of its expression
    import inspect
    src = inspect.getsource(AB.run)
    assert "_vote_class_rules(rp, cfg.instrument_class, prof.adducts)" in src
    assert "tof=_vote_tof, halogen=_vote_halogen" in src


def test_tof_false_votes_on_the_per_reading_class():
    """With the rules off (what an Orbitrap or unknown-class batch gets), a single
    lined file still decides the 224.98-shaped cluster, as before -- whatever halogen
    is passed -- while the TOF rules hand it to the count."""
    pf = {**_files("s", 4, 224.9738, "C9H10Si", "[M+Br]-", lined=1, tier="Assigned"),
          **_files("o", 6, 224.9770, "C6H10O4", "[M+Br]-")}
    assert _winner(pf, tof=False, halogen="Br") == ("C9H10Si", "[M+Br]-")
    assert _winner(pf, tof=True, halogen="Br") == ("C6H10O4", "[M+Br]-")
