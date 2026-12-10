"""Two TOF rules: the merge vote's class on a TOF-class source reads only what a TOF resolves
(evidence.vote_classes: a curated identity, the --corroborate source, an in-band 37Cl / 81Br line -- never a 13C /
34S line, a ladder anchor, a second channel or the acid branch found in one file), and a bromide TOF batch that
carries the nitrate reagent over records it (batch.tofaxis.carryover) so the evidence levels count [M+NO3]- among an
ion's mass competitors (levels.context.build_run_context). Synthetic, offline."""
import json

import numpy as np
import pandas as pd

from peaky.assignment import evidence as EV
from peaky.assignment.levels import context as CX
from peaky.batch import assign_batch as AB
from peaky.batch import tofaxis as TA
from peaky.chem import reference_ions as RI
from tests.test_evidence import child, ledger, m0
from tests.test_levels_tof import AXIS, ORBI, TOF, _file, _summary
from tests.test_massqc import _batch


def _vote(rows, **kw) -> dict:
    led = ledger(rows)
    cls = EV.vote_classes(led, **kw)
    m = led.loc[cls.index]
    return dict(zip(zip(m.neutral_formula, m.adduct), cls))


# --------------------------------------------------------------------------- the TOF vote
def test_a_13c_line_an_anchor_and_the_acid_branch_give_a_tof_reading_no_class():
    k = ("C14H10O3S", "[M-H]-")
    iso = [m0("p", "C14H10O3S", ion="C14H9O3S", height=1000.0), child("c", "p", "13C+1", 160.0)]
    assert _vote(iso)[k] == 1 and _vote(iso, resolution=TOF)[k] == 0        # class-less / TOF
    anchor = [m0("p", "C9H14O4", series_unit="CH2")]
    assert _vote(anchor)[("C9H14O4", "[M-H]-")] == 1
    assert _vote(anchor, resolution=TOF)[("C9H14O4", "[M-H]-")] == 0
    branch = [m0("p", "C9H14O4"), m0("q", "C9H14O4", adduct="[M+NO3]-")]
    assert _vote(branch)[("C9H14O4", "[M-H]-")] == 2                         # 3b: the same neutral bare and clustered
    assert set(_vote(branch, resolution=TOF).values()) == {0}
    assert _vote(iso, resolution=ORBI)[k] == 1                               # an Orbitrap's vote is unchanged


def test_a_curated_identity_the_cross_source_and_a_heavy_line_keep_their_class_on_a_tof():
    known = [m0("p", "C2HF3O2", method="known:perfluoroacid")]
    assert _vote(known, resolution=TOF)[("C2HF3O2", "[M-H]-")] == 2
    bare = [m0("p", "C10H16O4", ion="C10H15O4", height=1000.0)]
    assert _vote(bare, resolution=TOF, cross={"C10H16O4"})[("C10H16O4", "[M-H]-")] == 2
    sat = [m0("p", "C8H14O2", adduct="[M+Br]-", ion="C8H14O2Br"), child("c", "p", "81Br+1", 950.0),
           m0("q", "C9H16O2", adduct="[M+Br]-", ion="C9H16O2Br")]
    v = _vote(sat, resolution=TOF)
    assert v[("C8H14O2", "[M+Br]-")] == 1 and v[("C9H16O2", "[M+Br]-")] == 0  # the reagent's 81Br satellite pins it
    own = [m0("p", "C8H13BrO2", adduct="[M+NO3]-", ion="C8H13BrNO5-", mz=281.9983),
           child("c", "p", "81Br", 950.0, mz=281.9983 + 1.9979535)]
    assert _vote(own, resolution=TOF)[("C8H13BrO2", "[M+NO3]-")] == 1


def test_a_refuted_tof_reading_is_class_0_whatever_it_holds():
    assert EV._tof_vote_class_of("5b", "corroborated", "Br") == 0
    assert EV._tof_vote_class_of(None, "", "Br") == 0
    assert EV._tof_vote_class_of("3a", "", "") == 2 and EV._tof_vote_class_of("4b", "iso", "C") == 0
    assert EV._tof_vote_class_of("4d", "iso|reagent_only_iso", "Br") == 1
    assert EV._tof_vote_class_of("3b", "chan2|branch", "C|S") == 0


def test_a_tof_source_offers_the_cross_set_only_what_its_own_tof_vote_counts():
    src = ledger([m0("a", "C10H16O4", ion="C10H15O4", height=1000.0), child("a1", "a", "13C+1", 107.0),
                  m0("b", "C8HF15O2", method="known:perfluoroacid")])
    assert EV._source_neutrals({"s": src}) == {"C10H16O4", "C8HF15O2"}
    assert EV._source_neutrals({"s": src}, resolution=TOF) == {"C8HF15O2"}


# --------------------------------------------------------------------------- the carried-over reagent
def _probe(n_clusters=4, occ=1.0, reagent_ion=True):
    rows = [dict(neutral="HBr", channel="[M-H]-", source="reagent", found=True, occurrence=1.0, tof_axis_use="")]
    if reagent_ion:
        rows.append(dict(neutral="HNO3", channel="[M-H]-", source=TA.CARRY_SOURCE, found=True, occurrence=occ,
                         tof_axis_use="bright (> 100x the median): reagent-like"))
    rows.append(dict(neutral="HNO3", channel="[M+NO3]-", source=TA.CARRY_SOURCE, found=True, occurrence=1.0,
                     tof_axis_use=""))                                       # the reagent's own cluster: not counted
    for i, n in enumerate(["C2H2O4", "C3H4O4", "C4H6O4", "C5H8O4", "C7H12O4"][:n_clusters]):
        rows.append(dict(neutral=n, channel="[M+NO3]-", source=TA.CARRY_SOURCE, found=True, occurrence=0.95,
                         tof_axis_use=""))
    rows.append(dict(neutral="C10H14O6", channel="[M+NO3]-", source=TA.CARRY_SOURCE, found=False, occurrence=0.0,
                     tof_axis_use="not found"))
    return pd.DataFrame(rows)


def test_a_bromide_batch_carries_nitrate_over_on_its_reagent_ion_and_three_located_clusters():
    co = TA.carryover(_probe(), "Br")
    assert {k: v for k, v in co.items() if k != "readings"} == dict(
        reagent="NO3", adduct="[M+NO3]-", occurrence=1.0, n_clusters=4, clusters=["C2H2O4", "C3H4O4", "C4H6O4", "C5H8O4"])
    assert [r[:2] for r in co["readings"]] == [[n, "[M+NO3]-"] for n in co["clusters"]]
    assert TA.carryover(_probe(n_clusters=3), "Br")["n_clusters"] == 3
    assert TA.carryover(_probe(n_clusters=2), "Br") is None                 # two clusters: not enough
    assert TA.carryover(_probe(occ=0.5), "Br") is None                      # NO3- in half the spectra
    assert TA.carryover(_probe(reagent_ion=False), "Br") is None
    assert TA.carryover(_probe(), "NO3") is None                            # nothing is probed on a nitrate batch
    assert TA.carryover(None, "Br") is None and TA.carryover(_probe().drop(columns="source"), "Br") is None


def test_the_carried_over_reagent_is_recorded_with_the_axis_and_survives_its_application():
    refs = pd.concat([RI.get("Br"), RI.get("NO3")], ignore_index=True).drop_duplicates("mz")
    ts = _batch(np.random.default_rng(6), refs, offset=lambda mz: 1.5, sigma=0.8)
    out, info, _ = AB.measure_axis(ts, "Br", "tof", log=lambda *a, **k: None)
    rec = info["tof_axis"]
    assert info["applied"] and "applied" in rec
    assert rec["carryover"]["adduct"] == "[M+NO3]-" and rec["carryover"]["n_clusters"] >= TA.CARRY_MIN_CLUSTERS
    assert AB._levels_mass_axis(info)["tof_axis"]["carryover"] == rec["carryover"]
    info.pop("_tof_axis_table")
    json.dumps(info, default=str)
    nts = _batch(np.random.default_rng(6), RI.get("Br"), offset=lambda mz: 1.5, sigma=0.8)
    _, ninfo, _ = AB.measure_axis(nts, "Br", "tof", log=lambda *a, **k: None)
    assert "carryover" not in ninfo["tof_axis"]                             # no nitrate in the spectra: none recorded


def _br_summary(resolution, carry=True):
    s = _summary(resolution)
    s["reagent"] = "Br"
    if carry:
        s["mass_axis"]["tof_axis"]["carryover"] = dict(reagent="NO3", adduct="[M+NO3]-", occurrence=1.0,
                                                       n_clusters=4, clusters=["C2H2O4"])
    return s


def test_the_carried_over_cluster_channel_is_an_enumeration_competitor_only():
    led = _file([("C10H16O6", "[M+Br]-")])
    s = _br_summary(TOF)
    ctx = CX.build_run_context(s, {"f1": led}, CX.run_windows(s, {"f1": led}), nmin=1)
    assert "[M+NO3]-" in ctx.channels and ctx.carryover["reagent"] == "NO3"
    assert "[M+NO3]-" not in ctx.engine_channels                           # never an engine channel ...
    assert "[M+NO3]-" not in ctx.decomp_adducts                            # ... nor a decomposition of the ion
    s0 = _br_summary(TOF, carry=False)
    ctx0 = CX.build_run_context(s0, {"f1": led}, CX.run_windows(s0, {"f1": led}), nmin=1)
    assert "[M+NO3]-" not in ctx0.channels and ctx0.carryover is None
    assert CX.tof_carryover_of(_br_summary(ORBI)) is not None              # recorded, but an Orbitrap has no TOF axis
    so = _br_summary(ORBI)
    octx = CX.build_run_context(so, {"f1": led}, CX.run_windows(so, {"f1": led}), nmin=1)
    assert octx.carryover is None and "[M+NO3]-" not in octx.channels


def test_a_run_made_before_the_record_reads_its_carry_over_off_its_probe_table(tmp_path):
    s = _br_summary(TOF, carry=False)
    (tmp_path / "per_file").mkdir()
    (tmp_path / "tables").mkdir()
    (tmp_path / "batch_summary.json").write_text(json.dumps(s))
    _probe().to_csv(tmp_path / "tables" / "tof_axis.csv", index=False)
    inp = CX.source_inputs_from_run_dir(str(tmp_path))
    assert CX.tof_carryover_of(inp.summary)["n_clusters"] == 4
    _probe(n_clusters=1).to_csv(tmp_path / "tables" / "tof_axis.csv", index=False)
    assert CX.tof_carryover_of(CX.source_inputs_from_run_dir(str(tmp_path)).summary) is None
