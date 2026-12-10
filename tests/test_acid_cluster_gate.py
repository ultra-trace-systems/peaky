"""The acid-cluster side channel's per-file gate (assignment/acid_clusters.py): the
self-referenced +HNO3 anchor-pair count against symmetric decoys beyond the picker's
shadow, the decoy-rate floor, the nitrogen-sibling specificity term and the chained-
anchor exclusion. Synthetic ledgers only (no scorer)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import acid_clusters as AC
from peaky.assignment import ledger as L
from peaky.assignment.passes.config import PassConfig
from peaky.chem import chemistry as C

CH = "[M+HNO3+NO3]-"
NO3 = "[M+NO3]-"
HNO3 = AC.acid_mass("HNO3")
# anchors with no O / H2 / H2O / H2O2 neighbour among them: no partner of one is a sibling of another
ANCHORS = ["C10H16O4", "C10H16O6", "C10H16O8", "C9H14O5", "C9H14O7", "C8H12O4", "C8H12O6", "C7H10O5",
           "C7H10O7", "C10H14O5", "C10H14O7", "C9H12O4", "C9H12O6", "C8H10O5", "C8H10O7", "C6H8O4",
           "C6H8O6", "C5H6O5", "C11H18O5", "C11H18O7"]


def _cfg(klass="tof", **kw):
    c = PassConfig(height_cutoff_cps=100.0, **kw)
    c.instrument_class = klass
    c.run_adducts = (NO3, "[M-H]-")
    return c


def _ledger(anchors=ANCHORS, partner_of=(), extra=(), ppm=0.0):
    """Anchors committed on [M+NO3]- (pass 1), a peak at each `partner_of` anchor's +HNO3 offset (an (anchor,
    shift Da) pair, or the anchor alone for an exact partner), and `extra` (m/z, height) peaks, every m/z shifted
    by `ppm`."""
    rows = [(f"a{i}", C.ion_mz(y, NO3), 5e4 - 100 * i) for i, y in enumerate(anchors)]
    for k, p in enumerate(partner_of):
        y, d = (p, 0.0) if isinstance(p, str) else p
        rows.append((f"q{k}", C.ion_mz(y, NO3) + HNO3 + d, 1e4))
    rows += [(f"x{k}", m, h) for k, (m, h) in enumerate(extra)]
    led = L.new_ledger(pd.DataFrame({"peak_id": [r[0] for r in rows], "mz": [r[1] * (1 + ppm * 1e-6) for r in rows],
                                     "height": [r[2] for r in rows]}))
    for i, y in enumerate(anchors):
        L.commit_assignment(led, f"a{i}", neutral_formula=y, adduct=NO3, ion_formula=f"{y}-", ion_score=0.9,
                            compound_score=0.9, ppm_error=0.0, pass_no=1, method="cheminfo+grid",
                            confidence="Good", commentary="x")
    return led


def test_clear_pairs_open_the_file():
    rec, state = AC.gate(_ledger(partner_of=ANCHORS[:10]), _cfg(), CH)
    assert rec["obs"] == 10 and rec["decoy_mean"] < 1 and rec["p"] < AC.P_MAX
    assert rec["spec"] >= AC.SPEC_MIN and rec["open"] and rec["acted"] and rec["why"] == "open"
    assert set(state["partners"]) == set(ANCHORS[:10])
    assert rec["curve"]["0"] == 10 and rec["committed"] == rec["relabelled"] == 0


def test_partners_off_the_exact_offset_and_too_few_pairs_stay_closed():
    moved = AC.gate(_ledger(partner_of=[(y, 0.016) for y in ANCHORS[:10]]), _cfg(), CH)[0]
    assert moved["obs"] == 0 and not moved["open"] and moved["curve"]["+16"] == 10     # a decoy, not d = 0
    two = AC.gate(_ledger(partner_of=ANCHORS[:2]), _cfg(), CH)[0]
    assert two["obs"] == 2 and not two["open"] and f"obs 2 < {AC.N_MIN}" in two["why"]


def test_a_dense_file_whose_decoys_hit_as_often_stays_closed():
    offs = AC.decoy_offsets(0.0, 0.0)
    extra = [(C.ion_mz(y, NO3) + HNO3 + d, 1e4) for y in ANCHORS for d in offs]
    rec = AC.gate(_ledger(partner_of=ANCHORS, extra=extra), _cfg(), CH)[0]
    assert rec["obs"] == len(ANCHORS) and rec["decoy_mean"] > len(ANCHORS) / 2
    assert not rec["open"] and "x mu" in rec["why"]


def test_a_nitrogen_lattice_with_sibling_pairs_as_strong_stays_closed():
    """A dense organonitrate population pairs its members at HNO2 / NO2-H as readily as at HNO3: the pair
    excess is significant, the specificity is not."""
    extra = [(C.ion_mz(y, NO3) + AC.SIBLINGS[s], 1e4) for y in ANCHORS[:10] for s in ("HNO2", "NO2-H")]
    rec = AC.gate(_ledger(partner_of=ANCHORS[:10], extra=extra), _cfg(), CH)[0]
    assert rec["obs"] >= 10 and rec["p"] < AC.P_MAX and rec["siblings"]["HNO2"]["obs"] >= 10
    assert rec["spec"] < AC.SPEC_MIN and not rec["open"] and "spec" in rec["why"]


def test_the_pair_is_self_referenced_a_common_axis_offset_cancels():
    rec = AC.gate(_ledger(partner_of=ANCHORS[:10], ppm=9.0), _cfg(), CH)[0]
    assert rec["obs"] == 10 and rec["open"]


def test_the_decoy_rate_has_a_floor():
    rec = AC.gate(_ledger(partner_of=ANCHORS[:1]), _cfg(), CH)[0]
    assert rec["obs"] == 1 and rec["decoy_mean"] > 0 and rec["p"] > AC.P_MAX       # one pair is no evidence


def test_the_decoys_are_symmetric_and_start_beyond_the_shadow():
    offs = AC.decoy_offsets(0.0, 400.0)
    assert len(offs) == 2 * AC.DECOYS_PER_SIDE and offs == [-x for x in reversed(offs)]
    assert min(abs(d) for d in offs) == pytest.approx(AC.DECOY_MIN_MDA * 1e-3)
    wide = AC.decoy_offsets(88.0, 450.0)                     # 88 ppm at m/z 450 = 39.6 mDa -> 40 mDa
    assert min(abs(d) for d in wide) == pytest.approx(0.040)
    mz = np.sort(np.concatenate([np.arange(200, 210, 1.0) + k * 0.025 for k in range(3)]))
    assert AC.spacing_ppm(mz) == pytest.approx(0.025 / 210 * 1e6, rel=0.1)
    assert AC.spacing_ppm(mz[:5]) == 0.0                    # too few spacings: no shadow read


def test_a_decoy_in_the_partners_shadow_is_not_counted():
    """Where d = 0 holds a peak the picker could not have put another within its spacing, so such a decoy is
    left out for that anchor (its denominator shrinks) instead of counting as an empty decoy."""
    lines = {"mz": np.array([300.0 + HNO3]), "snr": np.array([np.nan]), "height": np.array([1e4]),
             "pid": np.array(["q"], dtype=object)}
    wfn = AC.window_fn(_cfg())[0]
    a = [{"neutral": "C1", "peak_id": "a", "mz": 300.0, "height": 1.0, "n_N": 0}]
    offs = [-0.012, 0.012, -0.04, 0.04]
    shadowed = AC.pair_counts(a, lines, HNO3, offs, wfn, 80.0)     # 80 ppm at 363 = 29 mDa: +-12 shadowed
    assert shadowed["obs"] == 1 and list(shadowed["valid"]) == [0, 0, 1, 1]
    open_ = AC.pair_counts(a, lines, HNO3, offs, wfn, 0.0)
    assert list(open_["valid"]) == [1, 1, 1, 1]


def test_the_window_is_series_ppm_or_the_tof_error_model():
    fn, desc = AC.window_fn(_cfg(series_ppm=3.0))
    assert fn(np.array([300.0]), np.array([50.0]))[0] == 3.0 and desc == "series_ppm 3"
    model = {"z_accept": 2.0, "s_ion": 1.0, "k": 20.0, "cap": 2.0, "first": 100.0, "last": 500.0, "growth": 0.0}
    cfg = _cfg()
    cfg.tof_error = model
    fn, desc = AC.window_fn(cfg)
    assert fn(np.array([300.0]), np.array([1e6]))[0] == pytest.approx(2.0 * 1.0, rel=1e-3)   # s_ion floor
    assert fn(np.array([300.0]), np.array([100.0]))[0] == pytest.approx(2.0 * 2.0)            # the cap
    assert "TOF error model" in desc


def test_a_chained_anchor_is_neither_counted_nor_a_partner_base():
    """Z = Y + HNO3 committed on [M+NO3]- (the organonitrate reading of Y's cluster) is no anchor of its own:
    its +HNO3 partner would be a second-order cluster of Y."""
    y = ANCHORS[0]
    z = AC._add(y, "HNO3")
    led = _ledger(anchors=ANCHORS + [z], partner_of=ANCHORS[:10] + [z])
    rec, state = AC.gate(led, _cfg(), CH)
    assert rec["n_chained"] == 1 and z not in {a["neutral"] for a in state["anchors"]}
    assert z not in state["partners"] and rec["obs"] == 10


def test_the_record_counts_nitrogen_anchors_and_is_recorded_on_every_class():
    led = _ledger(anchors=ANCHORS + ["C10H15NO6"], partner_of=ANCHORS[:10] + ["C10H15NO6"])
    rec = AC.gate(led, _cfg(), CH)[0]
    assert rec["n_anchors_N"] == 1 and rec["hits_on_N_anchors"] == 1       # recorded, not refused
    for klass in ("orbitrap", None):
        r = AC.gate(_ledger(partner_of=ANCHORS[:10]), _cfg(klass), CH)[0]
        assert r["open"] and not r["acted"] and not r["class_acts"]
    nobase = _cfg()
    nobase.run_adducts = ("[M-H]-",)
    assert not AC.gate(_ledger(partner_of=ANCHORS[:10]), nobase, CH)[0]["acted"]
