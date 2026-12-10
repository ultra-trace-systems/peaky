"""Multi-ion clumps are split into ions (sampling module note, OBSERVABLES: CLUMPS ARE SPLIT
INTO IONS) and the consumers of the selection's units stay correct when units no longer nest
6 ppm bins: the merge, the admission table, the trace index, the residual stage's covered_by
and scope, and the episode row flag.

On a TOF (R ~ 8 000) a 6 ppm bin chains: picks of neighbouring ions drift across spectra and
fill every 6 ppm gap, so one bin can hold several ions resolved in each spectrum. Two picks of
one spectrum count as two resolved ions only >= CLUMP_MIN_SEP_HWHM (2.0) model HWHM apart:
closer, the picker gives one maximum for two ions, so the pair is one ion read twice
and never asks for a cut, on any instrument. Synthetic tables only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peaky.assignment import admission as ADM  # noqa: E402
from peaky.batch import assign_batch as AB  # noqa: E402
from peaky.batch import sampling as SS  # noqa: E402
from peaky.batch import timeseries as TS  # noqa: E402
from peaky.batch import traces as TR  # noqa: E402
from peaky.chem.resolution import Resolution  # noqa: E402

R = 8000.0
TOF = Resolution.from_r(R)
TOL = SS.BATCH_TOL_PPM
T0 = pd.Timestamp("2026-01-01", tz="UTC")


def _hw(m):
    return 0.5 * m / R


SEP = 2.5     # HWHM between the two ions of a clump: above CLUMP_MIN_SEP_HWHM (2.0)


def _clump(n=60, *, ions=((300.0, 0.2), (300.0 + SEP * _hw(300.0), 0.2)), seed=1, extra=None, bridge=True):
    """`n` spectra; each ion (m/z, half-range in HWHM) read once per spectrum, its centroid at an
    evenly spaced, shuffled position across +-half-range (a drift over the run), every spectrum
    resolving the ions. With `bridge`, weak picks of neighbouring species fill the stretch between
    two ions' ranges every 4 ppm, one per spectrum in turn (a TOF's crowded stretch): the pooled
    picks never step 6 ppm, so the ions sit in ONE 6 ppm bin. Plus a background ion at 500."""
    rng = np.random.default_rng(seed)
    pos = [rng.permutation(np.linspace(-1.0, 1.0, n)) for _ in ions]
    rows = []
    br = []
    if bridge:
        for (m0, j0), (m1, j1) in zip(ions[:-1], ions[1:]):
            lo, hi = m0 + j0 * _hw(m0), m1 - j1 * _hw(m1)
            br += list(np.arange(lo + 4e-6 * lo, hi, 4e-6 * lo))
    for i in range(n):
        sid = f"s{i:03d}"
        t = T0 + pd.Timedelta(minutes=i)
        for k, (m, j) in enumerate(ions):
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=m + pos[k][i] * j * _hw(m),
                             height=1000.0 + 10 * k, peak_id=f"{sid}_{k}"))
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0, height=5000.0, peak_id=f"{sid}_bg"))
        rows += [dict(sample_item_id=sid, datetime_utc=t, mz=float(m), height=30.0, peak_id=f"{sid}_y{q}")
                 for q, m in enumerate(br) if q % n == i]
        if extra:
            rows += extra(i, sid, t)
    return pd.DataFrame(rows)


def _ion(pk, k):
    return pk["peak_id"].str.endswith(f"_{k}").to_numpy()


def _units(pk, split=True):
    return TS.observable_ids(pk, resolution=TOF, tol_ppm=TOL, split_clumps=split)


def _resolved_same_spectrum_pairs(pk, ids, near=300.0):
    """(unit, spectrum) cells near `near` holding two picks >= CLUMP_MIN_SEP_HWHM apart: what the
    rule forbids in more than CLUMP_MAX_SHARE of a unit's spectra"""
    sel = np.abs(pk["mz"].to_numpy() - near) < 1.0
    d = pd.DataFrame({"o": ids[sel], "s": pk["sample_item_id"].to_numpy()[sel],
                      "mz": pk["mz"].to_numpy()[sel]})
    span = d.groupby(["o", "s"])["mz"].agg(lambda x: x.max() - x.min())
    return int((span >= TS.CLUMP_MIN_SEP_HWHM * _hw(near)).sum())


def _picks_per_spectrum(pk, ids, near):
    sel = (np.abs(pk["mz"].to_numpy() - near) < 1.0)
    return pd.DataFrame({"o": ids[sel], "s": pk["sample_item_id"].to_numpy()[sel]}).groupby(["o", "s"]).size()


# --------------------------------------------------------------------------- the split
def test_two_ions_in_one_6ppm_bin_become_two_observables():
    pk = _clump()
    b6 = TS.bin_ids(pk, tol_ppm=TOL)
    near = np.abs(pk["mz"].to_numpy() - 300.0) < 1.0
    assert len(np.unique(b6[near])) == 1                    # one 6 ppm bin chains both ions
    before = _units(pk, split=False)
    assert len(np.unique(before[near])) == 1 and _picks_per_spectrum(pk, before, 300.0).min() >= 2
    after = _units(pk)
    assert len(np.unique(after[near])) == 2
    assert _resolved_same_spectrum_pairs(pk, after) == 0      # no observable holds two resolved picks of a spectrum
    assert _resolved_same_spectrum_pairs(pk, before) >= 59
    # each observable is one ion: every pick of the lower ion in one, of the upper in the other
    assert len(np.unique(after[_ion(pk, 0)])) == 1 and len(np.unique(after[_ion(pk, 1)])) == 1
    assert np.unique(after[_ion(pk, 0)])[0] != np.unique(after[_ion(pk, 1)])[0]
    # observables no longer nest 6 ppm bins (ions over nesting)
    assert len(np.unique(after[near])) > len(np.unique(b6[near]))


def test_three_ions_split_recursively():
    ions = tuple((300.0 + k * SEP * _hw(300.0), 0.2) for k in range(3))
    pk = _clump(ions=ions, seed=2)
    after = _units(pk)
    near = np.abs(pk["mz"].to_numpy() - 300.0) < 1.0
    assert len(np.unique(after[near])) == 3
    assert _resolved_same_spectrum_pairs(pk, after) == 0


def test_a_rare_second_pick_does_not_split_an_ion():
    # a picker's occasional split: 1 of 60 spectra (<= CLUMP_MAX_SHARE 2 %) holds a second pick
    def split_pick(i, sid, t):
        return [dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + SEP * _hw(300.0), height=300.0,
                     peak_id=f"{sid}_x")] if i == 7 else []
    pk = _clump(n=60, ions=((300.0, 0.72),), extra=split_pick, seed=3)
    after = _units(pk)
    near = np.abs(pk["mz"].to_numpy() - 300.0) < 1.0
    # the lone extra pick sits beyond the jitter, so the gap rule may already isolate it; what
    # matters is that the ion itself is not cut: all 60 of its picks share one observable
    main = near & (pk["peak_id"].str.endswith("_0")).to_numpy()
    assert len(np.unique(after[main])) == 1
    assert SS.BATCH_TOL_PPM == 6.0 and TS.CLUMP_MAX_SHARE == 0.02 and TS.CLUMP_MIN_PAIRS == 2


def test_picks_closer_than_the_fit_floor_are_one_reading():
    # two picks of one spectrum 0.3 HWHM apart in every spectrum: below 0.4 HWHM no fit separates
    # them; they are one reading, the unit stays whole
    pk = _clump(ions=((300.0, 0.05), (300.0 + 0.3 * _hw(300.0), 0.05)), seed=4)
    after = _units(pk)
    near = np.abs(pk["mz"].to_numpy() - 300.0) < 1.0
    assert len(np.unique(after[near])) == 1


ORBI = Resolution.from_r(150_000.0)


def test_a_doublet_closer_than_two_hwhm_is_one_ion_read_twice():
    # on an Orbitrap campaign the split cut 6 ppm bins at pairs a
    # median 1.45 HWHM apart, at near-equal heights, in every spectrum -- closer than two equal peaks
    # can give two maxima, so one ion read twice. Such pairs never justify a split, on any instrument
    hw_o = 0.5 * 259.2 / 150_000.0
    rows = []
    rng = np.random.default_rng(31)
    for i in range(60):
        sid, t = f"s{i:03d}", T0 + pd.Timedelta(minutes=i)
        m = 259.2 + rng.uniform(-0.05, 0.05) * hw_o
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=m, height=1e5, peak_id=f"{sid}_0"))
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=m + 1.45 * hw_o, height=0.85e5, peak_id=f"{sid}_1"))
    pk = pd.DataFrame(rows)
    assert len(np.unique(TS.bin_ids(pk, tol_ppm=TOL))) == 1          # 1.45 HWHM = 4.8 ppm: one 6 ppm bin
    after = TS.observable_ids(pk, resolution=ORBI, tol_ppm=TOL)
    assert len(np.unique(after)) == 1
    # what the 0.4 HWHM fit floor did: cut it in two
    ms = np.sort(pk["mz"].to_numpy())
    codes = pd.factorize(pk.sort_values("mz", kind="mergesort")["sample_item_id"])[0]
    brk = np.zeros(len(ms) - 1, dtype=bool)
    hw = 0.5 * TS.observable_fwhm(ms, ORBI)
    assert TS.split_same_sample_clumps(ms, codes, hw, brk.copy(), min_sep_hwhm=0.4) == 1
    assert TS.split_same_sample_clumps(ms, codes, hw, brk.copy()) == 0
    # the same on a TOF: two ions 1.45 HWHM apart in a bridged 6 ppm bin stay one unit
    pk_t = _clump(ions=((300.0, 0.05), (300.0 + 1.45 * _hw(300.0), 0.05)), seed=32)
    near = np.abs(pk_t["mz"].to_numpy() - 300.0) < 1.0
    assert len(np.unique(TS.bin_ids(pk_t, tol_ppm=TOL)[near])) == 1
    assert len(np.unique(_units(pk_t)[near])) == 1
    assert TS.CLUMP_MIN_SEP_HWHM == 2.0


def test_the_separation_bar_sits_at_two_hwhm():
    hw = _hw(300.0)
    for sep, want in ((1.9, 0), (2.1, 1)):
        ms = np.array([300.0, 300.0 + 1e-5, 300.0 + 2e-5, 300.0 + sep * hw, 300.0 + sep * hw + 1e-5,
                       300.0 + sep * hw + 2e-5])
        codes = np.array([0, 1, 2, 0, 1, 2])
        brk = np.zeros(5, dtype=bool)
        assert TS.split_same_sample_clumps(ms, codes, np.full(6, hw), brk) == want


def test_a_close_pick_between_two_ions_does_not_hide_them():
    # each spectrum reads A, a pick 1.2 HWHM above it (one ion read twice) and B 2.5 HWHM above A:
    # no two CONSECUTIVE picks are 2 HWHM apart, but A and B are -- the pair asks for the cut
    hw = _hw(300.0)
    ms = np.array([300.0, 300.0 + 1e-5, 300.0 + 2e-5,
                   300.0 + 1.2 * hw, 300.0 + 1.2 * hw + 1e-5, 300.0 + 1.2 * hw + 2e-5,
                   300.0 + 2.5 * hw, 300.0 + 2.5 * hw + 1e-5, 300.0 + 2.5 * hw + 2e-5])
    codes = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    brk = np.zeros(8, dtype=bool)
    assert TS.split_same_sample_clumps(ms, codes, np.full(9, hw), brk) == 1
    assert brk[2:6].any() and not brk[6:].any()           # the cut lies between A and B


def test_one_drifting_ion_is_not_cut_in_two():
    # one ion drifts 6 HWHM over the run (its picks fill the whole range, one 6 ppm bin), and every
    # 5th spectrum holds a second ion 2.5 HWHM above it *at that time*: the second ion's picks overlap
    # the first ion's range, every cut that separates pairs splits the drifting ion (sides
    # co-occurring little) and there is no valley -- the unit is left whole rather than cut through
    rows = []
    for i in range(100):
        sid, t = f"s{i:03d}", T0 + pd.Timedelta(minutes=i)
        m = 300.0 + (i / 99.0) * 6.0 * _hw(300.0)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=m, height=1000.0, peak_id=f"{sid}_a"))
        if i % 5 == 0:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=m + SEP * _hw(300.0), height=500.0,
                             peak_id=f"{sid}_b"))
    pk = pd.DataFrame(rows)
    a_rows = pk["peak_id"].str.endswith("_a").to_numpy()
    before = _units(pk, split=False)
    assert len(np.unique(before[a_rows])) == 1
    assert _resolved_same_spectrum_pairs(pk, before, near=300.03) >= 10   # the pairs that ask for a cut
    after = _units(pk)
    assert len(np.unique(after[a_rows])) == 1               # the drifting ion is never split


def test_stray_picks_go_with_the_ion_they_sit_by():
    # A (+-0.5 HWHM) and B (1.5 HWHM above, +-0.5) in every one of 40 spectra, and two strays (in
    # spectra of their own) just above A at 0.55 and 0.6 HWHM, then a 0.4 HWHM gap to B: among the
    # cuts that co-occur equally well, the one in the empty stretch (lowest density) is made, so the
    # strays stay with A
    rng = np.random.default_rng(11)
    pa, pb = iter(rng.permutation(np.linspace(-0.5, 0.5, 40))), iter(rng.permutation(np.linspace(1.0, 2.0, 40)))
    rows = []
    for i in range(40):
        sid, t = f"s{i:03d}", T0 + pd.Timedelta(minutes=i)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + next(pa) * _hw(300.0), height=1e3,
                         peak_id=f"{sid}_A"))
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + next(pb) * _hw(300.0), height=1e3,
                         peak_id=f"{sid}_B"))
    for j, x in enumerate((0.55, 0.6)):
        rows.append(dict(sample_item_id=f"x{j}", datetime_utc=T0, mz=300.0 + x * _hw(300.0), height=1e3,
                         peak_id=f"x{j}_S"))
    # a bridge so A, the strays and B chain into one 6 ppm bin: picks every 5 ppm from 0.6 to 1.0
    for j, x in enumerate(np.arange(0.68, 1.0, 0.08)):
        rows.append(dict(sample_item_id=f"y{j}", datetime_utc=T0, mz=300.0 + x * _hw(300.0), height=1e3,
                         peak_id=f"y{j}_Y"))
    pk = pd.DataFrame(rows)
    after = _units(pk)
    a_unit = np.unique(after[pk["peak_id"].str.endswith("_A").to_numpy()])
    assert len(a_unit) == 1
    s_unit = np.unique(after[pk["peak_id"].str.endswith("_S").to_numpy()])
    assert s_unit.tolist() == a_unit.tolist()
    assert len(np.unique(after[pk["peak_id"].str.endswith("_B").to_numpy()])) == 1


def test_the_cut_sits_in_the_valley_between_the_ions():
    pk = _clump(seed=6)
    after = _units(pk)
    a, b = _ion(pk, 0), _ion(pk, 1)
    m = pk["mz"].to_numpy()
    ua, ub = np.unique(after[a]), np.unique(after[b])
    assert len(ua) == 1 and len(ub) == 1 and ua[0] != ub[0]
    # the cut lies in the bridge between the two ions' ranges: the lower unit ends below B's
    # lowest pick, the upper unit starts above A's highest
    assert m[after == ua[0]].max() < m[b].min()
    assert m[after == ub[0]].min() > m[a].max()
    assert m[a].max() <= 300.0 + 0.2 * _hw(300.0) + 1e-9


def test_no_model_no_split():
    pk = _clump()
    assert np.array_equal(TS.observable_ids(pk, tol_ppm=TOL), TS.bin_ids(pk, tol_ppm=TOL))


def test_split_function_contract():
    # one group of 6 rows: spectra a, b, c each with a pick at 300 and one 2.5 HWHM above
    hw = _hw(300.0)
    ms = np.array([300.0, 300.0 + 1e-5, 300.0 + 2e-5, 300.0 + SEP * hw, 300.0 + SEP * hw + 1e-5,
                   300.0 + SEP * hw + 2e-5])
    codes = np.array([0, 1, 2, 0, 1, 2])
    brk = np.zeros(5, dtype=bool)
    made = TS.split_same_sample_clumps(ms, codes, np.full(6, hw), brk)
    assert made == 1 and brk.tolist() == [False, False, True, False, False]
    # min_pairs above the pairs present: nothing cut
    brk2 = np.zeros(5, dtype=bool)
    assert TS.split_same_sample_clumps(ms, codes, np.full(6, hw), brk2, min_pairs=4) == 0 and not brk2.any()


# --------------------------------------------------------------------------- the stages on split units
B_SPECTRA = [f"s{i:03d}" for i in range(30, 38)]


def _rare_in_clump():
    """A persistent ion A at m/z 300 in all 60 spectra and an ion B 2.25 HWHM above 300 in 8 of
    them (s030-s037, brightest in s033). Over the other 52 spectra A drifts evenly across +-2.2
    HWHM, so its top picks come within 6 ppm of B and B sits in A's 6 ppm bin; in B's 8 spectra A
    sits low (0.1-0.8 HWHM below 300), so each of them resolves the two (2.35-3.05 HWHM apart)."""
    rng = np.random.default_rng(7)
    a_pos = iter(rng.permutation(np.linspace(-2.2, 2.2, 52)))
    rows = []
    for i in range(60):
        sid, t = f"s{i:03d}", T0 + pd.Timedelta(minutes=i)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0, height=5000.0, peak_id=f"{sid}_bg"))
        if sid in B_SPECTRA:
            a = -(i - 29) * 0.1
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + 2.25 * _hw(300.0) + (i - 33) * 1e-5,
                             height=4000.0 if i == 33 else 1500.0, peak_id=f"{sid}_B"))
        else:
            a = next(a_pos)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + a * _hw(300.0), height=1000.0,
                         peak_id=f"{sid}_0"))
    return pd.DataFrame(rows)


def test_a_rare_ion_inside_a_clump_becomes_a_residual_target():
    pk = _rare_in_clump()
    assigned = [f"s{i:03d}" for i in range(60) if f"s{i:03d}" not in B_SPECTRA]   # every file without B
    b_rows = pk["peak_id"].str.endswith("_B").to_numpy()
    # bins: B shares A's bin, which the assigned files cover -> no target
    ru_bin = SS.residual_universe(pk, assigned=assigned, min_sn=0.0)
    assert not ((ru_bin["bin_mz"] > 299) & (ru_bin["bin_mz"] < 301)).any()
    # observables before the split: B inside A's observable -> no target either
    ids_old = TS.observable_ids(pk, resolution=TOF, tol_ppm=TOL, split_clumps=False)
    assert len(np.unique(ids_old[b_rows])) == 1
    assert np.unique(ids_old[b_rows])[0] == np.unique(ids_old[(np.abs(pk["mz"].to_numpy() - 300.0) < 1e-3)])[0]
    # with the split, B is its own observable, uncovered, and targeted where it is bright
    ru = SS.residual_universe(pk, assigned=assigned, min_sn=0.0, resolution=TOF)
    hit = ru[(ru["bin_mz"] > 300.0 + 2.21 * _hw(300.0)) & (ru["bin_mz"] < 301)]
    assert len(hit) == 1
    sel = SS.select_residual_cover(pk, ru, resolution=TOF)
    assert sel["sample_item_id"].tolist()[0] == "s033"
    assert sel.attrs["covered_by"][int(hit["observable"].iloc[0])] == "s033"


def _two_units_one_bin():
    """A in s000-s029, B in s010-s039 (co-occurring in s010-s029), each drifting evenly over
    +-1.22 HWHM, B 2.5 HWHM above A: one 6 ppm bin, split into two units 3.75 ppm apart; s040-s047
    hold neither (only the background)."""
    rng = np.random.default_rng(8)
    pa, pb = iter(rng.permutation(np.linspace(-1, 1, 30))), iter(rng.permutation(np.linspace(-1, 1, 30)))
    rows = []
    for i in range(48):
        sid, t = f"s{i:03d}", T0 + pd.Timedelta(minutes=i)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0, height=5000.0, peak_id=f"{sid}_bg"))
        if i < 30:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + next(pa) * 1.22 * _hw(300.0),
                             height=900.0 + i, peak_id=f"{sid}_A"))
        if 10 <= i < 40:
            rows.append(dict(sample_item_id=sid, datetime_utc=t,
                             mz=300.0 + (SEP + next(pb) * 1.22) * _hw(300.0), height=800.0 + i, peak_id=f"{sid}_B"))
    return pd.DataFrame(rows)


def test_residual_rows_of_split_units_share_a_6ppm_bin_but_not_an_observable():
    # the assigned files (s040-s047) hold neither A nor B, so both are residual: their `bin` (the
    # 6 ppm bin of the brightest row) is one, their `observable` two, and covered_by is keyed per
    # observable
    pk = _two_units_one_bin()
    # a flat-noise S/N (an Orbitrap's): where a unit is brightest in S/N is where it is tallest
    pk["signal_to_noise"] = pk["height"] / 100.0
    near = (np.abs(pk["mz"].to_numpy() - 300.0) < 1.0)
    assert len(np.unique(TS.bin_ids(pk, tol_ppm=TOL)[near])) == 1
    assigned = [f"s{i:03d}" for i in range(40, 48)]
    ru = SS.residual_universe(pk, assigned=assigned, min_sn=0.0, resolution=TOF)
    pair = ru[(ru["bin_mz"] > 299) & (ru["bin_mz"] < 301)]
    assert len(pair) == 2 and pair["observable"].nunique() == 2 and pair["bin"].nunique() == 1
    sel = SS.select_residual_cover(pk, ru, resolution=TOF)
    cb = sel.attrs["covered_by"]
    assert set(cb) >= set(pair["observable"].astype(int))
    # each covered at its own brightest file: A peaks in s029, B in s039
    by_obs = dict(zip(pair["observable"].astype(int), pair["sample_at_max"]))
    assert sorted(by_obs.values()) == ["s029", "s039"]
    assert {cb[o] for o in by_obs} <= {"s029", "s039", *[f"s{i:03d}" for i in range(10, 30)]}
    # the two spans are adjacent (closer than the 6 ppm tolerance) and disjoint; each one's
    # territory stops halfway to the other
    pair = pair.sort_values("mz_lo")
    assert pair["mz_hi"].iloc[0] < pair["mz_lo"].iloc[1]
    assert (pair["mz_lo"].iloc[1] - pair["mz_hi"].iloc[0]) / 300.0 * 1e6 < TOL
    assert pair["mz_hi_lim"].iloc[0] == pytest.approx(0.5 * (pair["mz_hi"].iloc[0] + pair["mz_lo"].iloc[1]))
    assert pair["mz_lo_lim"].iloc[1] == pytest.approx(pair["mz_hi_lim"].iloc[0])


def test_a_residual_units_territory_stops_at_a_covered_neighbour():
    # the territory is read against EVERY unit of the batch, not only the residual
    # ones. The assigned files s030-s039 hold B (covered) but not A: A alone is residual, and its
    # span may be widened only halfway to B -- read over the residual units alone, A would have no
    # neighbour and claim B's rows within 6 ppm of its span
    pk = _two_units_one_bin()
    ru = SS.residual_universe(pk, assigned=[f"s{i:03d}" for i in range(30, 40)], min_sn=0.0,
                              resolution=TOF)
    a = ru[(ru["bin_mz"] > 299) & (ru["bin_mz"] < 301)]
    assert len(a) == 1
    b_lo = pk.loc[pk["peak_id"].str.endswith("_B"), "mz"].min()
    a_hi = pk.loc[pk["peak_id"].str.endswith("_A"), "mz"].max()
    assert a["mz_hi"].iloc[0] == pytest.approx(a_hi)
    assert np.isfinite(a["mz_hi_lim"].iloc[0])
    assert a["mz_hi_lim"].iloc[0] == pytest.approx(0.5 * (a_hi + b_lo))
    assert not SS.in_unit_spans(np.array([b_lo]), a["mz_lo"].to_numpy(), a["mz_hi"].to_numpy(), tol_ppm=TOL,
                                lo_lim=a["mz_lo_lim"].to_numpy(), hi_lim=a["mz_hi_lim"].to_numpy())[0]


def test_scope_and_flag_do_not_claim_the_neighbour_units_rows():
    # unit X [300.0000, 300.0100] is a residual / episodic unit; its neighbour Y starts 3 ppm above
    # it. A row on Y (300.0102) lies within 6 ppm of X's span: widened by the tolerance alone it
    # would be claimed; the territory limit (halfway to Y) keeps it out
    # and a neighbour W below it ends 3.3 ppm under X
    lo_all = np.array([299.9970, 300.0, 300.0109])
    hi_all = np.array([299.9990, 300.0100, 300.0120])
    lim_lo, lim_hi = SS.unit_territory([300.0], [300.0100], lo_all, hi_all)
    assert lim_hi[0] == pytest.approx(0.5 * (300.0100 + 300.0109)) and lim_lo[0] == pytest.approx(0.5 * (299.9990 + 300.0))
    m = np.array([300.0101, 300.0106, 300.0125, 299.9997, 299.9993])
    plain = SS.in_unit_spans(m, [300.0], [300.0100], tol_ppm=6.0)
    clipped = SS.in_unit_spans(m, [300.0], [300.0100], tol_ppm=6.0, lo_lim=lim_lo, hi_lim=lim_hi)
    assert plain.tolist() == [True, True, False, True, True]
    assert clipped.tolist() == [True, False, False, True, False]
    # the trace-first residual scope reads the limits
    scope = (np.array([300.0]), np.array([300.0100]), lim_lo, lim_hi)
    assert AB._residual_scope_keep(pd.Series(m), scope, 6.0).tolist() == [True, False, False, True, False]
    # with no neighbour the limits are infinite (the tolerance alone widens)
    l2, h2 = SS.unit_territory([300.0], [300.01], [300.0], [300.01])
    assert np.isneginf(l2[0]) and np.isposinf(h2[0])


def test_episode_row_flag_uses_the_territory():
    # B persistent in all 40 spectra drifting over 300 + (2.5 +- 1.22) HWHM; A, a plume in s020-s023,
    # sits 2.5 HWHM below B in those spectra -- where B is at the top of its range, so A's picks end
    # at 300 + 1.22 HWHM and B's start at 300 + 1.28: one 6 ppm bin, split into A and B with a 3.75
    # ppm gap. A synthetic row (no peak id) read in s021 just past the midpoint, on B's side, lies
    # within 6 ppm of A's span: the territory keeps the flag off it
    rng = np.random.default_rng(12)
    pb = list(rng.permutation(np.linspace(-1.22, 1.18, 36)))
    rows = []
    for i in range(40):
        sid, t = f"s{i:03d}", T0 + pd.Timedelta(minutes=i)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0, height=5000.0, peak_id=f"{sid}_bg"))
        rows += [dict(sample_item_id=sid, datetime_utc=t, mz=600.0 + 3.0 * k, height=10.0, peak_id=f"{sid}_f{k}")
                 for k in range(20)]
        if 20 <= i < 24:
            b = 1.22 - (i - 20) * 0.001
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + b * _hw(300.0), height=80000.0,
                             peak_id=f"{sid}_A"))
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + (SEP + b) * _hw(300.0), height=900.0,
                             peak_id=f"{sid}_B"))
        else:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + (SEP + pb.pop()) * _hw(300.0),
                             height=900.0, peak_id=f"{sid}_B"))
    pk = pd.DataFrame(rows)
    a_rows = pk["peak_id"].str.endswith("_A").to_numpy()
    b_rows = pk["peak_id"].str.endswith("_B").to_numpy()
    assert len(np.unique(TS.bin_ids(pk, tol_ppm=TOL)[a_rows | b_rows])) == 1
    eu = SS.episode_universe(pk, resolution=TOF)
    assert eu["n_present"].tolist() == [4]
    spans = eu.attrs["episodic_spans"]["s021"]
    a_hi, b_lo = pk.loc[a_rows, "mz"].max(), pk.loc[b_rows, "mz"].min()
    assert len(spans[0]) == 4 and spans[0][1] == pytest.approx(a_hi, abs=1e-6)
    assert spans[0][3] == pytest.approx(0.5 * (a_hi + b_lo))
    row = 0.5 * (a_hi + b_lo) + 0.2 * (b_lo - a_hi)            # past the midpoint, < 6 ppm from A's span
    assert (row - a_hi) / a_hi * 1e6 < TOL
    led = pd.DataFrame({"peak_id": [np.nan, np.nan], "mz": [a_hi + 1e-6, row]})
    assert SS.episode_row_flags(led, "s021", eu, ["s021"]).tolist() == [True, False]


# --------------------------------------------------------------------------- the merge
def _ledger_rows(ms, forms):
    return pd.DataFrame({"mz": ms, "neutral_formula": forms, "adduct": "[M-H]-", "tier": "Assigned",
                         "ion_score": 0.9, "admitted_by": "height", "occurrence": 0.5})


def test_the_merge_does_not_rejoin_resolved_ions_of_one_file():
    # file f1 reads A and B 2.5 HWHM apart; files f2..f20 read A and B drifting so that single
    # linkage at 12 ppm chains them into one cluster
    hw = _hw(300.0)
    a, b = 300.0, 300.0 + SEP * hw
    per = {"f01": _ledger_rows([a, b], ["C10H10O5", "C11H14O4"])}
    step = (b - a) / 20.0                                       # 7.8 ppm < the 12 ppm window
    for k in range(1, 20):
        per[f"f{k + 1:02d}"] = _ledger_rows([a + k * step], ["C10H10O5" if k < 10 else "C11H14O4"])
    m_old, _ = AB.align(per, tol_ppm=12.0)
    assert len(m_old) == 1                                     # chained: B lost as an alternative
    m_new, j_new = AB.align(per, tol_ppm=12.0, resolution=TOF)
    assert len(m_new) == 2 and set(m_new["neutral_formula"]) == {"C10H10O5", "C11H14O4"}
    assert j_new.groupby(["cluster", "src"]).size().max() == 1   # no merged row holds two readings of a file


def test_the_merge_keeps_readings_closer_than_two_hwhm_and_needs_a_model():
    hw = _hw(300.0)
    per = {"f1": _ledger_rows([300.0, 300.0 + 0.2 * hw], ["C10H10O5", "C10H10O5"]),
           "f2": _ledger_rows([300.0 + 0.1 * hw], ["C10H10O5"])}
    assert len(AB.align(per, tol_ppm=12.0, resolution=TOF)[0]) == 1
    # two readings of one file 1.5 HWHM apart are one ion read twice (CLUMP_MIN_SEP_HWHM): kept
    per15 = {"f1": _ledger_rows([300.0, 300.0 + 1.5 * hw], ["A1", "B1"]),
             "f2": _ledger_rows([300.0 + 0.75 * hw], ["A1"])}
    assert len(AB.align(per15, tol_ppm=1e5, resolution=TOF)[0]) == 1
    # no model: the clusters exactly as before
    per2 = {"f1": _ledger_rows([300.0, 300.0 + SEP * hw], ["A1", "B1"]),
            "f2": _ledger_rows([300.0 + 0.5 * SEP * hw], ["A1"])}
    m_a, j_a = AB.align(per2, tol_ppm=1e5)
    m_b, j_b = AB.align(per2, tol_ppm=1e5, resolution=None)
    pd.testing.assert_frame_equal(m_a, m_b)
    assert len(AB.align(per2, tol_ppm=1e5, resolution=TOF)[0]) == 2


# --------------------------------------------------------------------------- admission and trace index
def test_admission_occurrence_and_trace_index_read_each_ion_on_its_own():
    # neither reads the selection's units (so splitting them changes nothing there): the admission
    # occurrence of a pick is the share of spectra with a pick within +-6 ppm of IT, and a trace is
    # the nearest pick per spectrum within +-tol of a centre. Two ions the split separates (A +-0.72
    # HWHM, B 2.5 HWHM above, B in 12 of 60 spectra) each read their own
    pk = _clump(ions=((300.0, 0.72), (300.0 + SEP * _hw(300.0), 0.72)), seed=9, bridge=False)
    keep_b = pk["peak_id"].str.endswith("_1") & ~pk["sample_item_id"].isin([f"s{i:03d}" for i in range(12)])
    pk = pk[~keep_b].reset_index(drop=True)                     # B left in s000-s011 only
    b_rows = pk["peak_id"].str.endswith("_1").to_numpy()
    occ = ADM.bin_occurrence(pk, tol_ppm=TOL)
    idx = TR.PeakIndex(pk, tol_ppm=TOL)
    b_mid = float(np.median(pk.loc[b_rows, "mz"]))
    # B's picks in the middle of its range have only B neighbours within 6 ppm
    row = occ.iloc[int(np.argmin(np.abs(occ["mz"].to_numpy() - b_mid)))]
    assert row["occurrence"] <= 12 / 60
    assert set(idx.sample[idx.members(b_mid, tol_ppm=12.0)]) <= set(range(12))
    # neither takes the selection's units as an input: the same table gives the same answers
    # whatever observable_ids returns (asserted by their signatures, read here)
    import inspect
    assert "resolution" not in inspect.signature(ADM.bin_occurrence).parameters
    assert "resolution" not in inspect.signature(TR.PeakIndex).parameters
    # on a TOF two ions the split separates are >= CLUMP_MIN_SEP_HWHM (2.0) HWHM apart: far beyond
    # the widest of these windows (12 ppm) at any m/z up to 1 100 at R(200) 7 700 rising as m^0.3;
    # on an Orbitrap they are NOT: 2 HWHM at R 150 000 is 6.7 ppm at m/z 300, inside the 12 ppm
    # trace window (and, from about 2 HWHM down to the 6 ppm bin, the +-6 ppm admission window): those
    # windows read the two ions' picks together there, as they did before the split (sampling module
    # note, WHO READS THE UNITS)
    tof_like = Resolution(coef=200.0 ** 0.3 / 7700.0, exponent=0.7)
    assert TS.CLUMP_MIN_SEP_HWHM * tof_like.hwhm(1100.0) / 1100.0 * 1e6 > 12.0
    assert TS.CLUMP_MIN_SEP_HWHM * ORBI.hwhm(300.0) / 300.0 * 1e6 < 12.0


def _core_and_tail(n_core, centre, side, n_tail=17):
    """picks of one ion in units of HWHM: a dense core (+-0.1 HWHM) and a sparse tail of `n_tail`
    picks stepping 0.065 HWHM (4 ppm at R 8 000) towards the neighbour (`side` +1 up, -1 down)"""
    core = np.linspace(-0.1, 0.1, n_core)
    tail = side * (0.1 + 0.065 * np.arange(1, n_tail + 1))
    return centre + np.r_[core, tail]


def test_ions_that_take_turns_are_split_at_the_valley():
    # A in s000-s042, B in s034-s076 (B 2.49 HWHM above A): they co-occur in 9 spectra only, so
    # the cut that keeps both ions whole has sides co-occurring under CLUMP_MIN_COOCCUR; their
    # pooled picks leave a valley between the dense cores, and each ion's tail bridges the 6 ppm
    # gaps (the tails meet 5 ppm apart), so both sit in one 6 ppm bin: split in the valley
    rng = np.random.default_rng(10)
    pa = iter(rng.permutation(_core_and_tail(26, 0.0, +1)))
    pb = iter(rng.permutation(_core_and_tail(26, 2.49, -1)))
    rows = []
    for i in range(77):
        sid, t = f"s{i:03d}", T0 + pd.Timedelta(minutes=i)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0, height=5000.0, peak_id=f"{sid}_bg"))
        if i < 43:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + next(pa) * _hw(300.0),
                             height=1000.0, peak_id=f"{sid}_A"))
        if i >= 34:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + next(pb) * _hw(300.0),
                             height=1000.0, peak_id=f"{sid}_B"))
    pk = pd.DataFrame(rows)
    near = np.abs(pk["mz"].to_numpy() - 300.0) < 1.0
    assert len(np.unique(TS.bin_ids(pk, tol_ppm=TOL)[near])) == 1
    order = np.argsort(pk["mz"].to_numpy()[near])
    c = pk["sample_item_id"].to_numpy()[near][order]
    k = int(pk["peak_id"].str.endswith("_A").to_numpy()[near].sum()) - 1
    assert TS._cooccurrence(pd.factorize(c)[0], np.array([k]))[0] < TS.CLUMP_MIN_COOCCUR
    after = _units(pk)
    assert len(np.unique(after[near])) == 2
    assert len(np.unique(after[pk["peak_id"].str.endswith("_A").to_numpy()])) == 1
    assert (TS.CLUMP_VALLEY_HWHM, TS.CLUMP_VALLEY_FRAC, TS.CLUMP_VALLEY_MIN_MODE) == (0.1, 1.0 / 3.0, 10)


def test_a_valley_needs_a_dense_mode_on_both_sides():
    # the valley is read against the SMALLER of the two sides' densest windows. A is a
    # dense ion (35 picks within +-0.1 HWHM, s000-s034); B a broad, sparse one (30 picks spread over
    # 0.9 HWHM, 2.3-3.2 HWHM above A, s030-s059), co-occurring in 5 spectra (co-occurrence under
    # CLUMP_MIN_COOCCUR); weak picks of other spectra bridge them every 4 ppm. B's side never holds
    # CLUMP_VALLEY_MIN_MODE picks in a window, so there is no density to read a valley against: the
    # unit stays whole (read against A's side alone, the bridge would be a valley and be cut)
    rng = np.random.default_rng(23)
    pa = iter(rng.permutation(np.linspace(-0.1, 0.1, 35)))
    pb = iter(rng.permutation(np.linspace(2.3, 3.2, 30)))
    rows = []
    for i in range(60):
        sid, t = f"s{i:03d}", T0 + pd.Timedelta(minutes=i)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0, height=5000.0, peak_id=f"{sid}_bg"))
        if i < 35:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + next(pa) * _hw(300.0), height=1e3,
                             peak_id=f"{sid}_A"))
        if i >= 30:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=300.0 + next(pb) * _hw(300.0), height=5e2,
                             peak_id=f"{sid}_B"))
    for j, x in enumerate(np.arange(0.1 + 0.064, 2.3, 0.064)):
        rows.append(dict(sample_item_id=f"x{j:02d}", datetime_utc=T0, mz=300.0 + x * _hw(300.0), height=30.0,
                         peak_id=f"x{j:02d}_Y"))
    pk = pd.DataFrame(rows)
    a, b = _ion(pk, "A"), _ion(pk, "B")
    assert len(np.unique(TS.bin_ids(pk, tol_ppm=TOL)[a | b])) == 1
    before = _units(pk, split=False)
    assert _resolved_same_spectrum_pairs(pk, before) == 5          # the pairs that ask for a cut
    after = _units(pk)
    assert len(np.unique(after[a | b])) == 1
    # the side windows: A's densest holds >= CLUMP_VALLEY_MIN_MODE picks, B's fewer
    m = np.sort(pk.loc[a | b | pk["peak_id"].str.endswith("_Y").to_numpy(), "mz"].to_numpy())
    w = TS.CLUMP_VALLEY_HWHM * _hw(300.0)
    win = np.searchsorted(m, m + w, "right") - np.searchsorted(m, m - w, "left")
    top_b = m >= 300.0 + 2.3 * _hw(300.0) - 1e-9
    assert win[~top_b].max() >= TS.CLUMP_VALLEY_MIN_MODE > win[top_b].max()
