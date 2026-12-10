"""Post-merge rules: the off-track stamp guard on Orbitrap-class batches (synthetic)."""
import numpy as np
import pandas as pd

from peaky.batch import timeseries as TS
from peaky.chem import chemistry as C
from peaky.chem.resolution import Resolution

RES = Resolution.from_r(180000)
ION = "C5H12NO3+"
THEO = C.ion_mass("C5H12NO3", 1)


def _peaks(offsets_ppm_heights, n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        for ppm, h in offsets_ppm_heights:
            rows.append({"sample_item_id": f"s{s}", "mz": THEO * (1 + (ppm + rng.normal(0, 0.2)) * 1e-6),
                         "height": h * 10 ** rng.normal(0, 0.05)})
    return pd.DataFrame(rows)


def _ledger(mz=THEO):
    return pd.DataFrame({"mz": [mz], "neutral_formula": ["C5H8O3"], "adduct": ["[M+NH4]+"], "tier": ["Assigned"],
                         "role": ["M0"], "ion_formula": [ION], "iso_label": [None], "stamp_source": ["M0"]})


def _stamp(peaks, led, offtrack=True, stats=None):
    ot = {"resolution": RES, "sigma_ppm": 0.25} if offtrack else None
    return TS.annotate_peaks(peaks, led, tol_ppm=6.0, offtrack=ot, stats=stats)


def test_brighter_track_eleven_ppm_away_loses_to_the_own_line():
    p = _peaks([(0.0, 1e3), (11.0, 3e3)])
    old = _stamp(p, _ledger(), offtrack=False)
    new = _stamp(p, _ledger())
    won_old = p.mz[old.ion_formula == ION]
    won_new = p.mz[new.ion_formula == ION]
    assert ((won_old - THEO) / THEO * 1e6).median() > 5        # today: the brighter wrong line
    assert len(won_new) == 40 and ((won_new - THEO) / THEO * 1e6).abs().max() < 2


def test_only_an_off_track_line_stamps_nothing_and_is_tabled():
    p = _peaks([(11.0, 3e3)])
    st = {}
    new = _stamp(p, _ledger(), stats=st)
    assert new.ion_formula.isna().all() and not new.dup_candidate.any()
    t = st["offtrack"]
    assert len(t) == 1 and bool(t.no_eligible_track.iloc[0])


def test_off_theory_anchor_is_listed_with_its_note():
    p = _peaks([(8.0, 3e3)])
    st = {}
    _stamp(p, _ledger(mz=THEO * (1 + 8e-6)), stats=st)
    t = st["offtrack"]
    assert t.anchor_ppm.iloc[0] > 7 and "anchor off theory" in t.note.iloc[0]


def _stamp_lowsig(p):
    return TS.annotate_peaks(p, _ledger(), tol_ppm=6.0, offtrack={"resolution": RES, "sigma_ppm": 0.05})


def test_a_line_is_kept_or_left_whole_never_cut():
    """The tracks are split at half a FWHM first and judged whole. A line whose
    centroids straddle the eligibility bound (half a FWHM = 2.78 ppm here) stays whole."""
    rng = np.random.default_rng(3)
    mz = THEO * (1 + (2.3 + rng.normal(0, 0.5, 200)) * 1e-6)   # mean 2.3 ppm, tail beyond 2.78
    p = pd.DataFrame({"sample_item_id": [f"s{i}" for i in range(200)], "mz": mz, "height": 1e3})
    new = _stamp_lowsig(p)
    assert (new.ion_formula == ION).sum() == 200
    mz2 = THEO * (1 + (3.4 + rng.normal(0, 0.5, 200)) * 1e-6)  # mean beyond the bound: left whole
    p2 = pd.DataFrame({"sample_item_id": [f"s{i}" for i in range(200)], "mz": mz2, "height": 1e3})
    assert (_stamp_lowsig(p2).ion_formula == ION).sum() == 0


def test_the_bound_is_half_a_fwhm():
    """FWHM(134) = 5.56 ppm at R 180k: a line at 0.36 FWHM is the ion's, one at 0.7 FWHM is not
    (pins OFFTRACK_FWHM = 0.5 against 0.25 and 1.0)."""
    assert (_stamp_lowsig(_peaks([(2.0, 1e3)])).ion_formula == ION).sum() == 40
    assert (_stamp_lowsig(_peaks([(3.9, 1e3)])).ion_formula == ION).sum() == 0


def test_two_resolved_lines_keep_their_identity():
    """The own line at theory and a brighter neighbour 6 ppm away (more than half a FWHM apart
    as tracks): the own line is stamped, the neighbour left."""
    p = _peaks([(0.0, 1e3), (6.0, 3e3)])
    new = _stamp(p, _ledger())
    won = p.mz[new.ion_formula == ION]
    assert len(won) == 40 and ((won - THEO) / THEO * 1e6).abs().max() < 1.5


def test_without_the_guard_the_stamp_is_unchanged():
    p = _peaks([(0.0, 1e3), (11.0, 3e3), (-4.0, 500.0)])
    a = TS.annotate_peaks(p, _ledger(), tol_ppm=6.0)
    b = _stamp(p, _ledger(), offtrack=False)
    pd.testing.assert_frame_equal(a, b)


def test_rows_without_an_ion_formula_are_not_guarded():
    p = _peaks([(5.0, 3e3)])
    led = _ledger().assign(ion_formula=[None], neutral_formula=[None], adduct=[None])
    new = _stamp(p, led)
    assert (new.role == "M0").sum() == 40


def test_an_unmeasured_scatter_falls_back_to_the_fwhm_bound():
    p = _peaks([(0.0, 1e3)])
    new = TS.annotate_peaks(p, _ledger(), tol_ppm=6.0, offtrack={"resolution": RES, "sigma_ppm": float("nan")})
    assert (new.ion_formula == ION).sum() == 40


# ---- where the guard runs in a batch -----------------------------------

def _record_batch(tmp_path, monkeypatch, resolution=None, force_restamp=False):
    """Run the isotopologue batch fixture with recorders on annotate_peaks, r3.after_merge,
    r3.finish and nonanalyte.label; `force_restamp` makes the end-of-run re-stamp fire (a rewritten
    per-file ledger) so a guarded stamp after the residual stage is always reached."""
    import sys
    from pathlib import Path
    from peaky.batch import assign_batch as AB
    from peaky.batch import r3 as R3
    sys.path.insert(0, str(Path(__file__).parent))
    import test_isotopologue_rows as TIR
    events = []
    orig_ap, orig_am, orig_run = TS.annotate_peaks, R3.after_merge, AB.run

    def ap(*a, **k):
        events.append(("stamp", k.get("offtrack")))
        return orig_ap(*a, **k)

    def am(*a, **k):
        events.append(("after_merge", k.get("orbitrap")))
        return orig_am(*a, **k)

    def run(*a, **k):
        if resolution is not None:
            k["resolving_power"] = resolution
        return orig_run(*a, **k)

    from peaky.batch import nonanalyte as NA
    from peaky.batch import iso_checks as IC
    orig_lab = NA.label

    def lab(*a, **k):
        events.append(("label", k.get("orbitrap")))
        return orig_lab(*a, **k)

    def am2(*a, **k):
        events.append(("labelled", k.get("labelled")))
        return am(*a, **k)

    if force_restamp:
        orig_rl = IC.release_ringing_lines

        def rl(ledgers, *a, **k):
            _s, g = orig_rl(ledgers, *a, **k)
            return set(_s) | {sorted(ledgers)[0]}, g
        monkeypatch.setattr(IC, "release_ringing_lines", rl)
    monkeypatch.setattr(TS, "annotate_peaks", ap)
    monkeypatch.setattr(R3, "after_merge", am2)
    monkeypatch.setattr(NA, "label", lab)
    monkeypatch.setattr(AB, "run", run)
    try:
        TIR.test_batch_parent_removed_by_the_element_signature_gate(tmp_path, monkeypatch)
    except AssertionError:
        if resolution is None and not force_restamp:
            raise
    finally:
        monkeypatch.undo()          # the next recorded batch starts from the real functions
    return events


def test_the_guard_never_touches_the_stamp_residual_selection_reads(tmp_path, monkeypatch):
    ev = _record_batch(tmp_path, monkeypatch)
    i = [k for k, (e, _v) in enumerate(ev) if e == "after_merge"][0]
    assert ev[i][1] is True                                         # an Orbitrap-class batch
    assert all(v is None for e, v in ev[:i] if e == "stamp")        # the merge's stamps: unguarded
    assert any(e == "stamp" and v is not None for e, v in ev[i:])   # the end-of-run stamps: guarded


def test_a_tof_batch_runs_neither_the_guard_nor_the_merged_ledger_rules(tmp_path, monkeypatch):
    from peaky.chem.resolution import Resolution as R
    ev = _record_batch(tmp_path, monkeypatch, resolution=R.from_dict({"coef": 0.02, "exponent": 1.0}))
    assert all(v is None for e, v in ev if e == "stamp")
    assert [v for e, v in ev if e == "after_merge"] == [False]


# ---- chained tracks, the split gap and the anchor rule ---------------------

def _cloud(spec, ppm_lo, ppm_hi, n, h, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"sample_item_id": [f"s{i % spec}" for i in range(n)],
                         "mz": THEO * (1 + rng.uniform(ppm_lo, ppm_hi, n) * 1e-6), "height": h})


def _line(spec, ppm, n_per, h, sd, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"sample_item_id": [f"s{i}" for i in range(spec) for _ in range(n_per)],
                         "mz": THEO * (1 + (ppm + rng.normal(0, sd, spec * n_per)) * 1e-6), "height": h})


def test_a_line_chained_to_a_neighbour_through_a_sparse_valley_is_recovered():
    """A nitrate batch's C8H2F5O2- case: the line at theory and a brighter one +5.6 ppm away, joined by a
    sparse tail; the chained track's mean is beyond half a FWHM, the re-split at a few sigma frees the
    line at theory."""
    p = pd.concat([_line(200, 0.0, 1, 1e3, 0.3, 1), _line(200, 5.6, 1, 2e3, 0.3, 2),
                   _cloud(200, 0.8, 4.8, 12, 300.0, 3)], ignore_index=True)
    new = TS.annotate_peaks(p, _ledger(), tol_ppm=6.0, offtrack={"resolution": RES, "sigma_ppm": 0.25})
    won = p.mz[new.ion_formula == ION]
    assert len(won) == 200 and ((won - THEO) / THEO * 1e6).median() < 0.5


def test_a_line_chained_through_a_dense_valley_is_recovered_at_the_valley():
    """A nitrate batch's C10H16N2O10^N- case: a continuum 0..+6 ppm with a density dip near +2 ppm; no gap of a
    few sigma exists, the valley cut separates the theory-side cluster."""
    rng = np.random.default_rng(4)
    parts = [_line(200, 0.6, 1, 600.0, 0.5, 5), _line(200, 4.6, 3, 2e3, 0.5, 6)]
    parts.append(_cloud(200, 1.6, 3.2, 60, 300.0, 7))
    p = pd.concat(parts, ignore_index=True)
    new = TS.annotate_peaks(p, _ledger(), tol_ppm=6.0, offtrack={"resolution": RES, "sigma_ppm": 0.25})
    won = p.mz[new.ion_formula == ION]
    assert len(won) > 100 and ((won - THEO) / THEO * 1e6).median() < 2.0


def test_the_tail_of_one_line_is_not_split_off():
    """A single line beyond the bound with a sparse tail reaching theory stays rejected whole: a part
    at theory must hold >= 10 % of the track (RESPLIT_MIN_SHARE)."""
    p = pd.concat([_line(300, 3.6, 1, 1e3, 0.3, 8), _cloud(300, 0.0, 1.0, 6, 200.0, 9)], ignore_index=True)
    new = TS.annotate_peaks(p, _ledger(), tol_ppm=6.0, offtrack={"resolution": RES, "sigma_ppm": 0.25})
    assert (new.ion_formula == ION).sum() == 0


def test_peaks_owned_by_a_nearer_known_row_are_not_taken():
    """A urea batch's C5H15N2O3+ case: the per-file ledgers flagged the peaks AT theory as an artifact (a
    known row exactly there), the row's trace sits +9 ppm away: the guard rejects the +9 ppm line and
    cannot take the artifact's peaks -- the row stamps nothing (documented, not a stranding)."""
    p = pd.concat([_line(40, 0.1, 1, 500.0, 0.1, 10), _line(40, 9.2, 1, 300.0, 0.1, 11)], ignore_index=True)
    led = pd.concat([_ledger(mz=THEO * (1 + 9.2e-6)),
                     pd.DataFrame({"mz": [THEO * (1 + 0.1e-6)], "role": ["artifact"], "stamp_source": ["observed"],
                                   "ion_formula": [None], "iso_label": [None]})], ignore_index=True)
    new = TS.annotate_peaks(p, led, tol_ppm=6.0, offtrack={"resolution": RES, "sigma_ppm": 0.25})
    assert (new.ion_formula == ION).sum() == 0
    assert (new.role == "artifact").sum() == 40


def test_tracks_split_at_half_a_fwhm_not_at_the_stamp_halfwindow():
    """R 400k -> half FWHM 1.25 ppm < the consensus half-window (2 ppm at 6 ppm): two lines
    1.6 ppm apart are two tracks; the brighter beyond the bound is not the ion's."""
    res = Resolution.from_r(400000)
    p = pd.concat([_line(40, 0.0, 1, 1e3, 0.05, 12), _line(40, 1.6, 1, 1.5e3, 0.05, 13)], ignore_index=True)
    new = TS.annotate_peaks(p, _ledger(), tol_ppm=6.0, offtrack={"resolution": res, "sigma_ppm": 0.05})
    won = p.mz[new.ion_formula == ION]
    assert len(won) == 40 and ((won - THEO) / THEO * 1e6).abs().max() < 0.5


def test_the_theory_track_keeps_the_anchor_against_a_brighter_eligible_one():
    """Two eligible tracks (3 sigma bound 1.8 ppm > half FWHM): the one at theory keeps the anchor
    against a 1.5x brighter one at +1.6 ppm (ANCHOR_MARGIN 2)."""
    res = Resolution.from_r(400000)
    p = pd.concat([_line(40, 0.0, 1, 1e3, 0.05, 14), _line(40, 1.6, 1, 1.5e3, 0.05, 15)], ignore_index=True)
    new = TS.annotate_peaks(p, _ledger(), tol_ppm=6.0, offtrack={"resolution": res, "sigma_ppm": 0.6})
    won = p.mz[new.ion_formula == ION]
    assert len(won) == 40 and ((won - THEO) / THEO * 1e6).abs().max() < 0.5


def test_the_guard_runs_on_the_orbitrap_class_only_even_on_the_late_restamp(tmp_path, monkeypatch):
    """With the end-of-run re-stamp forced, every stamp of a TOF batch is unguarded, and the
    Orbitrap batch's late re-stamp is guarded."""
    from peaky.chem.resolution import Resolution as R
    ev = _record_batch(tmp_path / "tof", monkeypatch, resolution=R.from_dict({"coef": 0.02, "exponent": 1.0}),
                       force_restamp=True)
    i = [k for k, (e, _v) in enumerate(ev) if e == "after_merge"][0]
    assert any(e == "stamp" for e, _v in ev[i:])                     # a stamp after the residual stage ran
    assert all(v is None for e, v in ev if e == "stamp")
    ev2 = _record_batch(tmp_path / "orbi", monkeypatch, force_restamp=True)
    j = [k for k, (e, _v) in enumerate(ev2) if e == "after_merge"][0]
    assert sum(1 for e, v in ev2[j:] if e == "stamp" and v is not None) >= 2   # after_merge + the late re-stamp


def test_the_end_of_run_labels_take_the_batch_class(tmp_path, monkeypatch):
    """r3.finish hands nonanalyte.label the batch's resolved class -- False on a TOF
    (no side bands / harmonics), True on the Orbitrap batch."""
    from peaky.chem.resolution import Resolution as R
    ev = _record_batch(tmp_path / "tof", monkeypatch, resolution=R.from_dict({"coef": 0.02, "exponent": 1.0}))
    assert [v for e, v in ev if e == "label"] == [False]
    ev2 = _record_batch(tmp_path / "orbi", monkeypatch)
    assert [v for e, v in ev2 if e == "label"] == [True]


def test_the_15n_pool_runs_on_15n_nitrate_profiles_only(tmp_path, monkeypatch):
    """The 14N nitrate fixture runs no pool; the predicate is True only for '^NO3' adducts."""
    from peaky.batch import r3 as R3
    from peaky.chem import profiles as PR
    ev = _record_batch(tmp_path, monkeypatch)
    assert [v for e, v in ev if e == "labelled"] == [False]
    assert R3.wp5_profile(PR.resolve("NO3_15N").adducts)
    assert not R3.wp5_profile(PR.resolve("NH4_15N").adducts)
    assert not R3.wp5_profile(PR.resolve("NO3").adducts) and not R3.wp5_profile(PR.resolve("Ur").adducts)


def test_after_merge_restamps_once_with_the_guard_before_its_rules():
    """On an Orbitrap batch after_merge re-stamps first (the guard's start), on a TOF it does not."""
    from peaky.batch import r3 as R3
    calls = []

    def ss(merged, aux, tol, tracks):
        calls.append(len(merged))
        return {"ts_annot": None, "offtrack_state": "on"}
    for orbi, n in ((True, 1), (False, 0)):
        calls.clear()
        res_m = {"merged": _ledger(), "ts_annot": pd.DataFrame({"mz": [1.0]}), "stamp_inputs": (None, None, None),
                 "stamp_tol": 6.0}
        R3.after_merge(res_m, ss, "/nonexistent", orbitrap=orbi, sigma_ppm=0.2, log=lambda *a: None)
        assert len(calls) == n
