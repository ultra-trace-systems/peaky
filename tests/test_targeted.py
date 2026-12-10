"""Targeted assignment (assignment/targeted.py).

A targeted run (`assign.run(target_windows=...)`) proposes formulas after the calibration only for
peaks inside the search windows of its targets (each target span +- the isotope envelope +- the
partners under the run's channels); every peak of the file stays visible to the scoring, isotope
and competitor tests, and the returned ledger names only what it searched ('unsearched' rows).

Pinned here:
  * the windows: span, isotope bands both ways, partner steps (one step), nothing between;
  * the admission seam: the gated sites honour `in_target`, pass 1 does not;
  * the ledger a targeted run returns: closed over isotope links, 'unsearched' rows carry no
    reading and validate, tags on every row; a full run carries none of it;
  * synthetic equivalence on the REAL offline pipeline: the target lines read the same (ion,
    neutral, tier, level) as in the full run of the same spectrum; a target's isotope line and its
    unresolved neighbour, both outside the windows, still feed its reading;
  * the batch side: the extra picks get the units they newly hold (sampling.pick_targets), the
    cover files are called exactly as before, a targeted file's silence about an ion it never
    searched is not counted against it (align's n_files_searched), the ledgers carry the tags;
  * the merge scope (a fixed point) and the batch consumers that read the merge view, rebuilt after the
    per-file rewrite; clustering's unassigned bins and the PDF's role tables read the view too.

Offline: no network.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mascope_tools.composition.heuristic_filter import anchor_on_monoisotopic, predict_isotopes  # noqa: E402

from peaky.assignment import admission as ADM  # noqa: E402
from peaky.assignment import assign as A  # noqa: E402
from peaky.assignment import certified_neutral as CN  # noqa: E402
from peaky.assignment import ledger as L  # noqa: E402
from peaky.assignment import passes as P  # noqa: E402
from peaky.assignment import targeted as TG  # noqa: E402
from peaky.batch import assign_batch as AB  # noqa: E402
from peaky.batch import sampling as SS  # noqa: E402
from peaky.chem import chemistry as C  # noqa: E402
from peaky.io import io_mascope as IO  # noqa: E402


# --------------------------------------------------------------------------- the windows
def test_a_window_holds_the_span_and_its_isotope_envelope_both_ways():
    m = 250.0
    w = TG.search_windows([[m, m]], adducts=["[M-H]-"])
    probe = {"itself": m, "13C": m + 1.003355, "15N": m + 0.997035, "34S": m + 1.995796,
             "81Br": m + 1.997953, "13C2": m + 2.00671, "81Br2": m + 3.995906, "parent of 13C": m - 1.003355,
             "parent of 34S": m - 1.995796, "ion-only [M]-.": m + 1.007825, "+5 ppm": m * (1 + 5e-6)}
    inside = TG.in_windows(list(probe.values()), w)
    assert inside.all(), {k: bool(v) for k, v in zip(probe, inside)}
    outside = TG.in_windows([m + 0.5, m + 1.05, m - 0.95, m + 2.1, m * (1 + 12e-6), m + 5.02], w)
    assert not outside.any(), outside


def test_a_window_holds_the_partners_under_the_run_s_channels_and_their_envelopes_one_step_only():
    ad = ["[M-H]-", "[M+Br]-"]
    step = C.ADDUCT_SHIFTS["[M+Br]-"] - C.ADDUCT_SHIFTS["[M-H]-"]
    d = TG.partner_deltas(ad)
    assert np.allclose(sorted(d), sorted([step, -step]))
    m = 300.0
    w = TG.search_windows([[m, m]], adducts=ad)
    assert TG.in_windows([m + step, m - step, m + step + 1.003355, m - step + 1.997953], w).all()
    assert not TG.in_windows([m + 2 * step, m + step / 2], w).any()
    # a molecular reagent's cluster orders are partners too (the certified-neutral pass's channels)
    d_u = TG.partner_deltas(["[M+H]+", "[M+(CH4N2O)H]+"], "urea")
    urea = C.neutral_mass("CH4N2O")
    assert np.isclose(np.abs(d_u), urea, atol=1e-4).any() and np.isclose(np.abs(d_u), 2 * urea, atol=1e-4).any()


def test_the_series_neighbourhood_holds_up_to_depth_unit_steps_under_every_partner_without_isotope_bands():
    """THE SERIES NEIGHBOURHOOD: a target's homologous neighbours -- sums of up to `series_depth`
    signed steps of pass 2's units -- are searched in every channel, +- the span tolerance only."""
    from peaky.assignment import series_gka as G
    m = 300.0
    ch2, o, co = G.unit_mass("CH2"), G.unit_mass("O"), G.unit_mass("CO")
    w = TG.search_windows([[m, m]], adducts=["[M-H]-"], series=("CH2", "O", "CO"), series_depth=2)
    near = [m - ch2, m + ch2, m - 2 * ch2, m + o + co, m - o + ch2, m + 2 * co]
    assert TG.in_windows(near, w).all(), dict(zip(near, TG.in_windows(near, w)))
    assert not TG.in_windows([m - 3 * ch2, m + 3 * o, m - ch2 + 1.003355, (m + ch2) * (1 + 12e-6)], w).any()
    # under a second channel the neighbours are searched as that channel's ions too
    w2 = TG.search_windows([[m, m]], adducts=["[M-H]-", "[M+NO3]-"], series=("CH2",), series_depth=1)
    d = C.ADDUCT_SHIFTS["[M+NO3]-"] - C.ADDUCT_SHIFTS["[M-H]-"]
    assert TG.in_windows([m - ch2 + d, m + ch2 - d], w2).all()
    # depth 0 / no units: the windows of before
    base = TG.search_windows([[m, m]], adducts=["[M-H]-"])
    assert np.array_equal(TG.search_windows([[m, m]], adducts=["[M-H]-"], series=("CH2",), series_depth=0), base)
    assert TG.series_shifts((), 3).size == 0
    assert len(TG.series_shifts(("CH2",), 3)) == 6           # +-1, +-2, +-3 CH2
    # the units are pass 2's: + the siloxane rung / CF2 with those families
    assert TG.series_units(None) == tuple(G.ORGANIC_UNITS)
    from types import SimpleNamespace
    assert TG.series_units(SimpleNamespace(pass3_families=("siloxane", "fluorinated")))[-2:] == ("C2H6OSi", "CF2")


def test_in_windows_and_merge_intervals_at_their_edges():
    w = TG.merge_intervals([[3.0, 4.0], [1.0, 2.0], [1.5, 2.5], [5.0, 5.0]])
    assert w.tolist() == [[1.0, 2.5], [3.0, 4.0], [5.0, 5.0]]
    assert TG.in_windows([1.0, 2.5, 2.6, 3.0, 4.0, 4.01, 5.0, 0.99, np.nan], w).tolist() == \
        [True, True, False, True, True, False, True, False, False]
    assert TG.in_windows([1.0], np.zeros((0, 2))).tolist() == [False]
    assert TG.search_windows(None, adducts=["[M-H]-"]).shape == (0, 2)


# --------------------------------------------------------------------------- the admission seam
def _ledger(rows):
    return L.new_ledger(pd.DataFrame(rows, columns=["peak_id", "mz", "height"]))


def test_admissible_ands_the_window_column_unless_asked_not_to():
    led = _ledger([("a", 200.0, 1e4), ("b", 300.0, 1e4), ("c", 400.0, 1.0)])
    cfg = P.PassConfig(height_cutoff_cps=100)
    assert dict(zip(led["peak_id"], ADM.admissible(led, cfg))) == {"a": True, "b": True, "c": False}   # a full run
    TG.stamp(led, TG.search_windows([[200.0, 200.0], [400.0, 400.0]], adducts=["[M-H]-"]))
    pid = led["peak_id"].tolist()
    assert dict(zip(pid, led[ADM.TARGET_COL])) == {"a": True, "b": False, "c": True}
    assert dict(zip(pid, ADM.admissible(led, cfg))) == {"a": True, "b": False, "c": False}   # window AND a path
    assert dict(zip(pid, ADM.admissible(led, cfg, targeted=False))) == {"a": True, "b": True, "c": False}
    from peaky.assignment.passes import directors as D
    assert D._target_peaks(led, cfg)["peak_id"].tolist() == ["a"]
    assert D._target_peaks(led, cfg, targeted=False)["peak_id"].tolist() == ["a", "b"]


def test_pass1_asks_for_the_whole_file_and_the_later_gated_sites_do_not():
    import inspect
    from peaky.assignment.passes import directors as D
    src = inspect.getsource(D.run_pass1)
    assert "_target_peaks(ledger, cfg, targeted=False)" in src
    for fn in (D.run_pass2, D.run_pass3):
        assert "_target_peaks(ledger, cfg)" in inspect.getsource(fn)


def test_a_certificate_is_scored_only_with_a_member_in_a_window():
    hits = (CN.ChannelHit("x", 200.0, "[M-H]-", 0, 201.0), CN.ChannelHit("y", 280.0, "[M+Br]-", 0, 201.0))
    cert = CN.Certificate(core_mass=201.0, hits=hits, n_channels=2, spread_mda=0.1)
    assert TG.certificate_in_windows(cert, {"y"}) and not TG.certificate_in_windows(cert, {"z"})


# --------------------------------------------------------------------------- the ledger it returns
def test_finalize_keeps_the_searched_rows_closed_over_isotope_links_and_clears_the_rest():
    led = _ledger([("m", 200.0, 1e5), ("m1", 201.003, 1e4), ("o", 300.0, 1e5), ("o1", 301.003, 1e4),
                   ("u", 350.0, 1e3)])
    for pid, nf in (("m", "C8H14O4"), ("o", "C12H20O6")):
        L.commit_assignment(led, pid, neutral_formula=nf, adduct="[M-H]-", ion_score=0.9, pass_no=1,
                            method="cheminfo+grid", confidence="Good", commentary="t")
    L.attach_isotopologue(led, "m1", "m", iso_label="13C", iso_match_score=0.9)
    L.attach_isotopologue(led, "o1", "o", iso_label="13C", iso_match_score=0.9)
    led[ADM.TARGET_COL] = led["peak_id"].eq("m1").to_numpy()     # only m's 13C line is in a window
    rec = TG.finalize(led, peak_cols=["peak_id", "mz", "height"])
    assert rec == {"n_searched": 2, "n_unsearched": 3}
    by = led.set_index("peak_id")
    assert by.loc["m", "role"] == "M0" and by.loc["m1", "role"] == "iso_child"    # the parent came along
    assert (by.loc[["o", "o1", "u"], "role"] == L.ROLE_UNSEARCHED).all()
    assert by.loc[["o", "o1"], ["neutral_formula", "parent_peak_id", "commentary"]].isna().all().all()
    assert by.loc["o", "height"] == 1e5 and by.loc["o1", "mz"] == 301.003           # the peaks stay
    assert led[TG.TAGGED_COL].all() and by.loc[["m", "m1", "o", "o1", "u"], ADM.TARGET_COL].tolist() == \
        [True, True, False, False, False]
    assert L.validate(led) == []
    st = L.stats(led)
    assert st["by_role"][L.ROLE_UNSEARCHED] == 3
    assert L.ROLE_UNSEARCHED not in L.stats(_ledger([("a", 1.0, 1.0)]))["by_role"]   # a full run's stats


# --------------------------------------------------------------------------- the real pipeline, offline
SNAP = {"score_version": IO.SCORE_VERSION, "sigma_ppm": 0.58, "mu_ppm": 0.0, "sigma_source": "fitted",
        "mu_source": "fitted", "fitted_anchors": 23, "mz_tolerance_ppm": 5.0, "abundance_floor": 0.02,
        "instrument_type": "orbi", "has_signal_to_noise": True}
#: two homologous acid series (pass 2 grows CH2 steps between them) with full isotope envelopes
NEUT = [f"C{n}H{2 * n - 2}O4" for n in range(5, 25)] + [f"C{n}H{2 * n - 4}O6" for n in range(14, 26)]
TARGETS = ["C9H16O4", "C15H28O4", "C20H36O6"]
AD = ["[M+NO3]-", "[M-H]-"]   # the nitrate profile's channels: every target's partner is searched too
# an Orbitrap-class MEASURED width model (R 183k at m/z 200, FWHM ~ m^1.52): the per-file evidence level
# is assessed (a declared R reads NA), and a line 10 ppm off sits ~4 HWHM away ('resolved', not 'isolated')
from peaky.chem.resolution import Resolution  # noqa: E402
R_DECLARED = Resolution.from_dict({"coef": 3.40487e-07, "exponent": 1.5235, "offset": 0.0, "source": "measured"})
NEIGHBOUR_PPM = 10.0          # outside the 6 ppm span tolerance: not in any window


def _spectrum(seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    # every neutral as [M-H]-; the O6 series also as its nitrate cluster [M+NO3]- (a partner channel)
    ions = [(k, nf, "[M-H]-") for k, nf in enumerate(NEUT)] + \
           [(100 + k, nf, "[M+NO3]-") for k, nf in enumerate(NEUT) if nf.endswith("O6")]
    for k, nf, ad in ions:
        cnt = dict(C.parse_formula(nf))
        if ad == "[M-H]-":
            cnt["H"] -= 1
        else:
            cnt["N"] = cnt.get("N", 0) + 1
            cnt["O"] = cnt.get("O", 0) + 3
        ion = C.format_formula({a: v for a, v in cnt.items() if v > 0})
        mzs, ints, _ = anchor_on_monoisotopic(*predict_isotopes(ion, -1))
        base = 2e5 * (0.3 + rng.random()) * (1.0 if ad == "[M-H]-" else 0.4)
        for i, (m, h) in enumerate(zip(mzs, ints)):
            hh = h / ints[0] * base
            if hh < 300:
                continue
            rows.append({"peak_id": f"p{k}_{i}", "mz": m * (1 + rng.normal(0, 0.15) * 1e-6), "height": hh,
                         "area": hh, "signal_to_noise": hh / 30.0})
    # an unresolved neighbour of the first target, 10 ppm above it, at a fifth of its height
    t0 = C.ion_mz(TARGETS[0], "[M-H]-")
    h0 = max(r["height"] for r in rows if abs(r["mz"] - t0) < 1e-3)
    rows.append({"peak_id": "nb", "mz": t0 * (1 + NEIGHBOUR_PPM * 1e-6), "height": h0 / 5, "area": h0 / 5,
                 "signal_to_noise": h0 / 150})
    for j, m in enumerate(rng.uniform(150, 450, 30)):          # unexplained clutter
        rows.append({"peak_id": f"n{j}", "mz": m, "height": 400 + 300 * rng.random(), "area": 500.0,
                     "signal_to_noise": 15.0})
    return pd.DataFrame(rows).sort_values("mz").reset_index(drop=True)


_RUNS: dict = {}


def _run(sid, target_windows=None):
    if sid not in _RUNS:
        try:
            _RUNS[sid] = A.run(sid, context="ambient-air", cfg=P.PassConfig(height_cutoff_cps=200),
                               peaks=_spectrum(), adducts=AD, reagent_profile="NO3", scoring=SNAP, use_cache=False,
                               log=lambda *a: None, resolving_power=R_DECLARED, target_windows=target_windows)
        finally:
            IO.unregister_offline_sample(sid)
    return _RUNS[sid]


def _tmz():
    m = np.asarray([C.ion_mz(n, "[M-H]-") for n in TARGETS])
    return np.c_[m, m]


READING = ["role", "neutral_formula", "adduct", "ion_formula", "tier", "evidence_level", "parent_peak_id"]


def _lines(led, mz):
    """The rows of `led` on the target spans (+- the window's span tolerance), by peak id."""
    m = pd.to_numeric(led["mz"], errors="coerce").to_numpy(dtype=float)
    on = np.zeros(len(led), dtype=bool)
    for lo, hi in mz:
        on |= (m >= lo * (1 - 6e-6)) & (m <= hi * (1 + 6e-6))
    return led[on].set_index("peak_id")


def test_a_full_run_is_unchanged_no_window_column_no_tag_no_record():
    full = _run("tg-full")
    led = full["ledger"]
    assert ADM.TARGET_COL not in led.columns and TG.TAGGED_COL not in led.columns
    assert "targeted" not in full["stats"] and "search_windows" not in full
    assert L.ROLE_UNSEARCHED not in set(led["role"])


def test_target_lines_read_the_same_targeted_as_in_the_full_run():
    full, tgt = _run("tg-full"), _run("tg-targeted", _tmz())
    a, b = _lines(full["ledger"], _tmz()), _lines(tgt["ledger"], _tmz())
    assert len(a) == len(TARGETS) and list(a.index) == list(b.index)
    assert (a["role"] == "M0").all() and set(a["neutral_formula"]) == set(TARGETS)
    assert a["evidence_level"].notna().all() and a["tier"].notna().all()     # the level is assessed (measured model)
    pd.testing.assert_frame_equal(a[READING].astype(str), b[READING].astype(str))
    st = tgt["stats"]["targeted"]
    assert st["n_targets"] == 3 and st["n_in_target"] < st["n_peaks"] and st["n_unsearched"] > 0
    assert st["wall_s"] >= 0 and len(tgt["search_windows"]) == st["n_windows"]
    led = tgt["ledger"]
    assert led[TG.TAGGED_COL].all()
    un = led[led["role"] == L.ROLE_UNSEARCHED]
    assert len(un) and un["neutral_formula"].isna().all() and un["ion_formula"].isna().all()
    assert tgt["problems"] == [] and L.validate(led) == []
    # the target's partner under the other channel (C20H36O6 [M+NO3]-, 63 Da up) is searched and reads the same
    fl, tl = full["ledger"].set_index("peak_id"), led.set_index("peak_id")
    pp = fl.index[(fl["role"] == "M0") & (fl["neutral_formula"] == "C20H36O6") & (fl["adduct"] == "[M+NO3]-")]
    assert len(pp) == 1 and bool(tl.loc[pp[0], ADM.TARGET_COL])
    assert tl.loc[pp[0], READING].astype(str).tolist() == fl.loc[pp[0], READING].astype(str).tolist()
    # the whole-file grid ran: the calibration backbone is the full run's
    assert tgt["summaries"]["pass1"]["committed"] == full["summaries"]["pass1"]["committed"]
    # the run searched each target's series neighbourhood (cfg.series_max_iter steps of pass 2's units):
    # C9H16O4's CH2 neighbours C8H14O4 / C10H18O4, three steps down C6H10O4, as [M-H]- ions
    w = np.asarray(tgt["search_windows"])
    nb = [C.ion_mz(f, "[M-H]-") for f in ("C8H14O4", "C10H18O4", "C6H10O4")]
    assert TG.in_windows(nb, w).all(), nb
    # THE MERGE SCOPE: the target lines, their isotope lines and the [M+NO3]- partner speak for
    # the batch; searched rows of other neutrals do not (they stay readings of the file's own ledger)
    sc = tl[TG.MERGE_COL].astype(bool)
    assert sc.loc[b.index].all() and bool(sc.loc[pp[0]])
    assert set(tl.loc[sc & (tl["role"] == "M0"), "neutral_formula"]) == set(TARGETS)
    assert tgt["stats"]["targeted"]["n_merge_scope"] == int(sc.sum())
    other = tl.index[tl[ADM.TARGET_COL].astype(bool) & ~sc & (tl["role"] == "M0")]
    assert len(other) and (TG.merge_view(led).set_index("peak_id").loc[other, "role"] == L.ROLE_UNSEARCHED).all()


def test_a_target_s_isotope_line_and_neighbour_outside_every_window_still_feed_its_reading(monkeypatch):
    # no isotope envelope at all: the targets' own 13C lines lie OUTSIDE the windows
    monkeypatch.setattr(TG, "ISO_K_MAX", 0)
    full = _run("tg-full")
    tgt = A.run("tg-noenv", context="ambient-air", cfg=P.PassConfig(height_cutoff_cps=200), peaks=_spectrum(),
                adducts=AD, reagent_profile="NO3", scoring=SNAP, use_cache=False, log=lambda *a: None,
                resolving_power=R_DECLARED, target_windows=_tmz())
    IO.unregister_offline_sample("tg-noenv")
    w = np.asarray(tgt["search_windows"])
    fl, tl = full["ledger"].set_index("peak_id"), tgt["ledger"].set_index("peak_id")
    for nf in TARGETS:
        pid = fl.index[(fl["role"] == "M0") & (fl["neutral_formula"] == nf)][0]
        kids = fl.index[(fl["role"] == "iso_child") & (fl["parent_peak_id"] == pid)]
        assert len(kids) and not TG.in_windows(fl.loc[kids, "mz"], w).any()
        # the isotope line was scored and attached although no window holds it ...
        assert (tl.loc[kids, "role"] == "iso_child").all() and (tl.loc[kids, "parent_peak_id"] == pid).all()
        assert tl.loc[pid, "ion_score"] == pytest.approx(fl.loc[pid, "ion_score"], abs=1e-9)
        assert tl.loc[pid, READING].astype(str).tolist() == fl.loc[pid, READING].astype(str).tolist()
    # ... and the neighbour 10 ppm off, outside every window, still sets the first target's separability
    assert not TG.in_windows([fl.loc["nb", "mz"]], w).any() and tl.loc["nb", "role"] == L.ROLE_UNSEARCHED
    pid0 = fl.index[(fl["role"] == "M0") & (fl["neutral_formula"] == TARGETS[0])][0]
    assert fl.loc[pid0, "resolvability"] in ("blended", "resolved", "unresolvable")
    assert (tl.loc[pid0, ["resolvability", "sep_hwhm"]].astype(str).tolist()
            == fl.loc[pid0, ["resolvability", "sep_hwhm"]].astype(str).tolist())


def test_a_non_target_line_the_full_run_reads_is_not_a_reading_of_the_targeted_run():
    full, tgt = _run("tg-full"), _run("tg-targeted", _tmz())
    fl, tl = full["ledger"].set_index("peak_id"), tgt["ledger"].set_index("peak_id")
    m0 = fl.index[fl["role"] == "M0"]
    far = [p for p in m0 if not bool(tl.loc[p, ADM.TARGET_COL])]      # not in the searched set
    # (the two homologous series of this spectrum sit largely inside the targets' series neighbourhoods)
    assert len(far) >= 5 and not TG.in_windows(fl.loc[far, "mz"], np.asarray(tgt["search_windows"])).any()
    assert (tl.loc[far, "role"] == L.ROLE_UNSEARCHED).all()
    assert tl.loc[far, ["neutral_formula", "tier", "evidence_level"]].isna().all().all()


# --------------------------------------------------------------------------- the batch side
def test_pick_targets_are_the_units_each_pick_newly_holds_in_pick_order():
    t0 = pd.Timestamp("2026-06-01T00:00:00Z")
    rows = []
    spec = {"c": {200.0: 1000.0, 300.0: 10.0}, "x": {200.0: 1000.0, 300.0: 1000.0, 400.0: 1000.0},
            "y": {300.0: 1000.0, 400.0: 1000.0, 500.0: 1000.0}}
    for i, (sid, mzh) in enumerate(spec.items()):
        rows += [dict(sample_item_id=sid, datetime_utc=t0 + pd.Timedelta(minutes=i), mz=m, height=h,
                      signal_to_noise=h / 10.0) for m, h in mzh.items()]
    tab = pd.DataFrame(rows)
    rule = SS.bright_rule(tab, brightness=tab["signal_to_noise"].to_numpy(dtype=float))
    t = SS.pick_targets(rule, ["x", "y"], before=["c"])
    assert t["x"]["unit_mz"].round(3).tolist() == [300.0, 400.0]      # 200 was held by the cover
    assert t["y"]["unit_mz"].round(3).tolist() == [500.0]             # 300 / 400 held by x before it
    assert list(t["x"].columns) == SS.PICK_TARGET_COLS
    assert SS.pick_targets(None, ["x"]) == {}


def test_align_counts_a_targeted_file_only_where_it_searched():
    def m0(rows):
        return pd.DataFrame(rows, columns=["mz", "neutral_formula", "adduct", "tier", "ion_score"])
    per_file = {"a": m0([(200.0, "C8H14O4", "[M-H]-", "Assigned", 0.9), (300.0, "C12H20O6", "[M-H]-", "Assigned", 0.9)]),
                "b": m0([(200.0, "C8H14O4", "[M-H]-", "Assigned", 0.9), (300.0, "C12H20O6", "[M-H]-", "Assigned", 0.9)]),
                "t": m0([(300.0, "C12H20O6", "[M-H]-", "Assigned", 0.9)])}
    searched = {"a": None, "b": None, "t": [[299.9, 300.1]]}
    merged, _ = AB.align(per_file, searched=searched)
    r200 = merged[merged["mz"].round(1) == 200.0].iloc[0]
    r300 = merged[merged["mz"].round(1) == 300.0].iloc[0]
    # 200 is in both files that searched it: t never searched it, so its silence counts for nothing
    assert (r200["n_files"], r200["n_files_searched"], r200["n_files_targeted"]) == (2, 2, 0)
    assert (r300["n_files"], r300["n_files_searched"], r300["n_files_targeted"]) == (3, 3, 1)
    # a targeted file that searched an ion and did not read it IS counted (absence where it looked)
    merged2, _ = AB.align({**per_file, "t": m0([])}, searched=searched)
    assert merged2[merged2["mz"].round(1) == 300.0].iloc[0]["n_files_searched"] == 3
    # without targeted files the columns are left out (as before targeted assignment)
    merged3, _ = AB.align(per_file, searched={"a": None, "b": None, "t": None})
    assert "n_files_searched" not in merged3.columns
    assert "n_files_searched" not in AB.align(per_file)[0].columns


# a staged batch: cover a0 / a1 (k_max 2), residual picks z1 / z2 each bright in one unit
_T0 = pd.Timestamp("2026-06-01T00:00:00Z")
_BG = list(range(100, 120))


def _table():
    spec = {}
    bg = {m: 500.0 for m in _BG}
    for i in range(3):
        blk = {m: 500.0 for m in range(200 + 20 * i, 220 + 20 * i)}
        spec[f"a{i}"] = {**bg, **blk}
        spec[f"b{i}"] = {**bg, **blk}
    spec["z1"] = {**bg, 500: 5000.0, 501: 600.0, 502: 1000.0}
    spec["z2"] = {**bg, 500: 1000.0, 501: 600.0, 502: 5000.0}
    rows = []
    for i, (sid, mzh) in enumerate(spec.items()):
        rows += [dict(sample_item_id=sid, sample_item_name=f"n_{sid}", datetime_utc=_T0 + pd.Timedelta(minutes=10 * i),
                      mz=float(m), height=float(h)) for m, h in mzh.items()]
    return pd.DataFrame(rows)


_CALLS: list = []
_F = "C10H16O5"


def _fake_run(sid, context="ambient-air", **kw):
    """assign.run stand-in that honours target_windows the way the real one does: a ledger of the
    file's peaks, every one committed; targeted -> stamp + finalize + the windows back."""
    _CALLS.append((sid, kw.get("target_windows")))
    tab = _table()
    sub = tab[tab["sample_item_id"] == sid].reset_index(drop=True)
    led = L.new_ledger(pd.DataFrame({"peak_id": [f"{sid}_{i}" for i in range(len(sub))], "mz": sub["mz"],
                                     "height": sub["height"]}))
    for pid in led["peak_id"]:
        L.commit_assignment(led, pid, neutral_formula=_F, adduct="[M-H]-", ion_formula="C10H15O5-",
                            ion_score=0.9, compound_score=0.9, ppm_error=0.1, pass_no=1,
                            method="cheminfo+grid", confidence="High", commentary="stub")
    from peaky.assignment import tiers as T
    T.apply_tiers(led)
    out = {"ledger": led, "stats": {"noise_edge_cps": 500.0, "height_gate_cps": 500.0}, "plausibility_audit": []}
    tw = kw.get("target_windows")
    if tw is not None:
        w = TG.search_windows(tw, adducts=kw.get("adducts") or ["[M-H]-"])
        rec = TG.stamp(led, w)
        rec.update(TG.finalize(led, peak_cols=["peak_id", "mz", "height"]), n_targets=len(TG.target_spans(tw)),
                   wall_s=0.5)
        out["stats"]["targeted"] = rec
        out["search_windows"] = w.tolist()
    return out


@pytest.fixture
def staged(monkeypatch):
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pd.DataFrame(
        {"peak_id": ["p1"], "mz": [250.0], "height": [1.0e5]}))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A, "run", _fake_run)
    _CALLS.clear()

    def go(d, tab=None, **kw):
        tab = _table() if tab is None else tab
        AB.run(peaks=tab, ts_peaks=tab, reagent="Br", batch="test batch", out_dir=d, k_min=2, k_max=2,
               min_gain=0.0, log=lambda *a: None, resolving_power=100_000, n_jobs=1, **kw)
        return json.load(open(os.path.join(d, "batch_summary.json")))
    return go


def test_the_residual_picks_run_targeted_on_the_units_they_newly_hold_and_the_cover_runs_full(staged):
    with tempfile.TemporaryDirectory() as d:
        summ = staged(d)
        calls = dict(_CALLS)
        assert [s for s, _ in _CALLS] == ["a0", "a1", "z1", "z2"]
        assert calls["a0"] is None and calls["a1"] is None                 # cover: called as before
        for sid, unit in (("z1", 500.0), ("z2", 502.0)):
            # the unit the residual cover took the pick for (covered_by), whether or not z1 holds 502 dimmer
            spans = np.asarray(calls[sid])
            assert ((spans[:, 0] <= unit) & (unit <= spans[:, 1])).any(), (sid, spans)
            assert not ((spans[:, 0] <= 100.0) & (100.0 <= spans[:, 1])).any()    # nothing the cover held
        rec = summ["selection"]["targeted"]
        assert rec["enabled"] and rec["applied"] and rec["n_picks"] == 2
        assert [(p["sample_id"], p["stage"]) for p in rec["picks"]] == [("z1", "residual"), ("z2", "residual")]
        assert all(p["n_targets"] >= 1 for p in rec["picks"])
        assert all(p["n_windows"] and p["n_searched"] < p["n_peaks"] for p in rec["picks"])
        assert set(rec["wall"]["per_pick_s"]) == {"z1", "z2"} and rec["wall"]["cover_median_s"] is not None
        # the wall time left the per-file stats (wall-clock stays out of the reproducible record)
        assert all("wall_s" not in (pf.get("targeted") or {}) for pf in summ["per_file"])
        # the per-file ledgers carry the tag and the unsearched rows; the cover's carry neither
        z1 = pd.read_csv(os.path.join(d, "per_file", "z1_ledger.csv"))
        a0 = pd.read_csv(os.path.join(d, "per_file", "a0_ledger.csv"))
        assert z1[TG.TAGGED_COL].all() and set(z1.loc[z1["role"] != L.ROLE_UNSEARCHED, "mz"].round(0)) <= {500.0, 501.0, 502.0}
        assert (z1.loc[z1["mz"].round(0).isin(_BG), "role"] == L.ROLE_UNSEARCHED).all()
        assert TG.TAGGED_COL not in a0.columns and L.ROLE_UNSEARCHED not in set(a0["role"])
        # the merge: z1's background peaks (unsearched) are no readings; every merged row says who searched it
        merged = pd.read_csv(os.path.join(d, "merged_ledger.csv"))
        bg = merged[merged["mz"].round(0).isin(_BG)]
        assert len(bg) and (bg["n_files"] == 2).all() and (bg["n_files_searched"] == 2).all()
        assert (bg["n_files_targeted"] == 0).all()
        # 500 is z1's target (and, on these integer masses, inside z2's 81Br band below 502): read by targeted files only
        r500 = merged[merged["mz"].round(0) == 500.0].iloc[0]
        assert "z1" in r500["srcs"].split(",") and r500["n_files_targeted"] == len(r500["srcs"].split(","))
        # "in all files" = in every file that searched it: the background is, though z1 / z2 never read it
        assert summ["n_in_all_files"] >= len(bg)


def test_no_targeted_assigns_every_pick_in_full(staged):
    with tempfile.TemporaryDirectory() as d:
        summ = staged(d, targeted=False)
        assert all(tw is None for _, tw in _CALLS) and [s for s, _ in _CALLS] == ["a0", "a1", "z1", "z2"]
        assert summ["selection"]["targeted"]["enabled"] is False and summ["selection"]["targeted"]["n_picks"] == 0
        merged = pd.read_csv(os.path.join(d, "merged_ledger.csv"))
        assert "n_files_searched" not in merged.columns


# --------------------------------------------------------------------------- THE MERGE SCOPE
def _scoped_ledger():
    """A targeted ledger after finalize: target t (C8H14O4 [M-H]-) with its 13C line t1, its partner p
    (same neutral, [M+NO3]-), a searched non-target reading x (its own 13C x1), a searched unexplained
    line u, a row n 4 ppm off the target but past halfway to the neighbouring unit, and an unsearched
    peak o."""
    led = _ledger([("t", 200.0, 1e5), ("t1", 201.0034, 1e4), ("p", 262.0, 1e4), ("x", 202.0, 1e5),
                   ("x1", 203.0034, 1e4), ("u", 199.0, 1e5), ("n", 200.0008, 1e3), ("o", 400.0, 1e5)])
    L.commit_assignment(led, "t", neutral_formula="C8H14O4", adduct="[M-H]-", ion_score=0.9, pass_no=1,
                        method="cheminfo+grid", confidence="Good", commentary="t")
    L.commit_assignment(led, "p", neutral_formula="C8H14O4", adduct="[M+NO3]-", ion_score=0.9, pass_no=1,
                        method="cheminfo+grid", confidence="Good", commentary="t")
    L.commit_assignment(led, "x", neutral_formula="C9H18O3", adduct="[M-H]-", ion_score=0.9, pass_no=2,
                        method="series", confidence="Good", commentary="t")
    L.commit_assignment(led, "o", neutral_formula="C20H30O4", adduct="[M-H]-", ion_score=0.9, pass_no=1,
                        method="cheminfo+grid", confidence="Good", commentary="t")
    L.attach_isotopologue(led, "t1", "t", iso_label="13C", iso_match_score=0.9)
    L.attach_isotopologue(led, "x1", "x", iso_label="13C", iso_match_score=0.9)
    led[ADM.TARGET_COL] = ~led["peak_id"].eq("o").to_numpy()
    # the target unit spans 199.9996..200.0004 over the batch; the next unit starts at 200.0010
    targets = np.array([[199.9996, 200.0004, 199.5, 200.0007]])
    rec = TG.finalize(led, peak_cols=["peak_id", "mz", "height"], targets=targets)
    return led, rec


def test_the_merge_scope_is_the_target_unit_closed_over_its_partners_and_links_only():
    led, rec = _scoped_ledger()
    by = led.set_index("peak_id")
    assert rec["n_searched"] == 7 and rec["n_merge_scope"] == 3
    assert by[TG.MERGE_COL].to_dict() == {"t": True, "t1": True, "p": True, "x": False, "x1": False,
                                          "u": False, "n": False, "o": False}
    # the file's own ledger keeps what it read: x is still a reading, u still unexplained
    assert by.loc["x", "role"] == "M0" and by.loc["x1", "role"] == "iso_child" and by.loc["u", "role"] == "unexplained"
    v = TG.merge_view(led).set_index("peak_id")
    assert v.loc[["t", "t1", "p"], "role"].tolist() == ["M0", "iso_child", "M0"]
    assert (v.loc[["x", "x1", "u", "n", "o"], "role"] == L.ROLE_UNSEARCHED).all()
    assert v.loc[["x", "x1"], ["neutral_formula", "adduct", "tier", "parent_peak_id"]].isna().all().all()
    assert v.loc["x", "height"] == 1e5 and v.loc["x", ADM.TARGET_COL]           # the peak stays, so does its tag
    assert by.loc["x", "neutral_formula"] == "C9H18O3"                           # a copy: the ledger is untouched
    assert L.validate(TG.merge_view(led)) == []
    # what the batch counts as searched: the scope rows +- TARGET_TOL_PPM, not the windows
    iv = np.asarray(TG.scope_intervals(led))
    assert TG.in_windows([200.0, 201.0034, 262.0], iv).all()
    assert not TG.in_windows([202.0, 199.0, 400.0], iv).any()
    # a full run: no column, the same object, None
    full = _ledger([("a", 200.0, 1.0)])
    assert TG.merge_view(full) is full and TG.scope_intervals(full) is None
    # the CSV round trip keeps the scope
    with tempfile.TemporaryDirectory() as d:
        led.to_csv(os.path.join(d, "l.csv"), index=False)
        back = TG.merge_view(pd.read_csv(os.path.join(d, "l.csv"))).set_index("peak_id")
        assert (back.loc[["x", "u"], "role"] == L.ROLE_UNSEARCHED).all() and back.loc["t", "role"] == "M0"


def _bg_formula(m):
    return f"C{int(m) - 95}H{2 * (int(m) - 95) - 2}O4"


def _table_scoped():
    """_table plus a faint line at m/z 499.0 in z1 only (below the selection's bright bar: no target), inside
    z1's lower isotope band of 500 -- searched, never a target."""
    tab = _table()
    z1 = tab[tab["sample_item_id"] == "z1"].iloc[[0]].assign(mz=499.0, height=600.0)
    return pd.concat([tab, z1], ignore_index=True)


def _fake_run_scoped(sid, context="ambient-air", **kw):
    """assign.run stand-in with DISTINCT readings per line: the cover files read every peak; z1 (target
    500) reads 500, its 13C line 501, a non-target reading at 502 (another neutral) and leaves 499
    unexplained; z2 (target 502) reads 502, a partner of the same neutral at 501, and leaves 500
    unexplained. The picks' 499-502 rows sit inside their search windows (isotope bands), so before the
    merge scope all of them reached the batch."""
    _CALLS.append((sid, kw.get("target_windows")))
    tab = _table_scoped()
    sub = tab[tab["sample_item_id"] == sid].reset_index(drop=True)
    pid = {round(float(m)): f"{sid}_{i}" for i, m in enumerate(sub["mz"])}
    led = L.new_ledger(pd.DataFrame({"peak_id": list(pid.values()), "mz": sub["mz"], "height": sub["height"]}))
    kw_c = dict(ion_score=0.9, compound_score=0.9, ppm_error=0.1, pass_no=1, method="cheminfo+grid",
                confidence="High", commentary="stub")
    for m, p in pid.items():
        if m < 499:
            L.commit_assignment(led, p, neutral_formula=_bg_formula(m), adduct="[M-H]-", **kw_c)
    if sid == "z1":
        L.commit_assignment(led, pid[500], neutral_formula="C30H40O6", adduct="[M-H]-", **kw_c)
        L.attach_isotopologue(led, pid[501], pid[500], iso_label="13C", iso_match_score=0.9)
        L.commit_assignment(led, pid[502], neutral_formula="C30H38O6", adduct="[M+H-H]-", **kw_c)
    elif sid == "z2":
        L.commit_assignment(led, pid[502], neutral_formula="C31H42O5", adduct="[M-H]-", **kw_c)
        L.commit_assignment(led, pid[501], neutral_formula="C31H42O5", adduct="[M-H-H]-", **kw_c)
    from peaky.assignment import tiers as T
    T.apply_tiers(led)
    out = {"ledger": led, "stats": {"noise_edge_cps": 100.0, "height_gate_cps": 100.0}, "plausibility_audit": []}
    tw = kw.get("target_windows")
    if tw is not None:
        w = TG.search_windows(tw, adducts=["[M-H]-"])
        rec = TG.stamp(led, w)
        rec.update(TG.finalize(led, peak_cols=["peak_id", "mz", "height"], targets=tw),
                   n_targets=len(TG.target_spans(tw)), wall_s=0.5)
        out["stats"]["targeted"] = rec
        out["search_windows"] = w.tolist()
    return out


def test_a_targeted_file_s_non_target_rows_never_reach_the_merge_or_the_batch_tables(staged, monkeypatch):
    monkeypatch.setattr(A, "run", _fake_run_scoped)
    with tempfile.TemporaryDirectory() as d:
        staged(d, tab=_table_scoped())
        merged = pd.read_csv(os.path.join(d, "merged_ledger.csv"))
        row = {m: merged[(merged["mz"] - m).abs() < 0.01] for m in (500.0, 501.0, 502.0)}
        # each pick gives its target (and the target's partner) and nothing else; "searched" = the two
        # full cover files + the pick whose target it is (the other pick's window held it: not counted)
        assert row[500.0]["srcs"].tolist() == ["z1"] and row[500.0]["n_files_searched"].tolist() == [3]
        assert row[502.0]["srcs"].tolist() == ["z2"] and row[502.0]["n_files_searched"].tolist() == [3]
        assert row[501.0]["srcs"].tolist() == ["z2"]                    # z2's partner row of its target
        assert row[501.0]["neutral_formula"].tolist() == ["C31H42O5"]
        # z1's non-target reading at 502 is no reading of the batch: not in the vote, not in the levels
        assert "C30H38O6" not in set(merged["neutral_formula"].astype(str))
        ev = pd.read_csv(os.path.join(d, "tables", "evidence_levels.csv"))
        assert "neutral_formula" in ev.columns and "C30H38O6" not in set(ev["neutral_formula"].astype(str))
        # neither pick's unexplained non-target line is a bright unidentified / blocked line of the batch
        un = pd.read_csv(os.path.join(d, "tables", "unidentified.csv"))
        near = lambda t: t[t["mz"].sub(499.0).abs().lt(0.01) | t["mz"].sub(500.0).abs().lt(0.01)] if len(t) else t
        assert not len(near(un)), near(un).to_dict("records")
        bl = os.path.join(d, "tables", "unexplained_blocked.csv")
        if os.path.exists(bl) and os.path.getsize(bl) > 1:
            b = pd.read_csv(bl)
            assert not len(near(b)), near(b).to_dict("records")
        # ... while the picks' own ledgers keep what they read
        z1 = pd.read_csv(os.path.join(d, "per_file", "z1_ledger.csv")).assign(m=lambda x: x["mz"].round(0))
        z1 = z1.set_index("m")
        assert z1.loc[499.0, "role"] == "unexplained" and z1.loc[502.0, "neutral_formula"] == "C30H38O6"
        assert z1.loc[[500.0, 501.0], TG.MERGE_COL].tolist() == [True, True]
        assert not z1.loc[502.0, TG.MERGE_COL] and not z1.loc[499.0, TG.MERGE_COL]


# --------------------------------------------------------------------------- wiring
class _InlinePool:
    """concurrent.futures.ProcessPoolExecutor stand-in: the batch's parallel branch runs in threads of this
    process (the stubbed assign.run is seen), with the same initializer / submit / as_completed contract."""
    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
        import concurrent.futures as cf
        self._ex = cf.ThreadPoolExecutor(max_workers=max_workers, initializer=initializer, initargs=initargs)

    def __enter__(self):
        return self._ex

    def __exit__(self, *a):
        self._ex.shutdown(wait=True)
        return False


def test_the_parallel_worker_hands_each_pick_its_targets(staged, monkeypatch):
    """With n_jobs >= 2 the per-file runs go through the worker (_assign_one): the residual picks are
    still targeted there, the cover files still full runs."""
    import concurrent.futures as cf
    monkeypatch.setattr(cf, "ProcessPoolExecutor", _InlinePool)
    with tempfile.TemporaryDirectory() as d:
        tab = _table()
        AB.run(peaks=tab, ts_peaks=tab, reagent="Br", batch="test batch", out_dir=d, k_min=2, k_max=2,
               min_gain=0.0, log=lambda *a: None, resolving_power=100_000, n_jobs=2)
        calls = dict(_CALLS)
        assert set(calls) == {"a0", "a1", "z1", "z2"}
        assert calls["a0"] is None and calls["a1"] is None
        for sid, unit in (("z1", 500.0), ("z2", 502.0)):
            spans = TG.target_spans(calls[sid])
            assert ((spans[:, 0] <= unit) & (unit <= spans[:, 1])).any(), (sid, spans)
        summ = json.load(open(os.path.join(d, "batch_summary.json")))
        assert summ["selection"]["targeted"]["n_picks"] == 2
        assert all(p["n_searched"] < p["n_peaks"] for p in summ["selection"]["targeted"]["picks"])


def test_the_worker_passes_target_windows_only_when_given(monkeypatch):
    """At the worker itself: _assign_one forwards target_windows to assign.run, and nothing when None."""
    seen = []

    def fake(sid, context="ambient-air", **kw):
        seen.append(("target_windows" in kw, kw.get("target_windows")))
        return {"ledger": L.new_ledger(pd.DataFrame({"peak_id": ["p"], "mz": [100.0], "height": [1.0]})),
                "stats": {}}
    monkeypatch.setattr(A, "run", fake)
    monkeypatch.setattr(AB, "_W", {"context": "ambient-air", "reflists_active": [], "base_kw": {}, "ts_path": None,
                                   "ts": None})
    AB._assign_one("s1", True, [[299.0, 301.0]])
    AB._assign_one("s2", True, None)
    assert seen[0][0] and np.asarray(seen[0][1]).tolist() == [[299.0, 301.0]]
    assert seen[1] == (False, None)


def test_cli_and_pipeline_carry_targeted_through(monkeypatch, tmp_path):
    """--targeted / --no-targeted reach pipeline.run_batch and run_pooled_batches, and both hand
    `targeted` to assign_batch.run (default: sampling.TARGETED_DEFAULT)."""
    from types import SimpleNamespace
    from peaky import cli
    from peaky import pipeline as PL
    from peaky.reporting import provenance as PV
    seen = {}

    def rec(name):
        def f(**kw):
            seen[name] = kw
            return {"ctx": SimpleNamespace(out_dir=str(tmp_path), run_id="rid")}
        return f
    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(PL, "run_batch", rec("batch"))
    monkeypatch.setattr(PL, "run_pooled_batches", rec("pool"))
    p = cli.build_parser()
    cli.cmd_batch(p.parse_args(["batch", "--batch", "B", "--no-targeted"]))
    assert seen["batch"]["targeted"] is False
    cli.cmd_batch(p.parse_args(["batch", "--batch", "B"]))
    assert seen["batch"]["targeted"] is SS.TARGETED_DEFAULT
    cli.cmd_pool(p.parse_args(["pool", "--batches", "b.*", "--no-targeted"]))
    assert seen["pool"]["targeted"] is False
    monkeypatch.undo()

    got = {}

    def fake_ab(**kw):
        got["ab"] = kw
        return {"summary": {}, "sample_ids": []}

    class _Batches:
        def list(self, dataset=None):   # noqa: A001
            return pd.DataFrame({"sample_batch_id": ["B-id"], "sample_batch_name": ["B"]})
    monkeypatch.setattr(AB, "run", fake_ab)
    monkeypatch.setattr(PL, "generate_report", lambda ctx, ts, **kw: {})
    monkeypatch.setattr(PV, "record_run", lambda **kw: None)
    monkeypatch.setattr(IO, "connect", lambda *a, **k: SimpleNamespace(batches=_Batches()))
    ts = pd.DataFrame({"sample_item_id": ["s1", "s1", "s2", "s2"], "mz": [100.0, 200.0, 100.0, 300.0],
                       "height": [5.0] * 4, "signal_to_noise": [9.0] * 4, "sample_batch_name": ["b1", "b1", "b2", "b2"]})
    import datetime as _dt
    when = _dt.datetime(2026, 6, 20, 14, 35, 12)
    for targeted in (False, True):
        PL.run_batch(batch="B", dataset="D", reagent="Br", base_out=str(tmp_path / f"b{targeted}"), ts=ts, when=when,
                     do_report=False, log=lambda *a: None, targeted=targeted)
        assert got["ab"]["targeted"] is targeted
        got.clear()
        PL.run_pooled_batches(batches="b.*", dataset="D", reagent="Br", base_out=str(tmp_path / f"p{targeted}"), ts=ts,
                              when=when, do_report=False, per_group_reports=False, log=lambda *a: None,
                              targeted=targeted)
        assert got["ab"]["targeted"] is targeted


def test_a_targeted_file_s_searched_span_is_widened_by_the_merge_tolerance():
    """A reading whose merged m/z sits a few ppm past a targeted file's searched interval (the files'
    centroids scatter; the merge clusters at tol_ppm) still counts that file as having searched it."""
    def m0(rows):
        return pd.DataFrame(rows, columns=["mz", "neutral_formula", "adduct", "tier", "ion_score"])
    r = (300.0, "C12H20O6", "[M-H]-", "Assigned", 0.9)
    per_file = {"a": m0([r]), "t": m0([])}
    # t searched up to 300.0 * (1 - 3 ppm): the merged row at 300.0 is 3 ppm outside, inside 6 ppm
    merged, _ = AB.align(per_file, tol_ppm=6.0, searched={"a": None, "t": [[299.0, 300.0 * (1 - 3e-6)]]})
    assert merged.iloc[0]["n_files_searched"] == 2
    merged2, _ = AB.align(per_file, tol_ppm=6.0, searched={"a": None, "t": [[299.0, 300.0 * (1 - 9e-6)]]})
    assert merged2.iloc[0]["n_files_searched"] == 1


def test_finalize_keeps_the_admission_provenance_of_an_unsearched_peak():
    """An unsearched row keeps the peak's admission record (admitted_by / occurrence / brightness): the
    batch reads it as a peak, and its admission says why it was a candidate at all."""
    led = _ledger([("a", 200.0, 1e5), ("b", 300.0, 1e5)])
    led["admitted_by"] = ["height", "brightness"]
    led["occurrence"] = [0.7, 0.2]
    led[ADM.BRIGHTNESS_COL] = [40.0, 8.0]
    led[ADM.TARGET_COL] = [True, False]
    TG.finalize(led, peak_cols=["peak_id", "mz", "height"])
    by = led.set_index("peak_id")
    assert by.loc["b", "role"] == L.ROLE_UNSEARCHED
    assert (by.loc["b", "admitted_by"], by.loc["b", "occurrence"], by.loc["b", ADM.BRIGHTNESS_COL]) == \
        ("brightness", 0.2, 8.0)


def test_r_m11_pick_targets_adds_the_units_a_stage_took_the_pick_for():
    """A residual pick also searches the units the residual cover took it FOR
    (covered_by) although an earlier pick holds them."""
    t0 = pd.Timestamp("2026-06-01T00:00:00Z")
    spec = {"c": {200.0: 1000.0}, "x": {200.0: 1000.0, 300.0: 1000.0}, "y": {300.0: 1000.0, 500.0: 1000.0}}
    rows = []
    for i, (sid, mzh) in enumerate(spec.items()):
        rows += [dict(sample_item_id=sid, datetime_utc=t0 + pd.Timedelta(minutes=i), mz=m, height=h,
                      signal_to_noise=h / 10.0) for m, h in mzh.items()]
    tab = pd.DataFrame(rows)
    rule = SS.bright_rule(tab, brightness=tab["signal_to_noise"].to_numpy(dtype=float))
    u300 = int(rule.universe.loc[rule.universe["unit_mz"].round(3) == 300.0, "unit"].iloc[0])
    t = SS.pick_targets(rule, ["x", "y"], before=["c"], also={"y": [u300]})
    assert t["x"]["unit_mz"].round(3).tolist() == [300.0]
    assert sorted(t["y"]["unit_mz"].round(3).tolist()) == [300.0, 500.0]


def test_r_m19_a_targeted_file_counts_where_it_reads_an_ion_outside_its_windows():
    """A targeted file that reads an ion (its run kept the row through a link)
    is counted as having searched it, even outside its intervals: n_files never exceeds n_files_searched."""
    def m0(rows):
        return pd.DataFrame(rows, columns=["mz", "neutral_formula", "adduct", "tier", "ion_score"])
    r = (310.0, "C13H20O6", "[M-H]-", "Assigned", 0.9)
    per_file = {"a": m0([r]), "b": m0([r]),
                "t": m0([(300.0, "C12H20O6", "[M-H]-", "Assigned", 0.9), r])}
    merged, _ = AB.align(per_file, searched={"a": None, "b": None, "t": [[299.9, 300.1]]})
    r310 = merged[merged["mz"].round(1) == 310.0].iloc[0]
    assert r310["n_files"] == 3 and r310["n_files_searched"] == 3
    assert (merged["n_files"] <= merged["n_files_searched"]).all()


# --------------------------------------------------------------------------- the merge scope's closure, the
# batch consumers that read the view, the view after the per-file rewrite, the readers on disk
def test_the_merge_scope_closes_to_a_fixed_point_not_one_round():
    """The target unit holds only an isotope line t1; round 1 closes it to its parent h (a link), and only
    round 2 reaches h's partner q (the same neutral, another adduct) and q's own 13C line q1."""
    led = _ledger([("t1", 201.0034, 1e4), ("h", 200.0, 1e5), ("q", 262.0, 1e4), ("q1", 263.0034, 1e3),
                   ("o", 300.0, 1e5)])
    for pid, ad in (("h", "[M-H]-"), ("q", "[M+NO3]-")):
        L.commit_assignment(led, pid, neutral_formula="C8H14O4", adduct=ad, ion_score=0.9, pass_no=1,
                            method="cheminfo+grid", confidence="Good", commentary="t")
    L.commit_assignment(led, "o", neutral_formula="C12H20O6", adduct="[M-H]-", ion_score=0.9, pass_no=1,
                        method="cheminfo+grid", confidence="Good", commentary="t")
    L.attach_isotopologue(led, "t1", "h", iso_label="13C", iso_match_score=0.9)
    L.attach_isotopologue(led, "q1", "q", iso_label="13C", iso_match_score=0.9)
    led[ADM.TARGET_COL] = True
    keep = TG.merge_scope(led, np.array([[201.0030, 201.0038, np.nan, np.nan]]))
    assert dict(zip(led["peak_id"], keep)) == {"t1": True, "h": True, "q": True, "q1": True, "o": False}


def _fake_run_scoped_ep(sid, context="ambient-air", **kw):
    """_fake_run_scoped with an `episode` row flag on every row (so the merged ledger carries the column and
    the episode-evidence stage runs)."""
    out = _fake_run_scoped(sid, context=context, **kw)
    out["ledger"]["episode"] = False
    return out


def _is_view(led):
    """z1's ledger as the batch reads it: its non-target reading at 502 and its unexplained 499 'unsearched'."""
    by = led.assign(m=led["mz"].round(0)).set_index("m")
    return by.loc[502.0, "role"] == L.ROLE_UNSEARCHED and by.loc[499.0, "role"] == L.ROLE_UNSEARCHED


def test_the_sideband_hold_episode_evidence_and_merged_isotope_guard_read_the_view(staged, monkeypatch):
    """Each merged-ledger gate is handed the targeted file's merge view, not its full ledger
    (whose out-of-scope readings were made with a restricted search); the view is rebuilt after the
    per-file rewrite, so a gate after the rewrite reads the rewritten ledger."""
    from peaky.batch import episode_evidence as EE
    from peaky.batch import iso_checks as IC
    from peaky.batch import sideband as SB
    monkeypatch.setattr(A, "run", _fake_run_scoped_ep)
    seen = {}

    def spy(name, fn, pos):
        def w(*a, **k):
            if "z1" in a[pos]:                    # the merge runs per stage: the cover's merge has no pick yet
                seen[name] = a[pos]["z1"].copy()
            return fn(*a, **k)
        return w
    monkeypatch.setattr(SB, "hold_low_file_promotions", spy("sideband", SB.hold_low_file_promotions, 1))
    monkeypatch.setattr(EE, "judge", spy("episode", EE.judge, 1))
    monkeypatch.setattr(AB, "_merged_isotope_guard", spy("isoguard", AB._merged_isotope_guard, 2))
    _ring = IC.release_ringing_lines

    def ring(ledgers, *a, **k):
        # the per-file rewrite changes a scope row of z1 (in place, as the real rewrites do) and names z1
        sids, summ = _ring(ledgers, *a, **k)
        z1 = ledgers["z1"]
        z1.loc[z1["mz"].round(0) == 500.0, "commentary"] = "rewritten"
        return set(sids) | {"z1"}, summ
    monkeypatch.setattr(IC, "release_ringing_lines", ring)
    with tempfile.TemporaryDirectory() as d:
        staged(d, tab=_table_scoped())
        merged = pd.read_csv(os.path.join(d, "merged_ledger.csv"))
        assert "episode" in merged.columns
    assert set(seen) == {"sideband", "episode", "isoguard"}
    for name, led in seen.items():
        assert _is_view(led), name
    # the gates after the rewrite read the REWRITTEN view
    for name in ("episode", "isoguard"):
        by = seen[name].assign(m=seen[name]["mz"].round(0)).set_index("m")
        assert by.loc[500.0, "commentary"] == "rewritten", name


def test_the_unassigned_bins_ignore_a_targeted_file_s_unsearched_and_out_of_scope_rows(tmp_path):
    """Clustering's unassigned bins (clustering.explained_mz): a bin every full file leaves unexplained stays
    unassigned when a targeted pick holds a peak there -- an unsearched row, or a reading outside its merge
    scope; a reading INSIDE its merge scope explains it."""
    from peaky.batch import clustering as CLU
    from peaky.chem import profiles as PR
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_clustering_floors import _run_dir, _week
    ts, merged = _week(scale=1.0)                       # one unknown bin at m/z 150.0, unexplained in s00
    unk = 150.0

    def targeted(role, scope):
        row = dict(peak_id="k", mz=unk, height=1500.0, role=role, targeted=True, in_target=role != "unsearched",
                   neutral_formula="C7H10O3" if role == "M0" else None, adduct="[M+Br]-" if role == "M0" else None,
                   ion_formula="", merge_scope=scope)
        return pd.DataFrame([row])

    def unassigned(case, led):
        d = _run_dir(tmp_path / case, merged)
        if led is not None:
            led.to_csv(d / "per_file" / "t01_ledger.csv", index=False)
        CLU.cluster_batch(str(d), ts, PR.resolve("Br"), tag=case, log=lambda *a: None)
        un = pd.read_csv(d / "tables" / f"clusters_unassigned_{case}.csv")
        return bool((un["mz"].sub(unk).abs() < 0.01).any()), d

    base, _ = unassigned("none", None)
    assert base                                          # the full file leaves it unexplained
    for case, led in (("unsearched", targeted("unsearched", False)), ("outscope", targeted("M0", False))):
        held, d = unassigned(case, led)
        assert held, case
        assert not any(abs(m - unk) < 0.01 for m in CLU.explained_mz(str(d))), case
    held, d = unassigned("inscope", targeted("M0", True))
    assert not held and any(abs(m - unk) < 0.01 for m in CLU.explained_mz(str(d)))


def test_the_pdf_role_tables_read_the_view_and_the_qc_ledger_is_a_full_file_s(tmp_path):
    """pdf_report.load_context: a targeted per-file ledger is read through merge_view (its out-of-scope reading
    is no M0 of the pooled breakdown), unsearched rows leave the role tables, and the mass-defect QC ledger is
    the brightest FULL file's even when a targeted pick is brighter."""
    from peaky.reporting import pdf_report as R
    os.makedirs(tmp_path / "per_file")
    os.makedirs(tmp_path / "tables")
    pd.DataFrame([dict(mz=200.0, neutral_formula="C8H14O4", adduct="[M-H]-", tier="Assigned", ion_score=0.9,
                       n_files=1)]).to_csv(tmp_path / "merged_ledger.csv", index=False)
    pd.DataFrame([dict(peak_id="a", mz=200.0, role="M0", neutral_formula="C8H14O4", adduct="[M-H]-", height=1e3),
                  dict(peak_id="b", mz=300.0, role="unexplained", neutral_formula=None, adduct=None, height=1e2)]
                 ).to_csv(tmp_path / "per_file" / "f1_ledger.csv", index=False)
    pd.DataFrame([dict(peak_id="t", mz=400.0, role="M0", neutral_formula="C20H30O4", adduct="[M-H]-", height=1e6,
                       targeted=True, in_target=True, merge_scope=True),
                  dict(peak_id="x", mz=410.0, role="M0", neutral_formula="C21H32O4", adduct="[M-H]-", height=1e6,
                       targeted=True, in_target=True, merge_scope=False),
                  dict(peak_id="o", mz=420.0, role="unsearched", neutral_formula=None, adduct=None, height=1e7,
                       targeted=True, in_target=False, merge_scope=False)]
                 ).to_csv(tmp_path / "per_file" / "t1_ledger.csv", index=False)
    ctx = R.load_context(str(tmp_path), tag="T", label="test")
    assert ctx["role_count"] == {"M0": 2, "unexplained": 1}
    assert "C21H32O4" not in ctx["neutral_signal"] and "C20H30O4" in ctx["neutral_signal"]
    assert set(ctx["bright_ledger"]["peak_id"].astype(str)) == {"a", "b"}
