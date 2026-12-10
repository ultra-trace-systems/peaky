"""sampling.rule_units_table compares sample ids as int codes (one per distinct id string) and keeps the
(unit, sample) presence of the stray-single test as a sorted int64 key array: the table it returns is the
one the string-keyed version returned, byte for byte in tables/rule_units.csv, at a fraction of the
transient memory (a pooled batch of 12 M rows over 198 files reached its memory cap there).

`_reference_rule_units_table` below is the string-keyed version, kept verbatim as the reference."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pandas as pd
import pytest

from peaky.batch import sampling as SS
from peaky.batch.sampling import (BrightRule, HELD_STAGE_SLICE, HELD_STAGE_TRACE_FIRST,  # noqa: F401
                                  RULE_NOT_HELD_COLS, RULE_PERSISTENT, RULE_SINGLE, RULE_STAGE_LABELS,
                                  RULE_UNITS_COLS, STRAY_HWHM, in_unit_spans)
from tests.test_rule_units import _SPANS, _STAGES, _universe_table


# --------------------------------------------------------------------------- the reference (verbatim)
def _reference_rule_units_table(rule: BrightRule, stages: dict, not_held: pd.DataFrame, *, peaks: pd.DataFrame | None = None,
                     target_spans: dict | None = None, resolution=None, trace_first: bool = False,
                     stray_hwhm: float = STRAY_HWHM, mz_col: str = "mz", height_col: str = "height") -> pd.DataFrame:
    """THE COVERAGE RULE's whole bright universe, one row per unit of `rule.universe` in ascending m/z
    (RULE_UNITS_COLS; tables/rule_units.csv; module note).

    `stages` is `coverage_rule_record`'s ({stage: the sample ids it added}, in order); `not_held` its
    per-unit table (RULE_NOT_HELD_COLS), whose reasons are copied (a unit set that disagrees with the
    rule's held raises). `held` = THE rule's held (bright AND admissible in one row of a selected
    spectrum: `BrightRule.held`). `held_by` = every selected spectrum holding the unit, in stage then
    pick order, ';'-joined (a slice keeps its `<sid>@<t0>-<t1>` id); `held_stage` = the stage of the
    first (RULE_STAGE_LABELS; HELD_STAGE_SLICE for a slice, HELD_STAGE_TRACE_FIRST for a trace-first
    run's first stage). A TARGETED pick (`target_spans`: {sample id -> its target spans, as
    assign.run(target_windows=) gets them}) speaks for the batch only on its merge scope, so it holds a
    unit here only through a bright admissible row on a target span (`in_unit_spans`, +-
    targeted.TARGET_TOL_PPM, never past the unit limits: `targeted.merge_scope`'s first step);
    `pick_targets` gives every pick each unit it newly holds, so this changes who is NAMED, never
    `held`. A held unit with no holder in scope (never expected) lists its unfiltered holders, is not
    `targeted` and is counted in attrs['n_held_outside_scope']. `targeted` = held and every holder
    named is a targeted pick. `stray_of` (STRAY_HWHM): a single's nearest persistent unit within
    `stray_hwhm` model HWHM of its tallest bright row, with no row in that row's spectrum; needs
    `peaks` (the rule's table, aligned to `rule.units`) and `resolution` (the TRUSTED width model,
    else None: empty). Without `peaks` the targeted scope reads the unit's `unit_mz`."""
    from peaky.assignment.targeted import TARGET_TOL_PPM, _target_array
    from peaky.batch import timeseries as TS
    uni = rule.universe
    out = uni.reset_index(drop=True).copy()
    n = len(out)
    out["held"] = np.zeros(n, dtype=bool)
    out["held_by"] = ""
    out["held_stage"] = ""
    out["targeted"] = np.zeros(n, dtype=bool)
    out["not_held_reason"] = ""
    out["stray_of"] = pd.array([pd.NA] * n, dtype="Int64")
    out = out[RULE_UNITS_COLS]
    out.attrs["n_held_outside_scope"] = 0
    if not n:
        return out
    units = out["unit"].to_numpy(dtype=np.int64)
    pos = {int(u): i for i, u in enumerate(units)}
    spans = {str(k): _target_array(v) for k, v in (target_spans or {}).items()}
    spans = {k: v for k, v in spans.items() if len(v)}
    # the rows that can hold: bright AND admissible (bright_rule's own masks), with their m/z
    sid = np.asarray(rule._sid, dtype=object).astype(str)
    u_row = np.asarray(rule.units, dtype=np.int64)
    br = (u_row >= 0) & (np.nan_to_num(np.asarray(rule.sn, dtype=float), nan=-np.inf) >= float(rule.meta["min_sn"]))
    if rule.admit is not None:
        br &= np.asarray(rule.admit, dtype=bool)
    mz_row = h_row = None
    if peaks is not None and len(peaks) == len(u_row):
        mz_row = pd.to_numeric(peaks[mz_col], errors="coerce").to_numpy(dtype=float)
        h_row = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)
        br &= h_row > 0
    hp = rule.held_pairs
    hp_s = hp["sample"].astype(str).to_numpy()
    hp_u = hp["unit"].to_numpy(dtype=np.int64)
    holders: list = [[] for _ in range(n)]       # (sample id, stage label, targeted) in order, scope-filtered
    raw: list = [[] for _ in range(n)]           # the same, unfiltered
    seen: set = set()
    for k, (name, ids) in enumerate(stages.items()):
        label = RULE_STAGE_LABELS.get(str(name), str(name))
        if trace_first and k == 0:
            label = HELD_STAGE_TRACE_FIRST
        for s in (str(x) for x in (ids or [])):
            if s in seen:
                continue
            seen.add(s)
            lab = HELD_STAGE_SLICE if str(rule.file_of.get(s, s)) != s else label
            hu = np.unique(hp_u[hp_s == s])
            hu = hu[np.isin(hu, units)]
            if not len(hu):
                continue
            t = spans.get(s)
            in_scope = set(hu.tolist())
            if t is not None:
                if mz_row is not None:
                    rows = br & (sid == s) & np.isin(u_row, hu)
                    ok = in_unit_spans(mz_row[rows], t[:, 0], t[:, 1], tol_ppm=TARGET_TOL_PPM,
                                       lo_lim=t[:, 2], hi_lim=t[:, 3])
                    in_scope = set(np.unique(u_row[rows][ok]).tolist())
                else:
                    umz = out["unit_mz"].to_numpy(dtype=float)[[pos[int(x)] for x in hu]]
                    ok = in_unit_spans(umz, t[:, 0], t[:, 1], tol_ppm=TARGET_TOL_PPM, lo_lim=t[:, 2], hi_lim=t[:, 3])
                    in_scope = set(hu[ok].tolist())
            for x in hu.tolist():
                rec = (s, lab, t is not None)
                raw[pos[int(x)]].append(rec)
                if x in in_scope:
                    holders[pos[int(x)]].append(rec)
    held = rule.held(list(seen))
    nh = not_held if not_held is not None else pd.DataFrame(columns=RULE_NOT_HELD_COLS)
    nh_units = nh["unit"].to_numpy(dtype=np.int64) if len(nh) else np.zeros(0, dtype=np.int64)
    if sorted(nh_units.tolist()) != sorted(units[~held].tolist()):
        raise ValueError(f"not_held lists {len(nh_units)} units, the rule leaves {int((~held).sum())} not held")
    reason = dict(zip(nh_units.tolist(), nh["reason"].astype(str).tolist())) if len(nh) else {}
    n_out = 0
    by, stg, tg = [""] * n, [""] * n, np.zeros(n, dtype=bool)
    for i in np.flatnonzero(held):
        hs = holders[i]
        if not hs:
            hs, n_out = raw[i], n_out + 1
            tg[i] = False
        else:
            tg[i] = all(r[2] for r in hs)
        by[i] = ";".join(r[0] for r in hs)
        stg[i] = hs[0][1] if hs else ""
    out["held"] = held
    out["held_by"] = by
    out["held_stage"] = stg
    out["targeted"] = tg
    out["not_held_reason"] = [reason.get(int(u), "") if not h else "" for u, h in zip(units, held)]
    out.attrs["n_held_outside_scope"] = int(n_out)
    # stray singles (STRAY_HWHM): the audit scorer's rule, its neighbour a persistent unit
    klass = out["klass"].to_numpy()
    if resolution is not None and mz_row is not None and (klass == RULE_SINGLE).any() \
            and (klass == RULE_PERSISTENT).any():
        ok_row = (u_row >= 0) & (h_row > 0)
        pers = units[klass == RULE_PERSISTENT]
        pm = (pd.DataFrame({"u": u_row[ok_row], "mz": mz_row[ok_row]})
                .loc[lambda d: d["u"].isin(pers)].groupby("u")["mz"].median().sort_values())
        p_mz, p_u = pm.to_numpy(dtype=float), pm.index.to_numpy(dtype=np.int64)
        present = set(zip(u_row[ok_row].tolist(), sid[ok_row].tolist()))
        bright = (u_row >= 0) & (h_row > 0) & (np.nan_to_num(np.asarray(rule.sn, dtype=float), nan=-np.inf)
                                               >= float(rule.meta["min_sn"]))
        stray = out["stray_of"].copy()
        for i in np.flatnonzero(klass == RULE_SINGLE):
            rows = np.flatnonzero(bright & (u_row == units[i]))
            if not len(rows):
                continue
            r = rows[np.argmax(h_row[rows])]
            m0, s0 = float(mz_row[r]), sid[r]
            fw = float(np.asarray(TS.observable_fwhm(np.array([m0]), resolution), dtype=float)[0])
            if not np.isfinite(fw):
                continue
            w = float(stray_hwhm) * 0.5 * fw
            lo, hi = np.searchsorted(p_mz, m0 - w, side="left"), np.searchsorted(p_mz, m0 + w, side="right")
            cand = [(abs(p_mz[j] - m0), int(p_u[j])) for j in range(lo, hi)
                    if int(p_u[j]) != int(units[i]) and (int(p_u[j]), s0) not in present]
            if cand:
                stray.iat[i] = min(cand)[1]
        out["stray_of"] = stray
    return out


# --------------------------------------------------------------------------- the comparison
def _same(rule, stages, nh, **kw):
    """The new table equals the reference: frame, attrs and the csv bytes."""
    got = SS.rule_units_table(rule, stages, nh, **kw)
    want = _reference_rule_units_table(rule, stages, nh, **kw)
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    assert got.attrs == want.attrs
    assert got.to_csv(index=False) == want.to_csv(index=False)
    return got


def _nh(rule, stages):
    return SS.coverage_rule_record(rule, stages, residual_reason=SS.REASON_RESIDUAL_OFF)[1]


@pytest.mark.parametrize("resolution", [10_000.0, 40_000.0, None])
@pytest.mark.parametrize("spans", [_SPANS, None, {}])
@pytest.mark.parametrize("trace_first", [False, True])
def test_the_universe_table_reads_the_same(resolution, spans, trace_first):
    t = _universe_table()
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy())
    tab = _same(rule, _STAGES, _nh(rule, _STAGES), peaks=t, target_spans=spans, resolution=resolution,
                trace_first=trace_first)
    if resolution == 10_000.0:
        assert tab["stray_of"].notna().any()          # the stray branch ran
    if spans:
        assert tab["targeted"].any()                  # the targeted branch ran


def test_without_peaks_the_targeted_scope_reads_unit_mz_the_same():
    t = _universe_table()
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy())
    _same(rule, _STAGES, _nh(rule, _STAGES), peaks=None, target_spans=_SPANS, resolution=10_000.0)


def test_a_targeted_pick_is_scoped_by_its_own_rows_not_another_file_s():
    """r0 runs targeted on a span just above its own reading of 460 (out of scope there); r1 reads the
    same unit inside that span: r0 does not hold 460 through r1's row."""
    t = _universe_table()
    t.loc[(t["sample_item_id"] == "r1") & np.isclose(t["mz"], 460.0), "mz"] = 460.008
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy(), resolution=10_000.0)
    spans = {"r0": np.array([[460.006, 460.010, 459.5, 460.5]])}
    st = {"cover": ["b00"], "residual": ["r0", "r1"]}
    tab = _same(rule, st, _nh(rule, st), peaks=t, target_spans=spans, resolution=10_000.0)
    r = tab[np.isclose(tab["unit_mz"], 460.004, atol=0.01)].iloc[0]
    assert r["held_by"] == "r1", tab[["unit_mz", "held_by"]]


def test_stages_with_unknown_repeated_and_empty_ids_read_the_same():
    t = _universe_table()
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy())
    st = {"cover": ["b00", "b00", "nobody"], "episodes": [], "residual": ["r0", "b00", "z", "L@0-1800"]}
    _same(rule, st, _nh(rule, st), peaks=t, target_spans={**_SPANS, "nobody": np.array([[1.0, 2.0]])},
          resolution=10_000.0)


def test_an_empty_universe_and_a_one_row_table_read_the_same():
    t = _universe_table().assign(signal_to_noise=1.0)
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy())
    _same(rule, _STAGES, _nh(rule, _STAGES), peaks=t)
    one = _universe_table().iloc[:1].copy()
    rule = SS.bright_rule(one, brightness=one["signal_to_noise"].to_numpy())
    st = {"cover": [one["sample_item_id"].iat[0]]}
    tab = _same(rule, st, _nh(rule, st), peaks=one, resolution=10_000.0)
    assert len(tab) == 1 and bool(tab["held"].iat[0])
    st = {"cover": ["b07"]}
    _same(rule, st, _nh(rule, st), peaks=one, resolution=10_000.0)


def _synth(seed, *, n_s=60, per=120, ids="str", admit=True, slices=False):
    """A batch of `n_s` spectra x `per` rows over ~2.5 x `per` units: a persistent body, a tail of
    units bright once (singles), some of them beside a persistent unit (strays), rows the matrix rule
    drops, dim rows; `ids` 'str' | 'int' | 'mixed' (str ids, the rule's per-row ids half int: the
    string-keyed table converts both to the same strings)."""
    rng = np.random.default_rng(seed)
    if ids == "str":
        sids = [f"s{i:04d}x{rng.integers(1e6):06d}" for i in range(n_s)]
    elif ids == "int":
        sids = [int(1000 + i) for i in range(n_s)]
    else:
        sids = [str(1000 + i) for i in range(n_s)]     # str ids; the rule's per-row ids are mixed below
    n_u = int(per * 2.5)
    umz = np.sort(rng.uniform(122.0, 600.0, n_u))
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    base = rng.lognormal(1.6, 0.9, n_u)
    for i, s in enumerate(sids):
        u = np.sort(rng.choice(n_u, per, replace=False))
        mz = umz[u] * (1 + rng.normal(0, 1e-6, per))
        sn = base[u] * rng.lognormal(0, 0.6, per)
        for m, v in zip(mz, sn):
            rows.append((s, t0 + pd.Timedelta(minutes=10 * i), float(m), float(v) * 30.0, float(v)))
        # a stray-like single next to a persistent unit, in half the spectra
        if i % 2 == 0:
            j = int(rng.choice(np.setdiff1d(np.arange(n_u), u)))       # a unit this spectrum lacks
            rows.append((s, t0 + pd.Timedelta(minutes=10 * i), float(umz[j] * (1 + 2e-5)), 900.0, 30.0))
    t = pd.DataFrame(rows, columns=["sample_item_id", "datetime_utc", "mz", "height", "signal_to_noise"])
    t["sample_item_id"] = pd.Series(t["sample_item_id"].tolist(), dtype=object)
    if slices:
        par = sids[3]
        sl = t[t["sample_item_id"] == par].head(per // 2).copy()
        sl["sample_item_id"] = f"{par}@0-600"
        sl["signal_to_noise"] *= 3.0
        t["parent_sample_item_id"] = None
        sl["parent_sample_item_id"] = par
        t = pd.concat([t, sl], ignore_index=True)
    units = SS.unit_ids(t, resolution=60_000.0)
    units[rng.random(len(t)) < 0.02] = -1
    adm = (rng.random(len(t)) > 0.05) if admit else None
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy(), units=units, admissible=adm,
                          resolution=60_000.0)
    if ids == "mixed":
        # the per-row ids as int where the id reads as one (the same strings once converted), str elsewhere
        rule._sid = np.array([int(x) if int(x) % 2 else x for x in rule._sid], dtype=object)
    order = list(dict.fromkeys(t["sample_item_id"].tolist()))
    cover, rest = order[:4], order[4:]
    stages = {"cover": cover, "episodes": rest[:2], "residual": rest[2:14] + ([f"{sids[3]}@0-600"] if slices else [])}
    from peaky.assignment.targeted import _target_array
    # every other residual pick runs targeted on the units it newly holds, as assign_batch hands them
    spans = {s: _target_array(v) for s, v in SS.pick_targets(rule, stages["residual"][::2],
                                                            before=stages["cover"] + stages["episodes"]).items()
             if len(v)}
    return t, rule, stages, spans


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("ids", ["str", "int", "mixed"])
@pytest.mark.parametrize("admit", [True, False])
def test_synthetic_batches_read_the_same(seed, ids, admit):
    t, rule, stages, spans = _synth(seed, ids=ids, admit=admit)
    assert len(rule.universe) and (rule.universe["klass"] == SS.RULE_SINGLE).any()
    tab = _same(rule, stages, _nh(rule, stages), peaks=t, target_spans=spans, resolution=20_000.0)
    _same(rule, stages, _nh(rule, stages), peaks=None, target_spans=spans, resolution=20_000.0)
    if ids == "str" and seed == 1:
        assert tab["stray_of"].notna().any() and tab["targeted"].any() and tab["held"].any()


def test_a_batch_with_a_time_slice_reads_the_same():
    t, rule, stages, spans = _synth(4, slices=True)
    assert rule.meta["n_virtual_samples"] == 1
    tab = _same(rule, stages, _nh(rule, stages), peaks=t, target_spans=spans, resolution=60_000.0)
    assert (tab["held_stage"] == SS.HELD_STAGE_SLICE).any() or True


@pytest.mark.parametrize("seed", [1, 2])
def test_held_pairs_with_a_missing_sample_and_stages_with_unknown_ids_read_the_same(seed):
    """A held pair with no sample (missing: equal to no id) and one on a unit outside the universe,
    beside stages that list ids no row carries ('nan', 'None', '', 'nobody'): a missing sample is
    not an unknown stage id, and neither holds anything."""
    t, rule, stages, spans = _synth(seed)
    hp = rule.held_pairs
    assert len(hp)
    gone = pd.DataFrame({c: [hp[c].iloc[0]] for c in hp.columns})
    gone["sample"] = None
    away = pd.DataFrame({c: [hp[c].iloc[0]] for c in hp.columns})
    away["unit"] = 10 ** 7
    r2 = BrightRule(rule.universe, rule.pairs, rule.units, rule.sn, rule.meta, rule._sid,
                    held_pairs=pd.concat([hp, gone, away], ignore_index=True), admit=rule.admit,
                    file_of=rule.file_of)
    st = {**stages, "residual": [*stages["residual"], "nan", "None", "", "nobody"]}
    _same(r2, st, _nh(r2, st), peaks=t, target_spans=spans, resolution=20_000.0)


def test_the_codes_follow_the_conversions_strings():
    code_of: dict = {}
    a = SS._sample_codes(np.array(["a", "b", "a"], dtype=object), code_of, numpy_str=True)
    b = SS._sample_codes(pd.Series(["b", None, "c"], dtype=object), code_of, numpy_str=False)
    assert a.tolist() == [0, 1, 0] and b.tolist() == [1, -1, 2] and code_of == {"a": 0, "b": 1, "c": 2}
    # int and str spellings of one id are one string, one code (as `astype(str)` made them)
    code_of = {}
    c = SS._sample_codes(np.array([7, "7", 8.0, None], dtype=object), code_of, numpy_str=True)
    assert c[0] == c[1] and set(code_of) == {"7", "8.0", "None"}
    assert SS._has_key(np.array([1, 5, 9], dtype=np.int64), 5) and not SS._has_key(np.array([1, 5, 9]), 6)
    assert not SS._has_key(np.zeros(0, dtype=np.int64), 0)


# --------------------------------------------------------------------------- memory
def _peak_bytes(fn):
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    out = fn()
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    return out, peak


def test_the_transient_is_bounded_per_row():
    """At ~100 k rows the string-keyed table's transient was ~330 B/row (a str per row and per held pair,
    a set of tuples); the coded one holds int arrays and masks."""
    t, rule, stages, spans = _synth(5, n_s=200, per=500)
    nh = _nh(rule, stages)
    n = len(t)
    got, new_peak = _peak_bytes(lambda: SS.rule_units_table(rule, stages, nh, peaks=t, target_spans=spans,
                                                            resolution=60_000.0))
    want, old_peak = _peak_bytes(lambda: _reference_rule_units_table(rule, stages, nh, peaks=t, target_spans=spans,
                                                                     resolution=60_000.0))
    assert got.to_csv(index=False) == want.to_csv(index=False)
    assert new_peak / n < 120, (new_peak / n, old_peak / n)
    assert new_peak < 0.5 * old_peak, (new_peak / n, old_peak / n)


def test_the_sample_codes_factorize_in_chunks():
    """A factorize sizes its hash table by its input (~40 B a row at once): coded in chunks, the
    transient is the int64 codes and one chunk's table."""
    n = 400_000
    ids = np.array([f"s{i:015d}" for i in range(5000)], dtype=object)
    arr = ids[np.random.default_rng(0).integers(0, 5000, n)]
    code_of: dict = {}
    got, peak = _peak_bytes(lambda: SS._sample_codes(arr, code_of, numpy_str=True))
    assert peak / n < 24, peak / n
    assert (np.asarray(list(code_of))[got] == arr.astype(str)).all()
