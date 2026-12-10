"""HC0 extraction memory (batch/halclusters.py iter_parents / extract): the streamed extraction returns exactly what
the one-pass extraction returned, and its traced peak does not grow with the number of spectra.

Every pool here is synthetic: dense lines with many band partners per own peak; nothing is read from outside the
repository."""
from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from peaky.batch import halclusters as HC


def _one_pass(series, line_mz, spectrum_cols=HC.SPECTRUM_COLS):
    """The one-pass extraction this module shipped before the streamed one (kept here verbatim in logic as the
    reference): every record and band partner of every line held at once."""
    mp = np.asarray(line_mz, np.float64)
    if not len(series) or not len(mp):
        return {}
    use = [c for c in spectrum_cols if c in series.columns]
    codes = [np.asarray(pd.factorize(series[c], sort=True)[0], np.int64) for c in use]
    sp = codes[0]
    for c in codes[1:]:
        sp = sp * (int(c.max()) + 2) + c
    sp = np.asarray(pd.factorize(sp, sort=True)[0], np.int64)
    mz = series["mz"].to_numpy(np.float64)
    hh = series["height"].to_numpy(np.float64)
    ss = series["signal_to_noise"].to_numpy(np.float64)
    order = np.argsort(sp, kind="stable")
    cnt = np.bincount(sp)
    ends = np.cumsum(cnt)
    starts = ends - cnt
    lo_ord = np.argsort(mp, kind="stable")
    ms = mp[lo_ord]
    tol = np.maximum(HC.OWN_TOL_DA, HC.OWN_TOL_PPM * 1e-6 * ms)
    R_pid, R_sp, R_h, R_sn, Q_rec, Q_d, Q_h = [], [], [], [], [], [], []
    nrec = 0
    for spec, (s0, s1) in enumerate(zip(starts, ends)):
        ix = order[s0:s1]
        m = mz[ix]
        o = np.argsort(m, kind="stable")
        ix = ix[o]
        m, h, sn = m[o], hh[ix], ss[ix]
        a = np.searchsorted(m, ms - tol, "left")
        b = np.searchsorted(m, ms + tol, "right")
        has = np.flatnonzero(b > a)
        if not len(has):
            continue
        best = a[has].copy()
        for j in np.flatnonzero(b[has] - a[has] > 1):
            best[j] = a[has[j]] + int(np.argmax(h[a[has[j]]:b[has[j]]]))
        ok = sn[best] >= HC.SN_KEEP
        has, best = has[ok], best[ok]
        if not len(has):
            continue
        rid = np.arange(nrec, nrec + len(has))
        nrec += len(has)
        R_pid.append(lo_ord[has])
        R_sp.append(np.full(len(has), spec, np.int64))
        R_h.append(h[best])
        R_sn.append(sn[best])
        mM = m[best]
        for j in HC.BAND_J:
            lo, hi = j * HC.BAND_STEP - HC.BAND_HALF, j * HC.BAND_STEP + HC.BAND_HALF
            a2 = np.searchsorted(m, mM + lo, "left")
            b2 = np.searchsorted(m, mM + hi, "right")
            c = (b2 - a2).clip(0)
            tot = int(c.sum())
            if not tot:
                continue
            idx = np.arange(tot) + np.repeat(a2 - (np.cumsum(c) - c), c)
            Q_rec.append(np.repeat(rid, c))
            Q_d.append(m[idx] - np.repeat(mM, c))
            Q_h.append(h[idx])
    if not R_pid:
        return {}
    pid = np.concatenate(R_pid)
    rsp, rh, rsn = np.concatenate(R_sp), np.concatenate(R_h), np.concatenate(R_sn)
    qrec = np.concatenate(Q_rec) if Q_rec else np.zeros(0, np.int64)
    qd = np.concatenate(Q_d) if Q_d else np.zeros(0)
    qh = np.concatenate(Q_h) if Q_h else np.zeros(0)
    out = {}
    order = np.argsort(pid, kind="stable")
    qorder = np.argsort(pid[qrec], kind="stable") if len(qrec) else np.zeros(0, np.int64)
    qpid = pid[qrec][qorder] if len(qrec) else np.zeros(0, np.int64)
    upid, first, cnt = np.unique(pid[order], return_index=True, return_counts=True)
    loc = np.empty(nrec, np.int64)
    loc[order] = np.arange(nrec) - np.repeat(first, cnt)
    for u, f, n in zip(upid, first, cnt):
        if n < HC.N20_MIN:
            continue
        recs = order[f:f + n]
        qa, qb = np.searchsorted(qpid, u, "left"), np.searchsorted(qpid, u, "right")
        qi = qorder[qa:qb]
        out[int(u)] = HC.Parent(rsp[recs], rh[recs], rsn[recs], loc[qrec[qi]], qd[qi], qh[qi])
    return out


def dense_pool(n_spectra, *, n_lines=480, seed=7, step=0.02, lo=300.0, bg_density=50.0, span=(294.0, 318.0),
               ties=False, nan_keys=False):
    """A dense synthetic pool: `n_lines` lines `step` Da apart from `lo`, each an own peak (S/N 30-90) in most
    spectra, over a uniform background of `bg_density` peaks per Da (S/N 2-60) across `span`: about eight band
    partner peaks per row. Two key columns (sample, time), the sample keys shuffled in row order."""
    rng = np.random.default_rng(seed)
    lines = lo + step * np.arange(n_lines)
    nb = int(bg_density * (span[1] - span[0]))
    parts = []
    for s in range(n_spectra):
        on = rng.random(n_lines) < 0.9
        lm = lines[on] + rng.normal(0, 5e-5, on.sum())
        bm = rng.uniform(span[0], span[1], nb)
        if ties:
            bm[: nb // 10] = np.round(bm[: nb // 10], 2)          # exact m/z ties inside a spectrum
        m = np.r_[lm, bm]
        sn = np.r_[rng.uniform(30, 90, on.sum()), rng.uniform(2, 60, nb)]
        parts.append(pd.DataFrame({"sample_item_id": f"S{s:05d}", "datetime_utc": pd.Timestamp("2030-01-01")
                                   + pd.Timedelta(minutes=int(s)), "mz": m, "height": sn * 100.0,
                                   "signal_to_noise": sn}))
    S = pd.concat(parts, ignore_index=True)
    S = S.iloc[rng.permutation(len(S))].reset_index(drop=True)
    if nan_keys:
        S.loc[S.index[:7], "datetime_utc"] = pd.NaT
    return S, lines


def _same(P, Q):
    assert sorted(P) == sorted(Q)
    for k in P:
        a, b = P[k], Q[k]
        for f in ("sp", "hM", "sn", "ri", "d", "ph"):
            x, y = getattr(a, f), getattr(b, f)
            assert x.dtype == y.dtype and x.shape == y.shape, (k, f)
            assert x.tobytes() == y.tobytes(), (k, f)


@pytest.mark.parametrize("ties,nan_keys", [(False, False), (True, True)])
def test_streamed_extraction_equals_the_one_pass_extraction(ties, nan_keys):
    S, lines = dense_pool(12, n_lines=60, ties=ties, nan_keys=nan_keys)
    lm = np.r_[lines[::-1], 1000.0]                       # unsorted lines and one line that never has a record
    ref = _one_pass(S, lm)
    assert len(ref) == 60
    _same(HC.extract(S, lm), ref)
    for block in (1, 500, 10 ** 9):                       # one line per pass, a few, all at once
        _same(dict(HC.iter_parents(S, lm, block=block)), ref)
    sub = [3, 17, 59]
    _same(dict(HC.iter_parents(S, lm, only=sub)), {k: ref[k] for k in sub})
    assert list(k for k, _ in HC.iter_parents(S, lm, block=300)) == sorted(ref)
    # the yield count at a block that groups several lines (dict() above would hide a line yielded twice)
    sizes = []
    real = HC._block

    def spy(S_, sel, *a, **k):
        sizes.append(len(sel))
        return real(S_, sel, *a, **k)

    blk = 3 * max(len(p.d) for p in ref.values())
    HC._block = spy
    try:
        got = list(HC.iter_parents(S, lm, block=blk))
    finally:
        HC._block = real
    assert max(sizes) > 1 and len(sizes) > 1                # multi-line blocks, more than one
    assert len(got) == len(ref) and [k for k, _ in got] == sorted(ref)
    _same(dict(got), ref)


def test_streamed_extraction_one_key_column():
    S, lines = dense_pool(8, n_lines=20)
    S = S.drop(columns=["datetime_utc"])
    _same(HC.extract(S, lines), _one_pass(S, lines))
    # a float32 height column, a missing sample key and a key-coding step far shorter than the pool
    S["height"] = S["height"].astype(np.float32)
    S.loc[S.index[:5], "sample_item_id"] = np.nan
    ref = _one_pass(S, lines)
    _same(HC.extract(S, lines), ref)
    old = HC._ORDER_STEP
    try:
        HC._ORDER_STEP = 1000
        _same(HC.extract(S, lines), ref)
    finally:
        HC._ORDER_STEP = old


def _traced_peak(n_spectra, block):
    S, lines = dense_pool(n_spectra)
    gc.collect()
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    held = n = 0
    for _i, p in HC.iter_parents(S, lines, block=block):
        held += p.d.nbytes + p.ph.nbytes + p.ri.nbytes
        n += 1
        del p
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    return peak, held, n, len(S)


def test_extraction_peak_does_not_grow_with_the_number_of_spectra(monkeypatch):
    # the key-coding step is a module constant (2^18 rows); a smaller one lets a pool this size span many steps
    monkeypatch.setattr(HC, "_ORDER_STEP", 1 << 14)
    block = 100_000
    p1, held1, n1, rows1 = _traced_peak(40, block)
    p4, held4, n4, rows4 = _traced_peak(160, block)
    assert n1 == n4 == 480
    # the one-pass extraction held every partner peak at once (24 bytes each, before its concatenation copies)
    assert held4 > 3.5 * held1 and held4 > 50e6
    # streamed: one block of partners, one key step and the spectrum order (4 bytes a row)
    assert p4 < 1.3 * p1, (p1, p4)
    assert p4 < 0.25 * held4, (p4, held4)
    assert p4 - p1 < 8 * (rows4 - rows1), (p1, p4, rows1, rows4)


def _unit_lines_one_pass(units, mz, height, sn, min_sn):
    """unit_lines as it read the whole series at once (the reference)."""
    u = np.asarray(units, dtype=np.int64)
    h = np.asarray(height, dtype=float)
    m = np.asarray(mz, dtype=float)
    ok = (u >= 0) & (h > 0) & np.isfinite(m)
    br = ok & (np.nan_to_num(np.asarray(sn, dtype=float), nan=-np.inf) >= float(min_sn))
    bu = np.unique(u[br])
    sub = ok & np.isin(u, bu)
    inv = np.searchsorted(bu, u[sub])
    w = np.bincount(inv, weights=m[sub] * h[sub], minlength=len(bu))
    hs = np.bincount(inv, weights=h[sub], minlength=len(bu))
    out = pd.DataFrame({"unit": bu, "unit_mz": w / np.where(hs > 0, hs, np.nan)})
    return out.sort_values("unit_mz", kind="mergesort").reset_index(drop=True)


@pytest.mark.parametrize("step", [7, 1000, 1 << 18])
def test_unit_lines_by_steps_equals_the_one_pass_bit_for_bit(monkeypatch, step):
    rng = np.random.default_rng(3)
    n = 20_000
    units = rng.integers(-1, 400, n)
    mz = 100 + units * 0.37 + rng.normal(0, 1e-4, n)
    mz[rng.random(n) < 0.01] = np.nan
    h = rng.lognormal(8, 2, n)
    h[rng.random(n) < 0.02] = 0.0
    sn = h / 300.0
    sn[rng.random(n) < 0.01] = np.nan
    ref = _unit_lines_one_pass(units, mz, h, sn, 5.0)
    monkeypatch.setattr(HC, "_ORDER_STEP", step)
    got = HC.unit_lines(units, pd.Series(mz), pd.Series(h), sn, 5.0)
    assert list(got.columns) == list(ref.columns) and len(got) == len(ref) > 300
    for c in ref.columns:
        assert got[c].to_numpy().tobytes() == ref[c].to_numpy().tobytes(), c


@pytest.mark.parametrize("n,seed", [(1, 0), (2, 1), (7, 2), (40, 3), (41, 4)])
def test_the_sparse_reads_give_the_full_reads_bit_for_bit(n, seed):
    """stat / comp on the spectra holding a partner only equal the n-long read + np.median, ties included."""
    rng = np.random.default_rng(seed)
    k = 30 * n
    ri = rng.integers(0, n, k)
    d = np.round(rng.uniform(-4.1, 6.1, k), 3)                      # repeated offsets
    ph = np.round(rng.lognormal(3, 1, k), 1)                         # repeated heights
    p = HC.Parent(np.arange(n), rng.lognormal(6, 1, n), np.full(n, 30.0), ri, d, ph)
    assert p._sparse
    slow = HC.Parent(p.sp, p.hM, p.sn, ri, d, ph)
    slow._sparse = False
    wins = [(lo, lo + w) for lo in np.r_[-4.2, rng.uniform(-4.2, 6.2, 60)] for w in (0.0, 0.001, 0.01, 0.2, 11.0)]
    for lo, hi in wins:
        a, b = p.stat(lo, hi), slow.stat(lo, hi)
        assert set(a) == set(b)
        for key in a:
            assert np.float64(a[key]).tobytes() == np.float64(b[key]).tobytes(), (lo, hi, key, a, b)
        c1, c2 = p.comp(lo - 0.05, hi + 0.05, lo, hi), slow.comp(lo - 0.05, hi + 0.05, lo, hi)
        assert np.float64(c1).tobytes() == np.float64(c2).tobytes(), (lo, hi, c1, c2)
    # a non-positive height reads on the full path
    assert not HC.Parent(p.sp, p.hM, p.sn, ri, d, np.r_[0.0, ph[1:]])._sparse


def test_build_table_rereads_the_parent_of_a_target_as_the_one_pass_build():
    """build_table's re-read pass: a Br+Cl target (naled-like -HBr line) whose co-present parent at +HBr carries a
    CHNO pattern (it requires no element) holds that parent as heights alone in the first pass; slim() keeps it as a
    parent of a target, re-read by iter_parents(only=). Its keys and every array equal the one-pass extraction's."""
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_halclusters as T

    n = 24
    sc = np.exp(np.random.default_rng(5).normal(0.0, 0.5, n))
    t = T.ion_mz(T.NALED_LIKE_HBR)
    tgt = T.series([(T.NALED_LIKE_HBR, 120, ())], n=n, scale=sc, seed=5)
    par = T.series([("C10H16NO4", 100, ())], n=n, scale=sc, seed=6)
    par["mz"] = par["mz"] + (t + HC.loss_mass("HBr") - T.ion_mz("C10H16NO4"))
    S = pd.concat([tgt, par], ignore_index=True)
    lines = [t, t + HC.loss_mass("HBr")]
    calls = []
    real = HC.iter_parents

    def spy(*a, **k):
        calls.append(k.get("only"))
        return real(*a, **k)

    HC.iter_parents = spy
    try:
        table = HC.build_table(S, lines, resolution=T.R, sw=dict(HC.switches({}), assoc="1"))
    finally:
        HC.iter_parents = real
    L = table.lines
    assert bool(L.at[0, "is_target_b"]) and len(table.assoc) == 1
    assert not any(L.at[1, f"req_{x}"] for x in HC.ELEMENTS) and not bool(L.at[1, "is_target_b"])
    assert bool(L.at[1, "_parent_of_target"])
    assert calls == [None, [1]]                                  # the re-read pass ran, for the parent alone
    ref = _one_pass(S, lines)
    assert sorted(ref) == [0, 1]
    sl = table.slim().parents
    assert sorted(sl) == [0, 1] and all(isinstance(p, HC.Parent) for p in sl.values())
    _same(sl, ref)
