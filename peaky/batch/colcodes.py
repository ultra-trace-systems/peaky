"""Per-row text columns of a batch series as codes into their distinct values.

A stage that reads a text column of the whole stamped series (a role, a formula, an adduct) used to
convert it row by row (``col.astype(object).where(col.notna(), "").astype(str)``): one new Python string
per row and a sort-sized transient per column on a large batch. The values it reads are few, so the
same strings come out of a factorization: each distinct value is converted once, by that very
expression, and the rows hold an int code into them (`text_codes`) or a shared reference to the one
converted string (`text_array`). Equal to the row-wise conversion element by element."""
from __future__ import annotations

import numpy as np
import pandas as pd

__version__ = "0.2.1"  # object_array / pair_keys exact on text with NUL characters; 0.2.0: object_array


def _as_text(values: pd.Series) -> pd.Series:
    """The row-wise conversion the stages used: NA -> "", everything else str()."""
    return values.astype(object).where(values.notna(), "").astype(str)


def text_codes(col: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(codes, values) with ``values[codes]`` equal, row by row, to the text conversion of `col`
    (NA -> "", else str()). `values` is an object array of distinct str (each converted string
    once), `codes` an int64 array into it.

    A string or categorical column, or an object column of str and NA only, is factorized (its
    distinct values convert alone); any other column converts row by row first, since an object
    column can hold values that hash equal but print differently (1, 1.0, True)."""
    if isinstance(col.dtype, (pd.StringDtype, pd.CategoricalDtype)) or (
            col.dtype == object and pd.api.types.infer_dtype(col, skipna=True) in ("string", "empty")):
        codes, uniq = pd.factorize(col, use_na_sentinel=True)
        conv = _as_text(pd.Series(np.asarray(uniq, dtype=object), dtype=object)).tolist() + [""]
    else:
        codes, uniq = pd.factorize(_as_text(col), use_na_sentinel=True)
        conv = [str(u) for u in uniq] + [""]
    codes = np.where(codes < 0, len(conv) - 1, codes)
    # two raw values can convert to one string ("" and NA): one code per converted string
    inv, vals = pd.factorize(np.asarray(conv, dtype=object))
    out = np.empty(len(vals), dtype=object)
    out[:] = [str(v) for v in vals]
    return inv[codes].astype(np.int64, copy=False), out


def text_array(col: pd.Series) -> np.ndarray:
    """The text conversion of `col` as an object array (``_as_text(col).to_numpy()``), each distinct
    string one shared object: 8 bytes per row."""
    codes, vals = text_codes(col)
    return vals[codes]


def object_array(col: pd.Series) -> np.ndarray:
    """``col.astype(object).to_numpy()`` element by element (the same str values, the same missing
    value: the dtype's own ``na_value``), at 8 bytes per row: a pyarrow-backed string column (pandas'
    default str, string[pyarrow]) is factorized and each distinct value converted once, so the rows share
    the one converted object instead of one new Python string per row. Any other column (a python-backed
    string column, whose rows already are Python strings, object, numeric, categorical, ...) converts as
    before: pandas' object hashtable compares C strings, so a factorization of Python strings would join
    two values that differ only after a NUL character."""
    if not (isinstance(col.dtype, pd.StringDtype) and col.dtype.storage == "pyarrow"):
        return col.astype(object).to_numpy()
    codes, uniq = pd.factorize(col, use_na_sentinel=True)
    vals = np.empty(len(uniq) + 1, dtype=object)
    vals[:-1] = np.asarray(uniq, dtype=object)
    vals[-1] = col.dtype.na_value                 # code -1 (missing) reads the last slot
    return vals[codes]


def _factorize_str(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``pd.factorize`` of an object array of str (no missing value), exact: pandas' object hashtable
    compares C strings, so two values that differ only after a NUL character share a code there; when
    a value is not its code's distinct value, the codes come from a dict of the values instead."""
    codes, uniq = pd.factorize(v)
    uniq = np.asarray(uniq, dtype=object)
    if len(v) and (uniq[codes] != v).any():
        seen: dict = {}
        codes = np.fromiter((seen.setdefault(x, len(seen)) for x in v.tolist()), dtype=np.int64, count=len(v))
        uniq = np.empty(len(seen), dtype=object)
        uniq[:] = list(seen)
    return codes, uniq


def pair_keys(a, b) -> np.ndarray:
    """``list(zip(a, b))`` as an object array of 2-tuples, row by row equal to it, each distinct pair of
    str values one shared tuple (8 bytes per row instead of a new tuple per row). Rows where either
    value is missing, and every row when either array holds anything but str and missing values, get
    their own tuple of the very objects of that row, as zip makes it."""
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    out = np.empty(len(a), dtype=object)
    if not len(a):
        return out
    na = pd.isna(a) | pd.isna(b)
    ok = np.flatnonzero(~na)
    if len(ok) and not (pd.api.types.infer_dtype(a[ok], skipna=False) == "string"
                        and pd.api.types.infer_dtype(b[ok], skipna=False) == "string"):
        na[:] = True                       # anything but str: the row-wise tuples
        ok = ok[:0]
    if len(ok):
        ca, ua = _factorize_str(a[ok])
        cb, ub = _factorize_str(b[ok])
        pc = ca.astype(np.int64) * len(ub) + cb
        upc, inv = np.unique(pc, return_inverse=True)
        tup = np.empty(len(upc), dtype=object)
        for j, p in enumerate(upc.tolist()):
            tup[j] = (ua[p // len(ub)], ub[p % len(ub)])
        out[ok] = tup[inv.reshape(-1)]
    for i in np.flatnonzero(na).tolist():
        out[i] = (a[i], b[i])
    return out
