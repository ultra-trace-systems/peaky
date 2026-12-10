"""Long files cut into time slices: virtual samples where a peak is bright.

Mascope gives one averaged spectrum per file (sample item). A compound present
for half an hour of an 18-hour file is diluted 36-fold in that average, and a
peak that reaches S/N 5 for that half hour can sit below it in the file. The
rule "every peak that reaches S/N 5 in any spectrum is assigned where it is
bright" therefore has to see inside long files. This module cuts a file longer
than `SLICE_ABOVE_MIN` into `SLICE_MIN`-minute virtual samples; the per-slice
peak tables are read from the server (io_mascope.fetch_slice_peaks) and look
like a batch peak table, so downstream code can treat a slice as a sample.

**Measured (2026-11-14).** An 18.2-h Orbitrap file (1,140 peaks, all 36 slices
read with io_mascope.fetch_slice_peaks): 77 of its peaks (6.8 %) reach S/N 5 in
some 30-min slice but not in the file average (1,047 do in the average), their
best slice a median 13x the file mean; a 300-peak estimate gave 6.3 % for 30-min
and 5.0 % for 5-min slices, so 30-min slices beat 5-min ones on that file.
30-min TOF files gain almost nothing (only 1.7 % of their peaks vary enough for
a 5-min slice to beat the average). Hence the defaults: slice only what is
longer than an hour, into half hours. Slices complement the average and do not
replace it: a steady peak's S/N falls by sqrt(36) = 6 in a 30-min slice of an
18-h file (3 of the file's S/N-5 peaks reach S/N 5 in no slice), so the wiring
must keep the file beside its slices.

**The planner (`plan_slices`, pure).** From the batch sample table (`t0`, `t1`
per sample item: its first and last scan, seconds from the file's start, as
io_mascope.fetch_batch_samples gives them) a sample longer than
`SLICE_ABOVE_MIN` minutes (strictly) is cut into consecutive slices of
`SLICE_MIN` minutes from floor(t0) on; the last slice ends at ceil(t1) (every
scan is inside a slice, edges are whole seconds). A remainder shorter than
`SLICE_TAIL_MIN_FRAC` of a slice is absorbed by the last slice (a 67-min file is
30 + 37 min, not 30 + 30 + 7: a 7-min slice would carry 2x the noise of the
others); a longer one is a slice of its own (80 min = 30 + 30 + 20). A sample
whose cut would give one slice (a slice longer than the file), or whose length
is unknown, stays whole. `slice_above` or `slice_min` = 0 disables slicing.
Each slice is a virtual sample `<sample_item_id>@<t0>-<t1>` (whole seconds,
`virtual_id`; `parse_virtual_id` reads it back) whose `datetime_utc` is the
sample's (the file's start) + t0.

**S/N of a slice (`slice_sn`, `slice_rows`).** The server's `signal_to_noise`
in a time-ranged read is the WHOLE FILE's, not the window's, by design (the
server's ranged read aggregates the window's heights and areas but returns the
stored per-peak S/N of the file): on the 18.2-h file all 41,040 (peak, window)
S/N of the 36 ranged reads were bit-equal to the file read's, while a peak's
window height over its file height had a median of 0.33 and a 90th percentile
of 2.6 (max 31) across those reads, and 26 % of the (peak, window) rows had
zero height -- every window has peaks absent from it (2026-11-14). So a slice's
S/N is estimated as

    S/N_slice = S/N_file x (h_slice / h_file) x sqrt(slice length / file length)

-- the slice's mean signal over the file's, with the noise of an average of
fewer scans (white noise: sqrt(N)). `slice_rows` decides it PER PEAK
(`sn_sources`), against that peak's own row of the file read:
  * `file_scaled` (the default): the peak is in the file read with a known S/N
    and the window's S/N equals it (within `SN_SAME_RTOL`) or is missing --
    the file's S/N, scaled as above;
  * `window`: the file's S/N is known and the window's differs from it -- a
    server that measured the window; its value is kept;
  * `none`: the peak is in the file read without an S/N -- NaN;
  * `unmatched`: the peak is not in the file read at all -- NaN, never the raw
    value (which on this server would be the unscaled file S/N, 6x too high
    in a 30-min slice of an 18-h file).
A per-read decision would let one odd peak, or an empty join, flip every row
of the read to `window` and keep the unscaled S/N for all of them. The counts
of each path are in the result (`attrs['sn_source']`; per sample in
io_mascope.fetch_slice_peaks' record). The file's own S/N and height ride along
(`signal_to_noise_file`, `height_file`).

**Limits, said in the output.** Only peaks of the file's averaged spectrum can
be sliced: the server's per-peak time series exist for the peaks its picker
found in the average, so a compound too diluted to be picked there is not in
any slice. That needs the server to re-pick per slice (a Mascope feature
request, outside this plan). A peak with zero height in a window is not in that
slice's table.

**Wiring.** `assign_batch.run` plans the slices of the roster's files
longer than `--slice-above`, reads them (io_mascope.fetch_slice_peaks) and adds
them to THE COVERAGE RULE's table (sampling module note) as virtual samples
BESIDE the file averages, never replacing them; the cover and the episode stage
read the averages only. A slice's brightness follows its file's S/N verdict
(sampling.brightness: 'server' -> the file-scaled S/N above, a fallback file ->
the counting S/N of the slice's heights). A slice the residual stage selects is
assigned from its own peak table (assign.run(peaks=), scored at its file's
snapshot) and its ledger rows carry `parent_sample_item_id`, `slice_t0`,
`slice_t1`. The flags are recorded in the run manifest (`config_record`,
`extra.slicing`) and batch_summary['selection']['slices'].
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

__version__ = "0.3.1"  # 0.3.1: TIMESERIES_S_PER_PEAK (the slice read's estimate)
#                          0.3.0: wired into the batch selection (the coverage rule's table; config_record says so)
#                          0.2.0: the S/N path is decided per peak (`sn_sources`; `unmatched` rows get NaN);
#                          config_record carries refresh_cache. 0.1.0: the planner, slice_sn, slice_rows

#: A sample (file) longer than this many minutes is cut into slices (strictly
#: longer: a 60-min file stays whole). 0 disables slicing. `--slice-above`.
SLICE_ABOVE_MIN = 60.0

#: The slice length in minutes. 30 min gave more S/N-5 peaks than 5 min on the
#: 18.2-h Orbitrap file (+6.3 % vs +5.0 % of its peaks). 0 disables. `--slice-min`.
SLICE_MIN = 30.0

#: A remainder shorter than this share of a slice joins the last slice instead
#: of becoming a short, noisier slice of its own.
SLICE_TAIL_MIN_FRAC = 0.5

#: Server seconds to compute one peak's time series (`samples.get_peak_timeseries`, one call per
#: peak; measured 2-7 s per peak on the campaign servers, 2026-11-14): the slice read's estimate
#: (assign_batch._slice_candidates) is n_peaks x this range. A peak whose series exists costs nothing.
TIMESERIES_S_PER_PEAK = (2.0, 7.0)

#: Where a slice row's signal_to_noise came from (`sn_sources`, per peak).
SN_FILE_SCALED, SN_WINDOW, SN_NONE, SN_UNMATCHED = "file_scaled", "window", "none", "unmatched"
SN_SOURCES = (SN_FILE_SCALED, SN_WINDOW, SN_NONE, SN_UNMATCHED)

#: A window S/N within this relative distance of the peak's file S/N IS the
#: file's (`file_scaled`). Measured: all 41,040 (peak, window) S/N of the 18.2-h
#: file's 36 ranged reads were bit-equal to the file read's (2026-11-14); 1e-6
#: allows a float32 round trip (~6e-8) and nothing a measured window would give.
SN_SAME_RTOL = 1e-6

_VID = re.compile(r"^(?P<sid>.+)@(?P<t0>\d+)-(?P<t1>\d+)$")

#: The per-peak columns of a batch peak table a slice row carries (when the
#: server read has them), in that table's order.
PEAK_COLS = ("peak_id", "mz", "sparsity", "signal_to_noise", "area", "height")


def virtual_id(sample_id: str, t0: int, t1: int) -> str:
    """The virtual sample id of the slice [t0, t1] s of `sample_id`."""
    return f"{sample_id}@{int(t0)}-{int(t1)}"


def parse_virtual_id(vid: str):
    """`(sample_id, t0, t1)` of a virtual sample id, None for a plain sample id."""
    m = _VID.match(str(vid))
    if not m:
        return None
    return m.group("sid"), int(m.group("t0")), int(m.group("t1"))


def is_virtual_id(vid: str) -> bool:
    return parse_virtual_id(vid) is not None


def _check(slice_above, slice_min) -> tuple[float, float]:
    a, s = float(slice_above or 0), float(slice_min or 0)
    if not (math.isfinite(a) and math.isfinite(s)) or a < 0 or s < 0:
        raise ValueError(f"slice_above / slice_min must be >= 0 minutes (0 = off), got {slice_above!r} / {slice_min!r}")
    return a, s


def enabled(slice_above=SLICE_ABOVE_MIN, slice_min=SLICE_MIN) -> bool:
    a, s = _check(slice_above, slice_min)
    return a > 0 and s > 0


def config_record(slice_above=SLICE_ABOVE_MIN, slice_min=SLICE_MIN, refresh_cache: bool = False) -> dict:
    """The run manifest's record of the slicing knobs (`extra.slicing`).
    `refresh_cache` (`--refresh-slice-cache`): discard the per-sample slice caches
    and the time-series ledger's refusals and read everything again
    (io_mascope.fetch_slice_peaks(refresh=True))."""
    a, s = _check(slice_above, slice_min)
    return {"slice_above_min": a, "slice_min": s, "enabled": a > 0 and s > 0,
            "refresh_cache": bool(refresh_cache),
            "wired_into_selection": True, "version": __version__,
            "note": "the slices join the coverage rule beside the file averages (assign_batch.run); the cover "
                    "and the episode stage read the averages only"}


def slice_edges(t0: float, t1: float, slice_s: float) -> list[tuple[int, int]]:
    """Whole-second slice edges covering [t0, t1]: `slice_s`-long slices from
    floor(t0), the last one ending at ceil(t1); a tail shorter than
    SLICE_TAIL_MIN_FRAC of a slice joins the last slice."""
    a, b = int(math.floor(t0)), int(math.ceil(t1))
    step = int(round(slice_s))
    if step <= 0 or b <= a:
        return [(a, b)]
    n_full = (b - a) // step
    if n_full == 0:
        return [(a, b)]
    starts = [a + k * step for k in range(n_full)]
    edges = [(s, s + step) for s in starts]
    tail = b - (a + n_full * step)
    if tail >= SLICE_TAIL_MIN_FRAC * step:
        edges.append((a + n_full * step, b))
    else:
        edges[-1] = (edges[-1][0], b)
    return edges


def plan_slices(samples: pd.DataFrame, *, slice_above=SLICE_ABOVE_MIN, slice_min=SLICE_MIN) -> pd.DataFrame:
    """One row per (virtual) sample: a sliced sample becomes its slices, every
    other sample one row with its own id. Columns: `sample_item_id` (virtual or
    the sample's), `parent_sample_item_id`, `sliced`, `slice_t0`, `slice_t1`,
    `file_t0`, `file_t1`, `datetime_utc` (the sample's + slice_t0 s),
    `sample_item_name`, plus `sample_batch_name` when the table has it."""
    a_min, s_min = _check(slice_above, slice_min)
    on = a_min > 0 and s_min > 0
    rows = []
    for r in samples.to_dict("records"):
        sid = str(r["sample_item_id"])
        t0, t1 = pd.to_numeric(r.get("t0"), errors="coerce"), pd.to_numeric(r.get("t1"), errors="coerce")
        dt = pd.to_datetime(r.get("datetime_utc"), utc=True, errors="coerce")
        name = r.get("sample_item_name", sid)
        base = {"parent_sample_item_id": sid, "file_t0": t0, "file_t1": t1}
        if "sample_batch_name" in r:
            base["sample_batch_name"] = r["sample_batch_name"]
        known = bool(np.isfinite(t0) and np.isfinite(t1) and t1 > t0)
        edges = (slice_edges(t0, t1, s_min * 60.0)
                 if on and known and (t1 - t0) > a_min * 60.0 else None)
        if not edges or len(edges) < 2:
            rows.append({**base, "sample_item_id": sid, "sliced": False,
                         "slice_t0": t0, "slice_t1": t1, "datetime_utc": dt, "sample_item_name": name})
            continue
        for a, b in edges:
            rows.append({**base, "sample_item_id": virtual_id(sid, a, b), "sliced": True,
                         "slice_t0": a, "slice_t1": b,
                         "datetime_utc": dt + pd.Timedelta(seconds=a) if pd.notna(dt) else dt,
                         "sample_item_name": f"{name} @{a}-{b}s"})
    cols = ["sample_item_id", "parent_sample_item_id", "sliced", "slice_t0", "slice_t1", "file_t0", "file_t1",
            "datetime_utc", "sample_item_name"] + (["sample_batch_name"] if "sample_batch_name" in samples else [])
    return pd.DataFrame(rows, columns=cols)


def slice_sn(sn_file, h_slice, h_file, slice_s, file_s):
    """S/N of a slice from the file's: S/N_file x (h_slice / h_file) x sqrt(slice_s / file_s).
    Works on scalars and arrays; NaN where an input is missing or h_file <= 0."""
    sn_file, h_slice, h_file = (np.asarray(x, dtype=float) for x in (sn_file, h_slice, h_file))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(h_file > 0, h_slice / h_file, np.nan)
    out = sn_file * ratio * math.sqrt(max(float(slice_s), 0.0) / float(file_s)) if file_s > 0 else np.nan * sn_file
    return float(out) if np.ndim(out) == 0 else out


def _effective_length(sl) -> tuple[float, float]:
    """(slice length, file length) in s, the slice clipped to the file's scans."""
    f0, f1 = float(sl["file_t0"]), float(sl["file_t1"])
    a, b = max(float(sl["slice_t0"]), f0), min(float(sl["slice_t1"]), f1)
    return max(b - a, 0.0), max(f1 - f0, 0.0)


def sn_sources(sn_window, sn_file, matched) -> np.ndarray:
    """Per row, where a slice row's S/N comes from (module note): `unmatched`
    (no row in the file read), `none` (the file's S/N unknown), `window` (the
    window's S/N known and different from the file's beyond SN_SAME_RTOL),
    else `file_scaled`."""
    w = np.asarray(sn_window, dtype=float)
    f = np.asarray(sn_file, dtype=float)
    m = np.asarray(matched, dtype=bool)
    with np.errstate(invalid="ignore"):
        same = np.isclose(w, f, rtol=SN_SAME_RTOL, atol=0.0)
    out = np.full(len(w), SN_FILE_SCALED, dtype=object)
    out[np.isfinite(f) & np.isfinite(w) & ~same] = SN_WINDOW
    out[~np.isfinite(f)] = SN_NONE
    out[~m] = SN_UNMATCHED
    return out


def slice_rows(window: pd.DataFrame, file_peaks: pd.DataFrame, sl) -> pd.DataFrame:
    """The batch-table rows of one slice: the window read's peaks with height > 0,
    `sample_item_id` = the virtual id, the slice's datetime and name, the S/N of
    the slice (see the module note), and the parent / slice / file columns."""
    cols = [c for c in PEAK_COLS if c in window.columns]
    w = window.drop_duplicates("peak_id")[cols].copy()
    w = w[pd.to_numeric(w["height"], errors="coerce") > 0]
    f = file_peaks.drop_duplicates("peak_id").set_index("peak_id")
    matched = w["peak_id"].isin(f.index).to_numpy()
    w["height_file"] = w["peak_id"].map(f["height"]).astype(float)
    w["signal_to_noise_file"] = (w["peak_id"].map(f["signal_to_noise"]).astype(float)
                                 if "signal_to_noise" in f else np.nan)
    sn_w = (pd.to_numeric(w["signal_to_noise"], errors="coerce").to_numpy(dtype=float)
            if "signal_to_noise" in w else np.full(len(w), np.nan))
    src = sn_sources(sn_w, w["signal_to_noise_file"].to_numpy(dtype=float), matched)
    slice_s, file_s = _effective_length(sl)
    scaled = slice_sn(w["signal_to_noise_file"].to_numpy(dtype=float), w["height"].to_numpy(dtype=float),
                      w["height_file"].to_numpy(dtype=float), slice_s, file_s)
    w["signal_to_noise"] = np.where(src == SN_FILE_SCALED, scaled,
                                    np.where(src == SN_WINDOW, sn_w, np.nan)).astype(float)
    w["sn_source"] = src
    head = {"sample_item_id": sl["sample_item_id"], "sample_item_name": sl["sample_item_name"],
            "datetime_utc": sl["datetime_utc"]}
    if "sample_batch_name" in sl and pd.notna(sl.get("sample_batch_name")):
        head = {"sample_batch_name": sl["sample_batch_name"], **head}
    for i, (k, v) in enumerate(head.items()):
        w.insert(i, k, v)
    w["parent_sample_item_id"] = sl["parent_sample_item_id"]
    w["slice_t0"] = int(sl["slice_t0"])
    w["slice_t1"] = int(sl["slice_t1"])
    w = w.reset_index(drop=True)
    w.attrs["sn_source"] = sn_source_counts(w)
    return w


def sn_source_counts(rows: pd.DataFrame) -> dict:
    """How many slice rows took each S/N path (`SN_SOURCES`; zeros included)."""
    vc = rows["sn_source"].value_counts() if "sn_source" in rows else pd.Series(dtype=int)
    return {k: int(vc.get(k, 0)) for k in SN_SOURCES}
