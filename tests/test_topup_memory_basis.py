"""The top-up memory guard judges the cgroup's ANONYMOUS memory, not memory.current.

memory.current counts the page cache, which the kernel drops under pressure: a guard on it trips on
cache, and then whether a run reads its extra files depends on the machine. The reader takes
memory.stat `anon`, else memory.current minus `inactive_file`, else memory.current, and the guard's
record names the figure it used. Fake cgroup trees only.

Run: pytest tests/test_topup_memory_basis.py -q
"""
from __future__ import annotations

import pytest

from peaky.batch import topup as TU

GIB = 1 << 30


def _tree(tmp_path, *, current=None, stat=None, limit="max", parent_limit=None):
    """A fake cgroup v2 tree: proc file naming /grp/job, the job's files, its parent's memory.max."""
    base = tmp_path / "cg"
    job = base / "grp" / "job"
    job.mkdir(parents=True)
    if current is not None:
        (job / "memory.current").write_text(f"{current}\n")
    if stat is not None:
        (job / "memory.stat").write_text("".join(f"{k} {v}\n" for k, v in stat.items()))
    (job / "memory.max").write_text(f"{limit}\n")
    if parent_limit is not None:
        (base / "grp" / "memory.max").write_text(f"{parent_limit}\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/grp/job\n")
    return dict(base=str(base), proc_cgroup=str(proc))


def test_anon_is_the_figure_when_memory_stat_has_it(tmp_path):
    kw = _tree(tmp_path, current=9 * GIB, stat={"anon": 2 * GIB, "file": 7 * GIB, "inactive_file": 5 * GIB},
               limit=10 * GIB)
    assert TU.cgroup_memory(basis=True, **kw) == (2 * GIB, 10 * GIB, TU.MEM_BASIS_ANON)
    assert TU.cgroup_memory(**kw) == (2 * GIB, 10 * GIB)


def test_the_unreclaimable_terms_add_to_anon_each_where_present(tmp_path):
    # shmem: files on a RAM disk, charged to the cgroup and not reclaimable without swap
    stat = {"anon": 2 * GIB, "shmem": GIB, "slab_unreclaimable": 100, "kernel_stack": 20, "pagetables": 3,
            "slab_reclaimable": 7 * GIB, "file": 7 * GIB, "inactive_file": 5 * GIB}
    kw = _tree(tmp_path / "a", current=9 * GIB, stat=stat, limit=10 * GIB)
    assert TU.cgroup_memory(basis=True, **kw) == (3 * GIB + 123, 10 * GIB, TU.MEM_BASIS_ANON)
    assert TU.MEM_BASIS_ANON == "anon+unreclaimable"
    kw = _tree(tmp_path / "b", current=9 * GIB, stat={"anon": 2 * GIB, "shmem": GIB}, limit=10 * GIB)
    assert TU.cgroup_memory(basis=True, **kw)[0] == 3 * GIB


def test_without_anon_current_minus_inactive_file(tmp_path):
    kw = _tree(tmp_path, current=9 * GIB, stat={"file": 7 * GIB, "inactive_file": 5 * GIB}, limit=10 * GIB)
    assert TU.cgroup_memory(basis=True, **kw) == (4 * GIB, 10 * GIB, TU.MEM_BASIS_NO_INACTIVE_FILE)


@pytest.mark.parametrize("stat", [None, {"file": 7}])
def test_without_either_key_or_file_the_current_figure_as_before(tmp_path, stat):
    kw = _tree(tmp_path, current=9 * GIB, stat=stat, limit="max", parent_limit=10 * GIB)
    assert TU.cgroup_memory(basis=True, **kw) == (9 * GIB, 10 * GIB, TU.MEM_BASIS_CURRENT)


def test_no_limit_or_no_current_is_no_guard(tmp_path):
    assert TU.cgroup_memory(basis=True, **_tree(tmp_path / "a", current=GIB, stat={"anon": 1})) is None
    assert TU.cgroup_memory(basis=True, **_tree(tmp_path / "b", stat={"anon": 1}, limit=GIB)) is None


def test_the_guard_does_not_trip_on_cache_and_records_the_basis(tmp_path):
    # 9.5 GiB in use of which 7 GiB is page cache: memory.current alone would trip the 0.92 x 10 GiB line
    kw = _tree(tmp_path, current=int(9.5 * GIB), stat={"anon": int(2.5 * GIB), "inactive_file": 6 * GIB},
               limit=10 * GIB)
    args = dict(n_new=1, n_rerun=0, n_read=1, per_file_held=GIB // 4, per_file_levels=GIB // 4, series_bytes=0)
    on_anon = TU.MemoryGuard(lambda: TU.cgroup_memory(basis=True, **kw)).check(**args)
    assert on_anon["memory_basis"] == TU.MEM_BASIS_ANON and on_anon["current_bytes"] == int(2.5 * GIB)
    assert not on_anon["tripped"]
    on_current = TU.MemoryGuard(lambda: (int(9.5 * GIB), 10 * GIB)).check(**args)
    assert on_current["memory_basis"] == TU.MEM_BASIS_CURRENT and on_current["tripped"]
    # the stop rule is the same: only the figure changed
    assert on_anon["frac"] == on_current["frac"] == TU.MEM_GUARD_FRAC


def test_the_default_reader_names_its_basis():
    assert TU.MemoryGuard().reader is TU.cgroup_memory_basis
    got = TU.cgroup_memory_basis()
    assert got is None or (len(got) == 3 and got[1] > 0 and got[2] in
                           (TU.MEM_BASIS_ANON, TU.MEM_BASIS_NO_INACTIVE_FILE, TU.MEM_BASIS_CURRENT))
