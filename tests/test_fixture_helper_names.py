"""Test helpers loaded by `sys.path.insert(<fixture dir>)` + `import <name>` share one module namespace per
pytest process: a second helper with the same module name would be served the first one from sys.modules
(two `harness.py` did that once: a suite shard failed at collection). Every helper module under tests/fixtures
has a module name of its own."""
import collections
import os

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def test_no_two_fixture_helpers_share_a_module_name():
    names = collections.defaultdict(list)
    for root, _dirs, files in os.walk(FIX):
        for f in files:
            if f.endswith(".py") and f != "__init__.py":
                names[f[:-3]].append(os.path.relpath(os.path.join(root, f), FIX))
    assert {k: v for k, v in names.items() if len(v) > 1} == {}
