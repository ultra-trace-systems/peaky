"""Test-session settings: the tests never read the user's installed name universe (levels.universe). A test that
needs one injects it (tests/universe_fixtures.py). Nor do they inherit the caller's shell switches (--list-roles,
--universe, --universe-roles, --level-options, the review store): each is read at import or per call."""
import os
import sys

os.environ["PEAKY_UNIVERSE_DIR"] = os.path.join(os.path.dirname(__file__), "data", "no-universe-installed")

for _k in ("PEAKY_LIST_ROLES", "PEAKY_UNIVERSE", "PEAKY_UNIVERSE_ROLES", "PEAKY_LEVEL_OPTIONS", "PEAKY_REVIEW_STORE"):
    os.environ.pop(_k, None)
# ... nor the HC0 switches and reference (batch/halclusters.py): unset = the module defaults
for _k in ("PEAKY_POOL_GATE_AREA", "PEAKY_HC0_VK", "PEAKY_HC0_TIER", "PEAKY_HC0_ASSOC", "PEAKY_HC0_REFERENCE"):
    os.environ.pop(_k, None)


import pytest  # noqa: E402

#: the CLI's switches live in the process environment (`_apply_universe_flags` sets them for the batch workers);
#: a test that drives a command must not hand its switches to the next test
_CLI_ENV = ("PEAKY_LIST_ROLES", "PEAKY_UNIVERSE", "PEAKY_UNIVERSE_ROLES", "PEAKY_LEVEL_OPTIONS")


@pytest.fixture(autouse=True)
def _cli_switches_do_not_leak():
    saved = {k: os.environ.get(k) for k in _CLI_ENV}
    # the in-process universe settings too (levels.universe.CONFIG: a relevel_run / universe_for_relevel or
    # _apply_universe_flags call configures them; a later test's pool would record those roles)
    uv = sys.modules.get("peaky.assignment.levels.universe")
    uv_saved = dict(uv.CONFIG) if uv is not None else {}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    uv = sys.modules.get("peaky.assignment.levels.universe")
    if uv is not None:
        uv.configure(**uv_saved)


def pytest_collectstart(collector):
    """Before EACH test module is imported: a module that drove a command at import (test_cli,
    test_admission_integration) must not hand its switches to the script-style checks of the module collected after
    it (tests/test_conftest_cli_env.py)."""
    if isinstance(collector, pytest.Module):
        for k in _CLI_ENV:
            os.environ.pop(k, None)


def pytest_collection_finish(session):
    """Some modules drive a command at import (test_cli, test_admission_integration: script-style checks run at
    collection); the switches it set must not reach the tests collected after it."""
    for k in _CLI_ENV:
        os.environ.pop(k, None)
