"""tests/conftest.py keeps the CLI's environment switches (--list-roles, --universe, --universe-roles,
--level-options) from leaking between modules AT COLLECTION: a module that drives a command at import (test_cli,
test_admission_integration) sets them, and a script-style module collected after it must run its import-time checks
on a clean environment. Driven as a nested pytest run (a subprocess) over two synthetic modules and the repo's own
conftest."""
import os
import shutil
import subprocess
import sys

CONFTEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conftest.py")

LEAK = '''import os
os.environ["PEAKY_LIST_ROLES"] = "off"          # what `peaky batch` without --list-roles sets, at import
os.environ["PEAKY_LEVEL_OPTIONS"] = "tof_3c_base=4b"


def test_leaks():
    pass
'''

AFTER = '''import os
SEEN = {k: os.environ.get(k) for k in ("PEAKY_LIST_ROLES", "PEAKY_LEVEL_OPTIONS")}   # an import-time check


def test_a_module_collected_after_a_leaking_one_sees_a_clean_env():
    assert SEEN == {"PEAKY_LIST_ROLES": None, "PEAKY_LEVEL_OPTIONS": None}, SEEN
'''


def test_a_module_collected_after_one_that_sets_the_cli_switches_imports_on_a_clean_env(tmp_path):
    shutil.copy(CONFTEST, tmp_path / "conftest.py")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_a_leak.py").write_text(LEAK)          # collected first (file order)
    (tmp_path / "test_b_after.py").write_text(AFTER)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PEAKY_")}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
                       cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2 passed" in r.stdout, r.stdout


# the universe settings a library call sets in-process (relevel_run / universe_for_relevel configure levels.universe)
# are this test's alone: the next test reads the defaults (a relevel test once handed its recorded roles to a pool)
def test_a_relevel_style_call_configures_the_universe_settings_in_process():
    from peaky.assignment.levels import universe as UV
    from peaky.lists.universe import schema as SCH
    UV.configure(spec="none", roles=SCH.load(how="recorded"), options={"tof_3c_base": "4b"})
    assert UV.CONFIG["roles"].how == "recorded"


def test_the_next_test_reads_the_default_universe_settings():
    from peaky.assignment.levels import universe as UV
    assert UV.CONFIG == {"spec": None, "roles": None, "options": None, "recorded": None}
