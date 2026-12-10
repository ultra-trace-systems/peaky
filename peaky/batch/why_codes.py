"""The closed why_code vocabulary: a re-export of ``peaky.assignment.levels.vocab`` (the one list).

Kept so every trace-record caller keeps its import (``from peaky.batch import why_codes as W``); nothing
is defined here.
"""
from __future__ import annotations

from peaky.assignment.levels.vocab import (  # noqa: F401
    FAILED,
    GROUPS,
    MEASURED,
    NONE,
    NOT_RUN,
    NOT_TESTABLE,
    PASSED,
    RESULTS,
    WHY_CODES,
    check,
    check_result,
    group,
)

__all__ = ["FAILED", "GROUPS", "MEASURED", "NONE", "NOT_RUN", "NOT_TESTABLE", "PASSED", "RESULTS", "WHY_CODES",
           "check", "check_result", "group"]
