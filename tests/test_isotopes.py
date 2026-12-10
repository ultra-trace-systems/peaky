"""Offline tests for isotopes.py (the prescan, the patterns). Run: python3 tests/test_isotopes.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peaky import isotopes as ISO  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")


def peaks(rows):
    return pd.DataFrame(rows, columns=["mz", "height"])


# --- the prescan reads one thing: the carbon cap from a bright line's 13C satellite ---
br = peaks([(200.0, 1.0e5), (200.0 + ISO.D_81BR, 0.98e5),  # a Br pair (no longer read)
            (201.00336, 0.10e5)])                          # a 13C on the parent (~9 C)
r = ISO.prescan(br)
check("13C carbon estimate ~9", 7 <= r.estimated_max_C <= 11, r.estimated_max_C)
check("the record is the carbon estimate alone", r.as_dict() == {"estimated_max_C": r.estimated_max_C}, r.as_dict())

# --- the element flags, their evidence list, reagent_mzs and constrain_ranges are gone (read by nothing) ---
import dataclasses  # noqa: E402
import inspect  # noqa: E402
check("PrescanResult has no element flags",
      [f.name for f in dataclasses.fields(ISO.PrescanResult)] == ["estimated_max_C"],
      [f.name for f in dataclasses.fields(ISO.PrescanResult)])
check("prescan takes no reagent_mzs", "reagent_mzs" not in inspect.signature(ISO.prescan).parameters)
check("constrain_ranges is gone", not hasattr(ISO, "constrain_ranges"))

# --- the carbon estimate is unchanged by the lines the element scan read (a Br pair skipped the rest of its loop) ---
cho = peaks([(185.0, 1.0e5), (185.0 + ISO.D_13C, 0.10e5), (171.0, 5e3)])
mixed = peaks([(185.0, 1.0e5), (185.0 + ISO.D_13C, 0.10e5), (185.0 + ISO.D_81BR, 1.0e5), (150.0, 0.9e5),
               (150.0 + ISO.D_37CL, 0.32e5), (150.0 + ISO.D_13C, 0.12e5)])
check("clean CHO: carbon estimate ~9", 7 <= ISO.prescan(cho).estimated_max_C <= 11, ISO.prescan(cho))
check("Br / Cl lines beside: the carbon estimate is the brightest 13C one (~12)",
      ISO.prescan(mixed).estimated_max_C == round(0.12 / 0.9 / ISO.R_13C_PER_C), ISO.prescan(mixed))

# --- isotope_pattern: predict the envelope of an ion formula ---
def line(pat, dm, tol=0.01):
    for d, rel, lab in pat:
        if abs(d - dm) <= tol:
            return (rel, lab)
    return None

# 1 Br: M+2 ~0.97, plus 13C; no M+4
p = ISO.isotope_pattern("C15H23BrO3", min_rel=0.05)
check("1-Br has M+2 (81Br) ~0.97", line(p, 1.9978) and abs(line(p, 1.9978)[0] - 0.97) < 0.1,
      line(p, 1.9978))
check("1-Br M+2 labelled 81Br", line(p, 1.9978) and line(p, 1.9978)[1] == "81Br")
check("1-Br has 13C M+1", line(p, 1.0034) is not None)

# 2 Br: M+2 ~1.95, M+4 ~0.95
p2 = ISO.isotope_pattern("C15H23Br2O3", min_rel=0.05)
check("2-Br M+2 ~1.95", line(p2, 1.9978) and abs(line(p2, 1.9978)[0] - 1.95) < 0.2, line(p2, 1.9978))
check("2-Br has M+4 ~0.95", line(p2, 3.9956) and abs(line(p2, 3.9956)[0] - 0.95) < 0.2, line(p2, 3.9956))

# silanediol Si4+Br: merged M+2 ~1.1 (81Br + 30Si), and an M+4
ps = ISO.isotope_pattern("C8H26BrO5Si4", min_rel=0.05)
check("silanediol merged M+2 ~1.1 (Br+Si)", line(ps, 1.9978) and 0.95 <= line(ps, 1.9978)[0] <= 1.3,
      line(ps, 1.9978))
check("silanediol has an M+4 line", line(ps, 3.9946) is not None, ps)

# CHO-only ion: NO M+2 driver -> only 13C lines, so it can never claim a +2 neighbour
pc = ISO.isotope_pattern("C10H15O4", min_rel=0.03)
check("CHO-only has no M+2 (Br/Cl/Si) line",
      line(pc, 1.9978, tol=0.004) is None and line(pc, 1.997, tol=0.004) is None, pc)
check("CHO-only does have 13C", line(pc, 1.0034) is not None)

# --- 81Br mass constant is the true AME2020 value, consistent across modules ---
check("D_81BR is the true 81Br-79Br delta (1.99795, not 1.99780)",
      abs(ISO.D_81BR - 1.9979521) < 1e-6, ISO.D_81BR)
from peaky.assignment import passes as _P  # noqa: E402
check("isotopes D_81BR ~ passes._DBR (same physical line)",
      abs(ISO.D_81BR - _P._DBR) < 5e-4, (ISO.D_81BR, _P._DBR))
check("2x81Br label mass is 2*81Br (no rounding drift)",
      any(lab == "2x81Br" and abs(m - 2 * ISO.D_81BR) < 1e-4
          for m, lab, _ in ISO._LABEL_TABLE),
      [(m, lab) for m, lab, _ in ISO._LABEL_TABLE if "81Br" in lab])

# --- max_shift large enough that a 4-halogen M+8 is not truncated ---
p4 = ISO.isotope_pattern("CBr4", min_rel=0.05, max_shift=12.0)
check("CBr4 keeps its M+8 (~8 Da) line under max_shift=12",
      max(d for d, _, _ in p4) > 7.5, max(d for d, _, _ in p4))

# --- observability: could the diagnostic satellite have been SEEN? -----------
# One predicate behind every "the twin must appear if real" rule (the het-iso
# gate in passes.core, the Si demote in tiers, the reflist rescue's dim branch).
check("34S on one S is ~4.4% of the parent",
      abs(ISO.satellite_height("S", 1, 1.0e4) - 443.0) < 1.0,
      ISO.satellite_height("S", 1, 1.0e4))
check("the line scales with the atom count",
      ISO.satellite_height("S", 3, 1.0e4) == 3 * ISO.satellite_height("S", 1, 1.0e4))
check("a 1e4 cps S parent clears a 100 cps floor (443 >= 100)",
      ISO.satellite_observable("S", 1, 1.0e4, 100.0))
check("a 1e3 cps S parent does NOT (44 < 100) -- absence proves nothing there",
      not ISO.satellite_observable("S", 1, 1.0e3, 100.0))
check("81Br is nearly 1:1, so a Br twin is visible wherever the parent is",
      ISO.satellite_observable("Br", 1, 110.0, 100.0))
check("Si is judged on its BRIGHTER line (29Si 5.1%, not 30Si 3.1%)",
      ISO.DIAG_SATELLITE_RATIO["Si"] == max(ISO.R_29SI_PER_SI, ISO.R_30SI_PER_SI))
check("an element with no minor isotope has no diagnostic line at all",
      not any(e in ISO.DIAG_SATELLITE_RATIO for e in ("N", "P", "I", "F"))
      and ISO.satellite_height("P", 4, 1.0e9) == 0.0)
check("no resolved floor -> nothing can be ruled out",
      ISO.satellite_observable("S", 1, 1.0, None))
check("a NaN / zero / negative height is no line (NaN-safe, never a comparison)",
      ISO.satellite_height("C", 10, float("nan")) == 0.0
      and ISO.satellite_height("C", 10, 0.0) == 0.0
      and ISO.satellite_height("C", 0, 1.0e4) == 0.0)


def test_all():
    assert FAIL == 0, f"{FAIL} checks failed"


if __name__ == "__main__":
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
