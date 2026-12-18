"""The assignment-pass director, split into cohesive submodules.

Public surface is unchanged: every name the pipeline used as `passes.X`
is re-exported here (config -> core -> postprocess -> directors)."""

from .config import *  # noqa: F401,F403
from .core import *  # noqa: F401,F403
from .postprocess import *  # noqa: F401,F403
from .directors import *  # noqa: F401,F403

__version__ = "0.14.8"  # 0.14.8 minor_channels_of: [M]-. is no minor channel on a run whose profile lists it (the eff-score penalty, the minor-channel commit gate); pass 0 names SO2 / SO3 for the lumo-neg context ([M]-.); 0.14.7 pass 3 runs a gated family that names run channels (contexts.family_run_channels: the nitrate source's 34S-gated organosulfur_34s_anion) only on a run whose own channels hold one, on an Orbitrap-class axis (directors._gated_family_runs); 0.14.6 PassConfig.require_iso_for_high removed (read by nothing; High needs n_iso >= 1 in confidence_label); 0.14.5 a pass-3 family lets a transient network error through inside a batch's per-file retry (io.netwait.propagates); 0.14.4 the Orbitrap 13C carbon clamp judges a line only at a predicted S/N >= audit_min_snr13 (else not testable, noted on the row); 0.14.3 a targeted run (targeted.py) -- pass 1 searches the whole file, later admission-gated proposers the search windows, pass 7 scores only certificates with a member in one; 0.14.2 and 0.14.1 below; the 13C-line guard reads a TOF M+1 on the M+1 model (iso_line_of_committed); + the TOF error model (assignment.tof_error): every gate band at the reading's S/N (cal_sigma_at / peak_snr / reading_sigma), the arbitration's penalty with the ledger's S/N, a chain proposal's pattern band on a TOF model only where the audit keeps it (chain_buys_band); + the TOF nitrate rules share one channel guard and an anion-plausible X (no hydrocarbon / N-only cluster neutral); 0.14.1 + the TOF same-ion nitrate labelling (the cluster reading first, the reflist prior keyed on the ion); 0.14.0 + the commit contract (satellites.own_line_verdict: pass 0, commit_winners, pass 7, the off-cal re-arbitration), the pass-3 families at tau_low, the envelope sweep's own-line test (also on the scored lines a calibrated commit attaches); + the isotope-gated pass-3 families (iso_gate: commit on the ion's own line; claimed in the late phase); 0.13.2 the commit gates, the pass-0 ppm gate, the context filter and the grid box note what they stop (blocked.py); 0.13.1 a GKA-opened pass-3 family commits as contaminant:<family>:gka; 0.13.0 pass 7's element gate (the element-evidence predicate), the twin
                        # tie-break on a skeleton-only reading, the siloxane channel restriction,
                        # the exact-offset twin window once the file is calibrated, a cleared
                        # peak only an envelope line; curated_formulas
                        # (0.12.0: fail-closed edge-relative height gate; RUNTIME_FIELDS on PassConfig;
                        # pass-1 candidates drawn from the admission gate (persistence OR brightness)
