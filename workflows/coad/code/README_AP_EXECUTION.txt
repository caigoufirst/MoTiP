COAD additive AP execution adapter, November 5, 2026

Scientific modules and ANALYSIS_LOCK.json remain unchanged. This additive layer
inherits the already validated digest, demand, CPU-affinity and I/O V1 layers.
It changes storage and repeated input verification only.

New full AP measurements store groups of 32 disjoint AP windows per compressed
NPZ and atomic completion receipt. keys, masks, parent IDs and relation matrices
are retained losslessly, in the original cell and instance order. The native
enumerator, physical windows, loci, counts, areas and model definitions remain
the original functions. AP_STORAGE_INDEX.json lists all groups. Existing full
measurements and already committed per-window legacy data are retained/reused.

Training-panel and full-summary consumers check every payload they actually
use (all features, assignments, parent patch mapping, windows and loci), the
dictionary/source identities and the complete measurement receipt. They defer
unused graph chunk and AP-instance payload revalidation to graph consumers.
Perturbation and independent acceptance retain full graph/measurement checks.

Shared source digests may be imported from the existing complete checksum
attestation after all source file identities still match device, inode, size,
mtime_ns, ctime_ns and resolved path. Small source receipts are verified before
import. Changed sources reject; unattested files still receive a first full hash.

No cohort, scope, split, target, algorithm, seed, threshold, area budget, model
parameter, statistical method or experiment is changed. No new image pilot or
GPU encoding is performed. Original GPU sessions remain untouched.

Required evidence:
 audit/AP_EXECUTION_VALIDATION.json (same 3 original pilots, every AP array,
 complete features, independent CT/T forwards, exact resume and source guards)
 audit/AP_BOOTSTRAP_VALIDATION.json (fresh interpreter and spawned worker)
 audit/AP_EXECUTION_CPU_HANDOFF.json (owned CPU checkpoint continuation only)
 locks/ENGINEERING_ERRATUM_AP_EXECUTION_V1.json (identities and launch environment)

For recovery, first verify there is no live existing controller. Use the exact
launch_environment from the AP policy and the existing continue-formal entry.
Do not launch a duplicate pipeline or encoder. Every committed unit is verified
by its consumer before reuse; failed/uncommitted units alone may be resumed.

Benchmark pilot AP timings reuse existing coarse geometry and are not a whole
workflow ETA. Record formal post-handoff timings separately. Completed final
delivery adds AP_EXECUTION_LOCKS_AND_VALIDATION.tar.gz and the latest environment
block to README_REPRODUCE.txt.
