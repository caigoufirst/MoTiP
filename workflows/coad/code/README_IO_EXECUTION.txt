COAD I/O execution optimization, 2026-11-04

The original ANALYSIS_LOCK and all its scientific implementation files remain
unchanged. This execution adapter follows the user's authorization to optimize
storage/CPU execution locally, preserve existing assets, and keep GPU sessions.

Changes:
1. Complete shared source checksums once per immutable patient/code identity.
   Every reuse checks device, inode, size, mtime_ns, ctime_ns and symlink target.
   A changed committed source is rejected, not silently regenerated.
2. Consume checksum-verified compact model inputs directly. For an existing
   full-graph representation, verify consumed features, assignment and chain of
   receipts without rereading unused graph chunks. This does NOT declare those
   graph chunks newly audited. Actual full graph/perturbation use retains the
   original exhaustive graph verification path.
3. For newly needed deep coarse inputs, keep the original parent components,
   window geometry, motif enumeration, loci and coarse-summary functions.
   Shared exact integer patch moments avoid rescanning support bitmaps per
   dictionary. Save features.pkl.gz, patch_states.npz, reconstruction hashes
   and completion receipt; do not write and delete temporary whole graphs.
   Existing unfinished graph directories continue the original resume path.
4. Existing scope dictionaries keep identical training members, dictionary IDs
   and arrays. Their reuse no longer loads the entire cohort K50 matrix in every
   measurement worker. New scopes still call the unchanged original fitter.

No patients, scopes, candidate/model choices, seeds, thresholds, masks, budgets,
endpoints or statistical tests are removed or changed. Existing receipts remain
unchanged. The preceding demand adapter still enforces exactly 108407 required
scope-patient jobs and 30 measurement workers on CPUs 0..29; helpers use 30..31.
GPU 0/1 worker sessions are not signalled by this adapter or its CPU handoff.

Validation records:
  audit/IO_EXECUTION_VALIDATION.json (3 original pilots, 6 prior representations)
  audit/DICTIONARY_IO_VALIDATION.json
  audit/IO_BOOTSTRAP_VALIDATION.json
  audit/IO_EXECUTION_CPU_HANDOFF.json
Execution lock:
  locks/ENGINEERING_ERRATUM_IO_EXECUTION_V1.json

Resume only after checking no existing formal controller/fold groups are running:
  cd /ics/yixuandai/dyx/cross_cancer_runs/COAD_v1
  export COAD_VERIFIED_DIGEST_CACHE_POLICY=$PWD/locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json
  export COAD_MEASUREMENT_DEMAND_POLICY=$PWD/locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json
  export COAD_IO_EXECUTION_POLICY=$PWD/locks/ENGINEERING_ERRATUM_IO_EXECUTION_V1.json
  export PYTHONPATH=$PWD/code/runtime_io:$PWD/code
  env/numeric/bin/python code/run_cross_cancer.py continue-formal

The policy checks all adapter/gate identities on startup and fails closed.
The original controller continues C3 training, C4 perturbations, patient-level
statistics and independent acceptance, then closes its own sessions only after
successful final delivery. Optimization validation is not experiment completion.
