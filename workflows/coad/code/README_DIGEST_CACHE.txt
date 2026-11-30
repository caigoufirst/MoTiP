COAD CPU digest-cache continuation

The original ANALYSIS_LOCK.json, numerical source files, model keys, saved
tuning results, and existing feature/measurement receipts remain unchanged.
The execution-only policy is locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json.
The adapter checks each file's resolved path, device, inode, byte count,
nanosecond modification time and nanosecond change time on every hash request.
Each new identity receives the original full-file SHA256 calculation. Changed
identities are fully rehashed; missing or unstable files cannot reuse a hash.
The bounded cache exists in RAM only and is rebuilt in every new process.

The 64 integrity/three-existing-pilot numerical checks are recorded in
audit/DIGEST_CACHE_VALIDATION.json. The CPU checkpoint handoff, preserved
receipt identities and unchanged GPU sessions are recorded in
audit/DIGEST_CACHE_CPU_HANDOFF.json. Per-process cache counters are written to
audit/digest_cache/. No GPU encoder needs to be restarted for this adapter.

From /ics/yixuandai/dyx/cross_cancer_runs/COAD_v1, the optimized continuation is:

env COAD_VERIFIED_DIGEST_CACHE_POLICY=/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1/locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json PYTHONPATH=/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1/code/runtime_digest_cache:/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1/code env/numeric/bin/python code/run_cross_cancer.py continue-formal

The same environment propagates to the five CPU folds and their measurement
workers. The original command without these environment variables remains a
numerically equivalent, slower continuation. The original controller lock
prevents two controllers from running simultaneously. Completed artifacts
remain subject to their original receipt checks in either mode.
