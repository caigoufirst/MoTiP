COAD measurement-demand execution adapter (2026-11-04)

The original scientific analysis lock and numerical module files are retained.
The execution-only policy is locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json.
It is valid only after both full nested synthetic equivalence and existing pilot
input validation pass. This document does not itself assert that they passed.

Task plan:
  800 different fitting patient sets remain independently fitted.
  200 fixed-fit populations plus 600 distinct CT-generator populations.
  CT-generator crossfits use the already-locked independent seed + 7001.
  108407 required scope/patient inputs instead of 800 * 403 = 322400.
  If a previously-saved model input needs a dense identity, that scope remains
  dense and the exception is explicitly included in MEASUREMENT_DEMAND_V1.json.
  No completed physical input, model, or tuning score is removed or overwritten.

Scheduling:
  Five outer folds; six isolated patient measurement processes per fold.
  Parent and children share six CPU affinity slots, 30 slots across five folds.
  BLAS is one thread; monitor work fits within the overall 32-CPU ceiling.
  Bounded bound-input LRU: at most 32 scopes and 2 GiB per fold.
  Digest-only metadata LRU: 400000 entries per process, replacing the V1
  capacity of 50000. The validated digest algorithm is unchanged. This cache
  holds no image/feature arrays, and still checks file identity on every use.
  Existing shared features, support and geometry stay in their original paths.
  Dictionaries and label-dependent inputs are not shared across training sets.

Unneeded rows are not measured. Global array positions are retained solely for
the frozen nested fitting interfaces. They have UNMEASURED identities and an
explicit mask. They are never physical states, zero responses, or counted
patients. Required missing inputs fail. Fitting and explicit prediction of an
unmeasured row fail. Non-consumed returned eta values are NaN. Panel checkpoint
metadata identifies all measured rows. Outer-scope inputs cover all 403 patients.

Optimized continuation (from the run root, after checking the frozen policy):
  export COAD_VERIFIED_DIGEST_CACHE_POLICY="$PWD/locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json"
  export COAD_MEASUREMENT_DEMAND_POLICY="$PWD/locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json"
  export PYTHONPATH="$PWD/code/runtime_demand:$PWD/code"
  env/numeric/bin/python code/run_cross_cancer.py continue-formal

Do not launch another controller when the recorded controller is alive.
handoff_demand_execution.py performs a validated initial-C3 CPU checkpoint
handoff only. It never signals GPU workers. The archived CHECKPOINTS_BEFORE.json
and COMPLETE.json retain identities before and after handoff. Completed patient
and model receipts are validated and reused by the ordinary pipeline.

Auditing:
  audit/MEASUREMENT_TASK_AUDIT_V1.json and REQUIRED_SCOPE_PATIENT_TASKS_V1.tsv
  audit/DEMAND_EXECUTION_VALIDATION.json (full synthetic nested comparison)
  audit/DEMAND_PROVIDER_VALIDATION.json (existing real pilot inputs)
  audit/DEMAND_BOOTSTRAP_VALIDATION.json
  audit/DEMAND_EXECUTION_CPU_HANDOFF.json
  audit/measurement_execution/*.jsonl (per task and phase time)
  audit/MEASUREMENT_EXECUTION_PROGRESS.json (latest resource/time sample)

Timing reports distinguish verified cache reads from genuinely new measurements.
The earlier 14-21 day estimate based on dense scheduling is withdrawn. A complete
run estimate requires new-task and downstream perturbation throughput; neither
more worker processes nor fewer scheduled tasks alone proves a finish date.
