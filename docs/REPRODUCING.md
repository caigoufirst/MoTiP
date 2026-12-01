# Reproducing the method and paper experiments

See the [experimental protocol](EXPERIMENTAL_PROTOCOL.md) for the task-to-model
registry, representation settings, perturbation paths, matching rules, response
thresholds and cross-cancer tuning. The protocol links each component to the
implementation and recorded configuration.

## What can run from this package alone?

| Level | Included | Additional inputs | Release validation |
|---|---|---|---|
| Source inspection | Original experiment source, configurations and provenance | None | Source hashes and Python 3.11 syntax checked |
| Synthetic demonstration | Real graph rebuild/edit/restore engine with illustrative fixed coefficients | CPU dependencies and compiler | Executed |
| Numerical fixtures | Gastric decoder/noise primitives; PAAD graph/model/operator/selection tests; COAD numerical and selection tests | CPU dependencies and compiler | Executed |
| Replay saved patient responses and statistics | Original state readers, prediction, statistics and independent-check code | Matching frozen models, patient inputs, state assets, original identity receipts and cohort tables | Not rerun for this release |
| Reconstruct from raw WSIs | Original image acquisition, encoder, representation, fitting and perturbation code | Authorized slides/clinical data, UNI2-h weights, GPU environment, cohort-specific source metadata | Not rerun for this release |

Passing synthetic checks does not establish that the full paper has been
reproduced on a fresh machine. The archive preserves the distinction between
method source, saved research assets and validation evidence.

## Quick checks

From the repository root, using the environment described in `environments/`:

```bash
python scripts/validate_release.py
python scripts/demo.py --output /tmp/motip-demo
python scripts/run_checks.py --output /tmp/motip-checks
```

To inspect one implementation or rerun one failed suite:

```bash
python scripts/run_checks.py --workflow gastric --output /tmp/motip-gastric
python scripts/run_checks.py --workflow paad --suite target-selection-fixtures --output /tmp/motip-selection
python scripts/run_checks.py --workflow coad --output /tmp/motip-coad
```

Each output directory must be new. The runner copies the relevant source to an
isolated workspace, uses CPU numerical threads and writes its own libraries,
logs and audit JSON files there. It does not run acquisition, cohort fitting,
GPU reservation, process-monitoring or recovery launchers.

## Required research assets

For exact patient-level replay, recover the matching asset set rather than
training a replacement predictor:

1. Cohort membership, exclusions, endpoint definitions and the precise outer
   and inner training scopes.
2. Patch identities and coordinates, effective-support masks, geometry and
   MPP provenance. A PNG label map alone is insufficient for graph rebuilding.
3. Frozen local/global tissue dictionaries and fitted transformations. Tissue
   state IDs have meaning only within the corresponding dictionary.
4. Frozen CT/T models, coefficient/preprocessing identities and the required
   survival baseline for the risk endpoint.
5. Original labels, runner-up states, selected motifs and physical relation
   identities; the frozen edit plans and seeds.
6. Saved edited states or sufficient original inputs to reconstruct them,
   complete feature ledgers, and corresponding validation receipts.
7. The exact cohort-specific configuration and original environment.

TCGA data must be obtained through the applicable GDC project and access route
(TCGA-STAD, TCGA-PAAD and TCGA-COAD). IHGC access follows the authors' approved
data-sharing arrangements; its slides and clinical tables are not bundled.
UNI2-h weights require their own authorized acquisition. This package supplies
source code, not access rights to those resources.

## Preparing a new PAAD workspace

Copy `configs/paad.paths.example.json` to a local file outside the repository,
fill in the required inputs, and run:

```bash
python scripts/prepare_workspace.py --workflow paad --paths /path/to/paad.paths.json --destination /path/to/new-paad-run
```

This creates a new workspace and writes absolute local paths. It copies the
frozen implementation, `SHARED_PROTOCOL.json` and `SCIENCE_CONFIG.json`, but
does not automatically reuse old patient locks or run scientific jobs.

The original staged entry is `code/launch.py CONFIG --stage STAGE`. Read
`workflows/paad/code/run_cross_cancer.py` for its stage list. Data/environment
checks, cohort QC and encoding, geometry/local representations and a new
analysis lock precede dictionaries, measurements, training, perturbations,
statistics, acceptance and reporting. A different cohort or input revision is a
new analysis; it is not an exact replay of PAAD V2 merely because the settings
match. Do not use `--stage execute` as a substitute for checking required assets.

For exact PAAD V2 replay, use `protocols/paad/ANALYSIS_LOCK.json` to verify the
original cohort and scopes against recovered assets before starting a replay.
The historical protocol includes development/status notes from its freeze time;
those notes are not a current execution-status report.

## COAD source and path adapter

COAD is an independent implementation. Its top-level entry is
`workflows/coad/code/run_cross_cancer.py`; the final implementation includes the
validated compact-cache and I/O paths used in the run. The received final source
archive is preserved here, together with the design lock and engineering
amendments. The source-server bulk graph/support data are not in this package.

The only change to copied implementation code is the path bootstrap in
`local_method/runtime.py`. It accepts:

```bash
export MOTIP_COAD_WORK_ROOT=/path/to/new-coad-run
export MOTIP_COAD_CONFIG=/path/to/new-coad-run/config/COAD.json
```

`CONFIG['bundle_root']` replaces the old hardcoded bundle directory. The
functions and write-root restrictions in that module remain unchanged. The
exact diff is `provenance/COAD_RUNTIME_PATH_ADAPTER.patch`.

`prepare_workspace.py --workflow coad` can stage a code copy and bind input
paths, but complete replay also requires the acquisition/cohort preparation
files and receipts expected by the original pipeline. Some orchestration and
engineering scripts still refer to historical paths. They are preserved for
audit; they are not advertised as portable launch commands. In particular, do
not run historical GPU-session, process-control or resource-recovery scripts on
a new server. The unified numerical-check entry avoids these scripts entirely.

## Gastric source archive

`reference/gastric/` preserves the source snapshots actually used by the STAD
and IHGC experiments, including the added nonlinear and EXT3 runtime source.
The snapshots contain historical `common.py` modules with path bindings,
protocol dependencies and write guards. They are a traceable research source
archive rather than a single portable end-to-end launcher.

Use `docs/PAPER_TO_CODE.md` to select the experiment first. Restore its matching
frozen inputs, model identity and configuration in a new run, and review path
bindings before execution. Do not point a legacy launcher at the production
experiment directory. The packaged gastric numerical check imports only the
standalone decoder/noise modules and does not initialize historical runtime
modules or load patient data.

## Analysis invariants

- Use the original state as the baseline for independent edits. Keep relation
  overrides when remeasuring affected downstream features.
- MF/MR share a motif mask; GF/GR share a global mask. The location contrast
  holds the replacement rule fixed. Matching budget ceilings does not imply
  exactly equal realized areas across location strategies.
- Choose masks and candidates without inspecting held-out responses. Average
  registered seeds within patients rather than selecting the best seed.
- Preserve valid no-action/nonattainment, ineligibility and technical failure
  as distinct states. A failed computation is not zero efficiency.
- Compute the minimum **observed** attaining area; do not interpolate an
  unmeasured successful edit. Preserve all tested replacement rules and CIs.
- Account for all affected model inputs on the fitted additive score scale.
  Recompute probability risk nonlinearly from the edited score.
- Preserve patient-level paired inference and the original confidence levels,
  including the two co-primary location contrasts. Patient count is not query
  count, graph-state count or number of random seeds.
