# Paper experiments and code

The [experimental protocol](EXPERIMENTAL_PROTOCOL.md) describes the response-model
assignments, perturbation settings and evaluation rules used by these analyses.

Paths below are relative to the repository root. Figure numbers follow the
current manuscript: Figure 6 is the spatial atlas; Figure 7 is the four-patch
response-accounting example. Presentation-only manuscript/figure generators are
not invoked or distributed as reproduction entry points.

| Experiment / method component | Gastric original source | PAAD implementation | COAD implementation |
|---|---|---|---|
| Representation and model fitting | `reference/gastric/route_src/`, `training_core/`, `training_peak/`, `training_context/`, `ecology/` | `dictionary.py`, `modeling.py`, `training.py`, `scopes.py` | `dictionary.py`, `backbone_fit.py`, `model_procedure.py`, `complete_model.py`, `cohort_scopes.py` |
| Region graphs and C/P relations | `reference/gastric/graph_edits/measurement.py`, `exact_geometry.py` in the tissue/crossed directories | `graphs.py`, `algorithms/geometry_primitives.py`, `union_geometry.py` | `graph_build.py`, `full_measurement.py`, `geometry_exact.py`, `motif_core.py` |
| Motif-conditioned tissue relabeling | `reference/gastric/tissue_roles/`, `identification_efficiency/design.py` | `operators.py` | `query_design.py`, `perturbation_design.py` |
| Global-channel reference and crossed replacement rules | `reference/gastric/internal_crossed/`, `external_crossed/` | `operators.py`, `perturbations.py` | `query_design.py`, `structural_queries.py`, `patient_experiments.py` |
| Known-rule structural identification | `reference/gastric/identification_efficiency/`, `external_runtime/external_science.py` | `identification.py`, `algorithms/decoder_primitives.py` | `identification_analysis.py`, `recover_only.py`, `oracle_interface.py` |
| Random-edge / spatially matched controls | `reference/gastric/same_permission/` | `matching.py` | `same_permission.py`, `training_panel.py` |
| Noise / nonlinear known rules | `reference/gastric/query_noise/`, `nonlinear/` | `algorithms/noise_decoder.py`, `inference.py` | `noise_decoder.py`, `identification_analysis.py` |
| Conditional amount / allocation probes | `reference/gastric/conditional_probes/`, `triangle_probes/` | `probes.py` | `input_probes.py`, `closure_core.py` |
| Relation dose and same-instance context | `reference/gastric/graph_edits/`, `opt_reference/`, `mechanism/` | `operators.same_instance`, `perturbations.py` | `relation_measurement.py`, `patient_experiments.py` |
| Complete response accounting / four-patch case | `reference/gastric/tissue_roles/tissue_ledgers.py`, `mechanism/trace_local.py`, `mechanism/trace_members.py` | `ledger.py`, `independent.py` | `response_accounting.py`, `independent_inputs.py`, `independent_forward.py` |
| Area efficiency, attainment and paired uncertainty | `reference/gastric/internal_crossed/k4_statistics.py`, `external_crossed/statistics_e4.py`, `external_crossed/independent_stats.py` | `endpoints.py`, `inference.py` | `statistics.py`, `experiment_statistics.py` |

PAAD filenames in the table are under `workflows/paad/code/`; COAD filenames are
under `workflows/coad/code/local_method/`. Gastric directory references without a
full prefix in the same cell remain under `reference/gastric/`.

## Source versions

| Dataset / analysis | Source release | Role |
|---|---|---|
| TCGA-STAD | Gastric source snapshot dated 2026-10-30, plus the original nonlinear analysis | Method development and controlled experiments |
| IHGC | EXT3/EXT5 and ABL239 gastric source snapshots | Independent gastric evaluation with frozen STAD representation and predictors |
| TCGA-PAAD | `PAAD_v2_20261101` | Cancer-specific learning and held-out evaluation |
| TCGA-COAD | `COAD_v1`, final received handoff dated 2026-11-07 | Independent cancer-specific implementation and held-out evaluation |

`provenance/SOURCE_MANIFEST.json` records every copied file and its source hash.
The COAD runtime path adapter is the only change to copied implementation code;
the original and packaged hashes are both retained.

## Table responsibilities

- Table 1 describes datasets, rather than interchangeable analysis populations.
- Table 2 summarizes structural identification, complete-strategy area
  efficiency and same-operator edge-selection controls.
- Table 3 separates location/replacement effects and response-threshold
  sensitivity; Table 4 reports IHGC attainment and actual edited area.
- The configuration/context and complete-accounting analyses use the frozen
  graph states and transformed input ledgers listed above.
- The cross-cancer comparison must use each cancer's own frozen run and eligible
  denominator. Do not treat repeated queries or seeds as independent patients.

The historical scripts contain their original presentation labels and report
generators. The current manuscript's figure typography and pagination are not
recreated by running those old report generators.
