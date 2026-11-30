#!/usr/bin/env python3
"""Publish factual execution changes only after all handoff checks succeed."""
from local_method.runtime import *
from zoneinfo import ZoneInfo


def main():
    handoff = read(WORK/'audit/DEMAND_EXECUTION_CPU_HANDOFF.json')
    if handoff.get('passed') is not True:
        raise ValueError('CPU handoff has not passed')
    policy_path = WORK/'locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json'
    policy = read(policy_path)
    task = read(WORK/'audit/MEASUREMENT_TASK_AUDIT_V1.json')
    numerical = read(WORK/'audit/DEMAND_EXECUTION_VALIDATION.json')
    provider = read(WORK/'audit/DEMAND_PROVIDER_VALIDATION.json')
    bootstrap = read(WORK/'audit/DEMAND_BOOTSTRAP_VALIDATION.json')
    assert numerical['passed'] and provider['passed'] and bootstrap['passed']
    progress = read(WORK/'audit/MEASUREMENT_EXECUTION_PROGRESS.json')
    pipeline = read(WORK/'audit/FORMAL_PIPELINE.json')
    folds = [read(WORK/'audit'/f'FORMAL_FOLD_{i}.json') for i in range(5)]
    assert all(f['measurement_workers'] == 6 for f in folds)
    spawn_workers = [p for p in progress['processes'] if any('multiprocessing.spawn' in a for a in p['command'])]
    target = WORK/'audit/CPU_OPTIMIZATION_SUMMARY_20261104.json'
    if target.exists():
        raise ValueError('Preserve original execution summary')
    record = dict(at=now(), at_Hong_Kong=datetime.datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
                  execution_optimization_deployed=True, full_experiment_complete=False, original_analysis_lock_unchanged=True,
                  task_scope=dict(patients=403, outer_folds=5, distinct_training_sets=800, selected_procedures=65,
                                  fixed_fit_populations=200, CT_generator_only_populations=600,
                                  depth_counts=task['depth_counts'], prior_dense_tasks=322400, demanded_tasks=108407,
                                  avoidable_scope_patient_tasks=213993, reduction_fraction=.66375,
                                  full_AP_scope_patient_tasks=6851, dictionary_fit_populations_unchanged=True),
                  execution=dict(previous_measurement_workers=20, current_measurement_workers=30,
                                 observed_measurement_worker_processes=len(spawn_workers), outer_training_parents=5,
                                 training_CPU_affinity=list(range(30)), reserved_CPU_affinity=[30,31],
                                 scope_cache_max_entries=32, scope_cache_bytes_per_fold=2*1024**3,
                                 digest_metadata_capacity=400000, previous_digest_capacity=50000),
                  validation=dict(numeric_fields_compared=numerical['numeric_fields_compared'],
                                  full_nested_synthetic_scopes=160, selected_CT_T_fits_compared=26,
                                  candidate_scores_compared=702, original_real_pilots_checked=3,
                                  saved_receipts_preserved=handoff['verified_checkpoint_receipts_preserved'],
                                  GPU_processes_signalled=False),
                  current_stage=pipeline['stage'], fold_stages={f['fold']:f['stage'] for f in folds},
                  formal_models_completed=len(read(WORK/'models/MODEL_REGISTRY.json')['folds']) if (WORK/'models/MODEL_REGISTRY.json').exists() else 0,
                  saved_candidate_scores=progress['saved_tuning_scores'], latest_task_timing=progress['task_timings'],
                  latest_phase_timing=progress['phase_timings'], timing_source=progress['archived_snapshot'],
                  previous_14_to_21_day_ETA_withdrawn=True,
                  new_whole_experiment_ETA=None,
                  ETA_limit='Initial restarted-process cache reads are not new graph computation. Need newly completed demanded measurements and downstream C4 throughput before a whole-run estimate.',
                  sources={name:artifact(WORK/path) for name,path in dict(
                      task_audit='audit/MEASUREMENT_TASK_AUDIT_V1.json',
                      explicit_task_list='audit/REQUIRED_SCOPE_PATIENT_TASKS_V1.tsv',
                      manifest='locks/MEASUREMENT_DEMAND_V1.json',
                      execution_policy='locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json',
                      numerical_validation='audit/DEMAND_EXECUTION_VALIDATION.json',
                      provider_validation='audit/DEMAND_PROVIDER_VALIDATION.json',
                      bootstrap_validation='audit/DEMAND_BOOTSTRAP_VALIDATION.json',
                      handoff='audit/DEMAND_EXECUTION_CPU_HANDOFF.json',
                      monitor_affinity='audit/MONITOR_CPU_AFFINITY_20261104.json',
                      reproduce='code/README_MEASUREMENT_EXECUTION.txt').items()}, source=artifact(__file__))
    atomic_json(target, record)
    print(json.dumps(dict(path=str(target), workers=30, observed_workers=len(spawn_workers), preserved=record['validation']['saved_receipts_preserved'],
                         stage=record['current_stage'], full_experiment_complete=False)), flush=True)


if __name__ == '__main__':
    main()
