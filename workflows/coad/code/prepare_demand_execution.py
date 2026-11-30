#!/usr/bin/env python3
"""Freeze the reviewed execution manifest without editing the analysis lock."""
from local_method.runtime import *
single_threads()
from measurement_demand import from_blueprint


def checkpoint_parent_scopes(lock):
    ids = lock['cohort']['included_patient_ids']
    found = {}
    for p in (WORK/'models/backbones').glob('*/tuning/*/*.json'):
        r = read(p)
        rows = sorted(set(r['input']['training_rows']) | set(r['input']['validation_rows']))
        key = object_sha(sorted(ids[i] for i in rows))
        found.setdefault(key, []).append(artifact(p))
    for p in (WORK/'models/backbones').glob('*/selection.json'):
        r = read(p)
        key = object_sha(sorted(r['input']['training_patient_ids']))
        found.setdefault(key, []).append(artifact(p))
    return found


def main():
    lock_path = WORK/'locks/ANALYSIS_LOCK.json'
    lock = read(lock_path)
    manifest = from_blueprint(lock['scope_blueprint'])
    parents = checkpoint_parent_scopes(lock)
    all_rows = list(range(len(manifest['patient_ids'])))
    exceptions = []
    for row in manifest['scopes']:
        if row['scope_id'] in parents and row['measurement_rows'] != all_rows:
            # These measured inputs already exist because the old provider only
            # began tuning after loading all 403. Keep their exact model keys.
            row['measurement_rows'] = all_rows
            row['measurement_patient_ids'] = manifest['patient_ids']
            row['reasons'].append('preserve_existing_all_patient_model_input_identity')
            exceptions.append(row['scope_id'])
    manifest['required_scope_patient_tasks_before_checkpoint_exceptions'] = manifest['required_scope_patient_tasks']
    manifest['required_scope_patient_tasks'] = sum(len(s['measurement_rows']) for s in manifest['scopes'])
    manifest['preserve_existing_checkpoint_parent_scopes'] = sorted(parents)
    manifest['full_cohort_checkpoint_exceptions'] = exceptions
    manifest['analysis_lock'] = artifact(lock_path)
    manifest_path = WORK/'locks/MEASUREMENT_DEMAND_V1.json'
    policy_path = WORK/'locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json'
    if manifest_path.exists() or policy_path.exists():
        raise ValueError('Execution policy is immutable; inspect existing record before continuing')
    validations = []
    for name in ('DEMAND_EXECUTION_VALIDATION.json', 'DEMAND_PROVIDER_VALIDATION.json'):
        a = read(WORK/'audit'/name)
        if not a.get('passed'):
            raise ValueError('Required validation not passed: '+name)
        if a['adapter'] != artifact(WORK/'code/demand_execution.py'):
            raise ValueError('Numerical adapter changed since validation')
        validations.append(a['immutable_receipt'])
    atomic_json(manifest_path, manifest)
    code = WORK/'code'
    files = ['measurement_demand.py', 'demand_execution.py', 'runtime_demand/sitecustomize.py',
             'prepare_demand_execution.py', 'handoff_demand_execution.py', 'validate_demand_execution.py',
             'validate_demand_provider.py', 'validate_demand_bootstrap.py', 'digest_cache_capacity.py', 'execution_affinity.py', 'README_MEASUREMENT_EXECUTION.txt']
    options = dict(workers_per_fold=6, scope_cache_max_scopes=32, scope_cache_bytes_per_fold=2*1024**3,
                   fold_cpu_affinity={str(f): list(range(f*6, (f+1)*6)) for f in range(5)},
                   monitor_cpu_affinity=[30, 31], CPU_affinity_union_limit=32, BLAS_threads=1,
                   RAM_reserve_bytes=32*1024**3, disk_reserve_bytes=50*1024**3,
                   digest_cache_max_entries_per_process=400000)
    env = dict(COAD_VERIFIED_DIGEST_CACHE_POLICY=str(WORK/'locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json'),
               COAD_MEASUREMENT_DEMAND_POLICY=str(policy_path),
               PYTHONPATH=str(code/'runtime_demand')+':'+str(code))
    result = dict(version='COAD_MEASUREMENT_DEMAND_EXECUTION_V1', at=now(), frozen=True, scientific_changes=False,
                  analysis_lock=artifact(lock_path), adapter_files=[artifact(code/f) for f in files],
                  validations=validations, manifest=artifact(manifest_path), options=options, launch_environment=env,
                  user_authorization='2026-11-04: audit amplified scope-patient tasks, use only required patients, retain splits and numerical algorithms; allow 16-32 CPUs',
                  numerical_algorithms_byte_identical=True, no_new_test_results_used=True,
                  original_800_training_sets_and_all_registered_experiments_retained=True,
                  no_existing_physical_asset_deleted_or_overwritten=True,
                  digest_capacity_change='Execution-only upper bound rises from 50000 to 400000 metadata entries. The V1 hasher, modification checks and bounded-LRU algorithm are unchanged. No source image/feature arrays are cached by this change.',
                  unneeded_rows='Explicit UNMEASURED index padding only; never a physical-state file, baseline, clinical response, or completed patient. Predictions and fits reject such rows. Unconsumed eta is NaN.',
                  original_measurement_keys='unchanged for all physical scope-patient states; completed model/tuning parent keys kept dense if needed',
                  checkpoint_parent_inventory={k: len(v) for k, v in parents.items()})
    atomic_json(policy_path, result)
    print(json.dumps(dict(passed=True, policy=artifact(policy_path), tasks=manifest['required_scope_patient_tasks'], exceptions=exceptions)))


if __name__ == '__main__':
    main()
