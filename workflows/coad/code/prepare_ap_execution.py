#!/usr/bin/env python3
from local_method.runtime import *


def main():
    gate=WORK/'audit/AP_EXECUTION_VALIDATION.json';g=read(gate)
    if not g.get('passed'):raise ValueError('Unpassed AP numerical gate')
    for a in g['adapter_files']:
        if artifact(a['path'])!=a:raise ValueError('AP adapter changed after validation')
    pp=WORK/'locks/ENGINEERING_ERRATUM_AP_EXECUTION_V1.json'
    previous=WORK/'locks/ENGINEERING_ERRATUM_IO_EXECUTION_V1.json';old=read(previous)
    files=[WORK/'code'/n for n in ('packed_ap_measurement.py','source_digest_seed.py','ap_execution.py',
                                  'ap_delivery_records.py','runtime_ap/sitecustomize.py')]
    environment=dict(old['launch_environment'],COAD_AP_EXECUTION_POLICY=str(pp),
                     PYTHONPATH=str(WORK/'code/runtime_ap')+':'+str(WORK/'code'))
    policy=dict(frozen=True,at=now(),scientific_changes=False,analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),
                previous_policies=[artifact(previous)],adapter_files=[artifact(p) for p in files],validations=[artifact(gate)],
                launch_environment=environment,total_measurement_workers=30,workers_per_fold=6,BLAS_threads=1,
                AP_storage='New AP cells grouped in 32-window atomic lossless bundles. Every key/mask/parent/matrix retained.',
                original_receipts='Existing complete measurements reused unchanged; unfinished legacy windows retained and reused.',
                training_reuse='Verify all consumed full features, assignments, parent mapping, windows and loci; defer unused graph/AP payload reads until actual graph consumers.',
                graph_consumers='Original complete graph/chunk and all measurement payload verification retained in physical graph, perturbation and acceptance consumers.',
                shared_source_hashes='Import only previously fully verified payload hashes bound by shared-source proof; verify device/inode/size/mtime/ctime/resolved path for every source before and after import. Modified sources rejected.',
                cache_sizes_unchanged=True,original_scientific_files_unchanged=True,
                scopes_splits_algorithms_targets_seeds_budgets_statistics_unchanged=True,
                formal_test_results_used_for_optimization=False,GPU_sessions_touched=False)
    if pp.exists():
        existing=read(pp)
        if any(existing[k]!=clean(policy[k]) for k in policy if k!='at'):
            raise ValueError('Frozen AP execution policy differs')
    else:atomic_json(pp,policy)
    log('AP_execution_policy_frozen',policy=artifact(pp))

if __name__=='__main__':main()
