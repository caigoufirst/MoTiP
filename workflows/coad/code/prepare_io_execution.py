#!/usr/bin/env python3
from local_method.runtime import *
single_threads()


def main():
    gate=WORK/'audit/IO_EXECUTION_VALIDATION.json';r=read(gate)
    if not r.get('passed'):raise ValueError('Numerical validation must pass first')
    for a in r['adapter_files']:
        if artifact(a['path'])!=a:raise ValueError('Code changed after numerical validation')
    dg=WORK/'audit/DICTIONARY_IO_VALIDATION.json';dr=read(dg)
    if not dr.get('passed') or artifact(dr['adapter']['path'])!=dr['adapter']:raise ValueError('Dictionary I/O validation must pass')
    cg=WORK/'audit/IO_COMPACT_COMMIT_VALIDATION.json';cr=read(cg)
    if not cr.get('passed') or artifact(cr['producer']['path'])!=cr['producer']:raise ValueError('Atomic compact commit validation must pass')
    path=WORK/'locks/ENGINEERING_ERRATUM_IO_EXECUTION_V1.json'
    if path.exists():raise ValueError('Preserve existing frozen execution policy')
    prior=[WORK/'locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json',WORK/'locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json']
    policy=dict(frozen=True,at=now(),scientific_changes=False,analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),
        adapter_files=r['adapter_files']+[dr['adapter'],artifact(WORK/'code/runtime_io/sitecustomize.py'),artifact(WORK/'code/delivery_execution_records.py')],
        validations=[artifact(gate),artifact(dg),artifact(cg)],numerical_gate=str(gate),previous_policies=[artifact(p) for p in prior],
        workers_per_fold=6,total_measurement_workers=30,BLAS_threads=1,
        source_reuse='Full checksum once per patient/code version; every source receipt/payload identity checked on reuse, including ctime and symlink target; any change rejects',
        model_input_reuse='Consumed compact vectors and assignments checksum verified; original provenance linked; graph payload revalidation deferred until actual graph use',
        new_deep_measurements='Identical original numerical functions in memory; save compact features/patch states/reconstruction fingerprints; no temporary graphs written',
        dictionary_reuse='Full K50 source attestation shared; committed scope dictionaries reused without cohort matrices; new scopes use the unchanged original fitter',
        full_AP_and_perturbations='Original computation and full graph verification retained',
        incomplete_old_states='Continue original per-chunk checkpoint path; never discard existing progress',
        launch_environment=dict(COAD_VERIFIED_DIGEST_CACHE_POLICY=str(prior[0]),COAD_MEASUREMENT_DEMAND_POLICY=str(prior[1]),
            COAD_IO_EXECUTION_POLICY=str(path),PYTHONPATH=str(WORK/'code/runtime_io')+':'+str(WORK/'code')))
    atomic_json(path,policy);log('io_execution_policy_frozen',policy=artifact(path))

if __name__=='__main__':main()
