#!/usr/bin/env python3
"""Exact numerical and integrity checks on the same three original pilots."""
from local_method.runtime import *
single_threads()
import time
import pickle
import numpy as np
import pandas as pd


def main():
    os.sched_setaffinity(0, {31}); os.nice(5)
    from verified_digest_cache import activate
    activate(WORK/'locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json')
    from local_method.support_guard import install
    install()
    from shared_source_attestation import stamp, unchanged, attested, verify_artifact
    from inmemory_coarse import label_free_basis, measure_in_memory
    from io_execution import dense_cached, compact_cached, required_payload
    from local_method.compact_cache import write as compact_write
    from local_method.feature_provider import FeatureProvider
    from local_method.dictionary import patch_assignment
    files = [artifact(WORK/'code'/f) for f in ('shared_source_attestation.py','inmemory_coarse.py','io_execution.py')]
    version = object_sha(dict(files=files, validator=artifact(__file__)))
    out = WORK/'audit/io_execution_validation'/version
    out.mkdir(parents=True, exist_ok=True)
    checks, timings = [], []
    def check(name, value, **kw):
        if not value: raise AssertionError(name)
        checks.append(dict(name=name, passed=True, **kw))
    p = out/'mutable_fixture.bin'; p.write_bytes(b'original')
    s = stamp(p); check('unchanged_source_identity_accepted', unchanged([s]))
    old = p.stat(); p.write_bytes(b'modified'); os.utime(p,ns=(old.st_atime_ns,old.st_mtime_ns))
    check('same_size_restored_mtime_change_rejected', not unchanged([s]))
    s=stamp(p); q=out/'replace.bin';q.write_bytes(b'modified');os.replace(q,p)
    check('atomic_replacement_rejected', not unchanged([s]))
    s=stamp(p);p.unlink();check('deleted_source_rejected', not unchanged([s]))
    p.write_bytes(b'original');q.write_bytes(b'modified');link=out/'symlink'
    if link.is_symlink(): link.unlink()
    link.symlink_to(p);s=stamp(link);link.unlink();link.symlink_to(q)
    check('changed_symlink_target_rejected', not unchanged([s]))
    frozen=artifact(p);p.write_bytes(b'corrupt!')
    try:verify_artifact(frozen)
    except ValueError:check('corrupt_consumed_payload_rejected',True)
    else:raise AssertionError('Corrupt payload accepted')
    try:required_payload(dict(artifacts=[]),p)
    except ValueError:check('absent_consumed_payload_rejected',True)
    else:raise AssertionError('Absent payload accepted')
    lock=read(WORK/'locks/ANALYSIS_LOCK.json')
    check('all_original_scientific_files_unchanged',all(sha(a['path'])==a['sha256'] for a in lock['implementation_files']))
    provider=FeatureProvider(workers=0);tr=lock['scope_blueprint']['outer'][0]['train']
    d=provider.dictionary(tr)
    checks_before=[]
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        pid,fid=row['patient_id'],row['file_id'];tick=time.monotonic()
        proof=attested(row);attest_secs=time.monotonic()-tick
        tick=time.monotonic();basis,br=label_free_basis(row,proof);basis_secs=time.monotonic()-tick
        tick=time.monotonic();again=attested(row);warm_attest=time.monotonic()-tick
        check('reused_shared_source_proof_identical',proof==again,patient_id=pid)
        engineering=WORK/'datasets/engineering_complete_inputs'/fid
        formal=WORK/'datasets/representations'/d['id']/fid
        for kind,root in [('original_engineering',engineering),('existing_outer0',formal)]:
            frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet')
            source=read(root/'measurement'/('measurements.json' if kind=='original_engineering' else 'coarse_measurements.json'))
            tick=time.monotonic();cpu=time.process_time()
            result=measure_in_memory(row,frame.final_global_state.to_numpy(),basis,retain_validation_arrays=True)
            elapsed=time.monotonic()-tick;cpu_elapsed=time.process_time()-cpu
            check('parent_components_bitwise_equal',np.array_equal(result['region'],frame.region_id.to_numpy()),patient_id=pid,representation=kind)
            check('windows_identical',object_sha(result['windows'])==object_sha(pd.read_parquet(root/'parents/windows.parquet').to_dict('records')),patient_id=pid,representation=kind)
            check('integer_atoms_identical',object_sha(result['atoms'].to_dict('records'))==object_sha(pd.read_parquet(root/'measurement/atoms.parquet').to_dict('records')),patient_id=pid,representation=kind)
            for name,key in [('observations','ordered'),('locus_labels','locus_labels'),('locus_first_observation','locus_first'),('locus_observation_counts','locus_counts')]:
                expected=np.load(root/'windows'/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                check(name+'_array_bitwise_equal',np.array_equal(result[key],expected) and result[key].dtype==expected.dtype,patient_id=pid,representation=kind)
            check('locus_footprints_identical',object_sha(result['loci'])==object_sha(pd.read_parquet(root/'measurement/loci.parquet').to_dict('records')),patient_id=pid,representation=kind)
            check('all_coarse_fields_bitwise_equal',object_sha(result['summary'])==object_sha({k:source[k] for k in result['summary']}),patient_id=pid,representation=kind)
            rec=dict(patient_id=pid,representation=kind,patches=len(frame),wall_seconds=elapsed,cpu_seconds=cpu_elapsed,
                     phase_seconds=result['phase_seconds'],fingerprints=result['fingerprints'],
                     first_source_attestation_seconds=attest_secs,shared_basis_seconds=basis_secs,warm_source_attestation_seconds=warm_attest)
            timings.append(rec);log('io_numerical_pilot',**rec)
            # Lossless compact roundtrip against the same original state.
            if kind=='existing_outer0':
                with np.load(root/'assignment.npz',allow_pickle=False) as z:assignment={k:z[k] for k in z.files}
                dest=out/'compact_roundtrip'/fid
                arts=compact_write(result['summary'],assignment,dest)
                ip=dict(validation_only=True,patient_id=pid,dictionary_receipt=artifact(d['directory']/'COMPLETE.json'))
                atomic_json(dest/'COMPLETE.json',dict(passed=True,input=ip,artifacts=arts))
                cached=compact_cached(dest,ip)
                check('compact_input_and_states_unchanged',object_sha(cached['summary'])==object_sha(source) and all(np.array_equal(cached['assignment'][k],assignment[k]) for k in ['labels','runner_up','gap']),patient_id=pid)
        original_receipt=artifact(formal/'measurement/COARSE_COMPLETE.json')
        tick=time.monotonic();cached=dense_cached(d,row,proof);read_secs=time.monotonic()-tick
        check('fast_reader_keeps_original_receipt_identity',cached['receipt']==original_receipt,patient_id=pid)
        check('fast_reader_keeps_complete_features',object_sha(cached['summary'])==object_sha(read(formal/'measurement/coarse_measurements.json')),patient_id=pid)
        tick=time.monotonic();assigned=patch_assignment(np.load(WORK/'datasets/features'/fid/'x112_l2.float64.npy',mmap_mode='r'),d['values'],verify_distances=True)
        assign_secs=time.monotonic()-tick
        check('unchanged_full20_assignment',all(np.array_equal(assigned[k],cached['assignment'][k]) for k in cached['assignment']),patient_id=pid)
        timings[-1].update(fast_committed_read_seconds=read_secs,patch_assignment_seconds=assign_secs)
        check('source_identities_unchanged_after_reconstruction',unchanged(proof['source_stamps']),patient_id=pid)
        checks_before.append(original_receipt)
        atomic_json(out/(fid+'.json'),dict(passed=True,checks=checks,timings=timings))
    check('all_reference_receipts_preserved',all(artifact(a['path'])==a for a in checks_before))
    record=dict(passed=True,at=now(),checks=checks,timings=timings,adapter_files=files,
                validator=artifact(__file__),analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),
                real_patients=3,existing_representations=6,new_encoded_patients=0,formal_fits_or_test_responses=0,
                unchanged_numeric_functions=True,full_graph_and_AP_path_unchanged=True,
                timing_caveat='three preselected pilots; current shared-disk contention; formal steady throughput not yet measured')
    atomic_json(out/'COMPLETE.json',record)
    atomic_json(WORK/'audit/IO_EXECUTION_VALIDATION.json',dict(record,immutable_receipt=artifact(out/'COMPLETE.json')))
    log('io_execution_validation_passed',checks=len(checks))

if __name__=='__main__':
    try: main()
    except BaseException as exc:
        import traceback
        failure=WORK/'audit/io_execution_validation_failures'/(now().replace(':','-')+'.json')
        atomic_json(failure,dict(passed=False,at=now(),error=repr(exc),traceback=traceback.format_exc(),validator=artifact(__file__)))
        raise
