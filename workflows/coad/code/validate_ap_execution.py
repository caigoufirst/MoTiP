#!/usr/bin/env python3
"""Exact storage, full-input and hash-import checks on the original 3 pilots."""
from local_method.runtime import *
single_threads()
import time
import pickle
import numpy as np
from shared_source_attestation import attested, stamp, unchanged
from source_digest_seed import prime
from packed_ap_measurement import measure, load_bundle, save_bundle
from ap_execution import full_cached


def main():
    os.sched_setaffinity(0,{31})
    from local_method.feature_provider import FeatureProvider
    from local_method.independent_forward import evaluate
    from local_method import full_measurement as fm
    files = [artifact(WORK/'code'/n) for n in ('packed_ap_measurement.py','source_digest_seed.py','ap_execution.py')]
    version = object_sha(dict(files=files,validator=artifact(__file__)))
    out = WORK/'audit/ap_execution_validation'/version;out.mkdir(parents=True,exist_ok=True)
    checks=[];timings=[]
    def check(name,good,**fields):
        if not good:raise AssertionError(name)
        checks.append(dict(name=name,passed=True,**fields))
    lock = read(WORK/'locks/ANALYSIS_LOCK.json')
    check('original_scientific_files_unchanged',all(sha(a['path'])==a['sha256'] for a in lock['implementation_files']))
    # A synthetic attestation uses the same original full-checksum procedure.
    p=out/'mutable_source.bin';p.write_bytes(b'original')
    rp=out/'source_receipt.json';atomic_json(rp,dict(passed=True,input={},artifacts=[artifact(p)]))
    proof=dict(passed=True,graph_payloads_full_checksum_verified_once=True,
               receipts=dict(synthetic=artifact(rp)),source_stamps=[stamp(p),stamp(rp)])
    check('attested_digest_import_preserves_SHA',prime(proof)==1 and sha(p)==read(rp)['artifacts'][0]['sha256'])
    before=p.stat();p.write_bytes(b'modified');os.utime(p,ns=(before.st_atime_ns,before.st_mtime_ns))
    try:prime(proof)
    except ValueError:check('changed_source_with_restored_mtime_rejected',True)
    else:raise AssertionError('Changed source accepted')
    original_digest=read(rp)['artifacts'][0]['sha256']
    check('imported_cache_rehashes_changed_source',sha(p)!=original_digest)
    # Malformed packed offsets and masks must never be silently accepted.
    b=out/'bundle_roundtrip.npz'
    values=[(1,2,np.array([3,4],np.uint64),np.array([5,6],np.uint64),np.array([7,8],np.int64),np.array([[0,1],[1,0]],np.uint8)),
            (3,4,np.array([],np.uint64),np.array([],np.uint64),np.array([9],np.int64),np.zeros((1,1),np.uint8))]
    save_bundle(b,values);check('empty_and_nonempty_windows_roundtrip',len(load_bundle(b))==2)
    with np.load(b) as z:bad={k:z[k] for k in z.files}
    bad['key_offsets'][-1]+=1;np.savez_compressed(out/'bad_offsets.npz',**bad)
    try:load_bundle(out/'bad_offsets.npz')
    except ValueError:check('corrupt_bundle_offsets_rejected',True)
    else:raise AssertionError('Malformed bundle accepted')
    provider=FeatureProvider(workers=0);tr=lock['scope_blueprint']['outer'][0]['train'];d=provider.dictionary(tr)
    with Path(read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json')['synthetic_models']['path']).open('rb') as h:models=pickle.load(h)
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        pid,fid=row['patient_id'],row['file_id'];proof=attested(row);prime(proof)
        reference=WORK/'datasets/engineering_complete_inputs'/fid
        original_rp=artifact(reference/'measurement/COMPLETE.json')
        source=read(reference/'measurement/measurements.json')
        task=read(reference/'parents/task.json')
        dest=out/'recomputed'/fid;dest.mkdir(parents=True,exist_ok=True)
        # Reuse verified unchanged coarse atoms/loci; AP enumeration is rerun.
        for name in ('atoms.parquet','atoms.json','loci.parquet','loci.json'):
            target=dest/name
            if not target.exists():target.symlink_to(reference/'measurement'/name)
        tick=time.monotonic();cpu=time.process_time();result=measure(task,reference/'windows',dest)
        seconds=time.monotonic()-tick;cpu_seconds=time.process_time()-cpu
        measured=read(dest/'measurements.json')
        check('all_complete_feature_fields_bitwise_equal',object_sha(measured)==object_sha(source),patient_id=pid)
        check('original_measurement_input_identity_kept',result['input']==read(original_rp['path'])['input'],patient_id=pid)
        compared=0;instances=0
        for entry in read(dest/'AP_STORAGE_INDEX.json')['bundles']:
            br=Path(entry['receipt']['path']);r=read(br)
            check('packed_bundle_receipt_valid',reusable(br,r['input']),patient_id=pid,bundle=br.name)
            for i,j,keys,masks,parents,matrix in load_bundle(br.with_suffix('.npz')):
                old=reference/'measurement/ap_windows'/f'i{i}_j{j}.npz'
                with np.load(old,allow_pickle=False) as z:
                    if any(not np.array_equal(a,z[k]) or a.dtype!=z[k].dtype for a,k in zip((keys,masks,parents,matrix),('keys','masks','parents','matrix'))):
                        raise AssertionError('AP instance array differs '+str(old))
                compared+=1;instances+=len(keys)
        check('every_AP_instance_and_graph_array_bitwise_equal',compared==result['AP_windows'] and instances==result['AP_instances'],patient_id=pid,windows=compared,instances=instances)
        for name,model in models.items():
            old=evaluate(model,source,dict(age=60.,male=0.,stage='II'))
            new=evaluate(model,measured,dict(age=60.,male=0.,stage='II'))
            check('independent_forward_identical',object_sha(old)==object_sha(new),patient_id=pid,model=name)
        tick=time.monotonic();again=measure(task,reference/'windows',dest);resume=time.monotonic()-tick
        check('atomic_complete_measurement_reuse',again==result,patient_id=pid)
        formal=WORK/'datasets/representations'/d['id']/fid
        tick=time.monotonic();fast=full_cached(d,row,proof);fast_seconds=time.monotonic()-tick
        check('complete_training_reader_keeps_reference_receipt',fast['receipt']==artifact(formal/'measurement/COMPLETE.json'),patient_id=pid)
        check('complete_training_reader_keeps_all_fields',object_sha(fast['summary'])==object_sha(read(formal/'measurement/measurements.json')),patient_id=pid)
        check('reference_assets_preserved',artifact(original_rp['path'])==original_rp and unchanged(proof['source_stamps']),patient_id=pid)
        rec=dict(patient_id=pid,AP_windows=compared,AP_instances=instances,packed_new_measurement_seconds=seconds,
                 CPU_seconds=cpu_seconds,packed_resume_seconds=resume,complete_training_read_seconds=fast_seconds,
                 original_window_files=2*compared,new_bundle_files=2*len(read(dest/'AP_STORAGE_INDEX.json')['bundles']),
                 complete_feature_sha256=object_sha(measured),AP_numerics_recomputed=True,coarse_atoms_loci_reused=True)
        timings.append(rec);log('AP_execution_pilot_validated',**rec)
        atomic_json(out/(fid+'.json'),dict(passed=True,checks=checks,timings=timings))
    # Resume a partially finished legacy patient: copy references, never erase it.
    row=read(WORK/'locks/pilot_plan.json')['patients'][2];fid=row['file_id']
    ref=WORK/'datasets/engineering_complete_inputs'/fid;dest=out/'legacy_partial'/fid;dest.mkdir(parents=True,exist_ok=True)
    for name in ('atoms.parquet','atoms.json','loci.parquet','loci.json'):
        if not (dest/name).exists():(dest/name).symlink_to(ref/'measurement'/name)
    legacy=dest/'ap_windows';legacy.mkdir(exist_ok=True)
    originals=sorted((ref/'measurement/ap_windows').glob('*.json'))[:3]
    for r in originals:
        for src in (r,r.with_suffix('.npz')):
            if not (legacy/src.name).exists():(legacy/src.name).symlink_to(src)
    measure(read(ref/'parents/task.json'),ref/'windows',dest)
    check('legacy_partial_resume_features_identical',object_sha(read(dest/'measurements.json'))==object_sha(read(ref/'measurement/measurements.json')))
    check('legacy_completed_windows_preserved',all((legacy/p.name).is_symlink() for p in originals))
    reused=sum(len(read(Path(e['receipt']['path']))['reused_legacy_windows']) for e in read(dest/'AP_STORAGE_INDEX.json')['bundles'])
    check('legacy_completed_windows_reused_without_enumeration',reused==3)
    record=dict(passed=True,at=now(),checks=checks,timings=timings,adapter_files=files,validator=artifact(__file__),
                analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),real_patients=3,new_encoded_patients=0,
                formal_models_fitted=0,formal_test_responses_used=0,all_AP_instances_retained=True,
                timing_caveat='same three registered engineering pilots; coarse graphs reused; not formal whole-workflow throughput')
    atomic_json(out/'COMPLETE.json',record)
    atomic_json(WORK/'audit/AP_EXECUTION_VALIDATION.json',dict(record,immutable_receipt=artifact(out/'COMPLETE.json')))
    log('AP_execution_validation_passed',checks=len(checks))

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        import traceback
        atomic_json(WORK/'audit/ap_execution_validation_failures'/(now().replace(':','-')+'.json'),
                    dict(passed=False,at=now(),error=repr(exc),traceback=traceback.format_exc(),validator=artifact(__file__)))
        raise
