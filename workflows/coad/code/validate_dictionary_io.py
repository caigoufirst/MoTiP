#!/usr/bin/env python3
from local_method.runtime import *
single_threads()
import numpy as np
import time


def main():
    os.sched_setaffinity(0,{31});os.nice(5)
    from verified_digest_cache import activate
    activate(WORK/'locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json')
    from local_method.support_guard import install
    install()
    from local_method.feature_provider import FeatureProvider
    from dictionary_io import descriptor_proof,get_dictionary
    from measurement_demand import DemandPlan
    provider=FeatureProvider(workers=0);tr=provider.lock['scope_blueprint']['outer'][0]['train']
    t=time.monotonic();proof=descriptor_proof(provider.rows);attestation_seconds=time.monotonic()-t
    t=time.monotonic();reference=provider.dictionary(tr);old_seconds=time.monotonic()-t
    new=FeatureProvider(workers=0);t=time.monotonic()
    candidate=get_dictionary(new,tr,FeatureProvider.dictionary);new_seconds=time.monotonic()-t
    assert new.loaded_clusters is None
    assert {k:v for k,v in reference.items() if k!='values'}=={k:v for k,v in candidate.items() if k!='values'}
    assert candidate['values'].keys()==reference['values'].keys()
    for k in reference['values']:np.testing.assert_array_equal(reference['values'][k],candidate['values'][k])
    # A new scope must be sent to the original fitter, with unchanged row IDs.
    scopes=DemandPlan(read(WORK/'locks/MEASUREMENT_DEMAND_V1.json')).scopes.values()
    uncomputed=None
    for s in scopes:
        ip=dict(scope_id=s['scope_id'],training_patient_ids=sorted(s['training_patient_ids']),
                descriptor_receipts=proof['descriptor_receipts'],code_sha256=sha(WORK/'code/local_method/dictionary.py'))
        if not (WORK/'models/dictionaries'/object_sha(ip)/'COMPLETE.json').exists():uncomputed=s;break
    assert uncomputed is not None
    calls=[];sentinel=object()
    def original_stub(p,t):calls.append((p,list(t)));return sentinel
    assert get_dictionary(new,uncomputed['training_rows'],original_stub) is sentinel
    assert calls==[(new,list(uncomputed['training_rows']))]
    r=dict(passed=True,at=now(),adapter=artifact(WORK/'code/dictionary_io.py'),validator=artifact(__file__),
           checks=['existing_dictionary_id_and_training_members_identical','every_fitted_array_bitwise_equal',
                   'existing_dictionary_reuse_does_not_load_cohort_descriptor_matrix','new_scope_calls_original_fitter_with_same_rows'],
           first_complete_K50_attestation_seconds=attestation_seconds,original_read_seconds=old_seconds,
           adapted_read_seconds=new_seconds,source_receipts=len(proof['descriptor_receipts']),new_formal_fits=0,analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'))
    out=WORK/'audit/dictionary_io_validation'/object_sha(r['adapter'])/'COMPLETE.json';atomic_json(out,r)
    atomic_json(WORK/'audit/DICTIONARY_IO_VALIDATION.json',dict(r,immutable_receipt=artifact(out)))
    log('dictionary_io_validation_passed',old_seconds=old_seconds,new_seconds=new_seconds)

if __name__=='__main__':main()
