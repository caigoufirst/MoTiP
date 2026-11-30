#!/usr/bin/env python3
"""Exercise actual atomic compact production/resume on one existing pilot."""
from local_method.runtime import *
single_threads()
import numpy as np
import pickle
import time


def main():
    os.sched_setaffinity(0,{31});os.nice(5)
    from verified_digest_cache import activate
    activate(WORK/'locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json')
    from local_method.support_guard import install
    install()
    from local_method.feature_provider import FeatureProvider
    from dictionary_io import install as install_dictionary
    install_dictionary()
    from io_execution import compact_identity,new_compact
    from shared_source_attestation import attested
    from local_method.independent_forward import evaluate
    p=FeatureProvider(workers=0);tr=p.lock['scope_blueprint']['outer'][0]['train'];d=p.dictionary(tr)
    row=read(WORK/'locks/pilot_plan.json')['patients'][2];proof=attested(row)
    # Explicit engineering namespace; no formal cache identity or score written.
    d=dict(d,scope_id='ENGINEERING_ONLY_IO_COMMIT_VALIDATION')
    ip=compact_identity(d,row,proof)
    version=object_sha(dict(validator=artifact(__file__),producer=artifact(WORK/'code/io_execution.py')))
    out=WORK/'audit/io_commit_validation'/version
    result,times=new_compact(d,row,proof,out/'compact',ip,WORK/'audit/IO_EXECUTION_VALIDATION.json')
    before=artifact(out/'compact/COMPLETE.json');again,_=new_compact(d,row,proof,out/'compact',ip,WORK/'audit/IO_EXECUTION_VALIDATION.json')
    assert before==artifact(out/'compact/COMPLETE.json') and result['receipt']==again['receipt']
    source=read(WORK/'datasets/representations'/d['id']/row['file_id']/'measurement/coarse_measurements.json')
    assert object_sha(result['summary'])==object_sha(source)
    manifest=read(out/'compact/REGENERATION_MANIFEST.json')
    assert manifest['graph_objects_materialized_on_disk'] is False and manifest['no_existing_asset_retired'] is True
    assert not (out/'compact/parents').exists() and not (out/'compact/windows').exists()
    model_record=read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json')['synthetic_models']
    assert artifact(model_record['path'])==model_record
    with Path(model_record['path']).open('rb') as h:models=pickle.load(h)
    forwards=[]
    # Numerical validation already proved every engineering coarse coordinate
    # equal. Test both independent synthetic predictors using recomputed input.
    from inmemory_coarse import label_free_basis,measure_in_memory
    import pandas as pd
    root=WORK/'datasets/engineering_complete_inputs'/row['file_id'];full=read(root/'measurement/measurements.json')
    frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet');basis,_=label_free_basis(row,proof)
    recomputed=measure_in_memory(row,frame.final_global_state.to_numpy(),basis)['summary']
    updated=dict(full,**recomputed)
    for kind,model in models.items():
        a=evaluate(model,full,dict(age=60.,male=0.,stage='II'));b=evaluate(model,updated,dict(age=60.,male=0.,stage='II'))
        assert all(np.array_equal(a[k],b[k]) for k in a)
        forwards.append(kind)
    r=dict(passed=True,at=now(),validator=artifact(__file__),producer=artifact(WORK/'code/io_execution.py'),
           checks=['actual_atomic_compact_commit','complete_features_identical','resume_preserves_receipt_byte_identity',
                   'no_temporary_graph_files','explicit_reconstruction_record','independent_synthetic_CT_T_forwards_identical'],
           forward_kinds=forwards,existing_pilot=row['patient_id'],phase_seconds=times,receipt=before,
           new_encoded_patients=0,new_formal_fits=0,formal_test_responses_used=False)
    atomic_json(out/'COMPLETE.json',r);atomic_json(WORK/'audit/IO_COMPACT_COMMIT_VALIDATION.json',dict(r,immutable_receipt=artifact(out/'COMPLETE.json')))
    log('io_commit_validation_passed',checks=len(r['checks']))

if __name__=='__main__':main()
