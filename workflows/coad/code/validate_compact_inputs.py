#!/usr/bin/env python3
"""Compact complete coarse inputs retain every independent serial value."""
from local_method.runtime import *
single_threads()
import numpy as np
import pandas as pd
import pickle
from local_method.measurement_binding import bind_coarse
from local_method.compact_cache import write as write_compact,load as load_compact
from local_method.graph_build import parents
from local_method.reusable_geometry import patch_pairs,windows_from_cache
from local_method.measurement_binding import coarse_only
from local_method.full_measurement import measure
from local_method.independent_forward import evaluate


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[21] if len(cpus)>21 else cpus[-1]});os.nice(10)
    rows=read(WORK/'locks/pilot_plan.json')['patients'];full=[];compact=[];measurements=[];replays=[]
    version=object_sha(dict(validator=artifact(__file__),compact=artifact(WORK/'code/local_method/compact_cache.py')))
    with Path(read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json')['synthetic_models']['path']).open('rb') as h:models=pickle.load(h)
    keys=['coarse_keys','coarse_counts','area_counts','coverage','concentration','area_totals','valid_fraction','root_empty','type_counts','total_support_pixels','area_mm2']
    for row in rows:
        root=WORK/'datasets/engineering_complete_inputs'/row['file_id'];f=read(root/'measurement/measurements.json');c=read(root/'measurement/coarse_measurements.json')
        if any(object_sha(f[k])!=object_sha(c[k]) for k in keys):raise AssertionError('Coarse vector differs from full physical input')
        out=WORK/'datasets/compact_input_validation_v2'/version/row['file_id'];frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet');labels=frame.final_global_state.to_numpy(np.int32)
        assignment=dict(labels=labels,runner_up=(labels+1)%20,gap=1.+np.arange(len(labels))/len(labels))
        measurements+=write_compact(c,assignment,out);loaded,states=load_compact(out)
        rebuilt=out/'independent_reconstruction';task=parents(row,states['labels'],rebuilt/'parents','ENGINEERING_COMPACT_RECONSTRUCTION')
        windows_from_cache(task,rebuilt/'windows',patch_pairs(row));coarse_only(task,rebuilt/'windows',rebuilt/'measurement');measure(task,rebuilt/'windows',rebuilt/'measurement')
        other=read(rebuilt/'measurement/measurements.json')
        if object_sha(other)!=object_sha(f):raise AssertionError('Reconstructed full graph counts/measurements differ')
        for kind,model in models.items():
            a=evaluate(model,f,dict(age=60.,male=0.,stage='II'));b=evaluate(model,other,dict(age=60.,male=0.,stage='II'))
            if a['eta']!=b['eta'] or not np.array_equal(a['survival'],b['survival']):raise AssertionError('Reconstructed full model prediction differs')
        replays.append(dict(patient_id=row['patient_id'],passed=True,all_full_graph_counts_equal=True,CT_T_predictions_bitwise_equal=True,receipt=artifact(rebuilt/'measurement/COMPLETE.json')))
        full.append(f);compact.append(loaded)
    ids=tuple(r['patient_id'] for r in rows);patients=pd.DataFrame(dict(age=[60.]*3,male=[0.]*3,stage=['II']*3),index=ids);y=np.array([(False,1000.)]*3,dtype=[('event',bool),('time',float)])
    a=bind_coarse(ids,patients,y,full,[0,1,2],'ENGINEERING_COMPACT',tuple(str(i) for i in range(3)));b=bind_coarse(ids,patients,y,compact,[0,1,2],'ENGINEERING_COMPACT',tuple(str(i) for i in range(3)))
    fields=['coarse','area_counts','coverage','concentration','area_totals','valid_fraction','root_empty']
    assert a.coarse_keys==b.coarse_keys and all(np.array_equal(getattr(a,k),getattr(b,k)) for k in fields)
    atomic_json(WORK/'audit/COMPACT_INPUT_VALIDATION.json',dict(at=now(),passed=True,checks=[dict(name='all_complete_backbone_columns_bitwise_preserved',passed=True)],
                fixed_image_patients=3,validator=artifact(__file__),provider=artifact(WORK/'code/local_method/feature_provider.py'),retained_compact_assets=measurements,
                compact_code=artifact(WORK/'code/local_method/compact_cache.py'),exact_graph_reconstruction=replays,no_GPU_reencoding=True,
                deleted_existing_assets=False,source_independent_geometry=artifact(WORK/'audit/REUSABLE_GEOMETRY_VALIDATION.json'),parallel_replay=artifact(WORK/'audit/PROVIDER_POOL_VALIDATION.json')))
    log('compact_input_validation_passed')


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/COMPACT_INPUT_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
