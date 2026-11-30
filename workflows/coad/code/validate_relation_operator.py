#!/usr/bin/env python3
"""Same-instance four states, order exchange and inverse on one fixed pilot."""
from local_method.runtime import *
single_threads()
import numpy as np
import pandas as pd
from local_method.reusable_geometry import patch_pairs,windows_from_cache
from local_method.relation_measurement import rewrite_windows,restore_windows
from local_method.measurement_binding import coarse_only
from local_method.full_measurement import measure
from local_method.perturbation_design import triangle_roles
from local_method.structural_queries import relation_plan,pattern,factors
from local_method.same_permission import edge_covariates,matching_scale,controls,COVARS


def main():
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[25] if len(allowed)>25 else allowed[-1]});os.nice(10)
    row=read(WORK/'locks/pilot_plan.json')['patients'][2]
    original=WORK/'datasets/engineering_graphs'/row['file_id'];task=read(original/'parents/task.json');geom=patch_pairs(row)
    out=WORK/'datasets/engineering_relations'/row['file_id'];out.mkdir(parents=True,exist_ok=True)
    def parent_link(p):
        p.mkdir(parents=True,exist_ok=True)
        if not (p/'parents').exists():(p/'parents').symlink_to(original/'parents',target_is_directory=True)
    def complete(p):
        coarse_only(task,p/'windows',p/'measurement');measure(task,p/'windows',p/'measurement')
        return read(p/'measurement/measurements.json')
    base=out/'00';parent_link(base);windows_from_cache(task,base/'windows',geom);s0=complete(base)
    frame=pd.read_parquet(original/'parents/patch_region_mapping.parquet');ww=pd.read_parquet(original/'parents/windows.parquet').to_dict('records')
    roles=triangle_roles(frame,dict(rows=pd.read_parquet(base/'measurement/loci.parquet').to_dict('records'),windows=ww))
    plans=[relation_plan(base,v['source_state'],v['fixed_recipient_state'],row['patient_id'],row['slide_id']) for _,v in sorted(roles.items())]
    plan=next(p for p in plans if p['four_state']);target=plan['four_state'];x,z=target['X'],target['Z'];results={'00':s0};checks=[]
    def ck(name,test,**extra):
        checks.append(dict(name=name,passed=bool(test),**extra))
        if not test:raise AssertionError(name)
    for state,ops in [('10',x),('01',z),('11',x+z)]:
        p=out/state;parent_link(p);rewrite_windows(task,base/'windows',p/'windows',ops);results[state]=complete(p)
        log('relation_engineering',state=state,patient_id=row['patient_id'])
    for name,source,ops in [('XZ','10',z),('ZX','01',x)]:
        p=out/name;parent_link(p);rewrite_windows(task,out/source/'windows',p/'windows',ops);s=complete(p)
        ck(name+'_complete_measurement_equals_independent_11',object_sha(s)==object_sha(results['11']))
    p=out/'RESTORE';parent_link(p);restore_windows(task,out/'11/windows',p/'windows');restored=complete(p)
    ck('actual_inverse_from_edited_11_recovers_all_raw_inputs',object_sha(restored)==object_sha(s0))
    states=dict(zip(frame.region_id.astype(int),frame.final_global_state.astype(int)));a,b,c=target['a'],target['b'],target['c']
    ss=[states[a],states[b],states[c]];source,recipient=ss[0],ss[2]
    for state in ['00','10','01','11']:
        edges={}
        for f in (out/state/'windows/chunks').glob('*_edges.parquet'):
            d=pd.read_parquet(f);d=d[d.window.eq(target['witness_window'])]
            edges.update({tuple(sorted((int(r.a),int(r.b)))):'0CP'.index(r.relation) for r in d.itertuples()})
        rr=[edges.get(tuple(sorted(p)),0) for p in [(a,b),(a,c),(b,c)]]
        ck('same_original_instance_'+state,pattern(ss,rr,source,recipient)==target['expected_patterns'][state])
        ck('no_tissue_area_change_'+state,results[state]['total_support_pixels']==s0['total_support_pixels'])
    # Same-authority metadata and matching do not consume any response.
    cov=edge_covariates(task,geom,source);cal=cov.copy();cal['patient_id']='SYNTHETIC_MATCH_SCALE'
    scale=matching_scale([cal],['SYNTHETIC_MATCH_SCALE']);rl=controls(cov,plan['queries'],scale,row['patient_id'])
    ck('R_L_five_registered_seeds_and_three_slots',len(rl['arms'])==10 and all(len(v['relation_queries'])==3 for v in rl['arms']))
    for arm in rl['arms']:
        edges=[q['edge_id'] for q in arm['relation_queries'] if q['status']=='available']
        ck(arm['method']+'_'+str(arm['seed'])+'_without_replacement',len(edges)==len(set(edges)))
    atomic_json(out/'PLAN.json',dict(plan=plan,synthetic_calibration_only=True,formal_training_or_response=False))
    atomic_json(WORK/'audit/RELATION_OPERATOR_VALIDATION.json',dict(at=now(),passed=True,checks=checks,patient_id=row['patient_id'],
                code=artifact(WORK/'code/local_method/relation_measurement.py'),query_code=artifact(WORK/'code/local_method/structural_queries.py'),
                matching_code=artifact(WORK/'code/local_method/same_permission.py'),validator=artifact(__file__),
                baseline=artifact(base/'measurement/COMPLETE.json'),restore=artifact(out/'RESTORE/measurement/COMPLETE.json'),
                full_formal_pipeline_accepted=False,real_survival_fits=0))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/RELATION_OPERATOR_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
