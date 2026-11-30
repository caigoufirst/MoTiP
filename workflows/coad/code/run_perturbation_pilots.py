#!/usr/bin/env python3
"""Real-input edit/rebuild/recovery engineering on the fixed three slides.

All labels, runner-ups and response coefficients here are explicitly synthetic
fixtures. No COAD survival model is fitted, no outer-test response is evaluated.
Four qmax arms test wiring; five-budget mask construction is checked for all arms.
"""
from local_method.runtime import *
single_threads()
import argparse
import fcntl
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from local_method.graph_build import parents,windows
from local_method.full_measurement import measure
from local_method.perturbation_design import triangle_roles,four_arm_design,persist_design


def vector(summary):
    out={};den=np.asarray(summary['area_totals']);keys=summary['coarse_keys']
    for i,key in enumerate(keys):
        token='_'.join(map(str,key));group=key[0]*20+key[1]
        out['area:'+token]=float(np.sqrt(summary['area_counts'][i]/den[group])) if den[group]>0 else 0.
        out['coverage:'+token]=float(summary['coverage'][i]);out['concentration:'+token]=float(summary['concentration'][i])
    for name in ('valid_fraction','root_empty'):
        for i,value in enumerate(summary[name]):out[name+':'+str(i)]=float(value)
    for key,count in summary['AP_all_counts'].items():
        order=(int(key)>>60)-4
        out['AP_A:'+key]=float(np.log1p(count/summary['area_mm2']))
        out['AP_P:'+key]=float(np.sqrt(count/summary['opportunities'][order]))
    for key,count in summary['type_counts'].items():out['type:'+key]=float(np.log1p(count/summary['area_mm2']))
    return out


def coefficient(key):
    # The complete coordinate-to-coefficient function is fixed before any edit.
    # It is an engineering response oracle, not a fitted prognostic predictor.
    h=__import__('hashlib').sha256(('COAD_SYNTHETIC_FORWARD_V1|'+key).encode()).digest()
    return (int.from_bytes(h[:8],'big')/(2**64)-.5)*2e-4


def response(before,after):
    a=vector(before);b=vector(after);keys=sorted(set(a)|set(b))
    weights=np.array([coefficient(k) for k in keys]);x0=np.array([a.get(k,0.) for k in keys]);x1=np.array([b.get(k,0.) for k in keys])
    ledger=(x1-x0)*weights;e0=float(x0@weights);e1=float(x1@weights)
    if not np.isclose(ledger.sum(),e1-e0,rtol=1e-12,atol=1e-12):raise AssertionError('Complete synthetic response ledger mismatch')
    r0=float(-np.expm1(-.1*np.exp(e0)));r1=float(-np.expm1(-.1*np.exp(e1)))
    return dict(eta_before=e0,eta_after=e1,delta_eta=e1-e0,risk_before=r0,risk_after=r1,delta_risk=r1-r0,
                additive_eta_only=True,synthetic_response_not_scientific_result=True),pd.DataFrame(dict(coordinate=keys,before=x0,after=x1,coefficient=weights,eta_contribution=ledger))


def worker(slot):
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[20+slot] if len(allowed)>20+slot else allowed[-1]});os.nice(10)
    row=read(WORK/'locks/pilot_plan.json')['patients'][slot]
    base=WORK/'datasets/engineering_graphs'/row['file_id'];out=WORK/'datasets/engineering_perturbations'/row['file_id'];out.mkdir(parents=True,exist_ok=True)
    lease=(out/'run.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    accepted=read(WORK/'audit/GRAPH_PILOT_INDEPENDENT_ACCEPTANCE.json')
    if not accepted['passed']:raise ValueError('Original whole-slide independent input check required')
    frame=pd.read_parquet(base/'parents/patch_region_mapping.parquet')
    loci=pd.read_parquet(base/'measurement/loci.parquet').to_dict('records');ww=pd.read_parquet(base/'parents/windows.parquet').to_dict('records')
    roles=triangle_roles(frame,dict(rows=loci,windows=ww));composition=min(roles,key=lambda c:(-len(roles[c]['role_indices']),c));target=roles[composition]
    labels=frame.final_global_state.to_numpy(np.int32);runner=(labels+1)%20;gap=1.+np.arange(len(frame))/len(frame)
    d2=np.full((len(frame),20),100.);d2[np.arange(len(frame)),labels]=0;d2[np.arange(len(frame)),runner]=gap
    design=four_arm_design(frame,dict(labels=labels,runner_up=runner,gap=gap,squared_distances=d2),target,target['role_indices'],
        patient_id=row['patient_id'],wsi_id=row['slide_id'],dictionary_id='NONSCIENTIFIC_K50_MOD20',model_id='SYNTHETIC_FORWARD_V1',baseline_id=sha(base/'measurement/COMPLETE.json'))
    persist_design(design,out/'design')
    identity=dict(baseline=artifact(base/'measurement/COMPLETE.json'),code_sha256=sha(__file__),
                  design_sha256=sha(out/'design/design.json'),purpose='engineering_only',formal_survival_model=False)
    done=out/'ENGINEERING_COMPLETE.json'
    if reusable(done,identity):return
    if done.exists():raise ValueError('Existing engineering completion has changed identity')
    base_summary=read(base/'measurement/measurements.json');status=WORK/'audit'/f'PERTURBATION_PILOT_{slot}.json';results=[]
    def progress(stage,**kw):atomic_json(status,dict(at=now(),pid=os.getpid(),slot=slot,patient_id=row['patient_id'],stage=stage,
                                                  completed_states=len(results),scientific_results=False,**kw))
    def rebuild(edited,state_id):
        dest=out/'states'/state_id
        task=parents(row,edited,dest/'parents','NONSCIENTIFIC_ENGINEERING_'+state_id)
        windows(task,dest/'windows');measure(task,dest/'windows',dest/'measurement')
        return read(dest/'measurement/measurements.json'),dest
    try:
        chosen=[a for a in design['aliases'] if a['q']==.025 and a['seed'] in (None,20261015)]
        last=None
        for a in chosen:
            state=design['states'][a['state_id']];edited=labels.copy();ix=np.array(state['indices'],int);edited[ix]=state['replacement_labels']
            progress('full_rebuild_'+a['location']+'_'+a['replacement'],changed_patches=len(ix),state_id=a['state_id'])
            summary,dest=rebuild(edited,a['state_id']);stats,ledger=response(base_summary,summary)
            lp=dest/'synthetic_ledger.parquet';rp=dest/'synthetic_response.json'
            if not lp.exists():ledger.to_parquet(lp,index=False)
            if not rp.exists():atomic_json(rp,dict(**stats,state_id=a['state_id'],mask=a,not_for_scientific_statistics=True))
            results.append(dict(arm=a['location']+'_'+a['replacement'],state_id=a['state_id'],changed_patches=len(ix),
                                changed_pixels=state['changed_pixels'],measurement=artifact(dest/'measurement/COMPLETE.json'),response=artifact(rp),ledger=artifact(lp)))
            last=(edited,ix)
        # A true restore applies the saved original values to the actual edited
        # array and regenerates parents, every graph and every model input.
        restored=last[0].copy();restored[last[1]]=labels[last[1]]
        if not np.array_equal(restored,labels):raise AssertionError('Actual edited array did not restore')
        progress('true_restore_full_rebuild')
        sr,rd=rebuild(restored,'TRUE_RESTORE_FROM_EDITED_ARRAY')
        if object_sha(sr)!=object_sha(base_summary):raise AssertionError('Restored complete measurement differs from baseline')
        stats,ledger=response(base_summary,sr)
        if stats['delta_eta']!=0 or stats['delta_risk']!=0 or np.any(ledger.eta_contribution):raise AssertionError('Restore response is not exactly zero')
        result=dict(passed=True,input=identity,at=now(),patient_id=row['patient_id'],engineering_only=True,
                    scientific_results=False,formal_model_pipeline_accepted=False,logical_mask_checks=design['logical_queries'],
                    qmax_arms=results,true_restore_complete=True,zero_restore_response=True,
                    artifacts=[artifact(out/'design/COMPLETE.json'),artifact(rd/'measurement/COMPLETE.json')]+[x[k] for x in results for k in ['measurement','response','ledger']])
        atomic_json(done,result);progress('complete_independent_forward_acceptance_pending',receipt=artifact(done))
    except Exception as ex:
        progress('failed_isolated',error=repr(ex));raise


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);args=ap.parse_args()
    if args.worker is not None:return worker(args.worker)
    lease=(WORK/'locks/perturbation_pilot_supervisor.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    patients=read(WORK/'locks/pilot_plan.json')['patients'];assert len(patients)<=3
    ps=[]
    for i in range(len(patients)):
        log_file=(WORK/'logs'/f'perturbation_pilot_{i}.log').open('a')
        p=subprocess.Popen([sys.executable,__file__,'--worker',str(i)],cwd=WORK,stdin=subprocess.DEVNULL,stdout=log_file,stderr=subprocess.STDOUT,start_new_session=True);ps.append(p)
    atomic_json(WORK/'audit/PERTURBATION_PILOT_RUN.json',dict(at=now(),pid=os.getpid(),workers=[p.pid for p in ps],patients=len(ps),GPU_used=False,engineering_only=True))
    codes=[p.wait() for p in ps]
    atomic_json(WORK/'audit/PERTURBATION_PILOT_RUN.json',dict(at=now(),pid=os.getpid(),workers=[p.pid for p in ps],return_codes=codes,
                 completed=all(c==0 for c in codes),scientific_results=False,independent_acceptance_passed=False))


if __name__=='__main__':main()
