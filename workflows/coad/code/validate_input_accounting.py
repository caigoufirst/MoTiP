#!/usr/bin/env python3
"""Reference doses and independent complete-response identities on fixed data."""
from local_method.runtime import *
single_threads()
import ast
import pickle
import numpy as np
import pandas as pd
from local_method.input_probes import integer_doses,repertoire_states,decode_key,canonical_key,legal,evaluate,QR
from local_method.motif_fit import closure_keys
from local_method.response_accounting import account,four_state
from local_method.measurement_binding import bind_coarse
from local_method.complete_model import forward
from local_method.structural_queries import pattern


def main():
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[21] if len(allowed)>21 else allowed[-1]});os.nice(10)
    checks=[]
    def ck(name,test):
        checks.append(dict(name=name,passed=bool(test)))
        if not test:raise AssertionError(name)
    ref=BUNDLE/'reference_code/triangle_probes/f3_states.py';tree=ast.parse(ref.read_text());unit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='integer_doses')
    ns={'Q':[a/b for a,b in QR],'QR':QR};exec(compile(ast.Module(body=[unit],type_ignores=[]),str(ref),'exec'),ns)
    ck('all_small_and_large_integer_doses_match_original',all(integer_doses(n)==ns['integer_doses'](n) for n in list(range(51))+[101,1001,1000001]))
    keys=closure_keys((2,2,19));counts=np.arange(len(keys))%4
    # Impossible parent-contact states cannot become conditional probe donors.
    counts=np.array([v if legal(*decode_key(k)) else 0 for k,v in zip(keys,counts)])
    d=repertoire_states(counts,keys)
    ck('only_legal_represented_one_edge_pairs',all(legal(*decode_key(keys[p[k]])) for p in d['pairs'] for k in ('donor','recipient')))
    ck('integer_states_preserve_integral_counts',all(s['integer_state']==(s['count_denominator']==1) and (s['integer_state'] or any(a['state_id']==s['state_id'] and a['input_control_kind']=='continuous_input_control' for a in d['aliases'])) for s in d['states'].values()))
    for a in d['aliases']:
        n=np.asarray(d['states'][a['state_id']]['counts_after']);k=a['actual_k'];N=counts.sum()
        if a['operation']=='Q3_TRANSFER':assert np.isclose(n.sum(),N)
        if a['operation']=='Q3L_DONOR_LOSS':assert np.isclose(n.sum(),N-k)
        if a['operation']=='Q3G_RECIPIENT_GAIN':assert np.isclose(n.sum(),N+k)
        if a['operation']=='Q3C_MATCHED_AMOUNT':assert np.allclose(n,counts*(N-k)/N)
    ck('quantity_transfer_gain_loss_exact_constraints',True)
    ck('common_closure_and_both_square_budgets_present',{'common_closure_from_P','common_closure_from_0','closure_square_contact','closure_square_proximity'}.issubset({a['budget_scope'] for a in d['aliases']}))
    fixture=read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json');assert fixture['passed']
    with Path(fixture['synthetic_models']['path']).open('rb') as h:models=pickle.load(h)
    version=object_sha(dict(validator=artifact(__file__),input=artifact(WORK/'code/local_method/input_probes.py'),ledger=artifact(WORK/'code/local_method/response_accounting.py')))
    out=WORK/'datasets/input_accounting_validation'/version;out.mkdir(parents=True,exist_ok=True)
    aa=read(WORK/'locks/pilot_plan.json')['patients'][2];pid=aa['patient_id'];rel=WORK/'datasets/engineering_relations'/aa['file_id']
    sm={s:read(rel/s/'measurement/measurements.json') for s in ('00','10','01','11')}
    allkeys=sorted(int(k) for k in sm['00']['AP_all_counts'])
    ck('native_AP_key_roundtrip_all_original_types',all(canonical_key(*decode_key(k))==k for k in allkeys))
    plan=read(rel/'PLAN.json')['plan'];four=plan['four_state'];frame=pd.read_parquet(rel/'00/parents/patch_region_mapping.parquet');states=dict(zip(frame.region_id,frame.final_global_state));target=dict(states=sorted([states[four['a']],states[four['b']],states[four['c']]]))
    fakeclinical=pd.DataFrame(dict(age=[60.],male=[0.],stage=['II']),index=[pid]);y=np.array([(False,1000.)],dtype=[('event',bool),('time',float)])
    for kind,model in models.items():
        predictions={};ledgers={}
        for s in ('00','10','01','11'):
            receipt=artifact(rel/s/'measurement/COMPLETE.json')
            data=bind_coarse((pid,),fakeclinical,y,[sm[s]],[0],model['dictionary_id'],(receipt['sha256'],),schema=model['coarse_keys'])
            p=forward(model,data,[sm[s]],[0]);p.update(patient_id=pid,model_id=model['model_id'],dictionary_id=model['dictionary_id'],state_id='ENGINEERING_RELATION_'+s,baseline_physical_id='ENGINEERING_RELATION_00',state_receipt=receipt,risk730_supported=True);predictions[s]=p
            if s!='00':ledgers[s]=account(model,predictions['00'],p,sm['00'],sm[s],target,out/'ledgers'/kind/s)
        contrast=four_state(predictions,ledgers)
        ck(kind+'_four_state_complete_eta_sum',abs(contrast['I_eta']-contrast['target_interaction']-contrast['companion_interaction'])<1e-10)
        evaluate(model,predictions['00'],sm['00'],out/'input_probes'/kind)
        a=pd.read_parquet(out/'input_probes'/kind/'aliases.parquet');s=pd.read_parquet(out/'input_probes'/kind/'states.parquet')
        zero=a[a.operation.eq('ZERO')][['group','state_id']].merge(s,on=['group','state_id'])
        ck(kind+'_zero_input_exact_zero_eta_and_probability',bool((zero.delta_eta==0).all() and (zero.delta_risk730==0).all()))
        before=artifact(out/'input_probes'/kind/'states.parquet');evaluate(model,predictions['00'],sm['00'],out/'input_probes'/kind)
        ck(kind+'_input_probe_receipt_reuse',before==artifact(out/'input_probes'/kind/'states.parquet'))
        atomic_json(out/(kind+'_four_state.json'),contrast)
    atomic_json(WORK/'audit/INPUT_ACCOUNTING_VALIDATION.json',dict(at=now(),passed=True,checks=checks,validator=artifact(__file__),
                code={n:artifact(WORK/'code/local_method'/n) for n in ['input_probes.py','response_accounting.py']},
                real_patient_survival_fit=False,fixed_real_image_pilots_used=1,source=artifact(ref)))
    log('input_accounting_validation_passed',checks=len(checks))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/INPUT_ACCOUNTING_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
