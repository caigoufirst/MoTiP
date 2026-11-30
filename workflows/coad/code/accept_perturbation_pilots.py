#!/usr/bin/env python3
"""Independent saved-mask, full-input and synthetic-response audit.

Reads original three engineering trials. Does not call their response or mask
functions, change any input, fit survival models, or allocate a GPU.
"""
from local_method.runtime import *
single_threads()
import math
import numpy as np
import pandas as pd


def vector(m):
    out={}
    for i,key in enumerate(m['coarse_keys']):
        token='_'.join(map(str,key));d=m['area_totals'][key[0]*20+key[1]]
        out['area:'+token]=math.sqrt(m['area_counts'][i]/d) if d else 0.
        for field in ('coverage','concentration'):out[field+':'+token]=float(m[field][i])
    for field in ('valid_fraction','root_empty'):
        out.update({field+':'+str(i):float(v) for i,v in enumerate(m[field])})
    for key,count in m['AP_all_counts'].items():
        out['AP_A:'+key]=math.log1p(count/m['area_mm2']);out['AP_P:'+key]=math.sqrt(count/m['opportunities'][(int(key)>>60)-4])
    out.update({'type:'+key:math.log1p(count/m['area_mm2']) for key,count in m['type_counts'].items()})
    return out


def main():
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[21] if len(allowed)>21 else allowed[-1]});os.nice(10)
    checks=[];rows=read(WORK/'locks/pilot_plan.json')['patients']
    def ck(name,test,patient):
        checks.append(dict(name=name,patient_id=patient,passed=bool(test)))
        if not test:raise AssertionError(name+' '+patient)
    for row in rows:
        pid=row['patient_id'];root=WORK/'datasets/engineering_perturbations'/row['file_id'];base=WORK/'datasets/engineering_graphs'/row['file_id']
        receipt=read(root/'ENGINEERING_COMPLETE.json');ck('committed_complete_all_four_arms',reusable(root/'ENGINEERING_COMPLETE.json',receipt['input']) and len(receipt['qmax_arms'])==4,pid)
        original=pd.read_parquet(base/'parents/patch_region_mapping.parquet');labels=original.final_global_state.to_numpy(int);pixels=original.effective_support_pixels.to_numpy(np.int64)
        design=read(root/'design/design.json');aliases=design['aliases'];ck('all_40_registered_aliases',len(aliases)==40,pid)
        groups={}
        for a in aliases:
            s=design['states'][a['state_id']];ix=np.array(s['indices'],int);new=np.array(s['replacement_labels'],int)
            ck('mask_'+a['state_id'][:8],len(set(ix))==len(ix) and int(pixels[ix].sum())==a['changed_pixels'] and np.all(labels[ix]!=new),pid)
            if a['location']=='motif':ck('motif_parent_cap_'+a['state_id'][:8],len(set(original.region_id.iloc[ix]))==len(ix),pid)
            groups.setdefault((a['location'],a['seed'],a['q']),[]).append(a)
        ck('paired_recipient_identical_masks_and_actual_area',all(len(v)==2 and v[0]['mask_sha256']==v[1]['mask_sha256'] and v[0]['changed_pixels']==v[1]['changed_pixels'] for v in groups.values()),pid)
        before=read(base/'measurement/measurements.json');v0=vector(before)
        for a in receipt['qmax_arms']:
            state=root/'states'/a['state_id'];manifest=design['states'][a['state_id']];ix=np.array(manifest['indices'],int)
            actual=pd.read_parquet(state/'parents/patch_region_mapping.parquet');expected=labels.copy();expected[ix]=manifest['replacement_labels']
            ck(a['arm']+'_actual_edit_matches_mask',np.array_equal(actual.final_global_state,expected) and actual.patch_id.equals(original.patch_id),pid)
            mr=read(state/'measurement/COMPLETE.json');ck(a['arm']+'_all_saved_measurement_checksums',reusable(state/'measurement/COMPLETE.json',mr['input']),pid)
            after=read(state/'measurement/measurements.json');v1=vector(after);keys=sorted(set(v0)|set(v1))
            weights={k:(int.from_bytes(hashlib.sha256(('COAD_SYNTHETIC_FORWARD_V1|'+k).encode()).digest()[:8],'big')/2**64-.5)*2e-4 for k in keys}
            e0=math.fsum(weights[k]*v0.get(k,0) for k in keys);e1=math.fsum(weights[k]*v1.get(k,0) for k in keys)
            response=read(state/'synthetic_response.json');ledger=pd.read_parquet(state/'synthetic_ledger.parquet').set_index('coordinate')
            ck(a['arm']+'_complete_coordinate_universe',set(ledger.index)==set(keys),pid)
            expected_delta=np.array([(v1.get(k,0)-v0.get(k,0))*weights[k] for k in ledger.index])
            ck(a['arm']+'_independent_eta_and_risk',np.allclose(ledger.eta_contribution,expected_delta,atol=1e-12,rtol=1e-10) and abs(e1-e0-response['delta_eta'])<1e-10 and abs(math.exp(-.1*math.exp(e0))-math.exp(-.1*math.exp(e1))-response['delta_risk'])<1e-10,pid)
        restored=root/'states/TRUE_RESTORE_FROM_EDITED_ARRAY';r=read(restored/'measurement/COMPLETE.json')
        ck('actual_inverse_full_input_and_label_recovery',reusable(restored/'measurement/COMPLETE.json',r['input']) and object_sha(read(restored/'measurement/measurements.json'))==object_sha(before) and np.array_equal(pd.read_parquet(restored/'parents/patch_region_mapping.parquet').final_global_state,labels),pid)
    atomic_json(WORK/'audit/PERTURBATION_PILOT_INDEPENDENT_ACCEPTANCE.json',dict(at=now(),passed=True,checks=checks,validator=artifact(__file__),
                fixed_pilots=3,scientific_results=False,real_survival_models_fitted=0,
                scope='original engineering trial wiring independently accepted; formal graphs use separately validated exact-inclusive v2 geometry',
                numerical_erratum=artifact(WORK/'locks/NUMERICAL_ERRATUM_GEOMETRY_V1.json')))
    log('independent_perturbation_pilot_acceptance',checks=len(checks))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/PERTURBATION_PILOT_INDEPENDENT_ACCEPTANCE.json',dict(at=now(),passed=False,error=repr(ex)));raise
