"""Independent conditional count, coordinate and nonlinear-risk checks."""
from .runtime import *
import math
import pickle
import numpy as np
import pandas as pd


def verify(model,baseline,summary,folder):
    st=model['increment']['state'];beta=np.asarray(model['increment']['model'].coef_);raw0=baseline['motif_raw'][0]
    weights=np.zeros(st['raw_dimension']);active=np.ones(len(st['keep']),bool);active[st['zero_design_positions']]=False
    weights[np.asarray(st['keep'])[active]]=beta[active]/np.asarray(st['scale'])[active]
    aliases=pd.read_parquet(folder/'aliases.parquet');states=pd.read_parquet(folder/'states.parquet')
    if states.duplicated(['group','state_id']).any():raise AssertionError('Conditional physical state double counted')
    if not set(zip(aliases.group,aliases.state_id)).issubset(set(zip(states.group,states.state_id))):raise AssertionError('Conditional alias without accounted state')
    with (folder/'complete_input_ledgers.pkl').open('rb') as h:ledgers=pickle.load(h)
    groups={g['composition']:g for g in st['groups']};observed=0;unavailable=0
    for r in states.to_dict('records'):
        if r['status']!='observed':
            if r['status']!='fixed_opportunity_bound_exceeded':raise AssertionError('Unexpected unavailable input state')
            unavailable+=1;continue
        count=np.asarray(r['count_numerators'],float)/r['count_denominator']
        if np.any(count<0) or not np.array_equal(count,np.asarray(r['counts_after'])):raise AssertionError('Conditional exact rational count identity differs')
        raw=raw0.copy()
        if r['group']=='AP':
            p=len(st['exact_keys']);den=np.array([summary['opportunities'][(int(k)>>60)-4] for k in st['exact_keys']])
            if np.any(count>den):raise AssertionError('Conditional AP opportunity bound exceeded')
            raw[:p]=np.log1p(count/summary['area_mm2']);raw[p:2*p]=np.sqrt(np.divide(count,den,out=np.zeros_like(count),where=den>0))
        else:
            g=groups[r['group']];total=count.sum();amount=math.log1p(total/summary['area_mm2']);prob=count/total if total else np.asarray(g['pi'])
            raw[g['a_col']]=amount;raw[g['x_cols']]=amount*((prob-g['pi'])@g['H'])
        delta=(raw-raw0)*weights;eta=float(delta.sum());base=float(baseline['survival'][0,-1])
        if base in (0.,1.) or eta==0.:survival=base
        else:
            v=math.log(-math.log(base))+eta;survival=0. if v>math.log(np.finfo(float).max) else math.exp(-math.exp(v))
        risk=1-survival;ledger=ledgers[r['group']+'|'+r['state_id']]
        if not np.allclose(raw,ledger['raw_after'],atol=1e-12,rtol=1e-12) or not np.allclose(delta,ledger['coordinate_delta_eta'],atol=1e-12,rtol=1e-12):raise AssertionError('Conditional raw coordinate/ledger mismatch')
        if not np.allclose([eta,risk,risk-baseline['risk730'][0]],[r['delta_eta'],r['risk730'],r['delta_risk730']],atol=1e-11,rtol=1e-10):raise AssertionError('Independent conditional prediction mismatch')
        observed+=1
    return dict(passed=True,observed_states=observed,prespecified_unavailable_states=unavailable,aliases=len(aliases),production_transform_or_anchor_used=False)
