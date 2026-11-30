"""Exact coefficient accounting on the full retained raw input coordinates."""
import numpy as np
from modeling import bank_raw,bank_raw_coefficients,ap_raw
from scopes import stack

def coefficients(model):
    base=model['backbone'];tissue=base['tissue'];mult=1. if base['kind']=='T' else float(base['coef'][0])/base['generator_scale']
    banks=[];cursor=0
    for st,keep in zip(tissue['states'],tissue['keeps']):
        n=len(keep);coef,intercept=bank_raw_coefficients(st,keep,tissue['coef'][cursor:cursor+n]*mult);cursor+=n
        banks.append(dict(name=st['kind'],state=st,coefficients=coef,intercept=intercept))
    st=model['state'];coef=np.zeros(st['raw_dimension']);values=model['coef'].copy()/st['scale'];values[st['zero_design_positions']]=0;coef[st['keep']]=values
    primary=model['discovery']['triangles']['primary'];target=np.zeros(st['raw_dimension'],bool);amount=np.zeros_like(target)
    for group in st['groups']:
        if primary and tuple(group['composition'])==tuple(primary['composition']):
            target[group['a_col']]=True;target[group['x_cols']]=True;amount[group['a_col']]=True
    return dict(banks=banks,AP_coefficients=coef,AP_target=target,AP_target_amount=amount,clinical_fixed=True)

def account(model,baseline,edited,delta_eta,tolerance=1e-10):
    st=coefficients(model);arrays={};rows=[];components={}
    for bank in st['banks']:
        name=bank['name'];raw=bank_raw(stack([baseline,edited]),bank['state']);delta=raw[1]-raw[0];contribution=delta*bank['coefficients']
        arrays[name+'_before']=raw[0];arrays[name+'_after']=raw[1];arrays[name+'_coef']=bank['coefficients'];arrays[name+'_contribution']=contribution
        components['coarse_global' if name=='area' else 'coarse_local_and_flags']=float(contribution.sum())
    raw=ap_raw([baseline,edited],model['state']['ap_keys'],model['state']['groups']);delta=raw[1]-raw[0];contribution=delta*st['AP_coefficients']
    arrays.update(AP_before=raw[0],AP_after=raw[1],AP_coef=st['AP_coefficients'],AP_contribution=contribution,AP_target=st['AP_target'],AP_target_amount=st['AP_target_amount'])
    components.update(target_amount=float(contribution[st['AP_target_amount']].sum()),
        target_allocation=float(contribution[st['AP_target']&~st['AP_target_amount']].sum()),other_AP_and_compositions=float(contribution[~st['AP_target']].sum()),clinical=0.)
    total=sum(components.values());error=float(total-delta_eta)
    if not np.isclose(total,delta_eta,atol=tolerance,rtol=tolerance):raise AssertionError(('complete_input_ledger',total,delta_eta,error))
    allcontrib=np.concatenate([v for k,v in arrays.items() if k.endswith('_contribution')]);gross=float(abs(allcontrib).sum())
    return arrays,dict(components=components,delta_eta=float(delta_eta),ledger_eta=total,error=error,gross_absolute_contribution=gross,
        cancellation_fraction=1-abs(total)/gross if gross else 0.,all_coordinates_retained=True,risk_additive=False)

def symmetric_amount_allocation(model,before,after,group):
    """Exact two-factor midpoint decomposition A*(p-pi) for conditional probes."""
    from algorithms.triangle_primitives import encode_group
    N=np.array([[m['type_counts'].get(k,0.) for k in group['numeric_keys']] for m in [before,after]])
    D=np.array([m['D_area_mm2'] for m in [before,after]]);A,p,X=encode_group(N,D,group)
    b=coefficients(model)['AP_coefficients'];allocation_weights=group['H']@b[group['x_cols']]
    amount=(A[1]-A[0])*(b[group['a_col']]+np.dot((p[1]+p[0])/2-group['pi'],allocation_weights))
    allocation=(A[1]+A[0])/2*np.dot(p[1]-p[0],allocation_weights)
    direct=(A[1]-A[0])*b[group['a_col']]+np.dot(X[1]-X[0],b[group['x_cols']])
    assert np.isclose(amount+allocation,direct,atol=1e-10,rtol=1e-10)
    return dict(amount=float(amount),allocation=float(allocation),direct=float(direct),error=float(amount+allocation-direct))
