"""Frozen V1.13 covariates: maximum cardinality, then minimum scientific cost."""
from g1_lock import OPS, c02_role, memberships, edge_features
from common import *
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_bipartite_matching

FLAGS=dict(zip(OPS,['M_C02','M_PCP','M_PCC','M_PPP']))
TIERS={'R0_strict':.25,'R05_diagnostic':.5,'R1_context':None}
SCALAR_FLIP=[3,4,5,0,1,2,6,7]

def decode_catalog(df):
    out=df.to_dict('records')
    for r in out:
        for k in ['states','relation_set','scalars','vectors','empty','areas','coobserved_windows','window_relations']:
            if isinstance(r.get(k),str):r[k]=json.loads(r[k])
        for k in ['scalars','vectors','empty','areas']:r[k]=np.asarray(r[k])
    return out

def serialize_catalog(rows):
    out=[]
    for r in rows:
        c=dict(r)
        for k in ['states','relation_set','scalars','vectors','empty','areas','coobserved_windows','window_relations']:
            c[k]=json.dumps(clean(c[k]),separators=(',',':'))
        out.append(c)
    return pd.DataFrame(out)

def pair_details(m,l,sd,flip):
    ix=SCALAR_FLIP if flip else list(range(8));vi=[2,3,0,1] if flip else list(range(4));ai=[1,0] if flip else [0,1]
    diff=m['scalars']-l['scalars'][ix]
    z=diff/np.where(sd<=1e-15,1.,sd)
    tv=.5*abs(m['vectors']-l['vectors'][vi]).sum(1)
    return dict(scalar_signed_difference=clean(diff),standardized_scalar_signed_difference=clean(z),
        neighborhood_TV=clean(tv),neighborhood_proportion_difference=clean(m['vectors']-l['vectors'][vi]),
        endpoint_relative_area_difference=clean(abs(m['areas']-l['areas'][ai])/m['areas']))

def solve(candidates,op,sd,tier):
    flag=FLAGS[op];operator='C_to_P' if op==OPS[0] else 'P_to_none'
    M=sorted([c for c in candidates if c[flag]],key=lambda c:(c['a'],c['b']))
    L=sorted([c for c in candidates if c['operator']==operator and
        (not c['M_C02'] if op==OPS[0] else not any(c[k] for k in ['M_PCP','M_PCC','M_PPP']))],key=lambda c:(c['a'],c['b']))
    n,m=len(M),len(L);best=np.full((n,m),np.inf);flips=np.zeros((n,m),bool)
    if n and m:
        ms=np.array([c['scalars'] for c in M]);ls=np.array([c['scalars'] for c in L])
        ma=np.array([c['areas'] for c in M]);la=np.array([c['areas'] for c in L])
        mv=np.array([c['vectors'] for c in M]);lv=np.array([c['vectors'] for c in L])
        me=np.array([c['empty'] for c in M]);le=np.array([c['empty'] for c in L])
        rel=np.array([[tuple(x['relation_set'])==tuple(y['relation_set']) for y in L] for x in M])
        for flip in ([False,True] if operator=='P_to_none' else [False]):
            ix=SCALAR_FLIP if flip else list(range(8));vi=[2,3,0,1] if flip else list(range(4));ai=[1,0] if flip else [0,1]
            diff=abs(ms[:,None,:]-ls[None,:,ix]);zero=sd<=1e-15
            ok=rel & np.all(np.where(zero,diff<=1e-14,diff<=.5*sd+1e-14),axis=2)
            ok &= np.all(abs(ma[:,None,:]-la[None,:,ai])/ma[:,None,:]<=.1+1e-14,axis=2)
            ok &= np.all(me[:,None,:]==le[None,:,vi],axis=2)
            tv=.5*abs(mv[:,None,:,:]-lv[None,:,vi,:]).sum(3)
            if TIERS[tier] is not None:ok &= np.all(tv<=TIERS[tier]+1e-14,axis=2)
            cost=np.sum((diff/np.where(zero,1.,sd))**2,axis=2)+np.sum(tv**2,axis=2)
            update=ok & (cost<best);best[update]=cost[update];flips[update]=flip
    eligible=np.isfinite(best)
    # Losing one real pair costs more than all possible scientific cost differences.
    penalty=(n+1)*(float(best[eligible].max(initial=0))+1.)
    assignment=np.full((n,m+n),(n+m+2)*penalty)
    if m:assignment[:,:m]=np.where(eligible,best,(n+m+2)*penalty)
    if n:assignment[np.arange(n),m+np.arange(n)]=penalty
    aa,bb=linear_sum_assignment(assignment);pairs=[];balance=[]
    for i,j in zip(aa,bb):
        if j>=m or not eligible[i,j]:continue
        a,b=M[i],L[j];flip=bool(flips[i,j]);details=pair_details(a,b,sd,flip)
        row=dict(patient_id=a['patient_id'],slide=a['slide'],operation_id=op,tier=tier,
            M_a=int(a['a']),M_b=int(a['b']),L_a=int(b['a']),L_b=int(b['b']),endpoint_flip=flip,
            cost=float(best[i,j]),max_standardized_scalar_difference=float(max(abs(np.asarray(details['standardized_scalar_signed_difference'])),default=0)),
            max_neighborhood_TV=max(details['neighborhood_TV']),relation_set=json.dumps(a['relation_set']))
        pairs.append(row)
        balance.append(dict(row,**{k:json.dumps(v,separators=(',',':')) for k,v in details.items()}))
    cardinality=int((maximum_bipartite_matching(csr_matrix(eligible),perm_type='column')>=0).sum()) if n and m else 0
    assert len(pairs)==cardinality,(op,tier,len(pairs),cardinality)
    assert len({(p['L_a'],p['L_b']) for p in pairs})==len(pairs)
    cap=dict(operation_id=op,tier=tier,target_unique_edges=n,control_candidates=m,
        eligible_pair_links=int(eligible.sum()),maximum_matching_count=len(pairs),
        independent_unweighted_cardinality=cardinality,unmatched_penalty=penalty,
        feasible_k1=len(pairs)>=1,feasible_k2=len(pairs)>=2,feasible_k4=len(pairs)>=4)
    return pairs,balance,cap,M
