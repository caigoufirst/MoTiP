"""Original training-only motif discovery with scope-local states and IDs."""
from collections import Counter
import hashlib,itertools,json
import numpy as np
from scipy.sparse import csr_matrix
from algorithms.ap_discovery_primitives import select_pattern_ids,inventory
from algorithms.motif_primitives import decode_type
from modeling import bank_raw,bank_raw_coefficients
from graphs import schema

def seed_for(*parts,seed=20261008):
    return int.from_bytes(hashlib.sha256(json.dumps([seed,*parts],sort_keys=True).encode()).digest()[:4],'little')

def ap_candidates(measurements,training_ids,sources):
    """Top <=9 stable graphlets; exact original 100 bootstrap / source-removal gate."""
    # Every original/bootstrap/source-removal selector needs >=10 distinct
    # patients and >=3 TSS. Prune only types that can never satisfy either gate.
    holders=Counter();key_sources={}
    for f,site in zip(measurements,sources):
        holders.update(f['AP_window_counts'].keys())
        for key in f['AP_window_counts']:key_sources.setdefault(key,set()).add(site)
    keys=np.array(sorted(k for k,n in holders.items() if n>=10 and len(key_sources[k])>=3),np.uint64)
    if not len(keys):return dict(keys=[],reason='no_training_graphlets',training_ids=list(training_ids))
    lookup={int(k):i for i,k in enumerate(keys)};rr=[];cc=[];vv=[]
    for i,f in enumerate(measurements):
        for k,n in f['AP_window_counts'].items():
            if k in lookup:rr.append(i);cc.append(lookup[k]);vv.append(n)
    windows=csr_matrix((vv,(rr,cc)),shape=(len(measurements),len(keys)),dtype=float)
    metadata=[]
    for key in keys:
        triples=[v for v in inventory(key) if v>=2300000];metadata.append((len(triples)<<8)|len(set(triples)))
    metadata=np.array(metadata,np.uint16);sites=np.asarray(sources);nw=np.array([f['AP_nwindows'] for f in measurements],float)
    assert (nw>0).all()
    ones=np.ones(len(measurements));initial,rate,support=select_pattern_ids(keys,metadata,windows,nw,sites,ones)
    hits=np.zeros(len(initial),int);source_hits=hits.copy();seed=seed_for('nine_R9',list(training_ids));rng=np.random.default_rng(seed)
    strata=[np.flatnonzero(sites==s) for s in np.unique(sites)]
    for _ in range(100):
        count=np.zeros(len(measurements))
        for ids in strata:count+=np.bincount(rng.choice(ids,len(ids),replace=True),minlength=len(measurements))
        picked,_,_=select_pattern_ids(keys,metadata,windows,nw,sites,count);hits+=np.isin(initial,picked)
    for ids in strata:
        count=ones.copy();count[ids]=0;picked,_,_=select_pattern_ids(keys,metadata,windows,nw,sites,count);source_hits+=np.isin(initial,picked)
    stable=initial[(hits>=80)&(source_hits==len(strata))]
    stable=stable[np.lexsort((keys[stable],-support[stable],-rate[stable]))][:9]
    return dict(keys=list(map(int,keys[stable])),training_ids=list(training_ids),seed=seed,initial_keys=list(map(int,keys[initial])),
        initial_rates=rate[initial],initial_support=support[initial],bootstrap_hits=hits,source_removal_hits=source_hits,source_removals=len(strata),
        source_meaning='TCGA tissue source site code; not a verified independent hospital',outcome_used=False)

def context_type(numeric,source,recipient):
    view,states,edges=decode_type(int(numeric))
    if view!='U' or len(states)!=3 or Counter(states)!=Counter([source,source,recipient]):return None
    pairs=[(0,1),(0,2),(1,2)];same=next(i for i,(a,b) in enumerate(pairs) if states[a]==states[b]);others=sorted(e for i,e in enumerate(edges) if i!=same)
    if edges[same] not in [0,2] or others not in [[1,1],[1,2],[2,2]]:return None
    return ('P' if edges[same]==2 else '0')+{(1,1):'CC',(1,2):'CP',(2,2):'PP'}[tuple(others)]

def triangle_candidates(features,measurements,tissue_model,tissue_multiplier,training_ids,sources):
    """N2/Dglobal1/Djoint1/H1 shortlist from CT coarse contributions only."""
    ds=schema();n=len(training_ids);coefs={};raws={};cursor=0
    for st,keep in zip(tissue_model['states'],tissue_model['keeps']):
        count=len(keep);b,_=bank_raw_coefficients(st,keep,tissue_model['coef'][cursor:cursor+count]*tissue_multiplier);cursor+=count
        coefs[st['kind']]=b;raws[st['kind']]=bank_raw(features,st)
    weight=np.zeros((3,ds.nf));values=np.zeros((3,n,ds.nf))
    for st in tissue_model['states']:
        ids=st['ids'];name=st['kind'];b=coefs[name];x=raws[name]
        if name=='area':weight[0,ids]=b;values[0][:,ids]=x
        else:
            k=len(ids);weight[1,ids]=b[:k];weight[2,ids]=b[k:2*k]
            values[1][:,ids]=x[:,:k];values[2][:,ids]=x[:,k:2*k]
    pos=np.array([i for i,k in enumerate(ds.keys) if k[0]==8],int)
    comps=sorted({tuple(sorted(ds.keys[i][1:])) for i in pos});lookup={k:i for i,k in enumerate(comps)}
    group=np.array([lookup[tuple(sorted(ds.keys[i][1:]))] for i in pos]);m=len(comps)
    x=values[:,:,pos];w=weight[:,pos];den=features['den'][:,ds.cg[pos]]
    foot=np.where(den>0,-x[0]*w[0],0.)
    ref=-(x-x.mean(1)[:,None,:])*w[:,None,:]
    factor=1-np.sqrt(.5)
    def sumgroup(v):
        out=np.zeros((n,m))
        for j in range(n):out[j]=np.bincount(group,weights=v[j],minlength=m)
        return out
    net=factor*sumgroup(foot);gross=factor*sumgroup(abs(foot))
    joint=.5*sumgroup(ref.sum(0));jointgross=.5*sumgroup(abs(ref).sum(0))
    present=np.array([[any(f['area'][pos[group==j]]>0) for j in range(m)] for f in measurements],bool)
    holders=present.sum(0);sites=np.asarray(sources);ns=np.array([len(set(sites[present[:,j]])) for j in range(m)])
    effective=np.bincount(group,weights=(abs(w[0])>1e-12),minlength=m)
    effectivejoint=np.bincount(group,weights=(abs(w)>1e-12).sum(0),minlength=m)
    R=abs(net).mean(0);G=gross.mean(0);GJ=jointgross.mean(0)
    eligible=(holders>=20)&(ns>=3)&(effective>0);eligible_joint=(holders>=20)&(ns>=3)&(effectivejoint>0)
    def rank(score,mask):return sorted(np.flatnonzero(mask&(score>1e-12)),key=lambda j:(-score[j],comps[j]))
    queues={'N':rank(R,eligible)[:10],'D_global':rank(G,eligible)[:10],'D_joint':rank(GJ,eligible_joint)[:10]}
    used=set();selected=[]
    def select(queue,count,route):
        for j in queue:
            if j in used:continue
            selected.append(dict(composition=comps[j],route=route,R=float(R[j]),G=float(G[j]),G_joint=float(GJ[j]),holders=int(holders[j]),sources=int(ns[j])))
            used.add(j);count-=1
            if not count:break
    select(queues['N'],2,'N');select(queues['D_global'],1,'D_global');select(queues['D_joint'],1,'D_joint')
    shared=[]
    for size in [1,2]:
        for states in itertools.combinations_with_replacement(range(20),size):
            req=Counter(states);members=[j for j,ss in enumerate(comps) if not req-Counter(ss)]
            pr=present[:,members].any(1);score=float(abs(net[:,members].sum(1)).mean())
            if pr.sum()>=20 and len(set(sites[pr]))>=3 and effective[members].sum()>0 and score>1e-12:
                shared.append(dict(states=states,size=size,score=score,members=members))
    hs=sorted([r for r in shared if r['size']==1],key=lambda r:(-r['score'],r['states']))[:3]
    hp=sorted([r for r in shared if r['size']==2],key=lambda r:(-r['score'],r['states']))[:3]
    for group_record in [r for z in itertools.zip_longest(hs,hp) for r in z if r is not None]:
        queue=rank(G,eligible&np.isin(np.arange(m),group_record['members']));before=len(selected);select(queue,1,'H')
        if len(selected)>before:selected[-1]['shared_states']=group_record['states'];break
    # Reserve the primary seat from the full training-operable candidate pool;
    # an unrestricted five-composition shortlist must not gate the main task.
    from target_selection import reserve_primary
    original_selected=list(selected)
    primary,selected,primary_selection=reserve_primary(comps,G,eligible,measurements,sources,original_selected,training_ids)
    for candidate in selected:
        j=lookup[tuple(candidate['composition'])]
        candidate.update(R=float(R[j]),G=float(G[j]),G_joint=float(GJ[j]),holders=int(holders[j]),sources=int(ns[j]))
    return dict(training_ids=list(training_ids),selected=selected,primary=primary,
        primary_status='available' if primary else 'no_training_operable_candidate',
        primary_selection=primary_selection,original_unrestricted_shortlist=original_selected,
        queues={k:[dict(composition=comps[j],R=float(R[j]),G=float(G[j]),G_joint=float(GJ[j])) for j in v] for k,v in queues.items()},
        all_composition_scores=[dict(composition=comps[j],R=float(R[j]),G=float(G[j]),G_joint=float(GJ[j]),holders=int(holders[j]),sources=int(ns[j]),effective=int(effective[j]),effective_joint=int(effectivejoint[j])) for j in range(m)],
        selection_model='training_CT_backbone',eligible_holder_minimum=20,eligible_TSS_minimum=3,heldout_used=False)
