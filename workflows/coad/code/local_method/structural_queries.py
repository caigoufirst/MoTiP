"""Local-state A/L/T factors, physical edge queries and four-state witnesses."""
from .runtime import *
single_threads()
from collections import defaultdict,Counter
import hashlib
import itertools
import numpy as np
import pandas as pd
from .motif_core import decode_type
from .query_design import hash_order

TYPES=('PCP','PCC','PPP','0CP','0CC','0PP')


def pattern(states,edges,source,recipient):
    if sorted(states)!=sorted([source,source,recipient]):return None
    ss=[i for i,s in enumerate(states) if s==source];c=states.index(recipient)
    rr=dict(zip(itertools.combinations(range(3),2),edges));get=lambda a,b:rr[tuple(sorted((a,b)))]
    ab=get(*ss);sides=sorted((get(ss[0],c),get(ss[1],c)))
    return {(2,1,2):'PCP',(2,1,1):'PCC',(2,2,2):'PPP',(0,1,2):'0CP',(0,1,1):'0CC',(0,2,2):'0PP'}.get((ab,*sides))


def window_edges(root):
    root=Path(root)
    for p in sorted((root/'windows/chunks').glob('*_edges.parquet')):
        for row in pd.read_parquet(p).itertuples(index=False):yield int(row.window),int(row.a),int(row.b),'0CP'.index(row.relation)


def factors(root,summary,source,recipient):
    root=Path(root);frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet')
    states=dict(zip(frame.region_id.astype(int),frame.final_global_state.astype(int)))
    pairs={(a,b) for _,a,b,code in window_edges(root) if code==2 and states[a]==states[b]==source}
    counts={t:0 for t in TYPES}
    for key,value in summary['type_counts'].items():
        view,ss,ee=decode_type(int(key))
        if view!='U' or len(ss)!=3:continue
        name=pattern(ss,ee,source,recipient)
        if name:counts[name]+=int(value)
    pixels=frame.effective_support_pixels.to_numpy(np.int64);labels=frame.final_global_state.to_numpy(int)
    return dict(A=float(pixels[labels==source].sum()/pixels.sum()),L=len(pairs)/(pixels.sum()*.25/1e6),
                T=(counts['PCP']-counts['PCC'])/(1+sum(counts.values())),counts=counts,unique_source_P_pairs=len(pairs),
                area_mm2=float(pixels.sum()*.25/1e6),source_state=int(source),recipient_state=int(recipient))


def relation_candidates(root,source,recipient):
    root=Path(root);frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet')
    states=dict(zip(frame.region_id.astype(int),frame.final_global_state.astype(int)));out={t:set() for t in TYPES[:3]};witnesses={t:[] for t in TYPES[:3]}
    support={int(p):hashlib.sha256('\n'.join(sorted(f.patch_id.astype(str))).encode()).hexdigest() for p,f in frame.groupby('region_id')}
    for r in pd.read_parquet(root/'measurement/loci.parquet').itertuples():
        if r.view!=2 or r.c<0:continue
        ns=[int(r.a),int(r.b),int(r.c)];ss=[states[p] for p in ns];code=int(r.relation_code);ee=[code%3,code//3%3,code//9%3]
        name=pattern(ss,ee,source,recipient)
        if name not in out:continue
        a,b=sorted((p for p in ns if states[p]==source),key=lambda p:(support[p],p));c=next(p for p in ns if states[p]==recipient)
        edge=tuple(sorted((a,b)));out[name].add(edge)
        witnesses[name].append(dict(a=a,b=b,c=c,edge=edge,locus_id=int(r.locus_id),windows=sorted(map(int,r.window_ordinals)),
                                    support_ids=[support[a],support[b],support[c]]))
    return out,witnesses


def relation_plan(root,source,recipient,patient_id,wsi_id):
    candidates,witnesses=relation_candidates(root,source,recipient);queries=[]
    for index,name in enumerate(TYPES[:3]):
        oid='G_TRI_'+name+'_OPEN';pool=candidates[name]
        pair=min(pool,key=lambda p:hash_order('V1.21','edge',oid,patient_id,wsi_id,*p)) if pool else None
        queries.append(dict(query_slot=index+3,operation=oid,status='available' if pair else 'original_background_absent',
                            edges=[list(pair)] if pair else [],operations=[dict(a=pair[0],b=pair[1],before=2,after=0)] if pair else []))
    pcc=queries[1];same=None
    if witnesses['PCC']:
        preferred=tuple(pcc['edges'][0]) if pcc['edges'] else None
        eligible=[w for w in witnesses['PCC'] if w['edge']==preferred] or witnesses['PCC']
        chosen=min(eligible,key=lambda w:(tuple(w['support_ids']),tuple(w['windows']),w['locus_id']))
        a,b,c=chosen['a'],chosen['b'],chosen['c']
        same=dict(**chosen,witness_window=chosen['windows'][0],shares_identification_PCC_edge=chosen['edge']==preferred,
                  X=[dict(a=min(a,b),b=max(a,b),before=2,after=0)],Z=[dict(a=min(b,c),b=max(b,c),before=1,after=2)],
                  expected_patterns={'00':'PCC','10':'0CC','01':'PCP','11':'0CP'},selection_uses_response=False,
                  symmetry='ascending SHA256 of sorted original parent patch support identities')
    return dict(patient_id=patient_id,wsi_id=wsi_id,queries=queries,four_state=same,no_response_used=True)


def factor_scale(training_factors,training_ids):
    x=np.array([[r[k] for k in ('A','L','T')] for r in training_factors],float)
    if x.shape!=(len(training_ids),3) or len(set(training_ids))!=len(training_ids) or not np.isfinite(x).all():raise ValueError('Invalid training factor calibration ledger')
    iqr=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0);sd=x.std(0);scale=np.where(iqr>0,iqr,sd)
    return dict(training_patient_ids=list(training_ids),factors=[dict(factor=k,scale=float(v),iqr=float(q),sd=float(s),estimable=bool(v>0),method='patient_equal_IQR' if q>0 else 'population_SD') for k,v,q,s in zip(('A','L','T'),scale,iqr,sd)],
                all_estimable=bool(np.all(scale>0)),outer_test_used=False)
