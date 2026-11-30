"""Complete relation-only graph intervention and actual inverse restoration.

Geometric support and parent identities stay fixed. These are registered
relation diagnostics, not a claim that a new spatial geometry was realized.
Every modified relation is saved with its original window identity/value.
"""
from .runtime import *
single_threads()
import numpy as np
import pandas as pd
from .motif_core import iter_numeric_window,_window_locus_components


def rewrite_windows(task,source,destination,operations,*,exact_window_operations=False):
    source=Path(source);out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    r=read(source/'COMPLETE.json')
    if not reusable(source/'COMPLETE.json',r['input']):raise ValueError('Invalid original complete graph')
    ops=[dict(op) for op in operations]
    for op in ops:
        op['a'],op['b']=sorted((int(op['a']),int(op['b'])))
        if op['a']==op['b'] or op['before'] not in (0,1,2) or op['after'] not in (0,1,2) or op['before']==op['after']:raise ValueError('Illegal relation operation')
    keys=[(op.get('window') if exact_window_operations else None,op['a'],op['b']) for op in ops]
    if len(set(keys))!=len(keys):raise ValueError('Overlapping relation operations must be applied in separately validated order')
    identity=dict(source_receipt=artifact(source/'COMPLETE.json'),parent_receipt=artifact(Path(task['parent_region_dir'])/'COMPLETE.json'),
                  operations=ops,exact_window_operations=bool(exact_window_operations),code_sha256=sha(__file__))
    rp=out/'COMPLETE.json'
    if reusable(rp,identity):return read(rp)
    if rp.exists():raise ValueError('Committed relation state differs')
    chunks=out/'chunks';chunks.mkdir(exist_ok=True);obs_paths=[];applied=[]
    ww=pd.read_parquet(Path(task['parent_region_dir'])/'windows.parquet').to_dict('records')
    for original in sorted((source/'chunks').glob('*.json')):
        cr=read(original)
        if not reusable(original,cr['input']):raise ValueError('Invalid original graph chunk')
        cp=chunks/original.name;ip=dict(identity,original_chunk=artifact(original),start=cr['input']['start'],stop=cr['input']['stop'])
        if not reusable(cp,ip):
            if cp.exists():raise ValueError('Committed relation chunk failed validation')
            stem=str(original.with_suffix(''));nodes=pd.read_parquet(stem+'_nodes.parquet');edges=pd.read_parquet(stem+'_edges.parquet')
            nn={int(w):dict(zip(f.parent.astype(int),f.state.astype(int))) for w,f in nodes.groupby('window')}
            ee={int(w):{(int(e.a),int(e.b)):'0CP'.index(e.relation) for e in f.itertuples()} for w,f in edges.groupby('window')}
            observations=[];changed=[];edited_edges=[]
            for wi in range(ip['start'],ip['stop']):
                present=nn.get(wi,{});relations=ee.get(wi,{}).copy()
                for op in ops:
                    if exact_window_operations and int(op['window'])!=wi:continue
                    a,b=op['a'],op['b']
                    if a not in present or b not in present:
                        if exact_window_operations:raise ValueError('Restore refers to missing original nodes')
                        continue
                    before=relations.get((a,b),0)
                    if before!=op['before']:
                        if exact_window_operations:raise ValueError('Inverse operation original value mismatch')
                        continue
                    if op['after']==0:relations.pop((a,b),None)
                    else:relations[a,b]=int(op['after'])
                    changed.append(dict(window=wi,a=a,b=b,before=before,after=int(op['after'])))
                typed={k:'0CP'[v] for k,v in relations.items() if v}
                observations.extend(iter_numeric_window(present,typed,wi))
                edited_edges.extend(dict(window=wi,a=a,b=b,relation=v) for (a,b),v in sorted(typed.items()))
            npth=chunks/(original.stem+'_nodes.parquet');ep=chunks/(original.stem+'_edges.parquet');opth=chunks/(original.stem+'.npy')
            nodes.to_parquet(npth,index=False);pd.DataFrame(edited_edges,columns=['window','a','b','relation']).to_parquet(ep,index=False)
            np.save(opth,np.concatenate(observations) if observations else np.empty((0,8),np.int64),allow_pickle=False)
            atomic_json(cp,dict(passed=True,input=ip,artifacts=[artifact(p) for p in (opth,npth,ep)],applied_operations=changed,at=now()))
        applied+=read(cp)['applied_operations'];obs_paths.append(cp.with_suffix('.npy'))
    if exact_window_operations and len(applied)!=len(ops):raise AssertionError('Not all registered inverse edits were applied')
    if not exact_window_operations:
        covered={(op['a'],op['b'],op['before'],op['after']) for op in applied}
        if any((op['a'],op['b'],op['before'],op['after']) not in covered for op in ops):raise ValueError('No matching original relation for registered operation')
    obs=np.concatenate([np.load(p) for p in obs_paths])
    if len(obs):ordered,labels,first,counts=_window_locus_components(obs,ww)
    else:ordered=obs;labels=np.empty(0,np.int32);first=counts=np.empty(0,np.int64)
    paths=[]
    for name,value in dict(observations=ordered,locus_labels=labels,locus_first_observation=first,locus_observation_counts=counts).items():
        p=out/(name+'.npy');np.save(p,value,allow_pickle=False);paths.append(p)
    manifest=out/'applied_operations.json';atomic_json(manifest,dict(operations=applied,source=artifact(source/'COMPLETE.json'),relation_diagnostic_not_geometric_realization=True))
    paths.append(manifest)
    result=dict(passed=True,input=identity,artifacts=[artifact(p) for p in paths],window_count=len(ww),observations=len(obs),physical_loci=len(first),
                applied_window_entries=len(applied),full_model_measurement_complete=False,at=now())
    atomic_json(rp,result);return result


def restore_windows(task,edited,destination):
    # Inverse records come from the actual edited state and are applied to it.
    ops=read(Path(edited)/'applied_operations.json')['operations']
    reverse=[dict(op,before=op['after'],after=op['before']) for op in ops]
    return rewrite_windows(task,edited,destination,reverse,exact_window_operations=True)
