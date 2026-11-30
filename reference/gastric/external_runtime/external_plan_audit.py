"""Independent original-only checks of roles, budgets, prefixes and all-window edits.

Re-expresses the original prepare_original / p5_validate contracts directly from
the persisted labels, loci and pair decisions. No model or edited graph call.
"""
from external_design import *

def validate(patient):
    plan=read(RUN/'datasets/design'/(patient+'.json'));root=RUN/'datasets/originals'/patient/'original'
    if isinstance(plan['C02_graph'],str):raise RuntimeError('C02 original extraction is not terminal')
    support=frame(read(RUN/'datasets/inputs'/patient/'explicit_manifest.json')['support_path'])
    pixels=support.effective_support_pixels.to_numpy(np.int64);ids=support.patch_id.to_numpy(str);xy=support[['global_grid_row','global_grid_column']].to_numpy(int)
    with np.load(root/'full_inputs.npz') as z:labels=z['patch_labels'].copy();pp=z['patch_parent'].copy();states=z['parent_states'].copy()
    keys=sorted({(int(p),int((c+1)//2),int((r+1)//2)) for p,(r,c) in zip(pp,xy)});bykey={k:i for i,k in enumerate(keys)};atompatch=defaultdict(list)
    for i,(p,(r,c)) in enumerate(zip(pp,xy)):atompatch[bykey[int(p),int((c+1)//2),int((r+1)//2)]].append(i)
    loci=frame(root/'loci.parquet');members=defaultdict(set);footprints={};count=0
    for row in loci[(loci.view==2)&(loci.type_numeric==2323216)].itertuples():
        ns=[int(row.a),int(row.b),int(row.c)];ss=states[ns];assert sorted(ss)==[2,2,19]
        code=int(row.relation_code);m=np.zeros((3,3),int)
        for (a,b),e in zip([(0,1),(0,2),(1,2)],[code%3,(code//3)%3,(code//9)%3]):m[a,b]=m[b,a]=e
        k19=int(np.flatnonzero(ss==19)[0]);role=[j for j in range(3) if ss[j]==2 and m[j,k19]==1];assert len(role)==1;p=ns[role[0]]
        units=sorted({i for atom in row.atoms for i in atompatch[int(atom)]});assert int(pixels[units].sum())==int(row.area_px)
        chosen=[i for i in units if pp[i]==p];assert chosen and np.all(labels[chosen]==2);members[p].update(chosen);footprints[int(row.locus_id)]=(p,chosen);count+=1
    saved=frame(RUN/'cache'/patient/'PCP_ROLE_FOOTPRINTS.parquet')
    assert len(saved)==count
    for row in saved.itertuples():assert footprints[int(row.locus_id)]==(int(row.parent),list(row.patch_indices))
    total=int(pixels[labels==2].sum());assert (total>0 and bool(members))==plan['AB_applicable']
    masks={m['mask_id']:m for m in plan['masks']};checked=0
    if plan['AB_applicable']:
        for seed in SEEDS:
            choices=[]
            for parent,units in members.items():
                candidates=[i for i in units if int(pixels[i])<=total//40]
                if candidates:choices.append((parent,min(candidates,key=lambda i:hash_order('V1.21','patch',seed,plan['wsi_id'],parent,ids[i]))))
            choices.sort(key=lambda z:hash_order('V1.21','parent',seed,plan['wsi_id'],z[0]));expected=[list(t) for t in choices]
            assert expected==next(o['parent_patch_sequence'] for o in plan['parent_orders'] if o['seed']==seed)
            cumulative=np.cumsum([int(pixels[i]) for parent,i in choices],dtype=np.int64)
            for a in [a for a in plan['tissue_aliases'] if a['method']=='M19' and a['seed']==seed]:
                q=Fraction(str(a['q']));budget=total*q.numerator//q.denominator;n=int(np.searchsorted(cumulative,budget,side='right'));chosen=[i for parent,i in choices[:n]];expect=labels.copy();expect[chosen]=19
                assert chosen==a['selected_patch_indices']
                if a['state_id']=='original':assert np.array_equal(expect,labels)
                else:
                    mask=masks[a['state_id']];assert sha(mask['labels_path'])==mask['labels_sha256']
                    with np.load(mask['labels_path']) as z:assert np.array_equal(z['edited'],expect)
                assert int(pixels[expect!=labels].sum())<=budget;checked+=1
        with np.load(RUN/'cache'/patient/'frozen_distances.npz') as z:d2=z['squared_distances'].copy();assert np.array_equal(z['labels'],labels)
        for a in [a for a in plan['tissue_aliases'] if a['method']=='W']:
            expect=full20_labels(d2,float.fromhex(a['h_hex']));q=Fraction(str(a['q']));assert int(pixels[expect!=labels].sum())*q.denominator<=total*q.numerator
            if a['state_id']=='original':assert np.array_equal(expect,labels)
            else:
                with np.load(masks[a['state_id']]['labels_path']) as z:assert np.array_equal(z['edited'],expect)
            assert int(pixels[expect!=labels].sum())==a['changed_pixels'];checked+=1
    else:assert not plan['tissue_aliases'] and not plan['identification_queries']
    pair=frame(root/'all_pair_decisions.parquet');pairmap={(int(w),int(a),int(b)):int(c) for w,a,b,c in pair[['window_ordinal','a','b','relation_code']].itertuples(index=False,name=None)};profiles=defaultdict(dict)
    for (w,a,b),c in pairmap.items():profiles[a,b][w]=c
    for mask in masks.values():
        if mask['kind']!='relation':continue
        ops=mask['operations'];group=defaultdict(list)
        for op in ops:
            w,a,b,before,after=map(int,[op[k] for k in ['window_ordinal','a','b','before','after']]);assert pairmap[w,a,b]==before;assert before==after or (before,after) in [(2,0),(1,2)];group[a,b].append(op)
        for edge,rows in group.items():assert len(rows)==len(profiles[edge]) and {int(r['window_ordinal']) for r in rows}==set(profiles[edge])
    feat=load(root/'features.pkl.gz');pair=plan['C02_C03_pair'];n02,n03=map(int,feat['AP_counts'][1:3]);assert (n02,n03)==(pair['N_C02'],pair['N_C03']);assert pair['k']==min(n02,n03)-min(n02,n03)//2
    receipt=dict(at=now(),passed=True,patient_id=patient,original_PCP_footprints=count,roles_match_original_preparation_contract=True,tissue_query_slots_checked=checked,all_physical_relations_cover_all_shared_windows=True,original_C02_C03_common_k_exact=True,scientific_nonzero_graphs=0,new_model_forwards=0)
    js(RUN/'datasets/design'/(patient+'_AUDIT.json'),receipt);return receipt

if __name__=='__main__':validate(sys.argv[1])
