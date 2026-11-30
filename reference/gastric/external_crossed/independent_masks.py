"""Independent frozen-mask construction and identity/transition audits."""
from common import *

def check_patient(pid,aliases=None):
    c=next(r for r in CASES if r['patient_id']==pid);data=arrays(c['runner_up_path']);original=data['labels'];runner=data['runner_up'];pixels=data['pixels'];ids=data['patch_ids']
    rank=np.argsort(data['squared_distances'],axis=1,kind='stable');assert np.array_equal(rank[:,0],original) and np.array_equal(rank[:,1],runner)
    total=sum(int(p) for s,p in zip(original,pixels) if s==2);assert total==c['original_S02_pixels']
    old=[r for r in rows(RUN/'plan/EXISTING_ALIASES.tsv') if r['patient_id']==pid];new=[r for r in rows(RUN/'plan/PLANNED_ALIASES.tsv') if r['patient_id']==pid]
    om={(x['arm'],x['seed'],x['q']):x for x in old};oldhash={ah(original):'original'}
    for x in old:
        if x['source_state_id']=='original':continue
        oz=arrays(x['source_labels_path']);oldhash[ah(oz['edited'])]=x['source_state_id']
    groups=defaultdict(set);trans=[];nonzero=0
    for r in new:
        prev=om[({'W19':'W','Mnext':'M19'}[r['arm']],r['seed'],r['q'])]
        selected=[]
        if prev['source_state_id']!='original':
            z=arrays(prev['source_labels_path']);assert np.array_equal(z['original'],original) and np.array_equal(z['patch_ids'],ids) and np.array_equal(z['pixels'],pixels)
            selected=[i for i,(a,b) in enumerate(zip(original,z['edited'])) if a!=b]
        assert all(int(original[i])==2 for i in selected)
        expected=np.array(original,copy=True)
        for i in selected:expected[i]=19 if r['arm']=='W19' else runner[i]
        changed=sum(int(pixels[i]) for i in selected);assert changed==r['changed_pixels'] and changed/total==r['actual_fraction_S02']
        assert np.array_equal(expected!=original,np.isin(np.arange(len(original)),selected))
        assert ah(expected)==r['expected_labels_hash']
        identity=dict(patient_id=pid,wsi_id=c['wsi_id'],original_labels_hash=ah(original),patch_ids_hash=ah(ids),pixels_hash=ah(pixels),geometry_sha256=c['geometry_sha256'],original_graph_hash=c['original_graph_hash'],edited_labels_hash=ah(expected))
        key=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert key==r['candidate_key']
        reuse=oldhash.get(ah(expected),'');assert reuse==r['reuse_state_id']
        sid=reuse or pid+'_X_'+key[:24];assert sid==r['candidate_state_id'];groups[(pid,key)].add(sid)
        if selected:nonzero+=1
        matrix=Counter()
        for i in selected:matrix[(int(original[i]),int(expected[i]))]+=int(pixels[i])
        for (a,b),n in sorted(matrix.items()):trans.append(dict(patient_id=pid,state_id=sid,arm=r['arm'],seed=r['seed'],q=r['q'],original_state=a,edited_state=b,pixels=n))
        if aliases is not None:
            observed=next(a for a in aliases if a['patient_id']==pid and (a['arm'],a['seed'],a['q'])==(r['arm'],r['seed'],r['q']));assert observed['state_id']==sid
            if sid!='original':
                z=arrays(observed['labels_path']);assert np.array_equal(z['edited'],expected) and np.array_equal(z['original'],original) and np.array_equal(z['patch_ids'],ids) and np.array_equal(z['pixels'],pixels)
    assert all(len(x)==1 for x in groups.values())
    return dict(passed=True,patient_id=pid,candidate_aliases=len(new),nonzero_aliases=nonzero,new_unique_states=len({r['candidate_key'] for r in new if r['reuse_kind']=='new_unique_label_state'}),runner_up_all20_exact=True,all_mask_area_identity_and_dedup_exact=True),trans
