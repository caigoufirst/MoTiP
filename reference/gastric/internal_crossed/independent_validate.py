"""K5 state audit. Does not import production graph, forward or statistics modules."""
from abl_utils import *
from repository import Repository
from independent_measure import inspect_state
from independent_forward import predict_single
from independent_geometry import audit_relations
from forward_audit import audited_call
from fractions import Fraction

def independent_masks(patient,source,rec,aliases):
    plan=read(H/'datasets/design'/(patient+'.json'));old=frame(H/'results/LOCKED_ALIASES.tsv')
    wold=old[old.patient_id.eq(patient)&old.arm.eq('W')].sort_values('q');distance=arrays(wold.distance_path.iloc[0])
    assert all(np.array_equal(distance[k],source[k]) for k in ['labels','pixels','patch_ids'])
    d=distance['squared_distances'];order=np.argsort(d,axis=1,kind='stable');runner=order[:,1]
    assert np.array_equal(order[:,0],source['labels']) and np.array_equal(runner,distance['runner_up'])
    total=sum(int(p) for p,s in zip(source['pixels'],source['labels']) if s==2)
    member=frame(H/'cache'/patient/'memberships.parquet');target=member[member.role_id.eq('PCP_C_S02')]
    expected={}
    for seed in PLAN['seeds']:
        choices=[]
        for parent,g in target.groupby('original_parent'):
            allowed=[int(i) for i in set(g.patch_index) if int(source['pixels'][int(i)])*40<=total]
            if not allowed:continue
            hashpatch=lambda i:hashlib.sha256(f'V1.21|patch|{seed}|{rec.wsi_id}|{int(parent)}|{source["patch_ids"][i]}'.encode()).hexdigest()
            choices.append((int(parent),min(allowed,key=hashpatch)))
        choices.sort(key=lambda v:hashlib.sha256(f'V1.21|parent|{seed}|{rec.wsi_id}|{v[0]}'.encode()).hexdigest())
        assert [list(x) for x in choices]==next(x for x in plan['parent_orders'] if x['seed']==seed)['parent_patch_sequence']
        cumulative=np.cumsum([int(source['pixels'][i]) for _,i in choices])
        for q in PLAN['q_budgets']:
            f=Fraction(str(q));budget=total*f.numerator//f.denominator;n=int(np.searchsorted(cumulative,budget,side='right'))
            selected=[i for _,i in choices[:n]]
            for arm in ['M19','Mnext']:
                labels=source['labels'].copy();labels[selected]=19 if arm=='M19' else runner[selected];expected[(arm,seed,q)]=labels
    # Whole W plateaux remain intact; full 20-way argmin is checked at the original selected boundary.
    cost=d-d.min(axis=1)[:,None];thresholds=defaultdict(int)
    for i in np.flatnonzero(source['labels']==2):
        gap=float(cost[i,int(runner[i])]);h=gap if runner[i]<2 else math.nextafter(gap,math.inf)
        if h==0:h=math.nextafter(0.,math.inf)
        thresholds[h]+=int(source['pixels'][i])
    plateaux=[(0.,0)];area=0
    for h,pix in sorted(thresholds.items()):area+=pix;plateaux.append((h,area))
    for q in PLAN['q_budgets']:
        f=Fraction(str(q));budget=total*f.numerator//f.denominator;pix,h=min([(a,h) for h,a in plateaux if a<=budget],key=lambda x:(-x[0],x[1]))
        a=wold[wold.q.eq(q)].iloc[0];assert h==float.fromhex(a.h_hex) and pix==a.changed_pixels
        shifted=cost.copy();shifted[:,2]+=h;w=np.argmin(shifted,axis=1).astype(np.int32)
        expected[('W',-1,q)]=w;w19=source['labels'].copy();w19[w!=source['labels']]=19;expected[('W19',-1,q)]=w19
    groups=defaultdict(list);newgroups=set();newaliases=0
    for a in aliases[aliases.patient_id.eq(patient)].itertuples():
        z=arrays(a.labels_path);labels=expected[(a.arm,a.seed,a.q)]
        assert np.array_equal(z['edited'],labels) and np.array_equal(z['original'],source['labels'])
        assert np.array_equal(z['patch_ids'],source['patch_ids']) and np.array_equal(z['pixels'],source['pixels'])
        changed=labels!=source['labels'];assert np.all(source['labels'][changed]==2)
        assert sum(int(v) for v in source['pixels'][changed])==a.changed_pixels
        assert a.changed_pixels/total==a.actual_area_fraction_S02 and ah(labels)==a.expected_edited_labels_hash
        groups[(patient,ah(labels))].append(a.state_id)
        if a.is_new_state:newgroups.add((patient,ah(labels)));newaliases+=1
    assert all(len(set(mids))==1 for mids in groups.values()),'state aliases failed independent deduplication'
    return dict(passed=True,logical_aliases=40,new_unique_states=len(newgroups),new_aliases=newaliases,original_runner_up_all20_exact=True,
      original_M_selection_exact=True,whole_W_platforms_exact=True,mask_area_alias_dedup_exact=True)

def case(patient):
    verify_lock();ds=Repository();rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());b=next(iter(ds.bundles.values()))
    source=arrays(H/'cache'/patient/'source_array_identity.npz');aliases=frame(OUT/'ALIAS_LOCK.tsv')
    maskaudit=independent_masks(patient,source,rec,aliases)
    task=read(rec.task_path);patch=frame(Path(task['prepared_dir'])/'valid_patch_support.parquet')
    assert np.array_equal(patch.patch_id.to_numpy(str),source['patch_ids'])
    contacts=frame(Path(task['prepared_dir'])/'actual_patch_contacts.parquet')[['patch_a','patch_b']].to_numpy(int)
    geom=read(RUN/'cache'/patient/'geometry_reuse.json');primitive=load(geom['source']);assert sha(geom['source'])==geom['sha256']
    stats=np.asarray(primitive[0],np.int64);rectangles=primitive[1];geometry=primitive[2];tm=read(OUT/'RAW_TRIANGLE_KEY_MAP.json')['keys'];boundary_cache={}
    zero=inspect_state(ds,RUN/'cache'/patient/'zero',source,patch,contacts,stats,tm)
    baseline=audited_call('independent_K5_baseline',patient,'baseline',predict_single,ds,b,zero['features'],int(rec.row_index),tm)
    z=arrays(RUN/'inputs/baseline_CT_CLOSURE_FULL111.npz');assert abs(baseline['eta']-z['eta'][int(rec.row_index)])<=1e-10
    assert abs(baseline['risk730']-(1-z['survival'][int(rec.row_index),-1]))<=1e-10
    baseline_geometry=audit_relations(RUN/'cache'/patient/'zero',patch,geometry,rectangles,boundary_cache)
    states=[];maxerrors=defaultdict(float)
    masks=[m for m in read(OUT/'MASK_LOCK.json')['new_unique_states'] if m['patient_id']==patient]
    for m in masks:
        mid=m['state_id'];folder=RUN/'datasets/states'/mid;receipt=verify_receipt(folder)
        # Recompute receipt feature hash without importing the production feature-hash function.
        features=load(folder/'features.pkl.gz');digestrows=[]
        for k,v in sorted(features.items()):digestrows.append((k,ah(v) if isinstance(v,np.ndarray) else sorted(v.items()) if isinstance(v,dict) else v))
        assert hashlib.sha256(repr(digestrows).encode()).hexdigest()==receipt['input_hash']
        s=inspect_state(ds,folder,source,patch,contacts,stats,tm)
        assert ah(s['labels'])==m['labels_hash'] and np.array_equal(s['labels'],arrays(m['labels_path'])['edited'])
        relations=audit_relations(folder,patch,geometry,rectangles,boundary_cache)
        pred=audited_call('independent_K5_new_state',patient,mid,predict_single,ds,b,s['features'],int(rec.row_index),tm)
        response=frame(folder/'responses.tsv').iloc[0]
        for field in ['eta','risk730']:
            e=abs(pred[field]-response['edited_'+field]);assert e<=1e-10;maxerrors[field]=max(maxerrors[field],e)
            assert abs((pred[field]-baseline[field])-response['delta_'+field])<=1e-10
        ledger=frame(folder/'input_ledger_CT_CLOSURE_FULL111.parquet');assert not ledger.duplicated(['component','coordinate_index']).any()
        bv={'AP_registered_raw':baseline['raw'],**{p['bank']+'_standardized':p['standardized'] for p in baseline['bone_parts']}}
        av={'AP_registered_raw':pred['raw'],**{p['bank']+'_standardized':p['standardized'] for p in pred['bone_parts']}}
        for component,g in ledger.groupby('component'):
            ix=g.coordinate_index.to_numpy(int);assert np.allclose(g.before,bv[component][ix],rtol=1e-12,atol=1e-10)
            assert np.allclose(g.after,av[component][ix],rtol=1e-12,atol=1e-10)
        de=pred['eta']-baseline['eta'];e=abs(ledger.delta_eta.sum()-de);assert e<=1e-10;maxerrors['ledger']=max(maxerrors['ledger'],e)
        assert np.max(abs(ledger.delta_eta-(ledger.after-ledger.before)*ledger.contribution_coefficient))<=1e-10
        for side in ['before','after']:
            excess=np.maximum(np.maximum(ledger.training_min-ledger[side],ledger[side]-ledger.training_max),0.)
            assert np.array_equal(excess>1e-12,ledger[side+'_outside'])
        restore=read(folder/'restore.json');restored=s['labels'].copy();changed=s['labels']!=source['labels'];restored[changed]=source['labels'][changed]
        assert np.array_equal(restored,source['labels']) and restore['exact_label_restore'] and ah(restored)==restore['restored_labels_hash']
        if restore['independent_full_restore']:
            assert restore['full_graph_exact'] and restore['full_loci_exact'] and restore['max_forward_error']<=1e-10 and restore['restore_model_forwards']==1
            rz=arrays(folder/'restored_full_inputs.npz');assert np.array_equal(rz['restored_labels'],source['labels'])
            for k,v in zero['features'].items():
                if isinstance(v,np.ndarray):assert np.allclose(v,rz[k],rtol=1e-12,atol=1e-10)
        acceptance=dict(passed=True,at=now(),state_id=mid,patient_id=patient,independent_prediction={k:pred[k] for k in ['eta','risk730']},independent_raw_hash=ah(pred['raw']),
           continuous_errors=s['continuous_errors'],independent_support_rows=s['independent_support_rows'],
           independent_AP_canonical_keys=s['independent_AP_canonical_keys'],counts_and_opportunities_exact=True,
           independent_induced_observations=s['independent_induced_observations'],independent_locus_components=s['independent_locus_components'],**relations)
        # Keep predictor details in the independent artifact, summaries in the patient receipt.
        js(folder/'INDEPENDENT_ACCEPTANCE.json',acceptance);states.append({k:v for k,v in acceptance.items() if k!='independent_prediction'})
        del s,pred,ledger;gc.collect();say('INDEPENDENT_STATE_PASS',patient=patient,state=mid,completed=len(states),total=len(masks))
    restore_record=read(RUN/'datasets/patients'/patient/'K3_RESTORES.json')
    for target in restore_record['required_targets']:
        if not target['applicable']:assert target['status']=='not_applicable_no_nonzero_state';continue
        r=read(target['evidence']);assert r['independent_full_restore'] and r['full_graph_exact'] and r['full_inputs_exact'] and r['max_forward_error']<=1e-10
    dest=OUT/'K5_CASES';dest.mkdir(exist_ok=True)
    js(dest/(patient+'.json'),dict(passed=True,at=now(),patient_id=patient,mask_checks=maskaudit,states=states,
      independent_baseline_geometry=baseline_geometry,max_errors=dict(maxerrors),required_restores_verified=True,
      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    say('INDEPENDENT_CASE_PASS',patient=patient,states=len(states))

if __name__=='__main__':case(sys.argv[1])
