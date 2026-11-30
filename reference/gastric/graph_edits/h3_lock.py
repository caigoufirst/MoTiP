"""All heldout originals, frozen matching, and complete pre-response mask lock."""
from incremental import *
from frozen_forward import *
from matching import *
from h2_gate import engine_identity
import concurrent.futures,subprocess,traceback

SEEDS=[2026101701,2026101702,2026101703]
FIELDS=dict(zip(OPS,['C02_window_instance_count','PCP_unique_locus_count','PCC_unique_locus_count','PPP_unique_locus_count']))

def worker(patient):
    assert read(OUT/'ENGINE_FREEZE.json')['code_hashes']==engine_identity()
    dest=RUN/'cache/patient_results'/patient;dest.mkdir(exist_ok=True)
    if (dest/'H3_COMPLETE.json').exists():return
    ds=Repository();r=next(r for r in ds.cases.itertuples() if r.patient_id==patient)
    scales=read(OUT/'matching_scales.json')['SD'];caps=[];pairs=[];balance=[]
    if r.any_target_holder:
        g=PatientGraph(ds,r);baseline=g.baseline();pools,member,exposure=memberships(g)
        candidates=edge_features(g,pools,exposure);ff=fast_forward_install(FrozenForward(ds));preds=[]
        for op in OPS[1:]:
            num=tri_numeric('S02.S02.S19|'+op.split('_')[2])
            assert g.base_features['type_counts'].get(num,0)==getattr(r,FIELDS[op]),(patient,op,'original unique locus count')
        for key,b in ds.bundles.items():
            if key[0]!=r.slot:continue
            p=ff.model(b,g.base_features,g.pi)
            if 'original_raw' in b:
                assert np.allclose(p['raw'],b['original_raw'][g.pi],rtol=1e-12,atol=1e-10)
            j=list(b['test_rows']).index(g.pi);err=float(abs(p['survival'].ravel()-b['heldout_survival'][j]).max(initial=0));assert err<=1e-10,(patient,key,err)
            preds.append(dict(patient_id=patient,row_index=r.row_index,source_id=r.source_id,slot=r.slot,
                background=key[1],representation=key[2],eta=p['eta'],risk730=p['risk730'],max_survival_replay_error=err,zero_edit=True))
        pd.DataFrame(preds).to_csv(dest/'zero_predictions.tsv',sep='\t',index=False)
        # Persist one compressed graph per patient, never full graph per mask.
        identity=g.identity;dump(g.cache/'baseline_features.pkl',g.base_features)
        overlaps=[dict(patient_id=patient,slide=r.wsi_id,a=a,b=b,PCC=int(e['PCC']),PCP=int(e['PCP']),PPP=int(e['PPP']),
            target_background_count=sum(e[x]>0 for x in ['PCC','PCP','PPP']),unit='original_window_exposure') for (a,b),e in exposure.items()]
        pd.DataFrame(member).to_parquet(dest/'memberships.parquet',index=False,compression='zstd')
        pd.DataFrame(overlaps,columns=['patient_id','slide','a','b','PCC','PCP','PPP','target_background_count','unit']).to_csv(dest/'overlap.tsv',sep='\t',index=False)
        serialize_catalog(candidates).to_parquet(dest/'candidates.parquet',index=False,compression='zstd')
    else:
        candidates=[];identity=dict(no_target=True,graph_sha256=INPUTS[str(Path(r.graph_path).resolve())]['sha256'])
        baseline=dict(patient_id=patient,status='no_target_identity_retained')
    for op in OPS:
        operator='C_to_P' if op==OPS[0] else 'P_to_none'
        for tier in TIERS:
            pp,bb,cap,M=solve(candidates,op,np.asarray(scales[operator]),tier)
            pairs+=pp;balance+=bb;caps.append(dict(patient_id=patient,slot=r.slot,source_id=r.source_id,slide=r.wsi_id,
                raw_count=int(getattr(r,FIELDS[op])),status='no_target' if not M else 'matched' if pp else 'no_qualified_control',**cap))
    pd.DataFrame(caps).to_csv(dest/'capacity.tsv',sep='\t',index=False)
    paircols=['patient_id','slide','operation_id','tier','M_a','M_b','L_a','L_b','endpoint_flip','cost','max_standardized_scalar_difference','max_neighborhood_TV','relation_set']
    pd.DataFrame(pairs,columns=paircols).to_csv(dest/'matching.tsv',sep='\t',index=False)
    pd.DataFrame(balance,columns=paircols+['scalar_signed_difference','standardized_scalar_signed_difference','neighborhood_TV','neighborhood_proportion_difference','endpoint_relative_area_difference']).to_csv(dest/'balance.tsv',sep='\t',index=False)
    js(dest/'H3_COMPLETE.json',dict(passed=True,completed_at=now(),patient_id=patient,identity=identity,baseline=baseline,
        target_holder=bool(r.any_target_holder),nonzero_risk_predictions=0))
    say('H3_PATIENT_ORIGINAL_AND_MATCHING_PASS',patient=patient,slot=r.slot,target_holder=bool(r.any_target_holder),
        R1_capacity={c['operation_id']:c['maximum_matching_count'] for c in caps if c['tier']=='R1_context'})

def finalize():
    ds=Repository();caps=[];pairs=[];balances=[];catalog=[];overlaps=[];zeros=[];members=[];identities={}
    for r in ds.cases.itertuples():
        p=RUN/'cache/patient_results'/r.patient_id;done=read(p/'H3_COMPLETE.json');assert done['passed'];identities[r.patient_id]=done['identity']
        for name,rows in [('capacity.tsv',caps),('matching.tsv',pairs),('balance.tsv',balances)]:rows.extend(frame(p/name).to_dict('records'))
        if r.any_target_holder:
            catalog.extend(decode_catalog(frame(p/'candidates.parquet')));overlaps.extend(frame(p/'overlap.tsv').to_dict('records'))
            zeros.extend(frame(p/'zero_predictions.tsv').to_dict('records'));members.append(frame(p/'memberships.parquet'))
    save('matching_capacity.tsv',caps);save('edge_matching.tsv',pairs);save('matching_balance.tsv',balances)
    save('edge_role_catalog.parquet',serialize_catalog(catalog));save('edge_membership_overlap.tsv',overlaps)
    save('target_instance_memberships.parquet',pd.concat(members,ignore_index=True));save('heldout_zero_predictions.tsv',zeros)
    masks={};labels=[];orders=[];feas=[];measure_hash=hashlib.sha256(json.dumps(engine_identity(),sort_keys=True).encode()).hexdigest()
    lookup={(c['patient_id'],int(c['a']),int(c['b'])):c for c in catalog}
    for r in ds.cases.itertuples():
        cs=[c for c in catalog if c['patient_id']==r.patient_id]
        for op in OPS:
            operator='C_to_P' if op==OPS[0] else 'P_to_none'
            target=sorted([(c['a'],c['b']) for c in cs if c[FLAGS[op]]])
            for exp,tier,seedlist,ks,arms in [('T','all_target',SEEDS,[1,2,4],['T']),
                ('R1','R1_context',SEEDS,[1,2,4],['M','L']),('R0','R0_strict',SEEDS[:1],[1],['M','L'])]:
                pp=sorted([p for p in pairs if p['patient_id']==r.patient_id and p['operation_id']==op and p['tier']==tier],key=lambda p:(p['M_a'],p['M_b'],p['L_a'],p['L_b'])) if exp!='T' else []
                n=len(target) if exp=='T' else len(pp)
                for seed in seedlist:
                    order=np.random.default_rng(seed).permutation(n)
                    for rank,j in enumerate(order):
                        item=target[j] if exp=='T' else [pp[j][k] for k in ['M_a','M_b','L_a','L_b']]
                        orders.append(dict(patient_id=r.patient_id,operation_id=op,experiment=exp,seed=seed,rank=rank,item=json.dumps(clean(item))))
                    for k in ks:
                        status='executable' if n>=k else 'no_target' if not target else 'insufficient_unique_edges' if exp=='T' else 'insufficient_matched_pairs'
                        for arm in arms:
                            edges=tuple(sorted(tuple(map(int,target[j] if exp=='T' else (pp[j][arm+'_a'],pp[j][arm+'_b']))) for j in order[:k])) if status=='executable' else ()
                            mid=None;pv=[0,0,0];bgclass='NA'
                            if status=='executable':
                                assert len(edges)==len(set(edges))==k
                                key=(r.patient_id,r.wsi_id,operator,edges,measure_hash)
                                mid='mask_'+hashlib.sha256(json.dumps(clean(key),separators=(',',':')).encode()).hexdigest()[:24]
                                for a,b in edges:
                                    c=lookup[(r.patient_id,a,b)]
                                    for j,s in enumerate(['PCC','PCP','PPP']):pv[j]+=int(c[s+'_exposure'])
                                positive=[s for s,v in zip(['PCC','PCP','PPP'],pv) if v>0]
                                bgclass='C02' if operator=='C_to_P' else 'single_'+positive[0] if len(positive)==1 else 'mixed' if len(positive)>1 else 'no_registered_triangle_background'
                                masks.setdefault(mid,dict(mask_id=mid,patient_id=r.patient_id,slide=r.wsi_id,row_index=r.row_index,
                                    slot=r.slot,source_id=r.source_id,operator=operator,edges=edges,unique_edges=k,
                                    original_identity=identities[r.patient_id],measurement_hash=measure_hash,
                                    original_PCC_PCP_PPP_exposure=pv,background_class=bgclass))
                            row=dict(mask_id=mid,patient_id=r.patient_id,slot=r.slot,source_id=r.source_id,slide=r.wsi_id,
                                operation_id=op,experiment=exp,tier=tier,arm=arm,k=k,actual_k=k if mid else None,
                                seed=seed,available_capacity=n,status=status,background_class=bgclass,
                                original_PCC_PCP_PPP_exposure=json.dumps(pv) if mid else None)
                            labels.append(row);feas.append(row)
    assert len(labels)==132*4*29
    assert sum(l['status']=='executable' for l in labels)<=7743
    assert not any('risk' in k or 'eta' in k for m in masks.values() for k in m)
    save('dose_feasibility.tsv',feas);save('edit_mask_labels.tsv',labels)
    save('edit_masks.tsv',[dict(**{k:v for k,v in m.items() if k not in ['edges','original_identity']},edges=json.dumps(m['edges']),original_identity=json.dumps(m['original_identity'],sort_keys=True)) for m in masks.values()])
    save('nonestimable_items.tsv',[r for r in labels if r['status']!='executable'])
    save('mask_sampling_orders.tsv',orders)
    dump(RUN/'inputs/locked_masks.pkl',dict(masks=list(masks.values()),labels=labels,measurement_hash=measure_hash))
    files=['dose_feasibility.tsv','edit_mask_labels.tsv','edit_masks.tsv','edge_matching.tsv','matching_capacity.tsv','mask_sampling_orders.tsv','nonestimable_items.tsv']
    lock=dict(locked_at=now(),phase='H3',passed=True,all132_cases_accounted=True,all101_original_graphs_remeasured=True,
        engine_freeze_sha256=sha(OUT/'ENGINE_FREEZE.json'),design_lock_sha256=sha(OUT/'STAGE_DESIGN_LOCK.json'),
        heldout_nonzero_risk_predictions_so_far=0,unique_feasible_masks=len(masks),executable_labels=sum(l['status']=='executable' for l in labels),
        NA_labels=sum(l['status']!='executable' for l in labels),complete_label_rows=len(labels),
        files={n:sha(OUT/n) for n in files},locked_masks_sha256=sha(RUN/'inputs/locked_masks.pkl'),
        numpy_version=np.__version__,generator='numpy.random.default_rng / PCG64; reset for each patient/operation/stream/seed',
        own_test_slot_only=True,zero_reference_is_distinct_from_nonfeasible_dose=True)
    js(OUT/'HELDOUT_MASK_LOCK.json',lock);js(RUN/'locks/HELDOUT_MASK_LOCK.json',lock)
    js(OUT/'H3_COMPLETE.json',dict(passed=True,completed_at=now(),unique_masks=len(masks),feasible_labels=lock['executable_labels'],NA_labels=lock['NA_labels']))
    say('H3_ALL_HELDOUT_MASKS_LOCKED',**{k:lock[k] for k in ['unique_feasible_masks','executable_labels','NA_labels']})

def main():
    assert read(OUT/'H2_COMPLETE.json')['passed']
    if len(sys.argv)>2 and sys.argv[1]=='worker':worker(sys.argv[2]);return
    assert not (OUT/'HELDOUT_MASK_LOCK.json').exists(),'Refuse to alter heldout mask lock'
    ds=Repository();patients=list(ds.cases.patient_id)
    def launch(p):
        with (RUN/'logs'/('h3_'+p+'.log')).open('w') as f:
            z=subprocess.run([sys.executable,'-B',str(RUN/'code/h3_lock.py'),'worker',p],stdout=f,stderr=subprocess.STDOUT)
        if z.returncode:raise RuntimeError('H3 worker failed: '+p)
        say('H3_WORKER_FINISHED',patient=p)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(launch,patients))
    finalize()

if __name__=='__main__':main()
