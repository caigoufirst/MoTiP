"""Independent design checks on persisted labels, partitions, matrices and responses.

No production state construction, target tracking, selector or risk predictor is used.
This program evaluates no model and creates no experimental state.
"""
from common import *
from fractions import Fraction

def arrays_equal(a,b):
    assert set(a.files)==set(b.files)
    for key in a.files:
        x,y=a[key],b[key]
        assert x.shape==y.shape,(key,'shape')
        if x.dtype.kind in 'biuOSU':assert np.array_equal(x,y),(key,'discrete')
        else:assert np.allclose(x,y,rtol=1e-12,atol=1e-10),(key,'continuous')

def pairs(folder):
    return frame(folder/'all_pair_decisions.parquet').set_index(['window_ordinal','a','b']).sort_index()

def prediction(folder,identity):return load(folder/('prediction_'+identity.replace('/','_')+'.pkl'))

def independently_track(target,folder,ids,pixels):
    z=np.load(folder/'full_inputs.npz');labels=z['patch_labels'];partition=z['patch_parent'];parents=frame(folder/'parents.parquet').set_index('parent_id');ids_to_index={s:i for i,s in enumerate(ids)};mapping=[];legal=True
    for old,state in zip(target['nodes'],target['states']):
        ix=np.array([ids_to_index[s] for s in target['parent_supports'][str(old)]],int);overlap=np.zeros(int(partition.max())+1,np.int64);np.add.at(overlap,partition[ix],pixels[ix]);mx=int(overlap.max());winners=np.flatnonzero(overlap==mx);new=int(winners[0]) if len(winners)==1 and mx>0 else None;mapping.append(new)
        if new is None:legal=False;continue
        original=int(pixels[ix].sum());area=int(parents.loc[new,'support_pixels']);assert area==int(pixels[partition==new].sum())
        if mx*10<9*original or mx*10<9*area or int(parents.loc[new,'state'])!=state:legal=False
    if not legal or len(set(mapping))!=len(mapping):return 'target_lost',mapping
    w=target['witness_window'];nodes=frame(folder/'window_nodes.parquet');present=set(nodes[nodes.window_ordinal.eq(w)].parent_id);rr=pairs(folder)
    if not set(mapping)<=present:return 'target_lost',mapping
    def relation(i,j):
        a,b=sorted((mapping[i],mapping[j]));return int(rr.loc[(w,a,b),'relation_code']) if (w,a,b) in rr.index else 0
    if target['task']=='C02':codes=[relation(i,j) for i,j in [(0,1),(1,2),(2,3),(0,2),(1,3),(0,3)]];expected=[1,1,1,2,2,0]
    else:codes=[relation(i,j) for i,j in [(0,1),(0,2),(1,2)]];expected=[2,1,2]
    if codes!=expected:return 'target_lost',mapping
    if target['task']=='PCP':
        i=target['patch_index'];assert ids[i]==target['patch_id']
        if labels[i]!=2 or partition[i]!=mapping[0]:return 'role_lost',mapping
        if int(pixels[i])*40>int(pixels[labels==2].sum()):return 'budget_unavailable',mapping
    return 'retained',mapping

def main():
    checks=[]
    def checked(name,**details):checks.append(dict(check=name,passed=True,**details));say('INDEPENDENT_DESIGN_CHECK',check=name)
    cfg=read(RUN/'protocol/OPT1_CONFIG.json');old=Path(cfg['source_paths']['ab_v121']);cases=frame(OUT/'actual_cases.tsv').set_index('patient_id');budget=frame(OUT/'OPT2a_450_SETTINGS.tsv');n=0
    # Derive old prefix and fixed nested packing again, from original parent orders.
    for patient,g in budget.groupby('patient_id'):
        plan=read(old/'datasets/design'/(patient+'.json'));source=np.load(track(old/'cache'/patient/'source_array_identity.npz'));px=source['pixels'];labels=source['labels'];parent=source['old_parents'];total=int(px[labels==2].sum())
        for seed,d in g.groupby('seed'):
            sequence=next(s['parent_patch_sequence'] for s in plan['parent_orders'] if s['seed']==seed);selected=[];area=0
            for r in d.sort_values('q').itertuples():
                cap=Fraction(str(r.q))*total;prefix=[];oldarea=0
                for p,i in sequence:
                    if oldarea+int(px[i])>cap:break
                    prefix.append(i);oldarea+=int(px[i])
                for p,i in sequence:
                    assert int(parent[i])==p and labels[i]==2
                    if i not in selected and area+int(px[i])<=cap:selected.append(i);area+=int(px[i])
                assert prefix==json.loads(r.old_patch_indices) and selected==json.loads(r.new_patch_indices)
                assert oldarea==r.old_pixels and area==r.new_pixels and len(set(parent[selected]))==len(selected)
                historical=next(a for a in plan['aliases'] if a['arm']=='M19' and a['seed']==seed and Fraction(str(a['q']))==Fraction(str(r.q)));assert prefix==historical['selected_patch_indices']
                n+=1
    checked('M_all450_original_prefix_fixed_nested_packing_and_parent_legality',settings=n)
    # Check complete original query slots and every admissible candidate, including unused ones.
    lr=Path(cfg['source_paths']['same_permission_v123']);scale=read(lr/'results/MATCH_SCALE_LOCK.json');cov=scale['covariates'];sd=np.array(scale['sd']);pool=frame(lr/'results/CANDIDATE_EDGE_POOL.parquet');support=frame(lr/'results/L_SUPPORT_LOCK.tsv');ids=set(support[support.L_supported_all_five_seeds].patient_id);variables=frame(OUT/'OPT2b_ALL_VARIABLES.parquet');actual=set(map(tuple,variables[['patient_id','seed','slot']].to_numpy()));expected=set();slots=0
    for q in read(lr/'results/QUERY_LOCK.json')['cases']:
        if q['patient_id'] not in ids:continue
        candidates=pool[pool.patient_id.eq(q['patient_id'])];matrix=candidates[cov].to_numpy(float)
        for arm in q['arms']:
            if arm['method']!='L-edge':continue
            assert arm['seed'] in cfg['matching_feasibility']['seeds'];queries=[a for a in arm['queries'][2:] if a.get('mask_id')]
            for a in queries:
                assert a['status']=='available';key=(q['patient_id'],arm['seed'],a['slot']);expected.add(key);target=candidates[candidates.edge_id.eq(a['target_edge_id'])].iloc[0];t=target[cov].to_numpy(float);finite=np.isfinite(matrix)&np.isfinite(t);delta=np.zeros_like(matrix);np.divide(t-matrix,sd,out=delta,where=(sd>0)&finite)
                valid=(candidates.edge_id!=a['target_edge_id']).to_numpy()&(candidates.wsi_id==target.wsi_id).to_numpy()&(np.isnan(matrix)==np.isnan(t)).all(1)&np.isfinite(t[:9]).all()&((~((sd==0)&finite))|(matrix==t)).all(1)&(np.abs(delta[:,:9])<=1).all(1)
                v=variables[(variables.patient_id==key[0])&(variables.seed==key[1])&(variables.slot==key[2])];assert set(v.edge_id)==set(candidates.loc[valid,'edge_id']);assert set(v.target_edge_id)=={a['target_edge_id']};assert np.allclose(v.weight,1/(25*5*len(queries)),rtol=0,atol=1e-15);slots+=1
    assert actual==expected and slots==355
    checked('L_complete_original_slots_all_legal_candidates_no_covariate_removal',patients=len(ids),slots=slots,covariates=len(cov),variables=len(variables))
    targets=read(RUN/'locks/ORIGINAL_TARGET_SELECTION_LOCK.json')['targets'];response=frame(OUT/'OPT3_PATIENT_RESPONSES.tsv');measurement_patients=set(r['patient_id'] for k in ['C02','PCP'] for r in targets[k]);units=0
    for patient in sorted(measurement_patients):
        root=RUN/'datasets/OPT3'/patient;rec=cases.loc[patient];task=read(rec.task_path);f=frame(Path(task['prepared_dir'])/'valid_patch_support.parquet');ids0=f.patch_id.to_numpy(str);px=f.effective_support_pixels.to_numpy(np.int64);a=frame(rec.assignment_path).set_index('patch_id').loc[ids0];labels0=a.probe_state.to_numpy(int);unit_targets=[t for k in ['C02','PCP'] for t in targets[k] if t['patient_id']==patient];lock=read(RUN/'locks'/('OPT3_'+unit_targets[0]['task']+'_'+patient+'_LOCK.json'));dist=np.load(track(lock['distance_path']));assert sha(lock['distance_path'])==lock['distance_sha256'];assert np.array_equal(dist['patch_ids'],ids0) and np.array_equal(dist['pixels'],px)
        d=dist['squared_distances'];rank=np.argsort(d,axis=1,kind='stable');assert np.array_equal(rank[:,0],labels0) and np.array_equal(rank[:,1],a.runner_up_state.to_numpy(int));ix=np.arange(len(d));d1=d[ix,rank[:,0]];d2=d[ix,rank[:,1]];margin=np.divide(d2-d1,d2+d1,out=np.zeros(len(d)),where=d2+d1!=0);order=np.lexsort((ids0,margin));cum=np.cumsum(px[order],dtype=np.int64);selections={}
        for v,num in [('V05',5),('V10',10)]:
            saved=np.load(root/(v+'_MEASUREMENT.npz'));selected=order[cum*1000<=num*int(px.sum())];expected_labels=labels0.copy();expected_labels[selected]=rank[selected,1];assert np.array_equal(saved['selected_patch_indices'],selected) and np.array_equal(saved['labels'],expected_labels);assert np.array_equal(saved['runner'],rank[:,1]) and np.array_equal(saved['margin'],margin);assert int(px[selected].sum())*1000<=num*int(px.sum());selections[v]=set(map(int,selected))
        assert selections['V05']<=selections['V10']
        for target in unit_targets:
            task=target['task'];lock=read(RUN/'locks'/('OPT3_'+task+'_'+patient+'_LOCK.json'));unitroot=root/task
            for v in ['V0','V05','V10']:
                folder=unitroot/'V0_baseline' if v=='V0' else unitroot/v/'baseline';status,mapping=independently_track(target,folder,ids0,px);plan=lock['versions'][v];assert status==plan['status'] and mapping==plan['mapping'],(patient,task,v,'tracking')
                if status=='retained':
                    edited=unitroot/v/'edited';z=np.load(folder/'full_inputs.npz');ze=np.load(edited/'full_inputs.npz')
                    if task=='PCP':
                        exp=z['patch_labels'].copy();exp[target['patch_index']]=19;assert np.array_equal(exp,ze['patch_labels'])
                    else:
                        assert np.array_equal(z['patch_labels'],ze['patch_labels']);basepairs=pairs(folder);editpairs=pairs(edited);assert basepairs.index.equals(editpairs.index);expect=basepairs.relation_code.copy();p,q=sorted(mapping[1:3]);mask=(expect.index.get_level_values('a')==p)&(expect.index.get_level_values('b')==q)&expect.eq(1).to_numpy();expect.iloc[np.flatnonzero(mask)]=2;assert np.array_equal(expect,editpairs.relation_code)
                rows=response[(response.patient_id==patient)&(response.task==task)&(response.version==v)];assert len(rows)==2
                for r in rows.itertuples():
                    p0=prediction(folder,r.model_identity);original=prediction(unitroot/'V0_baseline',r.model_identity);assert abs(r.baseline_drift_eta-(p0['eta']-original['eta']))<=1e-10
                    if status=='retained':
                        p1=prediction(edited,r.model_identity);assert r.status=='completed' and abs(r.delta_eta-(p1['eta']-p0['eta']))<=1e-10 and abs(r.delta_risk730_pp-100*(p1['risk730']-p0['risk730']))<=1e-10
                    else:assert r.status==status and pd.isna(r.delta_eta) and pd.isna(r.delta_risk730_pp)
            arrays_equal(np.load(unitroot/'V0_baseline/full_inputs.npz'),np.load(unitroot/'restore/full_inputs.npz'));units+=1
    assert len(response)==units*3*2 and units==20
    checked('assignment_full20_nearest_runner_integer_prefix_nested_footprint_tracking_own_baselines_NA_restore',unique_patients=len(measurement_patients),units=units,response_rows=len(response))
    # Derive physical-edge conditional overrides independently of saved operation lists.
    fact=frame(OUT/'OPT4_PATIENT_RESPONSES.tsv')
    for target in targets['PCC']:
        root=RUN/'datasets/OPT4'/target['patient_id'];base=pairs(root/'00');a,b,c=target['nodes'];xab=tuple(sorted((a,b)));zbc=tuple(sorted((b,c)));index=base.index
        masks={'X':((index.get_level_values('a')==xab[0])&(index.get_level_values('b')==xab[1])&base.relation_code.eq(2).to_numpy()),'Z':((index.get_level_values('a')==zbc[0])&(index.get_level_values('b')==zbc[1])&base.relation_code.eq(1).to_numpy())}
        assert not (masks['X']&masks['Z']).any()
        for tag,ops in [('10',['X']),('01',['Z']),('11',['X','Z'])]:
            expect=base.relation_code.copy()
            for op in ops:expect.iloc[np.flatnonzero(masks[op])]=0 if op=='X' else 2
            actual=pairs(root/tag);assert actual.index.equals(index) and np.array_equal(expect,actual.relation_code)
            z0=np.load(root/'00/full_inputs.npz');z=np.load(root/tag/'full_inputs.npz')
            for key in ['patch_labels','patch_parent','parent_states']:assert np.array_equal(z0[key],z[key])
            p0=frame(root/'00/parents.parquet');p=frame(root/tag/'parents.parquet');assert np.array_equal(p0.support_pixels,p.support_pixels) and np.array_equal(p0.support_identity,p.support_identity)
        assert np.array_equal(pairs(root/'restore').relation_code,base.relation_code);arrays_equal(np.load(root/'restore/full_inputs.npz'),np.load(root/'00/full_inputs.npz'))
        for r in fact[fact.patient_id.eq(target['patient_id'])].itertuples():
            p={s:prediction(root/s,r.model_identity) for s in ['00','10','01','11']};ecc=p['10']['eta']-p['00']['eta'];ecp=p['11']['eta']-p['01']['eta'];assert abs(r.E_CC-ecc)<=1e-10 and abs(r.E_CP-ecp)<=1e-10 and abs(r.I_eta-(ecp-ecc))<=1e-10
            ledger=frame(root/'INTERACTION_CONTRIBUTIONS.tsv');assert abs(ledger[ledger.model_identity.eq(r.model_identity)].I_eta_component.sum()-r.I_eta)<=1e-10
    checked('factorial_saved_four_states_conditional_all_window_overrides_commutation_invariants_interaction_restore',patients=len(targets['PCC']),model_rows=len(fact))
    # Every finite validation case is from the fixed main setting, not a response filter.
    mlock=read(RUN/'locks/OPT5_LOCK.json');changed=set(budget[(budget.q==.005)&(budget.seed==20261015)&budget.physical_selection_changed].patient_id);chosen={r['patient_id'] for r in mlock['cases']};assert chosen==changed and len(chosen)==6
    for patient in chosen:
        root=RUN/'datasets/OPT5'/patient;arrays_equal(np.load(root/'baseline/full_inputs.npz'),np.load(root/'restore/full_inputs.npz'))
    checked('Mpack_fixed_main_setting_only_changed_patients_and_actual_restores',patients=len(chosen),new_model_calls=0)
    js(RUN/'validation/SAVED_DESIGN_AUDIT.json',dict(passed=True,checks=checks,new_experimental_states=0,new_frozen_model_calls=0))

if __name__=='__main__':main()
