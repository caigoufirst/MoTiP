"""Locked OPT3 sensitivity and OPT4 same-instance factorial experiments."""
from execute_support import *
from metadata_opt import stable,lock,OLD
from design import distances
from engine import bind_graph_to_patches
from fractions import Fraction
import gc

def original_relation(ds,rec):
    src=Source(ds,rec);g=src.ref;g.baseline();bind_graph_to_patches(g,src)
    g.geometry_rows=[]
    for w,ps in g.nodes.items():
        for i,j in itertools.combinations(range(len(ps)),2):
            a,b=sorted((int(ps[i]),int(ps[j])));e=g.edge_witness.get((w,a,b),{})
            g.geometry_rows.append((w,a,b,int(g.matrices[w][i,j]),int(e.get('length_px',0) or 0),int(e.get('distance_sq',-1) if e.get('distance_sq') is not None else -1)))
    g.graph_hash=RebuiltGraph.canonical_graph_hash(g);g.input_hash=feature_hash(g.base_features);g.tag='original'
    return src,g

def load_rules():
    engineering=read(OUT/'OPT1_COMPLETE.json');assert engineering['feature_to_risk_verified']
    return read(RUN/'locks/ORIGINAL_TARGET_SELECTION_LOCK.json')['targets']

def track_target(target,g):
    mapping=[];rows=[];ids=g.src.ids;pixels=g.src.pixels
    for old in target['nodes']:
        footprint=set(target['parent_supports'][str(old)]);ix=np.flatnonzero(np.array([x in footprint for x in ids]));assert len(ix)==len(footprint)
        overlaps=np.bincount(g.patch_parent[ix],weights=pixels[ix],minlength=g.np).astype(np.int64);mx=int(overlaps.max());choices=np.flatnonzero(overlaps==mx)
        status='retained';new=int(choices[0]) if len(choices)==1 and mx>0 else None;oldarea=int(pixels[ix].sum());newarea=int(g.parent_area[new]*4) if new is not None else 0
        if new is None or Fraction(mx,oldarea)<Fraction('0.9') or Fraction(mx,newarea)<Fraction('0.9'):status='target_lost'
        elif int(g.states[new])!=int(target['states'][len(mapping)]):status='target_lost'
        rows.append(dict(old_parent=old,new_parent=new,intersection_pixels=mx,original_pixels=oldarea,new_pixels=newarea,overlap_original=mx/oldarea,overlap_new=mx/newarea if newarea else None,status=status));mapping.append(new)
    if any(r['status']!='retained' for r in rows) or len(set(mapping))!=len(mapping):return 'target_lost',mapping,rows
    w=int(target['witness_window']);positions={int(p):j for j,p in enumerate(g.nodes[w])}
    if any(p not in positions for p in mapping):return 'target_lost',mapping,rows
    rr=g.matrices[w];edge=lambda i,j:int(rr[positions[mapping[i]],positions[mapping[j]]])
    if target['task']=='C02':legal=[edge(0,1),edge(1,2),edge(2,3),edge(0,2),edge(1,3),edge(0,3)]==[1,1,1,2,2,0]
    else:legal=[edge(0,1),edge(0,2),edge(1,2)]==[2,1,2]
    if not legal:return 'target_lost',mapping,rows
    if target['task']=='PCP':
        ii=int(target['patch_index']);assert ids[ii]==target['patch_id']
        if g.labels[ii]!=2 or g.patch_parent[ii]!=mapping[0]:return 'role_lost',mapping,rows
        total2=int(pixels[g.labels==2].sum())
        if not total2 or Fraction(int(pixels[ii]),total2)>Fraction('0.025'):return 'budget_unavailable',mapping,rows
    return 'retained',mapping,rows

def sensitivity(patient):
    targets=load_rules();units=[r for k in ['C02','PCP'] for r in targets[k] if r['patient_id']==patient];assert units
    ds=Repository();ff=fast_forward_install(FrozenForward(ds));ranges=load(RUN/'inputs/frozen_input_ranges.pkl');rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());src=Source(ds,rec);ensure_primitives(src)
    root=RUN/'datasets/OPT3'/patient;root.mkdir(parents=True,exist_ok=True)
    try:
        zero=build('OPT3','original',src,src.states.copy(),'V0');validate_original(src,zero);relation_bind(zero)
        source=dict(labels=src.states,patch_ids=src.ids,pixels=src.pixels);data,dpath=distances(rec,source)
        d=data['squared_distances'];rank=np.argsort(d,axis=1,kind='stable');assert np.array_equal(rank[:,0],src.states) and np.array_equal(rank[:,1],data['runner_up'])
        ix=np.arange(len(d));d1=d[ix,rank[:,0]];d2=d[ix,rank[:,1]];margin=np.divide(d2-d1,d2+d1,out=np.zeros(len(d)),where=(d2+d1)!=0);order=np.lexsort((src.ids,margin));cumulative=np.cumsum(src.pixels[order],dtype=np.int64);total=int(src.pixels.sum())
        versions={'V0':zero};versionmeta={'V0':dict(changed_pixels=0,changed_patches=0,status='original')};prefixes={}
        for v,eps in [('V05','0.005'),('V10','0.01')]:
            cap=Fraction(eps)*total;n=int(np.count_nonzero(cumulative*cap.denominator<=cap.numerator));chosen=order[:n];labels=src.states.copy();labels[chosen]=rank[chosen,1]
            assert Fraction(int(src.pixels[chosen].sum()),total)<=Fraction(eps);prefixes[v]=set(map(int,chosen))
            np.savez_compressed(root/(v+'_MEASUREMENT.npz'),labels=labels,selected_patch_indices=chosen,margin=margin,nearest_distance=d1,runner_distance=d2,runner=rank[:,1],patch_ids=src.ids,pixels=src.pixels)
            if n:
                versions[v]=build('OPT3','scientific',src,labels,patient+'_'+v+'_measurement');relation_bind(versions[v])
            else:versions[v]=zero
            transition=np.zeros((20,20),np.int64);np.add.at(transition,(src.states,labels),src.pixels);np.save(root/(v+'_STATE_TRANSITION_PIXELS.npy'),transition)
            versionmeta[v]=dict(changed_pixels=int(src.pixels[chosen].sum()),changed_patches=n,actual_fraction=float(src.pixels[chosen].sum()/total),status='changed' if n else 'measurement_no_action',nominal_epsilon=eps,selection_sha256=sha(root/(v+'_MEASUREMENT.npz')),selected_margin_min=float(margin[chosen].min()) if n else None,selected_margin_median=float(np.median(margin[chosen])) if n else None,selected_margin_max=float(margin[chosen].max()) if n else None)
        assert prefixes['V05']<=prefixes['V10']
        # Complete variant-specific operation lists and fixed-target fates are locked before the first new response.
        work=[]
        for target in units:
            plans={}
            for v,g in versions.items():
                status,mapping,tracking=track_target(target,g);ops=[]
                if status=='retained':
                    if target['task']=='C02':ops=make_ops(g,(mapping[1],mapping[2]),1,2)
                    else:ops=[dict(patch_index=target['patch_index'],patch_id=target['patch_id'],before=2,after=19,pixels=int(src.pixels[target['patch_index']]))]
                if v=='V0':assert status=='retained','V0 must be legally applicable before lock'
                plans[v]=dict(status=status,mapping=mapping,tracking=tracking,operations=ops,measurement=versionmeta[v],baseline_graph_hash=g.graph_hash,baseline_input_hash=g.input_hash)
            lock('OPT3_'+target['task']+'_'+patient+'_LOCK.json',dict(target=target,versions=plans,distance_path=dpath,distance_sha256=sha(dpath),models=[model_id(k) for k in ds.bundles if k[2]==('EXT16' if target['task']=='C02' else 'CLOSURE_FULL111')],code_hashes={p.name:sha(p) for p in (RUN/'code').glob('*.py')},range_sha256=sha(RUN/'inputs/frozen_input_ranges.pkl'),response='edited variant minus own unedited variant; drift separate',post_lock_reselection=False))
            work.append((target,plans))
        zero_preds={};version_preds={};responses=[];trackingrows=[]
        for target,plans in work:
            task=target['task'];rep='EXT16' if task=='C02' else 'CLOSURE_FULL111';unitroot=root/task;unitroot.mkdir(exist_ok=True);original_pred=predict('OPT3','original',patient,task+'_V0',ds,ff,zero,[rep]);zero_preds[task]=original_pred
            persist(zero,unitroot/'V0_baseline',original_pred);reference_edited=None;reference_pred=None;validation_done=False
            for v in ['V0','V05','V10']:
                g=versions[v];plan=plans[v];folder=unitroot/v;folder.mkdir(exist_ok=True)
                for r in plan['tracking']:trackingrows.append(dict(patient_id=patient,task=task,version=v,**r))
                if v=='V0':p0=original_pred
                elif versionmeta[v]['status']=='measurement_no_action':p0=original_pred
                else:
                    p0=predict('OPT3','scientific',patient,task+'_'+v+'_baseline',ds,ff,g,[rep]);persist(g,folder/'baseline',p0)
                    diff_artifacts('OPT3_measurement',patient,task+'_'+v+'_baseline',ds,zero,g,original_pred,p0,folder/'baseline','G_C02_BC_CP' if task=='C02' else 'PCP',ranges)
                version_preds[(task,v)]=p0
                status=plan['status']
                if v!='V0' and versionmeta[v]['status']=='measurement_no_action':status='measurement_no_action'
                if status!='retained':
                    for identity in p0:responses.append(dict(patient_id=patient,source_id=rec.source_id,task=task,version=v,model_identity=identity,status=status,target_retained=plan['status']=='retained',changed_pixels=versionmeta[v]['changed_pixels'],delta_eta=None,delta_risk730_pp=None,baseline_drift_eta=p0[identity]['eta']-original_pred[identity]['eta']))
                    continue
                sid=task+'_'+patient+'_'+v+'_edited'
                if task=='C02':edited=rel_state('OPT3','scientific',g,plan['operations'],sid)
                else:
                    labels=g.labels.copy();labels[target['patch_index']]=19;edited=build('OPT3','scientific',src,labels,sid)
                p1=predict('OPT3','scientific',patient,sid,ds,ff,edited,[rep]);persist(edited,folder/'edited',p1)
                blocks,rs=diff_artifacts('OPT3',patient,sid,ds,g,edited,p0,p1,folder/'edited','G_C02_BC_CP' if task=='C02' else 'PCP',ranges)
                for identity in p1:responses.append({**next(s for s in rs if s['model_identity']==identity),**dict(patient_id=patient,source_id=rec.source_id,task=task,version=v,model_identity=identity,status='completed',target_retained=True,changed_pixels=versionmeta[v]['changed_pixels'],measurement_actual_fraction=versionmeta[v].get('actual_fraction',0),baseline_eta=p0[identity]['eta'],edited_eta=p1[identity]['eta'],delta_eta=p1[identity]['eta']-p0[identity]['eta'],baseline_risk730=p0[identity]['risk730'],edited_risk730=p1[identity]['risk730'],delta_risk730_pp=100*(p1[identity]['risk730']-p0[identity]['risk730']),baseline_drift_eta=p0[identity]['eta']-original_pred[identity]['eta'],state_path=str(folder/'edited'))})
                if v=='V0':reference_edited=edited;reference_pred=p1
                # One nonzero measurement+intervention combination per unit gets full reenumeration and real recovery.
                if v!='V0' and not validation_done:
                    if task=='C02':
                        independent=rel_state('OPT3','validation_repeat',g,plan['operations'],sid+'_full',full=True);compare_features(edited.base_features,independent.base_features)
                        reverse=[dict(r,before=r['after'],after=r['before']) for r in plan['operations']];rest=rel_state('OPT3','restore',edited,reverse,sid+'_restore_relation',full=True);compare_features(g.base_features,rest.base_features);assert rest.graph_hash==g.graph_hash
                        rp=predict('OPT3','restore',patient,sid+'_restore_relation',ds,ff,rest,[rep]);persist(rest,unitroot/'restore_relation',rp)
                        rest,pr=restore_labels('OPT3',src,rest,sid+'_restore_labels',zero,ff,[rep])
                    else:rest,pr=restore_labels('OPT3',src,edited,sid+'_restore',zero,ff,[rep])
                    persist(rest,unitroot/'restore',pr)
                    for identity in pr:assert abs(pr[identity]['eta']-original_pred[identity]['eta'])<=1e-10
                    js(unitroot/'RESTORE_REFERENCE.json',dict(status='completed',validated_version=v,reference_state=str(folder/'edited'),restored_to_original=True));validation_done=True
            if not validation_done:
                # Target lost in both variants: validate the actual nonzero measurement and restore it, with no rescue target.
                chosen=next((v for v in ['V05','V10'] if versionmeta[v]['status']=='changed'),None)
                if chosen:
                    rest,pr=restore_labels('OPT3',src,versions[chosen],task+'_measurement_restore',zero,ff,[rep]);persist(rest,unitroot/'restore',pr);js(unitroot/'RESTORE_REFERENCE.json',dict(status='completed',validated_version=chosen,intervention_unavailable=True,restored_to_original=True))
                else:js(unitroot/'RESTORE_REFERENCE.json',dict(status='measurement_no_action',actual_nonzero_measurement_exists=False))
        pd.DataFrame(responses).to_csv(root/'RESPONSES.tsv',sep='\t',index=False);pd.DataFrame(trackingrows).to_csv(root/'TARGET_TRACKING.tsv',sep='\t',index=False);js(root/'MEASUREMENT_SUMMARY.json',versionmeta);js(root/'COMPLETE.json',dict(status='completed',tasks=[t['task'] for t in units],units=len(units),rows=len(responses),no_target_reselection=True));say('OPT3_PATIENT_COMPLETE',patient=patient,units=len(units))
    except Exception as e:
        event('OPT3',patient,'technical_failure',error=str(e),traceback=traceback.format_exc());js(root/'FAILED.json',dict(error=str(e),traceback=traceback.format_exc()));raise

def factorial(patient):
    target=next(r for r in load_rules()['PCC'] if r['patient_id']==patient);ds=Repository();ff=fast_forward_install(FrozenForward(ds));ranges=load(RUN/'inputs/frozen_input_ranges.pkl');rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());root=RUN/'datasets/OPT4'/patient;root.mkdir(parents=True,exist_ok=True)
    lock('OPT4_'+patient+'_LOCK.json',dict(target=target,code_hashes={p.name:sha(p) for p in (RUN/'code').glob('*.py')},models_sha256=sha(RUN/'protocol/MODELS.tsv'),states=['PCC','0CC','PCP','0CP'],main='(eta_11-eta_01)-(eta_10-eta_00)',all_states_from_original=True))
    try:
        src,g=original_relation(ds,rec)
        # Original IDs and supports are checked, then never reselected.
        for p,identity in zip(target['nodes'],target['parent_support_identities']):assert g.parent_identity[p]==identity
        x=target['operations']['X'];z=target['operations']['Z'];assert not {(r['window_ordinal'],r['a'],r['b']) for r in x}&{(r['window_ordinal'],r['a'],r['b']) for r in z}
        zero=rel_state('OPT4','zero_edit',g,[],'00',full=True);compare_features(g.base_features,zero.base_features);states={'00':zero};pred={'00':predict('OPT4','original',patient,'00',ds,ff,zero,['CLOSURE_FULL111'])};persist(zero,root/'00',pred['00']);ledgers={}
        for tag,ops in [('10',x),('01',z),('11',x+z)]:
            gg=rel_state('OPT4','scientific',g,ops,tag);states[tag]=gg;pred[tag]=predict('OPT4','scientific',patient,tag,ds,ff,gg,['CLOSURE_FULL111']);persist(gg,root/tag,pred[tag]);ledgers[tag],_=diff_artifacts('OPT4',patient,tag,ds,zero,gg,pred['00'],pred[tag],root/tag,'PCC',ranges)
            pd.DataFrame(ops).to_csv(root/tag/'RELATION_OVERRIDES.tsv',sep='\t',index=False)
        expected={'00':'PCC','10':'0CC','01':'PCP','11':'0CP'};w=target['witness_window'];a,b,c=target['nodes'];pos=g.pos[w]
        witnesses=[]
        for tag,gg in states.items():
            motif=''.join('0CP'[int(gg.matrices[w][pos[u],pos[v]])] for u,v in [(a,b),(a,c),(b,c)]);assert motif==expected[tag]
            witnesses.append(dict(state=tag,witness_window=w,a=a,b=b,c=c,motif=motif,labels_unchanged=np.array_equal(gg.labels,g.labels),parent_area_unchanged=np.array_equal(gg.parent_area,g.parent_area),parent_partition_unchanged=np.array_equal(gg.patch_parent,g.patch_parent)))
        full=rel_state('OPT4','validation_repeat',g,x+z,'11_independent_full',full=True);compare_features(states['11'].base_features,full.base_features);assert states['11'].graph_hash==full.graph_hash
        for name,gg,ops in [('X_then_Z',states['10'],z),('Z_then_X',states['01'],x)]:
            check=rel_state('OPT4','order_validation',gg,ops,name,full=True);compare_features(full.base_features,check.base_features);assert check.graph_hash==full.graph_hash
        reverse=[dict(r,before=r['after'],after=r['before']) for r in x+z];restored=rel_state('OPT4','restore',states['11'],reverse,'restore',full=True);compare_features(zero.base_features,restored.base_features);assert restored.graph_hash==zero.graph_hash;pr=predict('OPT4','restore',patient,'restore',ds,ff,restored,['CLOSURE_FULL111']);persist(restored,root/'restore',pr)
        responses=[];parts=[]
        for identity in pred['00']:
            eta={s:pred[s][identity]['eta'] for s in states};risk={s:pred[s][identity]['risk730'] for s in states};ecc=eta['10']-eta['00'];ecp=eta['11']-eta['01'];inter=ecp-ecc;assert abs(pr[identity]['eta']-eta['00'])<=1e-10
            row=dict(patient_id=patient,source_id=rec.source_id,model_identity=identity,E_CC=ecc,E_CP=ecp,I_eta=inter,risk730_interaction_pp=100*((risk['11']-risk['01'])-(risk['10']-risk['00'])),direction_reversal=ecc*ecp<0,**{'eta_'+s:eta[s] for s in eta},**{'risk730_'+s:risk[s] for s in risk});responses.append(row)
            value=0.
            for block in ['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags','clinical_fixed']:
                l={s:next(r for r in ledgers[s] if r['model_identity']==identity)[block] for s in ['10','01','11']};term=l['11']-l['01']-l['10'];value+=term;parts.append(dict(patient_id=patient,model_identity=identity,block=block,I_eta_component=term,E_CC_component=l['10'],E_CP_component=l['11']-l['01']))
            assert abs(inter-value)<=1e-10
        pd.DataFrame(responses).to_csv(root/'RESPONSES.tsv',sep='\t',index=False);pd.DataFrame(parts).to_csv(root/'INTERACTION_CONTRIBUTIONS.tsv',sep='\t',index=False);pd.DataFrame(witnesses).to_csv(root/'WITNESS_STATES.tsv',sep='\t',index=False);js(root/'COMPLETE.json',dict(status='completed',four_states_exact=True,order_exchangeable=True,independent_full_enumeration=True,actual_restore=True,all_original_input_invariants_measured=True));say('OPT4_PATIENT_COMPLETE',patient=patient)
    except Exception as e:event('OPT4',patient,'technical_failure',error=str(e),traceback=traceback.format_exc());js(root/'FAILED.json',dict(error=str(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':
    taskroot=RUN/'cache/tasklocks';taskroot.mkdir(exist_ok=True)
    with (taskroot/(sys.argv[1]+'_'+sys.argv[2]+'.lock')).open('a') as tasklock:
        fcntl.flock(tasklock,fcntl.LOCK_EX)
        if (RUN/'datasets'/sys.argv[1]/sys.argv[2]/'COMPLETE.json').exists():say('ALREADY_COMPLETE_NO_CALLS',stage=sys.argv[1],patient=sys.argv[2])
        else:
            archive_previous_failure(sys.argv[1],sys.argv[2])
            {'OPT3':sensitivity,'OPT4':factorial}[sys.argv[1]](sys.argv[2])
