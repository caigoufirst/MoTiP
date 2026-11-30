"""G3/G4 actual locked graph interventions and complete frozen-model ledgers."""
from measurement import *
from frozen_forward import *
from synthetic_checks import run_checks
from g1_lock import c02_role
import traceback

ENGINE_FILES=['common.py','repository.py','original_numeric.py','original_geometry_functions.py','measurement.py','frozen_forward.py','synthetic_checks.py','execute_masks.py']
def engine_identity():return {name:sha(RUN/'code'/name) for name in ENGINE_FILES}
def feature_changes(mask_id,patient,before,after):
    out=[]
    for key,a in before.items():
        b=after[key]
        if isinstance(a,np.ndarray):
            for j in np.flatnonzero(a!=b):out.append(dict(mask_id=mask_id,patient_id=patient,input=key,index=str(j),before=float(a[j]),after=float(b[j]),delta=float(b[j]-a[j]),unit='original_measurement_contract'))
        elif isinstance(a,dict):
            for j in sorted(set(a)|set(b)):
                v0,v1=a.get(j,0),b.get(j,0)
                if v0!=v1:out.append(dict(mask_id=mask_id,patient_id=patient,input=key,index=str(j),before=float(v0),after=float(v1),delta=float(v1-v0),unit='unique_locus' if key=='type_counts' else 'AP_window_instance' if key=='AP_all_counts' else 'rooted_locus'))
        elif a!=b:out.append(dict(mask_id=mask_id,patient_id=patient,input=key,index='scalar',before=float(a),after=float(b),delta=float(b-a),unit='loci'))
    return out

def transitions(g,mask,edits,obs,aps):
    rows=[];selected=set(mask['edges']);touched=sorted({w for w,a,b in edits if edits[(w,a,b)]!=g.profiles[(a,b)][w]})
    for w in touched:
        before={tuple(map(int,r[:4])):r for r in g.base_obs[w]};after={tuple(map(int,r[:4])):r for r in obs[w]}
        for ident in sorted(set(before)|set(after)):
            a,b=before.get(ident),after.get(ident);ns=set(x for x in ident[:3] if x>=0)
            hits=sum(x in ns and y in ns and (w,x,y) in edits and edits[(w,x,y)]!=g.profiles[(x,y)][w] for x,y in selected)
            if not hits:continue
            n0=None if a is None else int(a[5]);n1=None if b is None else int(b[5])
            rows.append(dict(mask_id=mask['mask_id'],patient_id=g.patient,unit='window_induced_2_3',window_ordinal=w,nodes=json.dumps(sorted(ns)),view=ident[3],before_type=None if n0 is None else numeric_key(n0),after_type=None if n1 is None else numeric_key(n1),before_key=None if n0 is None else str(n0),after_key=None if n1 is None else str(n1),selected_edge_hits=hits,canonical_changed=n0!=n1,transition='birth' if a is None else 'death' if b is None else 'type_changed' if n0!=n1 else 'canonical_identity_retained'))
            if mask['operator']=='P_to_none' and a is not None and ident[3]==2 and len(ns)==3 and sorted(g.states[list(ns)])==[2,2,19]:
                s2=sorted(p for p in ns if g.states[p]==2)
                if tuple(s2) in selected and n0 in [tri_numeric('S02.S02.S19|'+s) for s in ['PCP','PCC','PPP']] and hits==1:
                    old=numeric_key(n0).split('|')[-1];dest={'PCP':'0CP','PCC':'0CC','PPP':'0PP'}[old]
                    assert n1==tri_numeric('S02.S02.S19|'+dest),(g.patient,w,old,dest,n1)
        keys0,ma0=g.base_ap[w];keys1,ma1=aps[w];a0={int(m):int(k) for k,m in zip(keys0,ma0)};a1={int(m):int(k) for k,m in zip(keys1,ma1)}
        for pmask in sorted(set(a0)|set(a1)):
            ns={int(p) for j,p in enumerate(g.nodes[w]) if pmask&(1<<j)}
            hits=sum(a in ns and b in ns and (w,a,b) in edits and edits[(w,a,b)]!=g.profiles[(a,b)][w] for a,b in selected)
            if not hits:continue
            k0,k1=a0.get(pmask),a1.get(pmask)
            role=None;expected=None
            if mask['operator']=='C_to_P' and k0==4611686018567829590:
                bc,ids,mappings=c02_role(g,w,pmask)
                role='C02_bc' if bc in selected else 'C02_other_contact_role'
                if bc in selected and hits==1:
                    expected='4611686018567829594'
                    assert k1==4611686018567829594,(g.patient,w,'C02 actual bc destination failure',k1)
            rows.append(dict(mask_id=mask['mask_id'],patient_id=g.patient,unit='AP_window_induced_4_6',window_ordinal=w,nodes=json.dumps(sorted(ns)),view=2,before_type=None if k0 is None else 'AP_'+str(k0),after_type=None if k1 is None else 'AP_'+str(k1),before_key=None if k0 is None else str(k0),after_key=None if k1 is None else str(k1),selected_edge_hits=hits,canonical_role=role,single_bc_expected_destination=expected,canonical_changed=k0!=k1,transition='birth' if k0 is None else 'death' if k1 is None else 'type_changed' if k0!=k1 else 'canonical_identity_retained'))
    return rows

def locus_changes(g,mask,loci):
    old={tuple(r[:6])+(tuple(r[6]),):r for r in g.base_loci};new={tuple(r[:6])+(tuple(r[6]),):r for r in loci};out=[]
    for key in sorted(set(old)^set(new)):
        r=(old if key in old else new)[key]
        out.append(dict(mask_id=mask['mask_id'],patient_id=g.patient,change='removed_original_locus' if key in old else 'formed_edited_locus',a=r[0],b=r[1],c=r[2],view=r[3],relation_code=r[4],type_numeric=r[5],type_identity=numeric_key(r[5]),window_ordinals=list(r[6]),footprint_area_px=r[7],x_moment2=r[8],y_moment2=r[9],atom_ids=list(r[10])))
    return out

def reference_needed(lock):
    labels=lock['labels'];wanted={};patients=list(dict.fromkeys(l['patient_id'] for l in labels))
    for op in ['G_C02_BC_CP','G_TRI_PCP_OPEN']:
        target=next(l for l in labels if l['operation_id']==op and l['kind']=='unit_probe' and l['arm']=='M');p=target['patient_id'];wanted.setdefault(target['mask_id'],[]).append(op+':single_target')
        control=next((l for l in labels if l['operation_id']==op and l['kind']=='unit_probe' and l['arm']=='L' and l['patient_id']==p),None)
        if control:wanted.setdefault(control['mask_id'],[]).append(op+':single_control')
        batch=[l for l in labels if l['operation_id']==op and l['patient_id']==p and l['kind']=='batch' and l['k']>0]
        if batch:
            batch.sort(key=lambda l:(-l['k'],l['seed'],l['arm']));wanted.setdefault(batch[0]['mask_id'],[]).append(op+':max_batch')
        # If the first operator-feasible patient has no control, explicitly
        # validate the first actually matched control without changing probes.
        if control is None:
            control=next((l for l in labels if l['operation_id']==op and l['kind']=='unit_probe' and l['arm']=='L'),None)
            if control:wanted.setdefault(control['mask_id'],[]).append(op+':first_available_matched_control')
    return wanted

def execute(stage):
    assert read(OUT/'G2_COMPLETE.json')['passed'] and read(OUT/'ZERO_REPLAY.json')['passed']
    assert read(OUT/'G2_WINDOW_IDENTITY_COMPLETE.json')['passed']
    ds=Repository();ff=FrozenForward(ds);lock=load(RUN/'inputs/locked_masks.pkl');labels=lock['labels'];wanted=reference_needed(lock)
    if stage=='G3':run_checks()
    else:
        freeze=read(OUT/'ENGINE_FREEZE.json');assert freeze['code_hashes']==engine_identity()
    stage_masks={l['mask_id'] for l in labels if l['status']=='executable' and l['kind']==('unit_probe' if stage=='G3' else 'batch')}
    validations=[];predictions=[];features=[];ledger=[];trans=[];locus=[];overrides_all=[];unknown=[];state_audits=[]
    known23=set(frame(CFG['sources']['exact_dictionary']).type_numeric)
    for r in ds.cases.itertuples():
        masks=[m for m in lock['masks'] if m['patient_id']==r.patient_id and m['mask_id'] in stage_masks]
        if not masks:continue
        g=load_graph(ds,r);base=g.base_features;references={k:ff.model(b,base,g.pi) for k,b in ds.bundles.items()}
        for mask in masks:
            mid=mask['mask_id'];start=time.monotonic();before,after=(1,2) if mask['operator']=='C_to_P' else (2,0)
            edits,manifest=g.overrides(mask['edges'],before,after);nchanges=sum(row['applied'] for row in manifest);assert nchanges>0
            dest=RUN/'cache/states'/mid;dest.mkdir(parents=True,exist_ok=True)
            try:
                state_hash_before=ah(g.states);area_hash_before=ah(g.parent_area);atom_hash_before=ah(g.atom_vals)
                all_matrix_hash_before=hashlib.sha256(b''.join(g.matrices[w].tobytes() for w in range(g.nw))).hexdigest()
                unselected_changes=0
                for w in sorted({row['window_ordinal'] for row in manifest}):
                    rr,entrance=g.changed_graph(w,edits);orig=g.matrices[w]
                    for i,j in itertools.combinations(range(len(g.nodes[w])),2):
                        a,b=int(g.nodes[w][i]),int(g.nodes[w][j]);selected=(a,b) in set(mask['edges'])
                        if not selected and rr[i,j]!=orig[i,j]:unselected_changes+=1
                        if orig[i,j]==0:assert rr[i,j]==0
                        expected=after if selected and orig[i,j]==before else orig[i,j]
                        assert rr[i,j]==expected
                assert unselected_changes==0
                feat,loci,obs,aps=g.measure(edits)
                # Every run, including each G3 probe, is restored from its actual
                # per-window edited relation state using the original manifest.
                restored=g.restore(edits,manifest);restore_error=compare_features(base,restored[0])
                maxrestore=0.
                linked=[l for l in labels if l['mask_id']==mid]
                active_models=[(k,b) for k,b in ds.bundles.items() if (k[0]==25 and k[2] in ['EXT16','OLD9'])] if mask['operator']=='C_to_P' else [(k,b) for k,b in ds.bundles.items() if k[2] in ['CLOSURE_FULL111','OLD9']]
                pstore={}
                for key,b in active_models:
                    p0=references[key];p1=ff.model(b,feat,g.pi);pr=ff.model(b,restored[0],g.pi)
                    re=float(abs(p0['survival']-pr['survival']).max(initial=0));maxrestore=max(maxrestore,re);assert re<=1e-10
                    model_id='%s/%s/slot%d'%(key[1],key[2],key[0]);pstore[model_id]=p1
                    for op in sorted({l['operation_id'] for l in linked}):
                        parts,rows,err=attribution(ds,b,p0,p1,op)
                        target_only=survival_logH(p0['logH']+parts['target_block']);targetrisk=float(1-target_only.ravel()[-1])
                        rawtrain=b.get('original_raw');outside=None
                        if rawtrain is not None:
                            tr=b['training_rows'];active=p0['raw']!=p1['raw'];outside=bool(((p1['raw']<rawtrain[tr].min(0)-1e-12)|(p1['raw']>rawtrain[tr].max(0)+1e-12))[active].any())
                        same=abs(parts['target_block'])<=1e-12
                        pattern='target_block_near_zero' if same else 'reversed_by_accompanying_inputs' if parts['target_block']*(p1['eta']-p0['eta'])<0 else 'partly_cancelled' if abs(p1['eta']-p0['eta'])<abs(parts['target_block']) else 'same_direction_enhanced_or_retained'
                        pred=dict(mask_id=mid,patient_id=g.patient,source_id=r.source_id,row_index=g.pi,operation_id=op,slot=key[0],background=key[1],representation=key[2],model_identity=model_id,unique_edges=len(mask['edges']),relation_observations_changed=nchanges,original_eta=p0['eta'],edited_eta=p1['eta'],delta_eta=p1['eta']-p0['eta'],original_risk730=p0['risk730'],edited_risk730=p1['risk730'],delta_risk730_pp=100*(p1['risk730']-p0['risk730']),target_only_risk730=targetrisk,target_only_delta_risk730_pp=100*(targetrisk-p0['risk730']),ledger_error=err,restore_survival_error=re,changed_AP_input_outside_training_range=outside,response_pattern=pattern,engineering_sample_only=True,**{'delta_eta_'+k:v for k,v in parts.items()})
                        predictions.append(pred)
                        for row in rows:ledger.append(dict(mask_id=mid,patient_id=g.patient,operation_id=op,model_identity=model_id,slot=key[0],background=key[1],representation=key[2],**row))
                if mid in wanted:
                    full_loci=g.reference_loci(obs.values());fullfeat=g.summarize(full_loci,aps);errs=compare_features(feat,fullfeat)
                    canon=lambda ls:sorted((tuple(v[:6]),tuple(v[6]),*v[7:10]) for v in ls)
                    assert canon(full_loci)==canon(loci)
                    maxpred=0.;maxeta=0.
                    for key,b in active_models:
                        p=ff.model(b,fullfeat,g.pi);q=pstore['%s/%s/slot%d'%(key[1],key[2],key[0])]
                        maxpred=max(maxpred,float(abs(p['survival']-q['survival']).max(initial=0)));maxeta=max(maxeta,abs(p['eta']-q['eta']))
                    assert maxpred<=1e-10 and maxeta<=1e-10
                    validations.append(dict(mask_id=mid,patient_id=g.patient,operator=mask['operator'],test=','.join(wanted[mid]),integer_counts_exact=True,locus_membership_exact=True,raw_max_error=max(errs.values(),default=0),survival_max_error=maxpred,eta_max_error=maxeta,status='passed'))
                    # Independent reference also evaluates the actually restored
                    # full window observations and rebuilt spatial components.
                    rl=g.reference_loci(restored[2].values());rf=g.summarize(rl,restored[3]);er=compare_features(base,rf)
                    validations.append(dict(mask_id=mid,patient_id=g.patient,operator=mask['operator'],test='exact_restore_full_reference',integer_counts_exact=True,locus_membership_exact=True,raw_max_error=max(er.values(),default=0),survival_max_error=maxrestore,eta_max_error=0.,status='passed'))
                tc=transitions(g,mask,edits,obs,aps);lc=locus_changes(g,mask,loci)
                features.extend(feature_changes(mid,g.patient,base,feat));trans.extend(tc);locus.extend(lc)
                for row in manifest:overrides_all.append(dict(mask_id=mid,**row))
                assert ah(g.states)==state_hash_before and ah(g.parent_area)==area_hash_before and ah(g.atom_vals)==atom_hash_before
                assert hashlib.sha256(b''.join(g.matrices[w].tobytes() for w in range(g.nw))).hexdigest()==all_matrix_hash_before
                for num,count in feat['type_counts'].items():
                    if num not in known23:unknown.append(dict(mask_id=mid,patient_id=g.patient,domain='2_3_original_dictionary',identity=numeric_key(num),count=count,denominator_policy='included in original C/P/U root group; no new model coordinate'))
                for key,count in feat['unknown_coarse'].items():unknown.append(dict(mask_id=mid,patient_id=g.patient,domain='coarse_family',identity=str(key),count=count,denominator_policy='included in original root denominators and local validity; no new family coordinate'))
                represented=set(map(int,ds.keys16))
                for key,count in feat['AP_all_counts'].items():
                    if key not in represented and count!=base['AP_all_counts'].get(key,0):unknown.append(dict(mask_id=mid,patient_id=g.patient,domain='AP_without_independent_model_coordinate',identity=str(key),count=count,denominator_policy='counted in O4/O5/O6; existing original representation only'))
                audit=dict(mask_id=mid,patient_id=g.patient,phase=stage,operator=mask['operator'],unique_edges=len(mask['edges']),changed_relation_observations=nchanges,touched_windows=len({w for w,a,b in edits}),edited_windows=len({row['window_ordinal'] for row in manifest if row['applied']}),AP_windows_edited=len({row['window_ordinal'] for row in manifest if row['applied']} & g.ap_window_set),before_loci=base['n_loci'],after_loci=feat['n_loci'],window_instance_transitions=len(tc),locus_reorganization_records=len(lc),max_restore_raw_error=max(restore_error.values(),default=0),max_restore_survival_error=maxrestore,states_geometry_parent_area_unchanged=True,no_new_edge_in_original_none=True,unselected_relation_changes=0,status='passed',seconds=time.monotonic()-start)
                state_audits.append(audit)
                dump(dest/'features.pkl',feat);dump(dest/'predictions.pkl',pstore);js(dest/'measurement_identity.json',dict(original_identity=g.identity,override_sha256=hashlib.sha256(json.dumps(clean(manifest),sort_keys=True).encode()).hexdigest(),engine=engine_identity(),model_independent_measurement=True,**audit))
                # All actual touched graph entrances are synchronized and saved.
                js(dest/'relation_graphs.json',dict(windows=[g.changed_graph(w,edits)[1] for w in sorted({row['window_ordinal'] for row in manifest if row['applied']})],original_witnesses_unchanged=True))
                save(stage+'_mask_predictions.parquet',predictions);save(stage+'_all_changed_features.parquet',features);save(stage+'_input_block_ledger.parquet',ledger);save(stage+'_motif_transition_ledger.parquet',trans);save(stage+'_locus_reorganization_ledger.parquet',locus);save(stage+'_window_relation_overrides.parquet',overrides_all);save(stage+'_state_validation.tsv',state_audits);save(stage+'_unrepresented_types.tsv',unknown);save(stage+'_full_vs_incremental_validation.tsv',validations)
                say('ACTUAL_GRAPH_PROBE_COMPLETE',**audit)
            except BaseException:
                js(dest/'TECHNICAL_FAILURE.json',dict(mask_id=mid,phase=stage,error=traceback.format_exc(),counts_as_zero_effect=False,counts_as_complete=False,at=now()))
                raise
        del g
    if stage=='G3':
        assert all(any(p['operation_id']==op for p in predictions) for op in ['G_C02_BC_CP','G_TRI_PCP_OPEN'])
        assert len(state_audits)==len(stage_masks)
        freeze=dict(frozen_at=now(),code_hashes=engine_identity(),model_reference_lock_sha256=sha(OUT/'MODEL_REFERENCE_LOCK.json'),design_lock_sha256=sha(OUT/'DESIGN_LOCK.json'),synthetic_validation_sha256=sha(OUT/'SYNTHETIC_VALIDATION.json'),zero_sha256=sha(OUT/'ZERO_REPLAY.json'),G3_state_validation_sha256=sha(OUT/'G3_state_validation.tsv'),relation_contract=CFG['operators'],measurement_contract=CFG['measurement'],new_fits=0)
        js(OUT/'ENGINE_FREEZE.json',freeze);js(RUN/'locks/ENGINE_FREEZE.json',freeze)
    js(OUT/(stage+'_COMPLETE.json'),dict(passed=True,completed_at=now(),actual_nonzero_unique_graph_masks=len(state_audits),actual_model_prediction_rows=len(predictions),new_survival_fits=0,new_auxiliary_rule_fits=0,technical_failures=0,not_intervenable_nominal_batch_labels=sum(l['kind']=='batch' and l['status']=='not_intervenable_k0' for l in labels) if stage=='G4' else None))
    say(stage+'_COMPLETE',masks=len(state_audits),prediction_rows=len(predictions))
if __name__=='__main__':execute(sys.argv[1])
