"""Execute only the prospective EXT3 states; checkpoint each physical state.

T sensitivity is the only admitted risk branch. R/L additional states supply A
factors without survival forwards. Original/restore/replay calls have separate
event categories. All scientific identities come from QUERY_LOCK.
"""
from external_design import *
from execute_support import rel_state,diff_artifacts,restore_labels,event
from measurement import compare_features
import copy,traceback,gc,shutil

FULL='CLOSURE_FULL111';EXT16='EXT16'
BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']

def verify_locks():
    lock=read(RUN/'locks/EXTERNAL_ANALYSIS_LOCK.json')
    assert sha(RUN/'locks/QUERY_LOCK.json')==lock['query_sha256']
    assert sha(RUN/'inputs/frozen_input_ranges.pkl')==lock['input_range_sha256']
    amendments=read(RUN/'locks/ENGINEERING_AMENDMENTS.json') if (RUN/'locks/ENGINEERING_AMENDMENTS.json').exists() else None
    if amendments:
        assert amendments['base_analysis_lock_sha256']==sha(RUN/'locks/EXTERNAL_ANALYSIS_LOCK.json')
        assert amendments['numerical_definitions_precision_and_tolerances_unchanged'] and amendments['reason'] and amendments['acceptance_evidence']
    for name,digest in lock['scientific_code_sha256'].items():
        observed=sha(RUN/name)
        if observed!=digest:
            assert amendments and name in amendments['files'],('locked scientific source changed without engineering receipt',name)
            receipt=amendments['files'][name];assert receipt['original_sha256']==digest and receipt['current_sha256']==observed
    for name,digest in lock.get('dependency_closure',{}).items():assert sha(name)==digest,('frozen dependency changed',name)
    assert lock['clinical_gates']['T_sensitivity']=='admitted' and lock['T_never_promoted_to_CT']
    return lock

def predictions(folder):
    out={}
    for p in Path(folder).glob('prediction_*.pkl'):
        identity=p.stem[len('prediction_'):].replace('_slot','/slot').replace('T_','T/',1)
        out[identity]=load(p)
    return out

def selected_predictions(folder,reps):
    return {k:v for k,v in predictions(folder).items() if k.split('/')[1] in reps}

def graph_from_saved(src,folder):
    """Rehydrate persisted graph for restore/order checks, without another edit."""
    with gzip.open(Path(folder)/'runtime.pkl.gz','rb') as f:state=pickle.load(f)
    g=RebuiltGraph.__new__(RebuiltGraph);g.__dict__.update(state);g.src=src;g.ds=src.ds;g.kernel=APKernal()
    return relation_bind(g)

def save_runtime(g,folder):
    p=Path(folder)/'runtime.pkl.gz'
    with gzip.open(p,'wb',compresslevel=3) as f:pickle.dump({k:v for k,v in g.__dict__.items() if k not in ['src','ds','kernel']},f,protocol=5)

def model_representations(plan):
    need=defaultdict(set)
    for row in plan['tissue_aliases']+plan['edge_queries']:
        if row.get('state_id') and row['state_id']!='original':need[row['state_id']].add(FULL)
    if plan['four_state']:
        for sid in plan['four_state']['states'].values():
            if sid!='original':need[sid].add(FULL)
    for arm in ['target','matched']:
        sid=plan['C02_graph'].get(arm+'_state_id')
        if sid:need[sid].add(EXT16)
    return need

def check_prediction_equal(reference,observed):
    err=max([max(abs(reference[k]['eta']-v['eta']),abs(reference[k]['risk730']-v['risk730'])) for k,v in observed.items()] or [0.])
    assert err<=1e-10,err
    return float(err)

def reverse_ops(ops):return [dict(r,before=r['after'],after=r['before']) for r in reversed(ops)]

def execute_state(src,g0,p0,ff,mask,reps,ranges,full_restore):
    sid=mask['mask_id'];folder=RUN/'datasets/states'/sid;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():
        done=read(folder/'COMPLETE.json');assert done['passed'] and done['mask']==mask
        for name,digest in done['sha256'].items():assert sha(folder/name)==digest
        assert set(done['representations'])==set(reps)
        return done
    assert shutil.disk_usage(RUN).free>=20_000_000_000
    if mask['kind']=='tissue':
        assert sha(mask['labels_path'])==mask['labels_sha256']
        with np.load(mask['labels_path']) as z:
            assert np.array_equal(z['original'],src.states) and np.array_equal(z['patch_ids'],src.ids) and np.array_equal(z['pixels'],src.pixels)
            labels=z['edited'].copy()
        assert ah(labels)==mask['labels_hash']
        changed=labels!=src.states;assert int(src.pixels[changed].sum())==mask['changed_pixels']
        assert np.all(src.states[changed]==2)
        g=build('SCIENCE','scientific',src,labels,sid)
    else:
        g=rel_state('SCIENCE','scientific',g0,mask['operations'],sid)
        pd.DataFrame(mask['operations']).to_parquet(folder/'OPERATIONS.parquet',index=False)
    ps=predict('SCIENCE','scientific',src.patient,sid,src.ds,ff,g,sorted(reps)) if reps else {}
    persist(g,folder,ps);factors=factor_record(g);js(folder/'FACTORS.json',factors)
    # C02 target-block definition applies to the C02 graph intervention only.
    blocks=[];support=[]
    for rep in sorted(reps):
        identity='T/'+rep+'/slot25';selected={identity:ps[identity]}
        # Separate subfolders prevent overwriting if an identical state serves two heads.
        ledger=folder/('ledger_'+rep);ledger.mkdir(exist_ok=True)
        bb,ss=diff_artifacts('SCIENCE',src.patient,sid,src.ds,g0,g,p0,selected,ledger,'G_C02_BC_CP' if rep==EXT16 else 'G_TRI_REGISTERED',ranges)
        blocks+=bb;support+=ss
    if not reps:
        # A-only controls still retain complete physical parent/motif correspondence.
        from tissue_ledgers import parent_ledger,motif_transitions
        parents,summary=parent_ledger(g0,g,sid);parents.to_parquet(folder/'PARENT_TRANSITIONS.parquet',index=False)
        motif_transitions(g0,g,sid).to_parquet(folder/'MOTIF_TRANSITIONS.parquet',index=False);js(folder/'STRUCTURE_SUMMARY.json',summary)
    pd.DataFrame(blocks).to_csv(folder/'BLOCK_LEDGER.tsv',sep='\t',index=False)
    pd.DataFrame(support).to_csv(folder/'RANGE_SUMMARY.tsv',sep='\t',index=False)
    restore=dict(actual_edit_reversed=True,independent_full_restore=False,model_forwards=0)
    if mask['kind']=='relation':
        # Reverse every saved window decision, then regroup the whole input.
        restored=rel_state('SCIENCE','restore',relation_bind(g),reverse_ops(mask['operations']),sid+'_restore',full=full_restore)
        compare_features(g0.base_features,restored.base_features);assert restored.graph_hash==g0.graph_hash
        restore.update(full_graph_exact=True,full_inputs_exact=True,full_loci_exact=sorted(restored.base_loci)==sorted(g0.base_loci))
        assert restore['full_loci_exact']
        if full_restore:
            pr=predict('SCIENCE','restore',src.patient,sid+'_restore',src.ds,ff,restored,sorted(reps)) if reps else {}
            restore.update(independent_full_restore=True,max_forward_error=check_prediction_equal(p0,pr),model_forwards=len(pr))
        del restored
    else:
        restored_labels=g.labels.copy();restored_labels[restored_labels!=src.states]=src.states[restored_labels!=src.states];assert np.array_equal(restored_labels,src.states)
        restore['exact_label_restore']=True
        if full_restore:
            restored,pr=restore_labels('SCIENCE',src,g,sid+'_restore',g0,ff,sorted(reps))
            restore.update(independent_full_restore=True,full_graph_exact=True,full_inputs_exact=True,max_forward_error=check_prediction_equal(p0,pr),model_forwards=len(pr));del restored
    js(folder/'RESTORE.json',restore)
    # Relation states used by four-state audit need runtime matrices for order replay.
    if mask['kind']=='relation':save_runtime(g,folder)
    responses=[dict(patient_id=src.patient,state_id=sid,model_identity=k,original_eta=p0[k]['eta'],edited_eta=v['eta'],delta_eta=v['eta']-p0[k]['eta'],original_risk730=p0[k]['risk730'],edited_risk730=v['risk730'],delta_risk730=v['risk730']-p0[k]['risk730'],delta_risk730_pp=100*(v['risk730']-p0[k]['risk730']),actual_fraction_S02=mask['actual_fraction_S02']) for k,v in ps.items()]
    pd.DataFrame(responses).to_csv(folder/'RESPONSES.tsv',sep='\t',index=False)
    hashes={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file() and p.name!='COMPLETE.json'}
    done=dict(at=now(),passed=True,patient_id=src.patient,mask=mask,representations=sorted(reps),graph_hash=g.graph_hash,input_hash=g.input_hash,factors=factors,responses=responses,blocks=blocks,restore=restore,sha256=hashes)
    js(folder/'COMPLETE.json',done);say('EXTERNAL_STATE_COMPLETE',patient=src.patient,state_id=sid,models=len(ps));del g;gc.collect();return done

def input_pair(src,g0,p0,ff,plan,ranges):
    pair=plan['C02_C03_pair'];folder=RUN/'datasets/input_pairs'/src.patient;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
    if not pair['applicable']:
        done=dict(passed=True,applicable=False,status='not_common_C02_C03_holder');js(folder/'COMPLETE.json',done);return done
    k=int(pair['k']);assert k>0 and k<=min(pair['N_C02'],pair['N_C03']);rows=[]
    for operation in pair['operations']:
        oid=operation['operation_id'];sid=src.patient+'_'+oid;out=folder/oid;out.mkdir(exist_ok=True)
        if (out/'COMPLETE.json').exists():rows+=read(out/'COMPLETE.json')['responses'];continue
        donor='C02' if oid=='CP02_BC' else 'C03';receiver='EDGE_08' if oid=='CP02_BC' else 'EDGE_16'
        g=object.__new__(type(g0));g.__dict__=g0.__dict__.copy();g.base_features=copy.deepcopy(g0.base_features)
        b=src.ds.bundles[(25,'T',EXT16)];di=b['types'].index(donor);ri=b['types'].index(receiver)
        assert g.base_features['AP_counts'][di]>=k
        g.base_features['AP_counts'][di]-=k;g.base_features['AP_counts'][ri]+=k
        dk,rk=int(src.ds.keys16[di]),int(src.ds.keys16[ri]);g.base_features['AP_all_counts'][dk]-=k;g.base_features['AP_all_counts'][rk]=g.base_features['AP_all_counts'].get(rk,0)+k
        for key in ['area','den','coverage','concentration','valid','empty','opportunities']:assert np.array_equal(g0.base_features[key],g.base_features[key])
        assert sum(g0.base_features['AP_all_counts'].values())==sum(g.base_features['AP_all_counts'].values())
        g.input_hash=feature_hash(g.base_features)
        pp=predict('INPUT_PAIR','scientific',src.patient,sid,src.ds,ff,g,[EXT16]);identity='T/'+EXT16+'/slot25';v=pp[identity]
        with gzip.open(out/'features.pkl.gz','wb',compresslevel=3) as f:pickle.dump(g.base_features,f,protocol=5)
        dump(out/('prediction_'+identity.replace('/','_')+'.pkl'),v)
        # Complete coordinate algebra, with no claim that count transfer is a physical edit.
        coef=src.ds.rawcoef(b,len(v['raw']));terms=(v['raw']-p0[identity]['raw'])*coef;err=abs(terms.sum()-(v['eta']-p0[identity]['eta']));assert err<=1e-10
        coords=[dict(coordinate=b['types'][i%len(b['types'])]+('_A' if i<len(b['types']) else '_P_num'),raw_before=float(p0[identity]['raw'][i]),raw_after=float(v['raw'][i]),raw_coefficient=float(coef[i]),delta_eta=float(terms[i])) for i in range(len(terms))]
        pd.DataFrame(coords).to_parquet(out/'COUNT_LAYER_COORDINATE_LEDGER.parquet',index=False)
        rr,ss=audit(identity,p0[identity],v,ranges,sid,src.patient);pd.DataFrame(rr).to_parquet(out/'RANGE_COORDINATES.parquet',index=False);pd.DataFrame([ss]).to_csv(out/'RANGE_SUMMARY.tsv',sep='\t',index=False)
        back=copy.deepcopy(g.base_features);back['AP_counts'][di]+=k;back['AP_counts'][ri]-=k;back['AP_all_counts'][dk]+=k;back['AP_all_counts'][rk]-=k
        # Missing and explicitly zero count keys are equivalent under exhaustive enumeration.
        for key in list(back['AP_all_counts']):
            if key not in g0.base_features['AP_all_counts'] and back['AP_all_counts'][key]==0:del back['AP_all_counts'][key]
        compare_features(g0.base_features,back)
        row=dict(patient_id=src.patient,operation_id=oid,model_identity=identity,k=k,donor=donor,receiver=receiver,delta_eta=v['eta']-p0[identity]['eta'],delta_risk730_pp=100*(v['risk730']-p0[identity]['risk730']),ledger_error=float(err),input_count_transfer_only=True,physical_instances_claimed=False)
        rows.append(row);js(out/'COMPLETE.json',dict(at=now(),passed=True,responses=[row],exact_inverse_restore=True,input_hash=g.input_hash));del g
    pd.DataFrame(rows).to_csv(folder/'RESPONSES.tsv',sep='\t',index=False);done=dict(at=now(),passed=True,applicable=True,responses=rows);js(folder/'COMPLETE.json',done);return done

def four_audit(src,g0,p0,ff,plan):
    four=plan['four_state'];folder=RUN/'datasets/four_state'/src.patient;folder.mkdir(parents=True,exist_ok=True)
    if not four:return dict(applicable=False)
    if (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
    graphs={};pred={};paths={};identity='T/'+FULL+'/slot25'
    for state,sid in four['states'].items():
        path=RUN/'datasets/originals'/src.patient/'original' if sid=='original' else RUN/'datasets/states'/sid
        paths[state]=str(path);graphs[state]=g0 if state=='00' else graph_from_saved(src,path);pred[state]=p0[identity] if state=='00' else predictions(path)[identity]
    # Run both actual operation orders from saved intermediate states; these are
    # consistency replays of the existing 11 state, never new science queries.
    xz=rel_state('FOUR','consistency_replay',graphs['10'],four['operations_Z'],'XZ_full',full=True)
    zx=rel_state('FOUR','consistency_replay',graphs['01'],four['operations_X'],'ZX_full',full=True)
    for g in [xz,zx]:
        compare_features(graphs['11'].base_features,g.base_features);assert g.graph_hash==graphs['11'].graph_hash
        assert sorted(g.base_loci)==sorted(graphs['11'].base_loci)
    a,b,c=four['nodes'];w=four['witness_window'];witness=[]
    for state,g in graphs.items():
        motif=''.join('0CP'[g.matrices[w][g.pos[w][u],g.pos[w][v]]] for u,v in [(a,b),(a,c),(b,c)])
        assert motif==dict(zip(['00','10','01','11'],['PCC','0CC','PCP','0CP']))[state]
        witness.append(dict(state=state,motif=motif))
    pd.DataFrame(witness).to_csv(folder/'WITNESS_STATES.tsv',sep='\t',index=False)
    eta=np.array([pred[s]['eta'] for s in ['00','10','01','11']]);risk=np.array([pred[s]['risk730'] for s in ['00','10','01','11']]);signs=np.array([1.,-1.,-1.,1.])
    response=dict(patient_id=src.patient,source_id='external_source_hospital_unknown',model_identity=identity,E_CC=float(eta[1]-eta[0]),E_CP=float(eta[3]-eta[2]),I_eta=float(signs@eta),I_risk_pp=float(100*(signs@risk)))
    pd.DataFrame([response]).to_csv(folder/'RESPONSES.tsv',sep='\t',index=False)
    target=dict(support_identity=four['support_identity'],nodes=four['nodes'],witness_window=w,operations={'X':four['operations_X'],'Z':four['operations_Z']})
    js(folder/'TARGET_LOCK.json',dict(target=target))
    js(folder/'STATE_PATHS.json',paths)
    done=dict(at=now(),passed=True,applicable=True,XZ_ZX_full_state_equal=True,response=response,paths=paths,target_lock=str(folder/'TARGET_LOCK.json'),no_new_scientific_queries=True)
    js(folder/'COMPLETE.json',done);return done

def execute_patient(patient):
    verify_locks();dest=RUN/'datasets/science'/patient;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'COMPLETE.json').exists():return read(dest/'COMPLETE.json')
    lock=read(RUN/'locks/QUERY_LOCK.json');plan=next(p for p in lock['cases'] if p['patient_id']==patient)
    assert read(RUN/'datasets/design'/(patient+'.json'))==plan
    assert sha(plan['geometry_path'])==plan['geometry_sha256'] and sha(RUN/'datasets/inputs'/patient/'ENCODING_COMPLETE.json')==plan['encoding_receipt_sha256']
    src,g0,m=original(patient);p0=predictions(RUN/'datasets/originals'/patient/'original');assert len(p0)==2
    ff=fast_forward_install(FrozenForward(src.ds));ff.clinical=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('T attempted clinical access'))
    ranges=load(RUN/'inputs/frozen_input_ranges.pkl');needs=model_representations(plan);full_restores=set()
    for method,seed in [('M19',20261015),('W',None)]:
        candidates=[r for r in plan['tissue_aliases'] if r['method']==method and r['seed']==seed and r['state_id']!='original']
        if candidates:full_restores.add(max(candidates,key=lambda r:r['q'])['state_id'])
    if plan['four_state']:full_restores.add(plan['four_state']['states']['11'])
    full_restores.update(plan['C02_graph'][a+'_state_id'] for a in ['target','matched'] if plan['C02_graph'].get(a+'_state_id'))
    states=[];seen=set();failures=[]
    for mask in plan['masks']:
        if mask['mask_id'] in seen:continue
        seen.add(mask['mask_id'])
        try:states.append(execute_state(src,g0,p0,ff,mask,needs[mask['mask_id']],ranges,mask['mask_id'] in full_restores))
        except Exception as e:
            failure=dict(at=now(),patient_id=patient,state_id=mask['mask_id'],branch='physical_state',error=repr(e),traceback=traceback.format_exc(),technical_failure_not_zero=True)
            failures.append(failure);js(RUN/'datasets/states'/mask['mask_id']/'FAILED.json',failure)
        js(dest/'PROGRESS.json',dict(at=now(),patient_id=patient,states_accepted=len(states),states_planned=len(seen),last_state=mask['mask_id']))
    pair={};four={}
    for branch in ['input_pair','four_state']:
        try:
            if branch=='input_pair':pair=input_pair(src,g0,p0,ff,plan,ranges)
            else:four=four_audit(src,g0,p0,ff,plan)
        except Exception as e:
            failure=dict(at=now(),patient_id=patient,branch=branch,error=repr(e),traceback=traceback.format_exc(),technical_failure_not_zero=True);failures.append(failure);js(dest/(branch+'_FAILED.json'),failure)
    # M1 consumes saved four states only; this has zero graph/forward calls.
    m1='not_applicable'
    if four.get('applicable'):
        try:
            from external_mechanism import trace_four
            trace_four(patient,four);m1='passed'
        except Exception as e:
            m1='technical_failure_independent_readout_branch';js(dest/'M1_FAILED.json',dict(at=now(),error=repr(e),traceback=traceback.format_exc(),new_graph_states=0,new_risk_forwards=0))
    done=dict(at=now(),passed=not failures and m1!='technical_failure_independent_readout_branch',all_independent_states_attempted=True,patient_id=patient,unique_graph_states=len(states),risk_forwards=sum(len(s['responses']) for s in states)+(len(pair.get('responses',[]))),four_state=four.get('applicable',False),C02_C03_pair=pair.get('applicable',False),A_applicable=plan['AB_applicable'],M1=m1,failures=failures,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CT='pending',OS='pending',T='sensitivity_only')
    js(dest/'COMPLETE.json',done);say('EXTERNAL_SCIENCE_PATIENT_COMPLETE',**done);return done

def run(patient):
    try:return execute_patient(patient)
    except Exception as e:
        root=RUN/'datasets/science'/patient;root.mkdir(parents=True,exist_ok=True);js(root/'FAILED.json',dict(at=now(),patient_id=patient,error=repr(e),traceback=traceback.format_exc(),technical_failure_not_zero=True));raise
