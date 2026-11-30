"""Z2/Z3 registered CT structure, M1/M2 and table-mapped risk aggregation."""
from ct_analysis import primary,interval
from common4 import *
from ct_engine import saved_result
from mechanism_adapter import prepare_protocol,trace,cancellation
import shutil,concurrent.futures,multiprocessing,traceback
def worker_init():
    i=multiprocessing.current_process()._identity[-1] if multiprocessing.current_process()._identity else 0;os.sched_setaffinity(0,{32+i%8})
def trace_patient(plan):
    pid=plan['patient_id'];dest=RUN/'datasets/M1'/pid
    if (dest/'COMPLETE.json').exists():return read(dest/'COMPLETE.json')
    manifest=rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv');lookup={(r['state_id'],r['model_identity']):r for r in manifest if r['patient_id']==pid and r['model_identity']!='none_A_only'};root=RUN/'datasets/four_views'/pid;root.mkdir(parents=True,exist_ok=True);eta={};risk={}
    for state,sid in plan['four_state']['states'].items():
        row=lookup[(sid,'CT/CLOSURE_FULL111/slot25')];p=load(saved_result(row)/'prediction.pkl');eta[state]=p['eta'];risk[state]=p['risk730'];view=root/state;view.mkdir(exist_ok=True)
        for source in Path(row['folder']).iterdir():
            if source.is_file() and source.name!='COMPLETE.json':
                link=view/source.name
                if not link.exists():link.symlink_to(source)
        link=view/'prediction_CT_CLOSURE_FULL111_slot25.pkl'
        if not link.exists():link.symlink_to(saved_result(row)/'prediction.pkl')
    response=dict(patient_id=pid,model_identity='CT/CLOSURE_FULL111/slot25',E_CC=eta['10']-eta['00'],E_CP=eta['11']-eta['01'],I_eta=eta['11']-eta['01']-eta['10']+eta['00'],I_risk_pp=100*(risk['11']-risk['01']-risk['10']+risk['00']))
    oldroot=EXT/'datasets/four_state'/pid;shutil.copy2(oldroot/'WITNESS_STATES.tsv',root/'WITNESS_STATES.tsv');table(root/'RESPONSES.tsv',[response]);lock=oldroot/'TARGET_LOCK.json'
    receipt=trace(dict(patient_id=pid,source_id='hospital_unknown',saved_state_root=str(root),original_lock=str(lock),original_support_identity=read(lock)['target']['support_identity']))
    return dict(receipt,patient_id=pid)
def load_responses():
    manifest=rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv');lookup={(r['patient_id'],r['state_id'],r['model_identity']):r for r in manifest if r['model_identity']!='none_A_only'}
    responses=rows(RUN/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv')+rows(RUN/'CT_RISK_BLOCKS.tsv');response={(r['patient_id'],r['state_id'],r['model_identity']):r for r in responses};return lookup,response
def main():
    assert read(RUN/'CLINICAL_OFFSET_INVARIANCE.json')['passed'];plans=read(SOURCE/'locks/QUERY_LOCK.json')['cases'];lookup,response=load_responses();risks=frame(RUN/'CT_RISK_BLOCKS.tsv');original=frame(RUN/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv');range_map={(r['patient_id'],r['mask_id'],r['model_identity']):r for r in rows(RUN/'CT_INPUT_RANGE_SUMMARY.tsv')};patients=[];paths=[];structures=[];four=[];logical=[];transfers=[]
    for p in plans:
        pid=p['patient_id']
        if p['AB_applicable']:
            d=risks[risks.patient_id.eq(pid)&risks.model_identity.eq('CT/CLOSURE_FULL111/slot25')];values=dict(zip(d.state_id,d.delta_risk730_pp/100));v,pp=primary(p,values);v['D_B_CT_table']=v.pop('D_B_CT');v['evidence_identity']='table_mapped_CT';v['source_semantics_confirmed']=False;v['all_original_queries_within']=all(str(range_map.get((pid,s,'CT/CLOSURE_FULL111/slot25'),{}).get('both_before_after_within_range','False'))=='True' for s in {q['state_id'] for q in p['tissue_aliases']}|{'original'});patients.append(v)
            paths += [dict(patient_id=pid,**v,evidence_identity='table_mapped_CT') for v in pp]
        def get(sid,model):return response.get((pid,sid,model))
        def register(sid,model,task,**kw):
            r=get(sid,model)
            if r is None:
                missing=dict(patient_id=pid,state_id=sid,model_identity=model,task=task,status='technical_failure_NA',delta_eta=None,delta_risk730_pp=None,evidence_identity='clinical_offset_invariant');structures.append(missing);return None
            r=dict(r,task=task,evidence_identity='clinical_offset_invariant',risk_evidence_identity='table_mapped_CT',**kw);structures.append(r);return r
        for q in p['edge_queries']:
            if q.get('state_id'):
                r=register(q['state_id'],'CT/CLOSURE_FULL111/slot25','G_TRI_'+q['background']+'_OPEN')
                if r:logical.append(dict(r,q=1,seed='fixed_locked_edge'))
        for arm in ['target','matched']:
            sid=p['C02_graph'].get(arm+'_state_id')
            if sid:
                r=register(sid,'CT/EXT16/slot25','G_C02_BC_CP/'+arm)
                if r:logical.append(dict(r,q=1,seed='fixed_locked_edge'))
        if p['C02_C03_pair']['applicable']:
            for op in p['C02_C03_pair']['operations']:
                operation=op['operation_id'];sid=pid+'_'+operation;r=register(sid,'CT/EXT16/slot25',operation,k=p['C02_C03_pair']['k'],input_transfer_only=True)
                if not r:continue
                row=lookup[(pid,sid,'CT/EXT16/slot25')];origrow=lookup[(pid,'original','CT/EXT16/slot25')];f0=load(origrow['features_path']);f1=load(row['features_path']);pr0=load(saved_result(origrow)/'prediction.pkl');pr1=load(saved_result(row)/'prediction.pkl');bundle=load(next(m['path'] for m in rows(RUN/'protocol/MODELS.tsv') if m['model_identity']=='CT/EXT16/slot25'));types=bundle['types'];n=len(types);coef=np.zeros(len(pr0['raw']));st=bundle['state'];coef[st['keep']]=bundle['beta']/st['scale']
                for pos in st.get('zero_design_positions',[]):coef[st['keep'][pos]]=0
                for role,name in [('source',op['source']),('receiver',op['target'])]:
                    j=types.index(name);count0=int(f0['AP_counts'][j]);count1=int(f1['AP_counts'][j]);contribution=float(((pr1['raw']-pr0['raw'])*coef)[[j,j+n]].sum());transfers.append(dict(patient_id=pid,operation_id=operation,k=p['C02_C03_pair']['k'],role=role,type=name,count_before=count0,count_after=count1,count_change=count1-count0,delta_eta_component=contribution,evidence_identity='clinical_offset_invariant',legacy_block_label='other_AP_or_composition' if operation=='CP03_BC' else 'target_block',legacy_block_does_not_negate_target_structure_role=True,input_transfer_only=True))
                assert abs(sum(v['delta_eta_component'] for v in transfers if v['patient_id']==pid and v['operation_id']==operation)-float(r['delta_eta']))<=1e-10
        for q in p['tissue_aliases']:
            r=get(q['state_id'],'CT/CLOSURE_FULL111/slot25')
            if r:logical.append(dict(r,task=q['method'],q=q['q'],seed=q['seed']))
        if p['four_state']:
            sr={s:get(sid,'CT/CLOSURE_FULL111/slot25') for s,sid in p['four_state']['states'].items()}
            if not all(sr.values()):four.append(dict(patient_id=pid,status='technical_failure_NA',evidence_identity='clinical_offset_invariant'));continue
            eta={s:float(r['eta']) for s,r in sr.items()};g={s:float(r['tissue_eta']) for s,r in sr.items()};cl=[float(r['clinical_offset']) for r in sr.values()];assert len(set(cl))==1
            ecc=eta['10']-eta['00'];ecp=eta['11']-eta['01'];interaction=ecp-ecc;direct=g['11']-g['01']-g['10']+g['00'];assert abs(interaction-direct)<=1e-10
            four.append(dict(patient_id=pid,status='complete',model_identity='CT/CLOSURE_FULL111/slot25',E_CC=ecc,E_CP=ecp,I_eta=interaction,I_eta_direct_tissue=direct,clinical_fixed_Q=0.,clinical_cancellation_error=abs(interaction-direct),evidence_identity='clinical_offset_invariant',source_semantics_confirmed=False,**{'eta'+s:eta[s] for s in eta},**{'tissue_eta'+s:g[s] for s in g}))
    table(RUN/'PATIENT_B_CT_TABLE.tsv',patients);table(RUN/'results/CT_EFFICIENCY_PATHS.tsv',paths);table(RUN/'CT_STRUCTURAL_ETA.tsv',structures);table(RUN/'CT_FOUR_STATE.tsv',four);table(RUN/'results/CT_C02_C03_SOURCE_RECEIVER.tsv',transfers)
    physical=risks[risks.kind.eq('physical_graph')].copy();physical=cancellation(physical);table(RUN/'results/CT_M2_ALL_PHYSICAL_STATES.parquet',physical)
    ld=pd.DataFrame(logical)
    for b in ['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']:ld[b]=pd.to_numeric(ld[b])
    ld['delta_risk730_pp']=pd.to_numeric(ld['delta_risk730_pp'])
    ld['seed']=ld.seed.astype(str)
    ld=cancellation(ld);table(RUN/'results/CT_M2_LOGICAL_SEEDS.parquet',ld)
    numeric=['K','C_abs','sum_abs','d_total','d_accompanying','positive_total','negative_total','small_components','directed_disagreement','directed_target_total_near_zero','raw_sign_disagreement','delta_risk730_pp','target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags'];patient_m2=ld.groupby(['patient_id','task','q','model_identity'],as_index=False)[numeric].mean();patient_m2['readout']='M2';patient_m2['evidence_identity']='clinical_offset_invariant';table(RUN/'results/CT_M2_PATIENT_METRICS.tsv',patient_m2)
    b=interval([r['D_B_CT_table'] for r in patients],[r['patient_id'] for r in patients],'D_B_CT_table');b.update(primary_family_size=2,evidence_identity='table_mapped_CT',source_semantics_confirmed=False,support=bool(b['n']>=20 and b['lower'] is not None and b['lower']>0));js(RUN/'results/B_PRIMARY_ESTIMATE.json',b)
    endpoints=[b];within=[r for r in patients if r['all_original_queries_within']];endpoints.append(interval([r['D_B_CT_table'] for r in within],[r['patient_id'] for r in within],'D_B_CT_table_common_marginal_range',.95))
    st=pd.DataFrame(structures);st=st[st.status.eq('complete')]
    for task,d in st.groupby('task'):
        for metric in ['delta_eta','delta_risk730_pp']:endpoints.append(interval(pd.to_numeric(d[metric]),d.patient_id,task+'_'+metric,.95))
    fd=pd.DataFrame(four);fd=fd[fd.status.eq('complete')]
    for metric in ['E_CC','E_CP','I_eta']:endpoints.append(interval(fd[metric],fd.patient_id,'four_state_'+metric,.95))
    for left,right,label in [('CP02_BC','CP03_BC','C02_minus_C03_common_k'),('G_C02_BC_CP/target','G_C02_BC_CP/matched','C02_target_minus_matched'),('G_TRI_PCC_OPEN','G_TRI_PCP_OPEN','PCC_minus_PCP_common_holder'),('G_TRI_PCP_OPEN','G_TRI_PPP_OPEN','PCP_minus_PPP_common_holder'),('G_TRI_PCC_OPEN','G_TRI_PPP_OPEN','PCC_minus_PPP_common_holder')]:
        for metric in ['delta_eta','delta_risk730_pp']:
            pv=st[st.task.isin([left,right])].pivot(index='patient_id',columns='task',values=metric)
            if left in pv and right in pv:
                pv=pv.dropna();endpoints.append(interval(pd.to_numeric(pv[left])-pd.to_numeric(pv[right]),pv.index,label+'_'+metric,.95))
    for task,d in patient_m2[patient_m2.task.isin(['G_C02_BC_CP/target','G_TRI_PCC_OPEN','G_TRI_PCP_OPEN','G_TRI_PPP_OPEN'])].groupby('task'):endpoints.append(interval(d.K,d.patient_id,'M2_'+task+'_K',.95))
    table(RUN/'results/CT_ENDPOINT_ESTIMATES.tsv',endpoints)
    prepare_protocol();fail=[];targets=[p for p in plans if p['four_state']]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8,initializer=worker_init) as pool:
        futures={pool.submit(trace_patient,p):p['patient_id'] for p in targets}
        for i,f in enumerate(concurrent.futures.as_completed(futures),1):
            try:f.result();print(json.dumps(dict(at=now(),M1_complete=i,total=len(targets),patient_id=futures[f])),flush=True)
            except Exception as ex:fail.append(dict(patient_id=futures[f],status='technical_failure_NA',error=repr(ex),traceback=traceback.format_exc()));print(json.dumps(fail[-1]),flush=True)
    mechanisms=[]
    for p in targets:
        dest=RUN/'datasets/M1'/p['patient_id']
        if (dest/'COMPLETE.json').exists():mechanisms += [dict(r,readout='M1',task='four_state_M1',evidence_identity='clinical_offset_invariant') for r in rows(dest/'MECHANISM_LEDGER.tsv')]
    table(RUN/'CT_M1_M2.tsv',mechanisms+patient_m2.to_dict('records'));table(RUN/'results/CT_M1_FAILURES.tsv',fail,columns=None if fail else ['patient_id','status','error'])
    js(RUN/'results/S_STRUCTURES_COMPLETE.json',dict(at=now(),passed=not fail,M1_patients=len(targets)-len(fail),four_state_patients=len(fd),technical_failures=len(fail),evidence_identity='clinical_offset_invariant',T_substituted_for_CT=False,new_model_calls=0))
    stage('Z3','CT_structure_and_table_mapped_B_aggregated',B_primary=b,structural_M1_failures=len(fail),primary_family_size=2,OS_does_not_restrict_B=True)
if __name__=='__main__':main()
