"""CT M1/M2 on existing saved states, using unchanged SM calculation bodies."""
from common4 import *
from frozen_api import canonical_lookup
import shutil
SM=BASE/'motif_structure_mechanism_SM1_run_20261023_133532'
OPT=BASE/'motif_optimization_supplement_OPT1_run_20261021_231757'
BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']
VIEWS=['C','P','U']
tree=ast.parse((EXT/'code/original_numeric.py').read_text());exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='decode_type'],type_ignores=[]),str(EXT/'code/original_numeric.py'),'exec'),globals())
def save(p,data):return table(Path(p) if Path(p).is_absolute() else RUN/'results'/p,data)
def track(p):return Path(p)
def say(event,**kw):print(json.dumps(clean(dict(event=event,at=now(),**kw))),flush=True)
def namespace(name,replacements=None):
    p=SM/'code'/name;source=p.read_text()
    for old,new in (replacements or {}).items():assert old in source;source=source.replace(old,new)
    tree=ast.parse(source);nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Assign))];ns=dict(globals(),OUT=RUN/'results')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns);return ns
def prepare_protocol():
    refs=frame(SM/'protocol/MODEL_REFERENCES.tsv');refs=refs[refs.model_identity.eq('CT/CLOSURE_FULL111/slot25')];assert len(refs)==1
    table(RUN/'protocol/MODEL_REFERENCES.tsv',refs)
    shutil.copy2(SM/'protocol/UPSTREAM_GRAPH_CONFIG.json',RUN/'protocol/UPSTREAM_GRAPH_CONFIG.json')
    table(RUN/'protocol/PATIENTS_OPT4.tsv',[dict(patient_id=r['patient_id']) for r in read(SOURCE/'locks/QUERY_LOCK.json')['cases'] if r['four_state']])
def trace(record):
    namespace('sm1.py')['one'](record)
    namespace('trace_local.py')['one'](record)
    member=namespace('trace_members.py',{"for pid in frame(RUN/'protocol/PATIENTS_OPT4.tsv').patient_id:":"for pid in [external_patient]:","save('M1_MEMBER_PRECURSOR_AUDIT.tsv',summary)":"save(RUN/'datasets/M1'/external_patient/'MEMBER_PRECURSOR_AUDIT.tsv',summary)"});member['external_patient']=record['patient_id'];member['main']()
    folder=RUN/'datasets/M1'/record['patient_id'];receipt=dict(at=now(),passed=True,model_identity='CT/CLOSURE_FULL111/slot25',new_graphs=0,new_forwards=0,source_SM_hashes={name:sha(SM/'code'/name) for name in ['sm1.py','trace_local.py','trace_members.py']})
    js(folder/'COMPLETE.json',receipt);return receipt
def validate_historical():
    prepare_protocol();record=frame(SM/'protocol/PATIENTS_OPT4.tsv').iloc[0].to_dict();trace(record)
    d=frame(RUN/'datasets/M1'/record['patient_id']/'COORDINATE_LEDGER.parquet');old=frame(SM/'datasets/M1'/record['patient_id']/'COORDINATE_LEDGER.parquet');old=old[old.model_identity.eq('CT/CLOSURE_FULL111/slot25')]
    keys=['model_identity','block','coordinate'];a=d.sort_values(keys).reset_index(drop=True);b=old.sort_values(keys).reset_index(drop=True);assert a[keys].equals(b[keys]);err=float(np.abs(a.I_component-b.I_component).max());assert err<=1e-10
    local=frame(RUN/'datasets/M1'/record['patient_id']/'LOCAL_PRECURSOR_VALIDATION.tsv')
    js(RUN/'results/CT_MECHANISM_ADAPTER_ACCEPTANCE.json',dict(at=now(),passed=True,historical_patient=record['patient_id'],model_identity='CT/CLOSURE_FULL111/slot25',coordinates=len(a),max_contribution_error=err,local_precursor_validation=local.to_dict('records'),new_graphs=0,new_forwards=0,source_routing_only=True,external_CT_M1_executed=False))
def cancellation(data):return namespace('sm2.py')['metrics'](data)
def run_registered_structures(plans,gate):
    structures=[];mechanisms=[]
    if gate['status']!='admitted':
        for p in plans:
            pid=p['patient_id']
            for q in p['edge_queries']:
                if q.get('state_id'):structures.append(dict(patient_id=pid,task='G_TRI_'+q['background']+'_OPEN',model_identity='CT/CLOSURE_FULL111/slot25',state_id=q['state_id'],status='pending_source_semantics'))
            for arm in ['target','matched']:
                sid=p['C02_graph'].get(arm+'_state_id')
                if sid:structures.append(dict(patient_id=pid,task='G_C02_BC_CP/'+arm,model_identity='CT/EXT16/slot25',state_id=sid,status='pending_source_semantics'))
            if p['C02_C03_pair']['applicable']:
                for op in ['CP02_BC','CP03_BC']:structures.append(dict(patient_id=pid,task=op,model_identity='CT/EXT16/slot25',k=p['C02_C03_pair']['k'],status='pending_source_semantics',input_transfer_only=True))
            if p['four_state']:
                structures.append(dict(patient_id=pid,task='four_state',model_identity='CT/CLOSURE_FULL111/slot25',status='pending_source_semantics',E_CC=None,E_CP=None,I_eta=None,I_risk_pp=None));mechanisms.append(dict(patient_id=pid,task='M1',status='pending_source_semantics',I_eta=None))
        for r in rows(EXT/'results/RISK_BLOCKS.tsv'):mechanisms.append(dict(patient_id=r['patient_id'],task='M2',model_identity=r['model_identity'].replace('T/','CT/',1),status='pending_source_semantics',K=None))
        return structures,mechanisms
    from ct_engine import saved_result
    manifest=rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv');lookup={(r['patient_id'],r['state_id'],r['model_identity']):r for r in manifest if r['model_identity']!='none_A_only'}
    def result(pid,sid,model):
        row=lookup[(pid,sid,model)];done=read(saved_result(row)/'COMPLETE.json');done['response']['state_id']=sid;done['response']['kind']=row['kind'];return row,load(saved_result(row)/'prediction.pkl'),done
    logical=[]
    for p in plans:
        pid=p['patient_id']
        if pid not in gate['patients_admitted']:continue
        for q in p['edge_queries']:
            if q.get('state_id'):
                row,_,rr=result(pid,q['state_id'],'CT/CLOSURE_FULL111/slot25');r=rr['response'];structures.append(dict(r,task='G_TRI_'+q['background']+'_OPEN',status='complete'));logical.append(dict(r,task='G_TRI_'+q['background']+'_OPEN',q=1,seed=2026101701))
        for arm in ['target','matched']:
            sid=p['C02_graph'].get(arm+'_state_id')
            if sid:
                _,_,rr=result(pid,sid,'CT/EXT16/slot25');r=rr['response'];structures.append(dict(r,task='G_C02_BC_CP/'+arm,status='complete'));logical.append(dict(r,task='G_C02_BC_CP/'+arm,q=1,seed=2026101701))
        if p['C02_C03_pair']['applicable']:
            for op in ['CP02_BC','CP03_BC']:
                _,_,rr=result(pid,pid+'_'+op,'CT/EXT16/slot25');structures.append(dict(rr['response'],task=op,status='complete',k=p['C02_C03_pair']['k'],input_transfer_only=True))
        for q in p['tissue_aliases']:
            if q['state_id']=='original':r=dict(patient_id=pid,state_id='original',**{b:0. for b in BLOCKS},delta_risk730_pp=0.)
            else:_,_,rr=result(pid,q['state_id'],'CT/CLOSURE_FULL111/slot25');r=rr['response']
            logical.append(dict(r,task=q['method'],q=q['q'],seed=q['seed']))
        if p['four_state']:
            preds={};srcs={}
            for state,sid in p['four_state']['states'].items():srcs[state],preds[state],_=result(pid,sid,'CT/CLOSURE_FULL111/slot25')
            eta={s:v['eta'] for s,v in preds.items()};risk={s:v['risk730'] for s,v in preds.items()};ecc=eta['10']-eta['00'];ecp=eta['11']-eta['01'];response=dict(patient_id=pid,model_identity='CT/CLOSURE_FULL111/slot25',E_CC=ecc,E_CP=ecp,I_eta=ecp-ecc,I_risk_pp=100*(risk['11']-risk['01']-risk['10']+risk['00']))
            structures.append(dict(response,task='four_state',status='complete'))
            root=RUN/'datasets/four_views'/pid;root.mkdir(parents=True,exist_ok=True)
            for state,row in srcs.items():
                dest=root/state;dest.mkdir(exist_ok=True)
                for source in Path(row['folder']).iterdir():
                    if source.is_file() and source.name not in ['COMPLETE.json']:
                        link=dest/source.name
                        if not link.exists():link.symlink_to(source)
                target=dest/'prediction_CT_CLOSURE_FULL111_slot25.pkl'
                if not target.exists():target.symlink_to(saved_result(row)/'prediction.pkl')
            oldroot=EXT/'datasets/four_state'/pid
            shutil.copy2(oldroot/'WITNESS_STATES.tsv',root/'WITNESS_STATES.tsv');table(root/'RESPONSES.tsv',[response]);lock=oldroot/'TARGET_LOCK.json';support=read(lock)['target']['support_identity']
            trace(dict(patient_id=pid,source_id='unknown_hospital',saved_state_root=str(root),original_lock=str(lock),original_support_identity=support));mechanisms.append(dict(response,task='M1',status='complete'))
    if logical:
        d=cancellation(pd.DataFrame(logical));table(RUN/'results/CT_M2_LOGICAL_SEEDS.parquet',d)
        num=[c for c in ['K','C_abs','sum_abs','d_total','d_accompanying',*BLOCKS] if c in d]
        pat=d.groupby(['patient_id','task','q'],as_index=False)[num].mean();mechanisms += [dict(r,status='complete',readout='M2') for r in pat.to_dict('records')]
    return structures,mechanisms
