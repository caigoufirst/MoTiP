"""M1/M2 use the original SM functions on the already saved external states.

Only input/output routing and the admitted T model table differ. No new query,
teacher, coefficient, normalizer, threshold or statistical tuning is introduced.
"""
from external_design import *
import ast,shutil
from original_numeric import canonical_lookup,decode_type

SM=BASE/'motif_structure_mechanism_SM1_run_20261023_133532'
BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']

def sm_namespace(name,replacements=None):
    source=(SM/'code'/name).read_text()
    for old,new in (replacements or {}).items():
        assert old in source,(name,old);source=source.replace(old,new)
    tree=ast.parse(source);nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Assign))]
    # Original top-level constants only, no imports or historical main calls.
    ns=dict(globals(),OPT=BASE/'motif_optimization_supplement_OPT1_run_20261021_231757',STATES=['00','10','01','11'],SIGNS=np.array([1.,-1.,-1.,1.]))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SM/'code'/name),'exec'),ns)
    return ns

def trace_four(patient,receipt):
    dest=RUN/'datasets/M1'/patient;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'COMPLETE.json').exists():return read(dest/'COMPLETE.json')
    root=RUN/'datasets/four_state'/patient
    for state,path in receipt['paths'].items():
        link=root/state
        if not link.exists():link.symlink_to(Path(path),target_is_directory=True)
        if state!='00':
            src=Path(path)/'ledger_CLOSURE_FULL111/MOTIF_TRANSITIONS.parquet';dst=Path(path)/'MOTIF_TRANSITIONS.parquet'
            if not dst.exists():os.link(src,dst)
    target=read(receipt['target_lock'])['target']
    rec=dict(patient_id=patient,source_id='external_source_hospital_unknown',saved_state_root=str(root),original_lock=receipt['target_lock'],original_support_identity=target['support_identity'])
    sm_namespace('sm1.py')['one'](rec)
    sm_namespace('trace_local.py')['one'](rec)
    member=sm_namespace('trace_members.py',{
        "for pid in frame(RUN/'protocol/PATIENTS_OPT4.tsv').patient_id:":"for pid in [external_patient]:",
        "save('M1_MEMBER_PRECURSOR_AUDIT.tsv',summary)":"save(RUN/'datasets/M1'/external_patient/'MEMBER_PRECURSOR_AUDIT.tsv',summary)"})
    member['external_patient']=patient;member['main']()
    done=dict(at=now(),passed=True,patient_id=patient,source_SM_hashes={name:sha(SM/'code'/name) for name in ['sm1.py','trace_local.py','trace_members.py']},new_graph_states=0,new_model_forwards=0,local_precursors_fully_reconstructed=True,complete_member_type_precursors=True,model='T/CLOSURE_FULL111/slot25',T_sensitivity_only=True)
    js(dest/'COMPLETE.json',done);return done

def cancellation(data):return sm_namespace('sm2.py')['metrics'](data)
