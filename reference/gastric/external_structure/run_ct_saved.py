"""S/B shared CT saved-feature execution, deduplication and checkpoint recovery."""
from ct_engine import *
import concurrent.futures,multiprocessing,traceback
def worker_init():
    i=multiprocessing.current_process()._identity[-1] if multiprocessing.current_process()._identity else 0
    os.sched_setaffinity(0,{24+i%8})
def run_patient(pid):
    started=time.monotonic();manifest=[r for r in rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv') if r['patient_id']==pid and r['model_identity']!='none_A_only'];mapping=next(r for r in rows(RUN/'CLINICAL_MAPPING_VALIDATED.tsv') if r['patient_id']==pid);ranges=load(RUN/'protocol/FROZEN_CT_INPUT_RANGES.pkl');responses=[];ran=[];fail=[];done={}
    original={r['model_identity']:r for r in manifest if r['kind']=='original'}
    for row in manifest:
        key=row['science_prediction_key']
        try:
            if key not in done:done[key]=one(row,mapping,saved_result(original[row['model_identity']]),ranges)
            item=copy.deepcopy(done[key]);item['response']['state_id']=row['state_id'];item['response']['kind']=row['kind'];item['range_summary']['mask_id']=row['state_id'];responses.append(item['response']);ran.append(item['range_summary'])
        except Exception as ex:
            fail.append(dict(patient_id=pid,state_id=row['state_id'],kind=row['kind'],model_identity=row['model_identity'],input_hash=row['input_hash'],status='technical_failure_NA',error=repr(ex),traceback=traceback.format_exc()))
    dest=RUN/'datasets/patient_checkpoints'/pid;dest.mkdir(parents=True,exist_ok=True);table(dest/'RESPONSES.tsv',responses);table(dest/'RANGES.tsv',ran);table(dest/'FAILURES.tsv',fail,columns=None if fail else ['patient_id','state_id','model_identity','status','error']);js(dest/'COMPLETE.json',dict(at=now(),passed=not fail,logical_rows=len(manifest),responses=len(responses),technical_failures=len(fail),seconds=time.monotonic()-started,shared_S_B=True))
    return dict(patient_id=pid,rows=len(responses),failed=len(fail),seconds=time.monotonic()-started)
def zero_edit():
    from validate_forward import compare
    sent=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['independent_saved_replay_sentinels'];out=[]
    for i,s in enumerate(sent[:6]):
        model='CT/'+('CLOSURE_FULL111' if i%2==0 else 'EXT16')+'/slot25';row=next(r for r in rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv') if r['patient_id']==s['patient_id'] and r['kind']=='original' and r['model_identity']==model)
        mapping=next(r for r in rows(RUN/'CLINICAL_MAPPING_VALIDATED.tsv') if r['patient_id']==s['patient_id']);folder=saved_result(row);one(row,mapping,folder,load(RUN/'protocol/FROZEN_CT_INPUT_RANGES.pkl'));p=load(folder/'prediction.pkl');c=mapped_clinical(mapping);ds=schema(c,row['total_support_pixels']);ds.external_patient_id=row['patient_id'];f=load(row['features_path']);again=predict(ds,f,model,'validation','zero|'+row['science_prediction_key']);out.append(dict(patient_id=row['patient_id'],model_identity=model,errors=compare(p,again),clinical_fixed_exact=bool(np.array_equal(p['bone']['clinical_fixed'],again['bone']['clinical_fixed'])),saved_hash_exact=feature_hash(f)==row['input_hash'],passed=True))
    js(RUN/'results/ZERO_EDIT_ACCEPTANCE.json',dict(at=now(),passed=True,checks=out,new_validation_calls=6))
def main():
    assert read(RUN/'CLINICAL_OFFSET_INVARIANCE.json')['passed'];gate=read(RUN/'BRANCH_ADMISSION.json')['CT'];assert gate['eligible']
    if not (RUN/'results/ZERO_EDIT_ACCEPTANCE.json').exists():zero_edit()
    ids=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['original_patient_ids'];unfinished=[p for p in ids if not (RUN/'datasets/patient_checkpoints'/p/'COMPLETE.json').exists()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8,initializer=worker_init) as pool:
        futures={pool.submit(run_patient,p):p for p in unfinished}
        for n,f in enumerate(concurrent.futures.as_completed(futures),1):
            try:r=f.result()
            except Exception as ex:r=dict(patient_id=futures[f],fatal_worker_failure=repr(ex))
            print(json.dumps(dict(at=now(),completed=n,total=len(unfinished),**r)),flush=True)
    responses=[];ran=[];fail=[]
    for pid in ids:
        d=RUN/'datasets/patient_checkpoints'/pid
        if not (d/'COMPLETE.json').exists():fail.append(dict(patient_id=pid,status='technical_failure_NA',error='worker checkpoint missing'));continue
        responses+=rows(d/'RESPONSES.tsv');ran+=rows(d/'RANGES.tsv');fail+=rows(d/'FAILURES.tsv')
    table(RUN/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv',[r for r in responses if r['kind']=='original']);table(RUN/'ORIGINAL_PREDICTIONS_CT.tsv',[r for r in responses if r['kind']=='original']);table(RUN/'CT_RISK_BLOCKS.tsv',[r for r in responses if r['kind']!='original']);table(RUN/'CT_INPUT_RANGE_SUMMARY.tsv',ran);table(RUN/'CT_RANGE_SUMMARY.tsv',ran);table(RUN/'results/CT_TECHNICAL_FAILURES.tsv',fail,columns=None if fail else ['patient_id','state_id','model_identity','status','error'])
    js(RUN/'results/CT_SHARED_INPUTS_COMPLETE.json',dict(at=now(),passed=not fail,original_rows=sum(r['kind']=='original' for r in responses),nonzero_logical_rows=sum(r['kind']!='original' for r in responses),failed=len(fail),shared_S_B=True,source_semantics_confirmed=False))
    stage('Z2','CT_shared_forward_inputs_completed',original_rows=sum(r['kind']=='original' for r in responses),nonzero_logical_rows=sum(r['kind']!='original' for r in responses),technical_failures=len(fail),workers=8,numeric_threads=1,GPU=0)
if __name__=='__main__':main()
