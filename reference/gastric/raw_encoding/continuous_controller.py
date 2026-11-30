"""Continuous stage progression. No routine X1 stop; only explicit dependency gates."""
from runlib import *
import subprocess,time,shutil

def launch(name,code,env=None):
    out=(RUN/'logs'/(name+'.log')).open('a');p=subprocess.Popen(['bash',str(LAUNCHER)],env=dict(os.environ,**(env or {})),stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,text=True)
    p.stdin.write(code);p.stdin.close();out.close();return p
def external_code(module,call):return 'import sys\nsys.path.insert(0,'+repr(str(RUN/'code'))+')\nfrom '+module+' import '+call.split('(')[0]+'\n'+call+'\n'
def ext_runtime_code(module,call):return 'import sys\nsys.path.insert(0,'+repr(str(RUN/'external_runtime/code'))+')\nfrom '+module+' import '+call.split('(')[0]+'\n'+call+'\n'

def main():
    assert not (RUN/'locks/CONTROLLER_STARTED.json').exists(),'do not start a duplicate controller'
    js(RUN/'locks/CONTROLLER_STARTED.json',dict(at=now(),pid=os.getpid(),continuous_X0_X5=True,user_raw_numeric_amendment_sha256=sha(RUN/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json')))
    while True:
        complete=list((RUN/'external_runtime/datasets/originals').glob('*/COMPLETE.json'));eng=[read(p) for p in complete if read(p).get('engineering')]
        if len(eng)==10 and all(x['passed'] for x in eng) and (RUN/'results/ENGINEERING10_PIXEL_QC.json').exists() and (RUN/'results/WINDOW_SOURCE_BRIDGE.json').exists() and all((RUN/'checkpoints'/('ENCODER_engineering10_GPU'+str(i)+'.json')).exists() for i in [0,1]):break
        js(RUN/'checkpoints/CONTINUOUS_PROGRESS.json',dict(at=now(),stage='X0',engineering_original_zero_accepted=len(eng),selected_engineering=10,automatic_continue=True));time.sleep(10)
    assert read(RUN/'results/WINDOW_SOURCE_BRIDGE.json')['passed']
    st=read(RUN/'STAGE_GATE_STATUS.json');st['at']=now();st['stages']['X0']=dict(status='passed_with_recorded_raw_numeric_discrepancy',engineering_original_zero_accepted=10,independent_historical_restore=6,raw_numeric_test_passed=False,raw_user_admission_amendment='locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json',historical_window_source_bridge=True);st['stages']['X1']=dict(status='running_300_originals',automatic_continue_to_X2=True);js(RUN/'STAGE_GATE_STATUS.json',st);js(RUN/'checkpoints/X0_CHECKPOINT.json',st['stages']['X0'])
    js(RUN/'locks/X1_RESOURCE_GATE.json',dict(at=now(),CPU_limit=48,QC_cases=4,decode_threads_per_QC=4,GPU_workers=2,decode_threads_per_GPU=4,original_graph_workers=10,conservative_total_worker_upper=47,numeric_threads=1,free_bytes=shutil.disk_usage(RUN).free,minimum_free=20_000_000_000,source_size_not_copied=True,patient_count=300,first_nonzero_external_still_forbidden=True))
    jobs=[('cohort_pixel_QC',launch('cohort_pixel_QC',external_code('cohort_pixel_qc','main()'),{'V16_CPU_AFFINITY':'7'}))]
    # Engineering encoders release their models before new resident workers claim the same two idle cards.
    for i,uuid in enumerate(read(PLAN/'CONFIG.json')['GPU_initial_candidate_UUIDs']):
        probe=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
        assert uuid not in probe.stdout,'GPU has a resident task; do not take it'
        jobs.append(('cohort_encoder_'+str(i),launch('cohort_encoder_'+str(i),external_code('external_encoder',"run("+str(i)+",'cohort')"),{'V16_3P_GPU_UUID':uuid,'V16_CPU_AFFINITY':str(0 if i==0 else 12),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})))
    for i in range(10):jobs.append(('original_worker_'+str(i),launch('original_worker_'+str(i),ext_runtime_code('original_cohort_worker','run('+str(i)+',10)'),{'V16_CPU_AFFINITY':str(40+i)})))
    while any(p.poll() is None for _,p in jobs):
        counts=dict(pixel_QC=len(list((RUN/'datasets/engineering_pixel_QC').glob('*/COMPLETE.json'))),encoded=len(list((RUN/'external_runtime/datasets/inputs').glob('*/ENCODING_COMPLETE.json'))),originals=len(list((RUN/'external_runtime/datasets/originals').glob('*/COMPLETE.json'))))
        js(RUN/'checkpoints/CONTINUOUS_PROGRESS.json',dict(at=now(),stage='X1',counts=counts,jobs={name:p.poll() for name,p in jobs},automatic_continue=True));time.sleep(10)
    exits={name:p.returncode for name,p in jobs};js(RUN/'results/X1_QUEUE_EXITS.json',dict(at=now(),exits=exits))
    # Handlers are versioned before X1 completes. No user confirmation is requested here.
    for stage,module in [('X1','finalize_x1'),('X2_X3','execute_science'),('X4','analyze_external'),('X5','deliver_final')]:
        path=RUN/'code'/(module+'.py')
        while not path.exists():
            js(RUN/'checkpoints/NEXT_HANDLER_PENDING.json',dict(at=now(),stage=stage,module=module,status='implementation_dependency_pending_no_scientific_calls'));time.sleep(10)
        p=launch('continuous_'+module,external_code(module,'main()'),{'V16_CPU_AFFINITY':'7'});rc=p.wait();js(RUN/'checkpoints'/(stage+'_HANDLER_EXIT.json'),dict(at=now(),stage=stage,module=module,code_sha256=sha(path),exit_code=rc))
        if rc!=0:raise RuntimeError(stage+' handler failed; preserve checkpoint and diagnose before continuation')
    js(RUN/'results/CONTINUOUS_CONTROLLER_COMPLETE.json',dict(at=now(),stop='X5',new_route=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        js(RUN/'results/CONTROLLER_FAILURE.json',dict(at=now(),error=repr(e),traceback=traceback.format_exc()));raise
