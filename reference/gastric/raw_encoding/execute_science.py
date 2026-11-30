"""Bounded external scientific queues; no user approval stop at X1."""
from runlib import *
import subprocess,concurrent.futures as cf,queue,traceback,threading

def main():
    ext=RUN/'external_runtime';lock=read(RUN/'locks/EXTERNAL_ANALYSIS_LOCK.json');assert sha(RUN/'locks/QUERY_LOCK.json')==lock['query_sha256']
    stage=read(RUN/'STAGE_GATE_STATUS.json');stage['at']=now()
    for key in ['X2','X3']:stage['stages'][key]=dict(status='running_all_admitted_A_T_branches',CT='pending_verified_source_semantics',OS='pending_endpoint_dictionary')
    js(RUN/'STAGE_GATE_STATUS.json',stage)
    def available_memory():
        fields={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
        return fields['MemAvailable']
    memory_at_start=available_memory();memory_budget=max(8*2**30,memory_at_start-32*2**30);resident_limit=22
    memory_estimates={patient:min(memory_budget,max(6*2**30,int(read(ext/'datasets/originals'/patient/'COMPLETE.json')['peak_rss_bytes']*1.5))) for patient in lock['original_patient_ids']}
    condition=threading.Condition();reserved=[0];cpus=queue.Queue()
    for cpu in range(18,18+resident_limit):cpus.put(cpu)
    js(RUN/'locks/SCIENCE_RESOURCE_EXECUTION.json',dict(at=now(),resident_case_process_max=resident_limit,supervising_wait_threads_max=resident_limit,conservative_total_workers_including_controller_and_progress=48,numeric_threads=1,available_memory_bytes=memory_at_start,memory_reservation_budget_bytes=memory_budget,reserve_bytes=32*2**30,case_memory_rule='max(6GiB, 1.5 times observed original-process peak), capped to one full budget; launch only under total reservation and current available-memory guards',method_or_seed_changes=False))
    def one(patient):
        estimate=memory_estimates[patient]
        with condition:
            while reserved[0]+estimate>memory_budget or (reserved[0]>0 and available_memory()<estimate+16*2**30):condition.wait(timeout=2)
            reserved[0]+=estimate
        cpu=cpus.get()
        code='import sys\nsys.path.insert(0,'+repr(str(ext/'code'))+')\nfrom external_science import run\nrun('+repr(patient)+')\n'
        try:
            with (RUN/'logs'/('science_'+patient+'.log')).open('a') as out:
                p=subprocess.run(['bash',str(LAUNCHER)],input=code,env=dict(os.environ,V16_CPU_AFFINITY=str(cpu)),stdout=out,stderr=subprocess.STDOUT,text=True)
            path=ext/'datasets/science'/patient/'COMPLETE.json'
            return read(path) if path.exists() else dict(patient_id=patient,passed=False,exit_code=p.returncode,technical_failure_not_zero=True,checkpoint=str(path.parent))
        finally:
            cpus.put(cpu)
            with condition:reserved[0]-=estimate;condition.notify_all()
    results=[]
    with cf.ThreadPoolExecutor(max_workers=resident_limit) as pool:
        for result in pool.map(one,lock['original_patient_ids']):
            results.append(result);js(RUN/'checkpoints/SCIENCE_PROGRESS.json',dict(at=now(),cases_terminal=len(results),accepted=sum(r.get('passed',False) for r in results),planned=len(lock['original_patient_ids'])))
    events=[]
    for p in (ext/'logs').glob('events_*.jsonl'):
        for line in p.read_text().splitlines():events.append(json.loads(line))
    scientific_graph=sum(r['kind']=='state_attempt' and r.get('category')=='scientific' for r in events)
    scientific_risk=sum(r['kind']=='model_attempt' and r.get('category')=='scientific' for r in events)
    assert scientific_graph<=lock['graph_upper'] and scientific_risk<=lock['risk_forward_upper']
    done=dict(at=now(),all_selected_originals_attempted=True,patients=results,accepted=sum(r.get('passed',False) for r in results),technical_failures=[r for r in results if not r.get('passed')],scientific_graph_calls=scientific_graph,scientific_nonzero_risk_calls=scientific_risk,graph_upper=lock['graph_upper'],risk_upper=lock['risk_forward_upper'],CT='pending',OS='pending',T_sensitivity_only=True)
    js(RUN/'results/X2_X3_COMPLETE.json',done)
    stage=read(RUN/'STAGE_GATE_STATUS.json');stage['at']=now()
    for key in ['X2','X3']:stage['stages'][key]=dict(status='admitted_tasks_terminal_with_explicit_failure_flow',accepted_patients=done['accepted'],technical_failures=len(done['technical_failures']),CT='pending',OS='pending')
    stage['external_nonzero_edits']=scientific_graph;stage['external_nonzero_risk_forwards']=scientific_risk;stage['stages']['X4']=dict(status='ready_automatically_continue');js(RUN/'STAGE_GATE_STATUS.json',stage);js(RUN/'checkpoints/X2_X3_CHECKPOINT.json',done)
    log('X2_X3_TERMINAL',accepted=done['accepted'],failed=len(done['technical_failures']),graphs=scientific_graph,forwards=scientific_risk)

if __name__=='__main__':main()
