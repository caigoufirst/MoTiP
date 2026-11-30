"""Three CPU slots; root session runs the first historical anchor separately."""
from runlib import *
import concurrent.futures as cf, subprocess, time

def one(item):
    patient,cpu=item;root=RUN/'historical_runtime';receipt=root/'validation'/('engineering_'+patient+'.json')
    if receipt.exists() and read(receipt).get('passed'):return dict(patient_id=patient,status='reused_accepted',exit_code=0)
    logpath=RUN/'logs'/('historical6_'+patient+'.log');env=dict(os.environ,V16_CPU_AFFINITY=str(cpu))
    code='import sys\nsys.path.insert(0,'+repr(str(root/'code'))+')\nfrom recover_external_gate import run\nrun('+repr(patient)+')\n'
    start=time.monotonic()
    with logpath.open('a') as logf:
        process=subprocess.Popen(['bash',str(LAUNCHER)],stdin=subprocess.PIPE,stdout=logf,stderr=subprocess.STDOUT,text=True,env=env)
        process.communicate(code)
    result=dict(patient_id=patient,cpu=cpu,status='completed' if process.returncode==0 else 'failed',exit_code=process.returncode,elapsed_seconds=time.monotonic()-start,log=str(logpath))
    js(RUN/'checkpoints'/('HISTORICAL6_'+patient+'.json'),result);return result

def main():
    cases=read(OPT/'locks/OPT1_ENGINEERING_LOCK.json')['cases'][1:]
    js(RUN/'locks/HISTORICAL6_RESOURCE_GATE.json',dict(at=now(),prior_first_graph_finished=True,first_case_cpu=2,additional_workers=3,additional_affinity=[3,4,5],numeric_threads=1,hash_workers_separate=2,overall_task_worker_upper=8,absolute_worker_limit=48,storage_free_bytes=__import__('shutil').disk_usage(RUN).free,algorithm_changes=0))
    results=[]
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        for r in ex.map(one,[(c['patient_id'],3+i%3) for i,c in enumerate(cases)]):
            results.append(r);js(RUN/'checkpoints/HISTORICAL6_QUEUE.json',dict(at=now(),results=results));log('HISTORICAL6_CASE',**r)
    js(RUN/'results/HISTORICAL6_QUEUE_COMPLETE.json',dict(at=now(),results=results,passed=all(r['exit_code']==0 for r in results)))
if __name__=='__main__':main()
