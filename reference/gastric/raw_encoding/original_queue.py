from runlib import *
import subprocess,time,concurrent.futures as cf,traceback

def run(scope='engineering10',workers=4):
    cohort=rows(RUN/'locks/ENGINEERING_10.tsv') if scope=='engineering10' else rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv')
    pending={r['patient_id']:r for r in cohort};ext=RUN/'external_runtime';active={};results=[]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        slots=list(range(workers))
        def one(patient,slot):
            code='import sys\nsys.path.insert(0,'+repr(str(ext/'code'))+')\nfrom external_original import run_original\nrun_original('+repr(patient)+',engineering='+repr(scope=='engineering10')+')\n'
            with (RUN/'logs'/('original_'+patient+'.log')).open('a') as out:
                proc=subprocess.Popen(['bash',str(LAUNCHER)],env=dict(os.environ,V16_CPU_AFFINITY=str(18+slot)),stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,text=True);proc.communicate(code)
            return dict(patient_id=patient,slot=slot,exit_code=proc.returncode)
        while pending or active:
            for p in list(pending):
                dest=ext/'datasets/originals'/p/'COMPLETE.json'
                if dest.exists() and read(dest).get('passed'):results.append(dict(patient_id=p,exit_code=0,reused=True));pending.pop(p);continue
                if slots and (ext/'datasets/inputs'/p/'ENCODING_COMPLETE.json').exists():
                    slot=slots.pop(0);active[pool.submit(one,p,slot)]=(p,slot);pending.pop(p)
            for future,(patient,slot) in list(active.items()):
                if future.done():
                    r=future.result();results.append(r);active.pop(future);slots.append(slot);js(RUN/'checkpoints'/('ORIGINAL_QUEUE_'+scope+'.json'),dict(at=now(),results=results,pending=list(pending),active=[x[0] for x in active.values()]));log('ORIGINAL_QUEUE_RESULT',**r)
            if pending or active:time.sleep(5)
    js(RUN/'results'/('ORIGINAL_QUEUE_'+scope+'_COMPLETE.json'),dict(at=now(),passed=all(r['exit_code']==0 for r in results),results=results))
if __name__=='__main__':run()
