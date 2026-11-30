from runlib import *
import subprocess,concurrent.futures as cf,time

def main():
    ext=RUN/'external_runtime';todo=[r['patient_id'] for r in rows(RUN/'locks/ENGINEERING_10.tsv') if not (ext/'datasets/originals'/r['patient_id']).exists()]
    js(RUN/'locks/ENGINEERING_ORIGINAL_CONCURRENCY.json',dict(at=now(),additional_cases=todo,additional_workers=len(todo),existing_worker_max=4,GPU_workers=2,conservative_total_worker_upper=36,numeric_threads=1,absolute_worker_max=48,patient_file_locks=True,scientific_algorithm_changed=False))
    def one(item):
        slot,patient=item
        while not (ext/'datasets/inputs'/patient/'ENCODING_COMPLETE.json').exists():time.sleep(5)
        code='import sys\nsys.path.insert(0,'+repr(str(ext/'code'))+')\nfrom external_original import run_original\nrun_original('+repr(patient)+',True)\n'
        with (RUN/'logs'/('engineering_prefetch_'+patient+'.log')).open('a') as out:
            p=subprocess.Popen(['bash',str(LAUNCHER)],env=dict(os.environ,V16_CPU_AFFINITY=str(60+slot)),stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,text=True);p.communicate(code)
        result=dict(patient_id=patient,exit_code=p.returncode);js(RUN/'checkpoints'/('ENGINEERING_PREFETCH_'+patient+'.json'),result);return result
    with cf.ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(one,enumerate(todo)))
    js(RUN/'results/ENGINEERING_ORIGINAL_PREFETCH_COMPLETE.json',dict(at=now(),results=results,passed=all(r['exit_code']==0 for r in results)))
if __name__=='__main__':main()
