"""At most two extra original tasks after an entire QC shard releases workers."""
from runlib import *
import subprocess,time,fcntl,shutil

def mem_available():
    return next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))

def anonymous_rss(pid):
    try:return next(int(s.split()[1])*1024 for s in (Path('/proc')/str(pid)/'status').read_text().splitlines() if s.startswith('RssAnon:'))
    except (OSError,StopIteration):return 0

def main():
    ext=RUN/'external_runtime';cohort=rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv');active={};cooldown={};records=[]
    assert not (RUN/'locks/ORIGINAL_CAPACITY_BOOST_STARTED.json').exists()
    qc_shards=[sum((RUN/'datasets/engineering_pixel_QC'/r['patient_id']/'COMPLETE.json').exists() for i,r in enumerate(cohort) if i%4==slot) for slot in range(4)]
    assert 75 in qc_shards,'Wait for a full QC shard; retain the 48-worker limit'
    js(RUN/'locks/ORIGINAL_CAPACITY_BOOST_STARTED.json',dict(at=now(),pid=os.getpid(),QC_shard_accepted_counts=qc_shards,additional_child_max=2,additional_supervisor=1,released_QC_compute_workers_at_least=5,conservative_total_worker_upper=46,numeric_threads=1,algorithm='unchanged external_original._run_original under the same patient flock',memory_reserve_bytes=32*2**30))
    while True:
        for patient,item in list(active.items()):
            p=item['process'];rc=p.poll()
            if rc is None:continue
            records.append(dict(patient_id=patient,exit_code=rc,accepted=(ext/'datasets/originals'/patient/'COMPLETE.json').exists()));cooldown[patient]=time.monotonic()+30;del active[patient]
        originals=[read(p) for p in (ext/'datasets/originals').glob('*/COMPLETE.json')];max_rss=max(p['peak_rss_bytes'] for p in originals);reference_rows=max(read(ext/'datasets/inputs'/p['patient_id']/'ENCODING_COMPLETE.json')['rows'] for p in originals)
        reserved=sum(x['estimated_bytes'] for x in active.values());capacity=mem_available()+sum(anonymous_rss(x['process'].pid) for x in active.values())-32*2**30
        for r in cohort:
            if len(active)>=2:break
            patient=r['patient_id'];inp=ext/'datasets/inputs'/patient
            if patient in active or cooldown.get(patient,0)>time.monotonic() or (ext/'datasets/originals'/patient/'COMPLETE.json').exists() or (ext/'results'/('ORIGINAL_FAILURE_'+patient+'.json')).exists() or not (inp/'ENCODING_COMPLETE.json').exists():continue
            estimate=int(max(6*2**30,1.5*max_rss*max(1,read(inp/'ENCODING_COMPLETE.json')['rows']/reference_rows)))
            if reserved+estimate>capacity or shutil.disk_usage(RUN).free<20_000_000_000:continue
            with (ext/'cache/tasklocks'/(patient+'_original.lock')).open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                fcntl.flock(lock,fcntl.LOCK_UN)
            code='import sys\nsys.path.insert(0,'+repr(str(ext/'code'))+')\nfrom original_prefetch_one import run\nrun('+repr(patient)+')\n'
            cpu=52 if not active or all(x['cpu']!=52 for x in active.values()) else 53
            with (RUN/'logs'/('original_capacity_'+patient+'.log')).open('a') as out:
                p=subprocess.Popen(['bash',str(LAUNCHER)],env=dict(os.environ,V16_CPU_AFFINITY=str(cpu)),stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,text=True);p.stdin.write(code);p.stdin.close()
            active[patient]=dict(process=p,cpu=cpu,estimated_bytes=estimate);reserved+=estimate
        js(RUN/'checkpoints/ORIGINAL_CAPACITY_PROGRESS.json',dict(at=now(),active={p:dict(pid=x['process'].pid,cpu=x['cpu'],estimated_bytes=x['estimated_bytes']) for p,x in active.items()},terminal=records,available_memory_bytes=mem_available(),memory_reservation_bytes=sum(x['estimated_bytes'] for x in active.values())))
        terminal=all((ext/'results'/('ORIGINAL_COHORT_WORKER_'+str(i)+'.json')).exists() and read(ext/'results'/('ORIGINAL_COHORT_WORKER_'+str(i)+'.json')).get('complete') for i in range(10))
        if terminal and not active:break
        time.sleep(5)
    js(RUN/'results/ORIGINAL_CAPACITY_BOOST_COMPLETE.json',dict(at=now(),passed=True,records=records,added_scientific_nonzero_calls=0,source_selection_unchanged=True))

if __name__=='__main__':main()
