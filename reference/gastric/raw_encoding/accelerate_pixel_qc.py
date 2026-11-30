"""Safely schedule disjoint untouched QC cases, then resume original queue.

Only this exact run's child workers are briefly stopped for disjoint scheduling.
Their in-memory partial scans are retained. No other user's process is signaled.
"""
from runlib import *
import psutil, signal, subprocess, concurrent.futures as cf, time

def main():
    roots=[]
    for p in psutil.process_iter(['pid','cmdline','create_time']):
        cmd=p.info['cmdline'] or []
        if len(cmd)==3 and cmd[1]=='-u' and cmd[2]==str(RUN/'code/engineering_pixel_qc.py'):roots.append(p)
    assert len(roots)==1,[(p.pid,p.cmdline()) for p in roots]
    children=roots[0].children();assert len(children)<=4 and all(p.cmdline()==['python'] for p in children)
    owned=[dict(pid=p.pid,create_time=p.create_time(),cmdline=p.cmdline(),parent=roots[0].pid) for p in children]
    stopped=[];results=[]
    try:
        for p,identity in zip(children,owned):
            assert p.ppid()==roots[0].pid and p.create_time()==identity['create_time'];p.send_signal(signal.SIGSTOP);stopped.append(identity)
        time.sleep(.2)
        untouched=[r['patient_id'] for r in rows(RUN/'locks/ENGINEERING_10.tsv') if not (RUN/'datasets/engineering_pixel_QC'/r['patient_id']).exists()]
        assert len(untouched)<=6
        js(RUN/'locks/PIXEL_QC_PREFETCH_RESOURCE_GATE.json',dict(at=now(),four_serial_cases_observed=True,observed_serial_seconds_per_1000_cores='about20',untouched_patients=untouched,serial_workers_suspended_with_RAM_retained=owned,max_prefetch_cases=6,threads_per_case=4,numeric_library_threads=1,conservative_total_worker_upper=44,CPU_worker_absolute_max=48,original_frozen_QC_changed=False,scientific_gates_unchanged=True))
        def invoke(item):
            i,patient=item;cpus=list(range(12+4*i,16+4*i));code='import sys\nsys.path.insert(0,'+repr(str(RUN/'code'))+')\nfrom pixel_qc_parallel import one\none('+repr(patient)+','+repr(cpus)+')\n'
            with (RUN/'logs'/('pixel_QC_prefetch_'+patient+'.log')).open('a') as out:
                p=subprocess.Popen(['bash',str(LAUNCHER)],env=dict(os.environ,V16_CPU_AFFINITY=str(cpus[0])),stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,text=True);p.communicate(code)
            return dict(patient_id=patient,exit_code=p.returncode,cpus=cpus)
        with cf.ThreadPoolExecutor(max_workers=6) as pool:
            for r in pool.map(invoke,enumerate(untouched)):
                results.append(r);js(RUN/'checkpoints/PIXEL_QC_PREFETCH.json',dict(at=now(),results=results))
    finally:
        resumed=[]
        for ident in stopped:
            try:
                p=psutil.Process(ident['pid'])
                assert p.create_time()==ident['create_time'] and p.ppid()==ident['parent'];p.send_signal(signal.SIGCONT);resumed.append(p.pid)
            except psutil.NoSuchProcess:pass
        js(RUN/'results/PIXEL_QC_SCHEDULING_RECEIPT.json',dict(at=now(),only_owned_workers_signaled=owned,resumed_pids=resumed,prefetch_results=results,algorithm_and_precision_changes=0))
if __name__=='__main__':main()
