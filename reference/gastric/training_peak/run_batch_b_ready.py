"""Use free registered cores for B folds whose A caches are complete; skip active retry."""
import peak_experiment as e
import time

def main():
    e.os.sched_setaffinity(0,{56});e.verify_registration();d=e.load_data();ctx=e.mp.get_context('fork')
    jobs=[i for i,s in enumerate(d.splits) if i!=27 and (e.ROOT/'folds'/e.original.folder(s)/'A/complete.json').exists()]
    assert len(jobs)==29
    q=ctx.Queue();r=ctx.Queue();workers=[]
    for core in range(49,56):
        p=ctx.Process(target=e.worker,args=(d,'B',q,r,core));p.start();workers.append(p)
    e.write(e.ROOT/'provenance/runtime_B_ready.json',dict(UTC=e.original.now(),pid=e.os.getpid(),jobs=jobs,
        worker_CPUs=list(range(49,56)),reason='A numerical retry uses CPU48; all other A folds complete; B candidates already frozen',
        workers=[dict(pid=p.pid,create_time=e.psutil.Process(p.pid).create_time()) for p in workers],source_sha256=e.sha(e.Path(__file__))))
    for slot in jobs:q.put(slot)
    for _ in workers:q.put(None)
    failures=[];done=0
    for _ in jobs:
        v=r.get()
        if v['ok']:done+=1
        else:failures.append(v['result'])
        e.write(e.ROOT/'results/progress_B_ready.json',dict(UTC=e.original.now(),completed=done,total=29,failures=failures))
        print('B_READY',done,v['slot'],v['ok'],flush=True)
    for p in workers:p.join();assert p.exitcode==0
    assert not failures,failures
    e.write(e.ROOT/'results/b_ready_complete.json',dict(status='complete',UTC=e.original.now(),folds=29,remaining_slot=27))

if __name__=='__main__':main()
