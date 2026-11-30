"""Own-job transition after PT2 delivery; never signals another window."""
from runtime import *
pin(32);protect()
import psutil,signal,subprocess

def main():
    target=read(ROOT/'protocol/training_source_binding.json');p=psutil.Process(target['pid'])
    assert p.create_time()==target['process_create_time'] and p.cwd()==str(ROOT)
    entry=ROOT/'source/run_stages_v4.py';entry_sha=sha(entry)
    specs=read(ROOT/'inputs/scope_index.json')['outer']
    names=['site_f'+str(q['fold']) if q['evaluation']=='source' else 'r'+str(q['repeat'])+'_f'+str(q['fold']) for q in specs]
    write(ROOT/'protocol/PT2_to_PT3_transition_watch.json',dict(pid=os.getpid(),target_pid=p.pid,target_create_time=p.create_time(),
        wait_for='complete PT2 report and all 30 complete fold receipts',next_entry=str(entry),next_sha256=entry_sha,
        scientific_configuration_unchanged=True,other_job_signals=False))
    while True:
        complete=(ROOT/'results/PT2/complete.json').exists() and (ROOT/'results/PT2_REPORT.md').exists()
        complete &= all((ROOT/'predictions/PT2'/name/'complete.json').exists() for name in names)
        if complete:break
        assert p.is_running() and p.create_time()==target['process_create_time'],'original own controller exited before PT2 delivery'
        time.sleep(5)
    assert read(ROOT/'results/PT2/complete.json')['status']=='complete'
    for name in names:assert read(ROOT/'predictions/PT2'/name/'complete.json')['status']=='complete'
    if (ROOT/'results/PT3/complete.json').exists():print('PT3 already complete; no transition needed',flush=True);return
    assert read(ROOT/'audit/null_kernel_equivalence.json')['status']=='passed'
    assert read(ROOT/'audit/null_adapter_verification.json')['status']=='passed' and sha(entry)==entry_sha
    for path,value in target['sources'].items():assert sha(path)==value
    assert p.is_running() and p.create_time()==target['process_create_time'] and p.cwd()==str(ROOT)
    children=p.children(recursive=True)
    for q in [p]+children:assert q.cwd()==str(ROOT) and q.cmdline()==[sys.executable]
    p.send_signal(signal.SIGSTOP)
    records=[dict(pid=q.pid,created=q.create_time(),core=q.cpu_affinity()) for q in [p]+children]
    write(ROOT/'protocol/PT2_to_PT3_exact_acceleration_transition.json',dict(processes=records,PT2_complete=True,
        PT2_delivery_sha256=sha(ROOT/'results/PT2_REPORT.md'),old_source_binding=target,
        committed_caches_retained=True,edge_draws_and_scientific_candidates_unchanged=True,time=time.time()))
    for q in children:q.terminate()
    p.terminate();p.send_signal(signal.SIGCONT)
    gone,alive=psutil.wait_procs([p]+children,timeout=10);assert not alive
    shutil.copy2(ROOT/'protocol/training_source_binding.json',ROOT/'protocol/training_v3_source_binding.json')
    with entry.open('rb') as source,(ROOT/'logs/PT3_v4.log').open('wb') as log:
        child=subprocess.Popen([sys.executable],stdin=source,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=os.environ.copy())
        write(ROOT/'protocol/PT3_resumed_process.json',dict(pid=child.pid,entry=str(entry),sha256=entry_sha,log=str(ROOT/'logs/PT3_v4.log')))
        print('PT2_DELIVERED_PT3_EXACT_ACCELERATION_STARTED',child.pid,flush=True)
        code=child.wait();assert code==0,code
    print('PT3_QUEUE_RETURNED_SUCCESS',flush=True)

if __name__=='__main__':main()
