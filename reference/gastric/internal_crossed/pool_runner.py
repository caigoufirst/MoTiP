from abl_utils import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from threading import Condition

def run_cases(stage,script,patients,workers):
    mem=available_memory();budget=min(mem*.8,mem-32*2**30);condition=Condition();active={};peak_reserved=[0];peak_workers=[0]
    observed=[]
    for p in (RUN/'datasets/patients').glob('*/K1_COMPLETE.json'):observed.append(read(p)['peak_rss_bytes'])
    predicted=max([2*2**30,*[int(x*1.5) for x in observed]])
    assert predicted<=budget
    def job(patient):
        with condition:
            while sum(active.values())+predicted>budget or available_memory()<32*2**30+predicted:condition.wait(timeout=3)
            active[patient]=predicted;peak_reserved[0]=max(peak_reserved[0],sum(active.values()));peak_workers[0]=max(peak_workers[0],len(active))
        try:
            say('CASE_START',stage=stage,patient=patient,workers=workers,predicted_peak_bytes=predicted)
            with (RUN/'logs'/(stage+'_'+patient+'.log')).open('a') as log:
                proc=subprocess.run([sys.executable,'-B',str(RUN/'code'/script),patient],stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode:raise RuntimeError(f'{stage} {patient} exit={proc.returncode}; see logs/{stage}_{patient}.log')
            say('CASE_FINISH',stage=stage,patient=patient)
        finally:
            with condition:active.pop(patient);condition.notify_all()
    failures=[]
    with ThreadPoolExecutor(max_workers=min(8,workers)) as pool:
        future={pool.submit(job,p):p for p in patients}
        for f in as_completed(future):
            try:f.result()
            except Exception as e:failures.append(dict(patient_id=future[f],stage=stage,error=repr(e)))
    js(OUT/(stage+'_WORKERS.json'),dict(at=now(),passed=not failures,workers=workers,peak_workers=peak_workers[0],
      peak_reserved_bytes=peak_reserved[0],memory_budget_bytes=budget,observed_peak_bytes=observed,numeric_threads=1,failures=failures))
    assert not failures,failures

def k1():
    assert read(OUT/'K0_COMPLETE.json')['passed']
    from k1_engine import fixture,finalize
    a=frame(H/'results/LOCKED_ALIASES.tsv');chosen=[]
    for p in PATIENTS:
        if all(len(a[a.patient_id.eq(p)&a.arm.eq(arm)&a.changed_pixels.gt(0)&a.q.eq(.025)&(a.seed.eq(20261015) if arm=='M19' else True)]) for arm in ['M19','W']):chosen.append(p)
    js(OUT/'K1_CALIBRATION_SELECTION.json',dict(patients=chosen[:3],rule='First three CASES-order patients with nonzero historical M19 seed20261015 and W at maximum q=.025; no response used.'))
    fixture()
    pending=[p for p in PATIENTS if not (RUN/'datasets/patients'/p/'K1_COMPLETE.json').exists()]
    initial=pending[:2]
    if initial:run_cases('K1_INITIAL','k1_engine.py',initial,2)
    pending=[p for p in PATIENTS if not (RUN/'datasets/patients'/p/'K1_COMPLETE.json').exists()]
    observed=[read(p)['peak_rss_bytes'] for p in (RUN/'datasets/patients').glob('*/K1_COMPLETE.json')]
    gate=resource_gate('K1_SCALEUP',35_000_000_000,workers=8,peak_bytes=max(observed))
    if pending:run_cases('K1','k1_engine.py',pending,gate['admitted_workers'])
    from engineering_geometry import calibrate
    calibrate()
    from engineering_ledger import calibrate as ledger_calibrate
    ledger_calibrate();finalize()

if __name__=='__main__':
    if sys.argv[1]=='K1':k1()
    elif sys.argv[1]=='K3':run_cases('K3','production.py',PATIENTS,int(sys.argv[2]))
    elif sys.argv[1]=='K5':run_cases('K5','independent_validate.py',PATIENTS,int(sys.argv[2]))
