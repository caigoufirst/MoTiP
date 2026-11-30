"""Bounded two-worker runner; checkpoints prevent accidental scientific extension."""
from common import *
import subprocess,shutil
from concurrent.futures import ThreadPoolExecutor,as_completed

def command(name,*args):
    label='_'.join([Path(name).stem,*args]);path=RUN/'logs'/(label+'.log')
    with path.open('a') as f:
        f.write('\nATTEMPT '+now()+'\n');f.flush()
        p=subprocess.run([sys.executable,'-B',str(RUN/'code'/name),*args],cwd=RUN,stdout=f,stderr=subprocess.STDOUT)
    return dict(script=name,args=args,exit_code=p.returncode,log=str(path))

def run_tasks(tasks,stage):
    result=[]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('OPT_WORKERS','2'))) as pool:
        futures=[pool.submit(command,*a) for a in tasks]
        for f in as_completed(futures):
            r=f.result();result.append(r);say('TASK_FINISHED',stage=stage,**r);js(OUT/(stage+'_TASKS.json'),result)
    return result

def engineering():
    if not (RUN/'locks/OPT1_ENGINEERING_LOCK.json').exists():
        p=command('engineering_opt.py','prepare');assert p['exit_code']==0,p
    rows=read(RUN/'locks/OPT1_ENGINEERING_LOCK.json')['cases'];result=run_tasks([('engineering_opt.py',r['patient_id']) for r in rows],'OPT1')
    complete=[]
    for r in rows:
        p=RUN/'datasets/engineering'/r['patient_id']/'COMPLETE.json'
        if p.exists():complete.append(read(p))
    passed=len(complete)==6 and all(r['feature_to_risk_verified'] for r in complete)
    raw=read(OUT/'RAW_IMAGE_CHAIN.json')
    js(OUT/'OPT1_COMPLETE.json',dict(status='completed' if passed else 'blocked_asset',patients_selected=6,patients_completed=len(complete),feature_to_risk_verified=passed,raw_image_to_feature_verified=raw['raw_image_to_feature_verified'],raw_chain_status=raw['status'],alias_is_external_validation=False,task_results=result))
    if passed:
        elapsed=[a['seconds'] for c in complete for a in c['timings']];sizes=sum(p.stat().st_size for p in (RUN/'datasets/engineering').rglob('*') if p.is_file());estimate=max(20*10**9,int(sizes/6*170/5*1.2));free=shutil.disk_usage(RUN).free
        assert free>=20*10**9 and free>=estimate*1.2
        js(OUT/'RESOURCE_GATE_SCIENCE.json',dict(at=now(),passed=True,engineering_bytes=sizes,engineering_timing_seconds=elapsed,estimated_pending_write_bytes=estimate,free_bytes=free,reserve_bytes=20*10**9,margin=1.2,workers=2,numeric_threads=1,estimate_method='observed six-anchor persisted bytes scaled conservatively to 170 states; minimum 20 GB estimate'))
    return passed

def science():
    assert read(OUT/'OPT1_COMPLETE.json')['feature_to_risk_verified'];assert read(OUT/'RESOURCE_GATE_SCIENCE.json')['passed']
    targets=read(RUN/'locks/ORIGINAL_TARGET_SELECTION_LOCK.json')['targets']
    # Exactly the already selected cases; no success-based replacement or automatic growth.
    tasks=[]
    for pat in sorted({r['patient_id'] for typ in ['C02','PCP'] for r in targets[typ]}):
        if not (RUN/'datasets/OPT3'/pat/'COMPLETE.json').exists():tasks.append(('science_opt.py','OPT3',pat))
    for r in targets['PCC']:
        if not (RUN/'datasets/OPT4'/r['patient_id']/'COMPLETE.json').exists():tasks.append(('science_opt.py','OPT4',r['patient_id']))
    gate=read(OUT/'OPT2a_COMPLETE.json')
    if gate['OPT5_gate_passed']:
        if not (RUN/'locks/OPT5_LOCK.json').exists():assert command('mpack_opt.py','prepare')['exit_code']==0
        for r in read(RUN/'locks/OPT5_LOCK.json')['cases']:
            if not (RUN/'datasets/OPT5'/r['patient_id']/'COMPLETE.json').exists():tasks.append(('mpack_opt.py',r['patient_id']))
    else:js(OUT/'OPT5_COMPLETE.json',dict(status='not_run_by_scope',M_pack_validation='not_triggered',reason='prespecified response-free gate did not pass'))
    return run_tasks(tasks,'SCIENCE')

if __name__=='__main__':
    {'engineering':engineering,'science':science}[sys.argv[1]]()
